"""Instrumentacao de fases do save/restore de slot no D2 (t1780/P5).

Porta o P5 do ``ai_docs/reports/data-diag/t1779-ninfer-kvmem-async.md`` §6: o fork
instrumentou o restore por pagina (``copy/tail/dev/submitted``) e descobriu que a
cauda do restore e ~9x a do demote e que o *submit* por pagina custa tanto quanto a
transferencia. Do nosso lado o restore era **um numero so** (3,4-4,7 s no handoff 27B),
sem saber quanto e abertura/verificacao de FD, leitura, H2D e re-init de estado.

Duas metades, com donos diferentes:

* **pool** (este modulo + ``kvtiers.py`` + ``kvtier_ledger.py`` + ``slotops.py``):
  ``admission``/``reserve``/``pin``/``verify``/``publish``/``rename``/``ack``/``submit``/
  ``poll``/``copy`` — medidos aqui, com ``time.monotonic_ns``.
* **engine**: o servidor ja devolve ``result.timings.restore_ms`` no envelope terminal
  (e ``t_ms`` no save). Este modulo apenas *transporta* o numero da engine para a mesma
  linha estruturada, para que a decomposicao seja ``pool + engine`` no mesmo lugar.
  As fases internas da engine (abertura de FD, leitura, aplicacao no slot) precisam do
  patch C++ de ``tools/server/server-context.cpp`` (ver ``t1780/engine-phases.patch``);
  quando a engine as reportar em ``result.timings.phases``, elas entram aqui sem mudar
  o formato da linha.

Regras de desenho (as mesmas do fork, para nao repetir o erro medido la):

* **zero mudanca de comportamento**: nada aqui decide espaco, eviction ou ordem; so mede.
  O pior caso de um bug e uma linha de log errada, nunca uma operacao recusada.
* **nunca no caminho critico do event loop**: as fases sao acumuladas por
  ``contextvars`` e o registro e O(1) (deque + log). O calculo agregado de ``/stats``
  e feito sob demanda.
* **nada de chave de sessao no log publico**: o registro guarda ``key_class``
  (``session``/``slot``/``generation``) e o ``generation`` hex, nunca o nome do arquivo
  de sessao; ``/stats`` so publica agregados.
"""
from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from contextvars import ContextVar
import logging
import math
import time

__all__ = ['PhaseClock', 'PhaseRecorder', 'current_clock', 'phase', 'key_class', 'percentile']

log = logging.getLogger('pool_proxy.kvtier_phase')

#: Fases que o pool mede. A ordem e a ordem do caminho real.
POOL_PHASES = (
    'admission',   # lock do ledger + veredito de espaco (reserve)
    'reserve',     # gravacao duravel da reserva + mkdir do staging
    'resolve',     # leitura do head + checagem de estado (pin)
    'verify',      # sha256 + fsync de cada membro do trio (pin/manifest)
    'pin',         # commit do pin duravel
    'submit',      # POST /slots/N?action=... ate aceite
    'poll',        # polling do terminal (inclui a espera da engine)
    'publish',     # publish_terminal do ledger D2 (manifest+rename+fsync+commit)
    'rename',      # rename do diretorio de geracao (dentro de publish)
    'ack',         # POST /slot-operations/<id>/ack
    'copy',        # copia do trio quente->frio (demotion)
    'unpin',       # liberacao do pin depois do terminal
)

_clock: ContextVar['PhaseClock | None'] = ContextVar('kvtier_phase_clock', default=None)


def current_clock():
    return _clock.get()


@contextmanager
def phase(name: str):
    """Mede um trecho; fora de um ``PhaseClock`` ativo e um no-op.

    Fases podem aninhar ('verify' contem 'digest'). O tempo de folha e contado so no
    nivel externo, para que ``unaccounted`` (total - folhas) continue sendo a lacuna
    real e nao um negativo por contagem dupla.
    """
    clock = _clock.get()
    if clock is None:
        yield
        return
    t0 = time.monotonic_ns()
    clock.depth += 1
    try:
        yield
    finally:
        ns = time.monotonic_ns() - t0
        clock.depth -= 1
        clock.add(name, ns, leaf=(clock.depth == 0))


class PhaseClock:
    """Acumula fases de UMA operacao; usado tambem pelo store (fases internas)."""

    def __init__(self):
        self.t0 = time.monotonic_ns()
        self.phases: dict[str, float] = {}
        self.depth = 0
        self.leaf_ns = 0
        self._token = None

    def __enter__(self):
        self._token = _clock.set(self)
        return self

    def __exit__(self, *exc):
        if self._token is not None:
            _clock.reset(self._token)
            self._token = None

    def add(self, name: str, ns: int, *, leaf: bool = True) -> None:
        self.phases[name] = self.phases.get(name, 0.0) + ns / 1e6
        if leaf:
            self.leaf_ns += ns

    def snapshot(self) -> dict:
        """Fases em ms, arredondadas a 0,001 ms, mais o total de parede."""
        total_ms = (time.monotonic_ns() - self.t0) / 1e6
        out = {k: round(v, 3) for k, v in self.phases.items()}
        out['total'] = round(total_ms, 3)
        # O que nao esta em nenhuma fase nomeada: fila do event loop, JSON, scheduler.
        out['unaccounted'] = round(max(0.0, total_ms - self.leaf_ns / 1e6), 3)
        return out


def key_class(key) -> str:
    """Classificacao do nome logico, sem expor a chave."""
    if not isinstance(key, str):
        return 'unknown'
    if key.startswith('sess-'):
        return 'session'
    if '-slot' in key:
        return 'slot'
    return 'generation'


def percentile(values, q: float) -> float:
    """Percentil por interpolacao linear; 0.0 para lista vazia."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    pos = (len(ordered) - 1) * q
    low = math.floor(pos)
    high = math.ceil(pos)
    if low == high:
        return float(ordered[int(pos)])
    return float(ordered[low] + (ordered[high] - ordered[low]) * (pos - low))


class PhaseRecorder:
    """Anel de amostras + agregado por (action, phase). Alimenta o ``/stats``."""

    def __init__(self, capacity: int = 400, emit_log: bool = True):
        self.capacity = max(1, int(capacity))
        self.emit_log = emit_log
        self.samples = deque(maxlen=self.capacity)
        self.aggregate: dict[str, dict[str, list[float]]] = {}

    def record(self, action: str, outcome: str, phases: dict, *, backend=None, key=None,
               generation=None, engine_ms=None, n_bytes=None, extra=None) -> dict:
        sample = {
            'ts': time.time(),
            'action': action,
            'outcome': outcome,
            'backend': backend,
            'key_class': key_class(key),
            'generation': generation,
            'phases': dict(phases),
            'engine_ms': engine_ms,
            'n_bytes': n_bytes,
        }
        if extra:
            sample.update(extra)
        self.samples.append(sample)
        for name, value in phases.items():
            self.aggregate.setdefault(action, {}).setdefault(name, []).append(float(value))
        if self.emit_log:
            # Uma linha por operacao. `structured` = prefixo estavel para grep/jq.
            log.info('tier_phases %s', _json(sample))
        return sample

    def recent(self, n: int = 20) -> list:
        n = max(0, min(int(n), len(self.samples)))
        return list(self.samples)[len(self.samples) - n:] if n else []

    def summary(self) -> dict:
        out = {}
        for action, phases in self.aggregate.items():
            out[action] = {}
            for name, values in phases.items():
                out[action][name] = {
                    'n': len(values),
                    'p50': round(percentile(values, 0.5), 3),
                    'p95': round(percentile(values, 0.95), 3),
                    'max': round(max(values), 3),
                    'sum': round(sum(values), 3),
                }
        return out

    def reset(self) -> None:
        self.samples.clear()
        self.aggregate.clear()


def _json(value) -> str:
    import json
    try:
        return json.dumps(value, sort_keys=True, separators=(',', ':'), default=str)
    except Exception:  # nunca deixar a instrumentacao derrubar a operacao
        return '{"error":"unserializable"}'


def engine_timings(terminal) -> tuple:
    """Extrai (engine_ms, n_bytes, engine_phases) do envelope terminal da engine.

    Formato atual (contrato t1627): ``result.timings.restore_ms`` no restore e
    ``result.t_ms``/``result.n_written`` no save. ``result.timings.phases`` e o campo
    novo que o patch C++ passa a preencher; ausente = engine antiga (nao inventar).
    """
    if not isinstance(terminal, dict):
        return None, None, {}
    result = terminal.get('result') or {}
    if not isinstance(result, dict):
        return None, None, {}
    timings = result.get('timings') or {}
    engine_ms = None
    if isinstance(timings, dict):
        engine_ms = timings.get('restore_ms', timings.get('save_ms'))
        phases = timings.get('phases')
        phases = {str(k): float(v) for k, v in phases.items()} if isinstance(phases, dict) else {}
    else:
        phases = {}
    if engine_ms is None:
        engine_ms = result.get('t_ms')
    n_bytes = result.get('n_read', result.get('n_written'))
    return (float(engine_ms) if isinstance(engine_ms, (int, float)) else None,
            n_bytes if isinstance(n_bytes, int) else None,
            phases)
