"""t2401 item 4 — quanto tempo cada backend passa **sob fence**.

Um "fence" e' uma barreira que tira a placa do roteamento sem derrubar o processo da
engine. Hoje o pool tem tres, com donos diferentes:

* ``dirty``      — KV residente sujo (t1856/t1628): writer/save pendente ou identidade
                   perdida; so sai com prova de reinicio da engine ou save publicado.
* ``drain``      — dreno de manutencao (`POST /pool/drain`, t2154): `st.drain_until` no pool
                   e `draining` no board do scheduler.
* ``gpu_window`` — janela `gpu-run` (t2275/t2318): a placa esta com a GPU de outro dono.

Antes da t2401 o pool **sabia** que estava fenced (log de transicao) mas nao sabia **por
quanto tempo**: a t2383 mediu "49% do tempo fenced" lendo journal a mao. Este modulo mede
o tempo por amostragem (o laco de saude ja roda a cada `health_interval_s`), com o mesmo
relogio monotonico do processo:

* ``seconds[(backend, kind)]``      — tempo acumulado sob aquele fence (counter);
* ``episodes[(backend, kind)]``     — quantas vezes entrou no fence (counter);
* ``episode_seconds[kind]``         — histograma da duracao de cada episodio (soma+teto).

A amostragem atribui `now - ultima_amostra` ao estado **vigente**. Isso superestima no
maximo um intervalo de saude (default 10 s) e nunca inventa tempo: um fence que comeca e
termina entre duas amostras nao aparece (o log de transicao continua sendo a fonte fina).
"""
from __future__ import annotations

import math

#: Ordem estavel das familias de fence (labels do expositor).
KINDS = ("dirty", "drain", "gpu_window")

#: Baldes do histograma de duracao de um episodio de fence (segundos).
EPISODE_BUCKETS = (5.0, 30.0, 120.0, 600.0, 1800.0, 7200.0, 21600.0, math.inf)


def _lbl(**kw) -> str:
    return "{" + ",".join(f'{k}="{v}"' for k, v in kw.items()) + "}"


class FenceTracker:
    """Acumula tempo sob fence por (backend, familia). Puro: relogio vem do chamador."""

    def __init__(self) -> None:
        self.seconds: dict[tuple[str, str], float] = {}
        self.episodes: dict[tuple[str, str], int] = {}
        self.episode_sum: dict[str, float] = {}
        self.episode_count: dict[str, int] = {}
        self.episode_bucket: dict[tuple[str, float], int] = {}
        #: backend -> {familia: instante de entrada no fence vigente}
        self.since: dict[str, dict[str, float]] = {}
        #: backends ja vistos numa amostra (o expositor publica a matriz completa: 0 e'
        #: um valor legitimo e "sem serie" nao pode ser confundido com "sem fence").
        self.backends: set[str] = set()
        self.samples = 0

    # -- amostragem ----------------------------------------------------
    def sample(self, now: float, states: dict[str, set[str] | frozenset[str] | tuple[str, ...]]) -> None:
        """Compara o estado vigente com o da amostra anterior e acumula a diferenca.

        `states` = backend -> familias de fence ativas AGORA. Backends ausentes do dict
        contam como "sem fence" (o chamador pode omitir quem esta saudavel).
        """
        now = float(now)
        self.samples += 1
        self.backends.update(states.keys())
        # 1) backends que sumiram do dict estavam sem fence: fecham os episodios abertos
        for backend in list(self.since):
            active = set(states.get(backend) or ())
            open_kinds = self.since.get(backend) or {}
            for kind in list(open_kinds):
                if kind in active:
                    continue
                started = open_kinds.pop(kind)
                self._close(backend, kind, now - started)
            if not open_kinds:
                self.since.pop(backend, None)
        # 2) abre/fecha pelo estado atual
        for backend, kinds in states.items():
            active = {k for k in (kinds or ()) if k in KINDS}
            open_kinds = self.since.setdefault(backend, {})
            for kind in list(open_kinds):
                if kind in active:
                    continue
                started = open_kinds.pop(kind)
                self._close(backend, kind, max(0.0, now - started))
            for kind in active:
                if kind not in open_kinds:
                    open_kinds[kind] = now
                    self.episodes[(backend, kind)] = self.episodes.get((backend, kind), 0) + 1
            if not open_kinds:
                self.since.pop(backend, None)

    def _close(self, backend: str, kind: str, duration: float) -> None:
        duration = max(0.0, float(duration))
        self.seconds[(backend, kind)] = self.seconds.get((backend, kind), 0.0) + duration
        self.episode_sum[kind] = self.episode_sum.get(kind, 0.0) + duration
        self.episode_count[kind] = self.episode_count.get(kind, 0) + 1
        for b in EPISODE_BUCKETS:
            if duration <= b:
                key = (kind, b)
                self.episode_bucket[key] = self.episode_bucket.get(key, 0) + 1

    def active(self, backend: str) -> set[str]:
        return set((self.since.get(backend) or {}).keys())

    def total(self, now: float, backend: str = "") -> float:
        """Tempo total sob fence (todos os backends, ou um), incluindo episodio em curso."""
        value = 0.0
        for (b, _kind), secs in self.seconds.items():
            if not backend or b == backend:
                value += secs
        for b, kinds in self.since.items():
            if backend and b != backend:
                continue
            for started in kinds.values():
                value += max(0.0, float(now) - started)
        return value

    # -- expositor -----------------------------------------------------
    def render(self) -> list[str]:
        if not self.backends:
            return []
        out: list[str] = []
        rows = [(backend, kind) for backend in sorted(self.backends) for kind in KINDS]
        out.append("# HELP pool_fence_seconds_total Segundos que cada backend passou sob fence "
                   "(amostra do laco de saude; dirty|drain|gpu_window).")
        out.append("# TYPE pool_fence_seconds_total counter")
        for (backend, kind) in rows:
            out.append(f"pool_fence_seconds_total{_lbl(backend=backend, fence=kind)} "
                       f"{self.seconds.get((backend, kind), 0.0):.3f}")
        out.append("# TYPE pool_fence_episodes_total counter")
        for (backend, kind) in rows:
            out.append(f"pool_fence_episodes_total{_lbl(backend=backend, fence=kind)} "
                       f"{self.episodes.get((backend, kind), 0)}")
        out.append("# TYPE pool_fence gauge")
        for (backend, kind) in rows:
            active = 1 if kind in (self.since.get(backend) or {}) else 0
            out.append(f"pool_fence{_lbl(backend=backend, fence=kind)} {active}")
        if self.episode_count:
            out.append("# HELP pool_fence_episode_seconds Duracao de cada episodio de fence "
                       "(so episodios ja fechados).")
            out.append("# TYPE pool_fence_episode_seconds histogram")
            for kind in sorted(self.episode_count):
                for b in EPISODE_BUCKETS:
                    le = "+Inf" if b == math.inf else str(b)
                    out.append(f"pool_fence_episode_seconds_bucket"
                               f"{_lbl(fence=kind, le=le)} {self.episode_bucket.get((kind, b), 0)}")
                out.append(f"pool_fence_episode_seconds_sum{_lbl(fence=kind)} "
                           f"{self.episode_sum.get(kind, 0.0):.3f}")
                out.append(f"pool_fence_episode_seconds_count{_lbl(fence=kind)} "
                           f"{self.episode_count.get(kind, 0)}")
        return out
