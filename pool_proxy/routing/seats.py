"""t2720/F-591 — admissao por ASSENTO (P3 da auditoria TRT-LLM, `work/t2715` §4.6).

O que o P3 copia do TRT-LLM (`features/disagg-serving.md:358`): o orquestrador conta
**assento** (`max_requests_per_server = max_batch_size x PP x TP`), segura o pedido na
ordem ate' haver assento e limita a espera por um teto **derivado do custo da
infraestrutura**, nao arbitrado.

No nosso caso o assento e' o **slot da engine**: `np` declarado no backend, conferido
contra o `n_slots` do `/props` quando o scheduler tem a leitura (`units.py`). O pool ja'
segura `np` pedidos por backend (`BackendState.sem`); o que faltava — e o que este modulo
acrescenta — e' o resto do P3:

1. **assento visivel**: quantos existem, quantos estao em uso e quantos estao livres por
   backend, em `/stats.seats` e nas gauges `pool_seats_*`. Antes so' o `/pool/slots` do
   scheduler (que depende de `units.enabled` e de leitura de `/slots`) respondia isso;
2. **teto de espera derivado do custo real** (`ceiling_s`): o menor entre o prefill frio
   que o cliente pagaria se desistisse (`prompt / prefill_tps` do proprio backend), o
   `spill_after_s` (o ponto em que o pool ja' prefere transbordar) e o **custo medido** de
   uma troca de setup (`observe_switch`, alimentado por `scheduler_setup_switch_seconds`).
   Nada de numero magico: cada parcela e' um custo que o parque mede. O teto vale para as
   duas esperas do caminho: o prazo da **fila global** (`ceiling_for_pool`, no lugar do
   `interactive_timeout_s` de 240 s) e o prazo do **assento** (`admit_timeout`, que o
   `pool.acquire` ja' impoe em `np`);
3. **`503 kv_capacity_error` = assento PERDIDO**, nao erro de cliente: conta em
   `pool_seat_lost_total{backend}` e, **quando ha espera viavel** (existe assento livre ou
   estimativa de fila dentro do teto), autoriza **uma** retentativa — `max_attempts()`.
   Sem espera viavel a resposta de hoje continua sendo a resposta certa;
4. **flag**: `settings.admission_by_seat` (default **false**). Desligada, `ceiling_s` e'
   `None`, `viable()` e' `False` e nada muda no caminho do pedido: o pool continua com
   `queue_timeout_s`/`spill_after_s` e devolvendo o 503 do engine na primeira recusa.

Fronteira: nada aqui abre socket, le relogio de parede ou conhece `aiohttp` (`routing/`,
regra do `clock.py`). O modulo **conta e decide**; quem espera e' quem chama.
"""
from __future__ import annotations

import logging

log = logging.getLogger("pool_proxy.router")

#: Resultados de uma espera por assento (`pool_seat_waits_total{result}`). Forma estavel:
#: os tres aparecem em zero inclusive, como o `HISTORY_REASONS` do cofre.
WAIT_OK, WAIT_TIMEOUT, WAIT_REFUSED = "ok", "timeout", "refused"


def _num(value, default=0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out


class SeatBook:
    """Conta assentos por backend e decide se a espera por um deles e' viavel (t2720)."""

    def __init__(self, settings, *, clock=None) -> None:
        self.settings = settings
        self.enabled = bool(getattr(settings, "admission_by_seat", False))
        self.min_s = max(0.0, _num(getattr(settings, "admission_seat_min_s", 1.0), 1.0))
        self.max_s = max(self.min_s, _num(getattr(settings, "admission_seat_max_s", 120.0), 120.0))
        self.retries = max(0, int(getattr(settings, "admission_seat_retries", 1) or 0))
        #: Custo declarado de uma troca de setup (0 = nao declarado). O valor MEDIDO entra
        #: por `observe_switch` e vence o declarado, porque e' o que o parque pagou.
        self.switch_s = max(0.0, _num(getattr(settings, "admission_seat_switch_s", 0.0), 0.0))
        self._clock = clock
        self.waits: dict[tuple[str, str], int] = {}
        self.lost: dict[str, int] = {}
        self.wait_sum: dict[str, float] = {}
        self.wait_count: dict[str, int] = {}
        self.last_ceiling: dict[str, float] = {}
        self.refusals = 0

    # -- contagem ------------------------------------------------------
    @staticmethod
    def seats_of(st) -> int:
        """Assentos do backend: `np` da config (o `n_slots` da engine quando conhecido)."""
        try:
            return max(1, int(getattr(getattr(st, "cfg", None), "np", 1) or 1))
        except (TypeError, ValueError):
            return 1

    @staticmethod
    def used_of(st) -> int:
        """Assentos em uso = pedidos que ja' passaram pelo semaforo (`np` permissoes)."""
        try:
            return max(0, int(getattr(st, "inflight", 0) or 0))
        except (TypeError, ValueError):
            return 0

    def board_seats(self, scheduler) -> dict[str, dict]:
        """Visao do scheduler (quando existe): `slots_total` vem do `/props` da engine."""
        out: dict[str, dict] = {}
        boards = getattr(scheduler, "boards", None) or {}
        for name, board in getattr(boards, "items", lambda: [])():
            total = getattr(board, "slots_total", 0) or 0
            if not total:
                continue
            out[str(name)] = {"seats": int(total),
                              "used": int(getattr(board, "slots_occupied", 0) or 0),
                              "free": int(getattr(board, "slots_free", 0) or 0)}
        return out

    # -- custo real do teto -------------------------------------------
    def observe_switch(self, seconds: float) -> None:
        """Guarda o custo MEDIDO de uma troca de setup concluida (`F-240`)."""
        valor = _num(seconds)
        if valor <= 0:
            return
        self.switch_s = valor if self.switch_s <= 0 else (0.7 * self.switch_s + 0.3 * valor)

    def ceiling_s(self, st, info) -> float | None:
        """Teto de espera por assento, derivado do custo real (None com a flag desligada).

        Componentes, todos custos que o parque mede:

        * **prefill frio do prompt neste backend** (`fresh / prefill_tps`): e' o que o
          cliente paga se a espera nao valer a pena — esperar mais do que isso e' pior que
          refazer o prefill em outro lugar;
        * **`spill_after_s`**: a espera ESTIMADA a partir da qual o pool ja' prefere
          transbordar/spill (contrato atual, nao um numero novo);
        * **custo da troca de setup** (`switch_s`): medido (74-118 s no parque) ou declarado
          por `admission_seat_switch_s`; esperar mais que uma troca de setup e' pior que
          trocar de configuracao.

        O teto e' o **menor** deles (o mais previsivel, como manda a auditoria), preso a
        `[admission_seat_min_s, admission_seat_max_s]`.
        """
        if not self.enabled:
            return None
        c = getattr(st, "cfg", None)
        teto = self.max_s
        prefill_tps = _num(getattr(c, "prefill_tps", 0.0))
        tokens = int(getattr(info, "est_prompt_tokens", 0) or 0)
        reuse = 0
        try:
            reuse = int(getattr(info, "reuse", {}).get(getattr(c, "name", ""), 0) or 0)
        except (AttributeError, TypeError, ValueError):
            reuse = 0
        fresco = max(0, tokens - reuse)
        if prefill_tps > 0 and fresco > 0:
            teto = min(teto, fresco / prefill_tps)
        spill = _num(getattr(self.settings, "spill_after_s", 0.0))
        if spill > 0:
            teto = min(teto, spill)
        if self.switch_s > 0:
            teto = min(teto, self.switch_s)
        teto = max(self.min_s, min(self.max_s, teto))
        self.last_ceiling[str(getattr(c, "name", ""))] = round(teto, 3)
        return teto

    def admit_timeout(self, st, info, base: float | None) -> float | None:
        """Prazo de espera por assento = o menor entre o prazo de hoje e o teto derivado."""
        teto = self.ceiling_s(st, info)
        if teto is None:
            return base
        if base is None:
            return teto
        return max(1e-3, min(float(base), teto))

    def ceiling_for_pool(self, pool, info, exclude=frozenset()) -> float | None:
        """Teto do pedido antes de haver backend: o **menor** teto entre os elegiveis.

        E' o prazo da fila global com a flag ligada (P3: "espera na fila com teto derivado
        do custo real"): esperar mais do que o custo de servir o pedido em outro lugar nao
        paga. `None` = nenhum backend elegivel (o `submit` decide sozinho, como hoje) ou
        flag desligada.
        """
        if not self.enabled or pool is None:
            return None
        try:
            candidatos = pool._eligible(info, set(exclude))
        except Exception:                                  # noqa: BLE001
            return None
        tetos = [t for t in (self.ceiling_s(st, info) for st in candidatos) if t is not None]
        return min(tetos) if tetos else None

    # -- assento perdido / espera viavel -------------------------------
    def estimate_wait_s(self, pool, info, exclude) -> float | None:
        """Menor espera ESTIMADA (`wait_est`) entre os backends elegiveis fora de `exclude`.

        `None` = nenhum backend capaz de servir o pedido agora: sem candidato nao existe
        "espera viavel" e a recusa do engine volta ao cliente como hoje.
        """
        if pool is None:
            return None
        try:
            candidatos = pool._eligible(info, set(exclude))  # o mesmo filtro do roteamento
        except Exception:                                  # noqa: BLE001 - conta, nunca quebra
            return None
        estimativas = []
        for st in candidatos:
            try:
                estimativas.append(float(st.wait_est()))
            except Exception:                              # noqa: BLE001
                continue
        return min(estimativas) if estimativas else None

    def viable(self, st, info, wait_s: float | None, *, spent_s: float = 0.0) -> bool:
        """Ha espera viavel dentro do teto? (assento livre agora ou fila estimada no teto)."""
        if not self.enabled:
            return False
        teto = self.ceiling_s(st, info)
        if teto is None:
            return False
        restante = teto - max(0.0, _num(spent_s))
        if restante <= 0:
            return False
        if self.used_of(st) < self.seats_of(st):
            return True
        return wait_s is not None and _num(wait_s) <= restante

    def max_attempts(self) -> int:
        """Tentativas totais do despacho: 1 = comportamento de hoje (flag desligada)."""
        return 1 if not self.enabled else 1 + self.retries

    # -- metricas ------------------------------------------------------
    def note_wait(self, backend: str, seconds: float, result: str) -> None:
        nome = str(backend or "")
        self.waits[(nome, str(result))] = self.waits.get((nome, str(result)), 0) + 1
        if result == WAIT_OK:
            self.wait_sum[nome] = self.wait_sum.get(nome, 0.0) + max(0.0, _num(seconds))
            self.wait_count[nome] = self.wait_count.get(nome, 0) + 1

    def note_lost(self, backend: str) -> None:
        """`503 kv_capacity_error` do engine = assento perdido (nunca erro do cliente)."""
        nome = str(backend or "")
        self.lost[nome] = self.lost.get(nome, 0) + 1
        self.refusals += 1

    # -- superficies de leitura ---------------------------------------
    def snapshot(self, states, scheduler=None) -> dict:
        """Bloco `seats` do `/stats`: forma estavel, zeros inclusive (disciplina do cofre)."""
        boards = self.board_seats(scheduler)
        backends: dict[str, dict] = {}
        for name, st in sorted(getattr(states, "items", lambda: [])()):
            board = boards.get(str(name))
            seats = board["seats"] if board else self.seats_of(st)
            used = board["used"] if board else min(seats, self.used_of(st))
            backends[str(name)] = {
                "seats": int(seats),
                "used": int(used),
                "free": int(max(0, seats - used)),
                "source": "props" if board else "config",
                "waits_ok": int(self.waits.get((str(name), WAIT_OK), 0)),
                "waits_timeout": int(self.waits.get((str(name), WAIT_TIMEOUT), 0)),
                "refusals_lost": int(self.lost.get(str(name), 0)),
                "last_ceiling_s": self.last_ceiling.get(str(name)),
            }
        for name, board in boards.items():          # placa no scheduler sem estado no pool
            backends.setdefault(name, {"seats": board["seats"], "used": board["used"],
                                       "free": board["free"], "source": "props",
                                       "waits_ok": 0, "waits_timeout": 0,
                                       "refusals_lost": int(self.lost.get(name, 0)),
                                       "last_ceiling_s": self.last_ceiling.get(name)})
        return {
            "enabled": bool(self.enabled),
            "min_s": self.min_s,
            "max_s": self.max_s,
            "retries": self.retries,
            "switch_s": round(self.switch_s, 3),
            "lost_total": int(self.refusals),
            "refused_total": int(sum(v for (_, r), v in self.waits.items() if r == WAIT_REFUSED)),
            "backends": backends,
        }

    def prometheus(self, states, scheduler=None) -> str:
        """Series do assento (gauges por backend + contadores de espera/recusa).

        Forma estavel, zeros inclusive — a disciplina do `HISTORY_REASONS` do cofre: cada
        backend aparece em TODAS as series mesmo sem nenhum evento, senao o alerta
        (`pp_alert`) ve a serie nascer so' quando ja' e' tarde.
        """
        snap = self.snapshot(states, scheduler)
        nomes = sorted(set(snap["backends"]) | {b for (b, _r) in self.waits} | set(self.lost))
        resultados = (WAIT_OK, WAIT_TIMEOUT, WAIT_REFUSED)
        linhas = [
            "# TYPE pool_admission_by_seat gauge",
            f"pool_admission_by_seat {int(bool(self.enabled))}",
            "# TYPE pool_seats_total gauge",
        ]
        for nome in nomes:
            info = snap["backends"].get(nome) or {}
            linhas.append(f'pool_seats_total{{backend="{_esc(nome)}"}} {int(info.get("seats") or 0)}')
        linhas.append("# TYPE pool_seats_used gauge")
        for nome in nomes:
            info = snap["backends"].get(nome) or {}
            linhas.append(f'pool_seats_used{{backend="{_esc(nome)}"}} {int(info.get("used") or 0)}')
        linhas.append("# TYPE pool_seats_free gauge")
        for nome in nomes:
            info = snap["backends"].get(nome) or {}
            linhas.append(f'pool_seats_free{{backend="{_esc(nome)}"}} {int(info.get("free") or 0)}')
        linhas.append("# TYPE pool_seat_lost_total counter")
        for nome in nomes:
            linhas.append(f'pool_seat_lost_total{{backend="{_esc(nome)}"}} '
                          f'{int(self.lost.get(nome, 0))}')
        linhas.append("# TYPE pool_seat_waits_total counter")
        for nome in nomes:
            for resultado in resultados:
                linhas.append(f'pool_seat_waits_total{{backend="{_esc(nome)}",'
                              f'result="{resultado}"}} {int(self.waits.get((nome, resultado), 0))}')
        linhas.append("# TYPE pool_seat_wait_seconds summary")
        for nome in nomes:
            linhas.append(f'pool_seat_wait_seconds_sum{{backend="{_esc(nome)}"}} '
                          f'{self.wait_sum.get(nome, 0.0):.6f}')
            linhas.append(f'pool_seat_wait_seconds_count{{backend="{_esc(nome)}"}} '
                          f'{self.wait_count.get(nome, 0)}')
        return "\n".join(linhas) + "\n"


def _esc(value) -> str:
    return str(value).replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")
