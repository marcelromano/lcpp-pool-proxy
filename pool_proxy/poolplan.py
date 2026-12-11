"""`GET /pool/plan` — "o que aconteceria se eu pedisse X agora", sem efeito nenhum (t2876).

Alavanca **L3** do estudo t2866 (F-727), inspirada no `Evictions()` do llama-swap
(`internal/router/router.go:82-88`, `fifo.go:279`): a decisao de despejo/troca e' um
**contrato de leitura**, para nao existir "decidi e nao conto".

O problema que isto resolve. Os planejadores do pool so' falam quando **decidem**, e decidir
muda estado: `gpu_windows.plan()` e' chamado de dentro do `tick()`/`submit`, o
`_rank_board`/`_victim_rank` escolhem placa e vitima **ao despachar**, e o
`preflight_setup_switch` responde "recusaria por que", nunca "o que seria escolhido". No
t2862 a troca `S-Q4 -> S-MIX` voltou `ok:false, error:null` em 2-6 ms e levou ~2 h de
plantao para achar o `blocked_starts` (um ticket `gpu-run` no par).

Regras deste modulo (os testes da t2876 fixam todas):

1. **A verdade continua sendo o `submit()`/`switch_setup()`.** Aqui so' se LE. Toda conta
   vem das MESMAS funcoes do caminho quente — `GpuWindows.plan_pure`/`_plan_candidates`,
   `_idle_return_scan`, `restore_due`, `_rank_board`, `_victim_rank`, `eviction_rank`,
   `board_accepts`, `_compatible_boards`, `_ctx_unreachable`, `pick_slot_for`,
   `preflight_setup_switch` via `_preflight_refusal`. Se o `/plan` divergir do despacho, o
   bug e' **daqui**: nao existe heuristica paralela neste arquivo.
2. **Nenhum efeito.** Nada de `tick()`, `note_demand()`, `switch_setup`, `mark_failure`,
   reserva de slot, `slotops`, cofre, contador, journal ou escrita de arquivo. O que le
   estado memoizado (`eligible`, `_board`, `_admission_ok`) reusa a conta do proprio
   scheduler (memo, nao decisao).
3. **`plan` e' previsao, e diz isso**: `dry_run: true` e `plan.action` no vocabulario do
   journal (`switch_setup`, `failover_on_demand`, `idle_return`, `none`), com o `reason`
   que o journal usaria.
4. **Erro como dado.** Produto desconhecido → `UnknownProduct` (HTTP 404); estado nao
   reconciliado → `PlanUnavailable` (HTTP 409, `computed_at: null`). Evidencia desconhecida
   continua desconhecida: aqui nao se inventa plano.

O que este arquivo **nao** faz (fora de escopo da t2876): plano de troca de **modo** de
engine (`ModeManager`), `dry_run` de save/restore de KV e qualquer `POST`.
"""
from __future__ import annotations

import time
from typing import Any

#: Caminho da rota; o middleware de chave (`http/endpoints.py::_client_auth`) trata este
#: caminho como o `/stats` (autenticado pela chave do pool, nao pela chave de dreno/setup).
PLAN_PATH = "/pool/plan"

#: Vocabulario de `plan.action` — o MESMO do journal (`log`/`last_switch.reason`).
ACTIONS = ("switch_setup", "failover_on_demand", "idle_return", "none")
REASON_FAILOVER = "gpu-window-failover-on-demand"
REASON_IDLE_RETURN = "gpu-window-idle-return"
REASON_RESTORE = "gpu-window-restore"


class UnknownProduct(LookupError):
    """Produto que o parque nao conhece (HTTP 404)."""

    def __init__(self, product: str, products: list[str]) -> None:
        self.product = product
        self.products = products
        super().__init__(f"produto desconhecido: {product}")


class PlanUnavailable(RuntimeError):
    """Estado que nao permite prever nada (HTTP 409): scheduler off ou nao reconciliado."""

    def __init__(self, message: str, *, reason: str = "unreconciled") -> None:
        self.reason = reason
        super().__init__(message)


# ---------------------------------------------------------------- vocabulario do estado
def known_products(scheduler) -> list[str]:
    """Produtos que o parque conhece: declarados em `units.products` + os dos placements."""
    produtos = {str(p) for p in getattr(scheduler.units_cfg, "products", {})}
    for mode in getattr(scheduler.units_cfg, "modes", {}).values():
        for pl in getattr(mode, "placements", ()):
            if pl.product:
                produtos.add(str(pl.product))
    return sorted(produtos)


def ticket_state(windows, units) -> str:
    """`held` | `none` | `unknown` para as unidades de um placement.

    `unknown` e' o fail-closed do `GpuWindows`: unidade fora de `rows` (nao configurada) ou
    fila ilegivel (`rows[u] is None`). Nunca se interpreta fila desconhecida como vazia.
    """
    if not windows.enabled:
        return "none"
    estados = set()
    for unit in units:
        if unit not in windows.rows:
            return "unknown"
        rows = windows.rows.get(unit)
        if rows is None:
            return "unknown"
        estados.add(bool(rows))
    if not estados:
        return "none"
    return "held" if any(estados) else "none"


def _reconciled(scheduler) -> bool:
    """Estado reconciliado o bastante para prever (`/stats` tambem le isto).

    Com janela `gpu-run` configurada exigimos o `GpuWindows.reconciled()` (primeira leitura
    completa das filas nativas); sem ela (`gpu_queue_sources` vazio) esse metodo responde
    sempre `False` por desenho, e a unica reconciliacao que existe e' a das placas — sem
    isso o `/plan` seria 409 para sempre num parque sem tickets, que seria mentira.
    """
    windows = scheduler.gpu_windows
    if windows.enabled and not windows.reconciled():
        return False
    if not scheduler.boards:
        return False
    return all(bool(getattr(b, "health_reconciled", False))
               for b in scheduler.boards.values())


# ------------------------------------------------------------------------ uma placa
def _board_for(scheduler, placement):
    """`(board, live)` — a placa VIVA do setup ativo, ou a de config (previsao)."""
    board = scheduler.boards.get(placement.backend)
    if board is not None and board.product != placement.product:
        board = None
    if board is not None:
        return board, True
    # A memo do `GpuWindows` (so' config: ctx/np/slots/termica) — nenhuma telemetria e
    # nenhuma escrita fora da propria memo.
    return scheduler.gpu_windows._board(placement), False


def _victims(scheduler, board, product: str) -> tuple[list[dict], dict | None, float]:
    """Vitimas candidatas no MESMO ranking do despacho + a escolhida + o custo de park.

    `BoardState.pick_slot_for(..., victim_rank=self._victim_rank(board))` e'
    `pick_slot_for` — puro — com o ranking de `eviction_rank` (t2520/t2589). Quando o slot
    escolhido esta' ocupado, o despejo acontece: `cost.park_s_est` e' o `virt.park_s` do
    snapshot estimado dessa sessao (o numero que o operador paga na troca de sessao).
    """
    virt = getattr(scheduler, "virt", None)
    rank = scheduler._victim_rank(board)
    escolhido = board.pick_slot_for("", victim_rank=rank)
    candidatas: list[dict] = []
    for slot in board.free_slot_ids():
        sid = board.slot_sessions.get(slot)
        if sid is None:
            continue
        nota = rank(slot) if callable(rank) else None
        if nota is None:
            continue                      # nao e' vitima agora (em voo/imovel/sem posse)
        candidatas.append({"slot": int(slot), "session_id": sid,
                           "tokens": int(board.slot_tokens.get(slot, 0) or 0),
                           "rank": list(nota)})
    candidatas.sort(key=lambda v: (tuple(v["rank"]), v["slot"]))
    vitima = None
    park_s = 0.0
    if escolhido is not None:
        sid = board.slot_sessions.get(escolhido)
        if sid is not None:
            tokens = int(board.slot_tokens.get(escolhido, 0) or 0)
            vitima = {"slot": int(escolhido), "session_id": sid, "tokens": tokens}
            if virt is not None:
                park_s = float(virt.park_s(virt.kv_bytes(tokens, product)))
    return candidatas, vitima, park_s


def _candidate(scheduler, placement, product: str, tokens: int, max_tokens: int,
               *, starts: bool) -> dict:
    """Uma placa candidata ao produto, com a elegibilidade E a chave de ranking do despacho."""
    windows = scheduler.gpu_windows
    board, live = _board_for(scheduler, placement)
    chave = scheduler._rank_board(board, product, tokens, max_tokens)
    candidatas, vitima, park_s = _victims(scheduler, board, product) if live else ([], None, 0.0)
    return {
        "backend": placement.backend,
        "product": placement.product,
        "model": placement.model or placement.product,
        "units": list(placement.units),
        "live": live,
        # `starts`: a troca para este setup teria de SUBIR esta placa (mesma chave do
        # `SetupMixin._switch_starts`) — e' onde o `blocked_starts` da janela morde.
        "starts": bool(starts),
        # `eligible`: o portao do `gpu_windows` (janela/engine/ctx/np/offload) — o mesmo que
        # `plan()` e `hold_ok` usam. `accepts`: o portao do DESPACHO (`board_accepts`:
        # status, ctx do pedido, folga de host); `None` sem placa viva para medir.
        "eligible": bool(windows.eligible(placement)),
        "why": windows.refusal(placement),
        "accepts": (bool(scheduler.board_accepts(board, product, tokens, max_tokens))
                    if live else None),
        "ticket": ticket_state(windows, placement.units),
        "rank": list(chave),
        "slots_free": int(board.slots_free),
        "ctx_max": int(board.ctx_max),
        "board": {"status": board.status.value,
                  "reason": board.unavailable_reason(),
                  "slots_total": int(board.slots_total),
                  "inflight": int(board.inflight)},
        "victims": candidatas,
        "victim": vitima,
        "cost": {"tokens": int(tokens), "max_tokens": int(max_tokens),
                 "service_s": round(float(chave[2]), 3),
                 "park_s_est": round(park_s, 3)},
    }


# ------------------------------------------------------------------- admissao prevista
def _admission(scheduler, windows, product: str, tokens: int, max_tokens: int,
               *, hold: bool) -> dict:
    """O que o `submit()` faria: lease, fila, espera da troca ou recusa — e por que.

    Espelha a ordem EXATA do `QueueMixin.submit` (`gpu_windows` -> ctx -> fila) e a escolha
    do `_choose_dispatch` (`min(_rank_board)` entre as `_compatible_boards` + `pick_slot_for`
    com `victim_rank`) para um pedido NOVO (sem afinidade/sessao anterior).
    """
    saida: dict[str, Any] = {"outcome": "unknown", "backend": None, "slot": None,
                             "reason": None, "detail": None, "retry_after_s": None}
    disponivel = product in windows.available_products(tokens + max_tokens)
    janela = windows.enabled and windows.active and not disponivel
    if janela and not hold:
        saida.update(outcome="refuse", reason="gpu_window",
                     detail=scheduler.product_board_reason(product),
                     retry_after_s=windows.retry_after())
        return saida
    motivo_ctx = scheduler._ctx_unreachable(product, tokens, max_tokens)
    if motivo_ctx:
        saida.update(outcome="refuse", reason="ctx_insufficient", detail=motivo_ctx)
        return saida
    compativeis = scheduler._compatible_boards(product, tokens, max_tokens)
    if compativeis:
        board = min(compativeis, key=lambda b: scheduler._rank_board(
            b, product, tokens, max_tokens))
        slot = board.pick_slot_for("", victim_rank=scheduler._victim_rank(board))
        if slot is not None:
            saida.update(outcome="lease", backend=board.backend, slot=int(slot))
            return saida
        saida.update(outcome="queue", backend=board.backend,
                     reason=scheduler._blocked_reason(board, "") or "sem slot agora")
        return saida
    if janela:
        saida.update(outcome="hold", reason="gpu_window",
                     detail=scheduler.product_board_reason(product),
                     retry_after_s=windows.retry_after())
        return saida
    saida.update(outcome="queue", reason="nenhuma placa compativel agora",
                 detail=scheduler.product_board_reason(product))
    return saida


# ------------------------------------------------------------------ previsao de troca
def _requested_setup_plan(scheduler, target: str, reason: str) -> dict:
    """Previsao do `POST /pool/setup` para `target` (preflight puro, F-719)."""
    modes = scheduler.units_cfg.modes
    if target not in modes:
        return {"action": "none", "to": None, "reason": "unknown_setup",
                "status": 400, "message": f"setup desconhecido: {target}",
                "retry_after_s": None, "modes": sorted(modes)}
    if scheduler.switching is not None:
        return {"action": "none", "to": None, "reason": "switching", "status": 409,
                "message": f"troca em andamento para {scheduler.switching}",
                "retry_after_s": None}
    if target == scheduler.setup:
        return {"action": "none", "to": target, "reason": "already_active", "status": 200,
                "message": "", "retry_after_s": None}
    recusa = scheduler._preflight_refusal(target, reason)
    if recusa is not None:
        return {"action": "none", "to": target, "reason": recusa.reason,
                "status": int(recusa.status), "message": recusa.message,
                "retry_after_s": float(recusa.retry_after)}
    return {"action": "switch_setup", "to": target, "reason": reason, "status": 202,
            "message": "", "retry_after_s": None}


def _auto_plan(scheduler, windows, product: str, *, hold: bool,
               disponivel: bool, blocked_by: list[str]) -> dict:
    """A troca que o worker tomaria para ESTE produto (mesma ordem do `tick()`).

    `blocked_by` sao os motivos de recusa das placas do produto no setup ATIVO
    (`gpu_windows.refusal`) — e' o que transforma "none" numa frase util quando nada vai
    mudar ("engine fora", "ctx", "np").
    """
    if scheduler.switching is not None:
        return {"action": "none", "to": None, "reason": "switching"}
    if not windows.enabled:
        return {"action": "none", "to": None,
                "reason": "product_available" if disponivel else "gpu_windows_disabled"}
    if windows.fine_active:
        # t2318: medida fina em qualquer CT nao autoriza troca (isolamento).
        return {"action": "none", "to": None, "reason": "fine_window"}
    if windows.active:
        # 1) failover sob demanda: so' com demanda (o `submit` real chama `note_demand`).
        pure = windows.plan_pure(product)
        demanda = windows.demand_pending(product) or hold
        if pure["target"] and demanda:
            return {"action": "failover_on_demand", "to": pure["target"],
                    "reason": REASON_FAILOVER, "sacrificed": pure["sacrificed"]}
        # 2) volta por ociosidade (as vitimas de um deslocamento pago pedem a placa).
        # O `submit` real chama `tick`, que registra a demanda do produto SEM placa antes
        # de perguntar — por isso o pedido hipotetico entra aqui quando `disponivel` e'
        # falso (e so' com `hold_s` > 0, senao nem a demanda real e' registrada).
        idle = windows._idle_return_scan(hypothetical=product if not disponivel else None)
        if idle is not None:
            return {"action": "idle_return", "to": idle[0], "reason": REASON_IDLE_RETURN,
                    "displacer": idle[1], "victims": list(idle[2])}
        if scheduler.clock() < windows.next_switch_at:
            return {"action": "none", "to": None, "reason": "switch_backoff"}
        if disponivel:
            return {"action": "none", "to": None, "reason": "product_available"}
        why = list(pure["why"]) or list(blocked_by)
        if pure["target"] and not demanda:
            why.insert(0, "no_demand_hold")
        return {"action": "none", "to": None,
                "reason": (why[0] if why else "no_candidate"), "why": why}
    # 3) janela fechada: a volta pos-janela (`gpu-window-restore`) com a histerese.
    alvo = windows.restore_due()
    if alvo:
        return {"action": "switch_setup", "to": alvo, "reason": REASON_RESTORE}
    if disponivel:
        return {"action": "none", "to": None, "reason": "product_available"}
    return {"action": "none", "to": None,
            "reason": (blocked_by[0] if blocked_by else "no_candidate"),
            "why": list(blocked_by)}


# ---------------------------------------------------------------------------- retrato
def build(scheduler, *, product: str, backend: str | None = None,
          setup: str | None = None, tokens: int = 0, max_tokens: int = 512,
          reason: str = "manual", computed_at: str | None = None) -> dict[str, Any]:
    """Retrato read-only do plano para `product` (o corpo do `GET /pool/plan`).

    Levanta `UnknownProduct` (produto ou backend inexistente) e `PlanUnavailable` (scheduler
    desligado, ou estado nao reconciliado) — os dois viram 404/409 no handler, com
    `computed_at: null` no 409 (nada foi previsto).
    """
    if scheduler is None or not getattr(getattr(scheduler, "units_cfg", None), "modes", None):
        raise PlanUnavailable("scheduler de unidades desligado (units.scheduler)",
                              reason="disabled")
    produto = str(product or "")
    produtos = known_products(scheduler)
    if produto not in produtos:
        raise UnknownProduct(produto, produtos)
    windows = scheduler.gpu_windows
    if not _reconciled(scheduler):
        raise PlanUnavailable(
            "estado nao reconciliado (primeira leitura das filas nativas/placas pendente); "
            "evidencia desconhecida continua desconhecida", reason="unreconciled")
    tokens = max(0, int(tokens))
    max_tokens = max(0, int(max_tokens))
    pedido_setup = str(setup) if setup else None
    if pedido_setup is not None and pedido_setup not in scheduler.units_cfg.modes:
        raise UnknownProduct(f"setup:{pedido_setup}", sorted(scheduler.units_cfg.modes))
    filtro = str(backend) if backend else None
    if filtro is not None and filtro not in {
            pl.backend for mode in scheduler.units_cfg.modes.values()
            for pl in mode.placements}:
        raise UnknownProduct(f"backend:{filtro}", sorted({
            pl.backend for mode in scheduler.units_cfg.modes.values()
            for pl in mode.placements}))
    hold = windows.hold_pure(produto)
    disponivel = produto in windows.available_products(tokens + max_tokens)
    # Por que o produto esta' recusado no setup ATIVO: o portao do `gpu_windows` (janela,
    # engine, ctx, np, offload) e a propria placa (saude/dreno). E' a frase que o `plan`
    # devolve quando nada vai mudar.
    motivos: set[str] = set()
    for pl in scheduler.placements_for_setup(scheduler.setup):
        if pl.product != produto:
            continue
        recusa = windows.refusal(pl)
        if recusa:
            motivos.add(recusa)
        board = scheduler.boards.get(pl.backend)
        if board is not None and board.product == produto:
            motivo_placa = board.unavailable_reason()
            if motivo_placa:
                motivos.add(motivo_placa)
    blocked_by = sorted(motivos)

    # Candidatas do setup AVALIADO: o pedido (`?setup=`) ou o efetivo agora.
    avaliado = pedido_setup or scheduler.setup
    inicia = set()
    if pedido_setup and pedido_setup != scheduler.setup:
        inicia = {(pl.product, pl.backend, tuple(pl.units))
                  for pl in scheduler._switch_starts(scheduler.setup, pedido_setup)}
    candidatos = [
        _candidate(scheduler, pl, produto, tokens, max_tokens,
                   starts=(pl.product, pl.backend, tuple(pl.units)) in inicia)
        for pl in scheduler.placements_for_setup(avaliado)
        if pl.product == produto and (filtro is None or pl.backend == filtro)
    ]
    candidatos.sort(key=lambda c: (not c["eligible"], tuple(c["rank"])))

    recusas: dict[str, dict] = {}
    for pl in scheduler.placements_for_setup(scheduler.setup):
        if filtro is not None and pl.backend != filtro:
            continue
        recusas[pl.backend] = {"product": pl.product,
                               "eligible": bool(windows.eligible(pl)),
                               "refusal": windows.refusal(pl),
                               "ticket": ticket_state(windows, pl.units)}

    if pedido_setup is not None:
        plano = _requested_setup_plan(scheduler, pedido_setup, reason)
    else:
        plano = _auto_plan(scheduler, windows, produto, hold=hold,
                           disponivel=disponivel, blocked_by=blocked_by)
    ecossistema = {"enabled": windows.enabled, "active": windows.active,
                   "fine_active": windows.fine_active,
                   "retry_after_s": windows.retry_after() if windows.enabled else None,
                   "return_setup": windows.return_setup,
                   "clear_since_s": (None if windows.clear_since is None
                                     else round(windows.clear_since, 3)),
                   "next_switch_at_s": round(windows.next_switch_at, 3),
                   "displaced": {p: list(v) for p, v in sorted(windows.displaced.items())}}
    demanda = {"holds": hold, "hold_s": float(windows.cfg.gpu_window_demand_hold_s),
               "demand_s": windows.demand_snapshot(),
               "idle_s": {p: round(i, 1) for p, i in
                          ((p, windows._idle_s(p)) for p in sorted(windows.last_use))
                          if i is not None}}
    corpo = {
        "dry_run": True,
        # A verdade e' o `submit()`; este corpo e' a previsao, com o vocabulario do journal.
        "product": produto,
        "setup": scheduler.setup,
        "setup_evaluated": avaliado,
        "declared": scheduler.units_cfg.default_mode,
        "requested": {"setup": pedido_setup, "backend": filtro, "tokens": tokens,
                      "max_tokens": max_tokens, "reason": reason},
        "candidates": candidatos,
        "refusals": recusas,
        "admission": _admission(scheduler, windows, produto, tokens, max_tokens, hold=hold),
        "plan": plano,
        "switching": scheduler.switching,
        "on_demand": demanda,
        "gpu_window": ecossistema,
        "computed_at": computed_at or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    return corpo
