"""Fila global, prioridade, fairness e despacho (RESTRUCTURE §4 S7).

`Priority`, `QueuedRequest`, `AdmissionLease` e as recusas de backpressure; o
`QueueMixin` mantem a fila, o despacho e o ciclo de vida do lease.
"""

from __future__ import annotations
import asyncio
import logging
import uuid
from dataclasses import dataclass
from enum import IntEnum
from typing import TYPE_CHECKING
from ..clock import SystemClock
from ..virtual_slots import VirtualSlotRefused, eviction_rank, victim_block
from .boards import BoardState, BoardStatus, CtxUnreachable  # noqa: F401 (reexport)
from .layout import blob_provenance, layout_gate
from .migration import MigrationOutcome, MigrationPlan, MigrationResult, MigrationTrigger, check_v4_compatibility
from .migrate_econ import econ_execute_migration, econ_saturated
from .dispatch_ops import DispatchOpsMixin
from .pressure import choose_pressure, note_observed_decode, prefer_cache_dispatch
from .victimwait import VictimWaitMixin

if TYPE_CHECKING:
    from . import GlobalScheduler

log = logging.getLogger("pool_proxy.scheduler")

#: t2589: motivo registrado no pedido quando ha slot livre na placa mas nenhum e' despejavel
#: agora. Sai no `QueueTimeoutError` (e daí no corpo do 503 + `X-Pool-Reason`).
NO_VICTIM_REASON = "sessoes virtuais: sem vitima ociosa para despejar"


# t2318 (adendo do dono): trocas de setup autorizadas a atravessar uma janela nativa. O
# `blocked_starts` continua sendo filtrado: a placa com ticket NUNCA sobe engine.
GPU_WINDOW_SWITCH_REASONS = ("gpu-window-failover", "gpu-window-failover-on-demand",
                             "gpu-window-idle-return")



class Priority(IntEnum):
    INTERACTIVE = 0
    AGENTIC_BATCH = 1



class BackpressureReject(RuntimeError):
    """Fila global cheia: cliente recebe 503 com Retry-After explicito (sem erro 500).

    t2395 (F-051 sug. 4): carrega o motivo REAL em `reason`, que o 503 de admissao publica
    no corpo e no header `X-Pool-Reason`. Antes, `absent (engine_not_on_gpu)` era
    respondido como "sem placement fora da janela gpu-run; ETA 1200s" — 8,5 min de
    diagnostico errado na t2393 (§4).
    """

    def __init__(self, message: str = "", *, reason: str = "",
                 retry_after_s: float | None = None) -> None:
        self.reason = reason
        if retry_after_s is not None:
            self.retry_after_s = retry_after_s
        super().__init__(message)



class WindowUnavailable(BackpressureReject):
    def __init__(self, product: str, retry_after_s: int, detail: str = ""):
        self.retry_after_s = retry_after_s
        self.product = product
        self.detail = detail
        msg = f"{product}: sem placement fora da janela gpu-run"
        if detail:
            msg += f" ({detail})"
        super().__init__(msg + f"; ETA {retry_after_s}s",
                         reason=(f"gpu_window:{detail}" if detail else "gpu_window"))



class QueueTimeoutError(TimeoutError):
    """Tempo maximo na fila global excedido antes de conseguir admissao."""


class CtxUnreachable(BackpressureReject):
    """O setup ativo serve o produto, mas NENHUMA placa dele aceita este contexto (t2689).

    Sem esta recusa o pedido ficava na fila global o prazo inteiro (`interactive_timeout_s`,
    240 s na viva) e saia como `timeout na fila global` **sem motivo**: nenhuma placa podia
    adotar um pedido de 17 317 tokens num setup cujo slot tem 16 384 (incidente de 04/12,
    Inkling nas AMD). Recusar na hora com `X-Pool-Reason: ctx_insufficient` diz ao cliente e
    ao operador a verdade que o timeout escondia — o pedido NAO vai entrar por esperar.
    """

    def __init__(self, message: str, *, retry_after_s: int = 60) -> None:
        self.retry_after_s = retry_after_s
        super().__init__(message, reason="ctx_insufficient")



@dataclass
class QueuedRequest:
    request_id: str
    session_id: str
    product: str
    prompt_tokens: int
    max_tokens: int
    priority: Priority
    enqueued_at: float
    deadline: float
    allow_cold_fallback: bool | None
    future: asyncio.Future["AdmissionLease"]
    exclude: frozenset[str] = frozenset()
    no_kv_persist: bool = False
    require_cache_n: bool = False
    enq_seq: int = 0
    dispatched: bool = False
    cancelled: bool = False
    # t2198: motivo (ex.: troca automatica de setup falhou) para a mensagem do 503.
    blocked_reason: str = ""
    victim_wait_until: float = 0.0     # F-687/t2835: espera por vitima (victimwait.py)
    not_before: float = 0.0
    pressure_decision: tuple | None = None
    econ_decision: dict | None = None



@dataclass
class AdmissionLease:
    """Permissao emitida pelo ``GlobalScheduler`` para executar 1 turno numa placa/slot."""
    scheduler: "GlobalScheduler"
    request_id: str
    session_id: str
    board: str
    slot: int
    product: str
    model: str
    migrated: bool = False
    migration_result: MigrationResult | None = None
    cache_reuse_tokens: int = 0
    cold_fallback_reason: str = ""
    econ_decision: dict | None = None
    # t2196: prazo (relogio do scheduler) que o pedido ja tinha na fila global. Com
    # `permit_wait: deadline` a espera pelo permit do backend usa `remaining()` como teto.
    deadline: float = 0.0
    _released: bool = False

    def remaining(self) -> float | None:
        """Segundos ate o prazo da fila global (None = lease sem prazo, ex. testes)."""
        if not self.deadline:
            return None
        return max(0.0, float(self.deadline) - float(self.scheduler.clock()))

    def release(self) -> None:
        if not self._released:
            self._released = True
            self.scheduler.release_lease(self)

    def __enter__(self) -> "AdmissionLease":
        return self

    def __exit__(self, *exc) -> None:
        self.release()



class QueueMixin(DispatchOpsMixin, VictimWaitMixin):
    """Parte de `GlobalScheduler` dona da **fila global** (S7).

Prioridade e anti-starvation, afinidade/fairness na escolha da placa, admissao,
supressao de duplicata, backpressure, despacho e liberacao do lease. As decisoes
(`_choose_dispatch`, `_rank_board`) sao funcoes de dados e rodam com relogio virtual
sem servidor HTTP."""

    def _product_prefer(self, product: str) -> list[str]:
        pcfg = self.units_cfg.products.get(product)
        return list(pcfg.prefer) if pcfg else []

    def _rank_board(self, board: BoardState, product: str, prompt_tokens: int, max_tokens: int,
                    reuse: int = 0) -> tuple:
        prefer = self._product_prefer(product)
        orders = [prefer.index(u) for u in board.units if u in prefer]
        pref_rank = min(orders) if orders else len(prefer)
        est_s = board.est_service_s(prompt_tokens, max_tokens, reuse_tokens=reuse)
        return (-reuse, pref_rank, est_s, -board.slots_free, board.backend)

    def _snapshot_origin_slot(self, board: BoardState, session_id: str) -> int | None:
        """Slot em que o snapshot v4 desta sessao foi gravado NESTA placa (t2520 #2b).

        Serve so' para nao mover sessao de slot sem ganho: entre slots vazios, o pool
        restaura no mesmo slot de origem (o endereco que o snapshot descreve). Placa
        diferente/snapshot ausente -> `None` (comportamento anterior).
        """
        rec = self.vault.get(session_id)
        snap = getattr(rec, "v4_snapshot", None)
        if not isinstance(snap, dict):
            return None
        if snap.get("origin") and snap.get("origin") != board.backend:
            return None
        try:
            return int(snap.get("slot"))
        except (TypeError, ValueError):
            return None

    def _blocked_reason(self, board: BoardState, session_id: str) -> str:
        """Por que o pedido nao entrou AGORA nesta placa (texto do timeout da fila).

        t2589: o `QueueTimeoutError` passa a dizer se o pool estava cheio de sessoes em voo
        ou apenas sem vitima despejavel — antes as duas causas saiam como `timeout na fila
        global`, e o journal/`X-Pool-Reason` nao distinguiam "esperando a GPU" de "travado
        por posse divergente".
        """
        if not self.virt.applies(board.backend, board.product):
            return ""
        livre = board.free_slot_ids()
        if not livre:
            return "sessoes virtuais: todos os slots em uso"
        motivos = []
        for slot in sorted(livre):
            sid = board.slot_sessions.get(slot)
            if sid is None:
                return NO_VICTIM_REASON
            block = victim_block(self.virt.get(sid), set(), set(self._inflight_sessions))
            motivos.append(block or "ociosa")
        if "ociosa" in motivos:
            return NO_VICTIM_REASON
        return "sessoes virtuais: sem vitima ociosa (" + ",".join(sorted(set(motivos))) + ")"

    def _compatible_boards(
        self, product: str, prompt_tokens: int, max_tokens: int,
        exclude: frozenset[str] = frozenset(),
    ) -> list[BoardState]:
        return [
            b for b in self.boards.values()
            if b.backend not in exclude
            and self.board_accepts(b, product, prompt_tokens, max_tokens)
            and b.slots_free > 0 and not getattr(b, "checkpointing", False)
        ]

    @staticmethod
    def _ctx_outgrown(board: BoardState, q: QueuedRequest) -> bool:
        """A recusa desta placa para este pedido e' de CONTEXTO (t2616/C11)?

        Só responde `True` quando a placa esta' AVAILABLE, serve o produto e o unico motivo e'
        `prompt + max_tokens > ctx_max`: saude/drenagem tem desfecho proprio (`DRAIN`,
        `BOARD_DOWN`, fila) e o `ctx` e' o que autoriza migrar QUENTE na hora, sem esperar
        `migration_saturation_wait_s` — o KV da sessao cabe na outra placa.
        """
        if board.status != BoardStatus.AVAILABLE or board.product != q.product:
            return False
        if not board.ctx_max:
            return False
        return int(q.prompt_tokens) + int(q.max_tokens) > int(board.ctx_max)

    def _choose_dispatch(self, now: float) -> tuple[QueuedRequest, BoardState, int, bool, MigrationTrigger | None] | None:
        """Escolhe o proximo pedido + placa/slot garantindo prioridade, fairness e afinidade."""
        active = [q for q in self.queue if not q.dispatched and not q.cancelled and q.not_before <= now]
        if not active:
            return None

        # Calcula prioridade efetiva (anti-starvation de batch: -1 garante passagem na vez)
        def effective_prio(q: QueuedRequest) -> int:
            if q.priority == Priority.INTERACTIVE:
                return 0
            waited = now - q.enqueued_at
            if waited >= self.cfg.batch_max_wait_boost_s:
                return -1
            if self._consecutive_interactive >= self.cfg.max_consecutive_interactive:
                return -1
            return 1

        # Avalia candidatos admitiveis agora
        admissible: list[tuple[tuple, QueuedRequest, BoardState, int, bool, MigrationTrigger | None]] = []
        for q in active:
            if q.session_id in self._window_evacuating:
                continue
            cands = self._compatible_boards(q.product, q.prompt_tokens, q.max_tokens, exclude=q.exclude)
            if not cands:
                continue
            # A park fences its old owner even though slot_requests names the new one.
            if self._inflight_sessions.get(q.session_id) and any(
                    self.virt.applies(b.backend, q.product) for b in cands):
                continue
            rec = self.vault.get(q.session_id)
            aff_board = rec.board if rec is not None else None
            board: BoardState | None = None
            migrated = False
            trigger: MigrationTrigger | None = None

            pressure = self.cfg.qwen4_pressure_balance and q.product == "qwen4"
            if pressure:
                try:
                    choice = choose_pressure(self, q, cands, rec, now)
                except Exception:
                    log.exception("choose_pressure failed; falling back to legacy dispatch (sid=%s)", q.session_id)
                    pressure = False
                else:
                    if choice is None:
                        continue
                    board, slot, trigger, q.pressure_decision = choice
                    migrated = trigger is not None
            if not pressure:
                if aff_board and aff_board not in q.exclude and aff_board in self.boards:
                    ab = self.boards[aff_board]
                    if ab in cands:
                        board = ab
                    elif ab.status == BoardStatus.DRAINING:
                        board = min(cands, key=lambda b: self._rank_board(b, q.product, q.prompt_tokens, q.max_tokens))
                        migrated, trigger = True, MigrationTrigger.DRAIN
                    elif ab.status == BoardStatus.ABSENT:
                        board = min(cands, key=lambda b: self._rank_board(b, q.product, q.prompt_tokens, q.max_tokens))
                        migrated, trigger = True, MigrationTrigger.BOARD_DOWN
                    elif self._ctx_outgrown(ab, q):
                        # t2616/C11: o ctx e' o que falta na placa de afinidade (e nao fila):
                        # migra QUENTE agora, sem os 5 s de `migration_saturation_wait_s` e com
                        # motivo proprio (`ctx_outgrown`), em vez de aparecer como `saturation`.
                        board = min(cands, key=lambda b: self._rank_board(b, q.product, q.prompt_tokens, q.max_tokens))
                        migrated, trigger = True, MigrationTrigger.CTX_OUTGROWN
                    elif (sat := econ_saturated(self, q, rec, ab, cands, now)) == "wait":
                        continue
                    elif (sat == "dispatch"
                          or (now - q.enqueued_at) >= self.cfg.migration_saturation_wait_s):
                        # Placa de afinidade saturada (slots_free == 0): migra para outra placa livre
                        # (ou recomputa, se `on` e' mais barato); `shadow` so' anota a decisao.
                        board = min(cands, key=lambda b: self._rank_board(b, q.product, q.prompt_tokens, q.max_tokens))
                        migrated, trigger = True, MigrationTrigger.SATURATION
                    else:
                        # Aguarda brevemente pela placa de afinidade antes de migrar por saturacao
                        continue
                elif aff_board and aff_board in q.exclude:
                    board = min(cands, key=lambda b: self._rank_board(b, q.product, q.prompt_tokens, q.max_tokens))
                    migrated, trigger = True, MigrationTrigger.DRAIN
                elif rec is not None and self._snapshot_belongs_to(rec, q.session_id):
                    # Sessao estacionada no cofre apos troca de setup ou despejo -> restaurar na melhor placa
                    board = min(cands, key=lambda b: self._rank_board(b, q.product, q.prompt_tokens, q.max_tokens))
                    migrated, trigger = True, MigrationTrigger.SETUP_SWITCH
                else:
                    board = min(cands, key=lambda b: self._rank_board(b, q.product, q.prompt_tokens, q.max_tokens))

            # Scope serialization to proxy-selected destinations and matching
            # products. A shared fallback prefix must NOT serialize engine-mode
            # requests, nor an unrelated product using the same session key.
            if board.slot_pick == "proxy" and any(
                b.slot_pick == "proxy"
                and (q.product, q.session_id) in b.slot_requests.values()
                for b in self.boards.values()
            ):
                continue
            if not pressure:
                slot = board.pick_slot_for(q.session_id, victim_rank=self._victim_rank(board),
                                           prefer_slot=self._snapshot_origin_slot(board, q.session_id))
            if slot is None:
                # t2589: dizer POR QUE nao entrou (o pedido segue na fila; o texto vai para
                # o `QueueTimeoutError`/X-Pool-Reason se ele estourar o prazo).
                motivo = self._blocked_reason(board, q.session_id)
                if motivo:
                    q.blocked_reason = motivo
                continue
            eprio = effective_prio(q)
            sess_seq = self._session_serve_seq.get(q.session_id, 0)
            aff_bonus = 0 if (not migrated and aff_board == board.backend) else 1
            rank = (eprio, sess_seq, q.enqueued_at, aff_bonus, q.enq_seq, q.request_id)
            admissible.append((rank, q, board, slot, migrated, trigger))

        if not admissible:
            return None
        admissible.sort(key=lambda item: item[0])
        _rank, req, board, slot, migrated, trigger = prefer_cache_dispatch(self, admissible, now)
        # t2616/C14: planner em SHADOW (flag OFF = nao constroi nada). Publica o custo do
        # movimento que a politica VIVA tomou (blob, prefill evitado, tmpfs depois) sem
        # executar nada diferente.
        self._shadow_observe(req, board, migrated, trigger)
        return req, board, slot, migrated, trigger

    def _is_real_sleep(self) -> bool:
        return self.sleep is asyncio.sleep or isinstance(getattr(self.sleep, "__self__", None), SystemClock)

    async def _wait_event_or_sleep(self, ev: asyncio.Event, timeout_s: float) -> None:
        """Usa wait_for em producao; em clock virtual cede o loop sem inflar o tempo dos outros."""
        if self._is_real_sleep():
            try:
                await asyncio.wait_for(ev.wait(), timeout_s)
            except asyncio.TimeoutError:
                pass
            return
        await asyncio.sleep(0)

    async def submit(
        self,
        session_id: str,
        product: str,
        prompt_tokens: int,
        max_tokens: int = 512,
        *,
        priority: Priority = Priority.INTERACTIVE,
        timeout_s: float | None = None,
        allow_cold_fallback: bool | None = None,
        request_id: str | None = None,
        exclude: set[str] | frozenset[str] = frozenset(),
        no_kv_persist: bool = False,
        require_cache_n: bool = False, defer_private_mark: bool = False,  # P-012: adia ate o aceite
    ) -> AdmissionLease:
        """Enfileira o turno na fila global e aguarda admissao (ou estoura timeout/backpressure)."""
        if no_kv_persist and not defer_private_mark:
            self.mark_session_private(session_id)   # P-010: mesmo se recusado antes da fila
        await self.gpu_windows.tick(product)
        if (self.gpu_windows.enabled and self.gpu_windows.active
                and product not in self.gpu_windows.available_products(prompt_tokens + max_tokens)):
            # t2318 (adendo do dono): failover sob demanda. Com plano possivel o pedido
            # FICA NA FILA e espera a troca (`gpu_window_demand_hold_s`); sem plano,
            # 503 + Retry-After como sempre. Nada sobe por causa do ticket sozinho.
            if not self.gpu_windows.hold_ok(product):
                # t2395: a recusa leva o motivo REAL da placa (`board.reason`) no corpo e no
                # `X-Pool-Reason`, nao so o ETA da janela.
                raise self.window_unavailable(product)
        # t2689: recusa que nao depende de espera — o pedido cabe em alguma placa do setup
        # ativo? Se nao cabe em NENHUMA, esperar na fila so' transforma um erro de contexto
        # em 240 s de silencio e um `timeout na fila` sem motivo.
        ctx_motivo = self._ctx_unreachable(product, prompt_tokens, max_tokens)
        if ctx_motivo:
            self.ctx_unreachable_rejects += 1
            raise CtxUnreachable(ctx_motivo)
        rid = request_id or uuid.uuid4().hex
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[AdmissionLease] = loop.create_future()

        async with self._lock:
            now = self.clock()
            self._prune_request_ids(now)
            if rid in self._inflight_ids or rid in self._dispatched_ids or any(q.request_id == rid for q in self.queue):
                self.duplicate_requests_blocked += 1
                raise ValueError(f"request_id duplicado bloqueado: {rid}")
            if len(self.queue) >= self.cfg.max_queue_depth:
                self.backpressure_rejects += 1
                if self.metrics is not None:
                    self.metrics._safe(self.metrics.scheduler_backpressure, "reject")
                raise BackpressureReject(
                    f"fila global cheia ({len(self.queue)}/{self.cfg.max_queue_depth})"
                )
            to = (
                timeout_s if timeout_s is not None
                else (self.cfg.interactive_timeout_s if priority == Priority.INTERACTIVE
                      else self.cfg.batch_timeout_s)
            )
            rec = self.vault.ensure(session_id, product, now=now)
            if no_kv_persist and not defer_private_mark:
                rec.no_kv_persist = True
                rec.v4_snapshot = None
                rec.v4_owner = ""
            self._enq_seq += 1
            req = QueuedRequest(
                request_id=rid,
                session_id=session_id,
                product=product,
                prompt_tokens=int(prompt_tokens),
                max_tokens=int(max_tokens),
                priority=priority,
                enqueued_at=now,
                deadline=now + max(0.001, float(to)),
                allow_cold_fallback=allow_cold_fallback,
                future=fut,
                exclude=frozenset(exclude),
                no_kv_persist=bool(no_kv_persist),
                require_cache_n=bool(require_cache_n),
                enq_seq=self._enq_seq,
            )
            self.queue.append(req)
            # t2941: um unico gancho para os tres donos (on_demand/load_switch/traffic);
            # a chegada e' o sinal de DEMANDA da politica por trafego (requisicoes e tokens
            # prometidos no pedido).
            self.note_product_use(product)
            if self.traffic is not None:
                self.traffic.note_request(product, int(prompt_tokens) + int(max_tokens))
            if len(self.queue) > 1:
                self.backpressure_waits += 1
                if self.metrics is not None:
                    self.metrics._safe(self.metrics.scheduler_backpressure, "wait")
            self._publish_board_metrics()

        # t2716 #5: a sessao deste pedido esta' no tier frio? A leitura comeca AGORA (no
        # enfileiramento), nao no despacho: a copia (13 s para 3,4 GiB na t2501) cabe dentro
        # da espera que a fila ja' impoe. No-op sem o plugin; o despacho continua chamando
        # `_vault_promote` e consome o arquivo adiantado se ele estiver pronto.
        # t2749: com `vault.cold.prefetch_on_wait` o disparo NAO acontece aqui — ele espera a
        # fila provar a espera (laco abaixo, no relogio real do pedido).
        prefetch_frio = (not no_kv_persist
                         and isinstance(getattr(rec, "v4_cold", None), dict)
                         and rec.v4_snapshot is None)
        prefetch_adiado = bool(prefetch_frio and self._vault_prefetch_deferred())
        prefetch_disparado = False
        if prefetch_frio and not prefetch_adiado:
            prefetch_disparado = self._vault_prefetch(rec, trigger="enqueue")

        await self._dispatch_pending()

        poll_s = 0.01
        ev = asyncio.Event()
        self._waiters.add(ev)
        last_now = self.clock()
        stale_ticks = 0
        try:
            while not fut.done():
                now = self.clock()
                if now >= req.deadline:
                    async with self._lock:
                        if fut.done():
                            break
                        if not req.dispatched:
                            req.cancelled = True
                            self._remove_req(req)
                            raise QueueTimeoutError(
                                f"timeout na fila global ({product}, sid={session_id})"
                                + (f"; {req.blocked_reason}" if req.blocked_reason else ""))
                await self._dispatch_pending()
                if fut.done():
                    break
                if prefetch_adiado and not prefetch_disparado and prefetch_frio:
                    # t2749: a espera REAL deste pedido (relogio do scheduler, nao estimativa)
                    # chegou ao limiar -> agora sim a leitura adiantada tem tempo de terminar.
                    prefetch_disparado = self._vault_prefetch(
                        rec, trigger="wait", wait_s=now - req.enqueued_at)
                ev.clear()
                if now == last_now:
                    stale_ticks += 1
                else:
                    last_now = now
                    stale_ticks = 0
                if not self._is_real_sleep() and stale_ticks >= 200:
                    await self.sleep(poll_s)
                    stale_ticks = 0
                else:
                    await self._wait_event_or_sleep(ev, poll_s)
            return await fut
        except BaseException:
            async with self._lock:
                if not req.dispatched:
                    req.cancelled = True
                    self._remove_req(req)
                elif fut.done() and not fut.cancelled() and fut.exception() is None:
                    fut.result().release()
                elif not fut.done():
                    # Dispatched (`board.inflight += 1`) while `_finalize_dispatch` is still
                    # awaiting: mark cancelled so `_finalize_dispatch` releases the lease.
                    req.cancelled = True
                    fut.cancel()
            raise
        finally:
            self._waiters.discard(ev)

    def _remove_req(self, req: QueuedRequest) -> None:
        try:
            self.queue.remove(req)
        except ValueError:
            pass
        self._publish_board_metrics()

    def queue_budget_s(self, product: str) -> float | None:
        """Prazo da fila global para quem espera uma troca automatica de setup (t2198).

        Pedido de produto do par `S-MIX`/`S-FN` espera a troca inteira na fila: o prazo de
        240 s do `interactive_timeout_s` morreria no meio dela (~300 s medidos, t2191 §4).
        Produto fora do par mantem o prazo normal (`None`).
        """
        if self.on_demand is None:
            return None
        return self.on_demand.wait_s_for(product)

    async def _dispatch_pending(self) -> int:
        """Despacha todos os pedidos que cabem agora nas placas disponiveis."""
        dispatched = 0
        while True:
            async with self._lock:
                now = self.clock()
                # A native window must not leave already-queued clients waiting
                # for the generic 4-minute deadline when no safe placement fits.
                if self.gpu_windows.enabled and self.gpu_windows.active and not self.switching:
                    available = self.gpu_windows.available_products()
                    for q in list(self.queue):
                        if (q.product not in available and not q.dispatched and not q.cancelled
                                and (self.gpu_windows.plan(q.product) is None
                                     or not self.gpu_windows.hold_ok(q.product))):
                            q.cancelled = True
                            self._remove_req(q)
                            if not q.future.done():
                                q.future.set_exception(self.window_unavailable(q.product))
                # Expira vencidos antes de escolher
                for q in list(self.queue):
                    if not q.dispatched and not q.cancelled and now >= q.deadline:
                        q.cancelled = True
                        self._remove_req(q)
                        if not q.future.done():
                            q.future.set_exception(
                                QueueTimeoutError(
                                    f"timeout na fila global ({q.product}, sid={q.session_id})"
                                    + (f"; {q.blocked_reason}" if q.blocked_reason else ""))
                            )
                # F-687/t2835: a espera por vitima ocupada tem teto proprio e mais curto.
                self._expire_victim_waits(now)
                pick = self._choose_dispatch(now)
                if pick is None:
                    break
                req, board, slot, migrated, trigger = pick
                self._prune_request_ids(now)
                if req.dispatched or req.request_id in self._inflight_ids or req.request_id in self._dispatched_ids:
                    self.duplicate_requests_blocked += 1
                    self._remove_req(req)
                    continue
                # Reserva atomica antes de qualquer await
                req.dispatched = True
                self._inflight_ids.add(req.request_id)
                self._inflight_sessions[req.session_id] = (
                    self._inflight_sessions.get(req.session_id, 0) + 1
                )
                self._dispatched_ids[req.request_id] = now
                self._dispatched_ids.move_to_end(req.request_id)
                self._prune_request_ids(now)
                batch_waiting = any(
                    q is not req and not q.dispatched and not q.cancelled and q.priority == Priority.AGENTIC_BATCH
                    for q in self.queue
                )
                self._remove_req(req)
                board.slot_busy.add(slot)
                board.slot_requests[slot] = (req.product, req.session_id)
                board.inflight += 1
                self._serve_counter += 1
                self._session_serve_seq[req.session_id] = self._serve_counter
                if req.priority == Priority.INTERACTIVE:
                    if batch_waiting:
                        self._consecutive_interactive += 1
                else:
                    self._consecutive_interactive = 0
                evicted = board.evict_unified_if_needed(slot, req.prompt_tokens)
                self._publish_board_metrics()

            dispatched += 1
            # Executa migracao/despejo fora do lock principal (slot ja reservado)
            await self._finalize_dispatch(req, board, slot, migrated, trigger, evicted)
        return dispatched

    async def _finalize_dispatch(
        self,
        req: QueuedRequest,
        board: BoardState,
        slot: int,
        migrated: bool,
        trigger: MigrationTrigger | None,
        evicted: list[tuple[int, str, int]],
    ) -> None:
        mig_res: MigrationResult | None = None
        reuse_tokens = 0
        cold_reason = ""
        try:
            if evicted:
                for ev_slot, ev_sid, _ev_toks in evicted:
                    despejada = False
                    privada = self._is_private_session(ev_sid) or self._slot_is_kv_marked(board.backend, ev_slot)
                    if self.virt.applies(board.backend, board.product):
                        # G4b/t2299: o KV unificado despejado vai para o cofre, nao para o lixo.
                        try:
                            despejada = await self._park_session(board.backend, ev_slot, ev_sid,
                                                                 board.model, reason="unified")
                        except VirtualSlotRefused:
                            log.warning("scheduler: despejo de %s recusado (unified); KV perdido",
                                        ev_sid)
                        # t2605: o `evict_unified_if_needed` ja' soltou o slot no board; se o
                        # save nao veio, a visao do cofre tem de acompanhar (senao nasce o
                        # `slot_de_outra_sessao` que a reconciliacao rebaixava depois).
                        self._settle_evicted_slot(board, ev_slot, ev_sid, parked=despejada)
                        self.virt.note_origin("unified", backend=board.backend, session_id=ev_sid,
                                              detail="parked" if despejada else "sem save",
                                              now=self.clock())
                    ev_rec = self.vault.get(ev_sid)
                    if ev_rec is not None and ev_rec.board == board.backend and ev_rec.slot == ev_slot:
                        ev_rec.board = None
                        ev_rec.slot = None
                    if self.transport is not None and not privada:
                        try:
                            await self.transport.erase_slot(board.backend, ev_slot, board.model)
                        except Exception:
                            pass
            rec = self.vault.ensure(req.session_id, req.product, now=self.clock())
            if migrated and trigger is not None:
                plan = await self.plan_migration(
                    req.session_id, board.backend, trigger, target_slot=slot,
                    allow_cold_fallback=req.allow_cold_fallback, no_kv_persist=req.no_kv_persist)
                _plan, mig_res = await econ_execute_migration(
                    self, req, plan, record_now=not req.require_cache_n,
                    no_kv_persist=req.no_kv_persist)
                if mig_res.outcome == MigrationOutcome.FAILED:
                    raise RuntimeError(mig_res.error or "migration_failed")
                if mig_res.outcome == MigrationOutcome.WARM_V4:
                    reuse_tokens = min(req.prompt_tokens, mig_res.tokens_saved)
                    if req.require_cache_n:
                        self._pending_migrations[req.request_id] = mig_res
                else:
                    cold_reason = mig_res.cold_fallback_reason
            else:
                # G4b/t2299 (flag OFF = no-op): despeja a sessao residente ociosa para o
                # cofre antes de o slot ser reaproveitado por esta sessao.
                if self.virt.enabled:
                    await self._park_slot_for(board, slot, req.session_id)
                if board.slot_sessions.get(slot) == req.session_id and self.transport is not None:
                    await self._facts_for(board.backend, board.model)
                if board.slot_sessions.get(slot) == req.session_id:
                    reuse_tokens = min(req.prompt_tokens, board.slot_tokens.get(slot, 0))
                else:
                    # t2503/F-298: sessao demovida para o tier frio precisa voltar ao tmpfs
                    # antes do restore. A promocao roda fora do event loop (~14 s no pior
                    # caso medido) e falha = prefill normal, nunca restore de bytes errados.
                    if (not (rec.no_kv_persist or req.no_kv_persist) and isinstance(getattr(rec, "v4_cold", None), dict)
                            and rec.v4_snapshot is None):
                        await self._vault_promote(rec)
                    if (not (rec.no_kv_persist or req.no_kv_persist) and rec.v4_snapshot is not None
                            and self._snapshot_belongs_to(rec, req.session_id)
                            and self.transport is not None
                            and (not self._ckpt_snapshot_stale(rec) or not self._session_resident(rec))):
                        # Slot residente foi sobrescrito por outra sessao (ou engine trocou de epoch):
                        # restaura snapshot v4 do cofre
                        dst_facts = await self._facts_for(board.backend, board.model)
                        restore_toks = self._ckpt_restore_tokens(rec)
                        # t2597: identidade do BLOB x identidade do DESTINO antes de qualquer
                        # POST (metadado persistido + cabecalho dos bytes). Recusa = prefill
                        # frio declarado, nunca restore de bytes de outra geometria.
                        provenance = blob_provenance(rec, self.snapshot_dir)
                        layout_ok, layout_why = layout_gate(
                            self.metrics, board.backend, rec,
                            (dst_facts.state_contract if dst_facts is not None else None),
                            provenance=provenance, evict=self._evict_snapshot)
                        verdict = None
                        if layout_ok:
                            verdict = check_v4_compatibility(
                                self.contract_for(req.product),
                                rec.v4_facts, dst_facts, restore_toks, board.ctx_max,
                                identity=provenance[0],
                            )
                        if verdict is not None and verdict.compatible:
                            ok, _rs = await self.transport.restore_v4(
                                board.backend, slot, req.session_id, rec.v4_snapshot, board.model,
                            )
                            if ok:
                                self._ckpt_after_restore(rec, restore_toks)
                                reuse_tokens = min(req.prompt_tokens, restore_toks)
                                migrated = True
                                if self.virt.applies(board.backend, board.product):
                                    self.virt.note_restore(req.session_id, rec.v4_bytes, _rs)
                                    if self.metrics is not None:
                                        self.metrics._safe(self.metrics.scheduler_virtual_restore,
                                                           board.backend, "ok")
                                mig_res = MigrationResult(
                                    plan=MigrationPlan(
                                        session_id=req.session_id, product=req.product,
                                        source_board=None, target_board=board.backend,
                                        source_slot=None, target_slot=slot,
                                        tokens=restore_toks, trigger=MigrationTrigger.BOARD_DOWN,
                                        mode="warm_v4", compatibility=verdict,
                                    ),
                                    outcome=MigrationOutcome.WARM_V4,
                                    restore_s=_rs,
                                    total_s=_rs,
                                    bytes_transferred=rec.v4_bytes,
                                    tokens_migrated=restore_toks,
                                    tokens_saved=reuse_tokens,
                                )
                                if req.require_cache_n:
                                    self._pending_migrations[req.request_id] = mig_res
                                else:
                                    self._record_migration(mig_res)
                        elif verdict is not None:
                            # t2597: o motivo do cold prefill fica declarado no lease
                            cold_reason = verdict.reason
                        else:
                            cold_reason = layout_why
                self._bind_slot_owner(board, slot, req.session_id, req.prompt_tokens)
                rec.board = board.backend
                rec.slot = slot

            if req.pressure_decision is not None:
                reason, candidates = req.pressure_decision
                log.info("qwen4_dispatch board=%s choice=%s candidates=%s reuse_tokens=%d "
                         "queue_s=%.3f migrated=%s",
                         board.backend, reason, candidates, reuse_tokens,
                         max(0.0, self.clock() - req.enqueued_at), migrated)
            if self.metrics is not None:
                self.metrics._safe(
                    self.metrics.scheduler_admission,
                    board.backend, req.priority.name.lower(),
                    "migrated" if migrated else ("hit" if reuse_tokens > 0 else "cold"),
                )
            lease = AdmissionLease(
                scheduler=self,
                request_id=req.request_id,
                session_id=req.session_id,
                board=board.backend,
                slot=slot,
                product=req.product,
                model=board.model,
                migrated=migrated,
                migration_result=mig_res,
                cache_reuse_tokens=reuse_tokens,
                cold_fallback_reason=cold_reason,
                econ_decision=req.econ_decision,
                deadline=req.deadline,
            )
            if not req.cancelled and not req.future.done():
                req.future.set_result(lease)
            else:
                lease.release()
        except asyncio.CancelledError:
            self._rollback_dispatch(req, board, slot)
            raise
        except Exception as exc:
            # F-687/t2835: `victim_busy` volta para a fila com teto; o resto segue imediato.
            wait_again = self._victim_wait_retry(req, exc)
            # F-419/t2523: a falha de despacho ganha serie propria ANTES de virar 503. O
            # `type` e' o da excecao ORIGINAL (VirtualSlotRefused/RuntimeError/OSError/...):
            # `pool_scheduler_backpressure_total{action="reject"}` so' dizia "recusou".
            # Esperar de novo NAO e' falha de despacho (a serie conta recusas, nao tentativas).
            if self.metrics is not None and not wait_again:
                self.metrics._safe(self.metrics.scheduler_dispatch_failure,
                                   board.backend, type(exc).__name__)
            if isinstance(exc, VirtualSlotRefused) and not wait_again:
                # G4b/t2299: recusa limpa (503 com motivo), nunca 500 nem KV sobrescrito.
                log.info("scheduler: sessoes virtuais recusaram %s (%s)",
                         req.session_id, exc.reason)
                exc = self._virtual_refuse(exc.reason)
            elif not wait_again and not isinstance(exc, BackpressureReject) and isinstance(
                    exc, (RuntimeError, TimeoutError, OSError)):
                # t2520 #1: falha de CONTENCAO no despacho (save/restore do despejo, migracao
                # v4, transporte) nao pode chegar ao cliente como 500. O resto do pool ja'
                # responde 503 + Retry-After; o 500 de 01/12 (3,5 min de espera) saia daqui,
                # do `RuntimeError` de uma migracao cujo save foi recusado. Erro de
                # programacao (KeyError/TypeError/...) continua subindo e no traceback.
                log.warning("scheduler: despacho de %s falhou no meio da contencao (%s: %s); "
                            "respondendo 503 com Retry-After", req.session_id,
                            type(exc).__name__, exc)
                exc = BackpressureReject(f"despacho falhou: {exc}", reason="dispatch_failed")
            self._rollback_dispatch(req, board, slot)
            if wait_again:      # de volta na fila: sem lease, sem excecao, rid nao e' duplicata
                self._dispatched_ids.pop(req.request_id, None)
                return
            if not req.future.done():
                req.future.set_exception(exc)

    def note_turn_decode(self, lease: AdmissionLease, tokens: int) -> None:
        note_observed_decode(self.vault.get(lease.session_id), lease.product, tokens)

    def release_lease(self, lease: AdmissionLease) -> None:
        self._parked_by_switch.discard(lease.session_id)
        self.note_product_use(lease.product)
        if lease.request_id in self._pending_migrations:
            self.confirm_migration(lease, None, ok=False)
        self._inflight_ids.discard(lease.request_id)
        left = self._inflight_sessions.get(lease.session_id, 0) - 1
        if left > 0:
            self._inflight_sessions[lease.session_id] = left
        else:
            self._inflight_sessions.pop(lease.session_id, None)
        if lease.request_id in self._dispatched_ids:
            self._dispatched_ids[lease.request_id] = self.clock()
            self._dispatched_ids.move_to_end(lease.request_id)
        b = self.boards.get(lease.board)
        if b is not None:
            b.slot_busy.discard(lease.slot)
            b.slot_requests.pop(lease.slot, None)
            b.inflight = max(0, b.inflight - 1)
        self._publish_board_metrics()
        self._notify_waiters()

    def product_board_reason(self, product: str) -> str:
        """Motivo REAL (`board.reason`) de cada placa do produto — texto do 503 (t2395).

        `absent (engine_not_on_gpu)` foi respondido como "sem placement fora da janela
        gpu-run" por 8,5 min na t2393 §4; a causa estava no `reason` da placa.
        """
        boards = sorted((b for b in self.boards.values() if b.product == product),
                        key=lambda b: b.backend)
        if not boards:
            return f"sem placa para o produto {product} no setup {self.setup!r}"
        return ", ".join(f"{b.backend}:{b.unavailable_reason() or 'ok'}" for b in boards)

    def window_unavailable(self, product: str) -> WindowUnavailable:
        """O 503 da janela gpu-run com o motivo real da placa (t2395/F-051 sug. 4)."""
        return WindowUnavailable(product, self.gpu_windows.retry_after(),
                                 detail=self.product_board_reason(product))
