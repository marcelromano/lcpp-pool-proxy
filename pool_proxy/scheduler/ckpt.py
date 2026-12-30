"""t2616/C8 — teto e intervalo do checkpoint pos-turno, por produto.

Vive fora de `vault.py` de proposito: `scheduler/` tem teto de 900 linhas por modulo
(`tests/test_t2497_scheduler_package.py`) e o dono de um comportamento deve ser um mixin, nao a
fachada (`GlobalScheduler`).

O que o defeito era: `units.scheduler.checkpoint_on_turn: true` (default) grava um save
**completo** do KV por turno. Isso sempre coube no 35B (1 GiB por slot cheio, tmpfs de 32 GiB) e
nao cabe num produto cujo slot cheio tem 2,4–4,6 GiB (Inkling 2x131k, t2604/t2601): alguns turnos
enchem o `/kvslots` e o proximo save morre em ENOSPC — o incidente de 30/11, de novo.

`units.scheduler.checkpoint_limits.<produto>` = `{max_bytes, min_interval_s}`:

* `max_bytes > 0` e a estimativa do blob do turno acima dele => **nao salva** (o KV segue em VRAM;
  o proximo despejo/troca de setup salva de novo, como antes do turno);
* `min_interval_s > 0` limita a frequencia do save completo do mesmo produto.

Sem `checkpoint_limits` para o produto, o comportamento e' o anterior (todo turno). Pular nao e'
erro: conta em `scheduler_vault_saves{result="refused",reason="precheck"}` e sai no journal com o
motivo, para nao parecer "checkpoint quebrado".
"""
from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING

log = logging.getLogger("pool_proxy.scheduler")

if TYPE_CHECKING:                     # pragma: no cover - so' para o verificador estatico
    from .queue import AdmissionLease

from . import vaultsize
from .layout import layout_of_facts

#: Vocabulario estavel de `stats.scheduler.checkpoint_idle.events` e do Prometheus.
CKPT_EVENT_REASONS = {
    "saved": ("turn", "idle", "max_age"),
    "deferred": ("busy", "queued", "idle"),
    "dropped": ("private", "invalid"),
    "failed": ("no_space", "contract", "transport", "error"),
}
CKPT_PAUSE_REASONS = ("turn", "idle", "max_age")


def decide_save_ocioso(*, sujo: bool, outros_em_voo: int, idade_s: float,
                       teto_sujo_s: float, na_fila: bool = False,
                       ocioso_s: float = 0.0, atraso_ocioso_s: float = 0.0) -> bool:
    """Politica 1 pura (espelha `politicas_ativas.decide_save("ocioso")`).

    Salva quando a placa esta' ociosa e ficou `atraso_ocioso_s` sem novo uso, ou
    quando o KV completou o teto sem copia (mesmo com vizinho/fila).
    """
    if not sujo:
        return False
    teto = float(teto_sujo_s)
    idade = float(idade_s)
    if bool(na_fila) or int(outros_em_voo) > 0:
        return idade >= teto
    atraso = max(0.0, float(atraso_ocioso_s))
    if atraso <= 0.0:
        return True
    return float(ocioso_s) >= atraso or idade >= teto


class CheckpointLimitMixin:
    """Decide se o checkpoint pos-turno cabe no orcamento do produto (t2616/C8)."""

    def _checkpoint_allowed(self, lease: AdmissionLease, rec, *, product: str | None = None,
                            session_id: str | None = None,
                            cancel_pending: bool = True,
                            pending_entry: dict | None = None) -> bool:
        """O checkpoint pos-turno cabe no orcamento **deste produto**? (t2616/C8)

        `checkpoint_on_turn: true` grava um save COMPLETO por turno. Num slot de 131k do Inkling
        o blob e' 2,4–4,6 GiB e o tmpfs do `/kvslots` tem 32 GiB compartilhados com o tier
        quente e a folga de handoff: um punhado de turnos enche o cofre (o ENOSPC de 30/11 veio
        desse caminho no 35B, com blobs de 1 GiB).

        `units.scheduler.checkpoint_limits.<produto>` = `{max_bytes, min_interval_s}`:
        * `max_bytes > 0` e a estimativa do blob do turno acima dele = **nao salva** (o KV segue
          em VRAM; o proximo despejo/troca de setup salva de novo, como antes do turno);
        * `min_interval_s > 0` limita a frequencia do save completo do mesmo produto.

        Sem `checkpoint_limits` para o produto, o comportamento e' o anterior (todo turno).
        Pulado nao e' erro: conta em `scheduler_vault_saves{result="refused",reason="precheck"}`
        e sai no journal com o motivo, para nao parecer "checkpoint quebrado".
        """
        produto = str(product or getattr(lease, "product", "") or "")
        sid = str(session_id or getattr(lease, "session_id", "") or "")
        limits = getattr(self.cfg, "checkpoint_limits", None) or {}
        entry = limits.get(produto) if isinstance(limits, dict) else None
        if not isinstance(entry, dict):
            return True
        try:
            teto = max(0, int(entry.get("max_bytes", 0) or 0))
            intervalo = max(0.0, float(entry.get("min_interval_s", 0) or 0.0))
        except (TypeError, ValueError):
            return True
        if intervalo > 0:
            ultimo = float(self._ckpt_at.get(produto, 0.0) or 0.0)
            if ultimo and (self.clock() - ultimo) < intervalo:
                self._ckpt_limit_block(pending_entry, lease, "interval", produto, sid,
                                       intervalo, cancel_pending)
                return False
        if teto > 0:
            try:
                estimado = int(self._vault_need_bytes(rec))
            except Exception:                      # noqa: BLE001 - estimativa nunca gateia
                estimado = 0
            if estimado > teto:
                self._ckpt_limit_block(pending_entry, lease, "too_large", produto, sid,
                                       0.0, cancel_pending)
                return False
        if self._ckpt_defer_on():
            return True                 # ON: o intervalo so' conta no save que ocorrer
        self._ckpt_at[produto] = float(self.clock())
        return True

    def _ckpt_limit_block(self, pending_entry: dict | None, lease: AdmissionLease,
                          why: str, produto: str, sid: str, intervalo: float,
                          cancel_pending: bool) -> None:
        if (self._ckpt_defer_on() and isinstance(pending_entry, dict)):
            # No dreno o mesmo pendente reconsulta o limite a cada tick: loga/conta
            # UMA vez e grava o prazo de expiracao (evita leak e fome).
            if not pending_entry.get("limit_noted"):
                pending_entry["limit_noted"] = True
                pending_entry["limit_since"] = float(self.clock())
                try:
                    teto_prazo = float(getattr(self.cfg, "checkpoint_defer_max_s", 60.0) or 0.0)
                except (TypeError, ValueError):
                    teto_prazo = 60.0
                pending_entry["limit_window_s"] = max(float(intervalo or 0.0),
                                                      teto_prazo, 1.0)
                self._note_ckpt_skipped(lease, why, product=produto, session_id=sid)
            return
        self._note_ckpt_skipped(lease, why, product=produto, session_id=sid)
        if self._ckpt_defer_on() and cancel_pending:
            self._ckpt_cancel_session(sid, "invalid")

    def _ckpt_note_saved(self, product: str) -> None:
        """Conta o intervalo `min_interval_s` SO' quando o save pos-turno ocorreu."""
        produto = str(product or "")
        if produto:
            self._ckpt_at[produto] = float(self.clock())

    def _note_ckpt_skipped(self, lease: AdmissionLease, why: str, *,
                           product: str | None = None, session_id: str | None = None) -> None:
        """Registra (journal + contador) o checkpoint pulado por teto/intervalo do produto."""
        log.info("scheduler: checkpoint de %s pulado (%s do produto %s, t2616)",
                 session_id or getattr(lease, "session_id", "?"), why,
                 product or getattr(lease, "product", "?"))
        if self.metrics is not None:
            self.metrics._safe(self.metrics.scheduler_vault_save, "refused", "precheck")


class CheckpointSaveMixin:
    """Politica 1 (T5): save do turno adiado com vizinho em voo, drenado ocioso/teto.

    Default OFF (`checkpoint_defer_busy: false`): o caminho e' o de antes. O pendente
    vive so' em memoria; privacidade nunca persiste (P-010 vale tambem na drenagem).
    """

    def _ckpt_defer_on(self) -> bool:
        return bool(getattr(self.cfg, "checkpoint_defer_busy", False))

    def _ckpt_defer_max_s(self) -> float:
        try:
            valor = float(getattr(self.cfg, "checkpoint_defer_max_s", 60.0))
        except (TypeError, ValueError):
            return 60.0
        return max(0.0, valor)

    def _ckpt_idle_delay_s(self) -> float:
        try:
            valor = float(getattr(self.cfg, "checkpoint_idle_delay_s", 0.0) or 0.0)
        except (TypeError, ValueError):
            return 0.0
        return max(0.0, valor) if math.isfinite(valor) else 0.0

    def _ckpt_queued_for_board(self, board, now: float) -> bool:
        """Ha' turno vivo na fila global que vai ocupar esta placa (reusa ou despeja)?"""
        queue = getattr(self, "queue", None) or ()
        for q in list(queue):
            if bool(getattr(q, "dispatched", False)) or bool(getattr(q, "cancelled", False)):
                continue
            fut = getattr(q, "future", None)
            if fut is not None and bool(getattr(fut, "done", lambda: False)()):
                continue
            try:
                deadline = float(getattr(q, "deadline", 0.0) or 0.0)
            except (TypeError, ValueError):
                deadline = 0.0
            if deadline > 0 and float(now) >= deadline:
                continue                 # vencido: nao vai mais ocupar
            if getattr(board, "backend", "") in (getattr(q, "exclude", ()) or ()):
                continue
            try:
                if not self.board_accepts(board, q.product, q.prompt_tokens, q.max_tokens):
                    continue
            except Exception:            # noqa: BLE001 - fila e' observacao, nunca derruba turno
                continue
            return True
        return False

    def _ckpt_pending_map(self) -> dict:
        return self.__dict__.setdefault("_ckpt_pending", {})

    def _ckpt_has_pending(self, session_id: str) -> bool:
        return bool(self._ckpt_defer_on()) and str(session_id or "") in self._ckpt_pending_map()

    def _ckpt_snapshot_tokens(self, rec) -> int:
        try:
            n = int(getattr(rec, "v4_snapshot_tokens", 0) or 0)
        except (TypeError, ValueError):
            n = 0
        if n > 0:
            return n
        try:
            return max(0, int(getattr(rec, "tokens", 0) or 0))
        except (TypeError, ValueError):
            return 0

    def _ckpt_restore_tokens(self, rec) -> int:
        return (self._ckpt_snapshot_tokens(rec) if self._ckpt_snapshot_stale(rec)
                else int(getattr(rec, "tokens", 0) or 0))

    def _ckpt_after_restore(self, rec, tokens) -> None:
        if self._ckpt_snapshot_stale(rec):
            rec.tokens = min(int(getattr(rec, "tokens", 0) or 0), int(tokens or 0))

    def _ckpt_snapshot_stale(self, rec) -> bool:
        return bool(self._ckpt_defer_on() and getattr(rec, "v4_stale", False))

    def _ckpt_mark_snapshot_stale(self, rec, reason: str = "turn") -> bool:
        """Flag ON: marca a copia gravada como velha (nunca apaga; prefixo frio pode usa-la)."""
        if rec is None or not self._ckpt_defer_on():
            return False
        snap = getattr(rec, "v4_snapshot", None)
        cold = getattr(rec, "v4_cold", None)
        if not isinstance(snap, dict) and not isinstance(cold, dict):
            return False
        rec.v4_stale = True
        if not int(getattr(rec, "v4_snapshot_tokens", 0) or 0):
            if isinstance(snap, dict) and int(snap.get("tokens") or 0) > 0:
                rec.v4_snapshot_tokens = int(snap.get("tokens") or 0)
        try:
            self._vault_index_put(rec)
        except Exception:                 # noqa: BLE001 - indice e' otimizacao
            pass
        log.info("scheduler: copia v4 de %s marcada velha (%s; %d tokens)",
                 getattr(rec, "session_id", "?"), reason, self._ckpt_snapshot_tokens(rec))
        return True

    def _ckpt_event(self, event: str, reason: str) -> None:
        metrics = getattr(self, "metrics", None)
        if metrics is not None and self._ckpt_defer_on():
            metrics._safe(metrics.scheduler_checkpoint_event, str(event), str(reason))

    def _ckpt_pause(self, reason: str, seconds: float) -> None:
        metrics = getattr(self, "metrics", None)
        if metrics is not None and self._ckpt_defer_on():
            metrics._safe(metrics.scheduler_checkpoint_pause, str(reason), float(seconds))

    def _ckpt_cancel_session(self, session_id: str, reason: str = "private") -> None:
        """Descarta o pendente da sessao (ex.: virou privada); nunca salva depois."""
        sid = str(session_id or "")
        if sid and self._ckpt_pending_map().pop(sid, None) is not None:
            self._ckpt_event("dropped", str(reason))

    async def _save_checkpoint_now(self, rec, backend: str, slot: int, session_id: str,
                                   model: str, product: str, motivo: str) -> str:
        """Executa UMA tentativa de save do KV residente; devolve o desfecho."""
        if rec is None or bool(getattr(rec, "no_kv_persist", False)):
            return "private"
        board = self.boards.get(backend) if hasattr(self, "boards") else None
        if board is not None and board.slot_sessions.get(int(slot)) != session_id:
            return "invalid"
        transport = getattr(self, "transport", None)
        if transport is None:
            return "no_transport"
        if not self._vault_space_ok(self._vault_need_bytes(rec)):
            log.info("scheduler: checkpoint de %s nao salvo: sem folga no tmpfs do "
                     "cofre (t2503)", session_id)
            return "no_space"
        facts = await self._facts_for(backend, model)
        board = self.boards.get(backend) if hasattr(self, "boards") else None
        if (self._ckpt_defer_on() and board is not None
                and board.slot_sessions.get(int(slot)) != session_id):
            return "invalid"
        contract = self.contract_for(product)
        if facts is None or not contract.admits(facts):
            return "contract"
        old = rec.v4_snapshot if isinstance(rec.v4_snapshot, dict) else None
        inicio = float(self.clock())
        pausa = None
        try:
            handle, nbytes, _dt = await self._vault_location_save(
                transport, backend, int(slot), session_id, model)
            pausa = max(0.0, float(self.clock()) - inicio)
            self._ckpt_pause(motivo, pausa)
            if handle is None:
                if bool(getattr(rec, "no_kv_persist", False)):
                    return "private"
                return "transport"
            board = self.boards.get(backend) if hasattr(self, "boards") else None
            if (self._ckpt_defer_on() and board is not None
                    and board.slot_sessions.get(int(slot)) != session_id):
                try:
                    if isinstance(handle, dict) and handle.get("filename"):
                        self.drop_snapshot_file(handle.get("filename"))
                except Exception:         # noqa: BLE001 - descarte e' limpeza
                    pass
                return "invalid"
            if self._ckpt_defer_on():
                vaultsize.retire_previous(self, rec, handle)
            rec.v4_snapshot = handle
            rec.v4_owner = session_id
            rec.v4_facts = facts
            # t2597: identidade do layout gravada AO LADO do blob
            rec.v4_layout = layout_of_facts(facts)
            self._vault_note_origin(rec, backend, product, facts)
            rec.v4_bytes = nbytes
            if self._ckpt_defer_on():
                rec.v4_stale = False
                rec.v4_snapshot_tokens = int(getattr(rec, "tokens", 0) or 0)
            else:
                rec.v4_cold = None
            # t2503/F-298: indice duravel (o boot recupera as sessoes e o
            # prune_orphan_snapshots respeita o que ele cita).
            self._vault_index_put(rec)
            if (not self._ckpt_defer_on() and old
                    and old.get("filename") != handle.get("filename")):
                self.drop_snapshot_file(old.get("filename"))
            # t2155: checkpoint e o momento em que o cofre cresce -> aplica TTL/teto.
            self.sweep_vault()
            if self._ckpt_defer_on():
                self._ckpt_note_saved(product)
            return "saved"
        except Exception as exc:             # noqa: BLE001 - checkpoint nao derruba turno
            if pausa is None:
                self._ckpt_pause(motivo, max(0.0, float(self.clock()) - inicio))
            log.debug("scheduler: checkpoint pos-turno falhou (%s)", type(exc).__name__)
            return "error"

    def _ckpt_finish(self, session_id: str, estado: str, motivo: str) -> None:
        pending = self._ckpt_pending_map()
        if estado == "saved":
            pending.pop(session_id, None)
            self._ckpt_event("saved", motivo)
        elif estado == "private":
            pending.pop(session_id, None)
            self._ckpt_event("dropped", "private")
        elif estado in ("invalid", "no_space", "contract", "transport", "error",
                        "no_transport"):
            pending.pop(session_id, None)
            rec = self.vault.get(session_id) if hasattr(self, "vault") else None
            if rec is not None and not bool(getattr(rec, "no_kv_persist", False)):
                self._ckpt_mark_snapshot_stale(rec, "checkpoint_failed")
            if estado in ("no_space", "contract", "transport", "error"):
                self._ckpt_event("failed", estado)
            elif estado == "invalid":
                self._ckpt_event("dropped", "invalid")

    async def _checkpoint_turn(self, lease, rec, board, *, explicit: bool = False) -> None:
        """Caminho pos-turno: salva agora (ocioso/flag OFF/explicito) ou adia."""
        if rec is None or bool(getattr(rec, "no_kv_persist", False)):
            self._ckpt_cancel_session(getattr(lease, "session_id", ""), "private")
            return
        if (self.transport is None or board is None or not board.healthy
                or board.slot_sessions.get(lease.slot) != lease.session_id):
            self._ckpt_mark_snapshot_stale(rec, "skip_unavailable")
            return
        pending = self._ckpt_pending_map()
        if not self._ckpt_defer_on() or explicit:
            if self._ckpt_defer_on():
                self._ckpt_cancel_session(lease.session_id, "invalid")
            estado = await self._save_checkpoint_now(
                rec, lease.board, lease.slot, lease.session_id, board.model,
                lease.product, "turn")
            self._ckpt_finish(lease.session_id, estado, "turn")
            return
        now = float(self.clock())
        for item in list(pending.values()):
            if isinstance(item, dict) and item.get("backend") == lease.board:
                item["last_used"] = now    # uso da placa reinicia o prazo ocioso
        anterior = pending.get(lease.session_id)
        if isinstance(anterior, dict) and (
                anterior.get("backend") != lease.board or anterior.get("slot") != lease.slot):
            pending.pop(lease.session_id, None)
            self._ckpt_event("dropped", "invalid")
            anterior = None
        since = float(anterior.get("since", now)) if isinstance(anterior, dict) else now
        outros = len([s for s in board.slot_busy if s != lease.slot])
        na_fila = self._ckpt_queued_for_board(board, now)
        checkpointing = bool(getattr(board, "checkpointing", False))
        if checkpointing:
            outros = max(1, outros)
        idade = max(0.0, now - since)
        atraso = self._ckpt_idle_delay_s()
        if not decide_save_ocioso(sujo=True, outros_em_voo=outros, idade_s=idade,
                                  teto_sujo_s=self._ckpt_defer_max_s(), na_fila=na_fila,
                                  ocioso_s=0.0, atraso_ocioso_s=atraso):
            self._ckpt_mark_snapshot_stale(rec, "deferred")
            novo = {
                "backend": lease.board, "slot": int(lease.slot),
                "since": since, "last_used": now, "product": lease.product,
            }
            if isinstance(anterior, dict):
                for chave in ("limit_noted", "limit_since", "limit_window_s"):
                    if chave in anterior:
                        novo[chave] = anterior[chave]
            pending[lease.session_id] = novo
            motivo_defer = ("busy" if outros > 0 or checkpointing
                            else ("queued" if na_fila else "idle"))
            self._ckpt_event("deferred", motivo_defer)
            return
        ocupada = outros > 0 or checkpointing or na_fila
        if ocupada:
            motivo = "max_age"
        elif atraso > 0 and idade >= self._ckpt_defer_max_s() and isinstance(anterior, dict):
            motivo = "max_age"
        elif isinstance(anterior, dict) or atraso > 0:
            motivo = "idle"
        else:
            motivo = "turn"
        board.checkpointing = True
        try:
            estado = await self._save_checkpoint_now(
                rec, lease.board, lease.slot, lease.session_id, board.model,
                lease.product, motivo)
        finally:
            board.checkpointing = False
            self._publish_board_metrics()
            self._notify_waiters()
        self._ckpt_finish(lease.session_id, estado, motivo)

    async def _checkpoint_deferred_tick(self, now: float | None = None) -> int:
        """Drena checkpoints adiados: placa ociosa (apos o prazo) ou teto sem copia."""
        pending = self._ckpt_pending_map()
        if not pending or not self._ckpt_defer_on():
            return 0
        if not bool(getattr(self.cfg, "checkpoint_on_turn", True)):
            return 0
        if now is None:
            now = float(self.clock())
        atraso = self._ckpt_idle_delay_s()
        salvos = 0
        for sid, entry in list(pending.items()):
            if not isinstance(entry, dict):
                pending.pop(sid, None)
                self._ckpt_event("dropped", "invalid")
                continue
            rec = self.vault.get(sid)
            if rec is None:
                if pending.pop(sid, None) is not None:
                    self._ckpt_event("dropped", "invalid")
                continue
            if bool(getattr(rec, "no_kv_persist", False)):
                if pending.pop(sid, None) is not None:
                    self._ckpt_event("dropped", "private")
                continue
            backend = str(entry.get("backend") or "")
            try:
                slot = int(entry.get("slot"))
            except (TypeError, ValueError):
                if pending.pop(sid, None) is not None:
                    self._ckpt_event("dropped", "invalid")
                continue
            board = self.boards.get(backend)
            if (board is None or getattr(rec, "board", None) != backend
                    or getattr(rec, "slot", None) != slot
                    or board.slot_sessions.get(slot) != sid):
                if pending.pop(sid, None) is not None:
                    self._ckpt_event("dropped", "invalid")
                continue
            if (not board.healthy or bool(getattr(board, "checkpointing", False))
                    or board.switching or self.switching is not None):
                continue
            if slot in board.slot_busy:
                continue                 # slot em uso (mesma sessao voltou ou reserva): nao salva
            na_fila = self._ckpt_queued_for_board(board, now)
            outros = max(len(board.slot_busy), int(getattr(board, "inflight", 0) or 0))
            idle = outros <= 0 and not na_fila
            idade = max(0.0, float(now) - float(entry.get("since", now)))
            last_used = float(entry.get("last_used", entry.get("since", now)))
            ocioso_s = max(0.0, float(now) - last_used)
            if not decide_save_ocioso(sujo=True, outros_em_voo=outros, idade_s=idade,
                                      teto_sujo_s=self._ckpt_defer_max_s(), na_fila=na_fila,
                                      ocioso_s=ocioso_s, atraso_ocioso_s=atraso):
                continue
            prod = str(entry.get("product") or getattr(rec, "product", "") or "")
            if not self._checkpoint_allowed(None, rec, product=prod, session_id=sid,
                                            cancel_pending=False, pending_entry=entry):
                try:
                    since_lim = float(entry.get("limit_since", now))
                    janela = float(entry.get("limit_window_s", 0.0))
                except (TypeError, ValueError):
                    since_lim = float(now)
                    janela = 0.0
                if janela > 0 and float(now) - since_lim >= janela:
                    pending.pop(sid, None)
                    self._ckpt_event("dropped", "invalid")
                continue                 # barrado: fica para o proximo tick ou expira
            if not idle:
                motivo = "max_age"
            elif atraso > 0 and ocioso_s < atraso and idade >= self._ckpt_defer_max_s():
                motivo = "max_age"
            else:
                motivo = "idle"
            board.checkpointing = True
            try:
                estado = await self._save_checkpoint_now(
                    rec, backend, slot, sid, str(getattr(board, "model", "") or ""),
                    str(entry.get("product") or getattr(rec, "product", "") or ""), motivo)
            finally:
                board.checkpointing = False
                self._publish_board_metrics()
                self._notify_waiters()
            pending.pop(sid, None)
            if estado == "saved":
                salvos += 1
                self._ckpt_event("saved", motivo)
            elif estado == "private":
                self._ckpt_event("dropped", "private")
            elif estado == "invalid":
                self._ckpt_event("dropped", "invalid")
            elif estado in ("no_space", "contract", "transport", "error"):
                self._ckpt_mark_snapshot_stale(rec, "checkpoint_failed")
                self._ckpt_event("failed", estado)
        return salvos

    def checkpoint_idle_snapshot(self) -> dict:
        """Bloco `stats.scheduler.checkpoint_idle` (forma estavel, zeros inclusive)."""
        metrics = getattr(self, "metrics", None)
        ev = getattr(metrics, "scheduler_checkpoint_events", None) if metrics is not None else None
        ev = ev if isinstance(ev, dict) else {}
        ps = (getattr(metrics, "scheduler_checkpoint_pause_seconds", None)
              if metrics is not None else None)
        pc = (getattr(metrics, "scheduler_checkpoint_pause_count", None)
              if metrics is not None else None)
        ps = ps if isinstance(ps, dict) else {}
        pc = pc if isinstance(pc, dict) else {}
        events = {evento: {r: int(ev.get((evento, r), 0) or 0) for r in razoes}
                  for evento, razoes in CKPT_EVENT_REASONS.items()}
        return {
            "enabled": self._ckpt_defer_on(),
            "defer_max_s": self._ckpt_defer_max_s(),
            "idle_delay_s": self._ckpt_idle_delay_s(),
            "pending": len(self._ckpt_pending_map()),
            "events": events,
            "pause_seconds": {r: round(float(ps.get(r, 0.0) or 0.0), 6)
                              for r in CKPT_PAUSE_REASONS},
            "pause_count": {r: int(pc.get(r, 0) or 0) for r in CKPT_PAUSE_REASONS},
        }
