"""Bookkeeping de despacho da fila global (request-id TTL e undo de reserva).

Mixin separado de `queue.py` para manter o modulo da fila dentro do teto de 900 linhas
fixado pelo RESTRUCTURE t2497 (onda 2), sem mudar comportamento nem superficie publica:
`QueueMixin` herda estes metodos como antes.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .boards import BoardState
    from .queue import QueuedRequest


class DispatchOpsMixin:
    def _prune_request_ids(self, now: float) -> None:
        """Expira request_ids antigos por TTL e limita o conjunto em memoria."""
        ttl = float(self.cfg.request_id_ttl_s)
        cap = int(self.cfg.request_id_max_entries)
        for rid, ts in list(self._dispatched_ids.items()):
            if rid in self._inflight_ids:
                continue
            if ttl > 0 and (now - ts) >= ttl:
                del self._dispatched_ids[rid]
            else:
                break
        if len(self._dispatched_ids) > cap:
            for rid in list(self._dispatched_ids.keys()):
                if len(self._dispatched_ids) <= cap:
                    break
                if rid not in self._inflight_ids:
                    del self._dispatched_ids[rid]

    def _rollback_dispatch(self, req: "QueuedRequest", board: "BoardState", slot: int) -> None:
        """Undo slot/inflight reservation when `_finalize_dispatch` aborts or is cancelled."""
        self._inflight_ids.discard(req.request_id)
        self._inflight_sessions.pop(req.session_id, None)
        self._pending_migrations.pop(req.request_id, None)
        board.slot_busy.discard(slot)
        board.slot_requests.pop(slot, None)
        board.inflight = max(0, board.inflight - 1)
        self._publish_board_metrics()
        self._notify_waiters()
