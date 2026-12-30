"""Descarte de vitima privada (`no_kv_persist`) e posse velha entre placas.

`no_kv_persist` proibe **salvar** (save v4, disco, frio, handoff, migracao) — nunca
discardar. Uma sessao privada OCIOSA e vitima de ultimo recurso: o descarte nao chama
save NEM erase (o KV residente e tratado pela regra de `kv_privacy.slot` no proximo
pedido), fecha a posse no board/cofre/tabela virtual e preserva as marcas de privacidade
(`rec.no_kv_persist` e `kv_privacy`). Sessao privada em voo continua intocavel. Posse
velha de sessao que o registro aponta como residente noutra placa apenas libera o slot
local, sem tocar no registro real.
"""
from __future__ import annotations

import logging

log = logging.getLogger("pool_proxy.scheduler")


class PrivateDiscardMixin:
    """Operacoes de descarte sem save usadas por `VaultMixin` e `VaultTierMixin`."""

    def _mark_private_virtual(self, session_id: str) -> None:
        if not self.virt.enabled:
            return
        rec = self.virt.get(session_id)
        if rec is None:
            return
        if rec.state == "vram":
            rec.movable = False
        elif rec.state == "host":
            self.virt.forget(session_id)

    def _slot_is_kv_marked(self, backend: str, slot: int) -> bool:
        app = getattr(getattr(self, "ops", None), "app", None)
        if app is None:
            app = getattr(self, "app", None)
        privacy = getattr(app, "kv_privacy", None) if app is not None else None
        if privacy is None:
            privacy = getattr(self, "kv_privacy", None)
        return bool(privacy and privacy.slot(backend, int(slot)))

    def _is_private_session(self, session_id: str, rec=None, victim=None) -> bool:
        if rec is None:
            rec = self.vault.get(session_id)
        if rec is not None and bool(getattr(rec, "no_kv_persist", False)):
            return True
        if victim is None:
            victim = self.virt.get(session_id)
        return bool(victim is not None and not victim.movable)

    def _slot_owner_is_stale(self, board, slot: int, session_id: str) -> bool:
        if board is None or not session_id:
            return False
        vrec = self.virt.get(session_id)
        if vrec is not None and vrec.state == "vram" and vrec.slot is not None:
            return (vrec.backend, int(vrec.slot)) != (board.backend, int(slot))
        rec = self.vault.get(session_id)
        if rec is not None and rec.board:
            if rec.board != board.backend:
                return True
            if rec.slot is not None:
                return int(rec.slot) != int(slot)
        return False

    def _invalidate_slot_cache(self, board, slot: int) -> None:
        if board is None:
            return
        fn = getattr(self, "_invalidate_park_slots", None)
        if fn is not None:
            fn(board.backend, int(slot))

    def _release_stale_slot(self, board, slot: int, session_id: str, *,
                            reason: str = "stale_owner") -> None:
        """Posse velha local: libera o slot sem save/erase e sem tocar no registro real."""
        if board is None:
            return
        if board.slot_sessions.get(slot) == session_id:
            board.clear_slot(slot)
        self._invalidate_slot_cache(board, slot)
        if self.metrics is not None:
            self.metrics._safe(self.metrics.scheduler_virtual_eviction,
                               board.backend, reason, "discarded")
        log.info("scheduler: sessoes virtuais: posse velha de %s em %s/%s liberada sem save "
                 "(sessao residente noutro lugar)", session_id, board.backend, slot)

    def _discard_private_victim(self, board, slot: int, session_id: str, victim=None,
                                *, erase: bool = True, reason: str = "private") -> None:
        """Descarta a sessao privada ociosa: nenhum save, nenhum erase; mantem marcas."""
        if board is not None and board.slot_sessions.get(slot) == session_id:
            board.clear_slot(slot)
        self._invalidate_slot_cache(board, slot)
        rec = self.vault.get(session_id)
        if rec is not None:
            privada = self._is_private_session(session_id, rec=rec, victim=victim)
            snap = None
            if privada:
                fn = getattr(self, "_snapshot_file_of", None)
                if fn is not None:
                    snap = fn(rec)
                self.mark_session_private(session_id)
                if snap is not None:
                    drop = getattr(self, "drop_snapshot_file", None)
                    if drop is not None:
                        drop(snap.name)
            rec.board = None
            rec.slot = None
            rec.tokens = 0
        self.virt.forget(session_id)
        if self.metrics is not None and board is not None:
            self.metrics._safe(self.metrics.scheduler_virtual_eviction,
                               board.backend, reason, "discarded")
        log.info("scheduler: sessoes virtuais: %s privada descartada de %s/%s sem save "
                 "(marcas de privacidade mantidas)", session_id,
                 getattr(board, "backend", "?"), slot)
