"""F-995: preservar o KV residente quando a troca de epoch e' esperada por janela gpu-run.

`invalidate_board_sessions` limpava `slot_sessions`/`slot_tokens` sem chamar a engine. Num
restart de janela (`gpu-run` com ticket OBSERVADO) a sessao residente ainda tinha KV vivo
e podia nao ter snapshot: virava `cold` apesar de save/restore v4 serem compativeis.

Um modulo proprio mantem `vault.py`/`migration.py` abaixo do teto de 900 linhas (teste
t2497) e impede que a fachada `GlobalScheduler` passe de 600. As funcoes sao mixins
ligadas ao scheduler pelo `__init__`, sem mudar assinaturas publicas.
"""
from __future__ import annotations

import asyncio
import logging

from ..virtual_slots import VirtualSlotRefused

log = logging.getLogger("pool_proxy.scheduler")


class WindowEpochParkMixin:
    """Salva o KV antes da invalidacao somente com ticket real de gpu-run."""

    _epoch_park_tasks: set[asyncio.Task]

    def init_window_epoch_park(self) -> None:
        self._epoch_park_tasks = set()

    async def _drain_window_epoch_parks(self) -> None:
        """Shutdown: nenhum save de janela pode ficar solto depois do stop()."""
        for task in list(self._epoch_park_tasks):
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass
        self._epoch_park_tasks.clear()

    def _needs_window_epoch_save(self, backend: str) -> list[tuple[int, str]]:
        board = self.boards.get(backend)
        if board is None or not self.gpu_windows.ticket_held(board.units):
            return []
        return [
            (slot, sid) for slot, sid in board.slot_sessions.items()
            if sid and sid not in self._inflight_sessions and slot not in board.slot_busy
            and (rec := self.vault.get(sid)) is not None
            and rec.board == backend and rec.slot == slot and rec.tokens
            and not rec.no_kv_persist and not self._snapshot_belongs_to(rec, sid)
        ]

    def _defer_window_epoch_park(self, backend: str, reason: str,
                                 old_epoch: str | None = None,
                                 new_epoch: str | None = None) -> bool:
        """Agenda save + invalidacao; False = chamador deve invalidar agora (sync)."""
        if not self._needs_window_epoch_save(backend):
            return False

        async def _run() -> None:
            try:
                await self.park_resident_for_window_epoch(backend, reason=reason)
            finally:
                self.invalidate_board_sessions(
                    backend, reason=reason, old_epoch=old_epoch, new_epoch=new_epoch)

        task = asyncio.get_running_loop().create_task(_run())
        self._epoch_park_tasks.add(task)
        task.add_done_callback(self._epoch_park_tasks.discard)
        return True

    async def park_resident_for_window_epoch(self, backend: str, *, reason: str) -> int:
        """Estaciona no cofre toda sessao residente que ainda nao tem snapshot proprio.

        Falha de save/espaco preserva a posse atual (`_park_session` recusa antes de
        limpar). Fora de janela observada nao ha' efeito: fail-closed intacto.
        """
        if not self._needs_window_epoch_save(backend):
            return 0
        board = self.boards.get(backend)
        parked = 0
        for slot, sid in list(board.slot_sessions.items()):
            if (slot, sid) not in self._needs_window_epoch_save(backend):
                continue
            if self.boards.get(backend) is not board or board.slot_sessions.get(slot) != sid:
                continue
            rec = self.vault.get(sid)
            if rec is None:
                continue
            need = max(self._vault_need_bytes(rec),
                       self.virt.kv_bytes(max(rec.tokens, board.slot_tokens.get(slot, 0)),
                                          rec.product))
            board.slot_busy.add(slot)
            self._inflight_sessions[sid] = 1
            self._window_evacuating.add(sid)
            try:
                if await self._park_session(backend, slot, sid, board.model,
                                            reason="gpu_window", need_bytes=need):
                    if board.slot_sessions.get(slot) == sid:
                        board.clear_slot(slot)
                    parked += 1
            except VirtualSlotRefused:
                log.warning("scheduler: F-995 epoch %s em %s nao estacionou %s: "
                            "save recusado; KV residente preservado", reason, backend, sid)
            finally:
                self._window_evacuating.discard(sid)
                self._inflight_sessions.pop(sid, None)
                board.slot_busy.discard(slot)
        return parked
