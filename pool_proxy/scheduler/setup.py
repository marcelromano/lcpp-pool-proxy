"""Troca de setup: drain, migracao, recarga e readmissao (S9).

Ver `switch_setup`. Nada aqui abre socket para engine: o atuador e' o `ParkOps`, e
a janela gpu-run e' consultada pelo `gpu_windows` do scheduler.
"""

from __future__ import annotations

import asyncio
import logging
import time

from typing import Any

from ..config import PlacementCfg
from .boards import BoardState, BoardStatus
from .migration import MigrationTrigger
from .queue import GPU_WINDOW_SWITCH_REASONS

log = logging.getLogger("pool_proxy.scheduler")


class SetupMixin:
    """Parte de `GlobalScheduler` dona da **troca de setup** (S9).

`drain -> migra -> recarrega -> readmite`, com rollback explicito, fence de janela
gpu-run, placement mantido sem engine (t2169) e readmissao das sessoes estacionadas."""

    def serves_product(self, product: str) -> bool:
        """O setup ATIVO tem placa para este produto (t2160)."""
        return any(b.product == product for b in self.boards.values())

    def setup_modes(self) -> list[str]:
        return sorted(self.units_cfg.modes)

    def start_setup_switch(self, target_setup: str, reason: str = "manual") -> dict[str, Any]:
        """Agenda a troca de setup e devolve na hora o estado aceito (t2160).

        O endpoint (`POST /pool/setup`) nao pode ficar aberto os 20–60 s de uma troca com
        parada/subida de engine: aceita (202), a troca corre em background e o cliente
        acompanha `/stats` (`scheduler.setup`, `scheduler.switching`,
        `scheduler.last_switch`). Uma troca por vez (`_switch_lock` + `self.switching`).
        """
        if target_setup not in self.units_cfg.modes:
            raise ValueError(f"setup desconhecido: {target_setup}")
        if self.switching is not None:
            raise RuntimeError(f"troca em andamento para {self.switching}")
        task = asyncio.get_running_loop().create_task(
            self._run_setup_switch(target_setup, reason, pin=True))
        self._switch_tasks.add(task)
        task.add_done_callback(self._switch_tasks.discard)
        return {"accepted": True, "from": self.setup, "to": target_setup, "reason": reason}

    async def _run_setup_switch(self, target_setup: str, reason: str, *,
                                pin: bool = False) -> bool:
        started = self.clock()
        info: dict[str, Any] = {"from": self.setup, "to": target_setup, "reason": reason,
                                "started_at": time.time(), "ok": None, "error": None}
        try:
            info["ok"] = await self.switch_setup(target_setup, reason)
        except Exception as exc:          # noqa: BLE001 - a task nao pode morrer sem registro
            info["ok"] = False
            info["error"] = f"{type(exc).__name__}: {exc}"
            log.exception("scheduler: troca de setup %s falhou", target_setup)
        info["finished_at"] = time.time()
        info["seconds"] = round(self.clock() - started, 3)
        info["setup"] = self.setup
        if info["ok"] and pin and self.unit_router is not None:
            # t2160: setup escolhido a mao (`/pool/setup`) fica fixado ate um novo pedido;
            # troca por demanda/idle (worker) nao fixa nada.
            self.unit_router.pinned = target_setup != self.units_cfg.default_mode
        self.last_switch = info
        return bool(info["ok"])

    async def switch_setup(
        self,
        target_setup: str,
        reason: str = "manual",
        drain_timeout_s: float | None = None,
    ) -> bool:
        """Troca o setup do parque sem perder sessoes: drain -> migra -> recarrega -> readmite."""
        if target_setup not in self.units_cfg.modes:
            raise ValueError(f"setup desconhecido: {target_setup}")
        if target_setup == self.setup:
            return True

        async with self._switch_lock:
            await self.gpu_windows.refresh(force=True)
            frm = self.setup
            if target_setup == frm:
                return True
            self.switching = target_setup
            if self.before_setup_switch is not None:
                fenced = False
                try:
                    fenced = await self.before_setup_switch()
                finally:
                    if not fenced:
                        self.switching = None
                        self._notify_waiters()
                if not fenced:
                    return False
            t0 = self.clock()
            old_pls = self.placements_for_setup(frm)
            new_pls = self.placements_for_setup(target_setup)
            old_keys = {(p.product, p.backend, tuple(p.units)): p for p in old_pls}
            new_keys = {(p.product, p.backend, tuple(p.units)): p for p in new_pls}
            kept_backends = {k[1] for k in old_keys.keys() & new_keys.keys()}
            stop_backends = sorted({k[1] for k in old_keys.keys() - new_keys.keys()} - kept_backends)
            start_pls = [p for k, p in new_keys.items() if k not in old_keys]
            # No stop, drain, save or start is permitted on a ceded board (t2272).
            # t2275: the exclusion is UNCONDITIONAL (not limited to the non-failover
            # reasons) so a failover can never carry a placement on a board that
            # holds a running/reserved/hold ticket into `start_pls`.
            blocked_starts = [p for p in start_pls if self.gpu_windows.blocked(p.units)]
            # t2318: failover sob demanda e volta por inatividade sao as duas unicas trocas
            # que PODEM tocar um setup com placement cercado — e mesmo nelas o start do
            # placement cercado e' filtrado abaixo (`blocked` nunca sobe engine).
            if blocked_starts and reason not in GPU_WINDOW_SWITCH_REASONS:
                self.switching = None
                return False
            start_pls = [p for p in start_pls if not self.gpu_windows.blocked(p.units)]
            stop_backends = [b for b in stop_backends if not any(
                p.backend == b and self.gpu_windows.blocked(p.units) for p in old_pls)]
            # t2169: placement MANTIDO pelos dois setups mas com a engine fora do ar (ex.:
            # `u-rx-27b` parada pelo watchdog termico, unit `failed`) nao era religado — a
            # troca so ativava placement NOVO. Sem isto o `reset-failed` + `start` do
            # `engine-ctl` (que o atuador chama) nunca era alcancado e o setup entrava com
            # uma placa a menos (S-35N -> S-AG em 22/11, t2168).
            kept_down = [p for k, p in new_keys.items()
                         if k in old_keys and not self._kept_ready(p)]

            log.info("scheduler: troca setup %s -> %s (%s); drenar %s",
                     frm, target_setup, reason, stop_backends or "nada")

            # 1. DRAIN (fecha admissao nas placas que saem; as que ficam seguem servindo)
            for bname in stop_backends:
                if bname in self.boards:
                    self.boards[bname].draining = True
                    self.boards[bname].switching = True
            self._publish_board_metrics()

            drain_budget = float(
                self.units_cfg.drain_timeout_s if drain_timeout_s is None else drain_timeout_s
            )
            drain_deadline = self.clock() + drain_budget
            while any(self.boards[b].inflight > 0 for b in stop_backends if b in self.boards):
                if self.clock() >= drain_deadline:
                    for bname in stop_backends:
                        if bname in self.boards:
                            self.boards[bname].draining = False
                            self.boards[bname].switching = False
                    self.switching = None
                    self._publish_board_metrics()
                    self._notify_waiters()
                    if self.metrics is not None:
                        self.metrics._safe(self.metrics.scheduler_setup_switch, frm, target_setup,
                                           "drain_timeout", reason)
                    return False
                await self.sleep(0.02)

            if self.ops is not None:
                for bname in stop_backends:
                    left = max(0.01, drain_deadline - self.clock())
                    ok = await self.ops.drain(bname, left)
                    if not ok:
                        for rb in stop_backends:
                            if rb in self.boards:
                                self.boards[rb].draining = False
                                self.boards[rb].switching = False
                        self.switching = None
                        self._publish_board_metrics()
                        self._notify_waiters()
                        return False

            # 2. MIGRA sessoes residentes nas placas drenadas
            parked_for_restore: list[str] = []
            for bname in stop_backends:
                sessions = list(self.vault.sessions_on(bname))
                for rec in sessions:
                    # Verifica se alguma placa que PERMANECE no ar serve o mesmo produto com slot livre
                    survivor = next(
                        (
                            self.boards[k] for k in kept_backends
                            if k in self.boards and self.boards[k].product == rec.product
                            and self.boards[k].status == BoardStatus.AVAILABLE
                            and self.boards[k].slots_free > 0
                        ),
                        None,
                    )
                    if survivor is not None:
                        target_slot = survivor.pick_slot_for(rec.session_id)
                        plan = await self.plan_migration(
                            rec.session_id, survivor.backend, MigrationTrigger.SETUP_SWITCH,
                            source_board=bname, target_slot=target_slot,
                        )
                        await self.execute_migration(plan)
                    else:
                        plan = await self.plan_migration(
                            rec.session_id, None, MigrationTrigger.SETUP_SWITCH,
                            source_board=bname,
                        )
                        await self.execute_migration(plan)
                        parked_for_restore.append(rec.session_id)
                        self._parked_by_switch.add(rec.session_id)

            # 3. RECARREGA (desativa antigas, ativa novas)
            activated: list[PlacementCfg] = []
            try:
                if self.ops is not None:
                    for bname in stop_backends:
                        await self.gpu_windows.refresh(force=True)
                        old_pl = next(p for p in old_pls if p.backend == bname)
                        if not self.gpu_windows.blocked(old_pl.units):
                            await self.ops.deactivate(bname)
                    for pl in start_pls:
                        await self.gpu_windows.refresh(force=True)
                        if self._can_activate(pl):
                            await self.ops.activate(pl.backend, pl.model or pl.product)
                            activated.append(pl)
                    # t2169: religa o placement mantido que ficou sem engine. Melhor esforco:
                    # se a placa nao subir (termica/ssh), o setup ainda entra e a placa fica
                    # ABSENT pelo health check — o rollback por causa dela faria churn de
                    # engine e poderia repetir o gatilho termico.
                    for pl in kept_down:
                        await self.gpu_windows.refresh(force=True)
                        if not self._can_activate(pl):
                            continue
                        try:
                            await self.ops.activate(pl.backend, pl.model or pl.product)
                            activated.append(pl)
                        except Exception as exc:      # noqa: BLE001 - placa segue ausente
                            log.warning("scheduler: placement mantido %s nao religou (%s); "
                                        "placa segue fora do setup", pl.backend, exc)
                # Reconstroi dicionario de placas preservando as mantidas intactas
                next_boards: dict[str, BoardState] = {}
                for pl in new_pls:
                    if pl.backend in kept_backends and pl.backend in self.boards:
                        b = self.boards[pl.backend]
                        b.setup = target_setup
                        next_boards[pl.backend] = b
                    elif pl.backend not in next_boards:
                        nb = self._build_board(target_setup, pl)
                        if self.ops is not None:
                            nb.unit_present = all(bool(self.ops.unit_available(u)) for u in pl.units)
                            nb.http_healthy = bool(self.ops.backend_ready(pl.backend))
                        next_boards[pl.backend] = nb
                self.boards = next_boards
                self.gpu_windows.mark_boards()
                self.setup = target_setup
                if self.unit_router is not None:
                    self.unit_router.mode = target_setup
                    self.unit_router._mode_since = self.clock()
                    self.unit_router._last_use = self.clock()
                    self.unit_router._unit_products = {}
                    for b in next_boards.values():
                        for u in b.units:
                            self.unit_router._unit_products.setdefault(u, b.product)
                    if hasattr(self.unit_router, "_set_gauge"):
                        self.unit_router._set_gauge()
                if self.health_collector is not None:
                    for pl in new_pls:
                        if (pl.backend not in kept_backends
                                or pl in kept_down) and pl.backend in self.boards:
                            await self.collect_board_health(pl.backend)
            except Exception as exc:
                log.error("scheduler: falha ao recarregar setup %s (%s); rollback", target_setup, exc)
                # t2160: fecha o estado ANTES do rollback. Se a reativacao da engine antiga
                # tambem falhar (ssh/unit), o scheduler nao pode ficar preso em `switching`
                # para sempre (o `/pool/setup` seguinte levava 409 ate um restart do pool).
                for bname in stop_backends:
                    if bname in self.boards:
                        self.boards[bname].draining = False
                        self.boards[bname].switching = False
                self.switching = None
                self._publish_board_metrics()
                self._notify_waiters()
                if self.ops is not None:
                    for pl in activated:
                        try:
                            await self.gpu_windows.refresh(force=True)
                            if not self.gpu_windows.blocked(pl.units):
                                await self.ops.deactivate(pl.backend)
                        except Exception:
                            log.exception("scheduler: rollback de %s falhou", pl.backend)
                    for pl in old_pls:
                        await self.gpu_windows.refresh(force=True)
                        if pl.backend in stop_backends and self._can_activate(pl):
                            try:
                                await self.ops.activate(pl.backend, pl.model or pl.product)
                            except Exception:
                                log.exception("scheduler: reativacao de %s no rollback falhou",
                                              pl.backend)
                if self.metrics is not None:
                    self.metrics._safe(self.metrics.scheduler_setup_switch, frm, target_setup,
                                              "failed", reason)
                return False

            # 4. READMITE sessoes estacionadas para as novas placas + acorda fila global
            # t2198: uma sessao estacionada por uma troca ANTERIOR (ex.: o 35B que saiu no
            # S-MIX -> S-FN) volta aqui, quando um setup que serve o produto dela entra —
            # sem esperar o proximo turno para o restore do cofre.
            for sid in sorted(self._parked_by_switch - set(parked_for_restore)):
                rec = self.vault.get(sid)
                if rec is None:
                    self._parked_by_switch.discard(sid)      # saida do cofre: nao ha o que voltar
                elif self._setup_serves_product(target_setup, rec.product):
                    parked_for_restore.append(sid)
            for sid in parked_for_restore:
                rec = self.vault.get(sid)
                if rec is None:
                    continue
                cands = [
                    b for b in self.boards.values()
                    if b.product == rec.product and b.status == BoardStatus.AVAILABLE and b.slots_free > 0
                ]
                if cands:
                    dst = min(cands, key=lambda b: self._rank_board(b, rec.product, rec.tokens, 0))
                    dst_slot = dst.pick_slot_for(sid)
                    if dst_slot is not None:
                        plan = await self.plan_migration(
                            sid, dst.backend, MigrationTrigger.SETUP_SWITCH, target_slot=dst_slot,
                        )
                        await self.execute_migration(plan)
                        self._parked_by_switch.discard(sid)

            # t2395 (F-051 sug. 5): a readmissao acima restaura sessoes em slots que a
            # engine nao reconhece como "com tarefa". Depois da troca, a tabela de posse e'
            # confrontada com o `/slots` do setup novo: nenhuma sessao `vram` fantasma.
            try:
                await self.reconcile_virtual_sessions()
            except Exception:         # noqa: BLE001 - observacao nao derruba a troca de setup
                log.exception("scheduler: reconciliacao das sessoes virtuais falhou apos a troca")
            self.switching = None
            if self.on_demand is not None:
                # t2198: o relogio da troca automatica comeca a contar daqui (nao da
                # primeira vez que o ciclo do worker observar o setup novo).
                self.on_demand.note_switch(target_setup)
            self._publish_board_metrics()
            self._notify_waiters()
            await self._dispatch_pending()
            if self.metrics is not None:
                self.metrics._safe(self.metrics.scheduler_setup_switch, frm, target_setup,
                                          "ok", reason)
            log.info("scheduler: setup %s -> %s concluido em %.3fs", frm, target_setup, self.clock() - t0)
            return True

    def _setup_serves_product(self, setup: str, product: str) -> bool:
        """O setup tem placa para o produto? (t2198: readmissao de sessao estacionada)."""
        mode = self.units_cfg.modes.get(setup)
        return bool(mode) and any(p.product == product for p in mode.placements)

    def _kept_ready(self, pl: PlacementCfg) -> bool:
        """O placement mantido esta de pe? (t2169) Sem `ops`/duvida, vale "sim".

        `backend_ready` ja e fail-closed no caminho de admissao: aqui ele so decide se a
        troca de setup precisa chamar `activate` de novo na placa que os dois setups tem.
        """
        if self.ops is None:
            return True
        try:
            return bool(self.ops.backend_ready(pl.backend))
        except Exception:          # noqa: BLE001 - sem resposta, nao religa por conta propria
            return True

    def _can_activate(self, pl: PlacementCfg) -> bool:
        """Pode ativar o placement? (t2160)

        Com atuador (`ops.controls_engines`) o pool sobe a engine: a unidade nao precisa
        estar de pe agora — so existir (host alcancavel). Sem atuador mantem-se o gate da
        t2154: so ativa placement cujas unidades ja tem algum backend saudavel.
        """
        if self.gpu_windows.blocked(pl.units):
            return False
        if getattr(self.ops, "controls_engines", False):
            return True
        return all(bool(self.ops.unit_available(u)) for u in pl.units)
