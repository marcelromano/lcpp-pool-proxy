"""Reconcile a deferred return to the declared scheduler setup (F-719)."""
import inspect
import logging


log = logging.getLogger("pool_proxy.scheduler")


class _SlotWindowBlocked(Exception):
    """A gpu-run window opened during a modular slot switch without physical uncertainty."""


class SetupReconcileMixin:
    def _modular_involved(self, current: str, plan) -> set[str]:
        from .modular_slots import target_placements

        cur_pls = self.placements_for_setup(current)
        tgt_pls = target_placements(self.units_cfg, self.modular.cfg, plan) or ()
        units = {u for p in (*cur_pls, *tgt_pls) for u in p.units}
        involved = {p.backend for p in (*cur_pls, *tgt_pls)}
        for preset in self.modular.cfg.presets.values():
            if self.modular.cfg.phys(preset.slot) & units:
                involved.add(preset.backend)
        return involved

    async def _probe_physical_inventory(self, involved: set[str] | None = None) -> set[str] | None:
        inv_fn = self.ops.physical_inventory
        if involved is not None and "involved" in inspect.signature(inv_fn).parameters:
            return await inv_fn(involved=involved)
        return await inv_fn()

    async def reconcile_physical_occupancy(self) -> bool:
        """Re-probe physical inventory and clear actuation_uncertain when exact occupancy holds.

        F-936 follow-up: tambem cobre `unit_router.broken_boot` (sync_physical falhou no
        boot — engine ainda carregando); a prova e' a mesma (sync_physical /health).

        F-984: a prova e' car(a (SSH + /health por backend), entao uma falha agenda a
        proxima sonda para `clock + mode_fail_backoff_s`. O timer e' unico para
        `actuation_uncertain` e `broken_boot` e zera na prova exata: sem isso, cada
        `modular.tick()` no estado `broken` re-sondava sem limite (o ramo `broken`
        sai antes do `eval_interval_s`).
        """
        uncertain = getattr(self, "actuation_uncertain", False)
        boot = (self.unit_router is not None
                and getattr(self.unit_router, "broken_boot", False))
        if not (uncertain or boot):
            self._phys_reconcile_next_at = 0.0
            return True
        if (not self.units_cfg.scheduler.modular_slots or self.unit_router is None
                or self.ops is None or not getattr(self.ops, "controls_engines", False)
                or self.switching is not None):
            return False
        async with self._switch_lock:
            if not (getattr(self, "actuation_uncertain", False)
                    or getattr(self.unit_router, "broken_boot", False)):
                return True
            if self.switching is not None:
                return False
            now = self.clock()
            if now < self._phys_reconcile_next_at:
                return False
            mode = await self.unit_router.sync_physical()
            backoff = float(self.units_cfg.mode_fail_backoff_s)
            if self.switching is not None or mode is None or self.unit_router.broken:
                # Falha (ou troca concorrente que invalidou a prova): nao re-sondar
                # no tick seguinte. O log diz quando a proxima prova acontece para
                # quem acompanha o `actuation_uncertain`/`broken_boot` travado.
                self._phys_reconcile_next_at = self.clock() + backoff
                log.info("scheduler: sonda fisica falhou; proxima em %.1fs", backoff)
                return False
            self._phys_reconcile_next_at = 0.0
            self.actuation_uncertain = False
            self.sync_from_units()
            if getattr(self, "modular", None) is not None:
                self.modular.last_setup = self.setup
            log.info("scheduler: ocupacao fisica reconciliada em %s; trava limpa", self.setup)
            return True

    def _clear_board_switch_flags(self, stop_backends) -> None:
        for bname in stop_backends:
            if bname in self.boards:
                self.boards[bname].draining = False
                self.boards[bname].switching = False

    def _abort_slot_window(self, old_pls, deactivated: set[str], activated: list,
                           frm: str, target_setup: str) -> bool:
        from .setup import SetupSwitchRefused

        known_running = ({p.backend for p in old_pls} - deactivated) | {
            p.backend for p in activated
        }
        if (deactivated or activated) and self.unit_router is not None:
            self.unit_router.sync(known_running, exact=True)
            self.sync_from_units()
            if getattr(self, "modular", None) is not None:
                self.modular.last_setup = self.setup
        return self._refuse_switch(SetupSwitchRefused(
            "gpu_window", "janela gpu-run abriu durante a troca", status=503), frm, target_setup)

    async def _modular_preflight(self, source, plan, current):
        from .setup import SetupSwitchRefused
        from ..modular import plan as evaluate

        modular = self.modular
        if (source != current or self.switching or self._f864_launch_active()
                or not modular.active):
            return SetupSwitchRefused("stale_plan", "plano modular perdeu o estado de origem")
        actual = await self._probe_physical_inventory(self._modular_involved(current, plan))
        if actual != {p.backend for p in self.placements_for_setup(current)}:
            self.actuation_uncertain = True
            return SetupSwitchRefused("physical_state_unknown", "ocupacao nao confirma origem",
                                      status=503)
        await self.gpu_windows.refresh(force=True)
        if getattr(self.unit_router, "pinned", False):
            return SetupSwitchRefused("pinned", "setup fixado manualmente")
        now = self.clock()
        fresh = evaluate(modular.cfg, modular.state(now), now)
        if fresh.target != plan.target or fresh.reason != plan.reason:
            return SetupSwitchRefused("stale_plan", "demanda, ociosidade ou fences mudaram")
        return None

    # -- F-719: divida com o setup DECLARADO -------------------------------
    def _note_declared_intent(self, target_setup: str) -> None:
        """A troca pedida era a volta ao DECLARADO e falhou: a divida fica anotada.

        Sem isto o parque ficava preso no setup EFETIVO (`setup=S-Q4`) enquanto o
        DECLARADO (`S-MIX`) era so' uma linha no `/stats`: foi o incidente de 08/12, com o
        35B de producao parado ate alguem repetir o `POST /pool/setup` a mao.
        """
        declared = self.units_cfg.default_mode
        if not declared or target_setup != declared or self.setup == declared:
            return
        if declared not in self.units_cfg.modes:
            return
        self.declared_pending = declared
        log.warning("scheduler: setup efetivo %s != declarado %s; reconciliacao pendente "
                    "(o parque volta ao declarado assim que a placa desocupar)",
                    self.setup, declared)

    async def reconcile_declared_setup(self) -> bool:
        """Volta ao setup DECLARADO quando o efetivo ficou preso longe dele (F-719).

        Condicoes: existe divida anotada (`declared_pending`, criada por uma troca para o
        declarado que foi recusada), nao ha troca em andamento, nenhum ticket `gpu-run`
        vivo e nenhuma janela recem-fechada (a mesma histerese `gpu_window_restore_s` da
        volta pos-janela). A reconciliacao e' do WORKER, nao de um relogio de parede: cada
        ciclo de 250 ms tenta de novo depois do `mode_fail_backoff_s`.

        Por que nao "efetivo != declarado" puro: os setups sob demanda (`S-Q4`, `S-INK`,
        `S-FN`) e o `load_switch` montam setups NAO declarados de proposito — reconciliar
        por desigualdade desmontaria a escolha deles no ciclo seguinte. A divida so' nasce
        de uma tentativa RECUSADA de voltar ao declarado.
        """
        target = self.declared_pending
        if not target:
            return False
        if self.setup == target:
            self.declared_pending = None
            return False
        if target not in self.units_cfg.modes:
            self.declared_pending = None
            return False
        now = self.clock()
        if self.switching is not None or now < self._reconcile_next_at:
            return False
        windows = self.gpu_windows
        if windows.enabled:
            # Ticket vivo (ou janela fina): a placa nao e' nossa — nao ha o que reconciliar.
            if windows.active or windows.fine_active:
                return False
            if (windows.clear_since is not None
                    and now - windows.clear_since < self.cfg.gpu_window_restore_s):
                return False
        log.warning("scheduler: reconciliando setup efetivo %s -> declarado %s",
                    self.setup, target)
        if await self.switch_setup(target, "reconcile-declared"):
            self.declared_pending = None
            log.info("scheduler: setup reconciliado no DECLARADO %s", target)
            return True
        self._reconcile_next_at = self.clock() + float(self.units_cfg.mode_fail_backoff_s)
        return False
