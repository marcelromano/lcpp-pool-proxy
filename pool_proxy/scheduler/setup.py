"""Troca de setup: drain, migracao, recarga e readmissao (S9).

Ver `switch_setup`. Nada aqui abre socket para engine: o atuador e' o `ParkOps`, e
a janela gpu-run e' consultada pelo `gpu_windows` do scheduler.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import math
import time

from typing import Any

from ..config import PlacementCfg
from ..units import ActuationUncertain
from ..virtual_slots import VirtualSlotRefused
from .boards import BoardState
from .migration import MigrationTrigger
from .modular_slots import target_placements
from .queue import GPU_WINDOW_SWITCH_REASONS
from .setup_cost import SetupCostMixin
from .setup_reconcile import SetupReconcileMixin


log = logging.getLogger("pool_proxy.scheduler")


class SetupSwitchRefused(Exception):
    """Troca de setup recusada por um motivo NOMEADO (F-719, incidente de 08/12).

    Antes desta classe a recusa era um `return False` mudo: o `POST /pool/setup S-MIX`
    respondia 202, a troca morria em 2-6 ms e o `/stats` mostrava
    `last_switch {"from": "S-Q4", "to": "S-MIX", "ok": false, "error": null}` — sem uma
    linha no journal. O parque ficou com `setup=S-Q4` e `declared=S-MIX` e ninguem sabia
    que a placa estava cercada por um ticket `gpu-run`. Quem recusa devolve `reason`
    (codigo estavel), `message` (frase para o operador) e `retry_after_s`; o endpoint
    traduz isso em 4xx/5xx + `Retry-After` em vez de aceitar e falhar calado.

    `reason` e' vocabulario estavel (vai para o journal e para o `/stats`):
    `gpu_window`, `sidecar_fence`, `drain_timeout`, `drain_failed`, `reload_failed`.
    """

    def __init__(self, reason: str, message: str = "", *,
                 retry_after_s: float | None = None, status: int = 409) -> None:
        self.reason = str(reason)
        self.message = str(message or reason)
        self.retry_after_s = retry_after_s
        self.status = int(status)
        super().__init__(self.message)

    @property
    def retry_after(self) -> int:
        """`Retry-After` em segundos inteiros (>= 1); `0` quando nao ha estimativa."""
        if self.retry_after_s is None:
            return 0
        return max(1, int(math.ceil(float(self.retry_after_s))))

    def as_dict(self) -> dict[str, Any]:
        return {"reason": self.reason, "message": self.message,
                "retry_after_s": self.retry_after, "status": self.status}


class SetupMixin(SetupCostMixin, SetupReconcileMixin):
    """Parte de `GlobalScheduler` dona da **troca de setup** (S9).

`drain -> migra -> recarrega -> readmite`, com rollback explicito, fence de janela
gpu-run, placement mantido sem engine (t2169) e readmissao das sessoes estacionadas."""

    def serves_product(self, product: str) -> bool:
        """O setup ATIVO tem placa para este produto (t2160)."""
        return any(b.product == product for b in self.boards.values())

    def least_busy_loaded(self, prompt_tokens: int, max_tokens: int) -> str | None:
        """Produto da placa MAIS OCIOSA ja carregada no setup ativo (t2689) — ou `None`.

        Candidatas: placas `available` (engine no ar, saudavel e readmitida) que aceitam o
        pedido pelo MESMO criterio da admissao (`board_accepts`: produto, ctx, saude, folga
        de host). Vence a de menor `inflight`, depois menor `queued`, depois menor custo
        estimado (`est_service_s`) e por fim o nome (determinismo).

        Isto existe para o AUXILIAR de aprovacao do cliente (Hermes smart): ele precisa de
        QUALQUER modelo ja carregado, e um pedido assim nao pode ser o gatilho de uma troca
        de setup (foi o que aconteceu em 04/12: um pedido de 35B na sessao de Inkling em
        `S-INK-AMD` virou `on-demand-back`). Sem placa: `None`, e a admissao recusa na hora.
        """
        cands = [b for b in self.boards.values()
                 if self.board_accepts(b, b.product, prompt_tokens, max_tokens)]
        if not cands:
            return None
        # Desempate por CAPACIDADE do modelo, nao so' por tempo: um guardian de aprovacao
        # precisa responder uma palavra do vocabulario (`APPROVE`/`DENY`/`ESCALATE`) e o
        # modelo menor devolve outra coisa com mais frequencia (medido em 04/12: o 27B
        # respondeu "Safe" -> o cliente escala para o dono; o 35B respondeu "APPROVE"). Com
        # as duas placas ociosas, o `decode_tps` maior (modelo maior/mais rapido) ganha.
        best = min(cands, key=lambda b: (int(getattr(b, "inflight", 0) or 0),
                                        int(getattr(b, "queued", 0) or 0),
                                        -float(getattr(b, "decode_tps", 0.0) or 0.0),
                                        b.est_service_s(prompt_tokens, max_tokens),
                                        b.backend))
        return best.product

    def note_absent_demand(self, product: str) -> None:
        """Um pedido de produto fora do setup ativo foi recusado (F-416/t2578).

        E' o unico sinal que a demanda do produto PERDIDO pelo modo de sobrecarga deixa:
        sem placa, o pedido leva `503 + Retry-After` na admissao e nunca entra na fila (ao
        contrario do `hold` do `on_demand`). O `LoadSwitch` guarda o instante dessas
        recusas e volta ao setup de volta quando elas persistem (`return_demand_*`).
        """
        ls = getattr(self, "load_switch", None)
        if ls is not None:
            ls.note_demand(product)
        tr = getattr(self, "traffic", None)
        if tr is not None:
            # t2941: a recusa (`503 setup_unavailable`) e' demanda que a politica nao
            # conseguiu servir — e' o sinal mais forte da matriz (promove o produto a ativo
            # mesmo com `requests == 0` na janela).
            tr.note_demand(product)

    def setup_modes(self) -> list[str]:
        return sorted(self.units_cfg.modes)

    # -- F-719: recusa NOMEADA da troca de setup ---------------------------
    def _switch_starts(self, frm: str, target: str) -> list[PlacementCfg]:
        """Placements que a troca `frm -> target` teria de SUBIR (mesma conta do switch).

        E' a MESMA chave do `_switch_setup_locked` (`(product, backend, units)` e `new - old`),
        para o preflight do endpoint nunca divergir do que a troca de fato faria.
        """
        old_keys = {(p.product, p.backend, tuple(p.units))
                    for p in self.placements_for_setup(frm)}
        return [p for p in self.placements_for_setup(target)
                if (p.product, p.backend, tuple(p.units)) not in old_keys]

    def prefetch_setup(self, target: str) -> int:
        """Aquece o GGUF dos placements que a troca para `target` subiria (fila-pool-switch).

        Usado pelo `on_demand` com `prefetch_on_hold` quando a demanda espera piso/defer:
        so' le' o arquivo para o page cache do CT (o mesmo `ops.prefetch` da t2841), sem
        tocar engine. Devolve quantos prefetches disparou.
        """
        if self.ops is None or target not in self.units_cfg.modes:
            return 0
        return len(self._start_prefetch(self._switch_starts(self.setup, target)))

    def _blocked_starts(self, frm: str, target: str) -> list[PlacementCfg]:
        """Placements novos cercados por ticket `gpu-run` (t2275: nunca sobe engine)."""
        return [p for p in self._switch_starts(frm, target)
                if self.gpu_windows.blocked(p.units)]

    def _refusal_blocked_starts(self, frm: str, target: str,
                                reason: str) -> SetupSwitchRefused | None:
        """A recusa por placa cercada, pronta para o endpoint E para o journal."""
        # t2318: as trocas DA JANELA (failover/volta) atravessam o ticket; o start cercado
        # continua filtrado. Qualquer outro motivo (manual, aceite, reconciliacao) recusa.
        if reason in GPU_WINDOW_SWITCH_REASONS:
            return None
        blocked = self._blocked_starts(frm, target)
        if not blocked:
            return None
        units = sorted({u for p in blocked for u in p.units})
        backends = sorted({p.backend for p in blocked})
        eta = self.gpu_windows.remaining_s(units)
        if eta is None:
            eta = self.gpu_windows.retry_after()
        return SetupSwitchRefused(
            "gpu_window",
            (f"placa cercada por janela gpu-run ({','.join(units)}): troca {frm} -> "
             f"{target} adiada — subir {','.join(backends)} invadiria o ticket; aguarde o "
             f"fim da janela (~{max(1, int(math.ceil(eta)))}s) ou use uma reason de janela"),
            retry_after_s=eta, status=409)

    def _refuse_switch(self, refusal: SetupSwitchRefused, frm: str,
                       target: str) -> bool:
        """Registra a recusa (journal + `last_refusal`) e devolve `False`.

        O `switch_setup` continua devolvendo `bool` (os chamadores internos dependem disso);
        o motivo viaja em `self.last_refusal` e chega ao `/stats` por `last_switch.refused`.
        """
        self.last_refusal = refusal
        log.warning("scheduler: troca de setup %s -> %s RECUSADA (%s): %s",
                    frm, target, refusal.reason, refusal.message)
        return False

    def _preflight_refusal(self, target_setup: str, reason: str = "manual"):
        """A recusa por placa cercada (`gpu_window`), **sem** registrar nada (t2876).

        Mesma conta do `preflight_setup_switch` (`_refusal_blocked_starts`), mas pura: nao
        escreve `last_refusal` nem o journal. E' o que o `GET /pool/plan` usa para prever
        se a troca pedida seria aceita — o preflight real e' quem decide de verdade.
        Qualquer excecao (scheduler sem a tabela de placements, config quebrada) devolve
        `None`: o preflight e' consultivo e nunca derruba o pedido.
        """
        try:
            return self._refusal_blocked_starts(self.setup, target_setup, reason)
        except Exception:          # noqa: BLE001 - preflight e' consultivo, nunca 500
            return None

    def _f864_launch_active(self) -> bool:
        lock = getattr(self, "_f864_launch_lock", None)
        return lock is not None and lock.locked()

    def preflight_setup_switch(self, target_setup: str, reason: str = "manual") -> dict[str, Any]:
        """Recusas que o `POST /pool/setup` pode devolver ANTES do 202 (F-719).

        Repete so' o que e' barato e deterministico (setup desconhecido, troca em
        andamento, placa cercada por ticket). Fence dos sidecars, dreno e falha de recarga
        dependem de I/O e continuam sendo decididos no fundo — nesses casos o
        `last_switch.refused` e' quem conta a historia, sempre com motivo.
        """
        if self._f864_launch_active():
            # The ordinary request must not replace the trial's last_refusal.
            raise SetupSwitchRefused("cooperative_trial_active", "ensaio F-864 em andamento",
                                     status=409)
        if target_setup not in self.units_cfg.modes:
            raise ValueError(f"setup desconhecido: {target_setup}")
        if self.switching is not None:
            raise RuntimeError(f"troca em andamento para {self.switching}")
        if target_setup == self.setup:
            return {"accepted": True, "noop": True}
        frm = self.setup
        refusal = self._preflight_refusal(target_setup, reason)
        if refusal is not None:
            self.last_refusal = refusal
            log.warning("scheduler: troca de setup %s -> %s recusada no aceite (%s): %s",
                        frm, target_setup, refusal.reason, refusal.message)
            raise refusal
        return {"accepted": True}

    def start_setup_switch(self, target_setup: str, reason: str = "manual") -> dict[str, Any]:
        """Agenda a troca de setup e devolve na hora o estado aceito (t2160).

        O endpoint (`POST /pool/setup`) nao pode ficar aberto os 20–60 s de uma troca com
        parada/subida de engine: aceita (202), a troca corre em background e o cliente
        acompanha `/stats` (`scheduler.setup`, `scheduler.switching`,
        `scheduler.last_switch`). Uma troca por vez (`_switch_lock` + `self.switching`).
        """
        # F-719: as recusas BARATAS (placa cercada por janela gpu-run, mesma recusa que a
        # troca faria depois de drenar) sao decididas AQUI, antes do 202 — o cliente recebe
        # 4xx + `Retry-After` + `reason`, nao um `ok:false` mudo alguns segundos depois.
        self.preflight_setup_switch(target_setup, reason)
        task = asyncio.get_running_loop().create_task(
            self._run_setup_switch(target_setup, reason, pin=True))
        self._switch_tasks.add(task)
        task.add_done_callback(self._switch_tasks.discard)
        return {"accepted": True, "from": self.setup, "to": target_setup, "reason": reason}

    async def _run_setup_switch(self, target_setup: str, reason: str, *,
                                pin: bool = False, origin: str = "", expected=None) -> bool:
        # A request accepted immediately before the trial may not have run yet.
        if pin and self._f864_launch_active():
            return False
        started = self.clock()
        self.last_refusal = None
        info: dict[str, Any] = {"from": self.setup, "to": target_setup, "reason": reason,
                                "started_at": time.time(), "ok": None, "error": None}
        try:
            opts = {} if expected is None else {"_modular_expected": expected}
            info["ok"] = await self.switch_setup(target_setup, reason, origin=origin, **opts)
        except Exception as exc:          # noqa: BLE001 - a task nao pode morrer sem registro
            info["ok"] = False
            info["error"] = f"{type(exc).__name__}: {exc}"
            log.exception("scheduler: troca de setup %s falhou", target_setup)
        if not info["ok"]:
            # F-719: nunca mais `ok:false, error:null`. A recusa carrega o motivo e o ETA.
            refusal = self.last_refusal
            info["refused"] = (refusal.as_dict() if refusal is not None
                               else {"reason": "unknown", "message": "",
                                     "retry_after_s": 0, "status": 0})
            if info["error"] is None:
                info["error"] = refusal.message if refusal is not None else "troca recusada"
        info["finished_at"] = time.time()
        info["seconds"] = round(self.clock() - started, 3)
        info["setup"] = self.setup
        if info["ok"] and pin and self.unit_router is not None:
            # t2160: setup escolhido a mao (`/pool/setup`) fica fixado ate um novo pedido;
            # troca por demanda/idle (worker) nao fixa nada.
            self.unit_router.pinned = target_setup != self.units_cfg.default_mode
        self.last_switch = info
        return bool(info["ok"])

    async def switch_modular_slots(self, source, plan) -> bool:
        modular, router = self.modular, self.unit_router
        if not (modular.active and modular.cfg.modular_slots and router is not None
                and getattr(self.ops, "strict_unit_state", False)):
            return False
        placements = target_placements(self.units_cfg, modular.cfg, plan)
        if not placements:
            return False
        target = plan.named or router.record_occupancy(placements)
        if set(p.backend for p in self.placements_for_setup(target)) != {p.backend for p in placements}:
            return False
        return await self._run_setup_switch(target, "modular:" + plan.reason, origin="modular",
                                            expected=(source, plan))

    async def switch_f864(self, target_setup, scope) -> bool:
        from ..f864_switch import CooperativeSwitch
        if not isinstance(scope, CooperativeSwitch) or scope.scheduler is not self:
            raise ValueError("invalid cooperative scope")
        return await self.switch_setup(target_setup, origin="f864", _cooperative=scope)

    async def switch_setup(
        self,
        target_setup: str,
        reason: str = "manual",
        drain_timeout_s: float | None = None,
        *,
        origin: str = "",
        _cooperative=None,
        _modular_expected=None,
    ) -> bool:
        """Troca o setup do parque sem perder sessoes: drain -> migra -> recarrega -> readmite.

        t2689: limpar `switching` ate' se a readmissao falhar com `victim_busy`;
        sem isso o portao ficava preso e toda nova troca levava 409 ate' restart.
        t2942: `origin` distingue o dono automatico de manual/janela/reconciliacao (vazio).
        A origem pertence a chamada: trocas concorrentes podem esperar o mesmo lock.
        """
        self.last_refusal = None
        ok: bool | None = None
        try:
            opts = {} if _cooperative is None else {"_cooperative": _cooperative}
            if _modular_expected is not None:
                opts["_modular_expected"] = _modular_expected
            ok = await self._switch_setup_locked(target_setup, reason, drain_timeout_s,
                                                 origin=origin, **opts)
            return ok
        finally:
            if self.switching == target_setup:
                self.switching = None
                self._publish_board_metrics()
                self._notify_waiters()
            # F-719: `switch_setup` continua devolvendo `bool`, mas a INTENCAO fica registrada.
            # Se a troca pedida era a volta ao setup DECLARADO e ela foi recusada, o parque
            # nao pode ficar preso no efetivo (foi o que aconteceu em 08/12: `setup=S-Q4`,
            # `declared=S-MIX`) — o worker reconcilia quando a placa desocupar.
            if ok is None:
                pass                     # excecao: quem trata e' o chamador; nada a inferir
            elif ok:
                self.declared_pending = None
            elif origin not in {"modular", "f864"}:
                # Uma recusa modular deve passar pelo planner de novo, nao virar uma
                # volta ao default que ignora o pin e a politica de demanda.
                self._note_declared_intent(target_setup)

    async def _switch_setup_locked(
        self,
        target_setup: str,
        reason: str = "manual",
        drain_timeout_s: float | None = None,
        *,
        origin: str = "",
        _cooperative=None,
        _modular_expected=None,
    ) -> bool:
        """Corpo de `switch_setup` (chamado com o portao de `switching` ja' garantido)."""
        if target_setup not in self.units_cfg.modes and not (
                origin == "modular" and _modular_expected is not None
                and target_setup in getattr(self.unit_router, "runtime_modes", {})):
            raise ValueError(f"setup desconhecido: {target_setup}")
        if target_setup == self.setup and not getattr(self, "actuation_uncertain", False):
            return _cooperative is None

        async with self._switch_lock:
            await self.gpu_windows.refresh(force=True)
            frm = self.setup
            if getattr(self, "actuation_uncertain", False):
                return self._refuse_switch(SetupSwitchRefused(
                    "physical_state_unknown", "ocupacao fisica precisa ser confirmada",
                    status=503), frm, target_setup)
            if target_setup == frm:
                return _cooperative is None
            if _cooperative is not None:
                from ..f864_switch import BACKENDS
                decision = await _cooperative.decision()
                if (decision is None or decision[0] != target_setup or self.ops is None
                        or not getattr(self.ops, "controls_engines", False)
                        or self.switching is not None
                        or any(p.backend not in BACKENDS for setup in (frm, target_setup)
                               for p in self.placements_for_setup(setup))):
                    if _cooperative.failed:
                        return self._refuse_switch(SetupSwitchRefused(
                            "cooperative_recovery_required", "restore local ainda nao confirmado",
                            status=503), frm, target_setup)
                    return self._refuse_switch(SetupSwitchRefused(
                        "cooperative_scope_fenced", "escopo F-864 cercado", status=409),
                        frm, target_setup)
                reason = decision[1]
            # O pin pode ter entrado depois do tick modular, enquanto ele aguardava o lock.
            if origin == "modular" and getattr(self.unit_router, "pinned", False):
                return self._refuse_switch(SetupSwitchRefused(
                    "pinned", "setup fixado manualmente", status=409), frm, target_setup)
            if _modular_expected is not None:
                source, plan = _modular_expected
                refusal = await self._modular_preflight(source, plan, frm)
                if refusal is not None:
                    return self._refuse_switch(refusal, frm, target_setup)
            old_pls = self.placements_for_setup(frm)
            new_pls = self.placements_for_setup(target_setup)
            old_keys = {(p.product, p.backend, tuple(p.units)): p for p in old_pls}
            new_keys = {(p.product, p.backend, tuple(p.units)): p for p in new_pls}
            kept_backends = {k[1] for k in old_keys.keys() & new_keys.keys()}
            stop_backends = sorted({k[1] for k in old_keys.keys() - new_keys.keys()} - kept_backends)
            start_pls = [p for k, p in new_keys.items() if k not in old_keys]
            blocked_starts = self._blocked_starts(frm, target_setup)
            if _cooperative is None and blocked_starts and reason not in GPU_WINDOW_SWITCH_REASONS:
                refusal = self._refusal_blocked_starts(frm, target_setup, reason)
                if refusal is None:      # nao deveria acontecer: lista nao vazia
                    return False
                return self._refuse_switch(refusal, frm, target_setup)
            slot_switch = _modular_expected is not None
            if _cooperative is None and not slot_switch:
                start_pls = [p for p in start_pls if not self.gpu_windows.blocked(p.units)]
                stop_backends = [b for b in stop_backends if not any(
                    p.backend == b and self.gpu_windows.blocked(p.units) for p in old_pls)]
            self.switching = target_setup
            # 1. DRAIN (fecha admissao nas placas que saem antes de qualquer await / fence)
            for bname in stop_backends:
                if bname in self.boards:
                    self.boards[bname].draining = True
                    self.boards[bname].switching = True
            self._publish_board_metrics()
            if self.before_setup_switch is not None:
                fenced = False
                try:
                    fenced = await self.before_setup_switch()
                finally:
                    if not fenced:
                        self._clear_board_switch_flags(stop_backends)
                        self.switching = None
                        self._publish_board_metrics()
                        self._notify_waiters()
                if not fenced:
                    # F-719: era um `return False` mudo. O fence dos sidecars (STT/embed)
                    # segurando a placa e' transitorio: 503 para o cliente e `Retry-After`.
                    return self._refuse_switch(SetupSwitchRefused(
                        "sidecar_fence",
                        (f"fence dos sidecars (stt/embed) nao liberou a placa; troca "
                         f"{frm} -> {target_setup} adiada"),
                        retry_after_s=self.units_cfg.mode_fail_backoff_s, status=503), frm,
                        target_setup)
                if _cooperative is None and not slot_switch:
                    await self.gpu_windows.refresh(force=True)
                    start_pls = [p for p in start_pls if not self.gpu_windows.blocked(p.units)]
                    kept_stop = [b for b in stop_backends if not any(
                        p.backend == b and self.gpu_windows.blocked(p.units) for p in old_pls)]
                    if len(kept_stop) != len(stop_backends):
                        self._clear_board_switch_flags(set(stop_backends) - set(kept_stop))
                        stop_backends = kept_stop
                        self._publish_board_metrics()
            t0 = self.clock()
            strict = getattr(self.ops, "strict_unit_state", False)
            # t2169: placement MANTIDO pelos dois setups mas com a engine fora do ar (ex.:
            # `u-rx-27b` parada pelo watchdog termico, unit `failed`) nao era religado — a
            # troca so ativava placement NOVO. Sem isto o `reset-failed` + `start` do
            # `engine-ctl` (que o atuador chama) nunca era alcancado e o setup entrava com
            # uma placa a menos (S-35N -> S-AG em 22/11, t2168).
            kept_down = [p for k, p in new_keys.items()
                         if k in old_keys and not self._kept_ready(p)]

            log.info("scheduler: troca setup %s -> %s (%s); drenar %s",
                     frm, target_setup, reason, stop_backends or "nada")

            try:
                drain_budget = float(
                    self.units_cfg.drain_timeout_s if drain_timeout_s is None else drain_timeout_s
                )
                drain_deadline = self.clock() + drain_budget
                while any(self.boards[b].inflight > 0 for b in stop_backends if b in self.boards):
                    if self.clock() >= drain_deadline:
                        self._clear_board_switch_flags(stop_backends)
                        self.switching = None
                        self._publish_board_metrics()
                        self._notify_waiters()
                        self._note_switch_cost(self.clock() - t0, ok=False)
                        if self.metrics is not None:
                            self.metrics._safe(self.metrics.scheduler_setup_switch, frm, target_setup,
                                               "drain_timeout", reason, None,
                                               self.clock() - t0)
                        return self._refuse_switch(SetupSwitchRefused(
                            "drain_timeout",
                            (f"dreno de {','.join(stop_backends)} nao esvaziou em "
                             f"{drain_budget:.0f}s; troca {frm} -> {target_setup} adiada"),
                            retry_after_s=self.units_cfg.mode_fail_backoff_s), frm, target_setup)
                    await self.sleep(0.02)

                if self.ops is not None:
                    for bname in stop_backends:
                        left = max(0.01, drain_deadline - self.clock())
                        ok = await self.ops.drain(bname, left)
                        if not ok:
                            self._clear_board_switch_flags(stop_backends)
                            self.switching = None
                            self._publish_board_metrics()
                            self._notify_waiters()
                            return self._refuse_switch(SetupSwitchRefused(
                                "drain_failed",
                                (f"o atuador recusou o dreno de {bname}; troca {frm} -> "
                                 f"{target_setup} adiada"),
                                retry_after_s=self.units_cfg.mode_fail_backoff_s, status=503), frm,
                                target_setup)

                # 2. MIGRA sessoes residentes nas placas drenadas
                parked_for_restore: list[str] = []
                for bname in stop_backends:
                    sessions = list(self.vault.sessions_on(bname))
                    for rec in sessions:
                        # t2616/C9: a placa que PERMANECE tem de **aceitar a sessao** — antes a
                        # escolha era `next(slots_free > 0)` sem olhar ctx/produto/estado, e uma
                        # sessao maior que o ctx/slot do destino caia em `cold_fallback`
                        # (`ctx_insufficient`) perdendo o KV que o cofre tinha. Aqui o conjunto e'
                        # o mesmo da admissao (`_compatible_boards`: produto, ctx, saude e folga)
                        # e o desempate e' o `_rank_board` de sempre.
                        survivor = self._switch_survivor(rec, stop_backends)
                        plan = None
                        if survivor is not None:
                            target_slot = survivor.pick_slot_for(
                                rec.session_id, victim_rank=self._victim_rank(survivor),
                                prefer_slot=self._snapshot_origin_slot(survivor, rec.session_id))
                            plan = await self.plan_migration(
                                rec.session_id, survivor.backend, MigrationTrigger.SETUP_SWITCH,
                                source_board=bname, target_slot=target_slot,
                            )
                            if plan.mode == "cold_fallback":
                                # O destino nao prova compatibilidade (ctx/layout/identidade):
                                # parkar preserva o KV e a readmissao o restaura quando houver
                                # placa que o aceite. Descartar em frio aqui era perda silenciosa.
                                log.info("scheduler: troca de setup descarta %s -> %s "
                                         "(%s); estacionando no cofre", rec.session_id,
                                         survivor.backend, plan.cold_fallback_reason)
                                plan = await self.plan_migration(
                                    rec.session_id, None, MigrationTrigger.SETUP_SWITCH,
                                    source_board=bname,
                                )
                        else:
                            plan = await self.plan_migration(
                                rec.session_id, None, MigrationTrigger.SETUP_SWITCH,
                                source_board=bname,
                            )
                        try:
                            await self.execute_migration(plan)
                        except VirtualSlotRefused as exc:
                            # t2689: o slot de destino ficou ocupado entre a escolha e o despejo
                            # (sessao em voo). Antes a excecao subia e a troca inteira morria;
                            # aqui o KV da sessao vai para o cofre e ela volta na readmissao
                            # ou no proximo turno — a troca segue, que e' o que o dono pediu.
                            log.warning("scheduler: troca de setup nao conseguiu mover %s para "
                                        "%s (%s); estacionando no cofre", rec.session_id,
                                        plan.target_board, exc)
                            plan = await self.plan_migration(
                                rec.session_id, None, MigrationTrigger.SETUP_SWITCH,
                                source_board=bname,
                            )
                            await self.execute_migration(plan)
                        if plan.target_board is None:
                            parked_for_restore.append(rec.session_id)
                            self._parked_by_switch.add(rec.session_id)
            except BaseException:
                # F-936: troca que MORRE no dreno/migracao tambem paga custo (t2885).
                self._note_switch_cost(self.clock() - t0, ok=False)
                self._clear_board_switch_flags(stop_backends)
                self.switching = None
                self._publish_board_metrics()
                self._notify_waiters()
                raise

            # 3. RECARREGA (desativa antigas, ativa novas)
            from .setup_reconcile import _SlotWindowBlocked
            activated: list[PlacementCfg] = []
            deactivated: set[str] = set()
            # t2841: o GGUF dos placements NOVOS vai para o page cache do CT de destino
            # enquanto a engine antiga ainda esta' parando (t2839 §3: 19,9 s -> 4,5-6,3 s de
            # carga). As tarefas disparam aqui e sao aguardadas depois do `deactivate`.
            prefetches = self._start_prefetch(start_pls)
            try:
                if self.ops is not None:
                    for bname in stop_backends:
                        await self.gpu_windows.refresh(force=True)
                        old_pl = next(p for p in old_pls if p.backend == bname)
                        if _cooperative is not None:
                            await self.ops.deactivate(bname, actuation=_cooperative.action)
                            deactivated.add(bname)
                        elif not self.gpu_windows.blocked(old_pl.units):
                            await self.ops.deactivate(bname)
                            deactivated.add(bname)
                        elif slot_switch:
                            raise _SlotWindowBlocked("gpu window entered during stop phase")
                    await self._join_prefetch(prefetches)
                    for pl in start_pls:
                        await self.gpu_windows.refresh(force=True)
                        if _cooperative is not None:
                            await self.ops.activate(pl.backend, pl.model or pl.product,
                                                    actuation=_cooperative.action)
                            activated.append(pl)
                        elif self._can_activate(pl):
                            await self.ops.activate(pl.backend, pl.model or pl.product)
                            activated.append(pl)
                        elif slot_switch:
                            raise _SlotWindowBlocked("gpu window entered during start phase")
                    # t2169: religa o placement mantido que ficou sem engine. Melhor esforco:
                    # se a placa nao subir (termica/ssh), o setup ainda entra e a placa fica
                    # ABSENT pelo health check — o rollback por causa dela faria churn de
                    # engine e poderia repetir o gatilho termico.
                    for pl in kept_down if _cooperative is None and not strict else ():
                        await self.gpu_windows.refresh(force=True)
                        if not self._can_activate(pl):
                            continue
                        try:
                            await self.ops.activate(pl.backend, pl.model or pl.product)
                            activated.append(pl)
                        except Exception as exc:      # noqa: BLE001 - placa segue ausente
                            log.warning("scheduler: placement mantido %s nao religou (%s); "
                                        "placa segue fora do setup", pl.backend, exc)
                if _cooperative is not None and not await _cooperative.confirm_target():
                    raise RuntimeError("cooperative target no longer authorized")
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
            except (Exception, asyncio.CancelledError) as exc:
                log.error("scheduler: falha ao recarregar setup %s (%s)", target_setup, exc)
                # t2160: fecha o estado ANTES do rollback. Se a reativacao da engine antiga
                # tambem falhar (ssh/unit), o scheduler nao pode ficar preso em `switching`
                # para sempre (o `/pool/setup` seguinte levava 409 ate um restart do pool).
                self._clear_board_switch_flags(stop_backends)
                self.switching = None
                self._publish_board_metrics()
                self._notify_waiters()
                # o prefetch era para o setup que falhou: nao atrasa o rollback.
                self._cancel_prefetch(prefetches)
                if isinstance(exc, _SlotWindowBlocked):
                    return self._abort_slot_window(old_pls, deactivated, activated, frm, target_setup)
                if _cooperative is not None:
                    # Lost ACK may mean the stop/start happened. Do not retry
                    # or use ordinary rollback; only native local restore can
                    # recover ownership independently of this process.
                    _cooperative.failed = True
                uncertain = strict or isinstance(exc, ActuationUncertain)
                if uncertain:
                    self.actuation_uncertain = True
                    for bname in stop_backends:
                        if bname in self.boards:
                            self.boards[bname].draining = True
                    self._publish_board_metrics()
                if isinstance(exc, asyncio.CancelledError):
                    raise
                if uncertain:
                    return self._refuse_switch(SetupSwitchRefused(
                        "physical_state_unknown", "ocupacao fisica precisa ser confirmada",
                        status=503), frm, target_setup)
                if _cooperative is not None:
                    return self._refuse_switch(SetupSwitchRefused(
                        "cooperative_recovery_required", "restore local ainda nao confirmado",
                        status=503), frm, target_setup)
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
                self._note_switch_cost(self.clock() - t0, ok=False)
                if self.metrics is not None:
                    self.metrics._safe(self.metrics.scheduler_setup_switch, frm, target_setup,
                                              "failed", reason, None,
                                              self.clock() - t0)
                return self._refuse_switch(SetupSwitchRefused(
                    "reload_failed",
                    (f"falha ao recarregar {target_setup} ({type(exc).__name__}: {exc}); "
                     f"rollback para {frm}"),
                    retry_after_s=self.units_cfg.mode_fail_backoff_s, status=503), frm, target_setup)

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
                # t2616/C9: readmissao pelo MESMO criterio da admissao (ctx/produto/saude/
                # folga) e por rank — antes bastava `slots_free > 0` e uma placa pequena
                # demais recebia a sessao, que voltava a frio no primeiro turno.
                cands = self._compatible_boards(rec.product, int(rec.tokens or 0), 0)
                cands = [b for b in cands if b.backend in self.boards]
                if cands:
                    dst = min(cands, key=lambda b: self._rank_board(b, rec.product, rec.tokens, 0))
                    # t2689: o slot de destino vem com o mesmo juiz de vitima da admissao
                    # (`_victim_rank`): slot de sessao em voo/imovel nao e' candidato. Antes
                    # o `pick_slot_for` sem rank podia escolher exatamente o slot que a
                    # admissao acabou de usar, e o `_park_slot_for` levantava
                    # `VirtualSlotRefused: victim_busy` — que abortava a troca INTEIRA (04/12
                    # 21:34) e deixava `switching` preso.
                    dst_slot = dst.pick_slot_for(sid, victim_rank=self._victim_rank(dst),
                                                 prefer_slot=self._snapshot_origin_slot(dst, sid))
                    if dst_slot is not None:
                        try:
                            plan = await self.plan_migration(
                                sid, dst.backend, MigrationTrigger.SETUP_SWITCH,
                                target_slot=dst_slot,
                            )
                            await self.execute_migration(plan)
                        except Exception as exc:      # noqa: BLE001 - uma sessao nao derruba a troca
                            # t2689: readmissao e' otimizacao (traz o KV de volta sem esperar
                            # o proximo turno), NAO pre-requisito do setup novo. Falhar aqui
                            # abortava a troca depois de tudo pronto e prendia `switching`;
                            # a sessao fica estacionada no cofre e volta na proxima admissao
                            # dela (`_compatible_boards` + restore do snapshot).
                            log.warning("scheduler: readmissao de %s em %s/%s adiada (%s: %s); "
                                        "sessao segue no cofre e volta no proximo turno",
                                        sid, dst.backend, dst_slot, type(exc).__name__, exc)
                        else:
                            self._parked_by_switch.discard(sid)

            # t2395 (F-051 sug. 5): a readmissao acima restaura sessoes em slots que a
            # engine nao reconhece como "com tarefa". Depois da troca, a tabela de posse e'
            # confrontada com o `/slots` do setup novo: nenhuma sessao `vram` fantasma.
            try:
                await self.reconcile_virtual_sessions()
            except Exception:         # noqa: BLE001 - observacao nao derruba a troca de setup
                log.exception("scheduler: reconciliacao das sessoes virtuais falhou apos a troca")
            self.switching = None
            # t2605: marca de origem para as adocoes de posse que a troca pode ter criado
            # (migracao/park_v4/readmissao) — sai no journal junto da adocao.
            if self.virt.enabled:
                for bname in self.boards:
                    self.virt.note_origin("setup_switch", backend=bname,
                                          detail=f"{frm}->{target_setup}", now=self.clock())
            if self.on_demand is not None:
                # t2198: o relogio da troca automatica comeca a contar daqui (nao da
                # primeira vez que o ciclo do worker observar o setup novo).
                # t2839: `frm` vai junto — `back_prev` devolve o parque ao setup de origem.
                self.on_demand.note_switch(target_setup, frm)
            if self.load_switch is not None:
                # F-416/t2578: a janela de sobrecarga comeca no FIM da troca (qualquer
                # troca que envolva o par, inclusive `/pool/setup`), e o cooldown conta daqui.
                self.load_switch.note_switch(target_setup)
            if self.traffic is not None:
                # t2941: qualquer troca (manual, on_demand, load_switch ou trafego) zera a
                # janela de demanda: as amostras do setup que saiu nao descrevem o atual, e o
                # cooldown/min_dwell desta politica contam do FIM da troca.
                # t2942: `frm`/`origin` deixam a SOMBRA comparar a propria decisao com a
                # troca que o dono fez de fato (concordou/discordou).
                self.traffic.note_switch(target_setup, frm,
                                         origin=origin)
            self._publish_board_metrics()
            self._notify_waiters()
            await self._dispatch_pending()
            self._note_switch_cost(self.clock() - t0, ok=True)
            if self.metrics is not None:
                self.metrics._safe(self.metrics.scheduler_setup_switch, frm, target_setup,
                                          "ok", reason, None, self.clock() - t0)
            log.info("scheduler: setup %s -> %s concluido em %.3fs", frm, target_setup, self.clock() - t0)
            return True

    def _switch_survivor(self, rec, stop_backends) -> BoardState | None:
        """Placa que PERMANECE no setup e aceita a sessao drenada (t2616/C9).

        Antes: `next(board for board in kept if board.product == rec.product and
        board.status == AVAILABLE and board.slots_free > 0)` — sem ctx, sem `_admission_ok`,
        sem desempate. Uma sessao de 40k indo para uma placa de 8k/slot era "migrada", o
        `check_v4_compatibility` recusava (`ctx_insufficient`) e o chamador caia em
        `cold_fallback`: o KV que o cofre tinha morria em silencio.

        Agora: `_compatible_boards` (produto + ctx real do slot + saude + folga, a mesma
        funcao da admissao) e o vencedor pelo `_rank_board` (afinidade/p`refer`/`est_service_s`).
        """
        cands = [b for b in self._compatible_boards(rec.product, int(rec.tokens or 0), 0)
                 if b.backend not in set(stop_backends)]
        if not cands:
            return None
        return min(cands, key=lambda b: self._rank_board(b, rec.product, int(rec.tokens or 0), 0))

    def _start_prefetch(self, start_pls: list[PlacementCfg]) -> list[asyncio.Task]:
        """Dispara o prefetch do GGUF dos placements NOVOS (t2841) — sem esperar.

        Chamado no comeco da fase de recarga e aguardado depois do `deactivate`: a leitura
        do GGUF (11,4 GB no Inkling, 3-6 s a 2-4 GB/s) cabe na janela em que a engine antiga
        esta' parando. Prefetch e' otimizacao: falha nao entra na troca.
        """
        if self.ops is None:
            return []
        loop = asyncio.get_running_loop()
        tasks: list[asyncio.Task] = []
        for pl in start_pls:
            if not self._can_activate(pl):
                # t2885: placa bloqueada (janela/ausente) nao aquece — e o `/stats` mostra
                # isso como `skipped`, nao como prefetch que falhou.
                self._prefetch_stats["skipped"] += 1
                continue
            try:
                tasks.append(loop.create_task(self.ops.prefetch(pl.backend)))
                self._prefetch_stats["fired"] += 1
            except Exception:         # noqa: BLE001 - otimizacao nunca derruba a troca
                log.exception("scheduler: prefetch de %s nao disparou", pl.backend)
                self._prefetch_stats["fail"] += 1
                self._prefetch_stats["last_error"] = "dispatch"
        return tasks

    async def _join_prefetch(self, tasks: list[asyncio.Task]) -> None:
        """Aguarda os prefetches em voo (o teto e' o do proprio `engine-ctl`).

        t2885: o desfecho entra em `self._prefetch_stats` (o `/stats.scheduler.switch_cost
        .gguf_prefetch`). Antes a falha era silenciosa: o pool seguia e o ganho medido de
        15 s por troca (t2839 §3) simplesmente nao acontecia em todas as trocas.
        """
        if not tasks:
            return
        t0 = self.clock()
        for task in asyncio.as_completed(list(tasks)):
            try:
                ok = await task
            except Exception as exc:          # noqa: BLE001 - otimizacao, nunca fatal
                self._prefetch_stats["fail"] += 1
                self._prefetch_stats["last_error"] = type(exc).__name__
            else:
                self._prefetch_stats["ok" if ok else "fail"] += 1
                if not ok:
                    self._prefetch_stats["last_error"] = "rc"
        self._prefetch_stats["last_s"] = round(self.clock() - t0, 3)

    def _cancel_prefetch(self, tasks: list[asyncio.Task]) -> None:
        for task in tasks:
            if not task.done():
                task.cancel()

    def _setup_serves_product(self, setup: str, product: str) -> bool:
        """O setup tem placa para o produto? (t2198: readmissao de sessao estacionada)."""
        return any(p.product == product for p in self.placements_for_setup(setup))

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
