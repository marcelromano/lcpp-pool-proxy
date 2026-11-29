from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
import uuid

import aiohttp
from aiohttp import web

from . import clock as clockmod
from . import config as cfgmod
from . import request_log
from . import schemas, slot_affinity
from .canary import CanaryExposure, threshold_from_env
from .counters import CounterStore
from .hooks import NullSlotProbe, SlotProbe
from .http.endpoints import EndpointsMixin
from .http.routes import RoutesMixin
from .probe import ProbeResult, ServerSlotProbe
from .metrics import Metrics
from .postsave import PRIORITY_KEY
from .modes import ModelUnavailable, ModeManager
from .routerctl import RouterCtl
from .router import BackendState, Pool, QueueTimeout, RequestInfo, forget_dirty, mark_dirty

log = logging.getLogger("pool_proxy")

# Cabecalhos nao repassados a montante. X-Conversation-Id faria a engine ignorar a
# desconexao do cliente (stream retomavel) e continuar gerando: ver doc 21.
DROP_REQ = {"x-no-kv-persist", "host", "content-length", "authorization", "x-conversation-id", "connection",
            "transfer-encoding", "keep-alive", "te", "upgrade", "accept-encoding",
            # t2369: cabecalhos de origem sao consumidos pelo pool (request-log) e nao tem
            # significado para a engine; nao vao a montante.
            "x-park-campaign", "x-pool-model-group"}
DROP_RESP = {"content-length", "transfer-encoding", "connection", "keep-alive", "content-encoding"}


_CACHE_N = re.compile(rb'"cache_n"\s*:\s*(\d+)')
# t2369: `RequestInfo` do pedido (com o probe exp24) para o request-log no momento do forward.
INFO_KEY = web.RequestKey('pool_request_info', dict)


def _cache_n(tail: bytes) -> int | None:
    """Ultimo `timings.cache_n` do corpo/ultimo trecho SSE (so engines que o enviam)."""
    m = _CACHE_N.findall(tail)
    return int(m[-1]) if m else None


class UpstreamDown(Exception):
    pass


class DirtySnapshotUnavailable(RuntimeError):
    """Backpressure: live dirty KV may not be overwritten or unloaded."""


class KvCapacity(Exception):
    """503 de admissao do backend (`kv_capacity_error`): carrega a resposta original para devolver ao cliente."""

    def __init__(self, resp):
        super().__init__("kv_capacity_error")
        self.resp = resp


def _json_object_to_schema(raw: bytes, body: dict) -> tuple[bytes, dict]:
    """llama.cpp (mainline e ik) nao impoe `json_object` sem schema; `json_schema` e imposto. Converte para um
    schema generico de objeto, para o modelo nao devolver JSON dentro de cerca de markdown."""
    rf = body.get("response_format")
    if not isinstance(rf, dict) or rf.get("type") != "json_object" or rf.get("schema"):
        return raw, body
    body = {**body, "response_format": {"type": "json_schema",
                                        "json_schema": {"name": "json_object", "schema": {"type": "object"}}}}
    return json.dumps(body, ensure_ascii=False).encode(), body


def slot_payload(body: dict, *, slot: int, reuse_tokens: int, slot_pick: str = "proxy") -> dict:
    """Corpo enviado ao engine: quem escolhe o slot (t2196/FN8b).

    `slot_pick == "proxy"` (default historico) fixa `id_slot` e forca `cache_prompt: true` — e' o
    contrato dos backends com slot-ops/cofre v4 (S-MIX, handoff), onde o slot reservado pelo proxy
    e' o endereco do snapshot.

    `slot_pick == "engine"` (backend direto sem slot-ops) NAO manda `id_slot` quando o scheduler
    nao tem prova de prefixo para esta sessao (`reuse_tokens == 0`) e preserva o `cache_prompt` do
    cliente: o engine escolhe o slot por similaridade de prefixo (LCP), que e' o que o bench
    direto faz e o que sustenta o reuso com `--cache-ram`. Medido na t2195: pelo pool
    ("selected slot by id") hit 46,5 %; no direto ("selected slot by LCP similarity", f_sim 0,99)
    hit 66,5 %. Com prova de prefixo o slot e' fixado como sempre.
    """
    payload = {**body}
    if slot_pick == "engine" and reuse_tokens <= 0:
        # sem prova de prefixo o proxy nao fixa slot algum: o `id_slot` que veio do cliente (se
        # veio) fica como esta, e o `cache_prompt` do cliente e' preservado (turno frio = false).
        payload["cache_prompt"] = bool(body.get("cache_prompt", True))
        return payload
    payload["id_slot"] = slot
    payload["cache_prompt"] = True
    return payload


def _auth(st: BackendState) -> dict[str, str]:
    key = os.environ.get(st.cfg.key_env, "") if st.cfg.key_env else ""
    return {"Authorization": f"Bearer {key}"} if key else {}


from .http.drain import DrainMixin
from .http.setup import SetupMixin


class App(SetupMixin, DrainMixin, RoutesMixin, EndpointsMixin):
    """Composicao do servico (DESENHO §3): as rotas/endpoints e os middlewares vem dos
    mixins de `pool_proxy/http/`; o ciclo de vida, a admissao e o forward ficam aqui."""

    # default no proprio tipo: testes que montam o App sem __init__ continuam vendo o
    # relogio de sistema (comportamento atual) e scheduler=None.
    clock: clockmod.Clock = clockmod.SYSTEM
    scheduler = None
    units = None

    def __init__(self, cfg: cfgmod.Config, probe: SlotProbe | None = None,
                 clock: clockmod.Clock | None = None, health_collector=None,
                 *, persist_counters: bool = False) -> None:
        self.cfg = cfg
        # F0 (DESENHO §4.3): relógio injetável, opt-in. Sem injeção = comportamento atual.
        self.clock: clockmod.Clock = clock or clockmod.SYSTEM
        self.kv_tiers_blocker = None
        self.tiers = None
        self.tier_worker = None
        # t1754: o D2 e ativado POR BACKEND. `tier_backends` e mutavel em tempo de
        # execucao (backend que volta entra sem restart) e cada tentativa e serializada
        # por `_tier_lock` para nunca duplicar gate nem escrita.
        self.tier_backends: set[str] = set()
        self._tier_lock = asyncio.Lock()
        self._tier_retry_task: asyncio.Task | None = None
        self._tier_retried_at = 0.0
        request_log.start()
        self.pool = Pool(cfg)
        from .kvprivacy import KVPrivacy
        self.kv_privacy = KVPrivacy()
        self.metrics = Metrics()
        # t2401 item 2: retrato dos contadores em `<estado>/counters.json` (sobrevive ao
        # restart). Opt-in: o processo real (`cli.main`) liga; a suite de testes nao, para
        # um teste nunca herdar contador de outro pelo diretorio de estado compartilhado.
        self.counters: CounterStore | None = CounterStore() if persist_counters else None
        # t2401 item 3: detector de canario G4b sem exposicao (limiar por ambiente).
        self.canary = CanaryExposure(threshold_from_env())
        self.probe = probe or (ServerSlotProbe(cfg.settings) if cfg.settings.probe_enabled
                               else NullSlotProbe())
        from .handoff import ColdHandoff
        self.cold_handoff = ColdHandoff(self)
        from .swap35 import Swap35
        self.swap35 = Swap35(self)
        from .sessions import LowSessions
        self.sessions = LowSessions(self)
        from .contention import ContentionHandoff
        self.contention = ContentionHandoff(self)
        from .nontext import NonText
        self.nontext = NonText(self)
        self.session: aiohttp.ClientSession | None = None
        self._health_task: asyncio.Task | None = None
        # t2409 (t2401 sug. 6): placas cujo `/slots` era ilegivel no reconcile do boot
        # (engine subindo junto com o pool). O laco de saude retoma no primeiro sample bom.
        # t2413 item 2: o conjunto mora no `GlobalScheduler` (dono unico) para aparecer no
        # `snapshot()["virtual_slots"]` e na gauge `pool_virtual_reconcile_pending`; sem
        # scheduler (parque desligado) fica um conjunto local vazio — nada a reconciliar.
        self._virt_reconcile_pending: set[str] = set()
        #: t2471/F-199: relatorio do watchdog do `_start` (etapa em voo, prazo, causa). Sai
        #: no `/stats.startup`; `timed_out` marcado = a subida abortou uma etapa pendurada.
        self.startup: dict = {}
        self.modes: dict[str, ModeManager] = {}
        self._started = False
        # t2098/R7: router de unidade (parque 3090 + RX + MI50). Inerte sem
        # `settings.units.enabled`: nenhuma task, nenhum filtro, nenhuma leitura de host.
        self.units = None
        self.scheduler = None
        if cfg.settings.units.enabled:
            from .units import PoolParkOps, UnitRouter
            self.units = UnitRouter(cfg.settings.units,
                                    PoolParkOps(self, cfg=cfg.settings.units),
                                    metrics=self.metrics, clock=self.clock.now,
                                    backends=cfg.backends)
            self.pool.unit_filter = self.units.allow_backend
            if cfg.settings.units.scheduler.enabled:
                from .scheduler import (
                    CompositeHealthCollector,
                    EngineGpuLogVramCollector,
                    GlobalScheduler,
                    RxSysfsThermalCollector,
                )
                sc = cfg.settings.units.scheduler
                from .health_bridges import bridges_from_scheduler_cfg, build_health_collector
                bridges = bridges_from_scheduler_cfg(sc)
                if health_collector is None and (sc.rx_sysfs_root or sc.gpu_log_paths
                                                 or bridges):
                    # Coletores locais (sysfs da RX / log+VRAM das engines): valem quando o
                    # pool roda na propria maquina da GPU e, na ponte R1a, como fallback dos
                    # backends que ela nao cobre (ex.: 3090 do rtx3090-host).
                    gpu_col = EngineGpuLogVramCollector(
                        sc.gpu_log_paths, min_vram_gib=sc.gpu_vram_min_gib,
                    ) if sc.gpu_log_paths else None
                    rx_col = RxSysfsThermalCollector(
                        sc.rx_sysfs_root,
                        expected_uuid=sc.rx_expected_uuid,
                        expected_power_cap_w=sc.rx_thermal_power_cap_w,
                        expected_sclk_mhz=sc.rx_thermal_sclk_mhz,
                    ) if sc.rx_sysfs_root else None
                    local = CompositeHealthCollector(
                        gpu_collector=gpu_col, rx_collector=rx_col,
                    ) if (gpu_col or rx_col) else None
                    if bridges:
                        # R1c: uma ou varias pontes (rx-host :8010 + rtx3090-host :8011). Com uma
                        # so continua sendo o `HttpHealthCollector` da t2151; com varias,
                        # cada backend vai para a ponte que o publica.
                        for br in bridges:
                            if not br.expected_uuid:
                                br.expected_uuid = sc.rx_expected_uuid
                        health_collector = build_health_collector(
                            bridges, fallback=local, min_vram_gib=sc.gpu_vram_min_gib,
                            metrics=self.metrics,
                        )
                    else:
                        health_collector = local
                self.scheduler = GlobalScheduler.from_app(
                    self, cfg, unit_router=self.units, health_collector=health_collector,
                )
        from .stt import Stt
        self.stt = Stt(self)
        if self.scheduler is not None and self.stt.actuator is not None:
            self.scheduler.before_setup_switch = self.stt.fence
        # t1762: escalonador de jobs de teste (D5: in-process). Sem `enabled`, nada existe:
        # nem rotas, nem task, nem leitura de chave.
        self.testjobs = None
        if cfg.settings.testjobs.enabled or cfg.settings.units.scheduler.gpu_queue_sources:
            # Queue observation also works with testjob execution disabled.
            from .testjobs_runtime import TestJobsRuntime
            self.testjobs = TestJobsRuntime(self, cfg.settings.testjobs)
        for st in self.pool.states.values():
            if st.cfg.router:
                st.modes = self.modes[st.cfg.name] = self._make_modes(st)

    def _make_modes(self, st: BackendState) -> ModeManager:
        pol = st.cfg.mode_policy
        ctl = RouterCtl(lambda: self.session, st.cfg.url, lambda: _auth(st), pol.op_timeout_s, pol.poll_s,
                        ledger_dir=st.cfg.slotops_ledger_dir, engine_ids=st.cfg.model_engine_ids,
                        engine_owners=st.cfg.model_engine_owners, ledger_namespace=st.cfg.name,
                        snapshot_dir=self.cfg.settings.handoff_target_dir,
                        kv_privacy=self.kv_privacy)

        def health(ok: bool) -> None:
            if ok:
                self.pool.mark_ok(st)
            else:
                self.pool.mark_failure(st, hard=True, reason="mode_broken")
        manager = ModeManager(st.cfg, ctl, self.metrics, health, kv_privacy=self.kv_privacy)
        manager.nontext_enabled = self.cfg.settings.nontext_enabled
        # janela do handoff 35B: nada troca de modo no router enquanto ela esta aberta
        manager.maintenance_paused = lambda: st.paused
        manager.block_switch = lambda: (self.swap35.blocking_switch() or st.paused or st.operation_blocked
            or bool(self.tier_worker and self.tier_worker.last_error))
        manager.before_unload = lambda: self._flush_dirty(st, list(st.slot_dirty), wait=0.0)
        # t2421: a atribuicao do 401 no save/restore dos modos usa a epoch ja' conhecida da ponta
        # (mesma fonte do `endpoint_facts`), sem acoplar o ModeManager ao pool.
        manager.engine_epoch = lambda: getattr(st, "engine_epoch", None)
        return manager

    def _probe_states(self) -> list[BackendState]:
        """O probe exp24 nao fala com router (GET /slots sem model e invalido, com model autocarrega)."""
        return [st for st in self.pool.states.values() if not st.cfg.router]

    async def _start(self, _app) -> None:
        """Sobe o pool **com prazo total** (t2471/F-199).

        Antes, `modes.sync`/`units.sync`/`probe.detect`/`swap35.reconcile`/`testjobs.start`
        (e o resto) rodavam sem teto dentro do `on_startup`, que acontece **antes** do bind do
        aiohttp: um `await` pendurado deixava o processo sem porta e sem dizer onde parou —
        exatamente o "sem bind" que a t2446 fechou para o `virtual_slots`, so' que na subida
        inteira.

        `settings.start_timeout_s` (default 120 s; 0 desliga) e' o prazo TOTAL. Estourar
        cancela a etapa em voo, **nao** marca `_started` (fail-closed: os pedidos recebem 503
        `starting`, nunca roteamento sem `units`/`modes` sincronizados) e publica a causa no
        log e em `/stats.startup`. O processo continua de pe: o socket existe, o laco de saude
        roda e a causa e' visivel numa leitura.
        """
        budget = self.start_timeout_s
        self.startup = {'timeout_s': budget, 'stage': 'restore', 'timed_out': False,
                        'cause': None}
        if budget <= 0:
            await self._start_phases()
            return
        try:
            async with asyncio.timeout(budget):
                await self._start_phases()
        except (asyncio.TimeoutError, TimeoutError):
            causa = str(self.startup.get('stage') or 'unknown')
            self.startup.update(timed_out=True, cause=causa,
                                failure='start_timeout')
            log.error("startup: `App._start` estourou o prazo total de %gs na etapa %r; "
                      "seguindo SEM `_started` (503 `starting`) e com a causa em "
                      "/stats.startup — nenhuma etapa seguinte roda", budget, causa)
            # o laco de saude pode nao ter nacido ainda: sem ele o pool fica cego justamente
            # no caso em que alguem precisa ver o parque voltar
            if self._health_task is None:
                self._health_task = asyncio.create_task(self._health_loop())
            # Nada de cleanup aqui: a `ClientSession` e o laco de saude seguem vivos para o
            # `/stats` e o `/health` explicarem a subida degradada (falha comum continua
            # saindo pelo `except` do `_start_phases`, que fecha e relanca).

    @property
    def start_timeout_s(self) -> float:
        """Prazo total do `_start` em vigor (0 = sem watchdog, comportamento antigo)."""
        try:
            return max(0.0, float(getattr(self.cfg.settings, 'start_timeout_s', 0.0)))
        except (TypeError, ValueError):
            return 0.0

    def _start_stage(self, nome: str) -> None:
        """Marca a etapa do `_start` em voo (a causa que o watchdog publica)."""
        if not isinstance(getattr(self, 'startup', None), dict):
            self.startup = {}
        self.startup['stage'] = str(nome)

    async def _start_phases(self) -> None:
        """Etapas do boot (as MESMAS de antes; cada uma marcada para o watchdog)."""
        self._started = False
        # t2401 item 2: contadores do processo anterior antes de qualquer incremento novo.
        self._restore_counters()
        self.session = aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=None, sock_connect=self.cfg.settings.connect_timeout_s),
            auto_decompress=False)
        try:
            self._start_stage('tiers')
            if self.cfg.settings.kv_tiers_enabled and not await self._start_tiers():
                return  # no legacy prune/controller/inference on an unverified tier release
            self._start_stage('sessions')
            self.sessions.reconcile_missing_indexes()
            await self.cold_handoff.reconcile_startup()
            self.sessions.reconcile_missing_indexes()
            self.sessions._purge_orphans()
            self.sessions.expire_ttl()
            self.sessions.start()
            self._start_stage('tiers.activate')
            if self.tiers and not await self._finish_tier_activation():
                return
            self._health_task = asyncio.create_task(self._health_loop())
            self.cold_handoff.start()
            self._start_stage('probe.detect')
            if hasattr(self.probe, "attach"):
                self.probe.attach(self.session, _auth, self.metrics)
                await self.probe.detect(self._probe_states())   # capability exp24 no start
            # Resolve each router-mode child ledger before marking App startup ready;
            # `sync()` itself stays fail-closed and the worker retries unresolved rows.
            self._start_stage('modes.sync')
            for m in self.modes.values():
                await m.sync()
            for m in self.modes.values():
                m.start()
            # reconcilia a janela do 35B ANTES de ficar pronto (27B SEMPRE de pe)
            self._start_stage('swap35.reconcile')
            if not self.tiers:
                await self.swap35.reconcile()
            self._start_stage('units.sync')
            if self.units is not None:
                # t2098: alinha o modo do parque ao que ja esta de pe (somente leitura) e
                # so entao liga o worker de decisao. Com scheduler ligado, o GlobalScheduler
                # e o dono unico das trocas de modo (F4).
                self.units.sync()
                if self.scheduler is None:
                    self.units.start()
            if self.scheduler is not None:
                self.scheduler.sync_from_units()
                # t2401 (t2395 sug. 3): com a engine JA viva, reconcilia a tabela de sessoes
                # virtuais com o `/slots` antes de servir — fecha o caso "pool reiniciou com a
                # engine viva" (o §5.2 da t2393 observou fantasma justamente depois de restart)
                # sem esperar o primeiro sample de saude. Falha aqui nunca impede a subida.
                # t2446/F-148: nem uma placa/engine AUSENTE impede: prazo por leitura
                # (`virtual_slots.reconcile_timeout_s`) e prazo total do boot
                # (`boot_timeout_s`); o que nao deu para ler fica PENDENTE para a saude.
                self._start_stage('scheduler.reconcile')
                try:
                    fixed = await self._reconcile_virtual_on_boot()
                except Exception:         # noqa: BLE001 - observacao, nao bloqueio de boot
                    log.exception("scheduler: reconciliacao de sessoes virtuais no boot falhou")
                    # sem prova de leitura, nada pode ser dado como conferido (t2446)
                    self._virt_reconcile_pending = self.scheduler.virt_reconcile_scope()
                else:
                    if fixed:
                        log.warning("scheduler: boot reconciliou %d sessao(oes) virtual(is) "
                                    "fantasma(s)", fixed)
                    # t2409 (t2401 sug. 6): com a engine subindo no mesmo restart o `/slots`
                    # esta mudo e a reconciliacao nao prova nada — marca para o laco de saude
                    # repetir no primeiro sample bom (em vez de so na proxima troca de epoch).
                    # t2446/F-148: o que ja' foi marcado como pendente pelo prazo total do
                    # boot (`_reconcile_virtual_on_boot`) continua pendente aqui.
                    unread = self.scheduler.virt_reconcile_unread()
                    pendente = set(unread) | self.scheduler.virt_boot_pending()
                    self._virt_reconcile_pending = pendente
                    if pendente:
                        log.info("scheduler: /slots ilegivel no boot em %s; reconciliacao das "
                                 "sessoes virtuais pendente ate a saude voltar",
                                 ",".join(sorted(pendente)))
                self.scheduler.start()
            self._start_stage('swap35.start')
            self.swap35.start()
            # t2426/F-099: profundidade efetiva do draft (`draft/rodada`) por modelo no
            # `/metrics`, a partir do registro final do request-log (sem `-lv 5`).
            from . import request_log as _rlog
            _rlog.set_response_observer(
                lambda rec: self.metrics._safe(self.metrics.draft_observe, rec))
            if self.testjobs is not None:
                self._start_stage('testjobs.start')
                _rlog.set_timings_observer(
                    lambda b, s: self.metrics.ttft(b, s, self.cfg.settings.testjobs.policy.ttft_window_n))
                await self.testjobs.start()
            self._start_stage('ready')
            self._started = True
            self._start_counters()
        except Exception:
            if self.tier_worker:
                await self.tier_worker.close()
            if self.session and not self.session.closed:
                await self.session.close()
            raise

    def tiers_for(self, backend):
        """Adapter do D2 para ESTE backend (None = caminho legado, sem tier)."""
        return self.tiers if self.tiers is not None and backend in self.tier_backends else None

    async def _reconcile_virtual_on_boot(self) -> int:
        """Reconciliacao de `virtual_slots`/`slot_view` no boot, com prazo (t2446/F-148).

        A reconciliacao e' observacao, mas rodava **antes** de o pool ficar pronto e sem teto:
        um `/slots` que aceita a conexao e nao responde (engine carregando de verdade, LXC
        parado sem RST) prendia o `await` para sempre — foi o que a t2441 viu como instancia
        de staging "sem bind por >40 s" (`work/t2441/evidence/ct223-boot-hang.log`).

        Dois prazos, os dois em `units.scheduler.virtual_slots`: `reconcile_timeout_s` por
        leitura (no `slot_view`) e `boot_timeout_s` para o total. Estourar o total devolve 0
        e deixa as placas **pendentes** (`virt_reconcile_scope()`), que o laco de saude
        retoma no primeiro sample bom — "nao sei" nunca vira "conferido".
        """
        scheduler = self.scheduler
        budget = float(getattr(getattr(scheduler.virt, "cfg", None),
                              "boot_timeout_s", 0.0) or 0.0)
        if budget <= 0:
            return await scheduler.reconcile_virtual_sessions()
        try:
            async with asyncio.timeout(budget):
                return await scheduler.reconcile_virtual_sessions()
        except (asyncio.TimeoutError, TimeoutError):
            pendente = scheduler.virt_reconcile_scope()
            log.warning("scheduler: reconciliacao das sessoes virtuais no boot estourou %.1fs; "
                        "seguindo sem ela e deixando %s pendente(s) para a saude",
                        budget, ",".join(sorted(pendente)) or "-")
            scheduler.set_virt_boot_pending(pendente)
            return 0

    # -- t2413 item 2: dono unico da pendencia de reconciliacao do boot ----------

    @property
    def _virt_reconcile_pending(self) -> set[str]:
        """Placas com a reconciliacao do boot pendente (t2409) — visao viva do scheduler.

        Com scheduler o conjunto e' o dele (`virt_boot_pending()`), lido/escrito por aqui;
        assim o `snapshot()` e a gauge `pool_virtual_reconcile_pending{backend}` publicam a
        mesma verdade que o laco de saude consome (t2413 item 2).
        """
        scheduler = getattr(self, "scheduler", None)
        if scheduler is None:
            return self.__dict__.setdefault("_virt_reconcile_pending_local", set())
        return scheduler.virt_boot_pending()

    @_virt_reconcile_pending.setter
    def _virt_reconcile_pending(self, backends) -> None:
        scheduler = getattr(self, "scheduler", None)
        if scheduler is None:
            self.__dict__["_virt_reconcile_pending_local"] = {
                str(b) for b in (backends or ()) if str(b)}
            return
        scheduler.set_virt_boot_pending(backends)

    def _tier_pending(self) -> bool:
        """True se ainda ha backend (ou a propria ativacao D2) para tentar de novo."""
        if not self.cfg.settings.kv_tiers_enabled or not self._started:
            return False
        if self.tiers is None:
            return True
        return any(name not in self.tier_backends for name in self.pool.states)

    async def _tier_clients(self, st):
        """Clientes de slot de UM backend. Levanta se o backend nao responde (RouterError/...)."""
        from .kvtiers import Refused
        if st.cfg.router:
            ctl = self.modes[st.cfg.name].ctl
            loaded = await ctl.list_models()
            clients = [(ctl.slot_operations_for(model), ctl.slotop_request(model))
                for model, state in loaded.items() if state.status == 'loaded'
                and model in st.cfg.model_engine_ids and model not in st.cfg.no_slot_save]
        else:
            client = self.cold_handoff.operations_for(st)
            async def req(method, path, body, backend=st):
                return await self.cold_handoff._raw_req(backend, method, path, body)
            clients = [(client, req)]
        if not clients:
            # Router sem filho `loaded` (janela de GPU, troca de modo em curso): dormante.
            raise Refused('no loaded engine contract')
        return clients

    async def _tier_handshake(self, st):
        """Gate do writer save_budget_v1 para UM backend; levanta se o contrato nao fecha.

        Backend com connect pendurado (LXC/engine parado sem RST) nao pode atrasar a
        subida do pool: o handshake tem prazo proprio e estourar = fora do D2 nesta
        tentativa (o retry reavalia).
        """
        s = self.cfg.settings
        return await asyncio.wait_for(self._tier_handshake_probe(st),
                                      s.kv_tiers_handshake_timeout_s)

    async def _tier_handshake_probe(self, st):
        from .kvtier_ledger import LedgerTierAdapter
        s = self.cfg.settings
        clients = await self._tier_clients(st)
        for client, request in clients:
            capability = await client._get_capability(request)
            if self.tiers is not None:
                self.tiers.require_contract(capability)  # raizes reais do store ja criado
            else:
                LedgerTierAdapter.contract_bound(capability, s.kv_tiers_hot, s.kv_tiers_cold)
        return clients

    def _adopt_tier_backend(self, st, clients) -> None:
        """Adota o backend no D2 depois do handshake: adapter nos clientes e nome no roteamento."""
        if st.cfg.router:
            ctl = self.modes[st.cfg.name].ctl
            ctl.tiers = self.tiers
            for client in ctl._slot_operations.values():
                client.tier_adapter = self.tiers
        for client, _request in clients:
            client.tier_adapter = self.tiers
        self.tier_backends.add(st.cfg.name)

    async def _finish_tier_activation(self) -> bool:
        """Fecha a ativacao D2 (ledger/readiness/worker). False = o pool ainda nao pode servir."""
        if self.tiers is None:
            return True
        await self.swap35.reconcile()  # publish/ACK prefill35 before closing an orphan window
        issues = await asyncio.to_thread(self.tiers.store.recover)
        await asyncio.to_thread(self.tiers.collect)
        if issues or not (await asyncio.to_thread(self.tiers.readiness))[0]:
            self.kv_tiers_blocker = 'tier_reconcile_required'
            return False
        if self.tier_worker.task is None:
            self.tier_worker.start()
        self.tier_worker.request()
        return True

    async def _start_tiers(self):
        from pathlib import Path
        from .kvtiers import TierStore, Refused
        from .kvtier_ledger import LedgerTierAdapter
        from .kvtier_worker import TierWorker
        s = self.cfg.settings
        self.kv_tiers_blocker = 'save_budget_v1_unverified'
        self.tier_backends = set()
        try:
            # Handshake POR BACKEND (t1754): backend parado (janela de GPU, RouterError),
            # sem filho carregado ou sem o contrato save_budget_v1 apenas sai do D2 e
            # segue no caminho legado. Falha de um backend nunca e gate do pool inteiro.
            for st in self.pool.states.values():
                try:
                    await self._tier_handshake(st)
                except Exception as exc:
                    log.warning('D2 backend=%s disabled; legacy path (%s)', st.cfg.name, type(exc).__name__)
                else:
                    self.tier_backends.add(st.cfg.name)
                    log.info('D2 backend=%s contract verified', st.cfg.name)
            if not self.tier_backends:
                self.kv_tiers_blocker = None
                log.info('D2 disabled: no backend advertises the required contract')
                return True
            # Never silently create a cold root on the thinpool when its bind is absent.
            if (not Path(s.kv_tiers_cold).is_dir()
                    or (s.kv_tiers_require_mounts and not os.path.ismount(s.kv_tiers_cold))):
                raise Refused('cold bind missing')
            store = await asyncio.to_thread(TierStore, s.kv_tiers_hot, s.kv_tiers_cold,
                cap=s.kv_tiers_hot_bytes, cold_cap=s.kv_tiers_cold_bytes,
                margin=s.kv_tiers_margin_bytes, optional_members=True,
                migrate_policy=getattr(s, 'kv_tiers_migrate_policy', False),
                low_water=s.kv_tiers_low_water_bytes,
                hot_ttl_s=getattr(s, 'hot_ttl_s', 7200),
                cold_ttl_s=getattr(s, 'cold_ttl_s', 172800),
                privacy=getattr(self, 'kv_privacy', None),
                inflight_accounting=getattr(s, 'kv_tiers_inflight_accounting', False),
                prefix_protect=getattr(s, 'kv_tiers_prefix_protect', False),
                prefix_spare_age_s=getattr(s, 'kv_tiers_prefix_spare_age_s', 3600),
                stat_verify=getattr(s, 'kv_tiers_stat_verify', False),
                demote_outside_lock=getattr(s, 'kv_tiers_demote_outside_lock', False),
                audit_queue=getattr(s, 'kv_tiers_audit_queue', 64),
                audit_retry_s=getattr(s, 'kv_tiers_audit_retry_s', 30.0),
                audit_sweep_s=getattr(s, 'kv_tiers_audit_sweep_s', 3600.0),
                prefetch=getattr(s, 'kv_tiers_prefetch', False),
                prefetch_mode=getattr(s, 'kv_tiers_prefetch_mode', 'pagecache'),
                prefetch_chunk_bytes=getattr(s, 'kv_tiers_prefetch_chunk_bytes', 4 * 1024**2),
                prefetch_max_bytes=getattr(s, 'kv_tiers_prefetch_max_bytes', 4 * 1024**3),
                prefetch_queue=getattr(s, 'kv_tiers_prefetch_queue', 8),
                prefetch_tmpfs=getattr(s, 'kv_tiers_prefetch_tmpfs', '') or None)
            if s.kv_tiers_require_mounts:
                fs = os.statvfs(store.hot)
                if fs.f_bavail * fs.f_frsize < s.kv_tiers_hot_bytes + 2 * 1024**3:
                    raise Refused('physical hot free space below hot limit plus 2 GiB')
            self.tiers = LedgerTierAdapter(store, max_save_bytes=s.kv_tiers_save_bytes,
                phase_log=getattr(s, 'kv_tiers_phase_log', True),
                phase_samples=getattr(s, 'kv_tiers_phase_samples', 400))
            self.tier_worker = TierWorker(store, s.kv_tiers_low_water_bytes, collector=self.tiers.collect,
                                          recorder=self.tiers.phases)
            self.tiers.worker = self.tier_worker
            # Reconfere o gate com o adapter definitivo (raizes REAIS do store) antes de
            # adotar o backend. Dormant children cannot answer capability without loading:
            # they are verified by SlotOperations before their first writer.
            for name in list(self.tier_backends):
                st = self.pool.states[name]
                try:
                    clients = await self._tier_handshake(st)
                except Exception as exc:
                    self.tier_backends.discard(name)
                    log.warning('D2 backend=%s disabled during activation; legacy path (%s)',
                                name, type(exc).__name__)
                else:
                    self._adopt_tier_backend(st, clients)
            if not self.tier_backends:
                self.tiers = None
                self.tier_worker = None
                self.kv_tiers_blocker = None
                log.info('D2 disabled: no backend kept the required contract')
                return True
            await asyncio.to_thread(store.recover)
            await asyncio.to_thread(self.tiers.reconcile)
            await asyncio.to_thread(self.tiers.expire_retention)
            self.kv_tiers_blocker = None
            return True
        except Exception as exc:
            # So recusa GLOBAL (storage/ledger do tier) mantem o pool fechado.
            log.error('tier activation refused: %s', type(exc).__name__)
            self.tiers = None
            self.tier_worker = None
            self.tier_backends = set()
            return False

    async def _reconcile_tiers(self) -> bool:
        """Reativa o D2 sem restart: backend que voltou entra no tier quando fecha o contrato."""
        if not self._tier_pending():
            return False
        self._tier_retried_at = time.monotonic()
        async with self._tier_lock:
            if self.tiers is None:
                previous = self.kv_tiers_blocker
                log.info('D2: nova tentativa de ativacao (nenhum backend verificado na subida)')
                if not await self._start_tiers():
                    # pool ja esta servindo no caminho legado: nao vira bloqueio global
                    self.kv_tiers_blocker = previous
                    log.warning('D2 segue recusado (storage/ledger)')
                    return False
                if self.tiers is None:
                    log.info('D2 segue desligado: nenhum backend com contrato')
                    return False
                if not await self._finish_tier_activation():
                    return False
                log.info('D2 reativado; backends=%s', sorted(self.tier_backends))
                return True
            adopted = []
            for st in self.pool.states.values():
                if st.cfg.name in self.tier_backends or not st.healthy:
                    continue
                try:
                    clients = await self._tier_handshake(st)
                except Exception as exc:
                    log.debug('D2 backend=%s segue sem contrato (%s)', st.cfg.name, type(exc).__name__)
                    continue
                self._adopt_tier_backend(st, clients)
                adopted.append(st.cfg.name)
                log.info('D2 backend=%s contract verified (reativado sem restart)', st.cfg.name)
            return bool(adopted)

    def _schedule_tier_retry(self) -> None:
        """Reativacao fora do laco de saude e sem sobreposicao de tentativas."""
        if not self._tier_pending():
            return
        if self._tier_retry_task is not None and not self._tier_retry_task.done():
            return
        self._tier_retry_task = asyncio.create_task(self._tier_retry())

    async def _tier_retry(self) -> None:
        try:
            await self._reconcile_tiers()
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception('reativacao D2')

    async def _stop(self, _app) -> None:
        self._started = False
        await self.stt.close()
        if self.counters is not None:
            try:
                # ultimo retrato com o estado final (shutdown/restart do pool)
                self.counters.stop(self._collect_counters)
            except Exception:             # noqa: BLE001 - shutdown nunca falha por observacao
                log.exception("counters: retrato final falhou")
        if self.testjobs is not None:
            try:
                await self.testjobs.stop()
            except Exception:
                log.exception("testjobs: stop falhou")
        await self.contention.postsaves.drain()
        if self.scheduler is not None:
            await self.scheduler.stop()
        if self.units is not None:
            await self.units.stop()
        await self.swap35.stop()
        await self.cold_handoff.stop()
        for m in self.modes.values():
            await m.stop()
        if hasattr(self.sessions, "stop_ttl"):
            self.sessions.stop_ttl()
        if self._health_task:
            self._health_task.cancel()
            await asyncio.gather(self._health_task, return_exceptions=True)
            self._health_task = None
        if self._tier_retry_task:
            self._tier_retry_task.cancel()
            await asyncio.gather(self._tier_retry_task, return_exceptions=True)
            self._tier_retry_task = None
        if self.tier_worker:
            await self.tier_worker.close()
        if self.tiers is not None and getattr(self.tiers.store, 'audit', None) is not None:
            # t1782: fila de auditoria e daemon, mas fechar explicitamente deixa o
            # shutdown deterministico (nenhum digest orfao durante o restart).
            await asyncio.to_thread(self.tiers.store.stop_audit, 5.0)
        if self.tiers is not None and getattr(self.tiers.store, 'prefetch', None) is not None:
            # t1784: a pre-busca e advisory e daemon; fechar deixa o restart limpo.
            await asyncio.to_thread(self.tiers.store.stop_prefetch, 5.0)
        if self.session:
            await self.session.close()

    # ---- saude -----------------------------------------------------------
    async def check_all(self) -> None:
        await asyncio.gather(*(self._check(st) for st in self.pool.states.values()))

    async def _check(self, st: BackendState) -> None:
        reason = "ok"
        try:
            async with self.session.get(
                    st.cfg.url.rstrip("/") + "/health", headers=_auth(st),
                    timeout=aiohttp.ClientTimeout(total=self.cfg.settings.health_timeout_s)) as r:
                ok = r.status == 200
                if not ok:
                    reason = f"http_{r.status}"
        except asyncio.TimeoutError:
            ok = False
            reason = "timeout"
        except (aiohttp.ClientError, OSError) as exc:
            ok = False
            reason = type(exc).__name__
        if ok and st.modes is not None and st.modes.broken:
            return      # router responde mas esta sem o modelo do modo: o ModeManager decide a volta
        if ok:
            was_down = not st.healthy
            if was_down:
                log.info("backend %s voltou", st.cfg.name)
            self.pool.mark_ok(st)
            if st.dirty_fenced:
                # t1856: backend voltou e a engine/epoch provou reinicio: o KV residente sujo morreu
                # com o processo. Sem prova (mesma epoch) o fence continua (t1628).
                await self._release_lost_dirty(st)
            if was_down and st.cfg.name not in self.tier_backends:
                # backend voltou: tenta o D2 na hora, sem restart do proxy (t1754)
                self._schedule_tier_retry()
        else:
            # t2416/F-088: a histerese (held/absent) e a transicao (com motivo e streak) ficam no
            # `Pool.mark_failure`, o MESMO caminho de log do `mark_failure` do pedido; aqui so o
            # motivo real da amostra (`http_503`, `timeout`, ...) e' passado adiante.
            self.pool.mark_failure(st, reason=reason)
        if self.scheduler is not None and st.cfg.name in self.scheduler.boards:
            await self.scheduler.collect_board_health(st.cfg.name, http_ok=st.healthy)
            # t2154: fence de manutencao (`/pool/drain`) tambem chega ao scheduler, senao a
            # afinidade continua mandando pedidos para uma placa drenada (503 no acquire).
            self.scheduler.sync_drain_fence(st.cfg.name, bool(st.paused))

    async def _health_loop(self) -> None:
        while True:
            try:
                await self.check_all()
                await self._release_dirty_fences()
                # t2409: retoma a reconciliacao do boot na primeira saude boa do backend.
                await self._reconcile_pending_virtual_on_health()
                # t2401 item 4: tempo sob fence por backend (amostragem do estado vigente).
                self._sample_fences()
                # t2401 item 3: jejum do canario G4b (log + metrica).
                self._tick_canary()
            except Exception:
                log.exception("health loop")
            if (self._tier_pending() and time.monotonic() - self._tier_retried_at
                    >= self.cfg.settings.kv_tiers_retry_s):
                self._schedule_tier_retry()
            await asyncio.sleep(self.cfg.settings.health_interval_s)

    # ---- t2401: observabilidade do pool (fence, canario, contadores) ----------

    def _fence_states(self) -> dict[str, set[str]]:
        """Familias de fence ativas AGORA por backend (`dirty|drain|gpu_window`).

        Tres fontes, todas ja existentes: o fence de KV sujo do pool (`st.dirty_fenced`,
        t1856/t1628), o dreno de manutencao (`st.drain_until` do pool + `draining` do board,
        t2154) e a janela `gpu-run` (`board.status == gpu_window`, t2275/t2318).
        """
        now = time.monotonic()
        out: dict[str, set[str]] = {}
        for name, st in self.pool.states.items():
            kinds: set[str] = set()
            if getattr(st, "dirty_fenced", False):
                kinds.add("dirty")
            if getattr(st, "paused", False) or float(getattr(st, "drain_until", 0.0) or 0.0) > now:
                kinds.add("drain")
            out[name] = kinds
        scheduler = self.scheduler
        for name, board in (getattr(scheduler, "boards", None) or {}).items():
            kinds = out.setdefault(name, set())
            if getattr(board, "draining", False):
                kinds.add("drain")
            if str(getattr(getattr(board, "status", ""), "value", getattr(board, "status", ""))) == "gpu_window":
                kinds.add("gpu_window")
        return out

    async def _reconcile_pending_virtual_on_health(self) -> None:
        """t2409 (t2401 sug. 6): refaz a reconciliacao do boot quando o backend responde.

        O boot pode nao ler `/slots` (engine subindo junto com o pool): nesse caso a tabela de
        sessoes virtuais fica sem prova. Aqui cada placa marcada e' reconciliada no primeiro
        sample de saude bom; se o `/slots` continuar mudo ela volta para a lista (retry no
        proximo sample), sem nunca bloquear o laco.

        t2413 item 2: a pendencia e' publicada a cada passo (gauge + `/stats`), inclusive
        quando a placa continua muda — e' o que o guard le.
        """
        scheduler = self.scheduler
        if scheduler is None:
            return
        pending = self._virt_reconcile_pending
        if not pending:
            return
        healthy = {name for name, st in self.pool.states.items() if getattr(st, "healthy", False)}
        restante = set(pending)
        alvos = sorted(pending & healthy)
        if alvos:
            # t2471/F-197: UMA chamada para TODAS as placas pendentes — o corpo por placa ja'
            # roda em `gather` dentro do scheduler (`_reconcile_virtual_board`). Antes eram N
            # chamadas em serie e cada `/slots` mudo custava `reconcile_timeout_s` por placa,
            # por ciclo de saude (5 s + 5 s num parque de 2 placas, a cada `health_interval_s`).
            try:
                fixed = await scheduler.reconcile_virtual_sessions(backends=alvos)
            except Exception:         # noqa: BLE001 - observacao nunca derruba a saude
                log.exception("scheduler: reconciliacao pendente de %s falhou na saude",
                              ",".join(alvos))
            else:
                mudas = scheduler.virt_reconcile_unread()
                for name in alvos:
                    if name in mudas:
                        continue      # engine ainda mudo: tenta no proximo sample bom
                    restante.discard(name)
                if fixed:
                    log.warning("scheduler: reconciliacao pendente do boot corrigiu %d "
                                "sessao(oes) fantasma (%s)", fixed, ",".join(alvos))
                else:
                    log.info("scheduler: reconciliacao pendente do boot concluida em %s",
                             ",".join(n for n in alvos if n not in mudas))
        scheduler.set_virt_boot_pending(restante)

    def _sample_fences(self) -> None:
        """t2401 item 4: amostra o tempo sob fence (nunca derruba o laco de saude)."""
        try:
            self.metrics._safe(self.metrics.fence_sample, time.monotonic(), self._fence_states())
        except Exception:                 # noqa: BLE001 - observacao
            log.exception("fence: amostragem falhou")

    def _tick_canary(self) -> None:
        """t2401 item 3: avisa quando o G4b esta ligado sem nenhuma sessao exercitada."""
        scheduler = self.scheduler
        virt = getattr(scheduler, "virt", None)
        enabled = bool(getattr(virt, "enabled", False))
        counters = scheduler.canary_counters() if (enabled and scheduler is not None) else {}
        sample = self.canary.sample(time.monotonic(), enabled=enabled, counters=counters)
        self.metrics._safe(self.metrics.set_canary_exposure, sample)
        if sample.get("warn"):
            log.warning(
                "canario G4b ligado ha %.0f s sem sessao virtual exercitada (limiar %.0f s; "
                "parks=%d restores=%d park_failures=%d refused=%d); o criterio do canario esta "
                "verde por vacuidade — ver pool_canary_unexposed_seconds",
                sample["unexposed_s"], sample["threshold_s"], counters.get("parks", 0),
                counters.get("restores", 0), counters.get("park_failures", 0),
                counters.get("refused", 0))

    def _collect_counters(self) -> dict:
        """Retrato para o `CounterStore` (metricas do processo + `virtual_slots` + `stt`)."""
        payload = self.metrics.counters_payload()
        scheduler = self.scheduler
        if scheduler is not None:
            payload["virtual_slots"] = scheduler.virt_counters()
        # t2471/F-198: o custo do hedge (`discarded_cpu_s`) e o total de hedges
        # (`hedges_total`) no retrato da t2401 — antes eles morriam no restart e
        # "quanto de CPU o hedge queimou" so' saia somando o journal.
        stt = getattr(self, "stt", None)
        if stt is not None:
            payload["stt"] = stt.counters_payload()
        return payload

    def _restore_counters(self) -> None:
        """t2401 item 2: soma o retrato anterior nos contadores desta subida."""
        if self.counters is None:
            return
        data = self.counters.load()
        if not data:
            return
        restored = self.metrics.restore_counters(data)
        scheduler = self.scheduler
        if scheduler is not None:
            restored += scheduler.restore_virt_counters(data.get("virtual_slots"))
        stt = getattr(self, "stt", None)
        if stt is not None:
            restored += stt.restore_counters(data.get("stt"))
        log.info("counters: %d contador(es) restaurado(s) de %s (saved_at=%s)",
                 restored, self.counters.path, data.get("saved_at", "-"))

    def _start_counters(self) -> None:
        """Primeiro retrato na subida (ja com o que foi restaurado) e flush periodico."""
        if self.counters is None:
            return
        try:
            self.counters.start(self._collect_counters)
        except Exception:                 # noqa: BLE001 - persistencia nunca derruba o pool
            log.exception("counters: inicio do retrato periodico falhou")

    # ---- chat ------------------------------------------------------------
    async def chat(self, request: web.Request) -> web.StreamResponse:
        if not self._started or (getattr(self, 'tier_worker', None) and self.tier_worker.last_error):
            return web.json_response({"error": {"message": "Service unavailable: startup/tier reconciliation required"}},
                                     status=503, headers={"Retry-After": "5",
                                                          "X-Pool-Reason": "starting"})
        raw = await request.read()
        try:
            body = json.loads(raw)
            if not isinstance(body, dict):
                raise ValueError
        except ValueError:
            return web.json_response({"error": {"message": "JSON invalido"}}, status=400)
        # t2369: origem (alias do LiteLLM + campanha do harness). So rotulos; conteudo nunca.
        request_log.origin(request, request.headers)
        if body.get("model") in self.cfg.settings.nontext_routes:
            return await self.nontext.handle(request)
        for manager in getattr(self, 'modes', {}).values():
            canonical = manager.aliases.get(body.get('model'), body.get('model'))
            if canonical in manager.known and manager.mode_for(canonical) in manager.cfg.nontext_modes:
                return web.json_response({'error': {'message': 'explicit enabled nontext route required'}}, status=404)
        request_log.body(request, body, self.cfg.models)
        # t2423/F-095: defaults de corpo do alias ANTES de tudo que re-serializa o `raw`
        # (`_json_object_to_schema`/`_normalize_schemas`/`_with_slot`/`_with_model`).
        raw, body = self._body_defaults(raw, body)
        self.metrics._safe(self.metrics.request_n_observe, "/v1/chat/completions", body.get("n"))
        raw, body = _json_object_to_schema(raw, body)
        raw, body = self._normalize_schemas(request, raw, body)
        info = RequestInfo.from_body(body, self.cfg.settings)
        request[INFO_KEY] = info      # t2369: prefixo medido no roteamento vai ao request-log
        # t2401 item 1: `sid` + `slot_state` em cada linha do request-log. A residencia
        # virtual (`vram|host|absent`) e' lida NA HORA DA ADMISSAO, antes de o scheduler
        # despejar/restaurar — e' o estado que explica o que aconteceu com o KV da sessao.
        sid = (request.headers.get("x-session-id") or "").strip() or self.sessions.sid(info)
        request_log.session(request, sid)
        request_log.slot_state(request, self._virtual_residency(sid))
        info.no_kv_persist = (request.headers.get('x-no-kv-persist') == '1' or
                              self.kv_privacy.session(self.sessions.sid(info)))
        if info.no_kv_persist:
            # Sticky per session: later unmarked turns may still contain this KV.
            self.kv_privacy.mark('session', self.sessions.sid(info))
        ticket = self.contention.postsaves.priority(info)
        request[PRIORITY_KEY] = ticket
        try:
            await ticket.wait()
            return await self._chat_ready(request, raw, body, info)
        except DirtySnapshotUnavailable:
            return web.json_response({'error': {'message': 'dirty snapshot unavailable; resident KV preserved'}},
                                     status=503, headers={'Retry-After': '5',
                                                          'X-Pool-Reason': 'dirty_snapshot'})
        finally:
            ticket.release()

    async def _chat_scheduled(self, request, raw, body, info, *, is_low: bool = False):
        """Roteamento pelo GlobalScheduler (R0): fila global por sessao e migracao v4."""
        from .router import QueueTimeout
        from .scheduler import BackpressureReject, Priority, QueueTimeoutError
        product = (self.units.product_of(info.model) if self.units is not None else None) or (
            next(iter(self.cfg.settings.units.products), "27b")
        )
        session_id = (
            request.headers.get("x-session-id")
            or self.sessions.sid(info)
            or (info.chain[0] if info.chain else f"anon-{uuid.uuid4().hex[:12]}")
        )
        # t2401 item 1: a sessao que o scheduler conhece (inclui o fallback anonimo) tambem
        # vai ao request-log — inclusive nas linhas de 503, que saem antes da admissao.
        request_log.session(request, session_id)
        # t2160: modelo que NAO EXISTE no setup ativo (ex.: 35B pedido em S-AG) e recusado
        # na hora com erro claro + Retry-After, em vez de esperar o timeout da fila global e
        # devolver "timeout na fila". A sessao do modelo que saiu do parque termina o turno
        # (dreno) e o proximo turno leva este 503; o KV dela fica no cofre ate o TTL.
        # t2198/P1: EXCECAO — produto do par `units.on_demand` (ex.: `flashnext` em S-MIX)
        # nao e recusado: espera na fila global enquanto o scheduler troca o setup e volta
        # sozinho. Quem nao e do par continua levando o 503 imediato de antes.
        # Observe native tickets before probing health or attempting handoffs.
        # t2275: read locally so a pool without scheduler (or with the integration
        # off) never dereferences `None`; `enabled` is False without gpu_queue_sources.
        windows = getattr(self.scheduler, "gpu_windows", None)
        if windows is not None and windows.enabled:
            await windows.tick(product)
            if windows.active and product not in windows.available_products():
                # t2318 (adendo do dono): o pedido que DISPARA o deslocamento espera a
                # troca em fila (segundos de load) em vez de tomar 503 na cara. Sem plano
                # possivel, 503 com o ETA da janela continua sendo a resposta certa.
                if not windows.hold_ok(product):
                    # t2395 (F-051 sug. 4): o 503 diz o motivo REAL da placa
                    # (`absent (engine_not_on_gpu)` era mascarado por "janela gpu-run" na
                    # t2393 §4) e o mesmo motivo vai no `X-Pool-Reason`.
                    refuse = self.scheduler.window_unavailable(product)
                    return web.json_response(
                        {"error": {"message": str(refuse)}},
                        status=503, headers={"Retry-After": str(refuse.retry_after_s),
                                             "X-Pool-Reason": refuse.reason or "gpu_window"})
        on_demand_wait = self._on_demand_wait_s(product)
        # t2317: perfil `hold: false` (produto `inkling`) NAO segura o cliente na fila: o pool
        # registra a demanda (a troca de setup corre em segundo plano) e responde 503 com o
        # `Retry-After` da troca. O cliente repete e encontra o setup pronto — melhor que
        # 5-10 min de conexao aberta esperando o parque tirar a producao da 3090.
        if on_demand_wait is None and self.scheduler is not None and product:
            warm = self._on_demand_warmup(product)
            if warm is not None:
                return web.json_response(
                    {"error": {"message": (
                        f"{product}: setup sob demanda subindo (troca em segundo plano); "
                        f"repita em {warm}s")}},
                    status=503, headers={"Retry-After": str(warm),
                                         "X-Pool-Reason": "gpu_window:setup_warmup"},
                )
        if (self.scheduler is not None and product and on_demand_wait is None
                and self.scheduler.switching is None
                and not self.scheduler.serves_product(product)):
            modes = ", ".join(self.scheduler.setup_modes())
            return web.json_response(
                {"error": {"message": (
                    f"modelo {info.model!r} (produto {product}) nao existe no setup ativo "
                    f"{self.scheduler.setup!r}; setups disponiveis: {modes}. "
                    f"Troque o setup com POST /pool/setup {{\"setup\": ...}} e repita.")}},
                status=503, headers={"Retry-After": "30",
                                     "X-Pool-Reason": "setup_unavailable"},
            )
        await self._probe(info, body)
        if self.testjobs is not None and not (windows is not None and windows.active):
            candidates = {st.cfg.name for st in self.pool._eligible(info, set())}
            candidates.update(
                name for name, b in self.scheduler.boards.items()
                if name in self.pool.states and b.product == product
            )
            tj_exclude, tj_resp = await self.testjobs.prod_gate(info, candidates)
            if tj_resp is not None:
                return tj_resp
        else:
            tj_exclude = set()
        if self.swap35.active:
            await self.swap35.wait_free(info)
        protected = bool(info.no_kv_persist or self.kv_privacy.session(self.sessions.sid(info)))
        if not is_low and not protected and not (windows is not None and windows.active):
            handoff_resp = await self.contention.attempt(request, raw, body, info)
            if handoff_resp is None:
                handoff_resp = await self.cold_handoff.attempt(request, raw, body, info)
            if handoff_resp is None:
                handoff_resp = await self.swap35.attempt(request, raw, body, info)
            if handoff_resp is not None:
                return handoff_resp
        prio = Priority.AGENTIC_BATCH if is_low else Priority.INTERACTIVE
        req_id = (request.headers.get("x-request-id") or "").strip() or None
        # t2198/P1: produto que espera troca automatica de setup recebe prazo proprio de
        # fila (`units.on_demand.wait_s`), senao o timeout interativo de 240 s mata o turno
        # no meio de uma troca de ~300 s. Fora do par: None = prazo de sempre.
        try:
            lease = await self.scheduler.submit(
                session_id, product, info.est_prompt_tokens, info.max_tokens,
                priority=prio, request_id=req_id, exclude=tj_exclude,
                no_kv_persist=protected, require_cache_n=True,
                timeout_s=on_demand_wait,
            )
        except ValueError as exc:
            return web.json_response({"error": {"message": str(exc)}}, status=409)
        except (BackpressureReject, QueueTimeoutError) as exc:
            # t2395 (F-051 sug. 4): o motivo real da recusa vai no corpo (que ja o traz,
            # ex. `sessoes virtuais: park_failed`) **e** no header `X-Pool-Reason`.
            why = getattr(exc, "reason", "") or (
                "queue_timeout" if isinstance(exc, QueueTimeoutError) else "admission_refused")
            return web.json_response(
                {"error": {"message": f"pool indisponivel: {exc}"}},
                status=503,
                headers={"Retry-After": str(getattr(exc, "retry_after_s", 5)),
                         "X-Pool-Reason": str(why)},
            )
        st = self.pool.states[lease.board]
        # t2409 (t2401 sug. 4): a residencia DEPOIS do despacho (`_finalize_dispatch` ja rodou
        # dentro do `submit`: despejo/restore decididos). `slot_state` (admissao) + este campo
        # provam na propria linha se um `host` virou `vram` com restore.
        request_log.slot_state_after(request, self._virtual_residency(session_id))
        reason = (
            "scheduler_migrated" if lease.migrated
            else ("scheduler_affinity" if lease.cache_reuse_tokens > 0 else "scheduler")
        )
        mode_lease = None
        if st.modes is not None:
            try:
                mode_lease = await st.modes.enter(lease.model or st.modes.resolve(info.model))
            except ModelUnavailable as exc:
                self.metrics.request(st.cfg.name, "model_unavailable", 0.0)
                lease.release()
                return web.json_response(
                    {"error": {"message": f"pool indisponivel: {exc}"}},
                    status=503,
                    headers={"Retry-After": "5",
                             "X-Pool-Reason": "model_unavailable"},
                )
        st.queued += 1
        try:
            await self.pool.acquire(st, priority=request.get(PRIORITY_KEY),
                                    timeout_s=self._permit_wait_s(st, lease))
        except BaseException as exc:
            if mode_lease is not None:
                mode_lease.release()
            lease.release()
            if isinstance(exc, QueueTimeout):
                self.metrics.request(st.cfg.name, "queue_timeout", self.cfg.settings.queue_timeout_s)
                return web.json_response(
                    {"error": {"message": f"fila de {st.cfg.name} esgotada"}},
                    status=503,
                    headers={"Retry-After": "5",
                             "X-Pool-Reason": "queue_timeout"},
                )
            raise
        st.slot_busy.add(lease.slot)
        t0 = self.clock.now()
        status, ok = "error", False
        try:
            dirty_slots = [
                k for k in dict.fromkeys([lease.slot, *list(st.slot_dirty)])
                if k == lease.slot or k not in st.slot_busy
            ]
            if dirty_slots:
                await self._flush_dirty(st, dirty_slots)
            self.metrics.decision(st.cfg.name, reason)
            payload_dict = slot_payload(body, slot=lease.slot,
                                        reuse_tokens=lease.cache_reuse_tokens,
                                        slot_pick=getattr(st.cfg, "slot_pick", "proxy"))
            if st.cfg.router and lease.model:
                payload_dict["model"] = lease.model
            payload = json.dumps(payload_dict, ensure_ascii=False).encode()
            resp, status, cache_n = await self._forward(request, st, reason, payload)
            ok = True
            ok_2xx = str(status).startswith("2")
            if lease.migrated:
                self.scheduler.confirm_migration(lease, cache_n, ok=ok_2xx)
            if ok_2xx:
                self.pool.record_affinity(info, st.cfg.name)
                st.slot_sid[lease.slot] = session_id
                st.slot_seq += 1
                st.slot_used[lease.slot] = st.slot_seq
                if not info.no_kv_persist:
                    await self.scheduler.complete_turn(lease, info.est_prompt_tokens + info.max_tokens)
            return resp
        except KvCapacity as exc:
            ok = True
            status = "kv_capacity"
            if lease.migrated:
                self.scheduler.confirm_migration(lease, None, ok=False)
            return exc.resp
        except UpstreamDown as exc:
            self.pool.mark_failure(st, hard=True, reason="upstream_down")
            if lease.migrated:
                self.scheduler.confirm_migration(lease, None, ok=False)
            return web.json_response(
                {"error": {"message": f"pool indisponivel: {exc}"}},
                status=503,
                headers={"Retry-After": "5",
                         "X-Pool-Reason": "upstream_error"},
            )
        except asyncio.CancelledError:
            status = "client_cancel"
            raise
        finally:
            held, leases = [st], ([mode_lease] if mode_lease is not None else [])
            if self.tiers or self.contention.enabled():
                self.contention.retain_pending(st, held, leases)
            if held:
                st.slot_busy.discard(lease.slot)
            for item in leases:
                item.release()
            dt = self.clock.now() - t0
            for item in held:
                self.pool.release(item, dt if ok else None)
            lease.release()
            self.metrics.request(st.cfg.name, status, dt)

    async def _chat_ready(self, request, raw, body, info):
        is_low = request.headers.get(self.cfg.settings.low_priority_header, "").lower() == "low"
        if self.scheduler is not None:
            return await self._chat_scheduled(request, raw, body, info, is_low=is_low)
        if is_low:
            return await self._chat_low(request, raw, body, info)
        await self._probe(info, body)
        if self.testjobs is not None:
            # placa cedida a um job de teste: cede agora, roteia para a outra placa ou 503 com
            # Retry-After (D2). Sem job rodando isto e uma leitura de dicionario.
            candidates = {st.cfg.name for st in self.pool._eligible(info, set())}
            tj_exclude, tj_resp = await self.testjobs.prod_gate(info, candidates)
            if tj_resp is not None:
                return tj_resp
        else:
            tj_exclude = set()
        if self.swap35.active:
            # pedido que nao e o 35B espera a janela na fila curta, sem forcar troca de modo
            await self.swap35.wait_free(info)
        protected = (request.headers.get('x-no-kv-persist') == '1' or
                     self.kv_privacy.session(self.sessions.sid(info)))
        handoff_resp = None
        if not protected:
            handoff_resp = await self.contention.attempt(request, raw, body, info)
            if handoff_resp is None:
                handoff_resp = await self.cold_handoff.attempt(request, raw, body, info)
            if handoff_resp is None:
                handoff_resp = await self.swap35.attempt(request, raw, body, info)
        if handoff_resp is not None:
            return handoff_resp
        exclude: set[str] = set(tj_exclude)
        spilled = False
        kv_orig = None
        last_err = "sem backend elegivel"
        dirty_deadline = time.monotonic() + self._dirty_wait(None)
        for _ in range(self.cfg.settings.max_attempts + 1):
            dec = self.pool.route(info, exclude)
            if dec is None:
                # t1856: backend fora do roteamento SO por KV sujo (save/writer pendente ou fence)
                # nao vira 503 imediato: espera o writer terminar (ou a prova de reinicio liberar o
                # fence) ate `dirty_wait_s`.
                # Maintenance-only lack of capacity waits for resume/TTL, not a 503.
                deadline = time.monotonic() + self.cfg.settings.queue_timeout_s
                while dec is None and any(st.paused for st in self.pool.states.values()) and time.monotonic() < deadline:
                    await asyncio.sleep(.05)
                    dec = self.pool.route(info, exclude)
                if dec is None:
                    dec = await self._route_dirty_backpressure(info, exclude, dirty_deadline)
            if dec is None:
                break
            st, reason = dec
            self.metrics.decision(st.cfg.name, reason)
            self._note_affinity(info, st)
            lease = None
            if st.modes is not None:
                # demanda e espera pelo modo ANTES de ocupar um slot: com np pequeno, quem espera o
                # modelo segurando o slot impede os outros pedidos de registrarem demanda (sem troca)
                try:
                    lease = await st.modes.enter(st.modes.resolve(info.model))
                except ModelUnavailable as e:
                    last_err = str(e)
                    exclude.add(st.cfg.name)
                    self.metrics.request(st.cfg.name, "model_unavailable", 0.0)
                    continue
                finally:
                    # acquire() consumes the route reservation only after a successful mode wait.
                    if lease is None:
                        st.queued -= 1
            try:
                await self.pool.acquire(st, priority=request.get(PRIORITY_KEY))
            except asyncio.CancelledError:
                if lease is not None:
                    lease.release()
                raise
            except QueueTimeout:
                if lease is not None:
                    lease.release()
                    lease = None
                if st.paused:
                    exclude.add(st.cfg.name)
                    continue
                last_err = f"fila de {st.cfg.name} esgotada"
                self.metrics.request(st.cfg.name, "queue_timeout", self.cfg.settings.queue_timeout_s)
                if spilled or st.cfg.overflow:
                    break
                spilled = True
                dec = self.pool.spill_target(info, exclude)
                if dec is None:
                    break
                st, reason = dec
                self.metrics.decision(st.cfg.name, reason)
                try:
                    await self.pool.acquire(st, priority=request.get(PRIORITY_KEY))
                except QueueTimeout:
                    self.metrics.request(st.cfg.name, "queue_timeout", self.cfg.settings.queue_timeout_s)
                    break
            t0 = time.monotonic()
            status, ok = "error", False
            hot_slot, detached = None, None
            try:
                hot_slot = self.contention.reserve_slot(st, body, info)
                if hot_slot is not None:
                    await self._flush_dirty(st, [hot_slot])
                payload = self._with_slot(raw, body, info, st)
                if hot_slot is not None:
                    payload = json.dumps({**json.loads(payload), "id_slot": hot_slot,
                                          "cache_prompt": True}).encode()
                if lease is not None:
                    payload = self._with_model(payload, body, st.modes.resolve(info.model))
                await self._flush_dirty(st, [k for k in list(st.slot_dirty) if k not in st.slot_busy])
                resp, status, cache_n = await self._forward(request, st, reason, payload)
                ok = True
                if status.startswith("2"):
                    self.pool.record_affinity(info, st.cfg.name)
                    self.metrics.affinity_result(st.cfg.name, info.reuse.get(st.cfg.name, 0), cache_n)
                    if hot_slot is not None:
                        detached = await self.contention.postsaves.defer(
                            request, resp, st, info, hot_slot,
                            lambda st=st, slot=hot_slot, lease=lease, t=t0, status=status, ok=ok:
                            self._foreground_release(st, slot, lease, t, status, ok))
                if st.cfg.np == 1:
                    st.slot_sid = {0: self.sessions.sid(info)}
                elif hot_slot is not None:
                    # t1843: o proxy fixou o slot (contention.reserve_slot) -> sabe quem o ocupa;
                    # sem registrar, o turno seguinte caia no LRU e trocava de slot (prefill repetido).
                    sid = self.sessions.sid(info)
                    if sid is not None:
                        st.slot_sid[hot_slot] = sid
                else:
                    st.slot_sid.clear()   # nao sabemos qual slot o primeiro plano usou
                return resp
            except KvCapacity as e:
                ok = True
                status = "kv_capacity"
                if kv_orig is not None:
                    return kv_orig
                kv_orig = e.resp    # uma unica tentativa em outro backend; sem mark_failure
                exclude.add(st.cfg.name)
                continue
            except ModelUnavailable as e:
                last_err = str(e)
                exclude.add(st.cfg.name)
                status = "model_unavailable"
                continue
            except UpstreamDown as e:
                last_err = str(e)
                self.pool.mark_failure(st, hard=True, reason="upstream_down")
                exclude.add(st.cfg.name)
                status = "connect_error"
                continue
            except asyncio.CancelledError:
                status = "client_cancel"
                raise
            finally:
                if not detached:
                    self._foreground_release(st, hot_slot, lease, t0, status, ok)
        if kv_orig is not None:
            return kv_orig
        return web.json_response({"error": {"message": f"pool indisponivel: {last_err}"}}, status=503,
                                 headers={"Retry-After": "5",
                                          "X-Pool-Reason": "upstream_error"})

    def _foreground_release(self, st, slot, lease, t0, status, ok):
        held, leases = [st], [lease] if lease is not None else []
        if slot is not None:
            self.contention.retain_pending(st, held, leases)
            if held:
                st.slot_busy.discard(slot)
            st.slot_seq += 1
            st.slot_used[slot] = st.slot_seq
        for item in leases:
            item.release()
        dt = time.monotonic() - t0
        for item in held:
            self.pool.release(item, dt if ok else None)
        self.metrics.request(st.cfg.name, status, dt)

    async def _chat_low(self, request: web.Request, raw: bytes, body: dict, info: RequestInfo) -> web.StreamResponse:
        """Faixa de baixa prioridade (workers em lote): so ocupa vaos. Sem handoff, sem demanda de troca de modo,
        sem spill; espera (ate low_wait_s) em vez de falhar, inclusive com o backend fora do ar (janela de GPU)."""
        s = self.cfg.settings
        since = time.monotonic()
        deadline = since + s.low_wait_s
        low_ents: dict[str, list] = {}   # demanda low registrada por router (opt-in low_switch)
        await self._probe(info, body)    # prefixo reaproveitavel por backend (afinidade da faixa low)
        trace = {"since": since, "retries": 0}
        try:
            while True:
                try:
                    return await self._chat_low_loop(request, raw, body, info, deadline, low_ents, since, trace)
                except _LowRetry:
                    trace["retries"] += 1
                    await asyncio.sleep(s.low_poll_s)
        finally:
            for ent in low_ents.values():
                ent[2] = False
            if trace.get("backend"):
                log.info("decisao_low %s", json.dumps({
                    "backend": trace["backend"], "status": trace.get("status"), "est": info.est_prompt_tokens,
                    "exact": info.exact_tokens, "reuse": trace.get("reuse"), "owner": trace.get("owner"),
                    "cache_n": trace.get("cache_n"), "wait_s": round(trace.get("start", since) - since, 2),
                    "restored": trace.get("restored"), "restore_s": trace.get("restore_s"),
                    "handoff": trace.get("handoff"), "handoff_s": trace.get("handoff_s"),
                    "saved": trace.get("saved"), "save_s": trace.get("save_s"),
                    "svc_s": round(trace.get("svc", 0.0), 2), "retries": trace["retries"],
                    "msgs": len(info.messages)}, separators=(",", ":")))

    def _note_low_demand(self, info: RequestInfo, low_ents: dict) -> bool:
        """Registra (uma vez por router) demanda low pelo modelo fora do modo atual; True se algum router pode trocar."""
        possible = False
        for st in self.pool._eligible(info, set()):
            mgr = st.modes
            if mgr is None:
                continue
            m = mgr.resolve(info.model)
            if m is None or mgr.available(m) or not mgr.low_switch_possible(m):
                continue
            possible = True
            if st.cfg.name not in low_ents:
                low_ents[st.cfg.name] = mgr.record_low(m)
        return possible

    async def _chat_low_loop(self, request, raw, body, info, deadline, low_ents, since=None,
                             trace=None) -> web.StreamResponse:
        s = self.cfg.settings
        trace = trace if trace is not None else {}
        while True:
            now = time.monotonic()
            kv_exclude = trace.get("kv_exclude", frozenset())
            if kv_exclude and not self.pool.low_eligible(info, kv_exclude):
                return trace["kv_orig"]     # 503 kv_capacity_error sem outro backend elegivel
            if kv_exclude:
                st = self.pool.low_candidate(info, now, since, kv_exclude)
            else:
                st = self.pool.low_candidate(info, now, since)
            lease = None
            if st is not None and st.modes is not None:
                lease = st.modes.try_enter_low(st.modes.resolve(info.model))
                if lease is None:
                    st = None
            if st is not None:
                break
            if await self._release_dirty_fences():
                continue          # t1856: engine reiniciou -> fence liberado; reavalia sem esperar o poll
            switchable = self._note_low_demand(info, low_ents)
            if not switchable and self._low_model_parked(info):
                self.metrics.request("low", "low_wrong_mode", 0.0)
                return web.json_response(
                    {"error": {"message": "pool: modelo fora do modo atual do router (pedido low nao provoca troca); "
                                          "use o modelo carregado"}}, status=409)
            if now >= deadline:
                self.metrics.request("low", "low_timeout", s.low_wait_s)
                if trace.get("kv_orig") is not None:
                    return trace["kv_orig"]
                return web.json_response({"error": {"message": "pool: sem vao para pedido de baixa prioridade"}},
                                         status=503, headers={"Retry-After": "30",
                                                              "X-Pool-Reason": "low_no_slot"})
            await asyncio.sleep(s.low_poll_s)
        st.queued += 1
        st.low_inflight += 1             # reserva a vaga low antes de esperar o slot (evita dois low no mesmo vao)
        try:
            await self.pool.acquire(st, priority=request.get(PRIORITY_KEY))
        except BaseException:
            st.low_inflight -= 1
            raise
        self.metrics.decision(st.cfg.name, "low")
        self._note_affinity(info, st)
        eff = self.pool.low_reuse(info)
        t0 = time.monotonic()
        trace.update(backend=st.cfg.name, start=t0, reuse=eff.get(st.cfg.name, 0),
                     owner=max(eff, key=eff.get) if eff and max(eff.values()) > 0 else None)
        status, ok = "error", False
        slot = None
        detached = None
        try:
            payload = self._with_slot(raw, body, info, st)
            slot = await self._low_session_slot(st, info, trace, body, request)
            if slot is not None:
                payload = json.dumps({**json.loads(payload), "id_slot": slot, "cache_prompt": True},
                                     ensure_ascii=False).encode()
            if lease is not None:
                payload = self._with_model(payload, body, st.modes.resolve(info.model))
            resp, status, cache_n = await self._forward(request, st, "low", payload, retry_unavailable=True)
            trace["cache_n"] = cache_n
            ok = True
            if slot is not None:
                st.slot_sid[slot] = self.sessions.sid(info)
                st.slot_tokens[slot] = self._need_tokens(info)
                st.slot_seq += 1
                st.slot_used[slot] = st.slot_seq
            elif st.cfg.np == 1:
                st.slot_sid = {0: self.sessions.sid(info)}
            if str(status).startswith("2"):
                self.pool.record_affinity(info, st.cfg.name)
                if self.contention.enabled():
                    accepted = await self.contention.postsaves.defer(
                        request, resp, st, info, slot,
                        lambda st=st, slot=slot, lease=lease, t=t0, status=status, ok=ok, trace=trace:
                        self._low_release(st, slot, lease, t, status, ok, trace, post_save=True))
                    detached = True if accepted else None
                else:
                    # Preserve the existing low policy while the feature is OFF.
                    save = asyncio.ensure_future(self._low_session_save(st, info, slot, trace))
                    try:
                        await asyncio.shield(save)
                    except asyncio.CancelledError:
                        detached = save
                        raise
            return resp
        except KvCapacity as e:
            status = "low_kv_capacity"
            if trace.get("kv_orig") is not None:
                return trace["kv_orig"]
            trace["kv_orig"] = e.resp       # uma unica tentativa em outro backend; sem mark_failure
            trace["kv_exclude"] = frozenset({st.cfg.name})
            if time.monotonic() < deadline:
                raise _LowRetry() from None
            return e.resp
        except (ModelUnavailable, UpstreamDown) as e:
            if time.monotonic() < deadline:
                # erro antes de responder (conexao, 502/503, modelo indisponivel): volta a esperar um vao; low nao falha
                # por janela de GPU nem por recarga do modelo enquanto houver prazo
                status = "low_retry"
                raise _LowRetry() from None
            status = "low_error"
            if trace.get("kv_orig") is not None:
                return trace["kv_orig"]
            return web.json_response({"error": {"message": f"pool: {e}"}}, status=503,
                                     headers={"Retry-After": "30",
                                              "X-Pool-Reason": "low_upstream_error"})
        except asyncio.CancelledError:
            if detached is None:
                status = "low_client_cancel"
            raise
        finally:
            reserved_slot = trace.pop('reserved_slot', None)
            if slot is None:
                slot = reserved_slot
            if detached is True:
                pass  # background job owns the slot, permit and lease
            elif detached is not None:
                detached.add_done_callback(
                    lambda _f: self._low_release(st, slot, lease, t0, status, ok, trace))
            else:
                self._low_release(st, slot, lease, t0, status, ok, trace)

    def _low_release(self, st, slot, lease, t0, status, ok, trace, post_save=False) -> None:
        held, leases = [st], [lease] if lease is not None else []
        if post_save or self.tiers:
            self.contention.retain_pending(st, held, leases)
            if not held:
                # The existing quarantine reconciler releases foreground permits.
                # Convert accounting only; no permit/lease is released on uncertainty.
                st.low_inflight -= 1
        if slot is not None and held:
            st.slot_busy.discard(slot)
        for item in leases:
            item.release()
        dt = time.monotonic() - t0
        trace.update(status=status, svc=dt)
        for item in held:
            self.pool.release(item, dt if ok else None, low=True)
        self.metrics.request(st.cfg.name, status, dt)

    @staticmethod
    def _note_cold_prefill(request, trace: dict | None) -> None:
        """t2405/F-055: o motivo da restore recusada viaja em `X-Pool-Reason` (cold prefill declarado)."""
        if request is None or not trace:
            return
        reason = trace.get('restore_refused')
        if reason:
            request_log.cold_prefill_reason(request, str(reason))

    async def _low_session_slot(self, st: BackendState, info: RequestInfo, trace: dict, body: dict,
                                request=None) -> int | None:
        """Slot fixado para o pedido low (sessoes ligadas): o slot onde a sessao esta residente; senao um slot livre
        (vazio ou o menos recente), restaurando nele o estado salvo da sessao se houver. Falha no restore => prefill."""
        sess = self.sessions
        if not sess.enabled():
            await self._flush_dirty(st, [k for k in st.slot_dirty if k not in st.slot_busy])
            return None
        sid = sess.sid(info)
        if st.modes is not None and st.modes.epoch != st.slot_epoch:
            if st.slot_dirty:
                # t1856: se a engine/epoch reiniciou, o KV residente ja foi perdido. Registra a perda e
                # devolve o backend (t1628 continua valendo para engine viva: mesma epoch = fence).
                deadline = time.monotonic() + self._dirty_wait(None)
                while st.slot_dirty:
                    if await self._release_lost_dirty(st):
                        break
                    if st.snapshot_done is not None:
                        await self._wait_writer(st, deadline)
                        continue
                    if time.monotonic() < deadline:
                        await asyncio.sleep(self._dirty_poll_s(deadline))
                        continue
                    # t1628: sem prova (engine ainda fora/sem epoch) ninguem grava por cima do KV sujo.
                    st.dirty_fenced = True
                    st.operation_blocked = True
                    self.metrics.dirty_wait(st.cfg.name, "timeout")
                    raise DirtySnapshotUnavailable('dirty resident epoch changed; explicit recovery required')
            st.slot_tokens.clear()
            st.slot_sid.clear()              # modelo do router caiu/reiniciou desde o registro (2026-10-11: restart do
            st.slot_epoch = st.modes.epoch   # router deixou slot_sid dizendo "residente" com o slot vazio => 109 s)
        free = [k for k in range(st.cfg.np) if k not in st.slot_busy]
        if not free:
            # t1856: `no exclusively owned low slot` nao e 503 imediato: espera o slot ser devolvido.
            free = await self._wait_free_slot(st)
            if not free:
                raise DirtySnapshotUnavailable('no exclusively owned low slot')
        if sid is None:
            await self._flush_dirty(st, [k for k in free if k in st.slot_dirty])
            return None
        # o probe le /slots do servidor: e a verdade sobre onde o prefixo esta. O rastreamento interno (slot_sid) se
        # perde com pedidos de primeiro plano e saves desligados; 2026-10-11 04:03 ele mandou a sessao para o slot 0
        # com o prefixo (37k) no slot 1 => prefill completo de 298 s nas MI50
        # t1890: a ordem da prova (probe -> slot_sid -> indice de sessoes -> LRU) mora em `slot_affinity`, o mesmo
        # modulo do caminho de primeiro plano (contention.slot_hint). Antes, esta copia exigia
        # `reuse >= low_session_min_tokens` e, com o prefixo abaixo disso, descartava o probe E o slot_sid: o LRU
        # alternava 0,1,0,1,0 e cada turno refazia o prefill inteiro (t1843).
        entry = sess.lookup(info)
        snapshot_slot = None
        if entry and entry.get('origin') == st.cfg.name:
            snapshot_slot = (entry.get('origin_slot') or (None, None))[1]
        choice = slot_affinity.choose_slot(
            free, name=st.cfg.name, info=info, sid=sid, slot_sid=st.slot_sid,
            slot_used=st.slot_used, snapshot_slot=snapshot_slot, allow_lru=True,
            prefer_untracked=True)
        if choice.source == slot_affinity.PROBE:
            seen = choice.slot
            st.slot_busy.add(seen)
            trace['reserved_slot'] = seen
            dirty = st.slot_dirty.get(seen)
            if dirty is not None and sess.sid(dirty) != sid:
                await self._flush_dirty(st, [seen])
            st.slot_sid[seen] = sid
            await self._fit_unified(st, seen, info)
            return seen
        if choice.source == slot_affinity.TRACKING:
            mine = choice.slot
            st.slot_busy.add(mine)
            trace['reserved_slot'] = mine
            await self._fit_unified(st, mine, info)
            return mine
        slot = choice.slot
        st.slot_busy.add(slot)
        trace['reserved_slot'] = slot
        await self._flush_dirty(st, [slot])  # outra sessao vai sobrescrever: salva a residente se o arquivo esta atras
        st.slot_sid.pop(slot, None)
        st.slot_tokens.pop(slot, None)
        await self._fit_unified(st, slot, info)          # o conteudo antigo deixa de valer (sera sobrescrito)
        e = sess.pin_lookup(info)
        if e is None:
            await self._low_handoff(st, info, body, slot, None, trace)
            self._note_cold_prefill(request, trace)
            return slot
        t = time.monotonic()
        try:
            try:
                ok = await sess.restore_into(st, e, slot, refusal=trace)
            except Exception as ex:   # noqa: BLE001
                if self.tiers and self.tiers.busy(e['file']):
                    raise DirtySnapshotUnavailable('restore outcome unknown; no prefill over its writer') from ex
                log.info("sessao: restore falhou em %s (%s)", st.cfg.name, type(ex).__name__)
                ok = False
            trace.update(restored=e["tokens"] if ok else 0, restore_s=round(time.monotonic() - t, 2))
            # Hold the pin through any source restore that consumes this snapshot.
            await self._low_handoff(st, info, body, slot, e if ok else None, trace)
            self._note_cold_prefill(request, trace)
            return slot
        finally:
            sess.unpin(e)

    async def _low_handoff(self, st: BackendState, info: RequestInfo, body: dict, slot: int, e: dict | None,
                           trace: dict) -> bool:
        """Faixa low no destino do handoff (MI50) sem o prefixo residente: se faltam >= low_handoff_min_tokens de
        prefill e a origem (3090) esta ociosa, a origem restaura a sessao (se houver), prefilla so o que falta, salva,
        e o estado e restaurado no slot fixado do destino; o decode fica no destino. A 3090 so fica presa no prefill.
        False => caminho normal (restore da sessao no destino ou prefill no destino)."""
        if getattr(info, 'no_kv_persist', False) or self.kv_privacy.session(self.sessions.sid(info)):
            return False
        s, ch, pool = self.cfg.settings, self.cold_handoff, self.pool
        src = pool.states.get(s.handoff_source)
        if (not s.low_handoff or not s.handoff_enabled or st.cfg.name != s.handoff_target or src is None
                or info.has_image or "id_slot" in body):
            return False
        model = ch.model_of(st)
        if model and st.modes.resolve(info.model) != model:
            return False
        have = e["tokens"] if e and e.get("fmt") == st.cfg.handoff_state_format else 0
        est = info.est_prompt_tokens * (1.0 if info.exact_tokens else s.low_handoff_est_factor)
        if est - have < s.low_handoff_min_tokens:
            return False
        sid = self.sessions.sid(info)

        def free_slots():
            return [k for k in range(src.cfg.np) if k not in src.slot_busy]
        # basta UM slot livre na origem e nenhum pedido de primeiro plano nela (com np 2 a 3090 quase nunca fica toda
        # ociosa; exigir isso fazia o pedido esperar low_handoff_wait_s e prefillar frio nas MI50 do mesmo jeito)
        until = time.monotonic() + s.low_handoff_wait_s
        while (src not in pool._eligible(info, set()) or src.queued or src.handoff_busy
               or src.snapshot_done is not None or src.inflight - src.low_inflight > 0
               or src.inflight >= src.cfg.np or not free_slots()):
            if time.monotonic() >= until:
                self.metrics.handoffs["low_source_busy"] += 1
                return False
            await asyncio.sleep(0.2)
        fs = free_slots()
        mine = [k for k in fs if src.slot_sid.get(k) == sid]
        src_slot = mine[0] if mine else min(fs, key=lambda k: (k in src.slot_sid, src.slot_used.get(k, 0)))
        src.slot_busy.add(src_slot)        # sem await desde a checagem: reserva atomica do slot da origem
        await src.sem.acquire()            # inflight < np: ha permissao livre, nao suspende
        src.inflight += 1
        src.low_inflight += 1
        held = 1
        filename = "pp-handoff-" + uuid.uuid4().hex + ".bin"
        stages: dict = {}
        progress: dict = {}
        t = time.monotonic()
        try:
            if e is not None and src.slot_sid.get(src_slot) != sid:
                await self.sessions.restore_into(src, e, src_slot, refusal=trace)   # falhou => a origem prefilla tudo
            await self._flush_dirty(src, [src_slot])
            src.slot_sid.pop(src_slot, None)
            await self._fit_unified(src, src_slot, info)
            # sem timeout externo: prepare() limita o prefill pelo orcamento derivado dos tokens exatos
            _slot, count = await ch.prepare(src, st, body, filename, stages=stages, dst_slot=slot,
                                            src_slot=src_slot, progress=progress)
            src.slot_sid[src_slot] = sid
            src.slot_tokens[src_slot] = self._need_tokens(info)
            src.slot_seq += 1
            src.slot_used[src_slot] = src.slot_seq
            self.metrics.handoffs["low_ok"] += 1
            self.metrics.handoff_stages(stages)
            trace.update(handoff=count - 1, handoff_s=round(time.monotonic() - t, 2))
            log.info("handoff low: %d tokens, etapas %s", count - 1,
                     " ".join(f"{k}={v:.2f}s" for k, v in stages.items()))
            return True
        except Exception as ex:   # noqa: BLE001
            if self.tiers and (self.tiers.busy(filename) or st.operation_blocked):
                raise DirtySnapshotUnavailable('low handoff writer/restore is unresolved') from ex
            log.info("handoff low: falhou (%s: %s); caminho normal", type(ex).__name__, ex)
            if progress.get("src_slot") is not None and "prefill_save" in stages:
                await ch.quiesce(src, progress.get("src_slot"))   # deixa o prefixo parcial reaproveitavel (LCP)
            self.metrics.handoffs["low_fallback"] += 1
            trace.update(handoff=0, handoff_s=round(time.monotonic() - t, 2))
            return False
        finally:
            permits = [src] * held
            if self.tiers:
                self.contention.retain_pending(src, permits, [])
                if not permits:
                    src.low_inflight -= held  # quarantine releases foreground-counted permits
            for backend in permits:
                pool.release(backend, None, low=True)
            if permits:
                src.slot_busy.discard(src_slot)
            await ch.cleanup_async(filename)

    def _need_tokens(self, info: RequestInfo) -> int:
        f = 1.0 if info.exact_tokens else self.cfg.settings.low_handoff_est_factor
        return int(info.est_prompt_tokens * f) + 4096          # folga para a saida e o raciocinio

    async def _fit_unified(self, st: BackendState, slot: int, info: RequestInfo) -> None:
        """KV unificado (3090 -np 2, MI50 kv-unified): duas sessoes longas nao cabem juntas. Antes do turno, se a sessao
        somada as residentes nos outros slots passa de kv_unified_ctx, salva (se suja) e apaga as outras, das mais
        antigas para as mais novas, ate caber. Slots em uso por outro pedido ficam."""
        cap = st.cfg.kv_unified_ctx
        if cap <= 0 or st.cfg.np < 2:
            return
        need = self._need_tokens(info)
        others = sorted((k for k in st.slot_tokens if k != slot and k not in st.slot_busy),
                        key=lambda k: st.slot_used.get(k, 0))
        used = sum(v for k, v in st.slot_tokens.items() if k != slot)
        for k in others:
            if need + used <= cap:
                break
            await self._flush_dirty(st, [k])
            try:
                await self.cold_handoff.req(st, "POST", f"/slots/{k}?action=erase", {})
            except Exception as ex:   # noqa: BLE001
                log.info("sessao: erase do slot %s em %s falhou (%s)", k, st.cfg.name, type(ex).__name__)
                raise RuntimeError("unified KV erase did not reach a verified terminal result") from ex
            used -= st.slot_tokens.pop(k, 0)
            st.slot_sid.pop(k, None)
            log.info("sessao: slot %s de %s liberado para caber %d tokens (KV unificado %d)", k, st.cfg.name, need, cap)

    async def _flush_dirty(self, st: BackendState, slots, wait: float | None = None) -> None:
        """Salva os slots com turno adiado (low_session_save_every_tokens) antes que sejam sobrescritos. O chamador
        detem o slot (ou todos os slots do backend).

        t1856: `wait` e o teto de espera pelo writer/save pendente (default `dirty_wait_s`; 0 = antigo). Um save
        concorrente (outra sessao/writer pos-resposta) nao vira 503 imediato: espera e tenta de novo ate o teto."""
        budget = self._dirty_wait(wait)
        for k in slots:
            info = st.slot_dirty.get(k)
            if info is None:
                continue
            privacy = getattr(self, 'kv_privacy', None)
            if (getattr(info, 'no_kv_persist', False) or
                    (privacy and (privacy.slot(st.cfg.name, k) or privacy.session(self.sessions.sid(info))))):
                forget_dirty(st, k)
                log.info("sessao: slot %s privado descartado do slot_dirty em %s", k, st.cfg.name)
                continue
            deadline = time.monotonic() + budget
            attempts = 0
            while True:
                # writer/save em andamento (postsave) primeiro: nao ha o que concluir antes dele
                await self._wait_writer(st, deadline)
                if st.operation_blocked:
                    # t1856(c): engine/epoch provou reinicio -> o KV residente ja foi perdido
                    if await self._release_lost_dirty(st):
                        break
                    if st.operation_blocked:
                        if time.monotonic() >= deadline:
                            self.metrics.dirty_wait(st.cfg.name, "timeout")
                            raise DirtySnapshotUnavailable(
                                'dirty backend fenced/unknown; reconcile before persisting')
                        await asyncio.sleep(self._dirty_poll_s(deadline))
                        continue
                if st.slot_dirty.get(k) is not info:
                    break             # um writer/save concorrente ja persistiu este slot
                # t1628 decision: client priority never authorizes discarding dirty KV.
                # A refused/cancelled save leaves the slot dirty and blocks overwrite.
                t = time.monotonic()
                attempts += 1
                try:
                    e = await self.sessions.save(st, info, k, force=True)
                except Exception as ex:   # noqa: BLE001
                    log.info("sessao: save adiado falhou em %s (%s)", st.cfg.name, type(ex).__name__)
                    e = None
                if not e:
                    # no maximo 3 escritas por slot: save recusado nao pode virar rajada de writers
                    if attempts >= 3 or time.monotonic() >= deadline:
                        self.metrics.dirty_wait(st.cfg.name, "timeout")
                        raise DirtySnapshotUnavailable('dirty snapshot not persisted; overwrite/unload forbidden')
                    await asyncio.sleep(self._dirty_poll_s(deadline))
                    continue
                if st.slot_dirty.get(k) is info:
                    forget_dirty(st, k)
                self.metrics.dirty_wait(st.cfg.name, "settled")
                log.info("sessao: save adiado em %s slot %s: %s tokens em %.2fs", st.cfg.name, k, e["tokens"] if e else 0,
                         time.monotonic() - t)
                break

    # ---- t1856: backpressure de KV sujo + saida do fence por epoch --------------------------
    def _dirty_wait(self, wait: float | None) -> float:
        raw = self.cfg.settings.dirty_wait_s if wait is None else wait
        try:
            return max(0.0, float(raw))
        except (TypeError, ValueError):
            return 0.0

    def _dirty_poll_s(self, deadline: float) -> float:
        left = max(0.0, deadline - time.monotonic())
        return max(0.01, min(max(0.01, float(self.cfg.settings.dirty_poll_s)), left or 0.01))

    async def _wait_writer(self, st: BackendState, deadline: float) -> bool:
        """Espera o writer pos-resposta (`snapshot_done`) terminar; True se nao ha writer pendente."""
        job = getattr(st, "snapshot_done", None)
        if job is None:
            return True
        left = deadline - time.monotonic()
        if left <= 0:
            return False
        try:
            await asyncio.wait_for(asyncio.shield(job), left)
        except Exception:   # noqa: BLE001 - writer incerto: quem decide e' o fence
            return False
        return True

    async def _wait_free_slot(self, st: BackendState, wait: float | None = None) -> list[int]:
        """t1856: espera (ate `dirty_wait_s`) um slot sair de `slot_busy` em vez de 503 imediato."""
        deadline = time.monotonic() + self._dirty_wait(wait)
        while True:
            free = [k for k in range(st.cfg.np) if k not in st.slot_busy]
            if free or time.monotonic() >= deadline:
                return free
            await asyncio.sleep(self._dirty_poll_s(deadline))

    async def _engine_epoch(self, st: BackendState, model: str | None = None) -> str | None:
        """Epoch autenticada da engine que detem os slots (prova de reinicio do processo).
        None = sem prova (engine fora, sem contrato de slot-operations ou modelo nao carregado)."""
        try:
            if getattr(st.cfg, "router", False):
                manager = self.modes.get(st.cfg.name)
                canonical = (manager.resolve(model) if manager is not None and model else None) \
                    or self.cold_handoff.model_of(st)
                if manager is None or not canonical:
                    return None
                if canonical not in manager.modes.get(manager.mode or "", ()):
                    return None      # modelo nao esta carregado: nao ha epoch viva para comparar
                client = manager.ctl.slot_operations_for(canonical)
                cap = await asyncio.wait_for(
                    client._get_capability(manager.ctl.slotop_request(canonical)),
                    min(1.0, self.cfg.settings.handoff_timeout_s))
            else:
                client = self.cold_handoff.operations_for(st)
                cap = await asyncio.wait_for(
                    client._get_capability(
                        lambda method, path, body: self.cold_handoff._raw_req(st, method, path, body)),
                    min(1.0, self.cfg.settings.handoff_timeout_s))
        except Exception:      # noqa: BLE001 - sem prova: fail-closed (t1628)
            return None
        epoch = cap.get("engine_epoch") if isinstance(cap, dict) else None
        if isinstance(epoch, str) and epoch:
            st.engine_epoch = epoch
            return epoch
        return None

    async def _release_lost_dirty(self, st: BackendState) -> bool:
        """t1856(c): fence de KV sujo com prova de reinicio da engine: o KV residente morreu com o processo.

        Registra a perda (WARNING com sid/slot/tokens; o snapshot anterior em disco nao e' tocado, serve de
        restore) e devolve o backend ao roteamento. Com a MESMA epoch (engine viva) o dirty nunca e' liberado:
        a decisao t1628 continua valendo. Qualification: uma epoch por modelo; todas as epochs conhecidas dos
        slots sujos precisam discordar da epoch viva."""
        s = self.cfg.settings
        if not getattr(s, "fence_epoch_exit", True) or not st.dirty_fenced or not st.slot_dirty:
            return False
        if st.handoff_busy:
            return False          # writer terminal pendente: ainda nao ha prova de perda
        known: dict[str | None, dict[int, str]] = {}
        for slot, info in list(st.slot_dirty.items()):
            epoch = (st.dirty_epoch.get(slot, st.engine_epoch)
                     if hasattr(st, "dirty_epoch") else st.engine_epoch)
            if not isinstance(epoch, str) or not epoch:
                return False      # epoch desconhecida no momento em que o slot sujou: sem prova
            known.setdefault(getattr(info, "model", None), {})[slot] = epoch
        live = {}
        for model, slots in known.items():
            current = await self._engine_epoch(st, model)
            if current is None:
                return False      # engine inacessivel/nao carregada: sem prova de reinicio
            if any(epoch == current for epoch in slots.values()):
                return False      # algum KV sujo pode ser da engine viva: nao libera
            live[model] = current
        for slot, info in list(st.slot_dirty.items()):
            sid = self.sessions.sid(info)
            entry = self.sessions.entries.get(sid or "") or {}
            log.warning("sessao: KV residente perdido (engine reiniciou) backend=%s slot=%s sid=%s tokens=%s "
                        "snapshot=%s; dirty liberado sem salvar por cima",
                        st.cfg.name, slot, sid,
                        getattr(info, "est_prompt_tokens", None) or st.slot_tokens.get(slot),
                        entry.get("file"))
            forget_dirty(st, slot)
        st.slot_tokens.clear()
        st.slot_sid.clear()
        st.dirty_fenced = False
        st.operation_blocked = bool(st.handoff_busy)
        if st.modes is not None:
            st.slot_epoch = st.modes.epoch
        if st.engine_epoch is None or st.engine_epoch not in live.values():
            st.engine_epoch = next(iter(live.values()), st.engine_epoch)
        self.metrics.dirty_fence_release(st.cfg.name, "engine_epoch_changed")
        log.info("backend %s: fence de KV sujo liberado (epoch da engine mudou: %s)", st.cfg.name,
                 ",".join(sorted({str(v) for v in live.values()})))
        return True

    async def _release_dirty_fences(self) -> bool:
        """Tenta liberar (com prova) todos os fences de KV sujo. Barato quando nao ha fence."""
        released = False
        for st in self.pool.states.values():
            if st.dirty_fenced and not st.handoff_busy:
                try:
                    released = await self._release_lost_dirty(st) or released
                except Exception:   # noqa: BLE001 - o fence continua; nunca derruba o loop
                    log.exception("fence: falha ao avaliar saida do fence backend=%s", st.cfg.name)
        return released

    async def _route_dirty_backpressure(self, info: RequestInfo, exclude, deadline: float):
        """t1856(a): backend fora do roteamento SO por KV sujo nao vira 503 imediato. Espera o writer
        terminar e/ou a prova de reinicio liberar o fence, ate `deadline`; depois devolve None (503)."""
        while True:
            blocked = self.pool.dirty_blocked(info, exclude)
            if not blocked:
                return None
            if time.monotonic() >= deadline:
                return None
            for st in blocked:
                await self._release_lost_dirty(st)
                await self._wait_writer(st, min(deadline, time.monotonic() + max(0.01, self.cfg.settings.dirty_poll_s)))
            dec = self.pool.route(info, exclude)
            if dec is not None:
                self.metrics.dirty_wait(dec[0].cfg.name, "settled")
                return dec
            if time.monotonic() >= deadline:
                return None
            await asyncio.sleep(self._dirty_poll_s(deadline))

    async def _low_session_save(self, st: BackendState, info: RequestInfo, slot: int | None, trace: dict) -> None:
        """Depois do turno, ainda com o slot reservado: salva o KV da sessao (so backends de low_session_save_from)."""
        sess = self.sessions
        if not sess.enabled() or st.cfg.name not in self.cfg.settings.low_session_save_from:
            return
        if slot is None:
            return                # sem slot fixado nao se sabe qual slot atendeu
        privacy = getattr(self, 'kv_privacy', None)
        if (getattr(info, 'no_kv_persist', False) or
                (privacy and (privacy.session(self.sessions.sid(info)) or privacy.slot(st.cfg.name, slot)))):
            return
        every = self.cfg.settings.low_session_save_every_tokens
        if self.contention.enabled() and info.est_prompt_tokens >= 8192:
            every = 0
        if every > 0:
            prev = sess.entries.get(sess.sid(info) or "")
            now_tok = trace.get("cache_n") or 0
            if prev and prev.get("origin_slot") == (st.cfg.name, slot) and sess.lookup(info) is prev                     and now_tok - prev["tokens"] < every:
                mark_dirty(st, slot, info)     # arquivo ainda proximo: adia; salvo antes de o slot ser sobrescrito
                trace.update(saved=-1)
                return
        mark_dirty(st, slot, info)
        t = time.monotonic()
        try:
            e = await sess.save(st, info, slot)
        except Exception as ex:   # noqa: BLE001
            log.info("sessao: save falhou em %s (%s)", st.cfg.name, type(ex).__name__)
            e = None
        if e and st.slot_dirty.get(slot) is info:
            forget_dirty(st, slot)
        trace.update(saved=e["tokens"] if e else 0, save_s=round(time.monotonic() - t, 2))
        log.info("sessao: save em %s slot %s: %s tokens em %.2fs", st.cfg.name, slot, trace["saved"], trace["save_s"])

    def _low_model_parked(self, info: RequestInfo) -> bool:
        """O modelo so existe em routers saudaveis cujo modo atual nao o serve (e nada esta trocando): esperar seria
        indefinido, porque low nunca provoca troca."""
        hosts = [st for st in self.pool._eligible(info, set()) if st.modes is not None or not st.cfg.router]
        if not hosts or any(st.modes is None for st in hosts):
            return False
        return all(st.modes.switching is None and not st.modes.broken and st.modes.mode is not None
                   and not st.modes.available(st.modes.resolve(info.model)) for st in hosts)

    def _normalize_schemas(self, request: web.Request, raw: bytes, body: dict):
        """t1526: ancora `pattern` (e repara o que o conversor do llama.cpp recusa) ANTES de
        qualquer uso do corpo — decode, /apply-template do handoff, probe e request-log.
        Corpo que nao precisa de reparo sai byte a byte identico."""
        if not self.cfg.settings.schema_normalize:
            return raw, body
        raw, body, stats = schemas.normalize_body(raw, body,
                                                  cap=self.cfg.settings.schema_minmax_cap)
        if stats.events:
            for action, reason, n in stats.events:
                self.metrics._safe(self.metrics.schema_event, action, reason, n)
            # so contagens: a politica quebrada e' do cliente e o conteudo nunca vai ao log
            log.info("schema: corpo reparado antes do forward (%s)", stats.summary())
            request_log.schema(request, stats.events)
        return raw, body

    async def _probe(self, info: RequestInfo, body: dict) -> None:
        """Preenche info com tokens exatos e prefixo reaproveitavel por backend. Nunca falha o pedido."""
        if not hasattr(self.probe, "analyze"):    # SlotProbe legado: so find_owner
            try:
                info.hint = await self.probe.find_owner(self._probe_states(), info.messages)
            except Exception:
                log.exception("probe")
            return
        try:
            pr: ProbeResult = await self.probe.analyze(self._probe_states(), body)
        except Exception:
            log.exception("probe")
            return
        if pr.prompt_tokens is not None:
            info.est_prompt_tokens, info.exact_tokens = pr.prompt_tokens, True
        for name, a in pr.backends.items():
            info.reuse[name], info.slot[name] = a.reuse, a.slot

    def _on_demand_wait_s(self, product: str | None) -> float | None:
        """Prazo de fila de quem espera uma troca automatica de setup (t2198/P1).

        Devolve `None` quando o produto nao e do par `units.on_demand` (comportamento de
        sempre: `interactive_timeout_s`/`batch_timeout_s`) e o `wait_s` configurado quando e
        (`flashnext` em S-MIX, `35b` em S-FN). O MESMO valor decide as duas pontas: se ele
        existe, o pedido nao leva o 503 de "produto fora do setup ativo" e entra na fila com
        prazo para atravessar a troca (~300 s medidos, t2191 §4).
        """
        sched = getattr(self, "scheduler", None)
        on_demand = getattr(sched, "on_demand", None) if sched is not None else None
        if on_demand is None or not product:
            return None
        return on_demand.wait_s_for(product)

    def _on_demand_warmup(self, product: str | None) -> int | None:
        """`Retry-After` do 503 de um perfil `hold: false` (t2317) — `None` = nao e' o caso.

        Diferente do `_on_demand_wait_s`, este caminho NAO segura o pedido: registra a
        demanda (que e' o que acorda a troca, ja' que nada entra na fila) e devolve quantos
        segundos o cliente deve esperar antes de repetir. Quem nao serve o produto agora e
        nao e' do bloco `on_demand` continua no 503 generico de "produto fora do setup".
        """
        sched = getattr(self, "scheduler", None)
        on_demand = getattr(sched, "on_demand", None) if sched is not None else None
        if on_demand is None or not product:
            return None
        warmup = getattr(on_demand, "warmup_retry_after", None)
        if warmup is None:          # perfil unico antigo (sem o metodo): comportamento de antes
            return None
        return warmup(product)

    def _permit_wait_s(self, st: BackendState, lease) -> float | None:
        """Teto da espera pelo permit do backend (t2196/FN8b).

        `permit_wait: legacy` (default) devolve None => `queue_timeout_s` do pool (120 s), o
        comportamento historico. `permit_wait: deadline` devolve o prazo que o pedido ja tinha na
        fila global: o lease foi emitido, mas o pedido ainda espera o slot — e essa espera NAO
        pode ter teto proprio, senao o pedido morre em 120 s de board mesmo com prazo de 240 s
        (medido na t2195: 503 a 0,5 s dos slots liberarem).
        """
        if getattr(st.cfg, "permit_wait", "legacy") != "deadline":
            return None
        return lease.remaining()

    def _note_affinity(self, info: RequestInfo, st: BackendState) -> None:
        if not info.reuse:
            return
        best = max(info.reuse.values())
        mine = info.reuse.get(st.cfg.name, 0)
        outcome = "cold" if best <= 0 else ("owner" if mine >= best else "skipped")
        self.metrics.affinity_route(outcome, st.cfg.name, mine)

    # ---- t2369: prefixo reaproveitavel por request (request-log content-free) ----
    def _prefix_product(self, name: str) -> str | None:
        """Produto do backend no parque (`product` do board do GlobalScheduler), se declarado."""
        boards = getattr(getattr(self, "scheduler", None), "boards", None) or {}
        board = boards.get(name)
        product = getattr(board, "product", "") if board is not None else ""
        return product or None

    def _prefix_scope(self, info: RequestInfo, st: BackendState) -> tuple[str | None, dict[str, int]]:
        """(produto, {backend: reuso}) dos OUTROS backends do mesmo produto do escolhido.

        Com o parque declarado (boards) o escopo e' o `product` do board. Sem scheduler ligado
        (configs antigas) cai no conjunto de backends que anunciam o MESMO modelo do pedido —
        assim o teto do 27B nunca e' poluido por um slot de 35B.
        """
        product = self._prefix_product(st.cfg.name)
        states = getattr(getattr(self, "pool", None), "states", None) or {}
        scope: dict[str, int] = {}
        for name, reuse in info.reuse.items():
            if name == st.cfg.name:
                continue
            if product is not None:
                if self._prefix_product(name) != product:
                    continue
            else:
                models = getattr(getattr(states.get(name), "cfg", None), "models", None) or []
                if info.model and models and info.model not in models:
                    continue
            scope[name] = int(reuse or 0)
        return product, scope

    def _virtual_residency(self, sid: str | None) -> str:
        """t2401 item 1: `vram|host|absent` da sessao na tabela virtual (G4b).

        Sem scheduler (ou flag OFF) = `absent`: nenhuma sessao tem residencia virtual. E'
        leitura pura — nunca cria sessao nem toca no cofre.
        """
        fn = getattr(self.scheduler, "virtual_residency", None)
        return fn(sid) if fn is not None else "absent"

    def _record_prefix(self, request: web.Request, info: RequestInfo | None, st: BackendState) -> None:
        """Grava `prefix_reusable_tokens` do backend escolhido e do melhor outro slot.

        Fonte: `RequestInfo.reuse` preenchido pelo SlotProbe (patch exp24) na admissao. Backend
        sem exp24 (router, engine antiga) fica `None` no registro, nunca 0 por omissao.
        """
        if info is None or not info.reuse:
            return
        product, scope = self._prefix_scope(info, st)
        backend = info.reuse.get(st.cfg.name)
        best_other = max(scope.values()) if scope else None
        if backend is None and best_other is None:
            return
        request_log.prefix(request, backend=backend, best_other=best_other, product=product,
                           prompt_tokens=info.est_prompt_tokens if info.exact_tokens else None)
        # t2377 item 6 (t2369 sug. 2): o mesmo numero no expositor, por origem/produto.
        # `origin` = campaign quando o registro declara campanha; real caso contrario (mesma
        # classificacao do `request_log_gate`). Sem `metrics` (objeto minimo de teste) nada quebra.
        metrics = getattr(self, "metrics", None)
        if metrics is not None:
            origin = "campaign" if request_log.get_origin(request).get("campaign") else "real"
            metrics._safe(metrics.prefix_reusable_observe, origin, product, backend, best_other)

    @staticmethod
    def _with_slot(raw: bytes, body: dict, info: RequestInfo, st: BackendState) -> bytes:
        """Injeta id_slot do slot de maior afinidade (so backend exp24, reuse>0, cliente nao fixou)."""
        slot = info.slot.get(st.cfg.name)
        if slot is None or info.reuse.get(st.cfg.name, 0) <= 0 or "id_slot" in body:
            return raw
        return json.dumps({**body, "id_slot": slot}, ensure_ascii=False).encode()

    def _body_defaults(self, raw: bytes, body: dict) -> tuple[bytes, dict]:
        """t2423/F-095: defaults de corpo do ALIAS (`settings.model_body_defaults`).

        O nome do modelo da fachada e' o contrato: `inkling-2-mini-doc` pede o MESMO engine
        do `inkling-2-mini` (sem segunda engine, preset do `inkling-2-mini` intacto) com
        `speculative.n_max: 1`, que a t2399 mediu como o otimo de documento longo. Um campo
        que o cliente mandou NUNCA e' sobrescrito (o cliente vence, como no `extra_body` do
        render do :4000) e, sem default declarado, o corpo segue byte-a-byte como chegou.
        """
        name = body.get("model")
        if not isinstance(name, str):
            return raw, body
        defaults = self.cfg.settings.model_body_defaults.get(name)
        if not defaults:
            # o :4000 manda o nome do pool; clientes diretos do :8100 as vezes prefixam
            defaults = self.cfg.settings.model_body_defaults.get(name.removeprefix("openai/"))
        if not defaults:
            return raw, body
        injected = {k: v for k, v in defaults.items() if k not in body}
        if not injected:
            return raw, body
        body = {**body, **injected}
        return json.dumps(body, ensure_ascii=False).encode(), body

    @staticmethod
    def _with_model(raw: bytes, body: dict, model: str) -> bytes:
        """Backend router: o corpo leva o nome canonico do modelo (alias/default resolvidos)."""
        if body.get("model") == model:
            return raw
        return json.dumps({**json.loads(raw), "model": model}, ensure_ascii=False).encode()

    async def _forward(self, request: web.Request, st: BackendState, reason: str, raw: bytes,
                       handoff_cache: int | None = None, retry_unavailable: bool = False,
                       path: str = "/v1/chat/completions"):
        payload = json.loads(raw)
        protected = request.headers.get('x-no-kv-persist') == '1'
        if path == '/v1/chat/completions':
            info = RequestInfo.from_body(payload, self.cfg.settings)
            protected = protected or self.kv_privacy.session(self.sessions.sid(info))
        if protected:
            # Unknown engine-selected slot: conservatively quarantine every slot
            # on this backend. Never guess which resident KV contains private data.
            slot = payload.get('id_slot')
            if type(slot) is not int or slot < 0:
                slot = '*'
            self.kv_privacy.mark('slot', f'{st.cfg.name}:{slot}')
        else:
            slot = payload.get('id_slot')
            if type(slot) is int and self.kv_privacy.slot(st.cfg.name, slot):
                await self.cold_handoff.req(st, "POST", f"/slots/{slot}?action=erase", {})
        hdrs = {k: v for k, v in request.headers.items() if k.lower() not in DROP_REQ}
        hdrs.update(_auth(st))
        hdrs["Content-Type"] = "application/json"
        url = st.cfg.url.rstrip("/") + path
        try:
            up = await self.session.post(url, data=raw, headers=hdrs)
        except (aiohttp.ClientError, asyncio.TimeoutError, OSError) as e:
            raise UpstreamDown(f"{st.cfg.name}: {type(e).__name__}") from None
        handoff_outcome = request_log.get_handoff(request)
        log.info("pedido: backend=%s motivo=%s handoff=%s", st.cfg.name, reason, handoff_outcome)
        request_log.backend(request, st.cfg.name, reason=reason, handoff=handoff_outcome)
        if path == '/v1/chat/completions':
            # t2369: o pedido foi aceito por este backend — grava o prefixo medido nele.
            self._record_prefix(request, request.get(INFO_KEY), st)
        out_h = {k: v for k, v in up.headers.items() if k.lower() not in DROP_RESP}
        out_h["X-Pool-Backend"] = st.cfg.name
        out_h["X-Pool-Reason"] = reason
        # t2405/F-055: quando a restore foi recusada ANTES de tentar (layout de estado), o turno
        # segue em cold prefill declarado: `<rota>+state_layout_mismatch`.
        cold = request_log.get_cold_prefill(request)
        if cold:
            out_h["X-Pool-Reason"] = f"{reason}+{cold}"
            out_h["X-Pool-Cold-Prefill"] = cold
        try:
            if up.status == 503 and "text/event-stream" not in up.headers.get("Content-Type", ""):
                data = await up.read()
                if handoff_cache is None and b"kv_capacity_error" in data:
                    self.metrics._safe(self.metrics.kv_refusal, "/v1/chat/completions")
                    raise KvCapacity(web.Response(status=503, body=data, headers=out_h))
            if retry_unavailable and up.status in (502, 503):
                # faixa low: engine recarregando ("Loading model") ou saindo de janela de GPU; o pedido espera de novo
                raise UpstreamDown(f"{st.cfg.name}: HTTP {up.status}")
            if handoff_cache is not None and up.status >= 400:
                from .handoff import HandoffError
                raise HandoffError("decode HTTP error")
            if "text/event-stream" in up.headers.get("Content-Type", ""):
                resp = web.StreamResponse(status=up.status, headers=out_h)
                await resp.prepare(request)
                request[request_log.RESPONSE_STATUS_KEY] = resp.status
                request["pool_response_started"] = True
                tail = b""
                reqlog_sse = request_log.SSE(request)
                try:
                    async for chunk in up.content.iter_any():
                        reqlog_sse.feed(chunk)
                        tail = (tail + chunk)[-8192:]
                        await resp.write(chunk)
                    await resp.write_eof()
                    request['pool_response_complete'] = True
                except (ConnectionResetError, aiohttp.ClientConnectionError):
                    pass  # cliente saiu; o finally fecha a conexao a montante
                return resp, str(up.status), _cache_n(tail)
            try:
                data = await up.read()
            except (aiohttp.ClientError, asyncio.TimeoutError, OSError):
                if handoff_cache is not None:
                    from .handoff import HandoffError
                    raise HandoffError("decode body unavailable") from None
                raise
            request_log.response(request, data)
            if handoff_cache is not None:
                observed = _cache_n(data[-8192:])
                if observed is not None and observed < handoff_cache:
                    from .handoff import HandoffError
                    self.metrics.handoffs["cache_miss"] += 1
                    raise HandoffError("decode cache miss")
            return (web.Response(status=up.status, body=data, headers=out_h), str(up.status),
                    _cache_n(data[-8192:]))
        finally:
            up.close()  # desconexao/cancelamento: derruba o socket a montante (engine cancela a geracao)


class _LowRetry(Exception):
    """Pedido low que falhou antes de responder e ainda tem prazo: refaz a selecao."""


