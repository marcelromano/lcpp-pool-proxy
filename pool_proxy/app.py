from __future__ import annotations

import asyncio
import json
import logging
import time

import aiohttp
from aiohttp import web

from . import clock as clockmod
from . import config as cfgmod
from . import shutdown
from . import schemas
from . import vault_guard
from .obs import request_log
from .obs.canary import CanaryExposure, threshold_from_env
from .obs.counters import CounterStore
from .hooks import NullSlotProbe, SlotProbe
from .http.drain import DrainMixin
from .http.plan import PlanMixin
from .http.endpoints import EndpointsMixin
# Reexports de compatibilidade: o `pool_proxy.app` historico era o dono destes nomes,
# e testes/bench importam deles ali (a superficie publica nao se move num refactor).
from .engine import EngineClient, Timeouts
from .engine import auth_headers as _auth  # noqa: F401 - reexport historico do `pool_proxy.app`
from .http.proxy import DROP_REQ, INFO_KEY, KvCapacity, ProxyMixin, UpstreamDown  # noqa: F401
from .http.routes import RoutesMixin
from .http.setup import SetupMixin
from .http.vault import VaultPurgeEndpointMixin
# L1/t2877: espera in-band (200 + SSE de posicao) — dono do writer e do fim do stream.
from .http.wait_stream import WaitStreamMixin
from .kv.dirty import DirtyMixin, DirtySnapshotUnavailable
from .kvtier_boot import TiersMixin
from .modes import ModeManager
from .obs.metrics import Metrics
from .postsave import PRIORITY_KEY
from .routerctl import RouterCtl
from .routing.admission import AdmissionMixin, slot_payload  # noqa: F401
from .routing.handoff_chain import HandoffChain
from .routing.health import HealthSampleMixin
from .routing.lowband import LowBandMixin
from .routing.pool import BackendState, Pool
from .routing.probe import ProbeResult, ServerSlotProbe
from .routing.request_info import RequestInfo
from .sidecars import sidecar_fence

log = logging.getLogger("pool_proxy")


def _json_object_to_schema(raw: bytes, body: dict) -> tuple[bytes, dict]:
    """llama.cpp (mainline e ik) nao impoe `json_object` sem schema; `json_schema` e imposto. Converte para um
    schema generico de objeto, para o modelo nao devolver JSON dentro de cerca de markdown."""
    rf = body.get("response_format")
    if not isinstance(rf, dict) or rf.get("type") != "json_object" or rf.get("schema"):
        return raw, body
    body = {**body, "response_format": {"type": "json_schema",
                                        "json_schema": {"name": "json_object", "schema": {"type": "object"}}}}
    return json.dumps(body, ensure_ascii=False).encode(), body

class App(TiersMixin, ProxyMixin, DirtyMixin, LowBandMixin, HealthSampleMixin,
          WaitStreamMixin, AdmissionMixin, SetupMixin, DrainMixin, PlanMixin, RoutesMixin,
          EndpointsMixin, VaultPurgeEndpointMixin):
    """Composicao do servico (RESTRUCTURE §4 S16): so' o que e' de composicao.

    Rotas/endpoints/middlewares: `http/`; repasse ao engine: `http/proxy.py` (S11);
    admissao de primeiro plano: `routing/admission.py` (S13); faixa low:
    `routing/lowband.py` (S14); ordem dos handoffs: `routing/handoff_chain.py` (S15); KV
    sujo: `kv/dirty.py` (S12); tiers: `kvtier_boot.py` (F-298); carga legitima do `/health`
    (`503 Loading model`) e progresso de carga: `routing/health.py` (t2869). Aqui ficam a
    construcao dos servicos, o ciclo de vida (`_start`/`_stop`), a saude e a fronteira do
    pedido."""

    # default no proprio tipo: testes que montam o App sem __init__ continuam vendo o
    # relogio de sistema (comportamento atual) e scheduler=None.
    clock: clockmod.Clock = clockmod.SYSTEM
    scheduler = None
    units = None
    #: t2503/F-298: relatorio do orcamento do tmpfs da subida (cofre + low_session + folga
    #: do handoff contra o mount real). Lido pelo `/stats`; `None` antes da etapa `vault`.
    vault_budget = None

    def __init__(self, cfg: cfgmod.Config, probe: SlotProbe | None = None,
                 clock: clockmod.Clock | None = None, health_collector=None,
                 *, persist_counters: bool = False) -> None:
        self.cfg = cfg
        # F0 (DESENHO §4.3): relógio injetável, opt-in. Sem injeção = comportamento atual.
        self.clock: clockmod.Clock = clock or clockmod.SYSTEM
        # F-298: o estado do D2 (e o que o `App` faz com tiers) mora num ponto so':
        # `kvtier_boot.TiersMixin`, que a proxima onda extrai como plugin.
        self.init_tiers()
        request_log.start()
        self.pool = Pool(cfg)
        from .kvprivacy import KVPrivacy
        self.kv_privacy = KVPrivacy()
        self.metrics = Metrics(gpu_gauges=bool(getattr(cfg.settings, "metrics_gpu_gauges", True)))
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
        # t2513/S19: o UNICO cliente HTTP de engine. Ele nao abre socket (a sessao acima e'
        # o dono, criada no boot); aqui ficam URL, cabecalhos, prazos por papel e a
        # classificacao de falha. `probe`, `cold_handoff`, `routerctl` e o repasse usam este.
        # Nasce no `__init__` e tambem sob demanda (`engine`), porque alguns testes montam o
        # `App` por `App.__new__` so' com o que exercitam (S19 nao muda esse contrato).
        self._engine: EngineClient | None = EngineClient(
            lambda: self.session, timeouts=Timeouts.from_settings(cfg.settings))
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
        # t2654: embedder sob demanda (BGE-M3). Inerte sem `settings.embed.on_demand`:
        # nenhuma task, nenhuma leitura de placa e o `/v1/embeddings` segue no `nontext`.
        from .embed import Embed
        self.embed = Embed(self)
        # F-106: produtos de midia (TTS/STT/ComfyUI). Inerte sem `settings.media.enabled`:
        # nenhuma rota, nenhum atuador, nenhuma task.
        self.media = None
        if cfg.settings.media.enabled:
            from .media.service import MediaService
            self.media = MediaService.from_app(self)
        # Os DOIS sidecars de GPU derrubam a sua unit antes de uma troca de setup
        # (`before_setup_switch` e' um hook unico: quem soma e' o combinador).
        if self.scheduler is not None:
            combinador = sidecar_fence(self.stt, self.embed, *(
                [self.media] if self.media is not None else []))
            if combinador is not None:
                self.scheduler.before_setup_switch = combinador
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

    @property
    def engine(self) -> EngineClient:
        """O cliente unico de engine (S19); criado sob demanda em `App.__new__` de teste."""
        client = self.__dict__.get("_engine")
        if client is None:
            client = self.__dict__["_engine"] = EngineClient(
                lambda: self.session, timeouts=Timeouts.from_settings(self.cfg.settings))
        return client

    def _make_modes(self, st: BackendState) -> ModeManager:
        pol = st.cfg.mode_policy
        ctl = RouterCtl(lambda: self.session, st.cfg.url, lambda: _auth(st), pol.op_timeout_s, pol.poll_s,
                        ledger_dir=st.cfg.slotops_ledger_dir, engine_ids=st.cfg.model_engine_ids,
                        engine_owners=st.cfg.model_engine_owners, ledger_namespace=st.cfg.name,
                        snapshot_dir=self.cfg.settings.handoff_target_dir,
                        kv_privacy=self.kv_privacy)

        def health(ok: bool) -> None:
            if ok:
                if getattr(st, "slotops_fenced", False):
                    return
                self.pool.mark_ok(st)
            else:
                self.pool.mark_failure(st, hard=True, reason="mode_broken")
        manager = ModeManager(st.cfg, ctl, self.metrics, health, kv_privacy=self.kv_privacy)
        manager.nontext_enabled = self.cfg.settings.nontext_enabled
        # janela do handoff 35B: nada troca de modo no router enquanto ela esta aberta
        manager.maintenance_paused = lambda: st.paused
        manager.external_fence = lambda: bool(getattr(st, "slotops_fenced", False))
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
        """Sobe o pool **com prazo total e um retry unico** (t2471/F-199; t2480/F-218).

        Antes da t2471, `modes.sync`/`units.sync`/`probe.detect`/`swap35.reconcile`/
        `testjobs.start` (e o resto) rodavam sem teto dentro do `on_startup`, que acontece
        **antes** do bind do aiohttp: um `await` pendurado deixava o processo sem porta e sem
        dizer onde parou — exatamente o "sem bind" que a t2446 fechou para o `virtual_slots`,
        so' que na subida inteira.

        `settings.start_timeout_s` (default 120 s; 0 desliga) e' o prazo de CADA tentativa.
        Estourar cancela a etapa em voo, **nao** marca `_started` (fail-closed: os pedidos
        recebem 503 `starting`, nunca roteamento sem `units`/`modes` sincronizados) e publica
        a causa no log e em `/stats.startup`.

        t2480/F-218: antes de desistir, **um** retry das etapas que ainda nao concluiram, com
        o mesmo prazo. E' o caso "etapa lenta mas nao travada" (o `/slots` que demora mais que
        o watchdog num boot com engine subindo): as etapas ja' concluidas NAO repetem (a
        lista `_start_steps()` e' a unidade de retomada), e o que estava em voo recomeca do
        proprio inicio — por isso os `start()` de task moram em etapas sincronas separadas.
        Um travamento DETERMINISTICO (a mesma etapa pendura de novo) termina no 2o estouro,
        com `attempts: 2`/`retry_stage` no `/stats.startup` e a mesma falha de antes.
        """
        budget = self.start_timeout_s
        self.startup = {'timeout_s': budget, 'stage': 'restore', 'timed_out': False,
                        'cause': None, 'attempts': 0, 'retried': False, 'retry_stage': None,
                        'stages_done': [], 'stages_pending': []}
        etapas = [nome for nome, _ in self._start_steps()]
        tentativas = 2 if budget > 0 else 1     # `start_timeout_s: 0` = sem watchdog (rollback)
        skip: frozenset[str] = frozenset()
        for tentativa in range(1, tentativas + 1):
            self.startup['attempts'] = tentativa
            try:
                if budget <= 0:
                    await self._start_phases(skip=skip)
                else:
                    async with asyncio.timeout(budget):
                        await self._start_phases(skip=skip)
            except (asyncio.TimeoutError, TimeoutError):
                causa = str(self.startup.get('stage') or 'unknown')
                feitas = set(self.startup.get('stages_done') or ())
                pendentes = [n for n in etapas if n not in feitas]
                self.startup.update(timed_out=True, cause=causa,
                                    failure='start_timeout', stages_pending=pendentes)
                # o laco de saude pode nao ter nascido ainda: sem ele o pool fica cego
                # justamente no caso em que alguem precisa ver o parque voltar
                if self._health_task is None:
                    self._health_task = asyncio.create_task(self._health_loop())
                if tentativa < tentativas:
                    self.startup.update(retried=True, retry_stage=causa)
                    skip = frozenset(feitas)
                    log.warning("startup: `App._start` estourou %gs na etapa %r; retry unico "
                                "das %d etapa(s) pendentes (%s) com o mesmo prazo",
                                budget, causa, len(pendentes),
                                ",".join(pendentes) or "-")
                    continue
                log.error("startup: `App._start` estourou o prazo total de %gs na etapa %r "
                          "em %d tentativa(s); seguindo SEM `_started` (503 `starting`) e com "
                          "a causa em /stats.startup", budget, causa, tentativa)
                # Nada de cleanup aqui: a `ClientSession` e o laco de saude seguem vivos para
                # o `/stats` e o `/health` explicarem a subida degradada (falha comum continua
                # saindo pelo `except` do `_start_phases`, que fecha e relanca).
                return
            else:
                if tentativa > 1:
                    self.startup.update(timed_out=False, cause=None, failure=None,
                                        stages_pending=[])
                    log.info("startup: retry unico concluiu o boot (a etapa %r estourou no "
                             "1o passo e terminou no 2o)", self.startup.get('retry_stage'))
                return

    @property
    def start_timeout_s(self) -> float:
        """Prazo de cada tentativa do `_start` (0 = sem watchdog, comportamento antigo)."""
        try:
            return max(0.0, float(getattr(self.cfg.settings, 'start_timeout_s', 0.0)))
        except (TypeError, ValueError):
            return 0.0

    def _start_stage(self, nome: str) -> None:
        """Marca a etapa do `_start` em voo (a causa que o watchdog publica)."""
        if not isinstance(getattr(self, 'startup', None), dict):
            self.startup = {}
        self.startup['stage'] = str(nome)

    def _start_steps(self):
        """Etapas do boot como `(nome, funcao)`, NA ORDEM (t2480/F-218).

        A lista e' o contrato do retry unico: uma etapa so' entra em `stages_done` quando a
        funcao retorna (ou devolve `'abort'`, um gate legitimo) e as concluidas nao rodam de
        novo. Os `start()` de task (laco de saude, `cold_handoff`, `units`/`scheduler`,
        `swap35`) ficam em etapas SINCRONAS proprias: `asyncio.timeout` so' interrompe num
        `await`, entao etapa que pode ser cancelada nao cria task antes do ultimo await dela.
        """
        return [
            # F-424/t2523: o guard de dono unico do cofre e' a PRIMEIRA coisa que o boot
            # precisa declarar. A degradacao dele e' silenciosa por desenho (o pool segue
            # servindo), entao a linha `guard: ativo (N dirs)|inativo (motivo)` vai para o
            # journal e para o `/stats.startup` — e o smoke do `predeploy_gate` reprova
            # `inativo` quando a config exige cofre.
            ('guard', self._start_step_guard),
            ('counters', self._start_step_counters),
            ('session', self._start_step_session),
            # t2503/F-298: indice duravel do cofre ANTES de a poda de indices rodar (etapa
            # `sessions`) — o boot recupera as sessoes e o `prune_orphan_snapshots` respeita
            # o que o indice cita.
            ('vault', self._start_step_vault),
            ('tiers', self._start_step_tiers),
            ('sessions', self._start_step_sessions),
            ('tiers.activate', self._start_step_tiers_activate),
            ('background.start', self._start_step_background),
            ('probe.detect', self._start_step_probe),
            ('modes.sync', self._start_step_modes_sync),
            ('modes.start', self._start_step_modes_start),
            ('swap35.reconcile', self._start_step_swap35_reconcile),
            ('units.sync', self._start_step_units),
            ('scheduler.reconcile', self._start_step_scheduler_reconcile),
            ('scheduler.start', self._start_step_scheduler_start),
            ('swap35.start', self._start_step_swap35_start),
            ('testjobs.start', self._start_step_testjobs),
            ('ready', self._start_step_ready),
        ]

    async def _start_phases(self, *, skip=()) -> None:
        """Etapas do boot (as MESMAS de antes), pulando as ja' concluidas (t2480/F-218)."""
        self._started = False
        done: list[str] = list(self.startup.setdefault('stages_done', []))
        try:
            for nome, etapa in self._start_steps():
                if nome in skip:
                    continue
                self._start_stage(nome)
                if await etapa() == 'abort':
                    return      # gate legitimo (tiers nao verificados): nao e' falha de prazo
                done.append(nome)
                self.startup['stages_done'] = done
        except Exception:
            await self.abort_tiers()      # F-298: o worker do D2 e' do ponto de extensao
            await self.close_session()    # t2511: mesmo dono do fechamento do `_stop`
            raise

    # -- etapas (uma funcao por nome de `_start_steps`) ----------------------

    async def _start_step_guard(self):
        """F-424/t2523: publica a linha de boot do guard no journal e no `/stats.startup`."""
        estado = vault_guard.status()
        linha = vault_guard.boot_line(estado)
        self.startup['guard'] = estado
        self.startup['guard_line'] = linha
        log.info("%s", linha)
        if self.metrics is not None:
            self.metrics._safe(self.metrics.set_vault_guard, estado)

    async def _start_step_counters(self):
        """t2401 item 2: contadores do processo anterior ANTES de qualquer incremento novo."""
        self._restore_counters()

    async def _start_step_session(self):
        """Cria a `ClientSession` do pool (idempotente: o retry reusa a existente)."""
        if self.session is not None and not self.session.closed:
            return
        self.session = aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=None, sock_connect=self.cfg.settings.connect_timeout_s),
            auto_decompress=False)

    async def _start_step_vault(self):
        """t2503/F-298: recupera o indice duravel do cofre e confere o orcamento do tmpfs.

        Antes desta etapa nada podia recuperar as sessoes: o indice do cofre e' em memoria
        e o `prune_orphan_snapshots` (60 s depois do boot) apagava os `unit-*.bin` de um
        processo anterior — 88 snapshots em 7 dias (t2501 §1.2). A recuperacao roda em
        thread (sqlite/`stat` do tmpfs) e nunca impede a subida; sem a flag e' no-op.
        """
        scheduler = self.scheduler
        if scheduler is None:
            return
        try:
            restored = await asyncio.to_thread(scheduler.recover_vault_index)
        except Exception:                 # noqa: BLE001 - observacao, nao bloqueio de boot
            log.exception("scheduler: recuperacao do indice duravel do cofre falhou; "
                          "poda de orfaos fica no comportamento anterior")
        else:
            if restored:
                log.info("scheduler: cofre recuperou %d sessao(oes) do indice duravel",
                         restored)
        from .scheduler.vaultpolicy import check_vault_budget
        check_vault_budget(self)

    async def _start_step_tiers(self):
        if self.cfg.settings.kv_tiers_enabled and not await self._start_tiers():
            return 'abort'      # no legacy prune/controller/inference on an unverified tier release

    async def _start_step_sessions(self):
        self.sessions.reconcile_missing_indexes()
        await self.cold_handoff.reconcile_startup()
        self.sessions.reconcile_missing_indexes()
        self.sessions._purge_orphans()
        self.sessions.expire_ttl()
        self.sessions.start()

    async def _start_step_tiers_activate(self):
        if self.tiers and not await self._finish_tier_activation():
            return 'abort'

    async def _start_step_background(self):
        """Laco de saude + `cold_handoff`: tasks criadas uma vez, sem `await` depois."""
        if self._health_task is None:
            self._health_task = asyncio.create_task(self._health_loop())
        self.cold_handoff.start()

    async def _start_step_probe(self):
        if hasattr(self.probe, "attach"):
            self.probe.attach(self.engine, self.metrics)
            await self.probe.detect(self._probe_states())   # capability exp24 no start

    async def _start_step_modes_sync(self):
        # Resolve each router-mode child ledger before marking App startup ready;
        # `sync()` itself stays fail-closed and the worker retries unresolved rows.
        for m in self.modes.values():
            await m.sync()

    async def _start_step_modes_start(self):
        for m in self.modes.values():
            m.start()

    async def _start_step_swap35_reconcile(self):
        # reconcilia a janela do 35B ANTES de ficar pronto (27B SEMPRE de pe)
        if not self.tiers:
            await self.swap35.reconcile()

    async def _start_step_units(self):
        if self.units is not None:
            # t2098: alinha o modo do parque ao que ja esta de pe (somente leitura) e
            # so entao liga o worker de decisao. Com scheduler ligado, o GlobalScheduler
            # e o dono unico das trocas de modo (F4).
            if self.cfg.settings.units.scheduler.modular_slots:
                await self.units.sync_physical()
            else:
                self.units.sync()
            if self.scheduler is None:
                self.units.start()

    async def _start_step_scheduler_reconcile(self):
        if self.scheduler is None:
            return
        self.scheduler.sync_from_units()
        # t2401 (t2395 sug. 3): com a engine JA viva, reconcilia a tabela de sessoes
        # virtuais com o `/slots` antes de servir — fecha o caso "pool reiniciou com a
        # engine viva" (o §5.2 da t2393 observou fantasma justamente depois de restart)
        # sem esperar o primeiro sample de saude. Falha aqui nunca impede a subida.
        # t2446/F-148: nem uma placa/engine AUSENTE impede: prazo por leitura
        # (`virtual_slots.reconcile_timeout_s`) e prazo total do boot
        # (`boot_timeout_s`); o que nao deu para ler fica PENDENTE para a saude.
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

    async def _start_step_scheduler_start(self):
        if self.scheduler is not None:
            self.scheduler.start()

    async def _start_step_swap35_start(self):
        self.swap35.start()
        # t2426/F-099: profundidade efetiva do draft (`draft/rodada`) por modelo no
        # `/metrics`, a partir do registro final do request-log (sem `-lv 5`).
        from .obs import request_log as _rlog
        # t2616/C12: o mesmo registro final alimenta o custo MEDIDO do prefill frio
        # (`timings.prompt_ms` dos turnos marcados por `request_log.cold`).
        _rlog.set_response_observer(
            lambda rec: (self.metrics._safe(self.metrics.draft_observe, rec),
                         self.metrics._safe(self.metrics.cold_paid_observe, rec)))

    async def _start_step_testjobs(self):
        if self.testjobs is not None:
            from .obs import request_log as _rlog
            _rlog.set_timings_observer(
                lambda b, s: self.metrics.ttft(b, s, self.cfg.settings.testjobs.policy.ttft_window_n))
            await self.testjobs.start()

    async def _start_step_ready(self):
        if self.media is not None:
            self.media.start()
        self._started = True
        self._start_counters()

    async def _reconcile_virtual_on_boot(self) -> int:
        """Reconciliacao de `virtual_slots`/`slot_view` no boot, com prazo (t2446/F-148).

        A reconciliacao e' observacao, mas rodava **antes** de o pool ficar pronto e sem teto:
        um `/slots` que aceita a conexao e nao responde (engine carregando de verdade, LXC
        parado sem RST) prendia o `await` para sempre — foi o que a t2441 viu como instancia
        de staging "sem bind por >40 s" (`work/t2441/evidence/CT-ID-boot-hang.log`).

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

    async def _stop(self, _app) -> None:
        """Desliga o pool — dono da ordem e da rede: `pool_proxy/shutdown.py` (t2511 #3).

        Ate' a t2510 esta funcao era a corrente de `await` inteira e uma etapa que falhasse
        (ou fosse cancelada) pulava as seguintes, inclusive o fechamento da `ClientSession`
        (`ERROR asyncio Unclosed client session` em alguns restarts). O detalhe, a ordem e
        as tres regras de robustez moram no modulo do desligamento; aqui fica so' a chamada.
        """
        await shutdown.stop(self)

    async def close_session(self) -> None:
        """Fecha a `ClientSession` do pool (dono: `pool_proxy/shutdown.py`; t2511 #3)."""
        await shutdown.close_session(self)

    # ---- saude -----------------------------------------------------------
    async def check_all(self) -> None:
        await asyncio.gather(*(self._check(st) for st in self.pool.states.values()))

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
            try:
                resp = await self._chat_ready(request, raw, body, info)
            except DirtySnapshotUnavailable:
                # L1/t2877: a recusa sai como SSE se o 200 da espera in-band ja' foi para o fio
                # (`_wait_stream_settle`); sem a flag e' o `json_response` de sempre.
                resp = web.json_response(
                    {'error': {'message': 'dirty snapshot unavailable; resident KV preserved'}},
                    status=503, headers={'Retry-After': '5', 'X-Pool-Reason': 'dirty_snapshot'})
            return await self._wait_stream_settle(request, resp)
        finally:
            self._wait_stream_abandon(request)
            ticket.release()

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
            info.prefix_share[name] = a.prefix_share_tokens   # F-1015: so o slot escolhido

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

        Fonte: `RequestInfo.reuse` do probe exp24; sem exp24 fica `None`, nunca 0 por omissao.
        F-1015: `prefix_share_tokens` = `n_prefix_shared` do slot escolhido PELO PROBE, nao do lease.
        """
        if info is None or not info.reuse:
            return
        request_log.prefix_share_tokens(request, info.prefix_share.get(st.cfg.name))
        product, scope = self._prefix_scope(info, st)
        backend = info.reuse.get(st.cfg.name)
        best_other = max(scope.values()) if scope else None
        if backend is None and best_other is None:
            return
        request_log.prefix(request, backend=backend, best_other=best_other, product=product,
                           prompt_tokens=info.est_prompt_tokens if info.exact_tokens else None)
        # t2377: mesmo numero no expositor; sem `metrics` nada quebra.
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

    # ---- t2499/S15: a ordem dos planejadores de handoff num dono so' -------------------
    @property
    def handoff_chain(self) -> HandoffChain:
        """`contention -> cold -> swap35`, na ordem, como lista explicita (S15).

        Montado na hora sobre os atributos do `App`: testes que substituem um planejador
        (`app.swap35 = ...`) continuam valendo, e um `App.__new__(App)` (sem `__init__`)
        nao precisa de estado novo. A ordem e' o contrato; quem itera e' o `HandoffChain`.
        """
        chain = self.__dict__.get("_handoff_chain")
        if chain is None:
            chain = HandoffChain(self)
            self.__dict__["_handoff_chain"] = chain
        return chain
