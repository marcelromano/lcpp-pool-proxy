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
            "transfer-encoding", "keep-alive", "te", "upgrade", "accept-encoding"}
DROP_RESP = {"content-length", "transfer-encoding", "connection", "keep-alive", "content-encoding"}


_CACHE_N = re.compile(rb'"cache_n"\s*:\s*(\d+)')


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


def _auth(st: BackendState) -> dict[str, str]:
    key = os.environ.get(st.cfg.key_env, "") if st.cfg.key_env else ""
    return {"Authorization": f"Bearer {key}"} if key else {}


from .http.drain import DrainMixin


class App(DrainMixin, RoutesMixin, EndpointsMixin):
    """Composicao do servico (DESENHO §3): as rotas/endpoints e os middlewares vem dos
    mixins de `pool_proxy/http/`; o ciclo de vida, a admissao e o forward ficam aqui."""

    # default no proprio tipo: testes que montam o App sem __init__ continuam vendo o
    # relogio de sistema (comportamento atual).
    clock: clockmod.Clock = clockmod.SYSTEM

    def __init__(self, cfg: cfgmod.Config, probe: SlotProbe | None = None,
                 clock: clockmod.Clock | None = None) -> None:
        self.cfg = cfg
        # F0 (DESENHO §4.3): relógio injetável, opt-in. Sem injeção = comportamento atual.
        self.clock: clockmod.Clock = clock or clockmod.SYSTEM
        self.kv_tiers_blocker = None
        self.tiers = None
        self.tier_worker = None
        #: o D2 e ativado POR BACKEND. `tier_backends` e mutavel em tempo de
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
        self.modes: dict[str, ModeManager] = {}
        self._started = False
        #/R7: router de unidade (parque 3090 + RX + MI50). Inerte sem
        # `settings.units.enabled`: nenhuma task, nenhum filtro, nenhuma leitura de host.
        self.units = None
        if cfg.settings.units.enabled:
            from .units import PoolParkOps, UnitRouter
            self.units = UnitRouter(cfg.settings.units,
                                    PoolParkOps(self, cfg=cfg.settings.units),
                                    metrics=self.metrics, clock=self.clock.now)
            self.pool.unit_filter = self.units.allow_backend
        #: escalonador de jobs de teste (D5: in-process). Sem `enabled`, nada existe:
        # nem rotas, nem task, nem leitura de chave.
        self.testjobs = None
        if cfg.settings.testjobs.enabled:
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
                self.pool.mark_failure(st, hard=True)
        manager = ModeManager(st.cfg, ctl, self.metrics, health, kv_privacy=self.kv_privacy)
        manager.nontext_enabled = self.cfg.settings.nontext_enabled
        # janela do handoff 35B: nada troca de modo no router enquanto ela esta aberta
        manager.maintenance_paused = lambda: st.paused
        manager.block_switch = lambda: (self.swap35.blocking_switch() or st.paused or st.operation_blocked
            or bool(self.tier_worker and self.tier_worker.last_error))
        manager.before_unload = lambda: self._flush_dirty(st, list(st.slot_dirty), wait=0.0)
        return manager

    def _probe_states(self) -> list[BackendState]:
        """O probe exp24 nao fala com router (GET /slots sem model e invalido, com model autocarrega)."""
        return [st for st in self.pool.states.values() if not st.cfg.router]

    async def _start(self, _app) -> None:
        self._started = False
        self.session = aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=None, sock_connect=self.cfg.settings.connect_timeout_s),
            auto_decompress=False)
        try:
            if self.cfg.settings.kv_tiers_enabled and not await self._start_tiers():
                return  # no legacy prune/controller/inference on an unverified tier release
            self.sessions.reconcile_missing_indexes()
            await self.cold_handoff.reconcile_startup()
            self.sessions.reconcile_missing_indexes()
            self.sessions._purge_orphans()
            self.sessions.expire_ttl()
            self.sessions.start()
            if self.tiers and not await self._finish_tier_activation():
                return
            self._health_task = asyncio.create_task(self._health_loop())
            self.cold_handoff.start()
            if hasattr(self.probe, "attach"):
                self.probe.attach(self.session, _auth, self.metrics)
                await self.probe.detect(self._probe_states())   # capability exp24 no start
            # Resolve each router-mode child ledger before marking App startup ready;
            # `sync()` itself stays fail-closed and the worker retries unresolved rows.
            for m in self.modes.values():
                await m.sync()
            for m in self.modes.values():
                m.start()
            # reconcilia a janela do 35B ANTES de ficar pronto (27B SEMPRE de pe)
            if not self.tiers:
                await self.swap35.reconcile()
            if self.units is not None:
                #: alinha o modo do parque ao que ja esta de pe (somente leitura) e
                # so entao liga o worker de decisao. Antes disso o filtro fica inerte.
                self.units.sync()
                self.units.start()
            self.swap35.start()
            if self.testjobs is not None:
                from . import request_log as _rlog
                _rlog.set_timings_observer(
                    lambda b, s: self.metrics.ttft(b, s, self.cfg.settings.testjobs.policy.ttft_window_n))
                await self.testjobs.start()
            self._started = True
        except Exception:
            if self.tier_worker:
                await self.tier_worker.close()
            if self.session and not self.session.closed:
                await self.session.close()
            raise

    def tiers_for(self, backend):
        """Adapter do D2 para ESTE backend (None = caminho legado, sem tier)."""
        return self.tiers if self.tiers is not None and backend in self.tier_backends else None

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

        Backend com connect pendurado (container/engine parado sem RST) nao pode atrasar a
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
            # Handshake POR BACKEND (): backend parado (janela de GPU, RouterError),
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
        if self.testjobs is not None:
            try:
                await self.testjobs.stop()
            except Exception:
                log.exception("testjobs: stop falhou")
        await self.contention.postsaves.drain()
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
            #: fila de auditoria e daemon, mas fechar explicitamente deixa o
            # shutdown deterministico (nenhum digest orfao durante o restart).
            await asyncio.to_thread(self.tiers.store.stop_audit, 5.0)
        if self.tiers is not None and getattr(self.tiers.store, 'prefetch', None) is not None:
            #: a pre-busca e advisory e daemon; fechar deixa o restart limpo.
            await asyncio.to_thread(self.tiers.store.stop_prefetch, 5.0)
        if self.session:
            await self.session.close()

    # ---- saude -----------------------------------------------------------
    async def check_all(self) -> None:
        await asyncio.gather(*(self._check(st) for st in self.pool.states.values()))

    async def _check(self, st: BackendState) -> None:
        try:
            async with self.session.get(
                    st.cfg.url.rstrip("/") + "/health", headers=_auth(st),
                    timeout=aiohttp.ClientTimeout(total=self.cfg.settings.health_timeout_s)) as r:
                ok = r.status == 200
        except (aiohttp.ClientError, asyncio.TimeoutError, OSError):
            ok = False
        if ok and st.modes is not None and st.modes.broken:
            return      # router responde mas esta sem o modelo do modo: o ModeManager decide a volta
        if ok:
            was_down = not st.healthy
            if was_down:
                log.info("backend %s voltou", st.cfg.name)
            self.pool.mark_ok(st)
            if st.dirty_fenced:
                #: backend voltou e a engine/epoch provou reinicio: o KV residente sujo morreu
                # com o processo. Sem prova (mesma epoch) o fence continua ().
                await self._release_lost_dirty(st)
            if was_down and st.cfg.name not in self.tier_backends:
                # backend voltou: tenta o D2 na hora, sem restart do proxy ()
                self._schedule_tier_retry()
        else:
            was = st.healthy
            self.pool.mark_failure(st)
            if was and not st.healthy:
                log.warning("backend %s removido (health falhou)", st.cfg.name)

    async def _health_loop(self) -> None:
        while True:
            try:
                await self.check_all()
                await self._release_dirty_fences()
            except Exception:
                log.exception("health loop")
            if (self._tier_pending() and time.monotonic() - self._tier_retried_at
                    >= self.cfg.settings.kv_tiers_retry_s):
                self._schedule_tier_retry()
            await asyncio.sleep(self.cfg.settings.health_interval_s)

    # ---- chat ------------------------------------------------------------
    async def chat(self, request: web.Request) -> web.StreamResponse:
        if not self._started or (getattr(self, 'tier_worker', None) and self.tier_worker.last_error):
            return web.json_response({"error": {"message": "Service unavailable: startup/tier reconciliation required"}}, status=503)
        raw = await request.read()
        try:
            body = json.loads(raw)
            if not isinstance(body, dict):
                raise ValueError
        except ValueError:
            return web.json_response({"error": {"message": "JSON invalido"}}, status=400)
        if body.get("model") in self.cfg.settings.nontext_routes:
            return await self.nontext.handle(request)
        for manager in getattr(self, 'modes', {}).values():
            canonical = manager.aliases.get(body.get('model'), body.get('model'))
            if canonical in manager.known and manager.mode_for(canonical) in manager.cfg.nontext_modes:
                return web.json_response({'error': {'message': 'explicit enabled nontext route required'}}, status=404)
        request_log.body(request, body, self.cfg.models)
        self.metrics._safe(self.metrics.request_n_observe, "/v1/chat/completions", body.get("n"))
        raw, body = _json_object_to_schema(raw, body)
        raw, body = self._normalize_schemas(request, raw, body)
        info = RequestInfo.from_body(body, self.cfg.settings)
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
                                     status=503, headers={'Retry-After':'5'})
        finally:
            ticket.release()

    async def _chat_ready(self, request, raw, body, info):
        if request.headers.get(self.cfg.settings.low_priority_header, "").lower() == "low":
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
                #: backend fora do roteamento SO por KV sujo (save/writer pendente ou fence)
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
                    #: o proxy fixou o slot (contention.reserve_slot) -> sabe quem o ocupa;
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
                self.pool.mark_failure(st, hard=True)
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
                                 headers={"Retry-After": "5"})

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
                continue          #: engine reiniciou -> fence liberado; reavalia sem esperar o poll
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
                                         status=503, headers={"Retry-After": "30"})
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
            slot = await self._low_session_slot(st, info, trace, body)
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
            return web.json_response({"error": {"message": f"pool: {e}"}}, status=503, headers={"Retry-After": "30"})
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

    async def _low_session_slot(self, st: BackendState, info: RequestInfo, trace: dict, body: dict) -> int | None:
        """Slot fixado para o pedido low (sessoes ligadas): o slot onde a sessao esta residente; senao um slot livre
        (vazio ou o menos recente), restaurando nele o estado salvo da sessao se houver. Falha no restore => prefill."""
        sess = self.sessions
        if not sess.enabled():
            await self._flush_dirty(st, [k for k in st.slot_dirty if k not in st.slot_busy])
            return None
        sid = sess.sid(info)
        if st.modes is not None and st.modes.epoch != st.slot_epoch:
            if st.slot_dirty:
                #: se a engine/epoch reiniciou, o KV residente ja foi perdido. Registra a perda e
                # devolve o backend (continua valendo para engine viva: mesma epoch = fence).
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
                    #: sem prova (engine ainda fora/sem epoch) ninguem grava por cima do KV sujo.
                    st.dirty_fenced = True
                    st.operation_blocked = True
                    self.metrics.dirty_wait(st.cfg.name, "timeout")
                    raise DirtySnapshotUnavailable('dirty resident epoch changed; explicit recovery required')
            st.slot_tokens.clear()
            st.slot_sid.clear()              # modelo do router caiu/reiniciou desde o registro (2026-10-11: restart do
            st.slot_epoch = st.modes.epoch   # router deixou slot_sid dizendo "residente" com o slot vazio => 109 s)
        free = [k for k in range(st.cfg.np) if k not in st.slot_busy]
        if not free:
            #: `no exclusively owned low slot` nao e 503 imediato: espera o slot ser devolvido.
            free = await self._wait_free_slot(st)
            if not free:
                raise DirtySnapshotUnavailable('no exclusively owned low slot')
        if sid is None:
            await self._flush_dirty(st, [k for k in free if k in st.slot_dirty])
            return None
        # o probe le /slots do servidor: e a verdade sobre onde o prefixo esta. O rastreamento interno (slot_sid) se
        # perde com pedidos de primeiro plano e saves desligados; 2026-10-11 04:03 ele mandou a sessao para o slot 0
        # com o prefixo (37k) no slot 1 => prefill completo de 298 s nas MI50
        #: a ordem da prova (probe -> slot_sid -> indice de sessoes -> LRU) mora em `slot_affinity`, o mesmo
        # modulo do caminho de primeiro plano (contention.slot_hint). Antes, esta copia exigia
        # `reuse >= low_session_min_tokens` e, com o prefixo abaixo disso, descartava o probe E o slot_sid: o LRU
        # alternava 0,1,0,1,0 e cada turno refazia o prefill inteiro ().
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
            return slot
        t = time.monotonic()
        try:
            try:
                ok = await sess.restore_into(st, e, slot)
            except Exception as ex:   # noqa: BLE001
                if self.tiers and self.tiers.busy(e['file']):
                    raise DirtySnapshotUnavailable('restore outcome unknown; no prefill over its writer') from ex
                log.info("sessao: restore falhou em %s (%s)", st.cfg.name, type(ex).__name__)
                ok = False
            trace.update(restored=e["tokens"] if ok else 0, restore_s=round(time.monotonic() - t, 2))
            # Hold the pin through any source restore that consumes this snapshot.
            await self._low_handoff(st, info, body, slot, e if ok else None, trace)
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
                await self.sessions.restore_into(src, e, src_slot)   # falhou => a origem prefilla tudo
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

: `wait` e o teto de espera pelo writer/save pendente (default `dirty_wait_s`; 0 = antigo). Um save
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
                    #(c): engine/epoch provou reinicio -> o KV residente ja foi perdido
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
                # decision: client priority never authorizes discarding dirty KV.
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

    # ----: backpressure de KV sujo + saida do fence por epoch --------------------------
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
        """: espera (ate `dirty_wait_s`) um slot sair de `slot_busy` em vez de 503 imediato."""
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
        except Exception:      # noqa: BLE001 - sem prova: fail-closed ()
            return None
        epoch = cap.get("engine_epoch") if isinstance(cap, dict) else None
        if isinstance(epoch, str) and epoch:
            st.engine_epoch = epoch
            return epoch
        return None

    async def _release_lost_dirty(self, st: BackendState) -> bool:
        """(c): fence de KV sujo com prova de reinicio da engine: o KV residente morreu com o processo.

        Registra a perda (WARNING com sid/slot/tokens; o snapshot anterior em disco nao e' tocado, serve de
        restore) e devolve o backend ao roteamento. Com a MESMA epoch (engine viva) o dirty nunca e' liberado:
 a decisao continua valendo. Qualification: uma epoch por modelo; todas as epochs conhecidas dos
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
        """(a): backend fora do roteamento SO por KV sujo nao vira 503 imediato. Espera o writer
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
        """: ancora `pattern` (e repara o que o conversor do llama.cpp recusa) ANTES de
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

    def _note_affinity(self, info: RequestInfo, st: BackendState) -> None:
        if not info.reuse:
            return
        best = max(info.reuse.values())
        mine = info.reuse.get(st.cfg.name, 0)
        outcome = "cold" if best <= 0 else ("owner" if mine >= best else "skipped")
        self.metrics.affinity_route(outcome, st.cfg.name, mine)

    @staticmethod
    def _with_slot(raw: bytes, body: dict, info: RequestInfo, st: BackendState) -> bytes:
        """Injeta id_slot do slot de maior afinidade (so backend exp24, reuse>0, cliente nao fixou)."""
        slot = info.slot.get(st.cfg.name)
        if slot is None or info.reuse.get(st.cfg.name, 0) <= 0 or "id_slot" in body:
            return raw
        return json.dumps({**body, "id_slot": slot}, ensure_ascii=False).encode()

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
        out_h = {k: v for k, v in up.headers.items() if k.lower() not in DROP_RESP}
        out_h["X-Pool-Backend"] = st.cfg.name
        out_h["X-Pool-Reason"] = reason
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


