"""Adaptador do KV em tiers dentro do `app.py` — a **interface** do plugin (F-274).

O dono decidiu isolar o D2 como plugin (30/11). Este modulo e' o adaptador do nucleo: e' ele
que o `App` conhece, e ele so' fala com `pool_proxy.kvtier_api` — nunca com `kvtiers`,
`kvtier_ledger` ou `kvtier_worker`. Com `settings.kv_tiers_enabled: false` nada do plugin e'
importado (o teste `tests/test_t2518_plugin_isolation.py` cobra isso estaticamente e por
`sys.modules`).

* `TiersMixin.init_tiers()` — estado do D2 no construtor (`tiers`, `tier_worker`,
  `tier_backends`, `_tier_lock`, `_tier_retry_task`, `_tier_retried_at`,
  `kv_tiers_blocker`), num lugar so';
* `_start_tiers` (handshake/ativacao por backend, retry unico), `_reconcile_tiers`
  (reconciliacao periodica), `_tier_clients`/`_tier_handshake`/`_tier_handshake_probe`/
  `_adopt_tier_backend`/`_finish_tier_activation`, `_tier_pending`,
  `_schedule_tier_retry`/`_tier_retry`, `tiers_for`.

Nenhuma linha de politica mudou: os passos do boot continuam chamando `_start_tiers` e
`_reconcile_tiers` pelo mesmo nome. A montagem do store/adapter/worker saiu daqui para
`kvtier_plugin.build` (o mapa `Settings -> construtor` e' detalhe do plugin).
Logger `pool_proxy` (literal), preservado.
"""
from __future__ import annotations

import asyncio
import logging
import os
import time

from . import kvtier_api as api

log = logging.getLogger("pool_proxy")


class TiersMixin:

    def init_tiers(self) -> None:
        """Estado do D2 no construtor do `App` (as linhas do `__init__` historico).

        F-274: este e' o ponto unico de extensao do KV em tiers dentro do `app.py`, e o
        unico que fala com `kvtier_api`. Nada aqui importa o plugin.
        """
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

    async def close_tiers(self) -> None:
        """Desligamento do D2: retry pendente, worker, auditoria e pre-busca.

        F-298: eram as ultimas linhas de `App._stop` que conheciam o store. Mesma ordem e
        mesmos `await` de antes (`to_thread` para auditoria/prefetch, que sao daemon).
        """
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

    async def abort_tiers(self) -> None:
        """Boot abortado: fecha o worker do D2 (era inline no `_start_phases`)."""
        if self.tier_worker:
            await self.tier_worker.close()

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
            raise api.Refused('no loaded engine contract')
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
        s = self.cfg.settings
        clients = await self._tier_clients(st)
        for client, request in clients:
            capability = await client._get_capability(request)
            if self.tiers is not None:
                self.tiers.require_contract(capability)  # raizes reais do store ja criado
            else:
                api.contract_bound(capability, s.kv_tiers_hot, s.kv_tiers_cold)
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

    def _isolated_tier_identities(self) -> set[tuple[str, str, str]]:
        """Authenticated (engine_id, owner, endpoint) tuples for slotops-fenced backends."""
        identities: set[tuple[str, str, str]] = set()
        swap35 = getattr(self, 'swap35', None)
        swap_cfg = getattr(swap35, 's', None) if swap35 is not None else None
        for st in self.pool.states.values():
            if not getattr(st, 'slotops_fenced', False):
                continue
            url = (getattr(st.cfg, 'url', '') or '').rstrip('/')
            if getattr(st.cfg, 'router', False):
                owners = getattr(st.cfg, 'model_engine_owners', {}) or {}
                for model, engine_id in (getattr(st.cfg, 'model_engine_ids', {}) or {}).items():
                    owner = owners.get(model, '')
                    if engine_id and owner and url:
                        identities.add((engine_id, owner, url))
            else:
                engine_id = getattr(st.cfg, 'engine_id', '') or ''
                owner = getattr(st.cfg, 'engine_owner', '') or f'backend:{st.cfg.name}'
                if engine_id and owner and url:
                    identities.add((engine_id, owner, url))
            if swap_cfg is not None and getattr(swap_cfg, 'source', None) == st.cfg.name:
                eid = getattr(swap_cfg, 'engine_id', '') or ''
                eowner = getattr(swap_cfg, 'engine_owner', '') or ''
                eurl = (getattr(swap_cfg, 'ctl_url', '') or '').rstrip('/')
                if eid and eowner and eurl:
                    identities.add((eid, eowner, eurl))
        return identities

    async def _finish_tier_activation(self) -> bool:
        """Fecha a ativacao D2 (ledger/readiness/worker). False = o pool ainda nao pode servir."""
        if self.tiers is None:
            return True
        if getattr(self, 'swap35', None) is not None:
            await self.swap35.reconcile()  # publish/ACK prefill35 before closing an orphan window
        issues = await asyncio.to_thread(self.tiers.store.recover)
        await asyncio.to_thread(self.tiers.collect)
        isolated = self._isolated_tier_identities()
        unisolated_issues = await asyncio.to_thread(
            self.tiers.filter_unisolated_issues, issues, isolated_identities=isolated
        )
        ready, _stats = await asyncio.to_thread(
            self.tiers.readiness, isolated_identities=isolated
        )
        if unisolated_issues or not ready:
            self.kv_tiers_blocker = 'tier_reconcile_required'
            return False
        if self.tier_worker.task is None:
            self.tier_worker.start()
        self.tier_worker.request()
        return True

    async def _start_tiers(self):
        from pathlib import Path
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
                raise api.Refused('cold bind missing')
            # F-274: o mapa `Settings -> TierStore/LedgerTierAdapter/TierWorker` mora no
            # plugin (`kvtier_plugin.build`); aqui so' se pede a caixa pronta.
            box = await asyncio.to_thread(api.build_tiers, s,
                                          privacy=getattr(self, 'kv_privacy', None))
            store, adapter, worker = box.store, box.adapter, box.worker
            if s.kv_tiers_require_mounts:
                fs = os.statvfs(store.hot)
                if fs.f_bavail * fs.f_frsize < s.kv_tiers_hot_bytes + 2 * 1024**3:
                    raise Refused('physical hot free space below hot limit plus 2 GiB')
            self.tiers = adapter
            self.tier_worker = worker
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
