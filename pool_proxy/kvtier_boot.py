"""Ponto unico de extensao do KV em tiers dentro do `app.py` (F-298, pre-onda 4).

O dono decidiu isolar o D2 como plugin na proxima onda. Nesta, tudo o que o `App` faz com
tiers saiu de `app.py` e mora **so' aqui**, com o mesmo comportamento:

* `TiersMixin.init_tiers()` — estado do D2 no construtor (`tiers`, `tier_worker`,
  `tier_backends`, `_tier_lock`, `_tier_retry_task`, `_tier_retried_at`,
  `kv_tiers_blocker`), num lugar so';
* `_start_tiers` (handshake/ativacao por backend, retry unico), `_reconcile_tiers`
  (reconciliacao periodica), `_tier_clients`/`_tier_handshake`/`_tier_handshake_probe`/
  `_adopt_tier_backend`/`_finish_tier_activation`, `_tier_pending`,
  `_schedule_tier_retry`/`_tier_retry`, `tiers_for`.

Nenhuma linha de politica mudou: os passos do boot continuam chamando `_start_tiers` e
`_reconcile_tiers` pelo mesmo nome. Quando o plugin chegar, este mixin vira o adaptador —
o resto do `app.py` nao conhece `kvtiers`/`kvtier_worker`/`kvtier_ledger` diretamente.
Logger `pool_proxy` (literal), preservado.
"""
from __future__ import annotations

import asyncio
import logging
import os
import time

log = logging.getLogger("pool_proxy")


class TiersMixin:

    def init_tiers(self) -> None:
        """Estado do D2 no construtor do `App` (as linhas do `__init__` historico).

        F-298: este e' o ponto unico de extensao do KV em tiers dentro do `app.py`. A onda
        do plugin troca este mixin pelo adaptador; nada mais no `App` conhece o store.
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
