"""Cold text prefill -> slot save -> transport -> restore -> original OAI chat.

The pair is reserved before any await, only while idle. All traffic to the engines
must go through this proxy; /slots cannot provide an atomic external reservation.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
from pathlib import Path
import time
import uuid

from .engine import MODELS, PROPS, SLOTS, EngineFail, parse_slot_op, slot_op_path
from .kv import snapshot as snaps
from .modes import ModelUnavailable
from .slotops import SlotOperations, SlotOperationError, persisted_operation_identity, validate_terminal_envelope

log = logging.getLogger("pool_proxy.handoff")


def handoff_files_absent(settings, filename: str, tiers=None) -> bool:
    """Proof of absence for a handoff snapshot: True ONLY if every configured root (source/target) enumerates without
    error and neither `filename` nor any `filename.*` sidecar is present. Explicit os.scandir/os.lstat: Path.exists()
    and glob() swallow OSError and would turn an unreadable/missing root into a false "absent". A missing or
    unreadable root, EIO, EACCES, ENOTDIR... => False (not proven). Only FileNotFoundError on the main file lstat,
    under a root that enumerated fine, counts as legitimate absence."""
    if tiers:
        try:
            return tiers.missing(filename)
        except Exception:
            return False
    if not filename:
        return False
    prefix = snaps.sidecar_marker(filename)
    roots = [getattr(settings, "handoff_source_dir", None), getattr(settings, "handoff_target_dir", None)]
    checked = 0
    for directory in set(roots):
        if not isinstance(directory, (str, os.PathLike)) or not os.fspath(directory):
            return False                                 # None/empty/invalid configured root: absence not proven
        checked += 1
        try:
            with os.scandir(directory) as it:           # root missing/unreadable/EIO -> OSError -> not proven
                for entry in it:
                    if entry.name == filename or entry.name.startswith(prefix):
                        return False
        except OSError:
            return False
        try:
            os.lstat(os.path.join(directory, filename))
            return False                                 # the main file exists (appeared after enumeration)
        except FileNotFoundError:
            pass                                         # legitimate absence under a root that enumerated fine
        except OSError:
            return False
    return checked > 0                                   # zero roots verified is not proof of absence


class HandoffError(Exception):
    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


def _engine_error(exc: "EngineFail") -> HandoffError:
    """`EngineFail` (cliente unico) -> `HandoffError` com as MENSAGENS de antes.

    Status HTTP fora de 2xx continua sendo `HTTP <n>`; falha de transporte vira o rotulo
    classificado (`timeout`, `ClientConnectorError`, ...) — nunca corpo/caminho/prompt.
    """
    if exc.failure.kind == "status":
        return HandoffError(f"HTTP {exc.status}", exc.status)
    return HandoffError(exc.failure.as_reason(), exc.status)


class HandoffLayoutMismatch(HandoffError):
    """F-055/t2405: as duas pontas nao tem o MESMO layout de estado identificado.

    A restore falharia no engine (o `mismatched layer count` da t2391) -- ou, no sentido
    espelhado (t2597), o endpoint legado limparia o slot antes de recusar. O handoff e recusado
    ANTES do save/restore e o pedido segue em cold prefill declarado com o motivo exato
    (`state_layout_mismatch` / `state_layout_unknown`) em `X-Pool-Reason`.
    """

    reason = "state_layout_mismatch"

    def __init__(self, message: str = "state_layout_mismatch") -> None:
        super().__init__(message)
        self.reason = message or type(self).reason


class HandoffVersionMismatch(HandoffError):
    """t2415: as duas pontas anunciam versoes nativas de container de estado diferentes.

    Mesmo papel do `HandoffLayoutMismatch`, um passo antes: o loader do engine compara a
    `<u32>` de versao do cabecalho e recusa o blob (`state version mismatch (blob 4 !=
    engine 5)`). O motivo viaja em `X-Pool-Reason` como
    `state_version_mismatch(blob=4,engine=5)`.
    """

    reason = "state_version_mismatch"


class ColdHandoff:
    def __init__(self, app):
        self.app = app
        self.s = app.cfg.settings
        self.hashes = {}
        self.hash_tasks = {}
        self.hash_warmer = None
        self.slot_operations = {}
        self._quarantined_holds = {}
        self.quarantine_reconciler = None

    @staticmethod
    def hash_key(path):
        p = Path(path).absolute()  # Preserve /proc/<pid>/root namespace magic links.
        stat = p.stat()
        return (str(p), stat.st_size, stat.st_mtime_ns)

    def ready_digest(self, path):
        """Only inspect metadata/cache here; never await a file read in a request."""
        key = self.hash_key(path)
        for old in list(self.hashes):
            if old[0] == key[0] and old != key:
                del self.hashes[old]
        if key not in self.hashes and key[0] not in self.hash_tasks:
            self.hash_tasks[key[0]] = asyncio.create_task(self._hash_file(key))
        return self.hashes.get(key)

    async def _hash_file(self, key):
        try:
            value = await asyncio.to_thread(self.digest, key[0])
            if self.hash_key(key[0]) == key:
                self.hashes[key] = value
        except (OSError, HandoffError):
            log.warning("handoff GGUF hash unavailable")
        finally:
            self.hash_tasks.pop(key[0], None)

    def client_for_st(self, st):
        if getattr(st.cfg, "router", False):
            manager = self.app.modes.get(st.cfg.name)
            active = manager.modes.get(manager.mode, ()) if manager else ()
            model = active[0] if len(active) == 1 else self.model_of(st)
            if manager and model:
                return manager.ctl.slot_operations_for(model)
        return self.operations_for(st)

    def start(self):
        if self.s.handoff_enabled:
            self.hash_warmer = asyncio.create_task(self._warm_hashes())
        self.quarantine_reconciler = asyncio.create_task(self._reconcile_quarantined_loop())

    async def _warm_hashes(self):
        while True:
            for name in (self.s.handoff_source, self.s.handoff_target):
                try:
                    self.ready_digest(self.app.pool.states[name].cfg.handoff_gguf_path)
                except OSError:
                    log.warning("handoff GGUF metadata unavailable")
            await asyncio.sleep(1)

    async def _reconcile_quarantined_loop(self):
        while True:
            try:
                for hold_key in list(self._quarantined_holds):
                    await self.resolve_quarantined(hold_key)
            except asyncio.CancelledError:
                break
            except Exception as e:
                log.warning("error in quarantine reconciliation: %s", e)
            await asyncio.sleep(0.5)

    async def stop(self):
        if self.quarantine_reconciler:
            self.quarantine_reconciler.cancel()
            await asyncio.gather(self.quarantine_reconciler, return_exceptions=True)
        if self.hash_warmer:
            self.hash_warmer.cancel()
            await asyncio.gather(self.hash_warmer, return_exceptions=True)
        # to_thread cannot cancel an active read. Drain it before closing the app.
        await asyncio.gather(*list(self.hash_tasks.values()), return_exceptions=True)
        await asyncio.gather(*(asyncio.shield(q['registration']) for q in self._quarantined_holds.values()
                               if q.get('registration')), return_exceptions=True)
        # Stop without verified terminal confirmation or process fence must NEVER clear holds.
        # Only explicitly reconciled operations (or epoch fence) release resources.
        for hold_key, q in list(self._quarantined_holds.items()):
            client = q.get("client")
            op_id = q.get("op_id")
            filename = q.get("filename")
            if client:
                try:
                    with client._db() as db:
                        if op_id:
                            row = db.execute("SELECT state FROM operations WHERE op_id=?", (op_id,)).fetchone()
                        elif filename:
                            row = db.execute("SELECT state FROM operations WHERE filename=?", (filename,)).fetchone()
                        else:
                            row = None
                    if row and row["state"] in ("pending", "running", "ack_pending"):
                        continue
                except Exception:
                    continue

    def operations_for(self, st):
        client = self.slot_operations.get(st.cfg.name)
        if client is None:
            root = Path(st.cfg.slotops_ledger_dir)
            db = root / (".pool-slot-operations-" + hashlib.sha256(st.cfg.name.encode()).hexdigest()[:16] + ".sqlite3")
            client = self.slot_operations[st.cfg.name] = SlotOperations(
                db, "backend:" + st.cfg.name, timeout_s=self.s.handoff_timeout_s,
                engine_id=st.cfg.engine_id, engine_owner=st.cfg.engine_owner,
                endpoint=st.cfg.url, model=st.cfg.handoff_model or "")
        client.tier_adapter = (self.app.tiers_for(st.cfg.name) if hasattr(self.app, 'tiers_for')
                               else getattr(self.app, 'tiers', None))
        return client

    def _fence_slotops_backend(self, st, exc: SlotOperationError, *, model: str | None = None,
                               manager=None) -> None:
        """Isolate a single backend with unresolved same-epoch 404 slotop without clearing its ledger."""
        st.slotops_fenced = True
        st.slotops_fence_reason = str(exc)
        if hasattr(st, "sync_operation_blocked"):
            st.sync_operation_blocked()
        else:
            st.operation_blocked = True
        self.app.pool.mark_failure(st, hard=True, reason="slotops_same_epoch_404")
        if manager is not None:
            manager.broken = True
            if hasattr(manager, "_set_gauge"):
                manager._set_gauge()
        log.error(
            "slotops: backend %s%s isolado por operacao pending same-epoch 404 (ledger e fencing preservados): %s",
            st.cfg.name, f" model={model}" if model else "", exc)

    def _clear_slotops_fence(self, st) -> None:
        if not getattr(st, "slotops_fenced", False):
            return
        st.slotops_fenced = False
        st.slotops_fence_reason = None
        if hasattr(st, "sync_operation_blocked"):
            st.sync_operation_blocked()
        else:
            st.operation_blocked = bool(getattr(st, "handoff_busy", False) or getattr(st, "dirty_fenced", False))

    async def reconcile_backend(self, st, *, timeout_s: float | None = None,
                                clear_fence: bool = True) -> bool:
        """Reconcile persisted slot operations for a single backend.

        Returns True when clear, False when isolated by same-epoch 404.
        """
        if st.cfg.router:
            manager = self.app.modes.get(st.cfg.name)
            if manager is None:
                return True
            models = sorted({value[0] for value in st.cfg.modes.values()}
                            | manager.ctl.pending_operation_models())
            for model in models:
                request = manager.ctl.slotop_request(model)
                client = manager.ctl.slot_operations_for(model)
                try:
                    await client.reconcile_startup(
                        request, self.cleanup,
                        publish=lambda metadata, result, backend=st: self.recover_published_operation(
                            backend, metadata, result),
                        timeout_s=timeout_s)
                except SlotOperationError as exc:
                    if not getattr(exc, "same_epoch_unknown", False):
                        raise
                    self._fence_slotops_backend(st, exc, model=model, manager=manager)
                    return False
            if clear_fence:
                self._clear_slotops_fence(st)
            return True
        request = lambda method, path, body, backend=st: self._raw_req(backend, method, path, body)
        client = self.operations_for(st)
        try:
            await client.reconcile_startup(
                request, self.cleanup,
                publish=lambda metadata, result, backend=st: self.recover_published_operation(
                    backend, metadata, result),
                timeout_s=timeout_s)
        except SlotOperationError as exc:
            if not getattr(exc, "same_epoch_unknown", False):
                raise
            self._fence_slotops_backend(st, exc)
            return False
        if clear_fence:
            self._clear_slotops_fence(st)
        return True

    async def reconcile_startup(self):
        """Reconcile all backends at startup; same-epoch 404 isolates only the affected backend."""
        for st in self.app.pool.states.values():
            await self.reconcile_backend(st)

    @staticmethod
    def model_of(st):
        """Modelo canonico do router que recebe o handoff, ou None em engine direta."""
        return st.cfg.handoff_model if st.cfg.router else None

    # ---------------------------------------------------------------- t1784/P2
    def tier_handoff_ready(self, source, target):
        """(a) O handoff 27B pode usar o tier nas DUAS pernas?

        A flag ``kv_tiers_handoff`` (default off) so vale quando a origem E o destino
        estao no D2 (contrato ``snapshot_namespace_v1`` verificado no handshake). Com
        so um lado no tier o save cairia num caminho e o restore no outro, que e
        exatamente o estado misto que a t1780 mediu como 'restore sem pin/commit'.
        """
        if not getattr(self.s, 'kv_tiers_handoff', False):
            return False
        if not hasattr(self.app, 'tiers_for'):
            return False
        return self.app.tiers_for(source.cfg.name) is not None \
            and self.app.tiers_for(target.cfg.name) is not None

    async def _tier_handoff_prepare(self, target, filename, written):
        """Confere o head do tier no fim do save e agenda a pre-busca do trio.

        Fail-closed: sem head (ou tamanho divergente) o handoff NAO cai no caminho flat
        por dentro do tier - levanta ``HandoffError`` e o pedido segue pelo roteamento
        normal, com o head aposentado pelo ``cleanup_async`` do ``finally``.
        """
        tiers = self.app.tiers_for(target.cfg.name) or getattr(self.app, 'tiers', None)
        if tiers is None:
            raise HandoffError('tier handoff without a tier adapter')
        try:
            item = await asyncio.to_thread(tiers.lookup, filename)
        except Exception as exc:
            raise HandoffError(f'tier handoff head unresolved ({type(exc).__name__})') from exc
        if item is None or item['main_size'] != written:
            raise HandoffError('tier handoff save did not publish a matching head')
        job = None
        if getattr(tiers, 'prefetch_enabled', False):
            job = await asyncio.to_thread(tiers.prefetch, filename)
        return item, job

    async def _tier_handoff_wait(self, target, job):
        """Espera LIMITADA da pre-busca antes do restore (``kv_tiers_prefetch_wait_s``)."""
        if job is None:
            return False
        wait_s = float(getattr(self.s, 'kv_tiers_prefetch_wait_s', 0.0) or 0.0)
        if wait_s <= 0:
            return job.done.is_set()
        tiers = self.app.tiers_for(target.cfg.name) or getattr(self.app, 'tiers', None)
        if tiers is None:
            return False
        try:
            return bool(await asyncio.to_thread(tiers.store.wait_prefetch, job, wait_s))
        except Exception:
            return False

    async def _tier_handoff_release(self, target, job):
        """Libera a copia tmpfs da pre-busca SO depois da aplicacao no slot.

        Se o job ainda estiver lendo, o fetcher libera quando terminar (``release_after``
        resolve a corrida sob o lock dele): nunca se apaga um arquivo em escrita.
        """
        if job is None:
            return True
        tiers = self.app.tiers_for(target.cfg.name) or getattr(self.app, 'tiers', None)
        if tiers is None or getattr(tiers.store, 'prefetch', None) is None:
            return False
        try:
            return bool(await asyncio.to_thread(tiers.store.prefetch.release_after, job))
        except Exception:
            return False

    def recover_published_operation(self, st, metadata, result):
        if metadata.get("kind") == "session":
            self.app.sessions.recover_operation(metadata, result)
        elif metadata.get("kind") == "mode":
            manager = self.app.modes.get(st.cfg.name)
            if manager:
                manager.recover_operation(metadata, result)

    async def req(self, st, method, path, body=None, routed=True, *, publish=None, metadata=None, timeout=None, slot_model=None, tier_restore=False):
        """Em backend router o modelo vai no query (GET) ou no corpo (POST) e autoload=false: nunca
        carregar por acidente. `routed=False` e para a gerencia do proprio router (GET /models).
        `timeout` sobrepoe handoff_timeout_s por chamada (o prefill da origem usa o orcamento de
        Settings.handoff_prefill_budget_s; a operacao de slot no router mantem o timeout do ledger).
        `tier_restore=True` (t1784) forca a perna de restore pelo TIER (``execute_tier``):
        resolve+pin+verify+commit, sem cair no caminho flat legado por ``owns()``."""
        parsed = parse_slot_op(path)
        if method == "POST" and parsed:
            action, slot_id = parsed
            privacy = getattr(self.app, 'kv_privacy', None)
            is_priv = bool(privacy and privacy.slot(st.cfg.name, slot_id))
            if action == 'save' and is_priv:
                raise HandoffError('x-no-kv-persist: resident slot cannot be snapshotted')
            if action in ('restore', 'erase'):
                await self.app._flush_dirty(st, [slot_id])
            filename = (body or {}).get("filename", "")
            if action != "erase" and (not isinstance(filename, str) or not filename):
                raise HandoffError("snapshot filename missing")
            model = slot_model or self.model_of(st)
            manager = self.app.modes.get(st.cfg.name)
            if manager is not None and model:
                if slot_model and slot_model not in manager.modes.get(manager.mode, ()):
                    raise HandoffError('slot model is not in the leased active mode')
                client = manager.ctl.slot_operations_for(model)
                operation_request = manager.ctl.slotop_request(model)
            else:
                client = self.operations_for(st)

                async def operation_request(op_method, op_path, op_body):
                    return await self._raw_req(st, op_method, op_path, op_body, routed=routed,
                                               slot_model=slot_model)
            meta = dict(metadata or {})
            if is_priv:
                meta['is_private'] = True
            if 'backend' not in meta:
                meta['backend'] = st.cfg.name
            if 'slot' not in meta:
                meta['slot'] = slot_id
            try:
                payload = {k: v for k, v in (body or {}).items() if k != "filename"}
                if tier_restore and action == 'restore':
                    if client.tier_adapter is None:
                        raise HandoffError('tier restore requested without a tier adapter')
                    res = await client.execute_tier(operation_request, action, slot_id,
                                                    filename, payload, publish=publish, metadata=meta)
                else:
                    res = await client.execute(operation_request, action, slot_id, filename,
                                               payload, publish=publish, metadata=meta)
                if action == "erase":
                    if privacy:
                        privacy.unmark_slot(st.cfg.name, slot_id, np=getattr(st.cfg, 'np', None))
                    if hasattr(st, 'slot_sid'):
                        st.slot_sid.pop(slot_id, None)
                    if hasattr(st, 'slot_tokens'):
                        st.slot_tokens.pop(slot_id, None)
                return res
            except Exception as exc:
                raise HandoffError(f"terminal slot operation failed closed: {exc}",
                                   getattr(exc, "status", None)) from exc
        return await self._raw_req(st, method, path, body, routed=routed, timeout=timeout,
                                   slot_model=slot_model)

    async def _raw_req(self, st, method, path, body=None, routed=True, timeout=None, slot_model=None):
        """O transporte e' do cliente unico (`pool_proxy/engine.py`, S19) — aqui so' a traducao.

        `slot_model` (t2098) sobrepoe o modelo canonico do backend: o router de unidade
        gerencia estado do produto ATIVO (`mi50-27b`/`mi50-35b`), nao so o `handoff_model`.
        Default None = comportamento anterior. A regra do router mode (modelo no query do
        GET, no corpo do POST, `autoload=false`) tambem saiu daqui: mora no cliente.
        """
        engine = self.app.engine
        model = self.model_of(st)
        if slot_model and model is not None:
            model = slot_model          # router: o produto/unidade ativa manda no query/corpo
        try:
            reply = await engine.request(
                engine.target(st), method, path, json_body=body, model=model, routed=routed,
                timeout=timeout or self.s.handoff_timeout_s)
        except EngineFail as exc:
            # Nunca vai corpo/caminho/prompt/credencial para o log: so' a classificacao.
            raise _engine_error(exc) from exc
        if not reply.ok:
            raise HandoffError(f"HTTP {reply.status}", status=reply.status)
        if reply.status == 204:
            return {}
        return reply.data

    def digest(self, path):
        key = self.hash_key(path)
        h = hashlib.sha256()
        with Path(key[0]).open("rb") as f:
            before = os.fstat(f.fileno())
            for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
                h.update(chunk)
            after = os.fstat(f.fileno())
        if (before.st_size, before.st_mtime_ns) != key[1:] or (
                after.st_size, after.st_mtime_ns) != key[1:] or self.hash_key(path) != key:
            raise HandoffError("GGUF changed while hashing")
        return h.hexdigest()

    async def tokens(self, st, body):
        body = {k: v for k, v in body.items() if k != "model"} if self.model_of(st) else body
        engine, target, model = self.app.engine, self.app.engine.target(st), self.model_of(st)
        try:
            templated = await engine.apply_template(target, body, timeout=self.s.handoff_timeout_s,
                                                    model=model)
        except EngineFail as exc:
            raise _engine_error(exc) from exc
        prompt = templated.get("prompt")
        if not isinstance(prompt, str):
            raise HandoffError("non-text template")
        try:
            result = await engine.tokenize(target, {
                "content": prompt, "add_special": True, "parse_special": True},
                timeout=self.s.handoff_timeout_s, model=model)
        except EngineFail as exc:
            raise _engine_error(exc) from exc
        tokens = result.get("tokens")
        if not isinstance(tokens, list) or not tokens or any(type(t) is not int for t in tokens):
            raise HandoffError("invalid tokens")
        return tokens

    @staticmethod
    def _check_version(source_state, target_state) -> None:
        """t2415: recusa o par ANTES do save/restore quando as versoes nativas diferem."""
        from .state_contract import check_version
        ok, why = check_version((source_state or {}).get('state_contract'),
                                (target_state or {}).get('state_contract'))
        if not ok:
            raise HandoffVersionMismatch(why)

    @staticmethod
    def _check_layout(source_state, target_state, *, require_descriptor=False) -> None:
        """F-055/t2405: recusa o par ANTES do save/restore quando os layouts de estado diferem.

        t2916: com `handoff_require_descriptor` (backend que declara o MESMO perfil especulativo
        nas duas pontas) a comparacao desce ao `state_layout_descriptor` — o identificador
        `ss-<hex>` so' existe quando as duas pontas publicam tag, e um par LEGACY x LEGACY passava
        pelo check antigo sem provar que o `draft-mtp`/`rs_seq` e o par de KV sao os mesmos.
        """
        from .state_contract import check_layout, compare_descriptor
        ok, why = check_layout((source_state or {}).get('state_contract'),
                               (target_state or {}).get('state_contract'))
        if not ok:
            raise HandoffLayoutMismatch(why)
        if require_descriptor:
            ok, why = compare_descriptor((source_state or {}).get('state_contract'),
                                         (target_state or {}).get('state_contract'), required=True)
            if not ok:
                raise HandoffLayoutMismatch(why)

    @staticmethod
    def _require_descriptor(source, target) -> bool:
        """t2916: um dos lados exigir o descritor obriga o par inteiro (fail-closed no par)."""
        return bool(getattr(getattr(source, "cfg", None), "handoff_require_descriptor", False)
                    or getattr(getattr(target, "cfg", None), "handoff_require_descriptor", False))

    async def state_contract(self, st, model=None):
        from .authdiag import env_key, observer as auth_observer, sent_key_of
        from .state_contract import discover
        model = model or self.model_of(st)
        if model:
            manager = self.app.modes[st.cfg.name]
            request = manager.ctl.slotop_request(model)
            client = manager.ctl.slot_operations_for(model)
            sent_key = sent_key_of(manager.ctl)
        else:
            request = lambda method, path, body: self._raw_req(st, method, path, body)
            client = self.operations_for(st)
            # engine direto: `_raw_req` manda a chave do ambiente desta ponta (`_auth(st)`)
            sent_key = env_key(getattr(st.cfg, "key_env", "") or "")
        # t2421 (F-092): o mesmo `observe` da t2420, agora no caminho do handoff — o 401 sai
        # do journal com backend, metodo+path, `sha256[:12]` da chave enviada e a epoch.
        observe = auth_observer(backend=st.cfg.name, key=sent_key,
                                engine_epoch=lambda: getattr(st, "engine_epoch", None))
        return await discover(request, client, observe=observe)

    async def contract(self, st):
        """Destino router: o preset do modelo carregado tem de declarar cada opcao de `handoff_preset`
        (K/V, kv-unified: o arquivo de slot carrega n_stream e os tipos de cache; divergir falha no restore).

        t2916: so' vale para ROUTER. Engine DIRETO nao publica `status.preset` (o `/models` do fork
        devolve so' `id`/`meta` — medido no `u-hip-35b` do rx-host e no `/props` das duas pontas do
        Qwen4): com esta checagem no caminho direto, todo handoff engine-direct que declara
        `handoff_preset` (o `amd-block-q4`, o `rtx3090-q4`) morria em `router model not loaded`
        antes de qualquer POST. Para engine direto a prova do preset e' a GEOMETRIA que o proprio
        processo publica em `/props.state_contract` — `state_layout`/`state_layout_descriptor` —
        comparada por `_check_layout` (com `handoff_require_descriptor`).
        """
        want = st.cfg.handoff_preset
        if not want:
            return
        if not st.cfg.router:
            return
        data = (await self.req(st, "GET", MODELS, routed=False)).get("data") or []
        entry = next((m for m in data if m.get("id") == self.model_of(st)), None)
        status = (entry or {}).get("status") or {}
        if status.get("value") not in ("loaded", "sleeping"):
            raise HandoffError("router model not loaded")
        preset = {}
        for line in str(status.get("preset", "")).splitlines():
            k, sep, v = line.partition("=")
            if sep:
                preset[k.strip()] = v.strip().lower()
        for k, v in want.items():
            if preset.get(k) != str(v).lower():
                raise HandoffError(f"router preset contract mismatch ({k})")

    async def slot(self, st):
        slots = await self.req(st, "GET", SLOTS)
        if not isinstance(slots, list) or len(slots) != st.cfg.np:
            raise HandoffError("slot capacity mismatch")
        idle = [s for s in slots if s.get("is_processing") is False and not s.get("has_media", False)
                and type(s.get("id")) is int and 0 <= s["id"] < st.cfg.np]
        if not idle:
            raise HandoffError("no idle text slot")
        privacy = getattr(self.app, 'kv_privacy', None)
        clean = [s for s in idle if not (privacy and privacy.slot(st.cfg.name, s["id"]))]
        candidates = clean if clean else idle
        return min(candidates, key=lambda s: s.get("n_cached_tokens", s.get("n_prompt_tokens", 0)))["id"]

    async def source_slot(self, st, requested=None):
        # Candidate t1409: the caller must own every source permit throughout
        # selection, prefill and save. handoff_busy excludes proxy admissions.
        if not st.handoff_busy or st.inflight != st.cfg.np or st.queued:
            raise HandoffError("source is not exclusively reserved")
        slots = await self.req(st, "GET", SLOTS)
        if (not isinstance(slots, list) or len(slots) != st.cfg.np
                or {s.get("id") for s in slots} != set(range(st.cfg.np))
                or any(s.get("is_processing") is not False or s.get("has_media", False)
                       for s in slots)):
            raise HandoffError("source slots not idle text slots")
        if requested is not None:
            if type(requested) is not int or requested not in range(st.cfg.np):
                raise HandoffError("invalid source slot")
            return requested
        # Reuse the slot that owns the resident KV instead of selecting the
        # empty slot and provoking an attention allocation failure + purge.
        def resident(s):
            kv = s.get("kv_capacity", {})
            n = kv.get("seq_cells") if kv.get("known") else None
            if type(n) is not int or n < 0:
                n = s.get("n_prompt_tokens", s.get("n_cached_tokens", 0))
            return n if type(n) is int and n >= 0 else 0
        privacy = getattr(self.app, 'kv_privacy', None)
        clean = [s for s in slots if not (privacy and privacy.slot(st.cfg.name, s["id"]))]
        candidates = clean if clean else slots
        return max(candidates, key=lambda s: (resident(s), -s["id"]))["id"]

    async def _source_leg(self, source, filename, prefix, src_slot, stages, timeout=None, before_save=None):
        """Prefill do prefixo (sem o ultimo token) na origem e save do slot; devolve o tamanho gravado.
        `timeout` e o orcamento do prefill (Settings.handoff_prefill_budget_s), nao handoff_timeout_s:
        a 130k tokens o prefill sozinho passa de handoff_timeout_s (t1393)."""
        t = time.monotonic()
        try:
            return await self._source_leg_run(source, filename, prefix, src_slot, timeout, before_save)
        finally:
            stages["prefill_save"] = time.monotonic() - t - stages.get('pair_wait', 0)

    async def _source_leg_run(self, source, filename, prefix, src_slot, timeout=None, before_save=None):
        await self.app._flush_dirty(source, [src_slot])
        privacy = getattr(self.app, 'kv_privacy', None)
        if privacy and privacy.slot(source.cfg.name, src_slot):
            await self.req(source, "POST", slot_op_path("erase", src_slot), {}, timeout=timeout)
        try:
            await self.app.engine.completion(
                self.app.engine.target(source),
                {"prompt": prefix, "n_predict": 0, "cache_prompt": True, "id_slot": src_slot},
                timeout=timeout, model=self.model_of(source))
        except EngineFail as exc:
            raise _engine_error(exc) from exc
        state = await before_save() if before_save is not None else None
        metadata = {'state_epoch': state['engine_epoch'], 'state_contract': state['state_contract']} if state else None
        saved = await self.req(source, "POST", slot_op_path("save", src_slot), {"filename": filename},
                               timeout=timeout, metadata=metadata)
        if saved.get("n_saved") != len(prefix) or saved.get("n_written", 0) <= 0:
            raise HandoffError("incomplete save")
        return saved["n_written"]

    async def quiesce(self, st, slot=None, timeout=None):
        """Depois de um preparo cancelado o /completion da origem pode continuar ocupando o slot por instantes.
        O caminho normal escolhe slot por LCP similarity: se o slot ainda estiver `is_processing`, o engine escolhe
        OUTRO slot e apaga o prefixo parcial que ja estava quente (foi o que aconteceu na rodada 3 de t1385: rodada
        normal refez 130k tokens frios). Espera, limitado, o slot sair de processing. True = livre. Nunca levanta."""
        budget = self.s.handoff_quiesce_s if timeout is None else timeout
        if budget <= 0:
            return False
        end = time.monotonic() + budget
        while True:
            try:
                slots = await self.req(st, "GET", SLOTS)
            except Exception:                          # noqa: BLE001 - melhor cair no caminho normal
                return False
            if isinstance(slots, list):
                busy = [s for s in slots if isinstance(s, dict) and s.get("is_processing")
                        and (slot is None or s.get("id") == slot)]
                if not busy:
                    return True
            if time.monotonic() >= end:
                return False
            await asyncio.sleep(0.2)

    async def _lease(self, acquire, box, stages, t0):
        box.append(await acquire())
        stages["lease"] = time.monotonic() - t0

    async def prepare(self, source, target, body, filename, acquire=None, box=None, stages=None, dst_slot=None,
                      src_slot=None, progress=None, tier_handoff=False):
        """`acquire` (destino router) devolve a lease do modelo do handoff e ela vai para `box`.
        Com `handoff_switch_overlap` a lease (e portanto a carga do modelo) corre DURANTE o prefill da origem:
        so as verificacoes que precisam do destino (props, contrato, tokenizador, slot, restore) esperam por ela.
        Sem sobreposicao a lease vem antes de qualquer chamada a origem."""
        stages = {} if stages is None else stages
        clock = time.monotonic
        overlap = acquire is not None and self.s.handoff_switch_overlap
        lease_task = None
        t = clock()
        if acquire is not None and not overlap:
            await self._lease(acquire, box, stages, t)
        elif overlap and not target.modes.can_acquire_for_handoff(self.model_of(target)):
            # politica nega: falhar antes de gastar o prefill da origem
            raise ModelUnavailable(f"{target.cfg.name}: politica nao permite trocar para {self.model_of(target)}")
        checked = (source,) if overlap else (source, target)
        for st in checked:
            props = await self.req(st, "GET", PROPS)
            if props.get("model_path") != st.cfg.handoff_model_path:
                raise HandoffError("loaded GGUF mismatch")
            await self.contract(st)
        from .state_contract import check_layout, select
        source_state = await self.state_contract(source)
        target_state = None if overlap else await self.state_contract(target)
        if target_state:
            self._check_version(source_state, target_state)
            self._check_layout(source_state, target_state,
                               require_descriptor=self._require_descriptor(source, target))
            if select(source_state['state_contract'], target_state['state_contract']) is None:
                raise HandoffError('incompatible state contracts; cold prefill')
        # These read-only mounts must be the files loaded at the /props paths.
        hashes = [self.ready_digest(st.cfg.handoff_gguf_path) for st in (source, target)]
        if any(h is None for h in hashes):
            raise HandoffError("GGUF hash not ready")
        if hashes[0] != hashes[1]:
            raise HandoffError("GGUF SHA256 mismatch")
        t1 = clock()
        tokens = await self.tokens(source, body)
        stages["tokens"] = clock() - t1
        if len(tokens) < max(2, self.s.handoff_min_tokens):
            raise HandoffError("below exact threshold")
        for st in (source, target):
            max_tokens = body.get("max_tokens") or body.get("max_completion_tokens") or self.s.default_max_tokens
            if st.cfg.ctx_max and len(tokens) + max_tokens > st.cfg.ctx_max:
                raise HandoffError("context capacity")
        if not overlap:
            if tokens != await self.tokens(target, body):
                raise HandoffError("template/tokenizer mismatch")
        fixed = dst_slot
        src_slot = await self.source_slot(source, src_slot)
        dst_slot = fixed if fixed is not None or overlap else await self.slot(target)
        # Orcamento do prefill: derivado do numero EXATO de tokens e da taxa medida do backend de origem.
        # handoff_timeout_s sozinho nao cobre 130k tokens (207 s a 629 t/s e 305 s a 423 t/s) — t1393.
        prefill_budget = self.s.handoff_prefill_budget_s(len(tokens), source.cfg.prefill_tps)
        if progress is not None:                 # diagnostico fora de `stages` (stages vira metrica por etapa)
            progress["src_slot"] = src_slot
            progress["prefill_budget"] = round(prefill_budget, 2)
        # Keep the final prompt token unevaluated. A restored recurrent state
        # cannot rewind one token just to recover logits for an identical prompt;
        # the target must append that token instead (TAG_PROMPT_LOGITS upstream).
        prefix = tokens[:-1]
        t2 = clock()
        async def pair_before_save():
            nonlocal target_state
            if overlap:
                wait_start = clock()
                await lease_task
                stages['pair_wait'] = clock() - wait_start
                target_state = await self.state_contract(target)
            self._check_version(source_state, target_state)
            self._check_layout(source_state, target_state,
                               require_descriptor=self._require_descriptor(source, target))
            if select(source_state['state_contract'], target_state['state_contract']) is None:
                raise HandoffError('incompatible state contracts; cold prefill')
            if await self.state_contract(source) != source_state:
                raise HandoffError('source epoch changed; cold prefill')
            return source_state
        if overlap:
            lease_task = asyncio.ensure_future(self._lease(acquire, box, stages, t2))
        leg = asyncio.ensure_future(self._source_leg(source, filename, prefix, src_slot, stages,
                                                   prefill_budget, before_save=pair_before_save))
        # Sem return_exceptions a primeira falha liberaria o chamador com a outra perna ainda rodando.
        # Se a lease falha, o prefill termina mesmo assim: a origem fica com o prefixo quente para o fallback.
        async with asyncio.timeout(prefill_budget):
            results = await asyncio.gather(leg, *([lease_task] if lease_task else []), return_exceptions=True)
        for r in results:
            if isinstance(r, BaseException):
                raise r
        written = results[0]
        tier_item = prefetch_job = None
        if tier_handoff:
            # t1784/P2(a): o head do TIER e a unica fonte de verdade da perna de restore;
            # sem ele o handoff falha fechado em vez de cair no caminho flat por engano.
            t_pre = clock()
            tier_item, prefetch_job = await self._tier_handoff_prepare(target, filename, written)
            stages["tier_resolve"] = clock() - t_pre
        if overlap:
            # tempo que o prefill NAO escondeu da troca (0 = troca totalmente sobreposta)
            # At centisecond resolution, sub-10ms event-loop scheduling noise reports as complete overlap.
            stages["lease_wait"] = round(max(0.0, stages["lease"] - stages["prefill_save"]), 2)
            props = await self.req(target, "GET", PROPS)
            if props.get("model_path") != target.cfg.handoff_model_path:
                raise HandoffError("loaded GGUF mismatch")
            await self.contract(target)
            if tokens != await self.tokens(target, body):
                raise HandoffError("template/tokenizer mismatch")
            dst_slot = fixed if fixed is not None else await self.slot(target)
        # Revalidate after prefill: a parent router may outlive a restarted child.
        if (await self.state_contract(source) != source_state
                or await self.state_contract(target) != target_state):
            raise HandoffError('state contract/epoch changed; cold prefill')
        t3 = clock()
        await self.transfer(filename, written)
        stages["transfer"] = clock() - t3
        t4 = clock()
        privacy = getattr(self.app, 'kv_privacy', None)
        if privacy and privacy.slot(target.cfg.name, dst_slot):
            await self.req(target, "POST", slot_op_path("erase", dst_slot), {})
        # t1784/P2(b): a pre-busca do trio correu enquanto o pedido esperava (lease,
        # props/contrato/tokenizer, transfer). Aqui so se da uma espera LIMITADA; o
        # restore continua pedindo o MESMO arquivo e aplicando no slot sem mudanca.
        await self._tier_handoff_wait(target, prefetch_job)
        restored = await self.req(target, "POST", slot_op_path("restore", dst_slot), {"filename": filename},
                                  tier_restore=tier_handoff,
                                  metadata={'state_epoch': target_state['engine_epoch']})
        await self._tier_handoff_release(target, prefetch_job)
        stages["restore"] = clock() - t4
        if restored.get("n_restored") != len(prefix):
            raise HandoffError("incomplete restore")
        return dst_slot, len(tokens)

    async def transfer(self, filename, size):
        tiers = getattr(self.app, 'tiers', None)
        if tiers and await asyncio.to_thread(tiers.owns, filename):
            # Both engines read the shared allowlisted tier namespace. No copy,
            # hardlink or duplicate reservation; resolve/pin again at restore.
            item = await asyncio.to_thread(tiers.lookup, filename)
            if item is None or item['main_size'] != size:
                raise HandoffError('tier snapshot size mismatch')
            return
        src, dst = Path(self.s.handoff_source_dir), Path(self.s.handoff_target_dir)
        main = src / filename
        if main.stat().st_size != size:
            raise HandoffError("save file size mismatch")
        files = snaps.family(src, filename)
        # Transfer all siblings: .dft (exp19), .ckpt (doc 23 section 7.1), future metadata.
        if self.s.handoff_transport == "copy":
            for p in files:
                out = dst / p.name
                if p.resolve() != out.resolve():
                    with p.open("rb") as source, out.open("xb") as target:
                        while chunk := source.read(1024 * 1024):
                            target.write(chunk)
                            await asyncio.sleep(0)
        elif not (dst / filename).exists() or not main.samefile(dst / filename):
            raise HandoffError("shared directories do not refer to the same file")

    def is_quarantined_file(self, filename: str) -> bool:
        tiers = getattr(self.app, 'tiers', None)
        if tiers and tiers.busy(filename):
            return True
        if not filename:
            return False
        sessions = getattr(self.app, "sessions", None)
        if sessions and hasattr(sessions, "_pending_filenames"):
            pending = sessions._pending_filenames()
            if "*" in pending or filename in pending:
                return True
        if any(h.get("filename") == filename for h in self._quarantined_holds.values()):
            return True
        for client in self.slot_operations.values():
            if client.is_quarantined_file(filename):
                return True
        modes = getattr(self.app, "modes", {})
        if isinstance(modes, dict):
            for mgr in modes.values():
                ctl = getattr(mgr, "ctl", None)
                if ctl and hasattr(ctl, "_slot_operations"):
                    for client in ctl._slot_operations.values():
                        if client.is_quarantined_file(filename):
                            return True
        return False

    def retain_quarantine(self, st, filename: str, held: list, box: list, client, op_id: str | None = None):
        permits = [s for s in held if s == st]
        for s in permits:
            held.remove(s)
        leases = list(box)
        box.clear()
        # A filename is a resource protected by one or more operations, not an
        # operation identity. Keep concurrent/retried operations independently
        # addressable even when they reference the same file.
        hold_key = f"{st.cfg.name}:{op_id or uuid.uuid4().hex}"
        row = None
        if client:
            try:
                with client._db() as db:
                    if op_id:
                        row = db.execute(
                            "SELECT * FROM operations WHERE op_id=?", (op_id,)
                        ).fetchone()
                    else:
                        rows = client.snapshot_operations(filename)
                        if len(rows) == 1:
                            row = rows[0]
            except Exception:
                row = None
        op_tuple = (persisted_operation_identity(
            row, owner=client.owner, engine_id=client.engine_id,
            engine_owner=client.engine_owner, endpoint=client.endpoint, model=client.model)
                    if row and client else None)
        hold_token = None
        if op_tuple and client and not client.tier_adapter:
            try:
                hold_token = client.register_caller_hold(op_tuple["op_id"], op_tuple)
            except Exception as exc:
                # Preserve resources in memory; an unregistered hold cannot be retired
                # from row absence or an ACK proof it does not own.
                log.warning("caller hold registration failed; resources remain quarantined: %s", exc)
        self._quarantined_holds[hold_key] = {
            "st": st,
            "permits": permits,
            "leases": leases,
            "client": client,
            "filename": filename,
            "op_id": op_tuple["op_id"] if op_tuple else op_id,
            "op_tuple": op_tuple,
            "hold_token": hold_token,
        }
        if op_tuple and client and client.tier_adapter:
            self._quarantined_holds[hold_key]['registration'] = asyncio.create_task(
                asyncio.to_thread(client.register_caller_hold, op_tuple['op_id'], op_tuple))
        self._refresh_backend_busy(st)

    def quarantined_operation_id(self, client, filename: str) -> str | None:
        """Resolve a unique filename to its complete persisted operation identity."""
        if client is None or not filename:
            return None
        try:
            rows = client.snapshot_operations(filename)
        except Exception:
            return None
        if len(rows) != 1:
            return None
        identity = persisted_operation_identity(
            rows[0], owner=client.owner, engine_id=client.engine_id,
            engine_owner=client.engine_owner, endpoint=client.endpoint, model=client.model)
        if identity is None:
            return None
        return identity["op_id"]

    def _refresh_backend_busy(self, st):
        """Keep the shared backend admission guard set while any operation owns a hold."""
        st.handoff_busy = any(q.get("st") is st for q in self._quarantined_holds.values())
        if hasattr(st, "sync_operation_blocked"):
            st.sync_operation_blocked()
        else:
            st.operation_blocked = bool(
                st.handoff_busy or getattr(st, 'dirty_fenced', False) or getattr(st, 'slotops_fenced', False)
            )

    async def resolve_quarantined(self, hold_key: str, request_fn=None):
        q = self._quarantined_holds.get(hold_key)
        if not q:
            return
        lock = q.setdefault('resolve_lock', asyncio.Lock())
        async with lock:
            await self._resolve_quarantined(hold_key, request_fn)

    async def _resolve_quarantined(self, hold_key: str, request_fn=None):
        q = self._quarantined_holds.get(hold_key)
        if not q:
            return
        st = q["st"]
        client = q["client"]
        if q.get('registration'):
            try:
                q['hold_token'] = await asyncio.shield(q['registration'])
            except Exception:
                return
        filename = q["filename"]
        target_op_id = q.get("op_id")
        expected = q.get("op_tuple")
        # Older or corrupt rows do not contain enough evidence to release a
        # resource. Missing identity is UNKNOWN, including during shutdown.
        required = ("op_id", "owner", "engine_id", "engine_epoch", "owner_seq", "action",
                    "filename", "endpoint", "model", "slot")
        if (not target_op_id or not isinstance(expected, dict)
                or any(k not in expected or expected[k] is None for k in required)
                or any(not isinstance(expected[k], str) or not expected[k] for k in
                       ("op_id", "owner", "engine_id", "engine_epoch", "action", "endpoint"))
                or not isinstance(expected["model"], str)
                or type(expected["owner_seq"]) is not int or expected["owner_seq"] < 1
                or type(expected["slot"]) is not int or expected["slot"] < 0
                or not isinstance(expected["filename"], str)):
            return
        if (expected["op_id"] != target_op_id or expected["engine_id"] != client.engine_id
                or expected["endpoint"] != client.endpoint or expected["model"] != client.model):
            return
        request = request_fn
        if request is None:
            if getattr(st.cfg, "router", False):
                manager = self.app.modes.get(st.cfg.name)
                model = client.model
                if manager and model:
                    request = manager.ctl.slotop_request(model)
            if request is None:
                request = lambda method, path, body: self._raw_req(st, method, path, body)
        try:
            cap = await client._get_capability(request)
        except Exception:
            return

        try:
            with client._db() as db:
                rows = db.execute("SELECT * FROM operations WHERE op_id=?", (target_op_id,)).fetchall()
        except Exception:
            # Ledger corrupt or unreadable: hold must remain active (fail-closed)
            return

        # A successful independent execute may ACK and remove its operation row
        # before this caller hold is reconciled. Only its persisted exact proof can
        # substitute for that row; absence alone remains UNKNOWN.
        if len(rows) == 0:
            proof = client.caller_ack_proof(target_op_id, expected, q.get("hold_token"))
            if (proof and proof.get("identity") == expected
                    and isinstance(proof.get("acked_at"), (int, float))
                    and cap.get("engine_id") == expected["engine_id"]
                    and cap.get("owner") == expected["owner"]
                    and validate_terminal_envelope(
                        proof.get("terminal"), op_id=expected["op_id"],
                        engine_id=expected["engine_id"], engine_epoch=expected["engine_epoch"],
                        owner=expected["owner"], owner_seq=expected["owner_seq"],
                        action=expected["action"], slot=expected["slot"],
                        filename=expected["filename"])):
                status = proof["terminal"]["status"]
                if client.tier_adapter:
                    await self._release_tier_quarantine(hold_key)
                else:
                    self._release_quarantined(hold_key, require_proof=True)
                if status != "completed":
                    self.cleanup(filename)
            return
        if len(rows) != 1:
            return
        row = rows[0]

        actual = persisted_operation_identity(
            row, owner=client.owner, engine_id=client.engine_id,
            engine_owner=client.engine_owner, endpoint=client.endpoint, model=client.model)
        if actual != expected or cap.get("engine_id") != expected["engine_id"] or cap.get("owner") != expected["owner"]:
            return

        if json.loads(row['metadata'] or '{}').get('_tier'):
            if row['epoch'] != cap['engine_epoch']:
                return  # a fence does not prove publication or authorize tier cleanup
            try:
                await client.reconcile_startup(request,
                    publish=lambda metadata, result: self.recover_published_operation(st, metadata, result),
                    timeout_s=min(1.0, client.timeout_s))
            except Exception:
                return
            if client.caller_ack_proof(target_op_id, expected, q.get('hold_token')):
                await self._release_tier_quarantine(hold_key)
            return

        # Verifiable process fence stale cleanup: if engine epoch bumped, stale process died
        if row["epoch"] != cap["engine_epoch"]:
            with client._db() as db:
                db.execute("UPDATE operations SET state='stale_epoch' WHERE op_id=?", (row["op_id"],))
            self._release_quarantined(hold_key)
            self.cleanup(filename)
            return

        try:
            resp = await request("GET", f"/slot-operations/{row['op_id']}", None)
        except Exception:
            return

        slot_val = expected["slot"]
        if validate_terminal_envelope(
            resp,
            op_id=row["op_id"],
            engine_id=client.engine_id,
            engine_epoch=row["epoch"],
            owner=expected["owner"],
            owner_seq=row["seq"],
            action=row["action"],
            slot=slot_val,
            filename=filename,
        ):
            with client._db() as db:
                db.execute("UPDATE operations SET state=?, result=? WHERE op_id=?",
                           (resp["status"], json.dumps(resp), row["op_id"]))
            try:
                await client._ack(request, row["op_id"], row["seq"], row["epoch"], expected["owner"])
            except Exception:
                # A terminal read alone does not retire caller-owned resources.
                # Keep the row, writer quarantine, permits, and leases for retry.
                return
            if resp["status"] != "completed":
                self._release_quarantined(hold_key, require_proof=True)
            else:
                self._release_quarantined(hold_key, require_proof=True)

    async def _release_tier_quarantine(self, hold_key):
        q = self._quarantined_holds.get(hold_key)
        if not q:
            return
        client, token = q['client'], q.get('hold_token')
        last = await asyncio.to_thread(client.retire_caller_hold,
            q['op_id'], q['op_tuple'], token, require_proof=True)
        await asyncio.to_thread(client.tier_adapter.release_hold, token)
        q['retired_reference'] = last
        self._release_quarantined(hold_key, require_proof=True)
        if snaps.is_handoff_name(q.get('filename', ''), legacy=True):
            await self.cleanup_async(q['filename'])
        self.app.sessions._retry_retired()

    def _release_quarantined(self, hold_key: str, *, require_proof: bool = False):
        q = self._quarantined_holds.get(hold_key)
        if not q:
            return
        client = q.get("client")
        last_reference = False
        if 'retired_reference' in q:
            last_reference = q['retired_reference']
        elif client and q.get("op_tuple"):
            token = q.get("hold_token")
            if not token:
                raise SlotOperationError("caller hold has no registered resource reference")
            # This transaction must succeed before caller resources are released.
            # Errors propagate so reconciliation retries with the hold still intact.
            last_reference = client.retire_caller_hold(
                q["op_tuple"]["op_id"], q["op_tuple"], token,
                require_proof=require_proof)
            if client.tier_adapter:
                client.tier_adapter.release_hold(token)
        q = self._quarantined_holds.pop(hold_key, None)
        if not q:
            return
        st = q["st"]
        identity = q.get('op_tuple') or {}
        slot = identity.get('slot')
        if slot is not None and not any(other.get('st') is st and
                (other.get('op_tuple') or {}).get('slot') == slot for other in self._quarantined_holds.values()):
            st.slot_busy.discard(slot)
        for lease in q.get("leases", []):
            try:
                lease.release()
            except Exception:
                pass
        for permit in q.get("permits", []):
            try:
                st.inflight -= 1
                st.sem.release()
            except Exception:
                pass
        # A backend may have several independently identified holds. Releasing
        # one operation must not open admission while another still owns permits.
        self._refresh_backend_busy(st)
        if last_reference:
            self.cleanup_retired_handoff(q.get("filename", ""))

    def cleanup_retired_handoff(self, filename: str) -> bool:
        """Delete only an abandoned transient handoff after durable last-ref retirement.
        Returns the verified result of cleanup(); False for every no-op/skip (callers historically ignore it)."""
        if not snaps.is_handoff_name(filename or ""):
            return False
        sessions = getattr(self.app, "sessions", None)
        if not sessions or not hasattr(sessions, "_pending_filenames"):
            return False
        try:
            pending = sessions._pending_filenames()
        except Exception:
            return False
        if "*" in pending or filename in pending:
            return False
        if self.is_quarantined_file(filename):
            return False
        return self.cleanup(filename)

    async def cleanup_async(self, filename):
        tiers = getattr(self.app, 'tiers', None)
        if not tiers or not await asyncio.to_thread(tiers.owns, filename):
            return self.cleanup(filename)
        if not filename or self.is_quarantined_file(filename):
            return False
        pending = self.app.sessions._pending_filenames()
        if '*' in pending or filename in pending:
            return False
        try:
            # Transient handoffs have no in-memory retired-session retry list.
            # Commit their retirement off-loop even while the demoter owns flock.
            retired = await asyncio.to_thread(tiers.retire, filename, wait=True)
        except Exception:
            log.warning('tier cleanup not committed; preserve durable head')
            return False
        if retired and tiers.worker:
            tiers.worker.request()
        return retired

    def cleanup(self, filename: str) -> bool:
        """Remove the snapshot and its sidecars. Returns True ONLY when, after the attempt, the main file and every
        sidecar are verifiably absent from the source and target dirs. False = nothing proven: empty name, ledger
        unknown ('*'), quarantine/hold/pending protection, unlink OSError, or a file still present."""
        if not filename:
            return False
        sessions = getattr(self.app, "sessions", None)
        if sessions and hasattr(sessions, "_pending_filenames"):
            if "*" in sessions._pending_filenames():
                return False
        if self.is_quarantined_file(filename):
            return False
        tiers = getattr(self.app, 'tiers', None)
        if tiers and tiers.owns(filename):
            result = tiers.retire(filename)
            if result and tiers.worker:
                tiers.worker.request()
            return result
        for directory in {self.s.handoff_source_dir, self.s.handoff_target_dir}:
            root = Path(directory)
            try:
                files = snaps.family(root, filename)
            except OSError:
                log.warning("handoff temporary directory cleanup failed")
                continue
            for p in files:
                try:
                    p.unlink(missing_ok=True)
                except OSError:
                    log.warning("handoff temporary file cleanup failed")
        return handoff_files_absent(self.s, filename)

    async def attempt(self, request, raw, body, info):
        s, pool = self.s, self.app.pool
        if (not s.handoff_enabled or info.model not in s.handoff_models or info.has_image
                or "id_slot" in body or info.est_prompt_tokens < s.handoff_min_tokens
                or max(info.reuse.values(), default=0) > 0 or info.hint
                or pool._affinity_lookup(info)):
            return None
        source, target = pool.states[s.handoff_source], pool.states[s.handoff_target]
        eligible = pool._eligible(info, set())
        model = self.model_of(target)
        if model and target.modes.resolve(info.model) != model:
            self.app.metrics.handoffs["wrong_model"] += 1   # pedido de outro modelo do router
            return None
        if any(st not in eligible or st.inflight or st.queued or st.handoff_busy for st in (source, target)):
            return None
        try:
            hashes = [self.ready_digest(st.cfg.handoff_gguf_path) for st in (source, target)]
        except OSError:
            hashes = [None]
        if any(h is None for h in hashes):
            self.app.metrics.handoffs["hash_not_ready"] += 1
            return None
        # Atomic in the event loop: no await between checking and reserving the pair.
        for st in (source, target):
            st.handoff_busy = True
        held, box, stages = [], [], {}
        progress: dict = {}
        filename = snaps.handoff_filename()
        # t1784/P2(a): com a flag e os DOIS backends no D2, save e restore do handoff
        # vao pelo tier (o restore deixa de ser flat legacy). Default: flat, como antes.
        tier_handoff = self.tier_handoff_ready(source, target)
        self.app.metrics.handoffs["tier" if tier_handoff else "flat"] += 1
        t0 = time.monotonic()
        source_quarantined = False
        target_quarantined = False
        contention_snapshot = False
        try:
            for st in (source, target):
                for _ in range(st.cfg.np):
                    # With inflight=queued=0 all permits are free. Semaphore.acquire
                    # completes without yielding, unlike Pool.acquire's wait_for wrapper.
                    await st.sem.acquire()
                    st.inflight += 1
                    held.append(st)
            try:
                acquire = None
                if model:
                    # modelo carregado antes de qualquer restore; a lease impede a troca de modo
                    # (drain) enquanto o decode roda
                    def acquire():
                        return target.modes.acquire_for_handoff(model, s.handoff_timeout_s)
                # Sem timeout externo unico: cada await de prepare() tem limite proprio (chamada HTTP =
                # handoff_timeout_s; prefill+save = Settings.handoff_prefill_budget_s derivado dos tokens
                # EXATOS; lease = acquire_for_handoff). O teto unico de handoff_timeout_s garantia a falha
                # de todo handoff acima de ~115k tokens na origem (t1385 rodada 2, t1393).
                slot, count = await self.prepare(source, target, body, filename, acquire, box, stages,
                                                 progress=progress, tier_handoff=tier_handoff)
            except ModelUnavailable as e:
                log.info("handoff: destino sem o modelo (%s); roteamento normal", e)
                self.app.metrics.handoffs["model_unavailable"] += 1
                return None
            except BaseException as e:
                from .obs import request_log
                if isinstance(e, (HandoffLayoutMismatch, HandoffVersionMismatch)):
                    # F-055/t2405 + t2415: recusa ANTES do save/restore; o pedido segue em cold
                    # prefill declarado e o motivo viaja em `X-Pool-Reason`.
                    self.app.metrics.handoffs[f"refused:{e.reason}"] += 1
                    self.app.metrics.state_layout_refusal(source.cfg.name, e.reason)
                    request_log.cold_prefill_reason(request, e.reason)
                    request_log.handoff_outcome(request, f"refused:{e.reason}")
                    log.warning("handoff: recusado por estado de %s<->%s (%s); cold prefill declarado",
                                source.cfg.name, target.cfg.name, e.reason)
                else:
                    request_log.handoff_outcome(request, f"failed:{type(e).__name__}")
                if not isinstance(e, (asyncio.CancelledError, KeyboardInterrupt)):
                    log.info("handoff: preparo falhou (%s: %s); roteamento normal", type(e).__name__, e)
                self.app.metrics.handoffs["fallback"] += 1
                source_client = self.client_for_st(source)
                target_client = self.client_for_st(target)
                if source_client and source_client.is_quarantined_file(filename):
                    source_quarantined = True
                    source_op_id = self.quarantined_operation_id(source_client, filename)
                    # The destination mode lease was acquired alongside the source
                    # save in overlap mode. Transfer it with the exact source op hold;
                    # finally must not release it while that writer is unresolved.
                    self.retain_quarantine(source, filename, held, box, source_client, source_op_id)
                if target_client and target_client.is_quarantined_file(filename):
                    target_quarantined = True
                    self.retain_quarantine(target, filename, held, box, target_client)
                if not source_quarantined and progress.get("src_slot") is not None and "prefill_save" in stages:
                    # O /completion cancelado pode ainda ocupar o slot da origem; o caminho normal escolhe
                    # slot por LCP similarity e, com o slot ocupado, apaga o outro prefixo quente (rodada 3
                    # de t1385 refez 130k tokens frios). Espera limitada; nunca falha o pedido.
                    if await self.quiesce(source, progress.get("src_slot")):
                        log.info("handoff: slot %s da origem livre para o caminho normal", progress.get("src_slot"))
                if isinstance(e, (asyncio.CancelledError, KeyboardInterrupt)):
                    raise
                return None
            self.app.metrics.handoff_stages(stages)
            log.info("handoff: etapas %s", " ".join(f"{k}={v:.2f}s" for k, v in stages.items()))
            # The 3090 becomes available while the MI50 decodes.
            while source in held:
                held.remove(source)
                pool.release(source, None)
            self._refresh_backend_busy(source)
            payload = {**body, "id_slot": slot, "cache_prompt": True}
            if model:
                payload["model"] = model
            payload = json.dumps(payload, ensure_ascii=False).encode()
            self.app.metrics.decision(target.cfg.name, "handoff")
            from .app import UpstreamDown
            try:
                resp, status, cache_n = await self.app._forward(
                    request, target, "handoff", payload, handoff_cache=count - 1)
            except HandoffError:
                self.app.metrics.handoffs["fallback"] += 1
                return None
            except UpstreamDown:
                pool.mark_failure(target, hard=True, reason="upstream_down")
                self.app.metrics.handoffs["fallback"] += 1
                return None
            self.app.metrics.handoffs["ok" if status.startswith("2") else "upstream_error"] += 1
            self.app.metrics.handoffs["cache_unknown" if cache_n is None else
                                     "cache_hit" if cache_n >= count - 1 else "cache_miss"] += 1
            if status.startswith("2"):
                pool.record_affinity(info, target.cfg.name)
                self.app.metrics.affinity_result(target.cfg.name, count - 1, cache_n)
                if self.app.contention.eligible_request(body, info):
                    contention_snapshot = True
                    await self.app.contention.defer_owned(request, resp, target, info, slot, held, box)
            from .obs import request_log
            request_log.handoff_outcome(request, "ok")
            self.app.metrics.request(target.cfg.name, status, time.monotonic() - t0)
            return resp
        finally:
            if contention_snapshot and not target_quarantined:
                self.app.contention.retain_pending(target, held, box)
                target_quarantined = self.is_quarantined_file(filename)
            if not target_quarantined:
                for extra in list(box):
                    extra.release()
            for st in list(held):
                pool.release(st, None)
            self._refresh_backend_busy(source)
            self._refresh_backend_busy(target)
            if not source_quarantined and not target_quarantined:
                await self.cleanup_async(filename)
