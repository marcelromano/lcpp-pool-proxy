"""Sessoes da faixa low: o KV de cada worker de agente persiste entre turnos no diretorio compartilhado do handoff.

Um worker reenvia o contexto inteiro a cada turno. Com np=1 na 3090 e varios workers se alternando, o slot e
sobrescrito a cada turno; nas MI50 o prefill de dezenas de milhares de tokens custa minutos. Depois de cada turno low
servido por um backend de `low_session_save_from`, o slot e salvo (`/slots/N?action=save`) num arquivo por sessao; no
turno seguinte, se o backend escolhido nao tem o prefixo, o arquivo e restaurado num slot livre antes do pedido (mesmo
contrato de estado do handoff: `handoff_state_format`). Falha em qualquer passo cai no caminho normal (prefill).

Sessao = hash em cadeia ate a 2a mensagem (system + primeira tarefa): o system do worker e igual para todos.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import sqlite3
import time
from collections import OrderedDict
from contextlib import closing
from pathlib import Path
from .engine import slot_op_path
from .handoff import handoff_files_absent
from .kv import snapshot as snaps
from .slotops import pending_filenames
from .snapshots import missing_snapshot, prune_missing_indexes
from .state_contract import layout_of

log = logging.getLogger("pool_proxy.sessions")


class LowSessions:
    def __init__(self, app) -> None:
        self.app = app
        self.s = app.cfg.settings
        self.entries: OrderedDict[str, dict] = OrderedDict()
        self._saving: set[str] = set()
        self._backend_saving: set[str] = set()
        self._retired_pinned: list[dict] = []
        self._ttl_task: asyncio.Task | None = None
        self._ttl_interval_s: float = 300.0

    def _ledger_roots(self) -> set[Path]:
        roots: set[Path] = set()
        if getattr(self.s, "handoff_source_dir", None):
            roots.add(Path(self.s.handoff_source_dir))
        if getattr(self.s, "handoff_target_dir", None):
            roots.add(Path(self.s.handoff_target_dir))
        if getattr(self.s, "slotops_ledger_dir", None):
            roots.add(Path(self.s.slotops_ledger_dir))

        cfg = getattr(self.app, "cfg", None)
        if cfg is not None:
            if getattr(cfg, "slotops_ledger_dir", None):
                roots.add(Path(cfg.slotops_ledger_dir))
            backends = getattr(cfg, "backends", None)
            if backends:
                b_iter = backends.values() if isinstance(backends, dict) else backends
                for b in b_iter:
                    if getattr(b, "slotops_ledger_dir", None):
                        roots.add(Path(b.slotops_ledger_dir))

        pool = getattr(self.app, "pool", None)
        if pool and hasattr(pool, "states"):
            for st in pool.states.values():
                if getattr(st.cfg, "slotops_ledger_dir", None):
                    roots.add(Path(st.cfg.slotops_ledger_dir))

        modes = getattr(self.app, "modes", None)
        if modes and isinstance(modes, dict):
            for m in modes.values():
                if getattr(m, "ctl", None) and getattr(m.ctl, "ledger_dir", None):
                    roots.add(Path(m.ctl.ledger_dir))
                if getattr(m, "ctl", None) and hasattr(m.ctl, "_slot_operations"):
                    for client in m.ctl._slot_operations.values():
                        if hasattr(client, "path"):
                            roots.add(Path(client.path).parent)

        cold_handoff = getattr(self.app, "cold_handoff", None)
        if cold_handoff and hasattr(cold_handoff, "slot_operations"):
            for client in cold_handoff.slot_operations.values():
                if hasattr(client, "path"):
                    roots.add(Path(client.path).parent)

        return roots

    def _pending_filenames(self, *, include_index: bool = True) -> set[str]:
        return pending_filenames(self._ledger_roots(), include_index=include_index)

    def _purge_orphans(self) -> None:
        """Preserve legacy sess-* across flags-off validation and D2 startup.

        The index is in memory: its absence after restart is not deletion authority.
        Normal indexed-session expiry/eviction is unchanged.
        """
        return

    def reconcile_missing_indexes(self):
        return prune_missing_indexes(self._ledger_roots(),
                                     [self.s.handoff_source_dir, self.s.handoff_target_dir],
                                     self._tier_sources())

    def _tier_sources(self):
        """Fontes de posse para a poda de indices (tiers + cofre frio, t2503/F-298).

        `prune_missing_indexes` so' pergunta `owns`/`missing`: um arquivo que o plugin do
        tier frio demoveu **nao esta' ausente**, so' mudou de tier — sem esta fonte a poda
        apagaria a linha do indice da sessao demovida (e o boot seguinte a perderia).
        """
        tiers = getattr(self.app, "tiers", None)
        scheduler = getattr(self.app, "scheduler", None)
        cold = getattr(scheduler, "vault_cold", None)
        try:
            cold_active = bool(cold is not None and cold.active())
        except Exception:                 # noqa: BLE001 - observacao nunca derruba a poda
            cold_active = False
        if tiers is None and not cold_active:
            return None
        roots = [self.s.handoff_source_dir, self.s.handoff_target_dir]

        class _Sources:
            def owns(self, name):
                try:
                    if tiers is not None and tiers.owns(name):
                        return True
                    return bool(cold_active and cold.owns(name))
                except Exception:         # noqa: BLE001 - duvida = nao e' dono
                    return False

            def missing(self, name):
                try:
                    if cold_active and cold.owns(name):
                        return False
                    if tiers is not None and tiers.owns(name):
                        return bool(tiers.missing(name))
                except Exception:         # noqa: BLE001 - duvida = nao e' ausente
                    return False
                return missing_snapshot(name, roots, None)

        return _Sources()

    def _discard_missing(self, entry):
        if not missing_snapshot(entry['file'], [self.s.handoff_source_dir], getattr(self.app, 'tiers', None)):
            return False
        self._remove_indexes(entry)
        sid = entry.get('sid')
        if self.entries.get(sid) is entry:
            self.entries.pop(sid)
        log.info('sessao: snapshot ausente %s; indice descartado, prefill normal', entry['file'])
        return True

    def _blob_header(self, entry: dict):
        """Cabecalho do blob no tmpfs local (`None` sem bytes locais/acessiveis)."""
        from .kv.state_header import probe
        name = entry.get('file') if isinstance(entry, dict) else None
        tiers = getattr(self.app, 'tiers', None)
        root = getattr(self.s, 'handoff_source_dir', '')
        if not (isinstance(name, str) and name and root and not (tiers and tiers.owns(name))):
            return None
        return probe(Path(root) / name)

    def _blob_identity(self, entry: dict):
        """Identidade de layout do BLOB: metadado do pool + cabecalho do arquivo (t2597).

        O pool grava `state_layout` no metadado desde esta tarefa; quando ele falta (linha
        antiga, blob de uma build que ainda nao anunciava o identificador) o cabecalho v4 do
        arquivo (`kv/state_header.probe`) e' a prova que resta, e ele vence o metadado. Copia no
        tier frio nao tem bytes locais: a identidade fica sendo a do metadado.
        """
        from .state_contract import blob_identity
        return blob_identity(entry, self._blob_header(entry))

    def _blob_bytes_are_replay(self, entry: dict) -> bool:
        """Os BYTES carregam o discriminante de replay (v4 F-512) apesar do metadado?"""
        from .kv.state_header import TAG
        header = self._blob_header(entry)
        return bool(header is not None and header.kind == TAG and header.layout)

    def _discard_unproven(self, entry: dict, why: str) -> None:
        """Descarta da selecao um blob cujo layout nao da' para provar (t2597).

        E' o caso dos snapshots do candidato gravados por uma build anterior ao discriminante:
        o metadado diz "sem tag" e os bytes sao replay. Sem prova eles nunca podem ser
        restaurados em seguranca (nem num motor legado, que limparia o slot), entao saem do
        indice em vez de custar uma descoberta e um POST recusado por turno.
        """
        sid = entry.get('sid')
        try:
            self._remove_indexes(entry)
        except Exception:      # noqa: BLE001 - retirada de indice nao derruba o turno
            log.warning('sessao: retirada do indice de %s nao provada (%s)',
                        entry.get('file'), why)
        if self.entries.get(sid) is entry:
            self.entries.pop(sid)
        self._drop(entry)
        log.warning('sessao: blob %s descartado da selecao (%s); prefill frio sem POST',
                    entry.get('file'), why)

    def enabled(self) -> bool:
        return bool(self.s.low_session and self.s.handoff_source_dir)

    def _identity(self, st, alias: str) -> dict:
        """Resolve only configured model identities; never use ModeManager's default fallback."""
        cfg = st.cfg
        if getattr(cfg, "router", False):
            manager = getattr(st, "modes", None)
            if manager is None:
                return {"canonical": None, "engine_id": "", "mode_epoch": None, "config_id": None}
            if alias:
                if alias not in manager.known and alias not in manager.aliases:
                    return {"canonical": None, "engine_id": "", "mode_epoch": manager.epoch,
                            "config_id": None}
                canonical = manager.resolve(alias)
            else:
                canonical = self.app.cold_handoff.model_of(st)
            engine_id = cfg.model_engine_ids.get(canonical or "", "")
            mode_epoch = manager.epoch
        else:
            aliases = getattr(cfg, "model_aliases", {})
            if alias in aliases:
                canonical = aliases[alias]
                if not isinstance(canonical, str) or not canonical:
                    return {"canonical": None, "engine_id": "", "mode_epoch": None, "config_id": None}
            else:
                canonical = alias or getattr(cfg, "handoff_model", "") or None
            engine_id = getattr(cfg, "engine_id", "")
            mode_epoch = None
        config_id = None
        path = getattr(cfg, 'model_gguf_paths', {}).get(canonical)
        fmt = getattr(cfg, 'model_state_formats', {}).get(canonical)
        if not getattr(cfg, 'router', False) or canonical == cfg.handoff_model:
            path = path or getattr(cfg, 'handoff_gguf_path', '')
            fmt = fmt or cfg.handoff_state_format
        else:
            # Without an explicit per-model portability contract, a snapshot is
            # valid only within this exact engine process, never across models.
            fmt = fmt or ('engine-local:' + engine_id)
        if path:
            try:
                config_id = self.app.cold_handoff.ready_digest(path)
            except OSError:
                # Missing config evidence disables cross-engine restore, but does not
                # prevent a same-engine session from using its exact configured ID.
                config_id = None
        return {"canonical": canonical, "engine_id": engine_id,
                "mode_epoch": mode_epoch, "config_id": config_id, 'format': fmt}

    @staticmethod
    def sid(info) -> str | None:
        return info.chain[1] if len(info.chain) >= 2 else None

    def lookup(self, info) -> dict | None:
        """Estado salvo cujo conteudo e prefixo desta conversa (mesmas mensagens ate o ponto salvo)."""
        e = self.entries.get(self.sid(info) or "")
        if e and self._discard_missing(e):
            return None
        if (e and e.get("model_alias", e.get("model", "")) == getattr(info, "model", "")
                and len(info.chain) > e["nmsgs"] and info.chain[e["nmsgs"] - 1] == e["key"]):
            tiers = getattr(self.app, 'tiers', None)
            if tiers and tiers.owns(e.get("file", "")):
                if tiers.lookup(e["file"]) is None:
                    self.entries.pop(self.sid(info), None)
                    return None
            else:
                ttl = getattr(self.s, "low_session_ttl_s", 0)
                if ttl and ttl > 0:
                    last_used = e.get("last_used")
                    if last_used is not None and (time.time() - last_used) > ttl:
                        self.expire_ttl()
                        if self.sid(info) not in self.entries:
                            return None
            self.entries.move_to_end(self.sid(info))
            return e
        return None

    def _cross_restore_allowed(self, entry: dict, target, target_identity: dict) -> bool:
        """Prove a configured direct->router compatibility edge without loading either model."""
        states = getattr(getattr(self.app, "pool", None), "states", {})
        origin = entry.get("origin")
        source = states.get(origin)
        if source is None or source is target:
            return False
        source_cfg = source.cfg
        target_cfg = target.cfg
        alias = entry.get("model_alias", entry.get("model", "")) or ""
        source_identity = self._identity(source, alias)
        if (not source_identity.get('format') or source_identity['format'] != entry.get('fmt')
                or source_identity['format'] != target_identity.get('format')):
            return False
        if not source_identity.get("engine_id") or entry.get("model_engine_id") != source_identity["engine_id"]:
            return False
        if entry.get("model_canonical") != source_identity.get("canonical"):
            return False
        source_digest = source_identity.get("config_id")
        target_digest = target_identity.get("config_id")
        if not source_digest or source_digest != entry.get("model_config_id") or source_digest != target_digest:
            return False

        source_router = bool(getattr(source_cfg, "router", False))
        target_router = bool(getattr(target_cfg, "router", False))
        if not source_router and not target_router:
            # Two direct engines can share an explicitly configured GGUF and
            # format even when neither exposes a separate canonical name.
            return (source_identity.get("canonical") == entry.get("model_canonical")
                    == target_identity.get("canonical"))

        # The direct source may have been called with an empty model. In that case
        # map the configured public default through router aliases, requiring one
        # unambiguous canonical child. This is metadata/config resolution only;
        # it does not inspect loaded mode state or trigger autoload.
        public_aliases = [alias] if alias else list(getattr(self.app.cfg, "models", ()))
        mapped = set()
        modes = getattr(self.app, "modes", {})
        for public_alias in public_aliases:
            for manager in modes.values():
                try:
                    if public_alias in manager.known or public_alias in manager.aliases:
                        mapped.add(manager.resolve(public_alias))
                except (KeyError, ValueError):
                    continue
        canonical = target_identity.get("canonical")
        if (not canonical or mapped != {canonical}
                or entry.get("model_canonical") not in (None, canonical)):
            return False
        return True

    def pin_lookup(self, info) -> dict | None:
        entry = self.lookup(info)
        if entry is not None:
            entry["pins"] = entry.get("pins", 0) + 1
        return entry

    def unpin(self, entry: dict) -> None:
        entry["pins"] = max(0, entry.get("pins", 0) - 1)
        if entry.get("retired") and not entry["pins"]:
            if entry in self._retired_pinned:
                self._retired_pinned.remove(entry)
            self._unlink(entry)

    def _size(self, filename: str) -> int:
        tiers = getattr(self.app, 'tiers', None)
        if tiers and tiers.owns(filename):
            item = tiers.lookup(filename)
            return item['size'] if item else 0
        # t2509/S18: bytes da familia (principal + `.ckpt`/`.dft`), num dono so'
        return snaps.size(self.s.handoff_source_dir, filename)

    def usage_bytes(self) -> int:
        """Bytes que a faixa low ocupa no tmpfs (soma dos indexados, familia inteira).

        t2724 #1: e' o numero que o orcamento **unico** precisa da classe `low_session`;
        sem ele o pool daria ao cofre a folga elastica que a faixa low ja' esta' usando.
        Nao faz I/O novo alem do `stat` que o `_size` ja' faz.
        """
        total = 0
        for entry in list(self.entries.values()):
            try:
                total += max(0, int(self._size(entry["file"])))
            except OSError:
                continue
        return total

    def _pick_victim(self, candidatos: list) -> tuple:
        """Vitima do despejo: MENOR valor com a politica ligada; senao a primeira (t2154).

        `candidatos` ja' vem sem pin e sem arquivo do tier (`_gc`). A ordem de insercao
        (`next(...)`) e' o comportamento historico; com `vault.value.enabled` a vitima e' a
        de menor `score` — o MESMO criterio do cofre (t2724 #1: despejo entre classes).
        """
        if candidatos and self._value_key(candidatos[0][1]) is not None:
            com_chave = [(self._value_key(e), k, e) for k, e in candidatos]
            com_chave = [item for item in com_chave if item[0] is not None]
            if com_chave:
                _chave, k, e = min(com_chave, key=lambda item: item[0])
                return k, e
        return candidatos[0]

    def _value_key(self, entry: dict):
        """Chave de despejo da faixa low com a politica por valor (t2724 #2).

        O mesmo `ValuePolicy` que ordena o cofre ordena a faixa low: `score` por
        prefill-segundos evitados por byte. Devolve `None` com a flag desligada — nesse caso
        quem chama mantem a ordem de insercao de sempre (o comportamento da t2154).
        """
        sched = getattr(self.app, "scheduler", None)
        policy = getattr(sched, "vault_value", None) if sched is not None else None
        if policy is None:
            return None
        try:
            return policy.order_key(_LowRecord(entry), time.time())
        except Exception:                         # noqa: BLE001 - ordem e' ganho, nao requisito
            return None

    def _ceiling(self) -> int:
        """Teto da faixa low: `low_session_max_bytes` ou a `allowance` do pool (t2724 #1).

        Sem o scheduler (ou com `vault.pool.enabled: false`) devolve o teto da config — o
        comportamento de sempre. Com o pool ligado o teto e' a **allowance** da classe, que
        sob pressao no mount e' o teto mole e com folga pode passar dele.
        """
        sched = getattr(self.app, "scheduler", None)
        medidor = getattr(sched, "vault_pool_ceiling", None) if sched is not None else None
        if callable(medidor):
            try:
                valor = medidor("low_session")
            except Exception:                     # noqa: BLE001 - teto e' ganho, nao requisito
                valor = None
            if valor is not None:
                return max(0, int(valor))
        return int(self.s.low_session_max_bytes)

    def _drop(self, e: dict) -> None:
        e["retired"] = True
        if e.get("pins", 0) > 0:
            if e not in self._retired_pinned:
                self._retired_pinned.append(e)
        else:
            self._unlink(e)

    def _clean_persisted_index(self, kind: str, item_key: str, expected_file: str | None = None) -> bool:
        """True only when every persisted ledger was readable and the matching rows are gone (or absent)."""
        pending = self._pending_filenames()
        if "*" in pending:
            return False  # unreadable ledger: delete nothing, removal not proven
        patterns = (
            ".pool-slot-operations-*.sqlite3",
            "pool-slot-operations-*.sqlite3",
            "pool-router-slotops-*.sqlite3",
            ".pool-router-slotops-*.sqlite3",
        )
        seen_dbs = set()
        for root in self._ledger_roots():
            if not root.is_dir():
                continue
            for pat in patterns:
                for db_file in root.glob(pat):
                    try:
                        db_str = str(db_file.resolve())
                    except OSError:
                        db_str = str(db_file)
                    if db_str in seen_dbs:
                        continue
                    seen_dbs.add(db_str)
                    try:
                        with closing(sqlite3.connect(db_file, timeout=5, isolation_level="IMMEDIATE")) as db:
                            tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
                            if "snapshot_index" not in tables:
                                continue
                            rows = db.execute(
                                "SELECT owner, metadata FROM snapshot_index WHERE kind=? AND item_key=?",
                                (kind, str(item_key))
                            ).fetchall()
                            for owner, meta_json in rows:
                                should_delete = True
                                if expected_file is not None:
                                    try:
                                        meta = json.loads(meta_json)
                                        if meta.get("file") != expected_file:
                                            should_delete = False
                                    except Exception:
                                        pass
                                if should_delete:
                                    db.execute(
                                        "DELETE FROM snapshot_index WHERE owner=? AND kind=? AND item_key=?",
                                        (owner, kind, str(item_key))
                                    )
                            db.commit()
                    except (sqlite3.Error, OSError):
                        return False
        return True

    def _unlink(self, e: dict) -> bool:
        """Retire a session snapshot: persist the index removal FIRST, then collect the file.
        collected=True only when cleanup returns exactly True AND handoff_files_absent() proves main file + sidecars
        gone. Any other outcome (exception, None, False, True contradicted or unprovable on disk) keeps the entry
        tracked in _retired_pinned (retried by _gc)."""
        collected = False
        try:
            self._remove_indexes(e)
            pending = self._pending_filenames()  # proof: nothing (pin aside) still protects the file
            if "*" not in pending and e["file"] not in pending:
                result = self.app.cold_handoff.cleanup(e["file"])
                if result is True:
                    collected = handoff_files_absent(self.s, e["file"], getattr(self.app, 'tiers', None))  # a True claim is still checked against the disk
        except Exception:
            log.warning("sessao: retirada de snapshot nao concluida; mantido rastreado", exc_info=True)
        if not collected and e not in self._retired_pinned:
            self._retired_pinned.append(e)
        return collected

    def _remove_indexes(self, e: dict) -> None:
        if e.get("sid"):
            expected_file = e.get("file")
            cold_ops = getattr(self.app.cold_handoff, "slot_operations", {})
            for client in cold_ops.values():
                client.remove_index("session", e["sid"], expected_file=expected_file)
            modes = getattr(self.app, "modes", {})
            if isinstance(modes, dict):
                for mgr in modes.values():
                    ctl = getattr(mgr, "ctl", None)
                    if ctl and hasattr(ctl, "_slot_operations"):
                        for client in ctl._slot_operations.values():
                            client.remove_index("session", e["sid"], expected_file=expected_file)
            if not self._clean_persisted_index("session", e["sid"], expected_file=expected_file):
                raise RuntimeError("persisted session index removal not proven")

    def _retry_retired(self) -> None:
        for e in [x for x in self._retired_pinned if not x.get("pins")]:
            self._retired_pinned.remove(e)
            self._unlink(e)

    def _free(self) -> int | None:
        """Espaco livre do tmpfs das sessoes (`None` = mount ilegivel; ver `kv/snapshot.py`)."""
        return snaps.free_bytes(self.s.handoff_source_dir)

    def start(self) -> None:
        if not self.enabled():
            return
        ttl = getattr(self.s, "low_session_ttl_s", 0)
        if ttl and ttl > 0:
            if self._ttl_task is None or self._ttl_task.done():
                self._ttl_task = asyncio.create_task(self._ttl_loop())

    def stop_ttl(self) -> None:
        if self._ttl_task and not self._ttl_task.done():
            self._ttl_task.cancel()
            self._ttl_task = None

    async def _ttl_loop(self) -> None:
        try:
            while True:
                interval = getattr(self, "_ttl_interval_s", 300.0)
                await asyncio.sleep(interval)
                try:
                    self.expire_ttl()
                    await self.expire_privacy_ttl()
                except Exception:
                    log.warning("sessao: erro na expiracao por TTL", exc_info=True)
        except asyncio.CancelledError:
            pass

    async def expire_privacy_ttl(self, now: float | None = None, ttl: float | None = None) -> list[str]:
        """Expire private slot/session marks older than TTL (low_session_ttl_s) ONLY with confirmed engine erase.
        Never clears a mark without verified destruction."""
        privacy = getattr(self.app, 'kv_privacy', None)
        if not privacy:
            return []
        effective_ttl = ttl if ttl is not None else getattr(self.s, "low_session_ttl_s", 0)
        if not effective_ttl or effective_ttl <= 0:
            return []
        now = time.time() if now is None else now

        pool = getattr(self.app, 'pool', None)
        if not pool or not hasattr(pool, 'states'):
            return []

        if self._is_handoff_or_lease_busy():
            return []

        cleared = []
        for backend_name, slot_str, created_at in privacy.all_slot_marks():
            if now - created_at < effective_ttl:
                continue
            st = pool.states.get(backend_name)
            if not st:
                continue
            if getattr(st, 'paused', False) or st.inflight > 0 or st.queued > 0 or getattr(st, 'handoff_busy', False):
                continue
            if slot_str == '*':
                for slot_idx in range(st.cfg.np):
                    if slot_idx in st.slot_busy:
                        continue
                    try:
                        await self.app.cold_handoff.req(st, "POST", slot_op_path("erase", slot_idx), {})
                        cleared.append(f"{backend_name}:{slot_idx}")
                    except Exception:
                        log.warning("privacy TTL erase falhou para %s:%s", backend_name, slot_idx)
            else:
                try:
                    slot_idx = int(slot_str)
                except ValueError:
                    continue
                if slot_idx in st.slot_busy:
                    continue
                try:
                    await self.app.cold_handoff.req(st, "POST", slot_op_path("erase", slot_idx), {})
                    cleared.append(f"{backend_name}:{slot_idx}")
                except Exception:
                    log.warning("privacy TTL erase falhou para %s:%s", backend_name, slot_idx)

        for sid, created_at in privacy.all_session_marks():
            if now - created_at >= effective_ttl:
                privacy.unmark('session', sid)
                cleared.append(f"session:{sid}")

        return cleared

    def _is_handoff_or_lease_busy(self) -> bool:
        cold = getattr(self.app, "cold_handoff", None)
        if cold is not None:
            if getattr(cold, "_quarantined_holds", None):
                return True
        pool = getattr(self.app, "pool", None)
        if pool and hasattr(pool, "states"):
            for st in pool.states.values():
                if getattr(st, "handoff_busy", False):
                    return True
        swap35 = getattr(self.app, "swap35", None)
        if swap35 and getattr(swap35, "busy", False):
            return True
        return False

    def _is_slot_in_flight(self, e: dict) -> bool:
        pool = getattr(self.app, "pool", None)
        if pool and hasattr(pool, "states"):
            sid = e.get("sid")
            for st in pool.states.values():
                slot_sids = getattr(st, "slot_sid", {})
                if sid and sid in slot_sids.values():
                    return True
        return False

    def expire_ttl(self, now: float | None = None) -> list[dict]:
        """Remove conjuntos de snapshot de sessao cujo ultimo uso (save ou restore) passou do TTL."""
        if not self.enabled():
            return []
        ttl = getattr(self.s, "low_session_ttl_s", 0)
        if not ttl or ttl <= 0:
            return []
        now = time.time() if now is None else now

        try:
            pending = self._pending_filenames(include_index=False)
        except Exception:
            return []
        if "*" in pending:
            return []

        if self._is_handoff_or_lease_busy():
            return []

        self._retry_retired()

        tiers = getattr(self.app, 'tiers', None)
        if tiers and hasattr(tiers, 'expire_retention'):
            try:
                tiers.expire_retention(now=now)
            except Exception:
                log.warning("sessao: erro na expiracao de tiers", exc_info=True)

        expired = []
        for sid, e in list(self.entries.items()):
            if tiers and tiers.owns(e.get("file", "")):
                try:
                    if tiers.lookup(e["file"]) is None:
                        self.entries.pop(sid, None)
                except Exception:
                    pass
                continue

            if e.get("pins", 0) > 0:
                continue
            if e.get("file") in self._saving:
                continue
            if e.get("file") in pending:
                continue
            if self._is_slot_in_flight(e):
                continue

            last_used = e.get("last_used")
            if last_used is None:
                try:
                    files = snaps.family(self.s.handoff_source_dir, e["file"])
                    mtimes = [p.stat().st_mtime for p in files if p.exists()]
                    last_used = max(mtimes) if mtimes else now
                except OSError:
                    last_used = now
                e["last_used"] = last_used

            age = now - last_used
            if age > ttl:
                self.entries.pop(sid, None)
                bytes_size = self._size(e["file"])
                log.info("sessao: expirada por ttl sid=%s bytes=%d idade=%.1fs arquivo=%s",
                         sid, bytes_size, age, e["file"])
                self._drop(e)
                expired.append(e)

        return expired

    def _gc(self) -> None:
        """Uso REAL: apaga sess-* fora do indice (saves que falharam no meio) e despeja sessoes antigas ate o teto.
        O .ckpt (checkpoints de contexto) pode passar do tamanho do estado; contar so o que o save devolveu estourou o
        tmpfs em 2026-10-10."""
        root = Path(self.s.handoff_source_dir)
        self._retry_retired()
        self.expire_ttl()
        tiers = getattr(self.app, 'tiers', None)
        if tiers:
            if tiers.worker:
                tiers.worker.request()
            # Continue legacy retention independently; tier entries belong to
            # the ledger and unknown pre-existing files are never GC authority.
        pending = self._pending_filenames()
        if "*" in pending:
            return
        known = {e["file"] for e in self.entries.values()} | {e["file"] for e in self._retired_pinned} | self._saving | pending
        usage = 0
        for p in root.glob(snaps.SESSION_PREFIX + "*"):
            base = snaps.base_name(p.name)
            try:
                if base not in known:
                    if not tiers:
                        p.unlink(missing_ok=True)
                elif not tiers or not tiers.owns(base):
                    usage += p.stat().st_size
            except OSError:
                pass
        while self.entries and usage > self._ceiling():
            livres = [(k, e) for k, e in self.entries.items()
                      if not e.get("pins") and (not tiers or not tiers.owns(e['file']))]
            if not livres:
                break
            candidate = self._pick_victim(livres)
            _k, victim = candidate
            self.entries.pop(_k)
            usage -= self._size(victim["file"])
            self._drop(victim)

    async def save(self, st, info, slot: int, *, force=False) -> dict | None:
        # No per-backend save queue, including dirty/legacy low callers. An
        # overlapping turn keeps the prior immutable snapshot rather than
        # serializing another writer in front of the next request.
        if snaps.persist_blocked(self.app, info=info, sid=self.sid(info),
                                 backend=st.cfg.name, slot=slot):
            return None
        if st.cfg.name in self._backend_saving:
            log.info('sessao: save concorrente ignorado backend=%s', st.cfg.name)
            return None
        if not force and getattr(info, 'est_prompt_tokens', 0) < 8192 and self.s.low_session_min_tokens >= 8192:
            return None
        if (not force and st.cfg.name not in self.s.low_session_save_from) or not (st.cfg.handoff_state_format or st.cfg.router):
            return None
        sid = self.sid(info)
        if sid is None:
            return None
        previous = self.entries.get(sid)
        if previous is not None:
            previous['pins'] = previous.get('pins', 0) + 1
        self._backend_saving.add(st.cfg.name)
        try:
            result = await self._save(st, info, slot, force=force)
        finally:
            if previous is not None:
                self.unpin(previous)
            self._backend_saving.discard(st.cfg.name)
            self._gc()  # after releasing the old-version pin, not while counting both versions
        return result if result is not None and self.entries.get(sid) is result else None

    async def _save(self, st, info, slot: int, *, force=False) -> dict | None:
        if (not force and st.cfg.name not in self.s.low_session_save_from) or not (st.cfg.handoff_state_format or st.cfg.router):
            return None
        sid = self.sid(info)
        # t2509/S18: predicado unico (privacidade + no_kv_persist) em `kv/snapshot.py`
        if sid is None or snaps.persist_blocked(self.app, info=info, sid=sid,
                                                backend=st.cfg.name, slot=slot):
            return None
        alias = getattr(info, "model", "") or ""
        identity = self._identity(st, alias)
        state = await self.app.cold_handoff.state_contract(
            st, identity['canonical'] if st.cfg.router else None)
        if getattr(st.cfg, "router", False):
            active = st.modes.modes.get(st.modes.mode, ())
            if not identity["canonical"] or not identity["engine_id"] or identity["canonical"] not in active:
                log.warning("sessao: router identidade de modelo invalida; fail-closed")
                return None
        if "*" in self._pending_filenames():
            log.warning("sessao: backpressure; ledger ilegivel mantém snapshots protegidos")
            return None
        self._gc()
        backend_tiers = (self.app.tiers_for(st.cfg.name) if hasattr(self.app, 'tiers_for')
                         else getattr(self.app, 'tiers', None))
        # t2509/S18 #7: folga UNICA do tmpfs (`kv.snapshot.min_free_bytes`), nao duas chaves;
        # mount ilegivel nao bloqueia (a regra do cofre) nem provoca despejo por duvida.
        floor = snaps.min_free_bytes(self.s)[0]
        free = self._free()
        while (not backend_tiers and self.entries and free is not None and free < floor):
            tiers = getattr(self.app, 'tiers', None)
            candidate = next(((k, e) for k, e in self.entries.items()
                              if not e.get("pins") and (not tiers or not tiers.owns(e['file']))), None)
            if candidate is None:
                break
            _k, victim = candidate
            self.entries.pop(_k)
            self._drop(victim)
            free = self._free()
        if not backend_tiers and free is not None and free < floor:
            return None            # sem folga no tmpfs: nao arrisca o handoff de producao
        filename = snaps.session_filename()
        self._saving.add(filename)
        published = []
        privacy = getattr(self.app, 'kv_privacy', None)
        metadata = {"kind": "session", "dirty_required": force, "sid": sid, "session_id": sid,
                    "backend": st.cfg.name, "slot": slot, "filename": filename,
                    "is_private": bool(privacy and (privacy.slot(st.cfg.name, slot) or privacy.session(sid)) or getattr(info, 'no_kv_persist', False)),
                    "key": info.chain[-1], "nmsgs": len(info.chain),
                    "file": filename, "fmt": identity.get('format'), "origin": st.cfg.name,
                    "origin_slot": [st.cfg.name, slot],
                    "model": alias, "model_alias": alias,
                    "model_canonical": identity["canonical"],
                    "model_engine_id": identity["engine_id"],
                    "model_mode_epoch": identity["mode_epoch"],
                    "model_config_id": identity["config_id"],
                    "state_contract": state['state_contract'],
                    # t2597: identidade do layout persistida AO LADO do blob, para a restore
                    # comparar blob x engine sem depender de re-descobrir o build que salvou.
                    "state_layout": layout_of(state['state_contract']),
                    "state_epoch": state['engine_epoch']}
        def commit(envelope):
            if envelope.get("status") != "completed":
                self.app.cold_handoff.cleanup(filename)
                return
            epoch = envelope.get("engine_epoch")
            if epoch != state['engine_epoch']:
                # A restart between discovery and save must not publish guessed bytes.
                raise ValueError('state epoch changed during session save')
            if isinstance(epoch, str) and epoch:
                st.engine_epoch = epoch      # t1856: epoch observada (prova de reinicio da engine)
            published_metadata = {**metadata,
                                  "model_engine_id": envelope.get("engine_id", metadata["model_engine_id"]),
                                  "model_engine_epoch": envelope.get("engine_epoch")}
            entry = self._publish_entry(published_metadata, envelope)
            if entry:
                published.append(entry)
        try:
            await self.app.cold_handoff.req(st, "POST", slot_op_path("save", slot), {"filename": filename},
                                            publish=commit, metadata=metadata,
                                            slot_model=identity['canonical'] if st.cfg.router else None)
        finally:
            self._saving.discard(filename)
        if not published:
            self.app.cold_handoff.cleanup(filename)
            return None
        return published[0]  # outer save retires the old version before post-publication GC

    def _publish_entry(self, metadata, envelope):
        result = envelope.get("result") or {}
        filename, sid = metadata["file"], metadata["sid"]
        existing = self.entries.get(sid)
        if existing and existing['file'] == filename:
            return existing  # startup/quarantine replay must not retire its own head
        n = int(result.get("n_saved") or 0)
        minimum = 1 if metadata.get('dirty_required') else self.s.low_session_min_tokens
        if n < minimum or int(result.get("n_written") or 0) <= 0:
            self.app.cold_handoff.cleanup(filename)
            return None
        now = time.time()
        last_used = metadata.get("last_used")
        if last_used is None:
            last_used = now
        entry = {"sid": sid, "key": metadata["key"], "nmsgs": int(metadata["nmsgs"]), "file": filename, "tokens": n,
                 "size": self._size(filename), "fmt": metadata["fmt"], "origin": metadata["origin"],
                 "origin_slot": tuple(metadata["origin_slot"]), "pins": 0,
                 "last_used": float(last_used),
                 "model": metadata.get("model_alias", metadata.get("model", "")),
                 "model_alias": metadata.get("model_alias", metadata.get("model", "")),
                 "model_canonical": metadata.get("model_canonical"),
                 "model_engine_id": metadata.get("model_engine_id"),
                 "model_engine_epoch": metadata.get("model_engine_epoch"),
                 "model_mode_epoch": metadata.get("model_mode_epoch"),
                 "model_config_id": metadata.get("model_config_id"),
                 "state_contract": metadata.get("state_contract"),
                 "state_layout": metadata.get("state_layout") or layout_of(metadata.get("state_contract")),
                 "state_epoch": metadata.get("state_epoch")}
        old = self.entries.pop(sid, None)
        if old:
            self._drop(old)
        self.entries[sid] = entry
        return entry

    def recover_operation(self, metadata, envelope):
        """Rebuild the session index from a committed ledger publish before startup ACK."""
        if self._discard_missing(metadata):
            return None
        mtime = None
        try:
            files = snaps.family(self.s.handoff_source_dir, metadata["file"])
            mtimes = [p.stat().st_mtime for p in files if p.exists()]
            if mtimes:
                mtime = max(mtimes)
        except OSError:
            pass
        recovered = {**metadata,
                     "last_used": mtime if mtime is not None else time.time(),
                     "model_engine_id": envelope.get("engine_id", metadata.get("model_engine_id")),
                     "model_engine_epoch": envelope.get("engine_epoch", metadata.get("model_engine_epoch"))}
        entry = self._publish_entry(recovered, envelope)
        if entry and mtime is not None:
            entry["last_used"] = float(mtime)
        return entry

    async def restore_into(self, st, e: dict, slot: int, *, refusal: dict | None = None) -> bool:
        """Restaura o estado salvo da sessao no slot (reservado pelo chamador).

        `refusal` (opcional) recebe `refusal['restore_refused'] = <motivo>` quando a restore e
        recusada ANTES de qualquer POST ao engine (F-055: `state_layout_mismatch` /
        `state_layout_unknown`); o chamador publica o motivo em `X-Pool-Reason`.
        """
        def _refuse(reason: str) -> bool:
            if refusal is not None:
                refusal['restore_refused'] = reason
            return False

        if self._discard_missing(e):
            return False
        alias = e.get("model_alias", e.get("model", "")) or ""
        identity = self._identity(st, alias)
        from .state_contract import (check_layout, check_version, layout_identity,
                                     layout_of, select)
        # t2597: a identidade do BLOB vem do metadado e, quando ele nao prova nada, do
        # cabecalho dos bytes. Resolvida ANTES da descoberta para o descarte de proveniencia
        # impossivel nao custar um /props por turno.
        meta = layout_identity(e)
        blob = self._blob_identity(e)
        if meta[0] == "legacy" and self._blob_bytes_are_replay(e):
            # metadado "sem tag" + bytes replay: snapshot do candidato gravado por uma build
            # anterior ao discriminante. A partir do metadado nao da' para provar nada e o
            # motor legado limparia o slot: sai da selecao e o turno segue frio.
            self._discard_unproven(e, "state_layout_unproven")
            return _refuse("state_layout_unproven")
        try:
            state = await self.app.cold_handoff.state_contract(
                st, identity['canonical'] if st.cfg.router else None)
            # t2415: a versao nativa do container e recusada ANTES de tudo (e o primeiro campo
            # que o loader do engine compara), com o mesmo texto do engine
            # (`state version mismatch (blob 4 != engine 5)`) em vez do generico `state_contract`
            # que nao dizia qual das duas pontas estava errada. Vem antes do layout porque um blob
            # v4 nao publica `state_layout` e cairia em `state_layout_unknown` — motivo menos
            # preciso do que "o container e de outra versao".
            version_ok, version_why = check_version(e.get('state_contract'), state['state_contract'])
            if not version_ok:
                log.warning(
                    "sessao: restore recusado por versao de estado backend=%s motivo=%s "
                    "(turno segue em cold prefill)", st.cfg.name, version_why)
                metrics = getattr(self.app, 'metrics', None)
                if metrics is not None:
                    try:
                        metrics.state_layout_refusal(st.cfg.name, "state_version_mismatch")
                    except Exception:      # noqa: BLE001 - metrica nunca derruba o restore
                        pass
                return _refuse(version_why)
            # F-055/t2405: compara o identificador do layout do BLOB com o do engine e recusa
            # antes de tentar. O incidente da t2391 (`mismatched layer count`) chegava ao engine
            # e virava HandoffError + cold prefill silencioso.
            allow_legacy = not bool(getattr(self.s, "state_layout_legacy_refuse", True))
            layout_ok, layout_why = check_layout(None, state['state_contract'],
                                                 allow_legacy=allow_legacy, identity=blob)
            if not layout_ok:
                log.warning(
                    "sessao: restore recusado por layout de estado backend=%s blob=%s engine=%s "
                    "motivo=%s (turno segue em cold prefill, sem POST)",
                    st.cfg.name, blob[1] or f"({blob[0]})",
                    layout_of(state['state_contract']) or '(sem id)', layout_why)
                metrics = getattr(self.app, 'metrics', None)
                if metrics is not None:
                    try:
                        metrics.state_layout_refusal(st.cfg.name, layout_why)
                    except Exception:      # noqa: BLE001 - metrica nunca derruba o restore
                        pass
                if blob[0] == "unknown" and layout_why == "state_layout_unknown":
                    # proveniencia que o pool nao consegue provar (nem metadado nem cabecalho):
                    # nao ha' nada a ganhar mantendo o blob na selecao.
                    self._discard_unproven(e, layout_why)
                return _refuse(layout_why)
            if select(e.get('state_contract'), state['state_contract'],
                      allow_legacy_layout=allow_legacy, identity=blob) is None:
                return _refuse("state_contract")
        except Exception as exc:      # noqa: BLE001
            # Discovery failure is not permission to touch dirty/private residents.
            log.warning("sessao: restore sem descoberta do contrato do engine; fail-closed (%s)",
                        type(exc).__name__)
            return False
        if not identity.get('format') or identity['format'] != e['fmt']:
            return False
        if not identity["engine_id"]:
            log.warning("sessao: restore sem engine identity configurada; fail-closed")
            return False
        # Old session rows lack the complete contract. With no explicit migration mapping in
        # this snapshot they remain readable/indexed, but are never sent to an engine.
        if "model_canonical" not in e or "model_engine_id" not in e:
            log.warning("sessao: metadata legado sem allowlist de identidade; fail-closed")
            return False
        if getattr(st.cfg, "router", False):
            active = st.modes.modes.get(st.modes.mode, ())
            if not identity["canonical"] or identity["canonical"] not in active:
                log.warning("sessao: restore router alias/canonical incompatibles; fail-closed")
                return False
        same_engine = e.get("origin") == st.cfg.name
        if same_engine:
            if (e.get("model_canonical") != identity["canonical"]
                    or e.get("model_engine_id") != identity["engine_id"]):
                log.warning("sessao: restore engine/model identity mismatch; fail-closed")
                return False
            expected_engine_epoch = e.get("model_engine_epoch")
            if not expected_engine_epoch:
                log.warning("sessao: restore metadata sem engine epoch; fail-closed")
                return False
            portable = bool(getattr(self.app, 'tiers', None) and self.app.tiers.owns(e['file'])
                            and e.get('model_config_id')
                            and not e['fmt'].startswith('engine-local:')
                            and e['model_config_id'] == identity.get('config_id'))
            # A published, checksum-verified tier snapshot with the SAME GGUF,
            # canonical model, engine ID and format survives a process/mode
            # restart. This never relaxes fencing of an unfinished operation.
            if (not portable and identity["mode_epoch"] is not None
                    and e.get("model_mode_epoch") != identity["mode_epoch"]):
                log.warning("sessao: restore epoch mismatch; fail-closed")
                return False
            if getattr(st.cfg, "router", False):
                manager = self.app.modes[st.cfg.name]
                client = manager.ctl.slot_operations_for(identity["canonical"])
                request = manager.ctl.slotop_request(identity["canonical"])
            else:
                client = self.app.cold_handoff.operations_for(st)
                request = lambda method, path, body: self.app.cold_handoff._raw_req(st, method, path, body)
            try:
                capability = await client._get_capability(request)
            except Exception as exc:  # noqa: BLE001 - uncertainty preserves fail-closed behavior
                log.warning("sessao: restore engine epoch indisponivel; fail-closed (%s)", type(exc).__name__)
                return False
            if capability.get("engine_epoch") != expected_engine_epoch and not portable:
                log.warning("sessao: restore engine epoch mismatch; fail-closed")
                return False
            if isinstance(capability.get("engine_epoch"), str) and capability["engine_epoch"]:
                st.engine_epoch = capability["engine_epoch"]   # t1856: epoch viva observada
        else:
            if not self._cross_restore_allowed(e, st, identity):
                log.warning("sessao: restore cross-engine fora da allowlist configurada; fail-closed")
                return False
        r = await self.app.cold_handoff.req(st, "POST", slot_op_path("restore", slot), {"filename": e["file"]},
                                           slot_model=identity['canonical'] if st.cfg.router else None,
                                           metadata={'state_epoch': state['engine_epoch']})
        restored = int(r.get("n_restored") or 0) >= self.s.low_session_min_tokens
        if restored:
            now = time.time()
            e["last_used"] = now
            try:
                root = Path(self.s.handoff_source_dir)
                for p in [root / e["file"], *root.glob(e["file"] + ".*")]:
                    if p.exists():
                        os.utime(p, (now, now))
            except OSError:
                pass
        return restored

    def stop(self) -> None:
        self.stop_ttl()
        for e in list(self.entries.values()):
            self._drop(e)
        self.entries.clear()
        # Pinned retired entries (a live reader holds the bytes) are NOT collected here; they stay tracked.
        # Unpinned ones get one verified attempt; failure leaves them tracked (file kept).
        for e in [x for x in self._retired_pinned if not x.get("pins")]:
            self._retired_pinned.remove(e)
            self._unlink(e)


class _LowRecord:
    """Adaptador `entrada da faixa low` -> duck-type de `vaultvalue.ValuePolicy`.

    A entrada do `_gc` guarda o que a politica precisa: `tokens` (o prefill que o arquivo
    economiza), `size` (bytes no tmpfs) e `last_used` (recencia). `product` vem do modelo
    gravado no nome/metadado, para a taxa de prefill por produto.
    """

    __slots__ = ("session_id", "product", "tokens", "v4_bytes", "last_active_at", "board",
                 "slot", "dispatch_count", "v4_cold")

    def __init__(self, entry: dict) -> None:
        self.session_id = str(entry.get("sid") or entry.get("file") or "")
        self.product = str(entry.get("model") or entry.get("model_alias") or "")
        self.tokens = int(entry.get("tokens") or 0)
        self.v4_bytes = int(entry.get("size") or 0)
        self.last_active_at = float(entry.get("last_used") or 0.0)
        self.board = None
        self.slot = None
        self.dispatch_count = 0
        self.v4_cold = None
