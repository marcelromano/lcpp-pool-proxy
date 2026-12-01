"""t2503/F-298 — plugin de rebaixamento do cofre v4 para o tier frio (flag OFF).

O cofre apaga o snapshot da sessao quando o tmpfs aperta: `_evict_snapshot` faz `unlink()`
e a sessao volta como prefill frio. A t2501 mediu o preco disso em 7 dias (66 despejos,
49,41 GiB, ate 41 min de re-prefill se tudo voltasse) e o dano visivel ao cliente (158
respostas 503 em 1 h 29 min com o cofre cheio). Este plugin troca o `unlink()` por uma
**copia para o tier frio** (`/kvslots-cold`, raidz1) — e devolve a copia ao tmpfs quando a
sessao volta.

O dono decidiu o caminho: **plugin**, nao `kv_tiers_*` (aquelas flags exigem
`save_budget_v1`/`snapshot_namespace_v1`, que nenhuma engine anuncia; ver a t2501 §4.2).
Do `TierStore` (t1780-t1784) vem a **mecanica**, nao o contrato:

* geracao imutavel `<root>/<generation>/state.bin` + `manifest.json`, publicada por
  `rename()` atomico de um diretorio de staging no mesmo filesystem;
* ledger sqlite com `synchronous=FULL` (commit de metadados antes/depois da copia);
* verify O(1) no caminho quente (`stat` de tamanho/estado) e **sha256 assincrono**;
  divergencia = **quarentena** (`<root>/.quarantine/`), nunca restauracao silenciosa;
* TTL e teto do frio que apagam **so' o expirado** (apagar o frio e' perder a sessao);
* rollback: `enabled: false` volta ao `unlink()` de hoje, sem tocar nos arquivos.

Privacidade (`no_kv_persist`): o plugin **nunca** demove. `/kvslots/handoff` e' tmpfs
(volatil); `/kvslots-cold` e' disco — `kvprivacy.py` proibe o KV privado sair do tmpfs.

A copia roda numa thread propria (264 MB/s medidos = ~13 s para 3,4 GiB): `demote()`
**reserva** e devolve `DEFERRED`; o chamador (a varredura do cofre) **nao apaga** o arquivo
quente. A conclusao e' drenada no proximo `sweep_vault`, que so' entao libera o tmpfs. A
invariante e' a mesma do tier: **nunca apagar o que nao esta' no frio**.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import queue
import shutil
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from .kv import snapshot as snaps

log = logging.getLogger("pool_proxy.vaultcold")

#: `demote()` submeteu a copia; o chamador NAO deve apagar o arquivo quente ainda.
DEFERRED = "deferred"
#: Estados do ledger de geracoes.
COPYING, READY = "copying", "ready"
QUARANTINED, FAILED = "quarantined", "failed"
#: Manifesto do objeto frio (1 membro: o cofre tem um `unit-*.bin` por sessao).
MANIFEST = "manifest.json"
MEMBER = "state.bin"


class ColdVault:
    """Plugin de demote/promote do cofre v4 para `/kvslots-cold` (flag OFF por padrao)."""

    def __init__(self, cfg: Any, hot_dir: str, *, clock=time.time) -> None:
        self.cfg = cfg
        self.hot_dir = Path(hot_dir) if hot_dir else None
        self.root = Path(str(getattr(cfg, "dir", "") or "")) if getattr(cfg, "dir", "") else None
        self.clock = clock
        self.enabled = bool(getattr(cfg, "enabled", False))
        self.cap_bytes = int(getattr(cfg, "cap_bytes", 0) or 0)
        self.ttl_s = float(getattr(cfg, "ttl_s", 0.0) or 0.0)
        self.verify_async = bool(getattr(cfg, "verify_async", True))
        self.last_error = ""
        self.demotions = 0
        self.promotions = 0
        self.failures = 0
        self.quarantines = 0
        self.expired = 0
        self._q: queue.Queue = queue.Queue()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._done: list[dict] = []
        self._inflight: dict[str, dict] = {}
        self._pending_bytes = 0
        self._recovered = False
        self._stopped = False

    # -- ciclo de vida -------------------------------------------------
    def active(self) -> bool:
        return bool(self.enabled and self.root is not None)

    def start(self) -> None:
        """Sobe a thread da copia e reconcilia o estado do ledger com o filesystem."""
        if not self.active():
            return
        self.recover()
        self._ensure_thread()

    def _ensure_thread(self) -> None:
        if not self.active() or self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name="pool-vault-cold",
                                        daemon=True)
        self._thread.start()

    def close(self, timeout: float = 5.0) -> None:
        """Fecha a thread; copias em voo terminam (o ledger fica consistente)."""
        self._stopped = True
        self._q.put(None)
        thread = self._thread
        if thread is not None:
            thread.join(timeout)
        self._thread = None

    def wait_idle(self, timeout: float = 10.0) -> bool:
        """Espera as copias pendentes (teste/shutdown). True = nada em voo."""
        deadline = time.monotonic() + max(0.0, float(timeout))
        while time.monotonic() < deadline:
            with self._lock:
                if not self._inflight:
                    return True
            time.sleep(0.01)
        with self._lock:
            return not self._inflight

    # -- ledger --------------------------------------------------------
    @property
    def ledger(self) -> Path | None:
        return None if self.root is None else self.root / "index.sqlite3"

    @contextmanager
    def _db(self):
        if self.root is None:
            raise OSError("cold vault sem diretorio")
        self.root.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(self.ledger, timeout=5, isolation_level="IMMEDIATE")
        db.row_factory = sqlite3.Row
        try:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA synchronous=FULL")
            db.execute("""CREATE TABLE IF NOT EXISTS generations (
                generation TEXT PRIMARY KEY, hot_name TEXT NOT NULL, sid TEXT NOT NULL,
                size INTEGER NOT NULL, sha256 TEXT NOT NULL DEFAULT '',
                state TEXT NOT NULL, reason TEXT NOT NULL DEFAULT '',
                created REAL NOT NULL, verified REAL NOT NULL DEFAULT 0,
                error TEXT NOT NULL DEFAULT '')""")
            db.execute("CREATE INDEX IF NOT EXISTS generations_hot ON generations(hot_name)")
            try:
                yield db
            except BaseException:
                db.rollback()
                raise
            else:
                db.commit()
        finally:
            db.close()

    def _fail(self, action: str, exc: BaseException) -> None:
        self.last_error = f"{action}: {type(exc).__name__}: {exc}"
        self.failures += 1
        log.warning("vaultcold: %s falhou (%s); cofre segue com o unlink()", action,
                    self.last_error)

    def _row(self, generation: str) -> dict | None:
        try:
            with self._db() as db:
                row = db.execute("SELECT * FROM generations WHERE generation=?",
                                 (str(generation),)).fetchone()
            return dict(row) if row else None
        except (sqlite3.Error, OSError) as exc:
            self._fail("read", exc)
            return None

    def _ledger_exists(self) -> bool:
        return bool(self.active() and self.ledger is not None and self.ledger.exists())

    def _row_for_hot(self, hot_name: str) -> dict | None:
        if not self._ledger_exists():
            return None
        try:
            with self._db() as db:
                row = db.execute(
                    "SELECT * FROM generations WHERE hot_name=? AND state IN (?,?) "
                    "ORDER BY created DESC LIMIT 1", (str(hot_name), COPYING, READY)).fetchone()
            return dict(row) if row else None
        except (sqlite3.Error, OSError) as exc:
            self._fail("read", exc)
            return None

    @staticmethod
    def _ref(row: dict) -> dict:
        return {"generation": row["generation"], "file": MEMBER, "size": int(row["size"]),
                "sha256": row["sha256"] or "", "hot": row["hot_name"],
                "sid": row["sid"], "state": row["state"]}

    # -- superficie consultada pelo cofre ------------------------------
    def owns(self, name: str) -> bool:
        """True se o nome quente pertence a uma geracao fria (viva ou em copia).

        `snapshots.missing_snapshot` consulta `owns` antes de olhar os diretorios quentes:
        um arquivo demovido **nao** esta' ausente, so' mudou de tier.
        """
        if not self.active() or not isinstance(name, str) or not name:
            return False
        return self._row_for_hot(name) is not None

    def missing(self, name: str) -> bool:
        """Contrato de `snapshots.missing_snapshot`: True = nao existe (nem quente, nem frio)."""
        return not self.owns(name)

    # -- demote --------------------------------------------------------
    def demote(self, rec: Any, path: Path | None, reason: str) -> dict | str | None:
        """Reserva a copia do snapshot para o frio.

        * dict  -> geracao ja' pronta: o chamador pode liberar o tmpfs **agora**;
        * `DEFERRED` -> copia em voo: o chamador **nao** apaga o arquivo quente;
        * None  -> nao demove (flag off, privado, arquivo ausente, sem teto/espaco): cai no
          `unlink()` de hoje.
        """
        if not self.active():
            return None
        sid = str(getattr(rec, "session_id", "") or "")
        if not sid or path is None:
            return None
        if bool(getattr(rec, "no_kv_persist", False)):
            return None                      # KV privado nunca vai para o disco
        hot_name = Path(path).name
        existing = self._row_for_hot(hot_name)
        if existing is not None:
            if existing["state"] == READY:
                return self._ref(existing)   # copia da varredura anterior: so' liberar
            return DEFERRED                  # copia em voo
        try:
            size = int(Path(path).stat().st_size)
        except OSError:
            return None
        if size <= 0:
            return None
        if self.cap_bytes > 0 and size > self.cap_bytes:
            return None                      # uma sessao maior que o teto inteiro
        if self.cap_bytes > 0 and self._bytes_used() + self._pending_bytes + size > self.cap_bytes:
            self.expire()
            if self._bytes_used() + self._pending_bytes + size > self.cap_bytes:
                log.info("vaultcold: teto do frio atingido (%d + %d > %d); %s cai no unlink()",
                         self._bytes_used(), size, self.cap_bytes, sid)
                return None
        generation = "v1-%s" % uuid.uuid4().hex
        now = float(self.clock())
        try:
            with self._db() as db:
                db.execute("INSERT INTO generations(generation,hot_name,sid,size,sha256,state,"
                           "reason,created) VALUES(?,?,?,?,?,?,?,?)",
                           (generation, hot_name, sid, size, "", COPYING, str(reason), now))
        except (sqlite3.Error, OSError) as exc:
            self._fail("claim", exc)
            return None
        with self._lock:
            self._inflight[generation] = {"sid": sid, "hot": hot_name, "size": size,
                                          "reason": str(reason)}
            self._pending_bytes += size
        self._q.put({"generation": generation, "source": str(path), "sid": sid,
                     "hot": hot_name, "size": size, "reason": str(reason)})
        self._ensure_thread()
        return DEFERRED

    def _run(self) -> None:
        while True:
            job = self._q.get()
            if job is None:
                self._q.task_done()
                break
            try:
                self._copy(job)
            except Exception as exc:              # noqa: BLE001 - a thread nunca morre
                self._fail("copy", exc)
                self._finish(job["generation"], ok=False, error=str(exc))
            finally:
                self._q.task_done()
            if self._stopped:
                break

    def _copy(self, job: dict) -> None:
        generation, source = job["generation"], Path(job["source"])
        stage = self.root / (".stage-" + generation)
        try:
            stage.mkdir(parents=True, exist_ok=True)
            target = stage / MEMBER
            with open(source, "rb") as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst, length=4 * 1024 * 1024)
                dst.flush()
                os.fsync(dst.fileno())
            size = int(target.stat().st_size)
            if size != int(job["size"]):
                raise OSError("tamanho copiado %d != origem %d" % (size, job["size"]))
            manifest = {"generation": generation, "member": MEMBER, "size": size,
                        "sid": job["sid"], "hot": job["hot"], "reason": job["reason"],
                        "created": float(self.clock()), "format": "vault-v4/1"}
            with open(stage / MANIFEST, "w", encoding="utf-8") as fh:
                json.dump(manifest, fh, sort_keys=True)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(stage, self.root / generation)      # publicacao atomica do diretorio
            with self._db() as db:
                db.execute("UPDATE generations SET state=?, size=? WHERE generation=?",
                           (READY, size, generation))
            sha = ""
            if self.verify_async:
                # sha256 fora do caminho quente (t1782): a promocao compara esse valor.
                sha = _sha256(self.root / generation / MEMBER)
            with self._db() as db:
                db.execute("UPDATE generations SET sha256=?, verified=? WHERE generation=?",
                           (sha, float(self.clock()), generation))
            with self._lock:
                info = self._inflight.pop(generation, None)
                self._pending_bytes = max(0, self._pending_bytes - int(job["size"]))
            self.demotions += 1
            ref = {"generation": generation, "file": MEMBER, "size": size, "sha256": sha,
                   "hot": job["hot"], "sid": job["sid"], "state": READY,
                   "reason": job["reason"], "bytes": size}
            with self._lock:
                self._done.append({"ok": True, "ref": ref, "sid": job["sid"],
                                   "hot": job["hot"], "reason": job["reason"]})
            log.info("vaultcold: %s demovida para %s (%d bytes, %s)", job["sid"],
                     generation, size, job["reason"])
        except Exception as exc:                  # noqa: BLE001 - falha vira fallback
            self._fail("copy", exc)
            self._finish(job["generation"], ok=False, error=str(exc),
                         sid=job["sid"], hot=job["hot"], reason=job["reason"],
                         size=int(job["size"]))
            shutil.rmtree(stage, ignore_errors=True)

    def _finish(self, generation: str, *, ok: bool, error: str = "", **extra) -> None:
        """Marca a geracao como falha e reporta (o quente continua onde estava)."""
        try:
            with self._db() as db:
                db.execute("UPDATE generations SET state=?, error=? WHERE generation=?",
                           (FAILED, error[:500], generation))
        except (sqlite3.Error, OSError) as exc:
            self._fail("mark_failed", exc)
        with self._lock:
            info = self._inflight.pop(generation, None)
        if info is not None:
            with self._lock:
                self._pending_bytes = max(0, self._pending_bytes - int(info.get("size") or 0))
        with self._lock:
            self._done.append({"ok": False, "ref": None, "error": error,
                               "generation": generation,
                               "sid": extra.get("sid") or (info or {}).get("sid", ""),
                               "hot": extra.get("hot") or (info or {}).get("hot", ""),
                               "reason": extra.get("reason") or (info or {}).get("reason", ""),
                               "size": int(extra.get("size") or (info or {}).get("size") or 0)})

    def drain(self) -> list[dict]:
        """Conclusoes pendentes desde a ultima drenagem (chamado pelo `sweep_vault`)."""
        with self._lock:
            done, self._done = self._done, []
        return done

    # -- promote -------------------------------------------------------
    def promote(self, rec: Any) -> dict | None:
        """Materializa a copia fria no tmpfs e **remove** a copia fria (o KV vive num lugar).

        Verify O(1) (`stat` de tamanho) antes da copia e sha256 durante a copia contra o
        digest assincrono. Divergencia = quarentena + `None` (a sessao cai no prefill, nunca
        restaura bytes errados). Roda fora do event loop (`asyncio.to_thread` no chamador).
        """
        if not self.active() or self.hot_dir is None:
            return None
        ref = getattr(rec, "v4_cold", None)
        if not isinstance(ref, dict) or not ref.get("generation"):
            return None
        generation = str(ref["generation"])
        row = self._row(generation)
        if row is None or row["state"] != READY:
            return None
        src = self.root / generation / MEMBER
        size = int(row["size"])
        try:
            if int(src.stat().st_size) != size:
                raise OSError("tamanho frio diverge do ledger")
        except OSError as exc:
            self._quarantine(generation, "stat: %s" % exc)
            return None
        self.hot_dir.mkdir(parents=True, exist_ok=True)
        target = self.hot_dir / snaps.cold_unit_filename(generation)
        digest = hashlib.sha256()
        try:
            with open(src, "rb") as fh, open(target, "wb") as out:
                while True:
                    chunk = fh.read(4 * 1024 * 1024)
                    if not chunk:
                        break
                    digest.update(chunk)
                    out.write(chunk)
                out.flush()
                os.fsync(out.fileno())
            if int(target.stat().st_size) != size:
                raise OSError("tamanho promovido diverge do ledger")
            expected = row["sha256"] or ""
            if expected and digest.hexdigest() != expected:
                raise OSError("sha256 divergente na promocao")
        except Exception as exc:                  # noqa: BLE001 - corrupcao vira quarentena
            self._quarantine(generation, "promote: %s" % exc)
            try:
                target.unlink()
            except OSError:
                pass
            return None
        # O KV volta ao tmpfs: a copia fria deixa de ser necessaria (sem duplicar bytes).
        self.drop({"generation": generation})
        self.promotions += 1
        return {"filename": target.name, "session_id": str(getattr(rec, "session_id", "")),
                "bytes": size, "generation": generation,
                "tokens": int(getattr(rec, "tokens", 0) or 0)}

    def _quarantine(self, generation: str, why: str) -> None:
        """Move a geracao suspeita para `.quarantine/` e marca no ledger (nunca restaura)."""
        self.quarantines += 1
        self.failures += 1
        self.last_error = "quarantine: %s" % why
        log.error("vaultcold: geracao %s em QUARENTENA (%s)", generation, why)
        try:
            dest = self.root / ".quarantine" / generation
            dest.parent.mkdir(parents=True, exist_ok=True)
            if (self.root / generation).exists():
                os.replace(self.root / generation, dest)
            with self._db() as db:
                db.execute("UPDATE generations SET state=?, error=? WHERE generation=?",
                           (QUARANTINED, why[:500], generation))
        except (OSError, sqlite3.Error) as exc:
            self._fail("quarantine", exc)

    # -- expiracao / remocao -------------------------------------------
    def drop(self, ref: Any) -> None:
        """Remove a geracao fria (promocao concluida, expiracao, sessao descartada)."""
        if not isinstance(ref, dict) or not ref.get("generation"):
            return
        generation = str(ref["generation"])
        shutil.rmtree(self.root / generation, ignore_errors=True)
        try:
            with self._db() as db:
                db.execute("DELETE FROM generations WHERE generation=?", (generation,))
        except (sqlite3.Error, OSError) as exc:
            self._fail("drop", exc)

    def drop_session(self, session_id: str) -> int:
        """Remove todas as geracoes de uma sessao (privacidade/TTL). Devolve quantas."""
        if not self.active():
            return 0
        try:
            with self._db() as db:
                rows = db.execute("SELECT generation FROM generations WHERE sid=?",
                                  (str(session_id),)).fetchall()
        except (sqlite3.Error, OSError) as exc:
            self._fail("drop_session", exc)
            return 0
        for row in rows:
            self.drop({"generation": row["generation"]})
        return len(rows)

    def expire(self, now: float | None = None) -> dict:
        """TTL do frio: apaga **so'** o expirado (nunca por pressao). Nunca levanta."""
        out = {"removed": 0, "bytes": 0}
        if not self.active() or self.ttl_s <= 0:
            return out
        now = float(self.clock()) if now is None else float(now)
        try:
            with self._db() as db:
                rows = db.execute("SELECT generation,size,created FROM generations "
                                  "WHERE state=?", (READY,)).fetchall()
        except (sqlite3.Error, OSError) as exc:
            self._fail("expire", exc)
            return out
        for row in rows:
            if now - float(row["created"]) < self.ttl_s:
                continue
            self.drop({"generation": row["generation"]})
            out["removed"] += 1
            out["bytes"] += int(row["size"])
        if out["removed"]:
            self.expired += out["removed"]
            log.info("vaultcold: TTL apagou %d geracao(oes) (%d bytes)", out["removed"],
                     out["bytes"])
        return out

    # -- reconciliacao do boot -----------------------------------------
    def recover(self) -> None:
        """Reconcilia ledger x filesystem antes de o cofre usar o frio.

        * staging `.stage-*` de copia interrompida sai (a origem quente nunca foi apagada);
        * linha `copying` sem diretorio publicado volta a `failed`;
        * linha `ready` sem `state.bin` sai do ledger (a poda do indice do cofre limpa a
          sessao correspondente);
        * diretorio publicado sem linha no ledger NAO e' apagado (nao ha' prova de que
          deixou de ser KV de alguem) — so' e' reportado no log.
        """
        out = {"staged": 0, "failed": 0, "lost": 0, "orphan_dirs": 0}
        if not self.active():
            self._recovered = True
            return
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            for stage in self.root.glob(".stage-*"):
                shutil.rmtree(stage, ignore_errors=True)
                out["staged"] += 1
            with self._db() as db:
                rows = db.execute("SELECT generation,state FROM generations").fetchall()
                known = set()
                for row in rows:
                    generation, state = row["generation"], row["state"]
                    known.add(generation)
                    if state == COPYING:
                        db.execute("UPDATE generations SET state=?, error=? WHERE generation=?",
                                   (FAILED, "restart durante a copia", generation))
                        out["failed"] += 1
                    elif state == READY and not (self.root / generation / MEMBER).exists():
                        db.execute("DELETE FROM generations WHERE generation=?", (generation,))
                        out["lost"] += 1
                        log.warning("vaultcold: geracao %s sem arquivo; linha do ledger "
                                    "descartada (a sessao cai no prefill)", generation)
            for path in self.root.iterdir():
                if not path.is_dir() or path.name.startswith(".") or path.name in known:
                    continue
                out["orphan_dirs"] += 1
                log.warning("vaultcold: diretorio %s sem linha no ledger; preservado (sem "
                            "prova de descarte)", path.name)
        except (OSError, sqlite3.Error) as exc:
            self._fail("recover", exc)
        self._recovered = True
        if any(out.values()):
            log.info("vaultcold: recover %s", out)

    # -- retrato -------------------------------------------------------
    def _bytes_used(self) -> int:
        if not self._ledger_exists():
            return 0
        try:
            with self._db() as db:
                row = db.execute("SELECT COALESCE(SUM(size),0) AS b FROM generations "
                                 "WHERE state=?", (READY,)).fetchone()
            return int(row["b"] or 0)
        except (sqlite3.Error, OSError) as exc:
            self._fail("bytes_used", exc)
            return 0

    def stats(self) -> dict:
        generations = quarantined = failed = 0
        if not self._ledger_exists():
            return {
                "enabled": bool(self.enabled),
                "dir": str(self.root) if self.root is not None else "",
                "cap_bytes": int(self.cap_bytes),
                "ttl_s": float(self.ttl_s),
                "bytes": 0, "pending_bytes": int(self._pending_bytes), "generations": 0,
                "quarantined": 0, "failed": 0, "demotions": int(self.demotions),
                "promotions": int(self.promotions), "expired": int(self.expired),
                "failures": int(self.failures), "recovered": bool(self._recovered),
                "last_error": self.last_error,
            }
        try:
            with self._db() as db:
                for row in db.execute("SELECT state, COUNT(*) AS n FROM generations "
                                      "GROUP BY state").fetchall():
                    if row["state"] == READY:
                        generations = int(row["n"])
                    elif row["state"] == QUARANTINED:
                        quarantined = int(row["n"])
                    elif row["state"] == FAILED:
                        failed = int(row["n"])
        except (sqlite3.Error, OSError) as exc:
            self._fail("stats", exc)
        return {
            "enabled": bool(self.enabled),
            "dir": str(self.root) if self.root is not None else "",
            "cap_bytes": int(self.cap_bytes),
            "ttl_s": float(self.ttl_s),
            "bytes": self._bytes_used() if self.active() else 0,
            "pending_bytes": int(self._pending_bytes),
            "generations": generations,
            "quarantined": quarantined,
            "failed": failed,
            "demotions": int(self.demotions),
            "promotions": int(self.promotions),
            "expired": int(self.expired),
            "failures": int(self.failures),
            "recovered": bool(self._recovered),
            "last_error": self.last_error,
        }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(4 * 1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()
