"""Indice duravel do cofre de snapshots v4 (`snapshot_index`) e historico de despejos.

t2503/F-298: o indice em memoria (`SessionVault`) e' perdido no restart; este sqlite
guarda a linha de cada sessao estacionada para o boot recuperar antes da poda de orfaos.

G19/B-11 (flag `vault.index.location`, OFF por padrao): maquina de estados de Location
(`writing -> serving -> deleting`) no mesmo sqlite. Com a flag desligada nada muda; com
ela ligada, o save reserva `writing` antes de chamar a engine e confirma `serving` depois,
o boot recupera so' `serving`, reservas vencidas viram `deleting` e sao purgadas, e a
poda de orfaos protege nomes de todos os estados.

Leituras nunca criam o sqlite (o `/stats` nao pode escrever no tmpfs); uma linha antiga
sem estado (migracao) vale como `serving`. Erros de leitura/escrita caem no
comportamento anterior (`last_error`/`recovered`).
"""
from __future__ import annotations

import json
import logging
import sqlite3
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .kv import snapshot as snaps

log = logging.getLogger("pool_proxy.vaultindex")

#: Nome do arquivo do indice (dentro de `vault.index.dir` ou do diretorio de estado).
FILENAME = "pool-vault-index.sqlite3"
#: Namespace local das linhas (a tabela e' a mesma do resto do pool: `snapshot_index`).
OWNER = "${PUBLIC_VALUE_003}"
KIND = "session"

#: Estados da Location (G19/B-11). `writing` nunca e' servivel; `deleting` nao volta.
WRITING = "writing"
SERVING = "serving"
DELETING = "deleting"
ESTADOS = (WRITING, SERVING, DELETING)

#: Prazo padrao (segundos) de uma reserva `writing` sem confirmacao antes de expirar.
PRAZO_S = 600.0


@dataclass(frozen=True)
class Location:
    """Uma Location persistida (`generation` monotona por banco, `epoch` do boot)."""
    session_id: str
    generation: int
    epoch: int
    filename: str
    nbytes: int
    state: str


class VaultIndex:
    """Indice duravel das sessoes do cofre + historico de despejos (`snapshot_index`).

    `enabled` liga a escrita/recuperacao do indice; `history` liga o historico de despejos
    (independente — o historico e' barato e responde a t2501 §1: `vault.evictions` era
    `{reason: n}` do processo vivo e agregar 7 dias exigia `grep` no journal).

    `location` (G19/B-11, default OFF) liga a maquina de estados de Location; `snapshot_dir`
    e' o diretorio dos blobs quentes (o mesmo `handoff_target_dir` do scheduler), usado
    para conferir tamanho no `confirm` e para `purge`. Sem `snapshot_dir` explicito o
    diretorio do indice e' usado como fallback (testes isolados).
    """

    def __init__(self, directory: str | Path, *, enabled: bool = False, history: bool = True,
                 max_rows: int = 20000, location: bool = False,
                 snapshot_dir: str | Path = "", clock=None,
                 prazo_s: float = PRAZO_S) -> None:
        self.directory = Path(directory) if directory else None
        self.location = bool(location)
        self.enabled = bool(enabled or self.location)
        self.history = bool(history)
        self.max_rows = max(1, int(max_rows))
        self.snapshot_dir = Path(snapshot_dir) if snapshot_dir else None
        self.blob_dir = self.snapshot_dir or self.directory
        self.clock = clock if callable(clock) else time.time
        self.prazo_s = max(0.0, float(prazo_s))
        self.epoch = 0
        self.recovered = False
        self.last_error = ""
        self.reads = 0
        self.writes = 0
        #: nomes em uso pelo dono do cofre (registro vivo/save em voo): a purga pula.
        self.em_uso = None
        if self.location:
            self._location_boot()

    # -- infra ---------------------------------------------------------
    @property
    def path(self) -> Path | None:
        if self.directory is None:
            return None
        return self.directory / FILENAME

    def active(self) -> bool:
        return bool(self.directory is not None and (self.enabled or self.history))

    @contextmanager
    def _db(self):
        path = self.path
        if path is None:
            raise OSError("vault index sem diretorio")
        path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(path, timeout=5, isolation_level="IMMEDIATE")
        db.row_factory = sqlite3.Row
        try:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA synchronous=FULL")
            db.execute("""CREATE TABLE IF NOT EXISTS snapshot_index (
                owner TEXT NOT NULL, kind TEXT NOT NULL, item_key TEXT NOT NULL,
                metadata TEXT NOT NULL, result TEXT NOT NULL,
                PRIMARY KEY(owner,kind,item_key))""")
            db.execute("""CREATE TABLE IF NOT EXISTS vault_history (
                ts REAL NOT NULL, session_id TEXT NOT NULL, reason TEXT NOT NULL,
                dest TEXT NOT NULL, nbytes INTEGER NOT NULL)""")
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
        log.warning("vaultindex: %s falhou em %s (%s); caindo no comportamento anterior",
                    action, self.path, self.last_error)

    # -- Location (G19/B-11) -------------------------------------------
    def _location_tables(self, db: sqlite3.Connection) -> None:
        db.execute("""CREATE TABLE IF NOT EXISTS vault_location (
            generation INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            epoch INTEGER NOT NULL,
            filename TEXT NOT NULL,
            nbytes INTEGER NOT NULL DEFAULT 0,
            state TEXT NOT NULL,
            reserved_at REAL NOT NULL,
            metadata TEXT NOT NULL DEFAULT '{}')""")
        db.execute("CREATE UNIQUE INDEX IF NOT EXISTS vault_location_filename "
                   "ON vault_location(filename) WHERE filename <> ''")
        db.execute("CREATE TABLE IF NOT EXISTS vault_boot (epoch INTEGER NOT NULL)")

    def _location_boot(self) -> None:
        if self.path is None:
            return
        try:
            with self._db() as db:
                db.execute("BEGIN IMMEDIATE")
                self._location_tables(db)
                row = db.execute("SELECT epoch FROM vault_boot LIMIT 1").fetchone()
                self.epoch = (int(row[0]) if row is not None else 0) + 1
                db.execute("DELETE FROM vault_boot")
                db.execute("INSERT INTO vault_boot(epoch) VALUES(?)", (self.epoch,))
                self._migrate_legacy(db)
        except (sqlite3.Error, OSError) as exc:
            self._fail("location_boot", exc)

    def _migrate_legacy(self, db: sqlite3.Connection) -> None:
        """Linha antiga (sem estado) do `snapshot_index` vale como `serving`."""
        rows = db.execute("SELECT item_key, metadata FROM snapshot_index "
                          "WHERE owner=? AND kind=?", (OWNER, KIND)).fetchall()
        for row in rows:
            try:
                meta = json.loads(row["metadata"])
            except (TypeError, ValueError):
                continue
            if not isinstance(meta, dict):
                continue
            sid = str(meta.get("sid") or meta.get("session_id") or row["item_key"] or "")
            if not sid:
                continue
            filename = str(meta.get("file") or meta.get("filename") or "")
            if "state" not in meta and filename:
                # Linha escrita FORA do modo location (antes do G19 ou com a flag
                # desligada): e' mais nova que qualquer Location que sobrou, e uma reserva
                # velha com o mesmo nome levaria a purga a apagar o arquivo dela. A marca
                # `state` torna a conversao unica.
                db.execute("DELETE FROM vault_location WHERE filename=?", (filename,))
                db.execute("UPDATE vault_location SET state=? WHERE session_id=?",
                           (DELETING, sid))
                meta["state"] = SERVING
                db.execute("UPDATE snapshot_index SET metadata=? "
                           "WHERE owner=? AND kind=? AND item_key=?",
                           (json.dumps(meta, sort_keys=True), OWNER, KIND, row["item_key"]))
            elif db.execute(
                    "SELECT 1 FROM vault_location WHERE session_id=? AND filename=? LIMIT 1",
                    (sid, filename)).fetchone() is not None:
                continue
            state = str(meta.get("state") or SERVING)
            if state not in ESTADOS:
                state = SERVING
            nbytes = int(meta.get("bytes") or 0)
            reserved = float(meta.get("saved_at") or 0.0)
            try:
                db.execute(
                    "INSERT INTO vault_location(session_id,epoch,filename,nbytes,state,"
                    "reserved_at,metadata) VALUES(?,?,?,?,?,?,?)",
                    (sid, self.epoch, filename, nbytes, state, reserved,
                     json.dumps(meta, sort_keys=True)))
            except sqlite3.IntegrityError:
                continue

    def _cerca_aceita(self, db: sqlite3.Connection, loc: Location) -> bool:
        """O epoch vigente e' o do BANCO: um escritor zumbi tem o seu em memoria."""
        row = db.execute("SELECT epoch FROM vault_boot LIMIT 1").fetchone()
        return bool(row is not None and int(row[0]) == int(loc.epoch))

    def _tamanho(self, filename: str) -> int | None:
        if not filename or self.blob_dir is None:
            return None
        try:
            return int((self.blob_dir / Path(str(filename)).name).stat().st_size)
        except OSError:
            return None

    def _size_matches(self, filename: str, nbytes: int) -> bool:
        """A familia (principal + sidecars) tem pelo menos o declarado; menos e' truncado.

        O declarado pode ser o `n_written` da engine (sem cabecalho/sidecars), entao a
        igualdade exata recusaria um blob integro e a purga apagaria KV referenciado.
        """
        if self._tamanho(filename) is None:
            return False
        try:
            return snaps.size(self.blob_dir, Path(str(filename)).name) >= int(nbytes)
        except (TypeError, ValueError, OSError):
            return False

    def _write_index(self, db: sqlite3.Connection, sid: str,
                     json_meta: str | None) -> None:
        if json_meta is None:
            return
        db.execute("INSERT OR REPLACE INTO snapshot_index VALUES(?,?,?,?,?)",
                   (OWNER, KIND, sid, json_meta,
                    json.dumps({"status": "completed"}, sort_keys=True)))

    def _confirm_in_db(self, db: sqlite3.Connection, loc: Location, nbytes: int,
                       cold: bool, metadata: dict | None) -> bool:
        if not cold and not self._size_matches(loc.filename, nbytes):
            return False
        if not self._cerca_aceita(db, loc):
            return False
        nova = db.execute("SELECT MAX(generation) FROM vault_location "
                          "WHERE session_id=? AND state=?",
                          (loc.session_id, SERVING)).fetchone()[0]
        if nova is not None and int(nova) > int(loc.generation):
            return False
        json_meta = json.dumps(metadata, sort_keys=True) if metadata is not None else None
        if json_meta is not None:
            cur = db.execute("UPDATE vault_location SET state=?, nbytes=?, metadata=? "
                             "WHERE generation=? AND state=?",
                             (SERVING, int(nbytes), json_meta, loc.generation, WRITING))
        else:
            cur = db.execute("UPDATE vault_location SET state=?, nbytes=? "
                             "WHERE generation=? AND state=?",
                             (SERVING, int(nbytes), loc.generation, WRITING))
        if cur.rowcount != 1:
            return False
        db.execute("UPDATE vault_location SET state=? WHERE session_id=? AND state=? "
                   "AND generation<>?", (DELETING, loc.session_id, SERVING, loc.generation))
        self._write_index(db, loc.session_id, json_meta)
        return True

    def reservar(self, session_id: str, filename: str, *,
                 now: float | None = None) -> Location:
        """Entra em `writing` ANTES do save. `filename` e' novo a cada geracao."""
        if not self.location:
            raise ValueError("location desligada")
        sid = str(session_id or "")
        if not sid:
            raise ValueError("session_id vazio")
        if (not isinstance(filename, str) or not filename
                or Path(filename).name != filename
                or "/" in filename or "\\" in filename):
            raise ValueError(f"nome de snapshot invalido: {filename!r}")
        if self.path is None:
            raise OSError("vault index sem diretorio")
        t = float(self.clock() if now is None else now)
        with self._db() as db:
            cur = db.execute(
                "INSERT INTO vault_location(session_id,epoch,filename,nbytes,state,"
                "reserved_at,metadata) VALUES(?,?,?,0,?,?,'{}')",
                (sid, self.epoch, filename, WRITING, t))
            generation = int(cur.lastrowid)
        return Location(sid, generation, self.epoch, filename, 0, WRITING)

    # alias curto do contrato
    def reserve(self, session_id: str, filename: str, *,
                now: float | None = None) -> Location | None:
        if not self.location:
            return None
        return self.reservar(session_id, filename, now=now)

    def confirmar(self, loc: Location, nbytes: int,
                  metadata: dict | None = None) -> bool:
        """`writing` -> `serving`; a geracao servida anterior vira `deleting`.

        Recusa (False) quem perdeu a cerca (epoch do boot mudou), a reserva ja' expirada
        (estado nao e' mais writing), arquivo ausente/truncado e geracao mais velha que a
        ja' publicada.
        """
        if not self.location or loc is None:
            return False
        try:
            with self._db() as db:
                db.execute("BEGIN IMMEDIATE")
                ok = self._confirm_in_db(db, loc, int(nbytes), False, metadata)
                if ok:
                    self.writes += 1
                return ok
        except (sqlite3.Error, OSError) as exc:
            self._fail("confirmar", exc)
            return False

    def confirm(self, loc: Location, nbytes: int,
                metadata: dict | None = None) -> bool:
        return self.confirmar(loc, nbytes, metadata=metadata)

    def abandonar(self, session_id: str, filename: str | None = None) -> int:
        """Reserva em voo (ou a Location da sessao) vai para `deleting` sem purgar."""
        if not self.location or self._missing_file():
            return 0
        try:
            with self._db() as db:
                db.execute("BEGIN IMMEDIATE")
                if filename:
                    cur = db.execute(
                        "UPDATE vault_location SET state=? WHERE session_id=? AND "
                        "filename=? AND state<>?", (DELETING, str(session_id),
                                                    str(filename), DELETING))
                else:
                    cur = db.execute(
                        "UPDATE vault_location SET state=? WHERE session_id=? AND state<>?",
                        (DELETING, str(session_id), DELETING))
                return int(cur.rowcount)
        except (sqlite3.Error, OSError) as exc:
            self._fail("abandonar", exc)
            return 0

    abandon = abandonar

    def begin_delete(self, session_id: str, filename: str | None = None) -> int:
        return self.abandonar(session_id, filename)

    def restaurar(self, session_id: str, filename: str) -> None:
        """Desfaz o `begin_delete` quando o unlink falhou: o arquivo continua em uso."""
        if not self.location or self._missing_file():
            return
        try:
            with self._db() as db:
                db.execute("UPDATE vault_location SET state=? WHERE session_id=? AND "
                           "filename=? AND state=?",
                           (SERVING, str(session_id), str(filename), DELETING))
        except (sqlite3.Error, OSError) as exc:
            self._fail("restaurar", exc)

    def apagar(self, session_id: str) -> None:
        """Toda Location da sessao vira `deleting` (inclusive reserva em voo)."""
        if not self.location or self._missing_file():
            return
        try:
            with self._db() as db:
                db.execute("BEGIN IMMEDIATE")
                db.execute("UPDATE vault_location SET state=? WHERE session_id=?",
                           (DELETING, str(session_id)))
        except (sqlite3.Error, OSError) as exc:
            self._fail("apagar", exc)

    def expirar(self, now: float | None = None) -> int:
        """Reserva sem confirmacao alem do prazo vira `deleting`."""
        if not self.location or self._missing_file():
            return 0
        t = float(self.clock() if now is None else now)
        try:
            with self._db() as db:
                db.execute("BEGIN IMMEDIATE")
                cur = db.execute(
                    "UPDATE vault_location SET state=? WHERE state=? AND reserved_at<=?",
                    (DELETING, WRITING, t - self.prazo_s))
                return int(cur.rowcount)
        except (sqlite3.Error, OSError) as exc:
            self._fail("expirar", exc)
            return 0

    expire = expirar

    def _nomes_em_uso(self) -> set[str] | None:
        """Nomes que o dono ainda aponta; None = nao deu para saber (nao purgar)."""
        if self.em_uso is None:
            return set()
        try:
            return {str(name) for name in self.em_uso()}
        except Exception as exc:             # noqa: BLE001 - na duvida nao se apaga
            self._fail("em_uso", exc)
            return None

    def purgar(self) -> int:
        """Remove arquivo e DEPOIS a linha; repetivel apos queda entre os dois.

        Arquivo que o dono ainda aponta (`em_uso`) fica, com a linha `deleting`: nunca e'
        servido pelo indice e sai numa varredura posterior, quando o registro o largar.
        """
        if not self.location or self._missing_file():
            return 0
        vivos = self._nomes_em_uso()
        if vivos is None:
            return 0
        try:
            with self._db() as db:
                rows = db.execute(
                    "SELECT generation, session_id, filename FROM vault_location "
                    "WHERE state=? ORDER BY generation", (DELETING,)).fetchall()
        except (sqlite3.Error, OSError) as exc:
            self._fail("purgar_lista", exc)
            return 0
        removidas = 0
        for row in rows:
            gen = int(row["generation"])
            sid = str(row["session_id"])
            filename = str(row["filename"] or "")
            if filename in vivos:
                continue
            if filename and self.blob_dir is not None:
                path = self.blob_dir / Path(filename).name
                try:
                    path.unlink(missing_ok=True)
                    try:
                        for extra in path.parent.glob(path.name + ".*"):
                            extra.unlink(missing_ok=True)
                    except OSError:
                        pass
                except OSError:
                    continue          # fica `deleting`, nao servida, para a proxima varredura
            try:
                with self._db() as db:
                    db.execute("DELETE FROM vault_location WHERE generation=? AND state=?",
                               (gen, DELETING))
                    left = db.execute(
                        "SELECT 1 FROM vault_location WHERE session_id=? AND state<>? LIMIT 1",
                        (sid, DELETING)).fetchone()
                    if left is None:
                        db.execute("DELETE FROM snapshot_index WHERE owner=? AND kind=? "
                                   "AND item_key=?", (OWNER, KIND, sid))
                removidas += 1
            except (sqlite3.Error, OSError) as exc:
                self._fail("purgar", exc)
        return removidas

    purge = purgar

    def reap(self, now: float | None = None) -> int:
        """Expira reservas vencidas e purga todo `deleting`; devolve linhas removidas."""
        self.expirar(now=now)
        return self.purgar()

    def _linhas(self, where: str = "", args: tuple = ()) -> list[Location]:
        if not self.location or self._missing_file():
            return []
        try:
            with self._db() as db:
                rows = db.execute(
                    "SELECT session_id, generation, epoch, filename, nbytes, state "
                    f"FROM vault_location {where} ORDER BY generation", args).fetchall()
            return [Location(str(r[0]), int(r[1]), int(r[2]), str(r[3]),
                             int(r[4]), str(r[5])) for r in rows]
        except (sqlite3.Error, OSError) as exc:
            self._fail("_linhas", exc)
            return []

    def servir(self, session_id: str) -> Location | None:
        """A Location legivel da sessao, ou None (so' `serving` com arquivo valido)."""
        if not self.location:
            return None
        locs = self._linhas("WHERE session_id=? AND state=?",
                            (str(session_id), SERVING))
        for loc in reversed(locs):
            if loc.filename and self._size_matches(loc.filename, loc.nbytes):
                return loc
        return None

    serve = servir

    def protegidos(self) -> set[str]:
        """Nomes que a poda de orfaos nao pode apagar: os de qualquer estado."""
        return self.names()

    protected_names = protegidos

    def contagem(self) -> dict[str, int]:
        """Metrica por estado; os tres estados sempre presentes."""
        out = {state: 0 for state in ESTADOS}
        if not self.location or self._missing_file():
            return out
        try:
            with self._db() as db:
                data = db.execute("SELECT state, COUNT(*) AS n FROM vault_location "
                                  "GROUP BY state").fetchall()
            for row in data:
                state = str(row["state"])
                if state in out:
                    out[state] += int(row["n"])
            return out
        except (sqlite3.Error, OSError) as exc:
            self._fail("contagem", exc)
            return out

    counts = contagem

    def _location_put(self, sid: str, filename: str, cold: bool, nbytes: int,
                      metadata: dict, now: float | None) -> bool:
        json_meta = json.dumps(metadata, sort_keys=True)
        try:
            with self._db() as db:
                db.execute("BEGIN IMMEDIATE")
                pending = db.execute(
                    "SELECT generation, session_id, epoch, filename, nbytes, state "
                    "FROM vault_location WHERE session_id=? AND filename=? AND state=? "
                    "ORDER BY generation DESC LIMIT 1",
                    (sid, filename, WRITING)).fetchone()
                if pending is not None:
                    loc = Location(str(pending["session_id"]), int(pending["generation"]),
                                   int(pending["epoch"]), str(pending["filename"]),
                                   int(pending["nbytes"]), str(pending["state"]))
                    ok = self._confirm_in_db(db, loc, nbytes, cold, metadata)
                    if ok:
                        self.writes += 1
                    return ok
                if not cold and self._tamanho(filename) is None:
                    return False          # sem arquivo (reserva purgada): nada a servir
                epoch_row = db.execute("SELECT epoch FROM vault_boot LIMIT 1").fetchone()
                if epoch_row is None or int(epoch_row[0]) != int(self.epoch):
                    return False
                if filename:
                    db.execute("DELETE FROM vault_location WHERE filename=? AND state=?",
                               (filename, DELETING))
                cur = db.execute(
                    "UPDATE vault_location SET metadata=?, nbytes=?, epoch=? "
                    "WHERE session_id=? AND filename=? AND state=?",
                    (json_meta, int(nbytes), self.epoch, sid, filename, SERVING))
                if cur.rowcount == 0:
                    db.execute(
                        "INSERT INTO vault_location(session_id,epoch,filename,nbytes,state,"
                        "reserved_at,metadata) VALUES(?,?,?,?,?,?,?)",
                        (sid, self.epoch, filename, int(nbytes), SERVING,
                         float(now if now is not None else self.clock()), json_meta))
                db.execute("UPDATE vault_location SET state=? WHERE session_id=? AND state=? "
                           "AND filename<>?", (DELETING, sid, SERVING, filename))
                self._write_index(db, sid, json_meta)
                self.writes += 1
                return True
        except sqlite3.IntegrityError as exc:
            self._fail("location_put", exc)
            return False
        except (sqlite3.Error, OSError) as exc:
            self._fail("location_put", exc)
            return False

    # -- escrita -------------------------------------------------------
    def put(self, rec: Any, *, now: float | None = None,
            rhythm_s: float | None = None) -> bool:
        """Grava/atualiza a linha da sessao (no-op com `enabled` OFF). Nunca levanta.

        `rhythm_s` (t2728, sugestao #2 da t2724) e' a meia-vida rapida de P(volta) medida
        para a sessao (mediana dos intervalos entre turnos x `rhythm_factor`). Fica no
        `metadata` para o boot nao zerar a cadencia de quem volta depois de um restart — sem
        isso toda sessao recuperada e' tratada como primeiro turno (meia-vida default).
        """
        if not self.enabled:
            return False
        sid = str(getattr(rec, "session_id", "") or "")
        if not sid or getattr(rec, "no_kv_persist", False):
            return False                  # KV privado nunca entra no indice duravel
        filename = ""
        snap = getattr(rec, "v4_snapshot", None)
        if isinstance(snap, dict):
            filename = str(snap.get("filename") or "")
        cold = getattr(rec, "v4_cold", None)
        if not filename and isinstance(cold, dict):
            filename = str(cold.get("hot") or "")
        if not filename and not cold:
            return False
        metadata = {
            "kind": KIND,
            "sid": sid,
            "session_id": sid,
            "product": str(getattr(rec, "product", "") or ""),
            "board": getattr(rec, "board", None),
            "slot": getattr(rec, "slot", None),
            "tokens": int(getattr(rec, "v4_snapshot_tokens", 0) or 0)
                      or int(getattr(rec, "tokens", 0) or 0),
            "last_active_at": float(getattr(rec, "last_active_at", 0.0) or 0.0),
            "file": filename,
            "bytes": int(getattr(rec, "v4_bytes", 0) or 0),
            "owner": str(getattr(rec, "v4_owner", "") or ""),
            # t2597: identidade do layout do blob gravado (proveniencia do save). Sem ela o
            # boot recuperaria a sessao sem poder provar contra que engine restaurar.
            "state_layout": str(getattr(rec, "v4_layout", "") or ""),
            "saved_at": float(now if now is not None else time.time()),
        }
        if getattr(rec, "v4_stale", False):
            metadata["stale"] = True
        if self.location:
            metadata["state"] = SERVING
        if rhythm_s is not None:
            try:
                ritmo = float(rhythm_s)
            except (TypeError, ValueError):
                ritmo = 0.0
            if ritmo > 0:
                metadata["rhythm_s"] = ritmo
        if isinstance(cold, dict):
            metadata["cold"] = {"generation": cold.get("generation", ""),
                                "size": int(cold.get("size", 0) or 0),
                                "sha256": cold.get("sha256", ""),
                                # t2741: a linhagem de codec da sessao viaja com a copia
                                # fria (o boot nao zera as voltas de quem volta).
                                "codec_laps": int(getattr(rec, "v4_codec_laps", 0) or 0)}
        # t2653/F-523: procedencia (backend/produto/familia/versao) do blob. E' o que deixa o
        # filtro do `/pool/vault/purge` funcionar DEPOIS de um restart — sem ela o boot so'
        # recuperava produto e layout.
        origin = getattr(rec, "v4_origin", None)
        if isinstance(origin, dict):
            guardado = {chave: origin[chave] for chave in
                        ("backend", "product", "family", "state_version")
                        if chave in origin}
            if guardado:
                metadata["origin"] = guardado
        if self.location:
            return self._location_put(sid, filename, bool(cold), metadata["bytes"],
                                      metadata, now)
        result = {"status": "completed"}
        try:
            with self._db() as db:
                db.execute("INSERT OR REPLACE INTO snapshot_index VALUES(?,?,?,?,?)",
                           (OWNER, KIND, sid, json.dumps(metadata, sort_keys=True),
                            json.dumps(result, sort_keys=True)))
            self.writes += 1
            return True
        except (sqlite3.Error, OSError) as exc:
            self._fail("put", exc)
            return False

    def _missing_file(self) -> bool:
        """Leituras nunca criam o sqlite (o `/stats` nao pode escrever no tmpfs)."""
        return self.path is None or not self.path.exists()

    def delete(self, session_id: str) -> None:
        """Remove a linha da sessao (o arquivo/copia tem outro dono). Nunca levanta."""
        if not self.enabled or self._missing_file():
            return
        if self.location:
            try:
                with self._db() as db:
                    db.execute("BEGIN IMMEDIATE")
                    # reserva `writing` e' de um save em voo: quem a confirma (ou o prazo)
                    # decide. Apaga-la aqui removeria o arquivo que a engine esta' escrevendo.
                    db.execute("UPDATE vault_location SET state=? "
                               "WHERE session_id=? AND state<>?",
                               (DELETING, str(session_id), WRITING))
                    db.execute("DELETE FROM snapshot_index WHERE owner=? AND kind=? "
                               "AND item_key=?", (OWNER, KIND, str(session_id)))
            except (sqlite3.Error, OSError) as exc:
                self._fail("delete", exc)
                return
            self.purgar()
            return
        try:
            with self._db() as db:
                db.execute("DELETE FROM snapshot_index WHERE owner=? AND kind=? AND item_key=?",
                           (OWNER, KIND, str(session_id)))
        except (sqlite3.Error, OSError) as exc:
            self._fail("delete", exc)

    # -- leitura -------------------------------------------------------
    def rows(self) -> list[dict]:
        """Linhas do indice (dicts de metadata), `[]` quando nao ha' nada/ilegivel."""
        if not self.enabled or self._missing_file():
            return []
        if self.location:
            try:
                with self._db() as db:
                    data = db.execute(
                        "SELECT session_id, filename, nbytes, state, metadata "
                        "FROM vault_location WHERE state=? ORDER BY generation DESC",
                        (SERVING,)).fetchall()
                out = []
                for row in data:
                    try:
                        meta = json.loads(row["metadata"])
                    except (TypeError, ValueError):
                        meta = {}
                    if not isinstance(meta, dict):
                        meta = {}
                    if not meta.get("sid"):
                        meta.update({
                            "kind": KIND, "sid": str(row["session_id"]),
                            "session_id": str(row["session_id"]),
                            "file": str(row["filename"]),
                            "bytes": int(row["nbytes"]),
                        })
                    meta.setdefault("state", str(row["state"]))
                    out.append(meta)
                self.reads += 1
                return out
            except (sqlite3.Error, OSError) as exc:
                self._fail("rows", exc)
                return []
        try:
            with self._db() as db:
                data = db.execute(
                    "SELECT metadata FROM snapshot_index WHERE owner=? AND kind=?",
                    (OWNER, KIND)).fetchall()
            out = []
            for row in data:
                try:
                    meta = json.loads(row["metadata"])
                except (TypeError, ValueError):
                    continue
                if isinstance(meta, dict) and meta.get("sid"):
                    out.append(meta)
            self.reads += 1
            return out
        except (sqlite3.Error, OSError) as exc:
            self._fail("rows", exc)
            return []

    def names(self) -> set[str]:
        """Nomes de arquivo citados pelo indice **inclusive** sessoes demovidas.

        E' o conjunto que a poda de orfaos do cofre tem de respeitar: uma linha do indice
        e' prova de que o arquivo (ou a copia fria dele) ainda pertence a uma sessao.
        Com `location`, protege nomes de TODOS os estados (reserva em voo inclusive).
        """
        if self.location:
            if not self.enabled or self._missing_file():
                return set()
            out: set[str] = set()
            try:
                with self._db() as db:
                    data = db.execute(
                        "SELECT DISTINCT filename FROM vault_location "
                        "WHERE filename<>''").fetchall()
                    out = {str(row[0]) for row in data if row[0]}
                    legacy = db.execute(
                        "SELECT metadata FROM snapshot_index WHERE owner=? AND kind=?",
                        (OWNER, KIND)).fetchall()
                for row in legacy:
                    try:
                        meta = json.loads(row["metadata"])
                    except (TypeError, ValueError):
                        continue
                    name = meta.get("file") if isinstance(meta, dict) else None
                    if isinstance(name, str) and name:
                        out.add(name)
                return out
            except (sqlite3.Error, OSError) as exc:
                self._fail("names", exc)
                return set()
        out = set()
        for meta in self.rows():
            name = meta.get("file")
            if isinstance(name, str) and name:
                out.add(name)
        return out

    def recover(self) -> list[dict]:
        """Le as linhas para o boot reconstruir o `SessionVault`. Marca `recovered`.

        Com `location` (G19), so' linhas `serving` voltam; reservas vencidas viram
        `deleting` e sao purgadas antes da leitura; `writing` dentro do prazo fica
        protegido em `names()` mas nunca e' recuperado.
        """
        if not self.enabled:
            self.recovered = True      # nada a recuperar: a poda segue como antes
            return []
        if self.location and not self._missing_file():
            try:
                with self._db() as db:
                    db.execute("BEGIN IMMEDIATE")
                    self._location_tables(db)
                    self._migrate_legacy(db)
            except (sqlite3.Error, OSError) as exc:
                self._fail("recover_migrate", exc)
                self.recovered = False
                return []
            self.expirar()
            self.purgar()
        rows = self.rows()
        # `rows()` engoliu o erro: distinguir vazio-de-verdade de ilegivel.
        self.recovered = not self.last_error
        if rows:
            log.info("vaultindex: %d sessao(oes) do cofre recuperada(s) de %s",
                     len(rows), self.path)
        return rows

    # -- historico de despejos -----------------------------------------
    def record_eviction(self, session_id: str, reason: str, dest: str, nbytes: int,
                        *, now: float | None = None) -> None:
        """Historico duravel por motivo (t2501 sugestao #1). Nunca levanta."""
        if not self.history:
            return
        try:
            with self._db() as db:
                db.execute("INSERT INTO vault_history(ts,session_id,reason,dest,nbytes) "
                           "VALUES(?,?,?,?,?)",
                           (float(now if now is not None else time.time()), str(session_id),
                            str(reason), str(dest), int(nbytes or 0)))
                count = db.execute("SELECT COUNT(*) FROM vault_history").fetchone()[0]
                if int(count) > self.max_rows:
                    db.execute("DELETE FROM vault_history WHERE rowid IN "
                               "(SELECT rowid FROM vault_history ORDER BY ts ASC LIMIT ?)",
                               (int(count) - self.max_rows,))
        except (sqlite3.Error, OSError) as exc:
            self._fail("record_eviction", exc)

    def eviction_totals(self) -> dict[str, dict[str, int]]:
        """Agregado `{reason: {n, bytes}}` do historico (sobrevive ao restart)."""
        if not self.history or self._missing_file():
            return {}
        try:
            with self._db() as db:
                data = db.execute(
                    "SELECT reason, COUNT(*) AS n, COALESCE(SUM(nbytes),0) AS b "
                    "FROM vault_history GROUP BY reason ORDER BY reason").fetchall()
            return {str(r["reason"]): {"n": int(r["n"]), "bytes": int(r["b"])} for r in data}
        except (sqlite3.Error, OSError) as exc:
            self._fail("eviction_totals", exc)
            return {}

    # -- retrato -------------------------------------------------------
    def stats(self) -> dict:
        out = {
            "enabled": self.enabled,
            "history": self.history,
            "path": str(self.path) if self.path is not None else "",
            "recovered": bool(self.recovered),
            "sessions": len(self.rows()) if self.enabled and not self._missing_file() else 0,
            "writes": int(self.writes),
            "reads": int(self.reads),
            "last_error": self.last_error,
        }
        if self.location:
            out["states"] = self.contagem()
        return out
