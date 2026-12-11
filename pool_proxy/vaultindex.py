"""t2503/F-298 — indice DURAVEL do cofre de snapshots v4 + historico de despejos.

O cofre (`SessionVault`) e' um dicionario em memoria: todo restart do pool esquece as
sessoes e o `prune_orphan_snapshots` apaga os `unit-*.bin` 60 s depois. A t2501 mediu o
dano: **88 snapshots em 7 dias** jogados fora pelo boot (§1.2), com 5,3 restarts/dia.

Este modulo reusa a tabela `snapshot_index` que o pool ja' tem e ja' sabe podar
(`pool_proxy.snapshots.prune_missing_indexes`, `sessions.py`) — `owner + kind + item_key +
metadata` — num sqlite proprio (`pool-vault-index.sqlite3`), **no diretorio de estado**
(disco), nao no tmpfs do cofre: o indice precisa sobreviver tambem ao remount do
`/kvslots`, e o tmpfs e' o recurso escasso que a feature alivia.

`kind` continua `'session'`: a poda por arquivo ausente que ja' existe vale para estas
linhas sem codigo novo (um indice que aponta para arquivo que sumiu e' lixo), e o plugin do
tier frio se declara dono do nome (`owns`/`missing`) para a linha **nao** ser podada
enquanto o KV estiver demovido.

Regras: nunca levanta (indice e' observacao/otimizacao), escrita atomica por transacao
(`synchronous=FULL`), e qualquer erro de leitura deixa `recovered=False` — quem chama cai
no comportamento anterior.
"""
from __future__ import annotations

import json
import logging
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

log = logging.getLogger("pool_proxy.vaultindex")

#: Nome do arquivo do indice (dentro de `vault.index.dir` ou do diretorio de estado).
FILENAME = "pool-vault-index.sqlite3"
#: Namespace local das linhas (a tabela e' a mesma do resto do pool: `snapshot_index`).
OWNER = "pool-vault"
KIND = "session"


class VaultIndex:
    """Indice duravel das sessoes do cofre + historico de despejos (`snapshot_index`).

    `enabled` liga a escrita/recuperacao do indice; `history` liga o historico de despejos
    (independente — o historico e' barato e responde a t2501 §1: `vault.evictions` era
    `{reason: n}` do processo vivo e agregar 7 dias exigia `grep` no journal).
    """

    def __init__(self, directory: str | Path, *, enabled: bool = False, history: bool = True,
                 max_rows: int = 20000) -> None:
        self.directory = Path(directory) if directory else None
        self.enabled = bool(enabled)
        self.history = bool(history)
        self.max_rows = max(1, int(max_rows))
        self.recovered = False
        self.last_error = ""
        self.reads = 0
        self.writes = 0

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
        if not sid:
            return False
        filename = ""
        snap = getattr(rec, "v4_snapshot", None)
        if isinstance(snap, dict):
            filename = str(snap.get("filename") or "")
        cold = getattr(rec, "v4_cold", None)
        if not filename and not cold:
            return False
        metadata = {
            "kind": KIND,
            "sid": sid,
            "session_id": sid,
            "product": str(getattr(rec, "product", "") or ""),
            "board": getattr(rec, "board", None),
            "slot": getattr(rec, "slot", None),
            "tokens": int(getattr(rec, "tokens", 0) or 0),
            "last_active_at": float(getattr(rec, "last_active_at", 0.0) or 0.0),
            "file": filename,
            "bytes": int(getattr(rec, "v4_bytes", 0) or 0),
            "owner": str(getattr(rec, "v4_owner", "") or ""),
            # t2597: identidade do layout do blob gravado (proveniencia do save). Sem ela o
            # boot recuperaria a sessao sem poder provar contra que engine restaurar.
            "state_layout": str(getattr(rec, "v4_layout", "") or ""),
            "saved_at": float(now if now is not None else time.time()),
        }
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
        """
        out: set[str] = set()
        for meta in self.rows():
            name = meta.get("file")
            if isinstance(name, str) and name:
                out.add(name)
        return out

    def recover(self) -> list[dict]:
        """Le as linhas para o boot reconstruir o `SessionVault`. Marca `recovered`."""
        if not self.enabled:
            self.recovered = True      # nada a recuperar: a poda segue como antes
            return []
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
        return {
            "enabled": self.enabled,
            "history": self.history,
            "path": str(self.path) if self.path is not None else "",
            "recovered": bool(self.recovered),
            "sessions": len(self.rows()) if self.enabled and not self._missing_file() else 0,
            "writes": int(self.writes),
            "reads": int(self.reads),
            "last_error": self.last_error,
        }
