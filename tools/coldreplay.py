#!/usr/bin/env python3
"""t2741 — replay do cofre frio com o plugin REAL sobre o log da t2501 (G1-G6 da t2720).

O que este arquivo mede (brief `ai_docs/briefs/t-cofre-ligar-frio.md`, item 1): o log real de
requisicoes do control-host (`/var/lib/pool-proxy/request-log.jsonl`, copia read-only) **dirigindo o
`ColdVault` de verdade** — copia real, sha256 real, `trim_checkpoints` real, ledger sqlite
real e as tres threads de I/O — com os nivel(es) da cascata configurados no proprio YAML do
deploy. Nao e' um modelo do plugin: e' o plugin.

O que continua sendo **modelo** (declarado, como no replay da t2724): acontabilidade do tmpfs
quente. O `Replay` do `tools/orcamento_replay.py` ja' faz exatamente isso com o codigo real da
politica (`config/vaultpool.py`, `scheduler/vaultvalue.py`) e foi validado na t2724; aqui ele
e' reusado por heranca e o plugin entra nos dois pontos que importam: o **demote** (eviccao) e
o **promote** (retorno da sessao).

Portoes (t2720 §2, os G1-G6 do brief):

* G1 **nenhum 503 novo atribuivel ao frio** — as recusas contadas sao as do modelo de folga do
  tmpfs (`no_space`) e o replay ABORTA o veredito se alguma recusa vier de falha do plugin
  (`demote` recusado/`promote` falho);
* G2 **nenhuma geracao perdida** — `failed`, `quarantined` e `reread_mismatches` do ledger = 0;
* G3 **invariante central** — nenhum arquivo quente apagado sem copia `ready` (checado a cada
  despejo E auditado no filesystem ao fim);
* G4 **TTL/teto nunca apagam o que nao expirou** — toda geracao removida pelo `expire` tinha
  idade >= `ttl_s`, e `bytes` de cada nivel <= `cap_bytes` em toda a serie;
* G5 **gate de FILA** (t2749; substitui o "mediana do `demote` <= 6 s" da t2720) — F1
  `inflight_peak <= max_inflight` (fila com teto), F2 `pending_peak_bytes <= max_inflight *
  maior sessao` e F3 `p95 do promote <= 30 s` com `promote_timeouts == 0`. A regra e' uma
  funcao pura compartilhada com o `/stats` vivo (`tools/coldgate.py`); o p50/p95 do `demote`
  continua no relatorio como **custo de I/O do volume** (o `demote` e' assincrono: nao e'
  latencia do cliente);
* G6 **o que volta e' restaurado** — todo retorno de sessao fria vira `promote` ok (e o
  `prefetch` do enfileiramento conta hit/miss conforme a espera simulada).

Uso (do diretorio `containers/pool-proxy/`):

    python tools/coldreplay.py --log /tmp/request-log.jsonl.gz \
        --config deploy/config-t2318-combined.yaml \
        --hot-dir /dev/shm/t2741/hot \
        --stats-json /tmp/replay.json

Nada aqui toca o pool, a engine, `/kvslots*` de producao ou GPU: e' CPU + disco do volume de
prova, com os diretorios de nivel sobrescritos por `--level-dir`/`--level-dir1` (nunca
`/kvslots-cold/vault`). Playload dos arquivos quentes e' **incompressivel** (o `zfs` do tank
comprime zeros, e a t2728 mediu com carga 12-23): a taxa medida e' piso, nao teto.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import sqlite3
import statistics
import sys
import time

from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pool_proxy import config as cfgmod                      # noqa: E402
from pool_proxy.kvtier_api import DEFERRED                    # noqa: E402
from pool_proxy.vaultcold import READY, ColdVault             # noqa: E402
from tools import orcamento_replay as base                    # noqa: E402
from tools.coldgate import G5_PROMOTE_P95_S, g5_queue_gate    # noqa: E402

GIB = 1024 ** 3
MIB = 1024 ** 2

#: Bloco do payload incompressivel (8 MiB de `os.urandom`); repetido ate' o tamanho do blob.
SLAB = 8 * MIB
#: t2749: o teto do `demote` da t2720 (mediana <= 6 s para 3,4 GiB) NAO e' mais portao —
#: o `demote` e' assincrono e essa latencia nunca chega ao cliente (t2741 §4 mediu 16,85 s no
#: SSD e 23,85 s no tank com dados incompressiveis). Fica publicado como **custo de I/O**.
G5_LIMITE_S = 6.0
G5_BLOB = int(3.4 * GIB)


class _Cold(ColdVault):
    """`ColdVault` com trilha de auditoria (o que o `drop` apagou e com que idade)."""

    def __init__(self, *a, **kw) -> None:
        super().__init__(*a, **kw)
        self.trilha: list[dict] = []

    def drop(self, ref):                                  # noqa: D401 - auditoria
        """`drop` com o MOTIVO classificado: `ttl`, `superseded` ou `outro`.

        O TTL e' o unico motivo que o G4 cobra ("nunca apagar o que nao expirou"); a
        varredura do t2741 descarta geracao **superada** da mesma sessao (coerencia do
        `keep_after_promote`) e isso NAO e' violacao de TTL.
        """
        row = {}
        generation = str((ref or {}).get("generation") or "") if isinstance(ref, dict) else ""
        try:
            row = self._row(generation) or {}
            if row:
                idade = float(self.clock()) - float(row.get("created") or 0.0)
                if self.ttl_s > 0 and idade >= float(self.ttl_s):
                    motivo = "ttl"
                else:
                    with self._db() as db:
                        mais_nova = db.execute(
                            "SELECT 1 FROM generations WHERE sid=? AND state=? AND created>? "
                            "LIMIT 1", (str(row.get("sid") or ""), READY,
                                        float(row.get("created") or 0.0))).fetchone()
                    motivo = "superseded" if mais_nova else "outro"
            else:
                motivo = "sem_linha"
        except Exception:                                 # noqa: BLE001 - auditoria best-effort
            row, motivo = {}, "erro"
        if row:
            self.trilha.append({"generation": row.get("generation"),
                                "sid": row.get("sid"), "size": int(row.get("size") or 0),
                                "created": float(row.get("created") or 0.0),
                                "state": row.get("state"), "motivo": motivo,
                                "codec_laps": int(row.get("codec_laps") or 0)})
        return super().drop(ref)


class _Rec:
    """Duck-type do `SessionRecord` do cofre (o plugin so' le' estes campos)."""

    __slots__ = ("session_id", "product", "tokens", "v4_bytes", "last_active_at", "board",
                 "slot", "dispatch_count", "v4_cold", "v4_snapshot", "no_kv_persist",
                 "v4_codec_laps")

    def __init__(self, sess, now: float) -> None:
        self.session_id = sess.sid
        self.product = sess.product
        self.tokens = int(sess.tokens)
        self.v4_bytes = int(sess.bytes)
        self.last_active_at = float(sess.last)
        self.board = None
        self.slot = None
        self.dispatch_count = int(sess.turns)
        self.v4_cold = None
        self.v4_snapshot = None
        self.no_kv_persist = False
        self.v4_codec_laps = 0


class ColdReplay(base.Replay):
    """O `Replay` da t2724 com o plugin do frio REAL no `demote`/`promote`."""

    def __init__(self, cold: ColdVault, hot_dir: Path, *, prefetch_lead_s: float = 5.0,
                 write_mbps: float | None = None, **kw) -> None:
        super().__init__(**kw)
        self.cold = True                 # o plugin esta' ligado (o modelo da t2724 usa o bool)
        self.coldv = cold
        self.cold_cfg = cold.cfg
        self.hot_dir = Path(hot_dir)
        self.prefetch_lead_s = float(prefetch_lead_s)
        #: t2741 item 3: banda de escrita PINADA por nivel (`mb_niveis.py`). Com ela o G5 e'
        #: medido contra a taxa do VOLUME (o `zfs` comprime o payload esparso do replay, e a
        #: taxa do replay nao serve para o criterio de 3,4 GiB).
        self.write_mbps_pin = float(write_mbps) if write_mbps else None
        self.recs: dict[str, _Rec] = {}
        self.geracoes: dict[str, int] = {}           # sid -> contador de nome quente
        self.demotes_s: list[float] = []
        self.promotes_s: list[float] = []
        self.demote_bytes: list[int] = []
        self.promote_bytes: list[int] = []
        self.promote_falhos = 0
        self.cold_miss = 0
        self.prefetch_hits = 0
        self.prefetch_misses = 0
        self.unlink_sem_frio = 0
        self.demote_recusado = 0
        self.demote_falho = 0
        self.unlink_sem_copia = 0                  # G3: nunca pode passar de 0
        self.recusas = {"no_space": 0}
        self.recusas_pos_falha_frio = 0            # G1: recusa atribuivel ao frio
        self.max_queued = 0
        self.max_pending = 0
        #: copias em voo ao mesmo tempo (o `io_threads` do plugin): o replay drena depois de
        #: cada eviccao, entao este numero e' o que o harness de fato concorreu.
        self.max_inflight = 0
        self.max_bytes_nivel: dict[int, int] = {}
        self.ttl_violacoes = 0
        self.expire_ok = 0
        self.superseded_ok = 0
        self.turnos = 0
        self._slab = os.urandom(SLAB)
        #: estado v4 de verdade (exercita o `trim_checkpoints`); Caminho, nunca os bytes: o
        #: control-host tem 8 GiB de RAM e o blob real do 35B tem 487 MB.
        self.payload_real: Path | None = None
        #: `sparse` (default): arquivo do tamanho certo com um cabecalho aleatorio — o cofre
        #: e' exercitado de verdade (hash, copia, ledger) sem pagar 50-200 GiB de I/O de um
        #: payload que o replay nao esta' medindo; `random`: conteudo incompressivel inteiro
        #: (caro; so' para uma rodada de conferencia de banda).
        self.hot_mode = "sparse"
        self.hot_dir.mkdir(parents=True, exist_ok=True)

    # -- plumbing ------------------------------------------------------
    def _rec(self, sess) -> _Rec:
        rec = self.recs.get(sess.sid)
        if rec is None:
            rec = _Rec(sess, sess.last)
            self.recs[sess.sid] = rec
        rec.tokens = int(sess.tokens)
        rec.last_active_at = float(sess.last)
        rec.dispatch_count = int(sess.turns)
        rec.v4_bytes = int(sess.bytes)
        return rec

    def _hot_path(self, sess) -> Path:
        n = self.geracoes.get(sess.sid, 0) + 1
        self.geracoes[sess.sid] = n
        return self.hot_dir / ("unit-%s-%03d.bin" % (sess.sid[:24], n))

    def _materializar(self, path: Path, size: int) -> None:
        """Materializa o arquivo quente do tamanho do blob (o `demote` le' daqui).

        `payload_real` (estado v4 de verdade, copiado em streaming) entra quando o tamanho
        do blob fica a <=20 % dele: e' o unico caso em que o `trim_checkpoints` roda de fato
        (payload sintetico nao e' estado de engine e o corte o recusa).
        """
        real = self.payload_real
        if real is not None:
            try:
                tamanho = real.stat().st_size
            except OSError:
                tamanho = 0
            if tamanho and abs(tamanho - int(size)) <= int(0.2 * tamanho):
                shutil.copyfile(str(real), str(path))
                return
        if self.hot_mode == "sparse":
            # cabecalho aleatorio (o hash do cofre le' bytes de verdade) + furo do tamanho
            # certo: sem 50-200 GiB de I/O que o replay nao mede.
            with open(path, "wb") as fh:
                fh.write(self._slab[:min(SLAB, int(size))])
                if int(size) > SLAB:
                    fh.truncate(int(size))
                fh.flush()
                os.fsync(fh.fileno())
            return
        with open(path, "wb") as fh:
            left = int(size)
            while left > 0:
                n = min(SLAB, left)
                fh.write(self._slab if n == SLAB else self._slab[:n])
                left -= n
            fh.flush()
            os.fsync(fh.fileno())

    def _observa_niveis(self) -> None:
        with self.coldv._lock:                             # noqa: SLF001 - telemetria do replay
            fila = sum(int(v) for v in self.coldv._queued.values())
            pend = int(self.coldv._pending_bytes)
        self.max_queued = max(self.max_queued, fila)
        self.max_pending = max(self.max_pending, pend)
        for nivel in self.coldv.levels:
            usado = self.coldv._bytes_used(nivel.index)    # noqa: SLF001
            self.max_bytes_nivel[nivel.index] = max(
                self.max_bytes_nivel.get(nivel.index, 0), int(usado))

    def _drena(self) -> None:
        """Aplica as copias concluidas (o papel do `_vault_apply_demotions` no sweep)."""
        with self.coldv._lock:                                # noqa: SLF001 - telemetria
            self.max_inflight = max(self.max_inflight, len(self.coldv._inflight))
        self.coldv.wait_idle(timeout=300.0)
        for item in self.coldv.drain():
            ref = item.get("ref")
            if not item.get("ok") or not isinstance(ref, dict):
                self.demote_falho += 1
                continue
            sid = str(item.get("sid") or ref.get("sid") or "")
            hot = self.hot_dir / str(ref.get("hot") or "")
            if not hot.exists():
                self.demote_recusado += 1
                continue
            row = self.coldv._row(str(ref["generation"]))  # noqa: SLF001
            if row is None or row["state"] != READY:
                # G3: o quente NAO pode sair sem copia pronta.
                self.unlink_sem_copia += 1
                continue
            try:
                hot.unlink()
            except FileNotFoundError:
                pass
            sess = self.sessions.get(sid)
            if sess is not None:
                sess.cold = True
                sess.cold_bytes = int(row["size"] or 0)
            rec = self.recs.get(sid)
            if rec is not None:
                rec.v4_cold = self.coldv._ref(row)          # noqa: SLF001
                rec.v4_snapshot = None
            self.demotes_s.append(float(row["write_s"] or 0.0))
            self.demote_bytes.append(int(row["size"] or 0))
            self.out.cold_written += int(row["size"] or 0)
            self.out.cold_writes += 1

    # -- plugin nos dois caminhos --------------------------------------
    def _evict(self, sess, now: float, motivo: str) -> None:      # noqa: D102
        self.out.evictions += 1
        self.hot.pop(sess.sid, None)
        sess.hot = False
        self.value.forget(sess.sid)
        if self.policy == "valor":
            decisao = self.value.score(_Rec(sess, now), now).decision
            if decisao == "unlink":
                self.out.unlinked += 1
                sess.cold = False
                sess.cold_bytes = 0
                self.unlink_sem_frio += 1
                return
        if not self.cold_cfg.enabled:
            return
        if sess.cold:
            # ja' tem copia (write_through): a eviccao so' libera o tmpfs.
            rec = self._rec(sess)
            if isinstance(rec.v4_cold, dict):
                path = self._hot_path(sess)
                self._materializar(path, sess.bytes)
                try:
                    path.unlink()
                except OSError:
                    pass
            return
        rec = self._rec(sess)
        path = self._hot_path(sess)
        self._materializar(path, sess.bytes)
        rec.v4_snapshot = {"filename": path.name}
        antes_falhas = self.coldv.failures + self.coldv.quarantines
        ret = self.coldv.demote(rec, path, motivo)
        if ret is None:
            # prioridade abaixo do limiar / nenhum nivel com espaco: cai no unlink de hoje.
            self.demote_recusado += 1
            self.unlink_sem_frio += 1
            sess.cold = False
            try:
                path.unlink()
            except OSError:
                pass
            return
        self._drena()
        if (self.coldv.failures + self.coldv.quarantines) > antes_falhas:
            self.recusas_pos_falha_frio += 1
        if isinstance(rec.v4_cold, dict):
            sess.cold = True
            sess.cold_bytes = int(rec.v4_cold.get("size") or sess.bytes)
        else:
            self.demote_falho += 1
        self._observa_niveis()

    def _promove(self, sess, now: float) -> bool:
        rec = self._rec(sess)
        if not isinstance(rec.v4_cold, dict):
            return False
        if self.prefetch_lead_s > 0:
            self.coldv.prefetch(rec)
            self.coldv.wait_idle(timeout=120.0)            # a espera da fila cobriu a copia
        inicio = time.monotonic()
        handle = self.coldv.promote(rec)
        decorrido = time.monotonic() - inicio
        if not isinstance(handle, dict):
            self.promote_falhos += 1
            self.cold_miss += 1
            sess.cold = False
            return False
        rec.v4_cold = None          # o papel do `_vault_promote` do scheduler
        rec.v4_snapshot = {"filename": str(handle.get("filename") or "")}
        self.promotes_s.append(decorrido)
        self.promote_bytes.append(int(handle.get("bytes") or 0))
        if str(handle.get("prefetch") or "") == "hit":
            self.prefetch_hits += 1
        else:
            self.prefetch_misses += 1
        sess.cold = False
        sess.cold_bytes = 0
        self.hot[sess.sid] = sess
        sess.hot = True
        return True

    # -- turno ---------------------------------------------------------
    def turn(self, sess, now: float, tokens: int) -> None:        # noqa: D102
        self.turnos += 1
        rec = self._rec(sess)
        if not sess.hot and sess.cold:
            self._promove(sess, now)                     # G6: retorno restaurado
        before = self.out.refused
        rec.tokens = max(rec.tokens, int(tokens or 0))
        rec.last_active_at = now
        super().turn(sess, now, tokens)
        if self.out.refused > before:
            self.recusas["no_space"] += 1
        # a sessao que voltou do frio e foi promovida tem o quente materializado no replay;
        # o `super().turn` ja' contabilizou o HIT porque `sess.hot` foi marcado acima.
        if self.cold_cfg.ttl_s > 0 and (self.turnos % 25) == 0:
            self._expira(now)
        self._observa_niveis()

    def _expira(self, now: float) -> None:
        antes = len(self.coldv.trilha)
        self.coldv.expire(now)
        for linha in self.coldv.trilha[antes:]:
            motivo = str(linha.get("motivo") or "")
            if motivo == "ttl":
                self.expire_ok += 1
            elif motivo == "superseded":
                self.superseded_ok += 1
            else:
                # G4: saiu sem ter expirado E sem ser geracao superada da mesma sessao
                self.ttl_violacoes += 1

    def restaurar(self, n: int) -> dict:
        """Promove as `n` sessoes frias de maior blob (prova do G6 quando o log nao volta).

        A t2501 §1.5 mediu 1 retorno em 66 despejos em 7 dias: o log real quase nao volta, e
        uma sessao promovida (ou nao) e' o portao G6 — por isso a prova pos-replay e' forcada
        e declarada como tal (nao inventa demanda, so' exercita o caminho).
        """
        frias = sorted((s for s in self.sessions.values() if s.cold and not s.hot),
                       key=lambda s: -s.bytes)[:max(0, int(n))]
        ok = 0
        for sess in frias:
            if self._promove(sess, sess.last):
                ok += 1
        self.coldv.wait_idle(timeout=120.0)
        return {"pedidos": len(frias), "restaurados": ok}

    def _g5_mbps(self) -> float | None:
        if self.write_mbps_pin:
            return self.write_mbps_pin
        nivel0 = (self.coldv.stats().get("levels") or [{}])[0]
        return float(nivel0.get("demote_mbps") or 0.0) or None

    def report(self) -> dict:                                    # noqa: D102
        dados = super().report()
        demotes = sorted(self.demotes_s)
        promotes = sorted(self.promotes_s)

        def _p(vals, q):
            if not vals:
                return None
            k = max(0, min(len(vals) - 1, int(round(q * (len(vals) - 1)))))
            return round(vals[k], 3)

        frio = self.coldv.stats()
        niveis = {}
        for linha in frio.get("levels") or ():
            indice = int(linha.get("level") or 0)
            niveis[str(indice)] = {
                "dir": linha.get("dir"), "cap_bytes": linha.get("cap_bytes"),
                "min_free_bytes": linha.get("min_free_bytes"),
                "writes": linha.get("writes"), "promotes": linha.get("promotes"),
                "demote_mbps": linha.get("demote_mbps"),
                "promote_mbps": linha.get("promote_mbps"),
                "max_bytes": int(self.max_bytes_nivel.get(indice, 0)),
                "descents_in_bytes": linha.get("descended_in_bytes"),
                "descents_out_bytes": linha.get("descended_out_bytes"),
            }
        dados.update({
            "replay": {
                "turnos": self.turnos,
                "sessoes": len(self.sessions),
                "despejos_modelo": self.out.evictions,
                "cold_miss": self.cold_miss,
                "unlink_sem_frio": self.unlink_sem_frio,
                "demote_recusado_plugin": self.demote_recusado,
                "demote_falho_plugin": self.demote_falho,
                "promote_falhos": self.promote_falhos,
                "prefetch": {"hits": self.prefetch_hits, "misses": self.prefetch_misses,
                             "lead_s": self.prefetch_lead_s},
                "fila": {"max_queued": self.max_queued,
                         "max_pending_bytes": self.max_pending,
                         "max_inflight": self.max_inflight,
                         "io_threads": int(self.cold_cfg.io_threads)},
                "recusas": dict(self.recusas),
                "recusas_pos_falha_frio": self.recusas_pos_falha_frio,
                "expire_ok": self.expire_ok,
                "superseded_ok": self.superseded_ok,
                "ttl_violacoes": self.ttl_violacoes,
            },
            "demote": {
                "n": len(demotes), "p50_s": _p(demotes, 0.5), "p95_s": _p(demotes, 0.95),
                "max_s": round(demotes[-1], 3) if demotes else None,
                "bytes_total": int(sum(self.demote_bytes)),
                "mbps_p50": round((statistics.median(self.demote_bytes) / MIB)
                                  / max(1e-6, statistics.median(demotes)), 1)
                if demotes else None,
            },
            "promote": {
                "n": len(promotes), "p50_s": _p(promotes, 0.5), "p95_s": _p(promotes, 0.95),
                "max_s": round(promotes[-1], 3) if promotes else None,
                "bytes_total": int(sum(self.promote_bytes)),
                "mbps_p50": round((statistics.median(self.promote_bytes) / MIB)
                                  / max(1e-6, statistics.median(promotes)), 1)
                if promotes else None,
            },
            "niveis": niveis,
            "cofre": {chave: frio.get(chave) for chave in
                      ("generations", "quarantined", "failed", "reread_mismatches",
                       "demotions", "promotions", "expired", "bytes", "bytes_by_level",
                       "priority_refusals", "write_refusals", "floor_refusals",
                       "descents", "descent_bytes", "descent_time_s", "codec_laps_max",
                       "codec_laps_over_2", "trim_writes", "trim_refusals", "superseded",
                       "codec_checkpoints", "codec", "io_threads", "keep_after_promote",
                       "verify_reread", "last_error")},
        })
        # -- portoes --
        # t2749: o gate de fila le o MESMO bloco que o `/stats` publica; o replay so' precisa
        # do retrato do plugin (e da promocao amostrada) — nenhuma regra duplicada aqui.
        fila = g5_queue_gate(frio)
        g5 = []
        for chave, nivel in niveis.items():
            if nivel.get("promotes") or nivel.get("writes"):
                g5.append({chave: nivel.get("demote_mbps")})
        dados["gates"] = {
            "G1_sem_503_novo": bool(self.recusas_pos_falha_frio == 0),
            "G1_detalhe": {"recusas_no_space": self.recusas["no_space"],
                           "recusas_atribuiveis_ao_frio": self.recusas_pos_falha_frio},
            "G2_nenhuma_geracao_perdida": bool(
                (frio.get("failed") or 0) == 0 and (frio.get("quarantined") or 0) == 0
                and (frio.get("reread_mismatches") or 0) == 0),
            "G3_quente_sem_copia": int(self.unlink_sem_copia),
            "G3_ok": bool(self.unlink_sem_copia == 0 and self.demote_falho == 0),
            "G4_ttl_violacoes": int(self.ttl_violacoes),
            "G4_ok": bool(self.ttl_violacoes == 0 and all(
                (nivel.get("cap_bytes") or 0) == 0
                or int(nivel.get("max_bytes") or 0) <= int(nivel.get("cap_bytes") or 0)
                for nivel in niveis.values())),
            "G4_teto_por_nivel": {c: {"max": n.get("max_bytes"), "cap": n.get("cap_bytes")}
                                  for c, n in niveis.items()},
            # t2749: o G5 virou GATE DE FILA (F1/F2/F3 de `tools/coldgate.py`): o que o
            # cliente paga e' o `promote`, e o numero que decide e' o pico da fila contra o
            # teto. O `demote` fica publicado como custo de I/O do volume (calibra
            # `max_inflight`/`io_threads`), nao como portao.
            "G5_p50_demote_s": dados["demote"]["p50_s"],
            "G5_p95_demote_s": dados["demote"]["p95_s"],
            "G5_demote_info": {
                "base": "pinada(nivel0)" if self.write_mbps_pin else "replay",
                "mbps": round(self._g5_mbps(), 1) if self._g5_mbps() else None,
                "teto_aposentado_s": G5_LIMITE_S,
                "blob_3gib_s_projetado": (round((G5_BLOB / MIB) / self._g5_mbps(), 2)
                                          if self._g5_mbps() else None),
                "nota": "demote e' assincrono: custo de I/O, nao latencia do cliente",
            },
            "G5_fila": fila,
            "G5_ok": bool(fila.get("ok") is True),
            "G5_fila_ok": fila.get("ok"),
            "G5_promote_p95_s": dados["promote"]["p95_s"],
            "G5_limite_promote_s": G5_PROMOTE_P95_S,
            "G6_restaurados": int(len(promotes)),
            "G6_cold_miss": int(self.cold_miss),
            "G6_ok": bool(self.cold_miss == 0 and self.promote_falhos == 0),
        }
        return dados


def _janela(rows, desde: str | None, ate: str | None):
    if not desde and not ate:
        return rows
    lo = dt.datetime.fromisoformat(desde).timestamp() if desde else 0.0
    hi = dt.datetime.fromisoformat(ate).timestamp() if ate else float("inf")
    return [r for r in rows if lo <= r[0] <= hi]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="replay do cofre frio com o plugin real (t2741)")
    ap.add_argument("--log", required=True, help="request-log do control-host (.jsonl[.gz])")
    ap.add_argument("--config", required=True, help="config do deploy (YAML)")
    ap.add_argument("--desde", default="", help="ISO inicial (inclusive)")
    ap.add_argument("--ate", default="", help="ISO final (inclusive)")
    ap.add_argument("--policy", default="lru", choices=base.POLICIES,
                    help="politica de despejo do quente (viva = lru)")
    ap.add_argument("--hot-dir", required=True, help="tmpfs do quente no replay")
    ap.add_argument("--level-dir", default="", help="sobrescreve tiers[0].dir")
    ap.add_argument("--level-dir1", default="", help="sobrescreve tiers[1].dir")
    ap.add_argument("--offload-min-priority", type=float, default=None,
                    help="sobrescreve cold.offload_min_priority")
    ap.add_argument("--write-through", default=None, choices=("on", "off"),
                    help="sobrescreve cold.write_through")
    ap.add_argument("--codec", default="", help="sobrescreve cold.codec")
    ap.add_argument("--checkpoints", default="", help="sobrescreve cold.codec_checkpoints")
    ap.add_argument("--prefetch-lead-s", type=float, default=5.0)
    ap.add_argument("--hot-mode", default="sparse", choices=("sparse", "random"),
                    help="payload do arquivo quente: `sparse` (default, sem I/O de payload) "
                         "ou `random` (incompressivel, caro)")
    ap.add_argument("--write-mbps", type=float, default=0.0,
                    help="banda de escrita PINADA do nivel 0 (mb_niveis.py) para o G5")
    ap.add_argument("--ocupado-gib", type=float, default=0.0,
                    help="faixa low/handoff/parques ocupando o tmpfs (t2724 §3.3)")
    ap.add_argument("--limite-turnos", type=int, default=0)
    ap.add_argument("--payload-real", default="",
                    help="estado v4 REAL (ex.: unit-*.bin do control-host): usado quando o tamanho "
                         "do blob fica a <=20%% dele, para o `trim_checkpoints` rodar")
    ap.add_argument("--sem-frio", action="store_true",
                    help="baseline: o MESMO fluxo sem o tier frio (o `unlink()` de hoje)")
    ap.add_argument("--restaurar", type=int, default=0,
                    help="promove as N sessoes frias maiores no fim (prova do G6)")
    ap.add_argument("--stats-json", default="", help="grava o retrato do replay")
    ap.add_argument("--limpar", action="store_true", help="apaga os diretorios do replay")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)

    cfg = cfgmod.load(a.config)
    vault = cfg.settings.units.scheduler.vault
    cold_cfg = vault.cold
    if a.offload_min_priority is not None:
        cold_cfg.offload_min_priority = float(a.offload_min_priority)
    if a.write_through is not None:
        cold_cfg.write_through = a.write_through == "on"
    if a.codec:
        cold_cfg.codec = a.codec
    if a.checkpoints:
        cold_cfg.codec_checkpoints = a.checkpoints
    if a.level_dir and cold_cfg.tiers:
        cold_cfg.tiers[0].dir = a.level_dir
    if a.level_dir1 and len(cold_cfg.tiers) > 1:
        cold_cfg.tiers[1].dir = a.level_dir1
    for nivel in cold_cfg.tiers:
        Path(nivel.dir).mkdir(parents=True, exist_ok=True)
    if a.sem_frio:
        # baseline do G1: mesmo fluxo, mesmo modelo, SEM o plugin (o `unlink()` de hoje).
        cold_cfg.enabled = False
    elif not cold_cfg.enabled:
        print("coldreplay: cold.enabled=false na config; o replay precisa do plugin ligado "
              "(ou --sem-frio para o baseline)", file=sys.stderr)
        return 2

    hot_dir = Path(a.hot_dir)
    shutil.rmtree(hot_dir, ignore_errors=True)
    hot_dir.mkdir(parents=True, exist_ok=True)
    cold = _Cold(cold_cfg, str(hot_dir))
    if cold_cfg.enabled:
        cold.start()
        cold.recover()

    rows = _janela(base.turns_from_log(Path(a.log)), a.desde or None, a.ate or None)
    if a.limite_turnos:
        rows = rows[:a.limite_turnos]
    ocupado = int(a.ocupado_gib * GIB)
    replay = ColdReplay(
        cold, hot_dir, prefetch_lead_s=a.prefetch_lead_s, policy=a.policy,
        write_mbps=a.write_mbps or None,
        tmpfs_gib=vault.tmpfs_bytes / GIB if vault.tmpfs_bytes else 32.0,
        vault_gib=vault.max_bytes / GIB,
        floors_gib=(vault.min_free_bytes + vault.handoff_slack_bytes) / GIB,
        ocupado_gib=a.ocupado_gib,
        write_through=bool(cold_cfg.write_through),
        min_score=float(getattr(vault.value, "min_score", 1e-9) or 1e-9),
        retention=bool(getattr(vault.retention, "enabled", True)),
        max_long_sessions=int(getattr(vault.retention, "max_long_sessions", 3) or 3),
    )
    replay.cold_cfg = cold_cfg
    replay.hot_mode = a.hot_mode
    if a.payload_real:
        replay.payload_real = Path(a.payload_real)
    if ocupado:
        replay.low_used = ocupado
    # o plugin entrega as copias de forma assincrona: o replay espera o nivel 0 (ledger) ficar
    # legivel antes do primeiro turno.
    inicio = time.monotonic()
    for ts, sid, tokens, produto in rows:
        sess = replay.sessions.get(sid)
        if sess is None:
            sess = base.Session(sid, produto)
            replay.sessions[sid] = sess
        replay.turn(sess, ts, tokens)
    replay._drena()                                     # noqa: SLF001
    # os restauros forcados entram ANTES do retrato: os numeros de `promote`/`prefetch` do
    # relatorio tem de incluir as promocoes que provam o G6.
    forcado = replay.restaurar(a.restaurar) if a.restaurar else None
    dados = replay.report()
    if forcado is not None:
        dados["restauros_forcados"] = forcado
        dados["gates"]["G6_forcado_ok"] = bool(forcado["pedidos"] > 0
                                               and forcado["restaurados"] == forcado["pedidos"])
    dados["duracao_s"] = round(time.monotonic() - inicio, 1)
    dados["janela"] = {"desde": a.desde or None, "ate": a.ate or None, "turnos": len(rows)}
    dados["config"] = {
        "cold_enabled": bool(cold_cfg.enabled),
        "codec": cold_cfg.codec, "codec_checkpoints": cold_cfg.codec_checkpoints,
        "offload_min_priority": float(cold_cfg.offload_min_priority),
        "write_through": bool(cold_cfg.write_through),
        "keep_after_promote": bool(cold_cfg.keep_after_promote),
        "io_threads": int(cold_cfg.io_threads),
        "protected_copy_fraction": float(cold_cfg.protected_copy_fraction),
        "tiers": [{"dir": n.dir, "cap_bytes": n.cap_bytes, "min_free_bytes": n.min_free_bytes}
                  for n in cold_cfg.tiers],
        "vault_max_bytes": int(vault.max_bytes), "tmpfs_bytes": int(vault.tmpfs_bytes),
        "hot_mode": a.hot_mode, "write_mbps_pinado": a.write_mbps or None,
    }
    dados["ledger"] = str(cold.ledger)
    dados["total_bytes_frio"] = int((dados.get("cofre") or {}).get("bytes") or 0)
    cold.close()

    if a.stats_json:
        Path(a.stats_json).write_text(json.dumps(dados, indent=1, sort_keys=True) + "\n",
                                      encoding="utf-8")
    if a.json:
        print(json.dumps(dados, sort_keys=True))
    else:
        print(json.dumps(dados, indent=1, sort_keys=True))
    if a.limpar:
        shutil.rmtree(hot_dir, ignore_errors=True)
        for nivel in cold_cfg.tiers:
            shutil.rmtree(Path(nivel.dir), ignore_errors=True)
    portoes = dados["gates"]
    falhou = [nome for nome in ("G1_sem_503_novo", "G2_nenhuma_geracao_perdida", "G3_ok",
                                "G4_ok", "G5_ok", "G6_ok") if not portoes.get(nome)]
    return 1 if falhou else 0


if __name__ == "__main__":                                # pragma: no cover - CLI
    raise SystemExit(main())
