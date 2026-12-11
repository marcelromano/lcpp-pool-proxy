#!/usr/bin/env python3
"""t2591 — replay offline da retencao de KV do pool-proxy (LRU atual x politica por valor).

Ferramenta de MEDICAO da politica de `pool_proxy/kvvalue.py`: reproduz o ajuste das tabelas
`RETAIN_PRIOR`/`REMAIN_PRIOR`/`IDLE_POINTS` e mede, contra o LRU que roda hoje, quantos
segundos de prefill e quantos bytes cada politica custa em 2–20 GiB de orcamento. Nao toca o
pool, a engine nem o cofre.

Entrada: o request-log do pool (`/var/lib/pool-proxy/request-log.jsonl`, JSONL, uma linha por
request finalizado). So' as linhas com `sid` (t2401) identificam sessao — sao o conjunto
replayavel. O log NAO e' versionado (e' estado do control-host): copie-o para fora do CT em
somente-leitura e passe `--log`. Uma linha por request; gzip e' aceito.

Modelo do replay (uma unica camada de storage = cofre/snapshot v4, que e' o caminho VIVO;
`kv_tiers_*`/D2 e' config morta no control-host, ver work/t2591/A-estudo.md):

  * tamanho da sessao = bytes(modelo, prefixo de pico) — o snapshot v4 nao encolhe, entao o
    high-water de `prompt_tokens` e' o tamanho honesto;
  * sessao retida  -> o turno seguinte e' HIT (sem prefill frio; sem restore na mesma camada);
  * sessao ausente -> o turno paga prefill frio do prefixo inteiro na taxa medida;
  * apos cada turno a sessao entra/atualiza no cache e a politica despeja ate' caber.

Nada aqui e' tempo de parede do pool: o replay isola **a decisao de retencao**. Roteamento por
afinidade, np/slots, swap de setup e handoff ficam de fora (limites declarados no RESULT).

Uso (do diretorio `containers/pool-proxy/`):

    # copia read-only do control-host (alias `lab host` do ssh_config; nao guarde IP aqui)
    ssh lab host 'pct exec CT-ID -- cat /var/lib/pool-proxy/request-log.jsonl'         | gzip -9 > /tmp/request-log-control-host.jsonl.gz
    python tools/kvvalue_replay.py --log /tmp/request-log-control-host.jsonl.gz --json /tmp/replay.json

Sensibilidade: `--size-scale 0.5|2.0` escala o modelo de bytes do snapshot (para mostrar que a
conclusao nao depende da ancora medida). `--budgets-gib` aceita a lista de orcamentos.
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import gzip
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
#: Sem default: o log e' estado do control-host e nao entra no repo.
DEFAULT_LOG = ""

GIB = 1024 ** 3

# --- ancoras medidas no parque (nao inventadas) -----------------------------
# t2311/J1: snapshot v4 do 35B (q8_0 KV + KV do draft MTP) = 188,5 MiB + 12 980 B/token,
# residuo zero em 5 pontos. Confere com os `unit-amd-block-35b-*` do control-host (1 044 782 344 B
# para ~65k tokens, 441 213 176 B para ~19k tokens).
SNAP_BASE = {"qwen3.6-35b": 188.5 * 1024 ** 2}
SNAP_PER_TOKEN = {"qwen3.6-35b": 12980}
# t1738/t2075: KV medido do 27B = 26 624 B/token (16 camadas de atencao, 4 KV heads, D=256,
# K q8_0 + V q4_0). Overhead fixo estimado em 192 MiB (estado GDN 147 MiB/slot + indices);
# confere com o "snapshot ~1,2 GB" observado (t2154).
SNAP_BASE["qwen3.8-27b"] = 192.0 * 1024 ** 2
SNAP_PER_TOKEN["qwen3.8-27b"] = 26624
DEFAULT_BASE = 192.0 * 1024 ** 2
DEFAULT_PER_TOKEN = 26624

# t2311/J1 (par AMD): restore 950 MB/s, save 1030 MB/s.
RESTORE_MBPS = 950.0
# TTL vivo do cofre (config-t2318-combined.yaml -> units.scheduler.vault): 6 h.
HORIZON_S = 6 * 3600.0
# janela de avaliacao: o log comeca a ter `sid` em 28/11 17:56; 60% treino / 40% teste.
TRAIN_FRAC = 0.6

PATTERNS = ("oneshot", "burst", "iterative", "growing")


SIZE_SCALE = 1.0


def size_bytes(model, tokens):
    base = SNAP_BASE.get(model, DEFAULT_BASE)
    per = SNAP_PER_TOKEN.get(model, DEFAULT_PER_TOKEN)
    return int((base + per * max(0, int(tokens))) * SIZE_SCALE)


def pattern_of(turns, deltas, prefix_tokens):
    """`oneshot` x `burst` x `iterative` x `growing` — a classificacao do dono, calibrada
    no log real do parque (3 396 requests com `sid`, 28/11–02/12).

    Medido (primeiro turno da sessao, `data.first_prefix` no JSON):
      prefixo < 2 048 tok   -> 511 sessoes, **3%** continuam   (`oneshot`)
      prefixo 2 048–8 192   ->  16 sessoes, 38% continuam
      prefixo 8 192–32 768  -> 305 sessoes, **93%** continuam  (`burst` = 1o turno de worker)
      prefixo 32 768–65 536 ->  54 sessoes, 59% continuam
    Nas sessoes com >=3 turnos o delta mediano e' **858 tok/turno** contra prefixo de 20–40k:
    o crescimento e' incremental, nao um prompt novo (`iterative`).

    A intuicao do dono ("prompt grande unico, 1–2 turnos, raramente continua") NAO descreve
    este parque: o prompt grande de 1–2 turnos e' o primeiro turno de um worker e continua
    93% das vezes. O que raramente volta e' a sessao de prompt PEQUENO (`oneshot`): 57% das
    sessoes, 3% dos turnos, ~107 GiB de snapshots no periodo.
    """
    if turns <= 2:
        return "oneshot" if prefix_tokens < 8192 else "burst"
    mean_delta = sum(deltas) / len(deltas) if deltas else 0.0
    if mean_delta <= 4096 and prefix_tokens >= 8192:
        return "iterative"
    return "growing"


def turns_bucket(n):
    if n <= 1:
        return "1"
    if n == 2:
        return "2"
    if n <= 5:
        return "3-5"
    if n <= 9:
        return "6-9"
    if n <= 19:
        return "10-19"
    return "20+"


class Hazard:
    """P(continuacao) e S(ociosidade) empiricos, ajustados SO' no treino.

    `cont[turns_b][pattern]` = P(a sessao tem >=1 turno depois deste estado), com
    suavizacao de Laplace puxada a media global.
    `gaps` = distribuicao empirica do intervalo entre turnos -> S(g) = P(gap > g).
    `p_return(idle)` = P(volta dentro do horizonte | ja' ociosa `idle`) =
    (S(idle)-S(idle+H))/S(idle) — condicional honesta da mesma distribuicao.
    """

    def __init__(self):
        self.cont = collections.defaultdict(lambda: [0, 0])
        # E[turnos restantes] por celula: uma sessao iterativa nao vale UM prefill
        # evitado, vale o numero de turnos que ainda vem.
        self.remaining = collections.defaultdict(lambda: [0.0, 0])
        self.gaps = []
        self.global_cont = [0, 0]
        self.global_remaining = [0.0, 0]
        self._n = 0

    def fit(self, samples, gaps):
        for turns_b, pattern, label, rem in samples:
            cell = self.cont[(turns_b, pattern)]
            cell[0] += int(label)
            cell[1] += 1
            self.global_cont[0] += int(label)
            self.global_cont[1] += 1
            rc = self.remaining[(turns_b, pattern)]
            rc[0] += float(rem)
            rc[1] += 1
            self.global_remaining[0] += float(rem)
            self.global_remaining[1] += 1
        self.gaps = sorted(g for g in gaps if g >= 0)
        self._n = len(self.gaps)

    def e_remaining(self, turns, pattern):
        cell = self.remaining.get((turns_bucket(turns), pattern))
        prior = (self.global_remaining[0] / self.global_remaining[1]) if self.global_remaining[1] else 1.0
        if not cell or not cell[1]:
            return max(1.0, prior)
        return max(1.0, (cell[0] + 4.0 * prior) / (cell[1] + 4.0))

    def p_cont(self, turns, pattern):
        cell = self.cont.get((turns_bucket(turns), pattern))
        prior = (self.global_cont[0] / self.global_cont[1]) if self.global_cont[1] else 0.5
        if not cell or not cell[1]:
            return max(1e-4, prior)
        alpha = 4.0 * prior
        return (cell[0] + alpha) / (cell[1] + 4.0)

    def _surv(self, g):
        """S(g) = fracao dos gaps > g (busca binaria na lista ordenada)."""
        if not self._n:
            return 0.5
        lo, hi = 0, self._n
        while lo < hi:
            mid = (lo + hi) // 2
            if self.gaps[mid] <= g:
                lo = mid + 1
            else:
                hi = mid
        return (self._n - lo) / self._n

    def p_return(self, idle_s, horizon=HORIZON_S):
        idle_s = max(0.0, float(idle_s))
        s_now = self._surv(idle_s)
        if s_now <= 1e-9:
            return 0.0
        return max(0.0, min(1.0, (s_now - self._surv(idle_s + horizon)) / s_now))


class Session:
    __slots__ = ("sid", "model", "turns", "last_ts", "prefix", "deltas", "first_ts")

    def __init__(self, sid, model, ts):
        self.sid = sid
        self.model = model
        self.turns = 0
        self.last_ts = ts
        self.first_ts = ts
        self.prefix = 0
        self.deltas = []

    def add(self, model, tokens, ts):
        if model:
            self.model = model
        if self.turns and self.prefix:
            self.deltas.append(max(0, int(tokens or 0) - self.prefix))
        self.turns += 1
        self.prefix = max(self.prefix, int(tokens or 0))
        self.last_ts = ts

    def pattern(self):
        return pattern_of(self.turns, self.deltas, self.prefix)

    def bytes(self):
        return size_bytes(self.model, self.prefix)


def load(path):
    rows = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except Exception:                        # noqa: BLE001 - linha truncada de rotacao
                continue
            if not r.get("sid") or r.get("status") != 200:
                continue
            try:
                ts = dt.datetime.fromisoformat(r["timestamp"]).timestamp()
            except Exception:                        # noqa: BLE001
                continue
            r["_ts"] = ts
            rows.append(r)
    rows.sort(key=lambda r: r["_ts"])
    return rows


def prefill_rates(rows):
    """Taxa de prefill frio MEDIDA por (modelo, backend): so' linhas com cache_n == 0.

    E' prefill real (`prompt_n`/`prompt_ms` do proprio engine), nao estimativa por parametros.
    """
    acc = collections.defaultdict(list)
    for r in rows:
        t = r.get("timings") or {}
        pn, pm, cn = t.get("prompt_n"), t.get("prompt_ms"), t.get("cache_n")
        if not pn or not pm or pm <= 0 or cn != 0:
            continue
        acc[(r.get("model"), r.get("backend"))].append(pn / (pm / 1000.0))
    med = {k: statistics.median(v) for k, v in acc.items() if v}
    by_model = collections.defaultdict(list)
    for (model, _b), v in med.items():
        by_model[model].append(v)
    for model, v in by_model.items():
        med[(model, None)] = statistics.median(v)
    if by_model:
        med[(None, None)] = statistics.median([x for v in by_model.values() for x in v])
    return med, acc


def rate_for(rate, model, backend):
    return (rate.get((model, backend)) or rate.get((model, None))
            or rate.get((None, None)) or 1000.0)


# ------------------------------------------------------------------ politicas
def score_of(hazard, it, now):
    """Score do dono: P(continuar | turnos, ociosidade, padrao) x custo_frio(s) / bytes.

    `custo_frio` = segundos de prefill que a retencao evita (prefixo / taxa medida).
    """
    p = hazard.p_cont(it["turns"], it["pattern"]) * hazard.p_return(now - it["last_ts"])
    return p * hazard.e_remaining(it["turns"], it["pattern"]) * it["cost_s"] / max(1.0, it["bytes"])


def p_return_of(hazard, it, now):
    """P(a sessao volta e vale o snapshot) — o limiar de admissao do "nao promover"."""
    return hazard.p_cont(it["turns"], it["pattern"]) * hazard.p_return(now - it["last_ts"])


class Cache:
    """Uma camada de storage com politica de despejo plugavel.

    `lru` reproduz a politica VIVA: `sweep_vault` ordena por `last_active_at` e
    `TierStore.demote_one` por `atime` do ledger — nenhuma olha tamanho, custo de
    prefill ou chance de retorno.
    """

    def __init__(self, budget, policy, hazard, admit_floor=0.0):
        self.budget = int(budget)
        self.policy = policy
        self.hazard = hazard
        # limiar de ADMISSAO: probabilidade de retorno, nao score (o score tem unidade
        # de s/byte e nao serve de limiar absoluto).
        self.admit_floor = admit_floor
        self.items = {}
        self.bytes = 0
        self.peak = 0
        self.peak_sum = 0.0
        self.samples = 0
        self.evictions = 0
        self.refused = 0
        self.refused_bytes = 0
        self.refused_sessions = set()
        self.admitted_bytes = 0        # bytes efetivamente escritos/atualizados no tier

    def contains(self, sid):
        return sid in self.items

    def _victim_key(self, kv, now):
        sid, it = kv
        if self.policy == "lru":
            return (it["last_ts"], sid)
        return (score_of(self.hazard, it, now), it["last_ts"], sid)

    def evict(self, now, protect=None):
        protect = protect or set()
        while self.items and self.bytes > self.budget:
            cands = [(sid, it) for sid, it in self.items.items() if sid not in protect]
            if not cands:
                return
            sid, _ = min(cands, key=lambda kv: self._victim_key(kv, now))
            self.bytes -= self.items.pop(sid)["bytes"]
            self.evictions += 1

    def _recount(self):
        self.bytes = sum(i["bytes"] for i in self.items.values())
        self.peak = max(self.peak, self.bytes)
        self.peak_sum += self.bytes
        self.samples += 1

    def put(self, sid, it, now):
        if self.admit_floor > 0 and p_return_of(self.hazard, it, now) < self.admit_floor:
            # "nao promover ao tier": o snapshot existe, mas nao ocupa o orcamento.
            self.refused += 1
            self.refused_bytes += it["bytes"]
            self.refused_sessions.add(sid)
            if sid in self.items:
                self.bytes -= self.items.pop(sid)["bytes"]
            self._recount()
            return
        old = self.items.get(sid)
        if old is not None:
            self.bytes -= old["bytes"]
        self.items[sid] = it
        self.bytes += it["bytes"]
        self.admitted_bytes += it["bytes"]
        self.evict(now, protect={sid})
        self._recount()


class TwoTier:
    """VRAM (hit = 0 s) + host (hit = bytes / 950 MB/s), mesma politica nas duas camadas.

    Transbordo de VRAM **demove** para o host (nunca descarta); transbordo de host despeja o
    menor score. O tier de entrada sai do proprio score: top 30% dos candidatos -> VRAM.
    """

    def __init__(self, hot_budget, host_budget, hazard, restore_mbps=RESTORE_MBPS):
        self.hot = Cache(hot_budget, "value", hazard)
        self.host = Cache(host_budget, "value", hazard)
        self.hazard = hazard
        self.restore_bps = restore_mbps * 1e6
        self.evictions = 0

    def locate(self, sid):
        if sid in self.hot.items:
            return "vram"
        if sid in self.host.items:
            return "host"
        return None

    def _threshold(self, now):
        scores = sorted(score_of(self.hazard, i, now) for i in self.host.items.values())
        if len(scores) < 4:
            return 0.0
        return scores[int(0.7 * (len(scores) - 1))]

    def put(self, sid, it, now):
        for c in (self.hot, self.host):
            old = c.items.pop(sid, None)
            if old is not None:
                c.bytes -= old["bytes"]
        target = self.hot if score_of(self.hazard, it, now) >= self._threshold(now) else self.host
        target.items[sid] = it
        target.bytes += it["bytes"]
        while self.hot.bytes > self.hot.budget and len(self.hot.items) > 1:
            sid2, item = min(((s, i) for s, i in self.hot.items.items() if s != sid),
                             key=lambda kv: (score_of(self.hazard, kv[1], now), kv[1]["last_ts"]))
            self.hot.items.pop(sid2)
            self.hot.bytes -= item["bytes"]
            prev = self.host.items.get(sid2)
            if prev is not None:
                self.host.bytes -= prev["bytes"]
            self.host.items[sid2] = item
            self.host.bytes += item["bytes"]
        while self.host.bytes > self.host.budget:
            cands = [(s, i) for s, i in self.host.items.items() if s != sid]
            if not cands:
                break
            sid2, item = min(cands, key=lambda kv: (score_of(self.hazard, kv[1], now), kv[1]["last_ts"]))
            self.host.items.pop(sid2)
            self.host.bytes -= item["bytes"]
            self.evictions += 1
        self.hot._recount()
        self.host._recount()

    @property
    def bytes(self):
        return self.hot.bytes + self.host.bytes

    def summary(self):
        return {"peak_bytes": int(self.hot.peak + self.host.peak),
                "mean_bytes": int((self.hot.peak_sum + self.host.peak_sum) / max(1, self.hot.samples)),
                "evictions": int(self.evictions + self.hot.evictions + self.host.evictions),
                "refused": 0, "refused_bytes": 0, "refused_sessions": 0,
                "admitted_bytes": self.hot.admitted_bytes + self.host.admitted_bytes,
                "retained_bytes_end": int(self.bytes),
                "vram_items_end": len(self.hot.items), "host_items_end": len(self.host.items),
                "vram_bytes_end": int(self.hot.bytes), "host_bytes_end": int(self.host.bytes)}


POLICIES = ("inf", "lru", "value", "value_noadmit", "value_2tier")


def _class_stats():
    return collections.defaultdict(lambda: {"requests": 0, "hits": 0, "cold_s": 0.0, "saved_s": 0.0})


def replay(rows, rate, hazard, budgets, tier_hot=3 * GIB, admit_floor=0.25):
    train_end = rows[0]["_ts"] + TRAIN_FRAC * (rows[-1]["_ts"] - rows[0]["_ts"])
    test = [r for r in rows if r["_ts"] >= train_end]
    distinct = len({r["sid"] for r in test})
    ideal_cold = sum((int(r.get("prompt_tokens") or 0)) / rate_for(rate, r.get("model"), r.get("backend"))
                     for r in test)
    results = {}
    for pol in POLICIES:
        for budget in budgets:
            state = {}
            if pol == "inf":
                cache = Cache(1 << 62, "lru", hazard)
            elif pol in ("lru", "value", "value_noadmit"):
                cache = Cache(budget, "lru" if pol == "lru" else "value", hazard,
                              admit_floor=(admit_floor if pol == "value_noadmit" else 0.0))
            else:
                # o tier VRAM nunca come mais de 75% do orcamento: sem isso a comparacao
                # de 2 GiB com 3 GiB de VRAM nao seria apples-to-apples.
                hot = min(tier_hot, int(0.75 * budget))
                cache = TwoTier(hot, max(0, budget - hot), hazard)
            hits = misses = 0
            cold_paid = restore_paid = saved = 0.0
            per_class = _class_stats()
            for r in test:
                sid = r["sid"]
                s = state.get(sid) or Session(sid, r.get("model"), r["_ts"])
                state[sid] = s
                model, backend = r.get("model"), r.get("backend")
                cost = (int(r.get("prompt_tokens") or 0)) / rate_for(rate, model, backend)
                c = per_class[s.pattern()]
                c["requests"] += 1
                c["cold_s"] += cost
                where = cache.locate(sid) if isinstance(cache, TwoTier) else (
                    "retained" if cache.contains(sid) else None)
                if where in ("retained", "vram"):
                    hits += 1
                    saved += cost
                    c["hits"] += 1
                    c["saved_s"] += cost
                elif where == "host":
                    hits += 1
                    nbytes = cache.host.items[sid]["bytes"]
                    rest = nbytes / cache.restore_bps
                    restore_paid += rest
                    saved += max(0.0, cost - rest)
                    c["hits"] += 1
                    c["saved_s"] += max(0.0, cost - rest)
                else:
                    misses += 1
                    cold_paid += cost
                s.add(model, r.get("prompt_tokens"), r["_ts"])
                cache.put(sid, {"bytes": s.bytes(), "last_ts": r["_ts"], "turns": s.turns,
                                "pattern": s.pattern(),
                                "cost_s": s.prefix / rate_for(rate, s.model, backend)}, r["_ts"])
            summ = cache.summary() if isinstance(cache, TwoTier) else {
                "peak_bytes": cache.peak, "mean_bytes": int(cache.peak_sum / max(1, cache.samples)),
                "evictions": cache.evictions, "refused": cache.refused,
                "refused_bytes": cache.refused_bytes,
                "refused_sessions": len(cache.refused_sessions),
                "admitted_bytes": cache.admitted_bytes,
                "retained_bytes_end": int(cache.bytes)}
            results[f"{pol}@{budget // GIB}GiB"] = {
                "policy": pol, "budget_bytes": budget, "budget_gib": budget // GIB,
                "requests": len(test), "distinct_sessions": distinct,
                "hits": hits, "misses": misses,
                "hit_rate": round(hits / max(1, len(test)), 4),
                "cold_s_paid": round(cold_paid, 1),
                "restore_s_paid": round(restore_paid, 1),
                "saved_s": round(saved, 1),
                "time_cost_s": round(cold_paid + restore_paid, 1),
                "cold_s_ideal_no_cache": round(ideal_cold, 1),
                "mean_bytes": summ["mean_bytes"], "peak_bytes": summ["peak_bytes"],
                "retained_bytes_end": summ["retained_bytes_end"],
                "evictions": summ["evictions"], "refused": summ.get("refused", 0),
                "refused_bytes": summ.get("refused_bytes", 0),
                "refused_sessions": summ.get("refused_sessions", 0),
                "admitted_bytes": summ.get("admitted_bytes", 0),
                "saved_s_per_gib": round(saved / max(1e-9, summ["mean_bytes"] / GIB), 1),
                "per_class": {k: {"requests": v["requests"], "hits": v["hits"],
                                  "cold_s": round(v["cold_s"], 1), "saved_s": round(v["saved_s"], 1)}
                              for k, v in sorted(per_class.items())},
                **{k: v for k, v in summ.items() if k.endswith("_end") or k == "refused"},
            }
    return results, test, train_end, ideal_cold


def _turns_by_session(rows):
    out = collections.defaultdict(list)
    for r in rows:
        out[r["sid"]].append((r["_ts"], r.get("model"), r.get("prompt_tokens")))
    return out


def fit(rows):
    train_end = rows[0]["_ts"] + TRAIN_FRAC * (rows[-1]["_ts"] - rows[0]["_ts"])
    train = [r for r in rows if r["_ts"] < train_end]
    samples, gaps = [], []
    last_turn = {}
    state = {}
    for r in train:
        sid = r["sid"]
        s = state.get(sid) or Session(sid, r.get("model"), r["_ts"])
        state[sid] = s
        if sid in last_turn:
            gaps.append(r["_ts"] - last_turn[sid])
        s.add(r.get("model"), r.get("prompt_tokens"), r["_ts"])
        last_turn[sid] = r["_ts"]
    for sid, ts_list in _turns_by_session(train).items():
        s = Session(sid, None, ts_list[0][0])
        for i, (ts, model, tokens) in enumerate(ts_list):
            s.add(model, tokens, ts)
            # turnos futuros dentro do horizonte (o resto e' censura a' direita)
            rem = 0
            for j in range(i + 1, len(ts_list)):
                if ts_list[j][0] - ts > HORIZON_S:
                    break
                rem += 1
            samples.append((turns_bucket(s.turns), s.pattern(), 1 if rem else 0, rem))
    h = Hazard()
    h.fit(samples, gaps)
    return h


def data_summary(rows):
    per_session = _turns_by_session(rows)
    turns = collections.Counter(len(v) for v in per_session.values())
    first_prefix = collections.Counter()
    cont_by_bucket = collections.Counter()
    buckets = [(0, 2048), (2048, 8192), (8192, 32768), (32768, 65536), (65536, 10 ** 9)]
    for sid, v in per_session.items():
        pt = v[0][2] or 0
        for lo, hi in buckets:
            if lo <= pt < hi:
                first_prefix[(lo, hi)] += 1
                if len(v) > 1:
                    cont_by_bucket[(lo, hi)] += 1
    state = {}
    for r in rows:
        s = state.get(r["sid"]) or Session(r["sid"], r.get("model"), r["_ts"])
        state[r["sid"]] = s
        s.add(r.get("model"), r.get("prompt_tokens"), r["_ts"])
    cls = collections.defaultdict(lambda: {"sessions": 0, "turns": 0, "peak_bytes": 0})
    for s in state.values():
        c = cls[s.pattern()]
        c["sessions"] += 1
        c["turns"] += s.turns
        c["peak_bytes"] += s.bytes()
    gaps = []
    for v in per_session.values():
        v = sorted(v)
        gaps += [b[0] - a[0] for a, b in zip(v, v[1:])]
    gaps.sort()

    def q(p):
        return gaps[int(p * (len(gaps) - 1))] if gaps else 0

    return {
        "requests": len(rows), "sessions": len(per_session),
        "turns_hist": dict(sorted(turns.items())),
        "single_turn_share": round(turns[1] / max(1, len(per_session)), 3),
        "gap_s": {"n": len(gaps), "p50": round(q(.5), 1), "p75": round(q(.75), 1),
                  "p90": round(q(.9), 1), "p99": round(q(.99), 1),
                  "max": round(gaps[-1], 1) if gaps else 0,
                  "share_le_600s": round(sum(1 for g in gaps if g <= 600) / max(1, len(gaps)), 4)},
        "first_prefix": {f"{lo}-{hi if hi < 10**9 else 'inf'}": {
            "sessions": first_prefix[(lo, hi)],
            "p_continue": round(cont_by_bucket[(lo, hi)] / max(1, first_prefix[(lo, hi)]), 3)}
            for lo, hi in buckets},
        "classes": {k: {"sessions": v["sessions"], "turns": v["turns"],
                        "turns_share": round(v["turns"] / max(1, len(rows)), 3),
                        "peak_gib_total": round(v["peak_bytes"] / GIB, 2),
                        "mib_per_turn": round(v["peak_bytes"] / max(1, v["turns"]) / 1024 ** 2, 1)}
                    for k, v in sorted(cls.items())},
        "prompt_tokens": {"p50": int(statistics.median([r.get("prompt_tokens") or 0 for r in rows])),
                          "p90": sorted([r.get("prompt_tokens") or 0 for r in rows])[int(.9 * len(rows))],
                          "max": max(r.get("prompt_tokens") or 0 for r in rows)},
    }


def render(results, budgets):
    out = ["| politica | orcamento | requests | hits | hit rate | prefill frio pago (s) | restore pago (s) | custo total (s) | bytes medios | pico | evicções | recusas | s evitados/GiB |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for key in [f"{p}@{b // GIB}GiB" for b in budgets for p in POLICIES]:
        r = results.get(key)
        if not r:
            continue
        out.append(
            f"| {r['policy']} | {r['budget_gib']} GiB | {r['requests']} | "
            f"{r['hits']} | {100 * r['hit_rate']:.1f}% | {r['cold_s_paid']:.0f} | {r['restore_s_paid']:.0f} | "
            f"{r['time_cost_s']:.0f} | {r['mean_bytes'] / GIB:.1f} GiB | {r['peak_bytes'] / GIB:.1f} GiB | "
            f"{r['evictions']} | {r.get('refused', 0)} | {r['saved_s_per_gib']:.0f} |")
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--log", default=DEFAULT_LOG, required=not DEFAULT_LOG,
                    help="request-log JSONL/JSONL.gz do pool (control-host, somente leitura)")
    ap.add_argument("--json", default="")
    ap.add_argument("--budgets-gib", default="2,3,4,6,8,12,16,20")
    ap.add_argument("--tier-hot-gib", type=int, default=3)
    ap.add_argument("--admit-floor", type=float, default=0.25)
    ap.add_argument("--size-scale", type=float, default=1.0)
    args = ap.parse_args(argv)
    globals()["SIZE_SCALE"] = args.size_scale
    budgets = [int(x) * GIB for x in args.budgets_gib.split(",") if x.strip()]
    rows = load(args.log)
    if not rows:
        print("sem linhas com sid", file=sys.stderr)
        return 2
    rate, raw = prefill_rates(rows)
    hazard = fit(rows)
    results, test, train_end, ideal = replay(rows, rate, hazard, budgets,
                                             tier_hot=args.tier_hot_gib * GIB,
                                             admit_floor=args.admit_floor)
    table = render(results, budgets)
    payload = {
        "source": os.path.basename(args.log),
        "assumptions": {
            "snapshot_bytes": {"qwen3.6-35b": "188.5 MiB + 12 980 B/token (t2311/J1)",
                               "qwen3.8-27b": "192 MiB + 26 624 B/token (t1738 KV + overhead est.)",
                               "default": "192 MiB + 26 624 B/token"},
            "restore_mbps": RESTORE_MBPS, "horizon_s": HORIZON_S,
            "train_frac": TRAIN_FRAC, "tier_hot_bytes": args.tier_hot_gib * GIB,
            "admit_floor_score": 1e-7,
        },
        "window": {"first": dt.datetime.fromtimestamp(rows[0]["_ts"]).isoformat(),
                   "last": dt.datetime.fromtimestamp(rows[-1]["_ts"]).isoformat(),
                   "train_end": dt.datetime.fromtimestamp(train_end).isoformat(),
                   "train_requests": sum(1 for r in rows if r["_ts"] < train_end),
                   "test_requests": len(_test_rows(rows, train_end)),
                   "cold_s_ideal_no_cache": round(ideal, 1)},
        "prefill_tps_measured": {f"{k[0]}|{k[1]}": round(v, 1) for k, v in med_sorted(rate)},
        "prefill_samples": {f"{k[0]}|{k[1]}": len(v) for k, v in sorted(raw.items(), key=lambda kv: str(kv[0]))},
        "data": data_summary(rows),
        "hazard": {"global_p_cont": round(hazard.global_cont[0] / max(1, hazard.global_cont[1]), 4),
                   "p_return_idle_s": {str(s): round(hazard.p_return(s), 4)
                                       for s in (0, 60, 300, 600, 3600, 21600)},
                   "cells": {f"{k[0]}|{k[1]}": {"n": v[1], "cont": v[0],
                                                "p": round(v[0] / v[1], 4) if v[1] else None}
                             for k, v in sorted(hazard.cont.items(), key=lambda kv: str(kv[0]))}},
        "results": results, "table_md": table,
    }
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, sort_keys=True, ensure_ascii=False)
        print(f"json -> {args.json}", file=sys.stderr)
    print(table)
    return 0


def _test_rows(rows, train_end):
    return [r for r in rows if r["_ts"] >= train_end]


def med_sorted(rate):
    return sorted(((k, v) for k, v in rate.items() if k[1] is not None), key=lambda kv: str(kv[0]))


if __name__ == "__main__":
    raise SystemExit(main())
