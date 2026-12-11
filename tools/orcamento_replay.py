#!/usr/bin/env python3
"""t2724 #3 — replay de CPU do orcamento do tmpfs: LRU x t2716 x **score por valor**.

Mede, sobre o MESMO fluxo de turnos, quanto cada politica de retencao custa em tres moedas
que o brief cobra:

* **prefill-segundos evitados** (o que a retencao compra) e **prefill-segundos pagos**;
* **503 de cofre** — o save/park recusado por falta de folga (`no_space` da t2503) e o
  `host_cap` das sessoes virtuais;
* **bytes escritos no frio** (copias do tier frio: `write_through` + evicap).

Entradas
--------
* `--log <jsonl[.gz]>` — request-log REAL do pool (`/var/lib/pool-proxy/request-log.jsonl`
  do control-host, copia read-only; nao versionado). Uma linha por request; so' as que tem `sid`
  identificam sessao, e sao o conjunto replayavel (t2591/t2637 fizeram o mesmo);
* `--sintetico kvq` — fluxo sintetico do cenario que o brief pede: sessoes **kvq** de
  500k tokens, ou seja ~8,5 GiB de snapshot cada (t2704 §4.1), contra os 32 GiB do
  `/kvslots`. E' o cenario que o teto de 2-3 longas do dono existe para segurar.

Modelo (declarado, porque replay sempre e' modelo)
--------------------------------------------------
* tamanho do snapshot = forma MEDIDA do produto (t2311/J1: 35B `188,5 MiB + 12 980 B/token`;
  t1738/t2075: 27B `192 MiB + 26 624 B/token`), no high-water de `prompt_tokens` — o v4 nao
  encolhe;
* turno com sessao quente = HIT: `prefill_s` evitado = `tokens / prefill_tps(produto)`
  (t2637: 654 tok/s no 27B, 2 106 no 35B);
* sessao ausente do quente mas com copia fria `ready` = paga o **promote** (`bytes/950 MB/s`,
  t2311/J1); sem copia = paga o prefill inteiro;
* depois de cada turno a sessao entra no quente e a politica despeja ate' caber no orcamento
  da classe; o `unlink` (politica por valor abaixo do `min_score`) nao escreve no frio;
* **503**: o save/park que precisa de `need + min_free` e nao cabe depois de despejar tudo que
  a politica permite;
* **frios**: a copia (`write_through` ou na eviccao) conta bytes escritos; o teto do frio e'
  finito (`--frio-gib`, default 96 GiB) e cheio ele para de copiar (regra do TRT-LLM).

O que NAO esta' no modelo (limites honestos): roteamento por afinidade, `np`/slots, swap de
setup, migracao quente, handoff legado e o custo de escrita do proprio tmpfs. O replay isola
**a decisao de retencao**, como o `tools/kvvalue_replay.py` da t2591.

Uso (do diretorio `containers/pool-proxy/`):

    python tools/orcamento_replay.py --fit --log /tmp/request-log-control-host.jsonl.gz
    python tools/orcamento_replay.py --log /tmp/request-log-control-host.jsonl.gz \
        --json /tmp/replay-t2724.json
    python tools/orcamento_replay.py --sintetico kvq --json /tmp/replay-kvq.json

Nada aqui toca o pool, a engine, `/kvslots` ou GPU: e' CPU pura.
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import gzip
import json
import math
import sys

from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pool_proxy.config import vaultpool as bp          # noqa: E402
from pool_proxy.config.schema import VaultCfg, VaultPoolCfg, VaultValueCfg  # noqa: E402
from pool_proxy.scheduler import vaultvalue as vv     # noqa: E402

GIB = 1024 ** 3
MIB = 1024 ** 2

#: Forma medida do snapshot v4 (t2311/J1 para o 35B, t1738/t2075 para o 27B).
SNAP_BASE = {"35b": 188.5 * MIB, "27b": 192.0 * MIB, "inkling": 265.0 * MIB}
SNAP_PER_TOKEN = {"35b": 12980, "27b": 26624, "inkling": 17408}
#: Blob **kvq** do brief: 8,5 GiB por sessao de 500k tokens (KVQS, t2704 §4.1) — 6,8x o v4 do
#: mesmo slot. E' o numero que o teto de 2-3 longas do dono existe para segurar.
SNAP_FIXO = {"kvq": int(8.5 * GIB)}
#: `virtual_slots.restore_mbps` / `save_mbps` medidos no par AMD (t2311/J1).
RESTORE_MBPS = 950.0
SAVE_MBPS = 1030.0
#: Janela de avaliacao do replay (o TTL vivo do cofre).
HORIZON_S = 6 * 3600.0
#: Sessao em voo (turno despachado nos ultimos N s) **nao** e' vitima: e' o `_vault_protected`
#: do `sweep_vault`. E' por aqui que nasce o 503 real de cofre (`no_space`): com as sessoes
#: quentes protegidas nao ha' o que despejar.
PROTECT_S = 30.0

POLICIES = ("lru", "t2716", "valor")


def product_of(backend: str, model: str = "") -> str:
    """Produto a partir do backend/model do log (`amd-block-35b` -> `35b`)."""
    texto = f"{backend} {model}".lower()
    for chave in ("inkling", "35b", "27b"):
        if chave in texto:
            return chave
    return "27b"


def size_bytes(product: str, tokens: int) -> int:
    if product in SNAP_FIXO:
        return SNAP_FIXO[product]
    base = SNAP_BASE.get(product, SNAP_BASE["27b"])
    por_token = SNAP_PER_TOKEN.get(product, SNAP_PER_TOKEN["27b"])
    return int(base + por_token * max(0, int(tokens)))


class Session:
    """Estado de uma sessao no replay (nada aqui e' do pool)."""

    __slots__ = ("sid", "product", "tokens", "last", "turns", "bytes", "hot", "cold",
                 "cold_bytes", "in_flight")

    def __init__(self, sid: str, product: str) -> None:
        self.sid = sid
        self.product = product
        self.tokens = 0
        self.last = 0.0
        self.turns = 0
        self.bytes = 0
        self.hot = False        # residente no tmpfs
        self.cold = False       # copia fria `ready`
        self.cold_bytes = 0
        self.in_flight = False  # copia fria em voo (o quente fica)


class Result:
    """Contabilidade de uma politica."""

    def __init__(self) -> None:
        self.avoided_s = 0.0        # prefill evitado (hit quente)
        self.promote_s = 0.0        # prefill/promote pago no retorno
        self.paid_s = 0.0           # prefill pago (frio de verdade)
        self.cold_written = 0       # bytes escritos no frio
        self.cold_writes = 0
        self.refused = 0            # save/park recusado por falta de folga (503 de cofre)
        self.unlinked = 0           # sessoes que sairam sem copia (por valor)
        self.hits = 0
        self.turns = 0
        self.evictions = 0
        self.peak_bytes = 0

    def as_dict(self) -> dict:
        return {
            "prefill_evitado_s": round(self.avoided_s, 1),
            "prefill_pago_s": round(self.paid_s, 1),
            "promote_pago_s": round(self.promote_s, 1),
            "custo_total_s": round(self.paid_s + self.promote_s, 1),
            "liquido_s": round(self.avoided_s - self.paid_s - self.promote_s, 1),
            "hits": self.hits,
            "turns": self.turns,
            "hit_rate": round(self.hits / self.turns, 4) if self.turns else 0.0,
            "evictions": self.evictions,
            "refused_no_space": self.refused,
            "unlinked_por_valor": self.unlinked,
            "cold_bytes": int(self.cold_written),
            "cold_gib": round(self.cold_written / GIB, 2),
            "cold_writes": self.cold_writes,
            "peak_tmpfs_gib": round(self.peak_bytes / GIB, 2),
        }


class Replay:
    """Um pool de 32 GiB com as classes do `vaultpool` e uma das tres politicas."""

    def __init__(self, policy: str, *, tmpfs_gib: float = 32.0, vault_gib: float = 8.0,
                 low_gib: float = 6.0, floors_gib: float = 4.0, frio_gib: float = 96.0,
                 ocupado_gib: float = 0.0,
                 cold: bool = False, write_through: bool = False, min_score: float = 1e-9,
                 retention: bool = True, max_long_sessions: int = 3,
                 value_cfg: VaultValueCfg | None = None) -> None:
        assert policy in POLICIES
        self.policy = policy
        self.tmpfs = int(tmpfs_gib * GIB)
        self.floors = int(floors_gib * GIB)
        self.vault_ceiling = int(vault_gib * GIB)
        self.low_ceiling = int(low_gib * GIB)
        self.frio_cap = int(frio_gib * GIB)
        self.cold = bool(cold)
        self.write_through = bool(write_through)
        self.retention = bool(retention)
        self.max_long = int(max_long_sessions)
        self.out = Result()
        self.protect_s = PROTECT_S
        self.sessions: dict[str, Session] = {}
        self.hot: dict[str, Session] = {}       # quem esta' no tmpfs
        self.frio: int = 0                      # bytes no frio
        self.value = vv.ValuePolicy(
            value_cfg or VaultValueCfg(enabled=True, min_score=min_score), clock=None)
        self.plan = bp.Plan(
            tmpfs_bytes=self.tmpfs, min_free_bytes=self.floors // 2,
            handoff_slack_bytes=self.floors - self.floors // 2,
            shares=(bp.Share(bp.VAULT, ceiling_bytes=self.vault_ceiling),
                    bp.Share(bp.LOW, ceiling_bytes=self.low_ceiling)))
        #: A faixa low + handoff + parques ocupando o tmpfs: e' o que sobra de pressao real
        #: (o `low_session_max_bytes` vivo e' 6 GiB e a t2637 mediu o cofre em 7,02 GiB).
        self.low_used = int(ocupado_gib * GIB)

    # -- contas ---------------------------------------------------------
    def hot_bytes(self) -> int:
        return sum(s.bytes for s in self.hot.values())

    def cap_bytes(self, pressure: bool = True) -> int:
        """Teto do quente: o `max_bytes` (LRU/t2716) ou a allowance do pool (valor)."""
        if self.policy != "valor":
            return self.vault_ceiling
        return self.plan.allowance(bp.VAULT, {bp.VAULT: self.hot_bytes(),
                                              bp.LOW: self.low_used}, pressure=pressure)

    def pressure(self) -> bool:
        """O tmpfs esta' sem a folga viva? (`tmpfs - uso - pisos < folga`)"""
        livre = self.tmpfs - self.hot_bytes() - self.low_used
        return livre < (self.floors // 2)

    # -- politica -------------------------------------------------------
    def _rank(self, sess: Session, now: float) -> tuple:
        if self.policy == "lru":
            return (sess.last, sess.sid)
        if self.policy == "t2716":
            longa = sess.tokens >= 131072
            # banda 1/2/3 como em `kvtier_api.session_priority` (sem slot no replay: a
            # banda 1 nao existe e o `dispatch_count` e' o do replay).
            banda = 2 if (sess.turns > 0 and now - sess.last <= 900.0) else 3
            peso = {1: 1.0, 2: 0.66, 3: 0.33}[banda]
            prioridade = 100 * peso * (0.4 + 0.6 * min(1.0, sess.tokens / 32768.0))
            return (1 if longa else 0, round(prioridade), sess.last, sess.sid)
        return self._value_key(sess, now)

    def _value_key(self, sess: Session, now: float) -> tuple:
        rec = _ValueRecord(sess, now)
        return self.value.order_key(rec, now)

    def _evict_until(self, target: int, now: float) -> None:
        """Despeja pelo criterio da politica ate' `hot_bytes() <= target`.

        Sessao protegida (turno nos ultimos `PROTECT_S`) nao e' vitima: sem candidato o laco
        para e quem chamou decide (a recusa vira `no_space`).
        """
        guarda = 0
        limite = float(self.protect_s)
        while self.hot and self.hot_bytes() > target and guarda < 10_000:
            guarda += 1
            livres = [s for s in self.hot.values() if now - s.last > limite]
            if not livres:
                return
            vitima = min(livres, key=lambda s: self._rank(s, now))
            self._evict(vitima, now, "teto")

    def _evict(self, sess: Session, now: float, motivo: str) -> None:
        self.out.evictions += 1
        self.hot.pop(sess.sid, None)
        sess.hot = False
        self.value.forget(sess.sid)
        # politica por valor: abaixo do piso nao paga a copia fria (unlink).
        if self.policy == "valor":
            decisao = self.value.score(_ValueRecord(sess, now), now).decision
            if decisao == "unlink":
                self.out.unlinked += 1
                sess.cold = False
                sess.cold_bytes = 0
                return
        if not self.cold or sess.cold:
            return
        if self.frio + sess.bytes > self.frio_cap:
            return                              # frio cheio: a copia e' pulada
        self.frio += sess.bytes
        self.out.cold_written += sess.bytes
        self.out.cold_writes += 1
        sess.cold = True
        sess.cold_bytes = sess.bytes

    def _write_through(self, now: float) -> None:
        """Copia adiantada das sessoes ociosas (o tmpfs ainda tem folga)."""
        if not (self.cold and self.write_through):
            return
        for sess in list(self.hot.values()):
            if sess.cold or (now - sess.last) < 900.0:
                continue
            if self.frio + sess.bytes > self.frio_cap:
                continue
            self.frio += sess.bytes
            self.out.cold_written += sess.bytes
            self.out.cold_writes += 1
            sess.cold = True
            sess.cold_bytes = sess.bytes

    # -- turno ----------------------------------------------------------
    def turn(self, sess: Session, now: float, tokens: int) -> None:
        """Um turno concluido: HIT/promote/prefill, depois o blob novo e o despejo."""
        self.out.turns += 1
        tokens = max(0, int(tokens))
        if sess.hot:
            self.out.avoided_s += tokens / vv.default_tps(sess.product)
            self.out.hits += 1
        elif sess.cold:
            self.out.promote_s += sess.cold_bytes / (RESTORE_MBPS * MIB)
        else:
            self.out.paid_s += tokens / vv.default_tps(sess.product)
        sess.tokens = max(sess.tokens, tokens)
        sess.last = now
        sess.turns += 1
        self.value.observe(sess.sid, now)
        # t2154: um snapshot por sessao — o blob novo SUBSTITUI o anterior no tmpfs.
        if sess.hot:
            self.hot.pop(sess.sid, None)
            sess.hot = False
        sess.bytes = size_bytes(sess.product, sess.tokens)
        self._write_through(now)
        # guarda de folga do save (`_vault_space_ok`): precisa de `bytes + folga` livres.
        folga = self.floors // 2
        livre = self.tmpfs - self.hot_bytes() - self.low_used
        if livre - sess.bytes < folga:
            self._evict_until(max(0, self.hot_bytes() - (sess.bytes + folga - livre)), now)
            livre = self.tmpfs - self.hot_bytes() - self.low_used
        if livre - sess.bytes < folga:
            # save/park recusado ANTES de chamar a engine (o `no_space` da t2503): o KV segue
            # em VRAM e o cofre nao ganha blob desta sessao.
            self.out.refused += 1
            self.out.peak_bytes = max(self.out.peak_bytes, self.hot_bytes())
            return
        self.hot[sess.sid] = sess
        sess.hot = True
        # estado estavel: o teto da classe (allowance no pool, `max_bytes` nas outras)
        alvo = min(self.cap_bytes(pressure=self.pressure()), self.hot_bytes())
        if self.hot_bytes() > alvo:
            self._evict_until(alvo, now)
        self.out.peak_bytes = max(self.out.peak_bytes, self.hot_bytes())
        if self.policy == "t2716" and self.retention:
            self._cap_longas(now)

    def _cap_longas(self, now: float) -> None:
        """Teto de 2-3 longas da t2716: o excedente sai pela ordem da politica."""
        longas = [s for s in self.hot.values() if s.tokens >= 131072]
        excesso = len(longas) - self.max_long
        if excesso <= 0:
            return
        for vitima in sorted(longas, key=lambda s: self._rank(s, now))[:excesso]:
            self._evict(vitima, now, "long_cap")

    def report(self) -> dict:
        dados = self.out.as_dict()
        dados["policy"] = self.policy
        dados["cap_quente_gib"] = round(self.vault_ceiling / GIB, 2)
        dados["cold"] = self.cold
        dados["write_through"] = self.write_through
        dados["min_score"] = self.value.min_score
        return dados


class _ValueRecord:
    """Adaptador `Session` -> duck-type esperado por `vaultvalue.ValuePolicy`."""

    __slots__ = ("session_id", "product", "tokens", "v4_bytes", "last_active_at", "board",
                 "slot", "dispatch_count", "v4_cold")

    def __init__(self, sess: Session, now: float) -> None:
        self.session_id = sess.sid
        self.product = sess.product
        self.tokens = sess.tokens
        self.v4_bytes = sess.bytes
        self.last_active_at = sess.last
        self.board = None
        self.slot = None
        self.dispatch_count = sess.turns
        self.v4_cold = {"state": "ready", "size": sess.cold_bytes} if sess.cold else None


# --------------------------------------------------------------------------- entradas
def turns_from_log(path: Path) -> list[tuple[float, str, int, str]]:
    """`(ts, sid, prompt_tokens, produto)` por request com `sid`, ordenado por tempo."""
    abrir = gzip.open if path.suffix == ".gz" else open
    saida = []
    with abrir(path, "rt", encoding="utf-8") as fh:
        for linha in fh:
            try:
                dado = json.loads(linha)
            except Exception:                    # noqa: BLE001 - log tem linha truncada
                continue
            sid = dado.get("sid") or dado.get("session_id")
            if not sid:
                continue
            try:
                ts = dt.datetime.fromisoformat(dado["timestamp"]).timestamp()
            except Exception:                    # noqa: BLE001
                continue
            produto = product_of(str(dado.get("backend") or ""), str(dado.get("model") or ""))
            saida.append((ts, str(sid), int(dado.get("prompt_tokens") or 0), produto))
    saida.sort()
    return saida


def turns_sinteticos(kind: str) -> list[tuple[float, str, int, str]]:
    """Fluxo sintetico do brief: sessoes **kvq** de 500k tokens (8,5 GiB) contra 32 GiB.

    Tres sessoes longas (o teto do dono) mais uma quarta que chega depois, mais 12 sessoes
    curtas de 8k que giram a cada 5 min. O quarto kvq e' o teste do teto: com 3 x 8,5 GiB
    = 25,5 GiB num tmpfs de 32 GiB, a quarta **nao cabe** sem despejar uma das tres.
    """
    if kind != "kvq":
        raise SystemExit(f"sintetico desconhecido: {kind}")
    turnos: list[tuple[float, str, int, str]] = []
    t0 = 1_760_000_000.0
    # Quatro sessoes kvq (500k tokens = ~8,5 GiB cada) que **se sobrepoem**: e' o cenario do
    # teto de 2-3 longas do dono (3 x 8,5 = 25,5 GiB de 32). Elas giram a cada 10 min, com
    # 5 s de defasagem entre si, entao cada rodada tem 4 sessoes quentes ao mesmo tempo.
    for turno in range(6):
        for n in range(4):
            quando = t0 + 10 * 60 * turno + 5 * n
            turnos.append((quando, f"kvq-{n}", 500_000, "kvq"))
    for n in range(12):                     # curtas: giram a cada 5 min
        sid = f"curta-{n}"
        for turno in range(18):
            quando = t0 + 5 * 60 * turno + 11 * n
            turnos.append((quando, sid, 8192, "27b"))
    turnos.sort()
    return turnos


# --------------------------------------------------------------------------- replay
def run(turnos, policy: str, **kw) -> dict:
    replay = Replay(policy, **kw)
    for ts, sid, tokens, produto in turnos:
        sess = replay.sessions.get(sid)
        if sess is None:
            sess = Session(sid, produto)
            replay.sessions[sid] = sess
        replay.turn(sess, ts, tokens)
    return replay.report()


def comparar(turnos, *, frio: bool, janela_s: float | None = None, **kw) -> dict:
    """Roda as tres politicas no MESMO fluxo e devolve a tabela comparativa."""
    if janela_s:
        limite = turnos[0][0] + float(janela_s)
        turnos = [t for t in turnos if t[0] <= limite]
    tabela = {}
    for politica in POLICIES:
        tabela[politica] = run(turnos, politica, cold=frio, **kw)
    base = tabela["lru"]["custo_total_s"] or 1e-9
    for dados in tabela.values():
        dados["ganho_sobre_lru_s"] = round(base - dados["custo_total_s"], 1)
        dados["ganho_rel"] = round((base - dados["custo_total_s"]) / base, 4)
    return {"turns": len(turnos), "sessions": len({t[1] for t in turnos}),
            "cold": bool(frio), "policies": tabela}


# --------------------------------------------------------------------------- ajuste
def fit_p_return(turnos, *, horizon_s: float = HORIZON_S) -> dict:
    """Ajusta a mistura de decaimentos (rapido + cauda lenta) por banda no log real.

    Para cada turno observado ha' dois desfechos possiveis: um intervalo realizado ate' o
    proximo turno da MESMA sessao, ou **censura** (a sessao nao voltou ate' o fim da janela).
    A censura entra na verossimilhanca como sobrevivencia — sem ela o ajuste ve so' quem
    voltou e superestima P(volta) (o erro que a t2591 declarou no `IDLE_POINTS`).
    """
    por_sessao: dict[str, list[tuple[float, int, int]]] = collections.defaultdict(list)
    for ts, sid, tokens, _produto in turnos:
        por_sessao[sid].append((ts, tokens, 0))
    fim = max(t[0] for t in turnos)
    eventos: dict[int, list[tuple[str, float]]] = {2: [], 3: []}
    for sid, lista in por_sessao.items():
        lista.sort()
        for i, (ts, _tok, _x) in enumerate(lista):
            anterior = lista[i - 1][0] if i > 0 else None
            banda = 2 if (anterior is not None and ts - anterior <= 900.0) else 3
            if i + 1 < len(lista) and (lista[i + 1][0] - ts) <= horizon_s:
                eventos[banda].append(("gap", lista[i + 1][0] - ts))
            else:
                eventos[banda].append(("cens", max(0.0, fim - ts)))
    saida = {}
    for banda, evs in eventos.items():
        if len(evs) < 50:
            continue
        melhor = None
        for h_fast in (10.0, 20.0, 40.0, 60.0, 120.0):
            for h_slow in (3600.0, 7200.0, 14400.0, 21600.0):
                for w_slow in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.75):
                    ll = 0.0
                    for tipo, x in evs:
                        if tipo == "cens":
                            p = (1 - w_slow) * 0.5 ** (x / h_fast) + w_slow * 0.5 ** (x / h_slow)
                            ll += math.log(max(1e-12, p))
                        else:
                            d = ((1 - w_slow) * (math.log(2) / h_fast) * 0.5 ** (x / h_fast)
                                 + w_slow * (math.log(2) / h_slow) * 0.5 ** (x / h_slow))
                            ll += math.log(max(1e-15, d))
                    if melhor is None or ll > melhor[0]:
                        melhor = (ll, h_fast, h_slow, w_slow)
        ll, h_fast, h_slow, w_slow = melhor
        saida[str(banda)] = {"n": len(evs), "loglik": round(ll, 1), "half_fast_s": h_fast,
                             "half_slow_s": h_slow, "w_slow": w_slow,
                             "p_volta": {str(t): round(
                                 (1 - w_slow) * 0.5 ** (t / h_fast)
                                 + w_slow * 0.5 ** (t / h_slow), 3)
                                 for t in (0, 60, 900, 3600, 21600)}}
    return saida


# --------------------------------------------------------------------------- CLI
def _imprimir(titulo: str, dados: dict) -> None:
    print(f"\n## {titulo}")
    print(f"turnos={dados['turns']} sessoes={dados['sessions']} frio={dados['cold']}")
    colunas = ("prefill_evitado_s", "prefill_pago_s", "promote_pago_s", "custo_total_s",
               "liquido_s", "refused_no_space", "cold_gib", "unlinked_por_valor",
               "evictions", "peak_tmpfs_gib")
    print(f"{'politica':10}" + "".join(f"{c:>20}" for c in colunas))
    for nome, linha in dados["policies"].items():
        print(f"{nome:10}" + "".join(f"{linha.get(c, 0):>20}" for c in colunas))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--log", default="", help="request-log JSONL (gz aceito)")
    ap.add_argument("--sintetico", default="", choices=("", "kvq"))
    ap.add_argument("--fit", action="store_true", help="ajusta P(volta) e sai")
    ap.add_argument("--janela-h", type=float, default=0.0,
                    help="limita o replay as primeiras N horas do fluxo")
    ap.add_argument("--json", default="")
    ap.add_argument("--frio-gib", type=float, default=96.0)
    ap.add_argument("--write-through", action="store_true")
    ap.add_argument("--min-score", type=float, default=1e-9)
    ap.add_argument("--tmpfs-gib", type=float, default=32.0)
    ap.add_argument("--vault-gib", type=float, default=8.0)
    ap.add_argument("--low-gib", type=float, default=6.0)
    ap.add_argument("--floors-gib", type=float, default=4.0)
    ap.add_argument("--ocupado-gib", type=float, default=0.0,
                    help="tmpfs ja' ocupado pela faixa low/handoff (pressao real)")
    args = ap.parse_args(argv)

    if not args.log and not args.sintetico:
        ap.error("informe --log <arquivo> ou --sintetico kvq")
    if args.sintetico:
        turnos = turns_sinteticos(args.sintetico)
        fonte = f"sintetico:{args.sintetico}"
    else:
        caminho = Path(args.log)
        if not caminho.exists():
            ap.error(f"log nao encontrado: {caminho} (copia read-only do control-host, nao versionada)")
        turnos = turns_from_log(caminho)
        fonte = str(caminho)

    if args.fit:
        dados = {"fonte": fonte, "turnos": len(turnos), "fit": fit_p_return(turnos)}
        print(json.dumps(dados, indent=1, ensure_ascii=False))
        if args.json:
            Path(args.json).write_text(json.dumps(dados, indent=1), encoding="utf-8")
        return 0

    janela = args.janela_h * 3600.0 if args.janela_h else None
    comum = dict(tmpfs_gib=args.tmpfs_gib, vault_gib=args.vault_gib,
                 low_gib=args.low_gib, floors_gib=args.floors_gib,
                 ocupado_gib=args.ocupado_gib, min_score=args.min_score)
    saida = {"fonte": fonte,
             "pool": {**comum, "janela_h": args.janela_h, "frio_gib": args.frio_gib},
             "sem_frio": comparar(turnos, frio=False, janela_s=janela, **comum),
             "com_frio": comparar(turnos, frio=True, write_through=args.write_through,
                                  frio_gib=args.frio_gib, janela_s=janela, **comum)}
    _imprimir(f"replay sem tier frio ({fonte})", saida["sem_frio"])
    _imprimir(f"replay com tier frio ({fonte})", saida["com_frio"])
    if args.json:
        Path(args.json).write_text(json.dumps(saida, indent=1), encoding="utf-8")
        print(f"\njson: {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
