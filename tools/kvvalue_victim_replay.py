#!/usr/bin/env python3
"""t2824 — replay offline do cofre REAL (04-05/12) comparando LRU x mochila de vítimas.

Por que existe: a t2823 mediu que a política de retenção por valor, em modo sombra, teve
`net_s = -38 452 s` em 45 min de 05/12 (§3.3) porque escolhia vítima por **densidade**
(`score = valor/byte`), não por valor absoluto perdido. A seleção nova (`kvvalue.select_victims`)
responde a outra pergunta — minimizar `sum value_s` despejado sujeito a `sum bytes >= need` —
e este replay prova o efeito sobre o request-log real do parque, sem tocar no cofre, na engine
ou no pool.

Modelo (o mesmo do `tools/kvvalue_replay.py`, sem a camada de tiers):
  * tamanho da sessão = bytes(modelo, high-water de `prompt_tokens`) — o snapshot v4 não encolhe;
  * cada linha com `sid` e 200 é um turno: a sessão entra/atualiza no cofre e a política despeja
    até caber no orçamento;
  * a política de despejo é o que muda entre as colunas:
    `lru`      ordem por último acesso (a viva),
    `densidade` a política APOSENTADA (gulosa por valor/byte),
    `mochila`  a política nova com o teto de sessões do LRU (default),
    `mochila_livre` a política nova sem teto de sessões (o preço do critério 1 da t2823 §3.6);
  * depois do despejo, o turno seguinte de uma sessão que saiu paga prefill frio
    (`prompt_tokens / prefill_tps` medido por produto) — é o relógio que o dono sente.

Uso (do diretório `containers/pool-proxy/`):

    python tools/kvvalue_victim_replay.py --log /tmp/request-log-control-host.jsonl \\
        --de 2026-12-04T00:00 --ate 2026-12-06T00:00 --budgets-gib 8 --json /tmp/t2824-replay.json

O log é estado do control-host (não versionado): copie com `ssh ... cat` para /tmp e passe `--log`.

Limites declarados: bytes de snapshot vêm do modelo por produto (não do arquivo real), o
roteamento/afinidade e as trocas de setup ficam de fora, e a probabilidade de retorno é a
tabela da política (a mesma que ela usa em produção).
"""
from __future__ import annotations

import argparse
import datetime as dt
import gzip
import json
import os
import sys
from types import SimpleNamespace

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(AQUI))

from pool_proxy import kvvalue as kv  # noqa: E402

GIB = 1024 ** 3

#: Snapshot v4 por produto, ancorado no parque (t2311/J1 e t1738/t2075).
SNAP_BASE = {"qwen3.6-35b": 188.5 * 1024 ** 2, "qwen3.8-27b": 192.0 * 1024 ** 2}
SNAP_POR_TOKEN = {"qwen3.6-35b": 12980, "qwen3.8-27b": 26624}
PRODUTO = {"qwen3.6-35b": "35b", "qwen3.8-27b": "27b"}
DEFAULT_BASE = 192.0 * 1024 ** 2
DEFAULT_POR_TOKEN = 26624
#: prefill frio medido no log do control-host (t2637): 27B na 3090 654 tok/s; 35B no bloco AMD 2 106.
PREFILL_TPS = {"27b": 654.0, "35b": 2106.0}

POLICIES = ("lru", "densidade", "mochila", "mochila_livre")


def bytes_de(modelo: str, tokens: int) -> int:
    base = SNAP_BASE.get(modelo, DEFAULT_BASE)
    por = SNAP_POR_TOKEN.get(modelo, DEFAULT_POR_TOKEN)
    return int(base + por * max(0, int(tokens)))


def tps_de(produto: str) -> float:
    return PREFILL_TPS.get(produto, 1500.0)


def carrega(caminho: str, de: str = "", ate: str = "") -> list[dict]:
    abrir = gzip.open if caminho.endswith(".gz") else open
    t0 = dt.datetime.fromisoformat(de).timestamp() if de else 0.0
    t1 = dt.datetime.fromisoformat(ate).timestamp() if ate else float("inf")
    linhas = []
    with abrir(caminho, "rt", encoding="utf-8", errors="replace") as f:
        for linha in f:
            linha = linha.strip()
            if not linha:
                continue
            try:
                r = json.loads(linha)
            except Exception:                            # noqa: BLE001 - linha truncada
                continue
            if not r.get("sid") or r.get("status") != 200 or not r.get("prompt_tokens"):
                continue
            try:
                ts = dt.datetime.fromisoformat(r["timestamp"]).timestamp()
            except Exception:                            # noqa: BLE001
                continue
            if not (t0 <= ts < t1):
                continue
            r["_ts"] = ts
            linhas.append(r)
    linhas.sort(key=lambda r: r["_ts"])
    return linhas


class Conta:
    """Contabilidade de UMA política sobre o MESMO trace."""

    __slots__ = ("valor_perdido", "despejos", "sessoes_despejadas", "prefill_frio_s",
                 "hits", "turnos", "sessoes")

    def __init__(self):
        self.valor_perdido = 0.0
        self.despejos = 0
        self.sessoes_despejadas: set[str] = set()
        self.prefill_frio_s = 0.0
        self.hits = 0
        self.turnos = 0
        self.sessoes = 0

    def linha(self) -> dict:
        return {"valor_perdido_s": round(self.valor_perdido, 1),
                "despejos": self.despejos,
                "sessoes_despejadas": len(self.sessoes_despejadas),
                "prefill_frio_s": round(self.prefill_frio_s, 1),
                "turnos": self.turnos, "hits": self.hits,
                "sessoes": self.sessoes}


def replay(linhas: list[dict], budget: int, politica: str) -> dict:
    """Roda UMA política sobre o trace; devolve a contabilidade."""
    cfg = kv.Config(SimpleNamespace(kv_value_shadow=True, kv_value_horizon_s=21600,
                                    kv_value_admit_floor=0.25,
                                    kv_value_prefill_tps=dict(PREFILL_TPS),
                                    kv_value_log_every_s=0.0,
                                    kv_value_max_candidates=64, kv_value_probe_bytes=0))
    shadow = kv.RetainValueShadow(cfg, clock=lambda: 0.0)
    cofre: dict[str, dict] = {}
    conta = Conta()
    total = 0
    for r in linhas:
        sid = r["sid"]
        produto = PRODUTO.get(r.get("model") or "", "27b")
        tokens = int(r.get("prompt_tokens") or 0)
        agora = r["_ts"]
        conta.turnos += 1
        # o turno: se o snapshot nao esta' no cofre, paga prefill frio do prefixo inteiro
        if sid in cofre:
            conta.hits += 1
        else:
            conta.prefill_frio_s += tokens / tps_de(produto)
        nb = bytes_de(r.get("model") or "", tokens)
        anterior = cofre.pop(sid, None)
        if anterior is not None:
            total -= int(anterior["bytes"])
        cofre[sid] = {"bytes": nb, "tokens": tokens,
                      "turns": int((anterior or {}).get("turns", 0)) + 1,
                      "last": agora, "product": produto, "model": r.get("model") or ""}
        total += nb
        conta.sessoes = len(cofre) if not cofre else max(conta.sessoes, len(cofre))
        need = max(0, total - int(budget))
        if need <= 0:
            continue
        # candidatos = todos menos a sessao que acabou de entrar
        cands = [SimpleNamespace(session_id=s, product=v["product"], v4_bytes=v["bytes"],
                                 prefix_tokens=v["tokens"], dispatch_count=v["turns"],
                                 last_active_at=v["last"]) for s, v in cofre.items() if s != sid]
        if not cands:
            continue
        scored = shadow.observe(cands, agora)
        if politica == "lru":
            vitimas = kv.lru_victims(scored, need)
        elif politica == "densidade":
            vitimas = kv.greedy_value_density_victims(scored, need)
        else:
            lru = kv.lru_victims(scored, need)
            sel = kv.select_victims(scored, need,
                                    len(lru) if politica == "mochila" else len(scored))
            vitimas = sel["items"]
        for v in vitimas:
            conta.valor_perdido += kv.value_s(v)
            conta.despejos += 1
            conta.sessoes_despejadas.add(v.session_id)
            cofre.pop(v.session_id, None)
            total -= int(v.bytes)
    return conta.linha()


def _compara_lru(resultados: dict) -> None:
    """`net_vs_lru_s` = valor que o LRU perderia - valor que a politica perdeu.

    Positivo = a politica preserva mais valor de retencao que a viva (o mesmo `net_s` da
    varredura da t2823, com o sinal invertido para "quanto melhor que o LRU").
    """
    for chave, r in resultados.items():
        base = resultados.get(f"lru@{r['budget_gib']}GiB")
        if base is None:
            r["net_vs_lru_s"] = None
            r["prefill_extra_vs_lru_s"] = None
            continue
        r["net_vs_lru_s"] = round(base["valor_perdido_s"] - r["valor_perdido_s"], 1)
        r["prefill_extra_vs_lru_s"] = round(r["prefill_frio_s"] - base["prefill_frio_s"], 1)


def render(resultados: dict) -> str:
    out = ["| política | orçamento | turnos | hits | sessões despejadas | despejos | "
           "valor perdido (s) | prefill frio pago (s) | net vs LRU (s) | prefill extra (s) |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for chave in sorted(resultados, key=lambda k: (int(k.split("@")[1].rstrip("GiB")),
                                                   k.split("@")[0])):
        r = resultados[chave]
        net = r.get("net_vs_lru_s")
        extra = r.get("prefill_extra_vs_lru_s")
        out.append(f"| {r['policy']} | {r['budget_gib']} GiB | {r['turnos']} | {r['hits']} | "
                   f"{r['sessoes_despejadas']} | {r['despejos']} | {r['valor_perdido_s']:.0f} | "
                   f"{r['prefill_frio_s']:.0f} | "
                   f"{'-' if net is None else format(net, '+.0f')} | "
                   f"{'-' if extra is None else format(extra, '+.0f')} |")
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--log", required=True, help="request-log JSONL/JSONL.gz (copie do control-host)")
    ap.add_argument("--de", default="", help="início ISO (ex.: 2026-12-04T00:00)")
    ap.add_argument("--ate", default="", help="fim ISO (ex.: 2026-12-06T00:00)")
    ap.add_argument("--budgets-gib", default="8")
    ap.add_argument("--policies", default=",".join(POLICIES))
    ap.add_argument("--json", default="")
    args = ap.parse_args(argv)
    linhas = carrega(args.log, args.de, args.ate)
    if not linhas:
        print("sem linhas com sid/200 na janela pedida", file=sys.stderr)
        return 2
    resultados = {}
    janela = {"de": dt.datetime.fromtimestamp(linhas[0]["_ts"]).isoformat(),
              "ate": dt.datetime.fromtimestamp(linhas[-1]["_ts"]).isoformat(),
              "turnos": len(linhas),
              "sessoes": len({r["sid"] for r in linhas})}
    for gb in [int(x) for x in args.budgets_gib.split(",") if x.strip()]:
        budget = gb * GIB
        for pol in [p.strip() for p in args.policies.split(",") if p.strip()]:
            r = replay(linhas, budget, pol)
            r.update({"policy": pol, "budget_gib": gb, "budget_bytes": budget})
            resultados[f"{pol}@{gb}GiB"] = r
    _compara_lru(resultados)
    tabela = render(resultados)
    payload = {"fonte": os.path.basename(args.log), "janela": janela,
               "assumptions": {"snapshot_bytes": "t2311/J1 + t1738/t2075 (por produto)",
                               "prefill_tps": PREFILL_TPS,
                               "politicas": {"lru": "ordem por último acesso (viva)",
                                             "densidade": "gulosa por valor/byte (APOSENTADA)",
                                             "mochila": "mochila com teto de sessões do LRU",
                                             "mochila_livre": "mochila sem teto de sessões"}},
               "results": resultados, "table_md": tabela}
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, sort_keys=True, ensure_ascii=False)
        print(f"json -> {args.json}", file=sys.stderr)
    print(tabela)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
