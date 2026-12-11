#!/usr/bin/env python3
"""t2753 — sonda de logprobs que **funciona** para julgar codec do cofre por margem.

O t2738 declarou "os dois endpoints de logprobs do fork voltam vazios" e por isso nao fechou
o gate numerico (KLD <= 0,005) do codec do frio — sobrou o criterio de identidade de faca
("128/128 tokens"), que o proprio t2738 §7 mostrou nao separar causa de ruido. **Nao voltam
vazios**: o instrumento lia a chave errada.

Contrato real do fork (`tools/server/server-task.cpp:completion_token_output::to_json`):

    completion_probabilities[i] = {id, token, bytes,
                                   logprob,   top_logprobs: [{id, token, bytes, logprob}, ...]}
    # com "post_sampling_probs": true as chaves sao `prob` e `top_probs`, e a lista vem
    # truncada pela cadeia de amostragem (gulosa => 1 item: nao serve para margem).

O cliente da t2738 lia `completion_probabilities[i]["probs"]`, que **nunca existe** neste
fork, e concluiu "lista interna vazia". A sonda certa e' `/completion` com `n_probs > 0`,
`temperature: 0` e `top_k` sem truncar a lista (`top_k: 40`), lendo `top_logprobs`.

O que este modulo entrega (tudo puro, testavel sem engine):

* `parse_positions(doc)` — lista de posicoes, cada uma com o top-k `{id, token, logprob}`;
* `margin(pos)` — `lp(top-1) - lp(top-2)`, a folga que o gate quer ver **preservada**;
* `kld_trunc(a, b)` — KLD `a||b` renormalizando o top-k dos dois lados (KLD truncada, declarada);
* `compare(ref, braco)` — o veredito de uma volta do codec contra o gate
  (1o token identico, top-1 igual, |d lp(top-1)| < 0,2 nat).

Uso como sonda (dentro de uma janela, engine de teste):

    python3 coldmargin.py probe --port 18446 --prompt "Resposta:" \
        --n-predict 8 --n-probs 40 -o /work/t2753/out/arm-orig.json
    python3 coldmargin.py compare ref.json arm.json

Gate do codec (t2753 §3.1, aplicado no harness pela t2759): **1o token identico**, **top-1
igual em TODAS as N posicoes**, **|d lp(top-1)| < 0,2 nat** e **KLD truncada do 1o passo
<= 0,02**. O "128/128 tokens" do t2738 fica como *informacao* de horizonte. Os codecs de
LINHA (`tq2`..`tq5`) continuam recusados por decisao (t2741/t2753): o `tq3` de 1 volta passa
no 1o token e na margem, mas a KLD p1 (0,0294) ja' estoura o teto que o `bf16` cumpre (0,0121),
e a partir da 4a volta a continuacao gulosa diverge (top-1 3/8).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import urllib.request

#: Gate do codec (t2753 §3.1): a margem do 1o passo nao pode andar mais que isto em nat.
MARGIN_NAT = 0.2
#: t2759: teto da KLD truncada do 1o passo. Separa o `bf16` do recorrente (0,0121 medido)
#: do `tq3` de 1 volta (0,0294) com o triplo de folga e o piso de ruido em zero.
KLD_P1_MAX = 0.02
#: Codecs de LINHA recusados pela decisao do dono (t2741/t2753), independente do numero:
#: compoem erro a partir da 4a volta (NMSE 0,0316 -> 0,1406) e a continuacao gulosa diverge.
#: O aprovado e' `codec: none` (envelope cru) com `codec_recurrent: bf16`.
ROW_CODECS_REFUSED = ("tq2", "tq3", "tq4", "tq5")
#: Piso de probabilidade para token ausente de um dos lados da KLD truncada.
KLD_FLOOR = 1e-6
#: Chaves que o fork usa para o top-k, por modo de amostragem (nesta ordem).
PROB_KEYS = ("top_logprobs", "top_probs")


def _logprob_of(entry: dict) -> float | None:
    """`logprob` (pre-sampling) ou `prob` (post-sampling) -> log-probabilidade."""
    lp = entry.get("logprob")
    if lp is not None:
        try:
            return float(lp)
        except (TypeError, ValueError):
            return None
    p = entry.get("prob")
    if p is None:
        return None
    try:
        p = float(p)
    except (TypeError, ValueError):
        return None
    if p <= 0.0:
        return None
    return math.log(p)


def parse_positions(doc: dict) -> list:
    """`completion_probabilities` -> `[[{id,token,logprob}, ...], ...]` (uma lista por token).

    Aceita as duas formas do fork (`top_logprobs` com `logprob` e `top_probs` com `prob`).
    Devolve `[]` quando o engine nao devolveu probabilidades — e' o sinal de instrumento
    quebrado (o erro da t2738), nao um resultado.
    """
    saida = []
    for item in (doc or {}).get("completion_probabilities") or []:
        lista = []
        for key in PROB_KEYS:
            bruto = item.get(key)
            if isinstance(bruto, list):
                for entry in bruto:
                    lp = _logprob_of(entry)
                    if lp is None:
                        continue
                    lista.append({"id": entry.get("id"), "token": entry.get("token"),
                                  "logprob": lp})
                break
        saida.append(lista)
    return saida


def lp1(pos: list) -> float | None:
    return pos[0]["logprob"] if pos else None


def margin(pos: list) -> float | None:
    """`lp(top-1) - lp(top-2)`; `None` com menos de duas entradas."""
    if len(pos) < 2:
        return None
    return pos[0]["logprob"] - pos[1]["logprob"]


def top1_id(pos: list):
    return pos[0]["id"] if pos else None


def kld_trunc(a: list, b: list, floor: float = KLD_FLOOR) -> float | None:
    """KLD `a||b` de UMA posicao, renormalizando o top-k dos dois lados.

    E' a KLD **truncada** (o que sobra da massa fica fora): numero honesto para comparar
    bracos do mesmo teste, nao substituto da KLD cheia do gate F3 (0,005).
    """
    if not a or not b:
        return None
    da = {p["id"]: math.exp(p["logprob"]) for p in a}
    db = {p["id"]: math.exp(p["logprob"]) for p in b}
    sa, sb = sum(da.values()) or 1.0, sum(db.values()) or 1.0
    tokens = set(da) | set(db)
    qa = {t: max(da.get(t, 0.0) / sa, floor) for t in tokens}
    qb = {t: max(db.get(t, 0.0) / sb, floor) for t in tokens}
    ta, tb = sum(qa.values()), sum(qb.values())
    return sum((qa[t] / ta) * math.log((qa[t] / ta) / (qb[t] / tb)) for t in tokens)


def _media(valores) -> float | None:
    limpos = [v for v in valores if v is not None and not math.isnan(v)]
    return sum(limpos) / len(limpos) if limpos else None


def compare(ref: list, braco: list, margin_nat: float = MARGIN_NAT, *,
            kld_p1_max: float = KLD_P1_MAX, codec: str | None = None) -> dict:
    """Veredito de um braco contra a referencia (o estado vivo, sem codec).

    Gate do codec (t2753 §3.1, aplicado pela t2759):

    * **1o token identico** (o argmax da 1a posicao e' a escolha que o cliente ve);
    * **top-1 igual em TODAS as N posicoes** — o gate antigo (so' a 1a) aprovava o `tq3` de
      4/16 voltas, que diverge a partir da 4a/7a posicao;
    * **|d lp(top-1)| < `margin_nat`** nat na 1a posicao;
    * **KLD truncada do 1o passo <= `kld_p1_max`** — o unico numero que separa o `bf16`
      (0,0121) do `tq3` ja' na 1a volta (0,0294), com o piso A/A em 0,0.

    `codec` e' a tag do braco (quando conhecida): codec de LINHA (`tq2`..`tq5`) e' recusado
    por **decisao** (t2741/t2753), nao por sorte de prompt — o brief da t2759 e' explicito em
    "tq3 continua recusado". A identidade da continuacao (horizonte) fica como informacao.
    """
    n = min(len(ref), len(braco))
    posicoes = []
    for i in range(n):
        a, b = ref[i], braco[i]
        posicoes.append({
            "pos": i,
            "lp1_ref": lp1(a), "lp1_braco": lp1(b),
            "d_lp1": (lp1(b) - lp1(a)) if (lp1(a) is not None and lp1(b) is not None) else None,
            "top1_ref": top1_id(a), "top1_braco": top1_id(b),
            "top1_igual": bool(top1_id(a) == top1_id(b)),
            "margin_ref": margin(a), "margin_braco": margin(b),
            "kld": kld_trunc(a, b),
        })
    primeira = posicoes[0] if posicoes else {}
    d1 = primeira.get("d_lp1")
    kld1 = primeira.get("kld")
    distintos = [i for i, p in enumerate(posicoes) if not p["top1_igual"]]
    codec = (str(codec).strip().lower() if codec else None)
    motivos = []
    if codec is not None and codec in ROW_CODECS_REFUSED:
        motivos.append("codec %s recusado por decisao (t2741/t2753): codec de linha compoe "
                       "erro a partir da 4a volta" % codec)
    if not posicoes:
        motivos.append("sem posicoes: instrumento nao devolveu probabilidades")
    if not primeira.get("top1_igual"):
        motivos.append("1o token diverge")
    if distintos:
        motivos.append("top-1 diverge nas posicoes %s" % ",".join(str(i) for i in distintos))
    if d1 is None or abs(d1) >= margin_nat:
        motivos.append("|d lp(top-1)| = %s nat (teto %s)"
                       % ("n/d" if d1 is None else "%.4f" % abs(d1), margin_nat))
    if kld1 is None or kld1 > kld_p1_max:
        motivos.append("KLD p1 = %s (teto %s)"
                       % ("n/d" if kld1 is None else "%.4f" % kld1, kld_p1_max))
    res = {
        "posicoes": posicoes,
        "n_posicoes": n,
        "posicoes_cobertas": len(ref) == len(braco),
        "codec": codec,
        "primeiro_token_identico": bool(primeira.get("top1_igual")),
        "top1_igual": bool(primeira.get("top1_igual")),
        "top1_igual_em": sum(1 for p in posicoes if p["top1_igual"]),
        "top1_todas": bool(posicoes) and not distintos,
        "d_lp1": d1,
        "d_lp1_max": max((abs(p["d_lp1"]) for p in posicoes
                          if p.get("d_lp1") is not None), default=None),
        "margem_ref": primeira.get("margin_ref"),
        "margem_braco": primeira.get("margin_braco"),
        "d_margem": (None if (primeira.get("margin_ref") is None
                              or primeira.get("margin_braco") is None)
                     else primeira["margin_braco"] - primeira["margin_ref"]),
        "kld_media": _media([p["kld"] for p in posicoes]),
        "kld_p1": kld1,
        "gate": {"margin_nat": margin_nat, "kld_p1_max": kld_p1_max,
                 "top1_todas": True, "primeiro_token": True},
        "motivos": motivos,
    }
    res["aprovado"] = not motivos
    return res


# ------------------------------------------------------------------ engine
def http(host: str, port: int, path: str, body: dict | None = None,
         timeout: float = 3600.0):
    url = "http://%s:%d%s" % (host, port, path)
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data,
                                 headers={"Content-Type": "application/json"},
                                 method="POST" if body is not None else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
    return json.loads(raw)


def probe(host: str, port: int, prompt: str, n_predict: int = 8, n_probs: int = 40,
          slot: int | None = None, temperature: float = 0.0, top_k: int = 40,
          timeout: float = 3600.0) -> dict:
    """Uma medida de logprobs: `n_predict` posicoes com o top-`n_probs` de cada uma.

    `temperature: 0` fixa a escolha gulosa (a identidade do 1o token e' parte do gate) e
    `top_k >= n_probs` impede a cadeia de truncar a lista antes de `populate_token_probs`.
    """
    body = {"prompt": prompt, "n_predict": int(n_predict), "temperature": float(temperature),
            "top_p": 1.0, "min_p": 0.0, "repeat_penalty": 1.0, "seed": 1234,
            "n_probs": int(n_probs), "top_k": int(top_k), "cache_prompt": True,
            "stream": False}
    if slot is not None:
        body["id_slot"] = int(slot)
    doc = http(host, port, "/completion", body, timeout=timeout)
    return {"prompt": prompt, "n_predict": int(n_predict), "n_probs": int(n_probs),
            "slot": slot, "content": doc.get("content", ""),
            "content_sha": hashlib.sha256(
                doc.get("content", "").encode("utf-8", "surrogatepass")).hexdigest(),
            "timings": {k: (doc.get("timings") or {}).get(k) for k in
                        ("prompt_n", "cache_n", "predicted_n", "prompt_ms", "predicted_ms")},
            "posicoes": parse_positions(doc),
            "_raw_keys": sorted((doc.get("completion_probabilities") or [{}])[0].keys())
            if doc.get("completion_probabilities") else []}


def _carregar(path: str) -> dict:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="sonda de logprobs e margem do cofre frio")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("probe", help="mede top-k por posicao no engine")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--prompt", default="")
    p.add_argument("--prompt-file", default="")
    p.add_argument("--slot", type=int, default=None)
    p.add_argument("--n-predict", type=int, default=8)
    p.add_argument("--n-probs", type=int, default=40)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("-o", "--out", default="")

    c = sub.add_parser("compare", help="veredito de um braco contra a referencia")
    c.add_argument("ref")
    c.add_argument("braco")
    c.add_argument("--codec", default="",
                   help="tag do braco (tq3, none+bf16...); codec de linha e' recusado")

    args = ap.parse_args(argv)
    if args.cmd == "compare":
        ref, braco = _carregar(args.ref), _carregar(args.braco)
        codec = args.codec or braco.get("codec") or ref.get("codec") or None
        res = compare(ref.get("posicoes") or [], braco.get("posicoes") or [], codec=codec)
        res["ref"] = args.ref
        res["braco"] = args.braco
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0 if res["aprovado"] else 3

    prompt = args.prompt
    if args.prompt_file:
        with open(args.prompt_file, encoding="utf-8") as fh:
            prompt = fh.read()
    res = probe(args.host, args.port, prompt, n_predict=args.n_predict,
                n_probs=args.n_probs, slot=args.slot, top_k=args.top_k)
    res["margem_p1"] = margin(res["posicoes"][0]) if res["posicoes"] else None
    res["lp1_p1"] = lp1(res["posicoes"][0]) if res["posicoes"] else None
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=2, sort_keys=True)
    print(json.dumps({k: res[k] for k in ("content", "margem_p1", "lp1_p1", "timings")},
                     indent=2, sort_keys=True))
    if not res["posicoes"]:
        print("SEM PROBABILIDADES: instrumento quebrado (ver docstring)", file=sys.stderr)
        return 4
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
