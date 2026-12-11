#!/usr/bin/env python3
"""value_gate.py — portao de **nao-regressao do valor** da retencao (t2728, item 4).

Terceira sugestao da t2724 ("gate de nao-regressao do valor no deploy"): a politica por
valor (`scheduler/vaultvalue.py`) decide o que fica no quente, o que vai ao frio e o que e'
descartado. Mudar um peso de P(volta), a taxa de prefill de um produto ou o custo de escrita
nao quebra teste nenhum — so' piora (ou melhora) o **liquido** de prefill-segundos no replay.

Este portao roda o replay **deterministico** (`tools/orcamento_replay.py --sintetico kvq`:
4 sessoes kvq de 500k tokens + 12 curtas, o cenario do teto de 2-3 longas do dono) e compara
o liquido de cada politica com a **baseline versionada** (`tools/value-baseline.json`), que
carrega a data e o commit em que foi pinada.

    rc 0   sem regressao (dentro da tolerancia)
    rc 10  REGRESSAO: alguma politica perdeu liquido alem da tolerancia
    rc 12  nao consegui rodar (import/replay/baseline ausente ou ilegivel)
    rc 2   uso errado

Uso (do diretorio `containers/pool-proxy/`):

    python tools/value_gate.py                      # portao (usa a baseline versionada)
    python tools/value_gate.py --json                # 1 linha JSON (schema value-gate/1)
    python tools/value_gate.py --write-baseline      # repina (exige motivo: --motivo)
    python tools/value_gate.py --tolerancia 0.05     # 5% de folga (default 2%)

CPU pura: nao toca pool, engine, `/kvslots`, `/kvslots-cold*` nem GPU.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent
POOL = AQUI.parent
if str(POOL) not in sys.path:
    sys.path.insert(0, str(POOL))
if str(AQUI) not in sys.path:
    sys.path.insert(0, str(AQUI))

BASELINE = AQUI / "value-baseline.json"
#: Metricas comparadas por politica. `liquido_s` e' o ganho (maior = melhor); as outras sao
#: contagens/custos que nao podem piorar (menor = melhor).
GANHO = "liquido_s"
CUSTOS = ("custo_total_s", "prefill_pago_s", "refused_no_space", "cold_gib")
POLITICAS = ("lru", "t2716", "valor")


def _replay(**kw) -> dict:
    """Roda o replay sintetico deterministico (import tardio: o portao nunca falha no import)."""
    import orcamento_replay as replay

    turnos = replay.turns_sinteticos("kvq")
    return replay.comparar(turnos, frio=True, **kw)


def _metricas(tabela: dict) -> dict:
    saida: dict[str, dict[str, float]] = {}
    for politica, linha in tabela["policies"].items():
        if politica not in POLITICAS:
            continue
        saida[politica] = {nome: round(float(linha.get(nome) or 0.0), 3)
                           for nome in (GANHO,) + CUSTOS}
    saida["_turns"] = {"turnos": int(tabela.get("turns") or 0),
                       "sessoes": int(tabela.get("sessions") or 0)}
    return saida


def coletar(**kw) -> dict:
    """Retrato atual (baseline e o mesmo formato: `metricas` + procedencia)."""
    return _metricas(_replay(**kw))


def comparar(baseline: dict, atual: dict, *, tolerancia: float = 0.02) -> list[dict]:
    """Regressoes por politica/metrica (lista vazia = portao verde)."""
    problemas: list[dict] = []
    base = baseline.get("metricas") or {}
    for politica in POLITICAS:
        esperado = base.get(politica) or {}
        obtido = atual.get(politica) or {}
        if not esperado:
            problemas.append({"politica": politica, "metrica": "*", "motivo": "baseline "
                              "sem a politica (repine com --write-baseline)"})
            continue
        ganho_base = float(esperado.get(GANHO) or 0.0)
        ganho_novo = float(obtido.get(GANHO) or 0.0)
        # Vale para ganho positivo e negativo: o limite e' a baseline menos a tolerancia
        # RELATIVA a ela (o liquido do LRU e' negativo por construcao no cenario kvq).
        limite = ganho_base - abs(ganho_base) * float(tolerancia)
        if ganho_base != 0.0 and ganho_novo < limite:
            problemas.append({"politica": politica, "metrica": GANHO,
                              "baseline": ganho_base, "atual": ganho_novo,
                              "perda_rel": round((ganho_base - ganho_novo)
                                                 / abs(ganho_base), 4)})
        for nome in CUSTOS:
            antes = float(esperado.get(nome) or 0.0)
            agora = float(obtido.get(nome) or 0.0)
            if antes <= 0:
                continue
            if nome == "cold_gib":
                # bytes escritos no frio: +20% e' regressao (copia que nao se paga)
                if agora > antes * (1.0 + float(tolerancia) * 10):
                    problemas.append({"politica": politica, "metrica": nome,
                                      "baseline": antes, "atual": agora})
                continue
            if agora > antes * (1.0 + float(tolerancia)):
                problemas.append({"politica": politica, "metrica": nome,
                                  "baseline": antes, "atual": agora})
    return problemas


def _fmt(saida: dict) -> str:
    linhas = ["value_gate: politica x liquido_s (ganho de prefill sobre o LRU)"]
    atual = saida["metricas"]
    base = (saida.get("baseline") or {}).get("metricas") or {}
    for politica in POLITICAS:
        agora = float((atual.get(politica) or {}).get(GANHO) or 0.0)
        antes = float((base.get(politica) or {}).get(GANHO) or 0.0)
        linhas.append(f"  {politica:8} {agora:>14.1f} s"
                      + (f"   (baseline {antes:.1f} s)" if base else ""))
    if saida["problemas"]:
        linhas.append("VEREDITO: REGRESSAO")
        for problema in saida["problemas"]:
            linhas.append("  - %s.%s: %s" % (problema["politica"],
                                             problema["metrica"],
                                             json.dumps({k: v for k, v in problema.items()
                                                         if k not in ("politica", "metrica")},
                                                        ensure_ascii=False)))
    else:
        linhas.append("VEREDITO: ok (sem regressao dentro de %.1f%%)"
                      % (100.0 * saida["tolerancia"]))
    return "\n".join(linhas)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--write-baseline", action="store_true")
    ap.add_argument("--motivo", default="")
    ap.add_argument("--tolerancia", type=float, default=0.02)
    ap.add_argument("--baseline", default=str(BASELINE))
    args = ap.parse_args(argv)
    caminho = Path(args.baseline)

    try:
        atual = coletar()
    except Exception as exc:                      # noqa: BLE001 - portao que quebra e' desligado
        print(f"value_gate: nao consegui rodar o replay ({type(exc).__name__}: {exc})")
        return 12

    if args.write_baseline:
        if not args.motivo.strip():
            print("value_gate: --write-baseline exige --motivo \"...\" (baseline que muda e' "
                  "dado do repositorio, com data e motivo)")
            return 2
        pin = {"schema": "value-gate/1", "motivo": args.motivo.strip(),
               "fonte": "tools/orcamento_replay.py --sintetico kvq",
               "metricas": atual}
        caminho.write_text(json.dumps(pin, indent=1, ensure_ascii=False, sort_keys=True) + "\n",
                           encoding="utf-8", newline="\n")
        print(f"value_gate: baseline regravada em {caminho}")
        return 0

    try:
        baseline = json.loads(caminho.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        print(f"value_gate: baseline ilegivel ({caminho}: {type(exc).__name__}); "
              f"rode --write-baseline --motivo \"...\"")
        return 12

    problemas = comparar(baseline, atual, tolerancia=float(args.tolerancia))
    saida = {"schema": "value-gate/1", "tolerancia": float(args.tolerancia),
             "ok": not problemas, "problemas": problemas, "metricas": atual,
             "baseline": baseline}
    if args.json:
        print(json.dumps({k: saida[k] for k in ("schema", "ok", "tolerancia", "problemas")},
                         ensure_ascii=False))
    else:
        print(_fmt(saida))
    return 0 if not problemas else 10


if __name__ == "__main__":
    raise SystemExit(main())
