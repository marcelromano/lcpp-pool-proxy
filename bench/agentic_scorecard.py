"""Placares F-998/F-1000: roda os braços do replay agêntico e grava JSON por janela.

Uso (de `containers/pool-proxy`):

    python -m bench.agentic_scorecard \
      --trace D:/work/llama-coordinator/work/t3208/traces/primary.jsonl \
      --out D:/work/llama-coordinator/work/t3208/scorecards/primary.json \
      --group task/moe --sessions 12 --manifest <primary.manifest.json>

O scorecard publica, para cada braço e para o A/A, `%turnos_frios` e a razão
`tokens_reutilizados/tokens_entrada` como **baseline registrada**, sem meta de
desempenho. Nenhum número aqui é previsão de ganho: são contadores do modelo de
custo calibrado pelo próprio traço redigido, não medição de GPU ou produção.

F-1018: publica também `epoch_observado.trocas_de_epoch_observadas` (e o mesmo
número em `baseline_registrada`/`baseline` dos braços), contagem determinística
de trocas de `board_epoch`/`slot_epoch` reais entre pares consecutivos de turnos
observados por sessão. Sem epoch observado o valor é `None`, nunca zero inventado.
"""
from __future__ import annotations

import argparse
import asyncio
import json
from collections import defaultdict
from pathlib import Path

from bench import agentic_replay as replay


def trocas_de_epoch_observadas(rows: list[dict]) -> dict:
    """Conta trocas do epoch real do traço, por sessão, na ordem de `turn_order`.

    Regra F-1018 (determinística, CPU, sobre as próprias linhas do scorecard):

    * O epoch é a chave opaca de `replay.trace_epoch`: `board_epoch` e/ou
      `slot_epoch` reais (F-999/F-1011). `slot` sozinho é o DONO da célula, não
      epoch: troca de slot com epoch estável NÃO conta.
    * Conta pares consecutivos de turnos **observados**, não turnos totais. Um
      turno sem epoch é ignorado: não cria troca artificial e não interrompe a
      comparação com o último epoch observado da sessão — a mesma regra de
      `observed_epoch` usada pelo replay para disparar `epoch_restart`.
    * Sessão com um único turno observado contribui 0 trocas (não há par).
      Sem nenhum epoch observado no traço, o total é `None` (não medido),
      nunca zero inventado; sessões sem epoch ficam `None` em `por_sessao`.
    * É descrição do traço redigido para o replay/hipótese: não é medição de
      engine, evidência de paridade nem `EVIDENCE tipo=real`.
    """
    by_session: dict[str, list[tuple[int, float, int, dict]]] = defaultdict(list)
    for idx, row in enumerate(rows):
        try:
            turn = int(row.get("turn_order") if row.get("turn_order") is not None else 0)
        except (TypeError, ValueError):
            turn = 0
        try:
            arrival = float(row.get("arrival_s") if row.get("arrival_s") is not None else 0.0)
        except (TypeError, ValueError):
            arrival = 0.0
        by_session[str(row.get("session") or "__sem_sessao__")].append(
            (turn, arrival, idx, row))

    por_sessao: dict[str, int | None] = {}
    turnos_com_epoch = 0
    turnos_sem_epoch = 0
    pares = 0
    for sid, itens in by_session.items():
        itens.sort(key=lambda item: (item[0], item[1], item[2]))
        epochs: list[str] = []
        for _turn, _arrival, _idx, row in itens:
            epoch, _source = replay.trace_epoch(row)
            if epoch is None:
                turnos_sem_epoch += 1
                continue
            epochs.append(epoch)
            turnos_com_epoch += 1
        if not epochs:
            por_sessao[sid] = None
            continue
        por_sessao[sid] = sum(1 for a, b in zip(epochs, epochs[1:]) if a != b)
        pares += len(epochs) - 1

    total = (sum(v for v in por_sessao.values() if v is not None)
             if turnos_com_epoch else None)
    return {
        "trocas_de_epoch_observadas": total,
        "regra": "pares consecutivos de turnos com epoch observado, por sessão, em turn_order "
                 "(desempate: arrival_s, ordem do arquivo); turnos sem epoch são ignorados",
        "fonte": "board_epoch/slot_epoch reais do traço redigido (F-999/F-1011); "
                 "`slot` sozinho não conta troca",
        "turnos_com_epoch": turnos_com_epoch,
        "turnos_sem_epoch": turnos_sem_epoch,
        "sessoes_com_epoch": sum(1 for v in por_sessao.values() if v is not None),
        "sessoes_sem_epoch": sum(1 for v in por_sessao.values() if v is None),
        "pares_consecutivos_observados": pares,
        "por_sessao": por_sessao,
        "meta_de_desempenho": None,
        "rotulo": "replay/hipótese sobre traço redigido; não é medição de engine nem EVIDENCE tipo=real",
    }


def baseline(arm: dict, epoch_info: dict | None = None) -> dict:
    """Linha de base registrada; `None` explícito quando o denominador não existe."""
    completed = int(arm.get("turns_completed") or 0)
    cold = int(arm.get("cold_turns") or 0)
    reused = int(arm.get("kv_reused_tokens") or 0)
    inputs = int(arm.get("input_tokens") or 0)
    hits = int(arm.get("kv_hits") or 0)
    cross = int(arm.get("cross_owner_hits") or 0)
    out = {
        "%turnos_frios": round(100.0 * cold / completed, 2) if completed else None,
        "tokens_reutilizados/tokens_entrada": round(reused / inputs, 4) if inputs else None,
        "turnos_concluidos": completed,
        "turnos_frios": cold,
        "tokens_reutilizados": reused,
        "tokens_entrada": inputs,
        "medicao": "replay offline; modelo de custo calibrado no traço redigido",
        "meta_de_desempenho": None,
    }
    if epoch_info is not None:
        # Contagem do traço, independente do braço: mesma sessão/ordem para todos.
        out["trocas_de_epoch_observadas"] = epoch_info["trocas_de_epoch_observadas"]
    if arm.get("kv_arm") == "prefix_share_hypothesis":
        # F-1004: só sob a hipótese do bloco compartilhado; `None` sem hit algum.
        out["proporcao_doador_diferente_dono"] = round(cross / hits, 4) if hits else None
        out["hits_doador_diferente_dono"] = cross
        out["invalidacoes_kv"] = int(arm.get("kv_invalidations") or 0)
    return out


async def scorecard(trace: str | Path, *, group: str, sessions: int,
                    seed: int = 998, manifest: str | Path | None = None) -> dict:
    rows = replay.load_trace(trace)
    if group and group != "all":
        rows = [r for r in rows if r.get("model_group") == group]
    coverage = None
    if manifest is not None:
        coverage = json.loads(Path(manifest).read_text(encoding="utf-8")).get("coverage")
    epoch_info = trocas_de_epoch_observadas(rows)
    arms = ("aa", "rr", "f937", "f943", "prefix", "share_off")
    out: dict[str, object] = {
        "schema": "agentic-scorecard/2",
        "trace": str(trace), "model_group": group or "all",
        "sessions": sessions, "seed": seed,
        "trace_rows": len(rows),
        "cobertura_export": coverage,
        "epoch_observado": epoch_info,
        "arms": {},
        "baseline_registrada": None,
        "limits": [
            "modelo de custo calibrado por mediana do próprio traço; não é medição em GPU",
            "cache simulado por LCP de ids sintéticos; piso = cache_reuse_tokens medido, senão cache_n; sem tokens brutos",
            "turnos frios = turnos admitidos com zero token reutilizado no replay; razão usa tokens de entrada admitidos",
            "baseline é registro descritivo do A/A; não é meta, evidência de paridade nem autorização de janela",
            "pausa de ferramenta = diferença de chegada entre turnos da mesma sessão",
            "braço prefix = hipótese de bloco compartilhado por sessão com chave (backend, epoch); "
            "proporcao_doador_diferente_dono é contagem da simulação, não medição",
            "F-1011: cache_reuse_tokens (reuso medido) tem precedência sobre cache_n; epoch do KV vem de board_epoch/slot_epoch observados e troca de epoch invalida o bloco",
            "F-1011: slot observado define o dono da célula; prefix_share_tokens/failed_reason ausentes são None e não viram piso de hit; saída é hipótese/replay, nunca EVIDENCE tipo=real",
            "F-1018: trocas_de_epoch_observadas conta pares consecutivos de turnos com board_epoch/slot_epoch reais, por sessão, em turn_order; turno sem epoch é ignorado (não cria troca) e sem nenhum epoch observado o total é None, nunca zero inventado; `slot` sozinho não conta; é contagem do traço para a hipótese/replay, não medição de engine nem EVIDENCE tipo=real",
        ],
    }
    for arm in arms:
        result = await replay.run_arm(
            arm, rows, seed=seed, closed=True,
            model_group="" if group == "all" else group,
            max_sessions=sessions, max_events=2000)
        result["baseline"] = baseline(result, epoch_info)
        out["arms"][arm] = result
    aa = out["arms"]["aa"]
    repeat = await replay.run_arm("aa", rows, seed=seed, closed=True,
                                  model_group="" if group == "all" else group,
                                  max_sessions=sessions, max_events=2000)
    keys = ("decisions", "status", "reasons", "turns_completed", "goodput_tokens",
            "cold_prefill_tokens", "clock_s", "kv_reused_tokens", "input_tokens", "cold_turns",
            "kv_hits", "cross_owner_hits")
    out["aa_reproducible"] = all(aa[k] == repeat[k] for k in keys)
    out["aa_repeat_keys"] = {k: repeat[k] for k in keys}
    out["baseline_registrada"] = {
        "origem": "aa",
        **baseline(aa, epoch_info),
        "cobertura_export": coverage,
        "meta_de_desempenho": None,
    }
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trace", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--group", default="task/moe")
    ap.add_argument("--sessions", type=int, default=12)
    ap.add_argument("--seed", type=int, default=998)
    ap.add_argument("--manifest", help="manifesto do export, para publicar cobertura no scorecard")
    args = ap.parse_args(argv)
    result = asyncio.run(scorecard(args.trace, group=args.group,
                                   sessions=args.sessions, seed=args.seed,
                                   manifest=args.manifest))
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
                    encoding="utf-8")
    print(json.dumps({"out": str(path), "rows": result["trace_rows"],
                      "aa_reproducible": result["aa_reproducible"],
                      "trocas_de_epoch_observadas": result["epoch_observado"]["trocas_de_epoch_observadas"],
                      "baseline_registrada": result["baseline_registrada"],
                      "arms": {k: {m: v[m] for m in ("turns_completed", "ttft_p50_ms",
                                                     "ttft_p95_ms", "cold_prefill_tokens",
                                                     "kv_reused_tokens")}
                               for k, v in result["arms"].items()}}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
