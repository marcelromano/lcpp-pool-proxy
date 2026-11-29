"""t2369: gate de tráfego real do request-log — números e filtro por campanha.

Prova o que o gate promete (sem GPU, sem rede, só o arquivo):

* `origin.campaign` separa bancada de tráfego real; o veredito é calculado só no real;
* `evitável = max(0, min(prefixo_reaproveitável, prompt) - cache_n)`, segundos pela taxa de
  prefill MEDIDA no request — registro sem `prefix_reusable_tokens` é "não medido", não zero;
* a janela conta do fim do arquivo (`--days`), como no t2368;
* CLI: tabela/JSON, `--include-campaign` e `--fail-on-red` com o código de saída declarado.
"""
from __future__ import annotations

import json

from pool_proxy import request_log_gate as gate


def rec(ts, *, campaign=None, prompt=1000, cache_n=0, rate=500.0, reusable=None,
        best_other=None, status=200, prompt_ms=None):
    row = {"timestamp": ts, "status": status,
           "timings": {"prompt_n": int(prompt) - int(cache_n), "cache_n": int(cache_n),
                       "prompt_per_second": rate,
                       "prompt_ms": prompt_ms if prompt_ms is not None else (prompt / rate) * 1000.0}}
    row["prompt_tokens"] = int(prompt)
    if campaign:
        row["origin"] = {"campaign": campaign, "model_group": "batch/27b"}
    if reusable is not None or best_other is not None:
        block = {}
        if reusable is not None:
            block["backend"] = int(reusable)
        if best_other is not None:
            block["best_other"] = int(best_other)
        block["prompt_tokens"] = int(prompt)
        block["product"] = "27b"
        row["prefix_reusable_tokens"] = block
    return row


# ------------------------------------------------------------------ contas
def test_evitavel_e_limitado_ao_prompt_e_desconta_o_cache():
    row = rec("2026-11-27T00:00:00+00:00", prompt=1000, reusable=12050, cache_n=400)
    assert gate.reusable_tokens(row) == 1000          # clamp no tamanho do prompt
    assert gate.avoidable_tokens(row) == 600          # 1000 - 400 de cache
    row2 = rec("2026-11-27T00:00:00+00:00", prompt=1000, reusable=300, best_other=900, cache_n=850)
    assert gate.reusable_tokens(row2) == 900          # o melhor outro slot conta
    assert gate.avoidable_tokens(row2) == 50


def test_registro_nao_medido_nao_vira_zero():
    row = rec("2026-11-27T00:00:00+00:00", prompt=1000)
    assert gate.reusable_tokens(row) is None
    assert gate.avoidable_tokens(row) is None
    row0 = rec("2026-11-27T00:00:00+00:00", prompt=1000, reusable=0, best_other=0)
    assert gate.reusable_tokens(row0) == 0            # medido e zero é diferente de não medido


def test_sem_prompt_nao_da_para_atribuir_prefixo():
    row = rec("2026-11-27T00:00:00+00:00", prompt=1000, reusable=512)
    row.pop("prompt_tokens")
    row["timings"].pop("prompt_n")
    assert gate.prompt_tokens(row) is None
    assert gate.reusable_tokens(row) is None


def test_campanha_fica_fora_do_gate_real():
    rows = [rec("2026-11-27T00:00:00+00:00", campaign="t2369", prompt=20000, reusable=19000),
            rec("2026-11-27T10:00:00+00:00", prompt=20000, reusable=19000, cache_n=19000)]
    out = gate.summarize(rows)
    assert out["groups"]["campaign"]["requests"] == 1
    assert out["groups"]["real"]["requests"] == 1
    # o pedido real reaproveitou tudo: evitável 0 -> gate vermelho (nada a ganhar)
    assert out["gate"]["ok"] is False
    assert out["gate"]["avoidable_fraction"] in (0, 0.0)
    # a campanha não entra no denominador do gate
    assert out["groups"]["real"]["prompt_tokens"] == 20000


def test_gate_verde_pelos_dois_criterios():
    # 20 % dos tokens PREFILLADOS evitáveis (>=10 %); o denominador é prompt_n, como no t2368
    rows = [rec("2026-11-27T00:00:00+00:00", prompt=20000, reusable=4000, cache_n=0)]
    out = gate.summarize(rows)
    assert out["gate"]["ok"] is True
    assert out["gate"]["avoidable_fraction"] == 0.2
    assert out["groups"]["real"]["prefill_tokens"] == 20000
    # com cache, o denominador cai para o que foi de fato prefillado (prompt_n)
    rows2 = [rec("2026-11-27T00:00:00+00:00", prompt=20000, reusable=6000, cache_n=2000)]
    out2 = gate.summarize(rows2)
    assert out2["groups"]["real"]["prefill_tokens"] == 18000
    assert out2["gate"]["avoidable_fraction"] == 0.2222
    # 9,5 % dos tokens (abaixo de 10 %); mas s/h >= 5 (prefill lento: 100 tok/s)
    rows = [rec(f"2026-11-27T{h:02d}:00:00+00:00", prompt=20000, reusable=1900, cache_n=0,
                rate=100.0)
            for h in range(12)]
    out = gate.summarize(rows)
    assert out["gate"]["avoidable_fraction"] < gate.GATE_MIN_FRACTION
    assert out["gate"]["avoidable_s_per_h"] > gate.GATE_MIN_S_PER_H
    assert out["gate"]["ok"] is True


def test_cobertura_publicada_para_nao_ler_parcial_como_total():
    rows = [rec("2026-11-27T00:00:00+00:00", prompt=1000, reusable=500),
            rec("2026-11-27T00:00:01+00:00", prompt=1000)]
    out = gate.summarize(rows)
    real = out["groups"]["real"]
    assert real["measured_requests"] == 1
    assert real["measured_fraction"] == 0.5
    assert real["avoidable_tokens"] == 500


def test_janela_conta_do_fim_do_arquivo():
    rows = [rec("2026-11-01T00:00:00+00:00", prompt=1000, reusable=500),
            rec("2026-11-27T00:00:00+00:00", prompt=1000, reusable=500)]
    out = gate.summarize(rows, days=7)
    assert out["window"]["end"].startswith("2026-11-27")
    assert out["groups"]["real"]["requests"] == 1        # o de 11-01 caiu fora da janela


def test_load_e_cli(tmp_path, capsys):
    path = tmp_path / "request-log.jsonl"
    valid = [rec("2026-11-20T00:00:00+00:00", campaign="t2181-sweep", prompt=20000, reusable=19000),
             rec("2026-11-27T00:00:00+00:00", prompt=20000, reusable=19000)]
    path.write_text("\n".join([json.dumps(r) for r in valid] + ["{linha invalida"]) + "\n",
                    encoding="utf-8")
    assert len(gate.load(path)) == 2
    rc = gate.main([str(path), "--days", "0", "--json"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["groups"]["campaign"]["requests"] == 1
    assert set(out["groups"]) == {"campaign", "real"}
    assert "gate_all" not in out
    rc = gate.main([str(path), "--days", "0", "--include-campaign", "--fail-on-red"])
    assert rc == 0                       # 95 % dos tokens evitáveis -> verde
    text = capsys.readouterr().out
    assert "gate tráfego real: VERDE" in text
    red = tmp_path / "red.jsonl"
    red.write_text(json.dumps(rec("2026-11-27T00:00:00+00:00", prompt=20000,
                                  reusable=19000, cache_n=19000)) + "\n", encoding="utf-8")
    assert gate.main([str(red), "--fail-on-red"]) == 1
