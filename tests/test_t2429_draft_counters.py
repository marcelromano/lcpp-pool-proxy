"""t2429/F-102 — `pool_draft_*` sobrevive ao restart do pool (`CounterStore`).

O defeito fechado (limite (b) do §2 da t2426): os contadores de draft do F-099 eram **por
processo**. Um restart do pool-proxy zerava `pool_draft_tokens_total`/`_accepted_total`/
`_rounds_total` e a gauge `pool_draft_per_round` recomeçava do zero no meio do dia — a mesma
classe que a t2401 fechou para `unit_state_ops`/`virtual_slots`.

O que se prova aqui (CPU, sem rede/engine):

* o retrato (`Metrics.counters_payload`) carrega as três series do draft, ordenadas;
* `Metrics.restore_counters` **soma** (contador monotonico: o restart continua de onde parou)
  e ignora linha inválida/zerada/negativa (nunca inventa número);
* restart **simulado de verdade**: `Metrics` → `CounterStore.save` → `CounterStore.load` →
  `Metrics` novo → `render()` com a mesma gauge `draft/rodada` (tokens/rodadas acumulados);
* o retrato sobrevive ao formato versionado do arquivo (round-trip JSON), inclusive com
  `saved_at` — o leitor é tolerante e nada novo quebra a versão 1.
"""
from __future__ import annotations

import json

from pool_proxy.obs.counters import FILENAME, VERSION, CounterStore
from pool_proxy.obs.metrics import Metrics

MODEL = "qwen3.6-35b"
BACKEND = "amd"


def _observe(metrics: Metrics, n: int, accepted: int, rounds: int,
             model: str = MODEL, backend: str = BACKEND) -> None:
    metrics.draft_observe({"model": model, "backend": backend,
                           "draft": {"n": n, "accepted": accepted, "rounds": rounds}})


def test_retrato_carrega_o_trio_do_draft():
    m = Metrics()
    _observe(m, 590, 107, 149)
    _observe(m, 200, 60, 50, model="outro")
    payload = m.counters_payload()
    # ordenado por (modelo, backend): "outro" < "qwen3.6-35b"
    assert payload["draft_tokens"] == [["outro", BACKEND, 200], [MODEL, BACKEND, 590]]
    assert payload["draft_accepted"] == [["outro", BACKEND, 60], [MODEL, BACKEND, 107]]
    assert payload["draft_rounds"] == [["outro", BACKEND, 50], [MODEL, BACKEND, 149]]
    # nada de série zerada no retrato (mesma regra do expositor)
    vazio = Metrics().counters_payload()
    assert vazio["draft_tokens"] == [] and vazio["draft_rounds"] == []


def test_restore_soma_e_ignora_linha_invalida():
    m = Metrics()
    restaurados = m.restore_counters({
        "draft_tokens": [[MODEL, BACKEND, 590], [MODEL, BACKEND, -1], ["x", "y", 0],
                         ["malformado"], ["a", "b", "3"], None],
        "draft_accepted": [[MODEL, BACKEND, 107]],
        "draft_rounds": [[MODEL, BACKEND, 149]],
    })
    # 4 boas: tokens 590 + accepted 107 + rounds 149 + a linha com `"3"` (string numerica e'
    # aceita, como nos demais restores); negativa, zero, malformada e `None` ficam de fora.
    assert restaurados == 4
    assert m.draft_tokens[(MODEL, BACKEND)] == 590
    assert m.draft_accepted[(MODEL, BACKEND)] == 107
    assert m.draft_rounds[(MODEL, BACKEND)] == 149
    assert ("x", "y") not in m.draft_tokens      # zero não cria chave
    assert m.draft_tokens[("a", "b")] == 3
    assert [r for r in m.counters_payload()["draft_tokens"] if r[0] == "x"] == []


def test_restore_de_payload_ausente_nao_muda_nada():
    m = Metrics()
    _observe(m, 10, 4, 6)
    before = m.counters_payload()
    assert m.restore_counters(None) == 0
    assert m.restore_counters({}) == 0
    assert m.counters_payload() == before


def test_restart_simulado_mantem_a_profundidade_do_draft(tmp_path):
    arquivo = tmp_path / "state" / FILENAME
    store = CounterStore(str(arquivo))
    antes = Metrics()
    _observe(antes, 590, 107, 149)
    assert store.save(antes.counters_payload()) is True

    # arquivo versionado e legível por qualquer leitor (aditivo dentro da versão 1)
    disco = json.loads(arquivo.read_text(encoding="utf-8"))
    assert disco["version"] == VERSION
    assert disco["draft_rounds"] == [[MODEL, BACKEND, 149]]

    # "restart do pool": processo novo, mesmo arquivo de estado
    depois = Metrics()
    assert depois.restore_counters(CounterStore(str(arquivo)).load()) == 3
    texto = depois.render([])
    assert f'pool_draft_tokens_total{{model="{MODEL}",backend="{BACKEND}"}} 590' in texto
    assert f'pool_draft_accepted_total{{model="{MODEL}",backend="{BACKEND}"}} 107' in texto
    assert f'pool_draft_rounds_total{{model="{MODEL}",backend="{BACKEND}"}} 149' in texto
    assert f'pool_draft_per_round{{model="{MODEL}",backend="{BACKEND}"}} 3.9597' in texto

    # o processo novo continua somando em cima do retrato (contador monotonico)
    _observe(depois, 200, 60, 50)
    assert depois.draft_tokens[(MODEL, BACKEND)] == 790
    assert depois.draft_rounds[(MODEL, BACKEND)] == 199
    assert '3.9698' in depois.render([])       # 790/199


def test_retrato_sem_draft_de_processo_antigo_e_tolerado(tmp_path):
    """Retrato gravado antes da t2429 (sem as chaves) sobe sem erro e sem número inventado."""
    arquivo = tmp_path / "state" / FILENAME
    arquivo.parent.mkdir(parents=True, exist_ok=True)
    arquivo.write_text(json.dumps({"version": VERSION,
                                   "unit_state_ops": [["amd", "save", "ok", 2]]}),
                       encoding="utf-8")
    m = Metrics()
    assert m.restore_counters(CounterStore(str(arquivo)).load()) == 1
    assert m.counters_payload()["draft_tokens"] == []
    assert m.draft_rounds == {}
