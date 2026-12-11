"""t2824 — seleção de vítima do shadow de KV por valor: mochila em vez de densidade.

O que esta suíte prova (CPU puro: sem GPU, sem rede, sem engine):

1. **O objetivo é o certo**: minimizar `sum value_s` despejado sujeito a `sum bytes >= need`
   (mochila 0/1 de cobertura). A DP é EXATA contra força bruta quando a unidade de
   quantização é 1 byte, inclusive com teto de cardinalidade;
2. **As três garantias estruturais** (critério 1 da t2823 §3.6): a política nova nunca perde
   mais valor que o LRU (`value <= value(LRU)`), nunca despeja mais sessões que o LRU e nunca
   deixa de cobrir `need` — em 400 casos aleatórios e nos de borda (need 0, need > total,
   arquivos pequenos demais para a unidade do DP);
3. **O reparo da quantização**: a unidade cresce para caber no orçamento de operações e o
   conjunto final é reajustado para cobrir `need` exatamente (piso/soma), sem nunca cobrir a
   menos — o defeito que a primeira versão (teto arredondado para cima) tinha;
4. **A varredura real de 05/12 18:18-19:03** (`tests/fixtures/t2824_sweep_20261205.json`,
   copiada do journal pela t2823): a encarnação fechou em **−38 452,5 s** de net (39 425,5 s
   de prefill esperado sacrificados × 973,1 s preservados), a política antiga reproduz
   EXATAMENTE o agregado medido da varredura de 18:38 (mesmo conjunto de vítimas, `protect_s`
   0, `sacrifice_s` 734,85 s, net −734,85 s) e a política nova, sobre o MESMO `need` e os
   MESMOS bytes, perde menos valor e menos sessões (net +20 s, 3 vítimas contra 4);
5. **`evaluate` reporta a decisão**: `value_lru_s`, `value_value_s`, método (`dp`), garantia,
   custo do DP e o ótimo SEM o teto de sessões — o preço de "nunca mais sessões que o LRU"
   fica visível em vez de escondido.

O que a fixture NÃO é: um replay por sessão. O log de shadow do control-host guarda o agregado por
varredura (e um candidato completo); `v4_bytes` e o valor de cada sessão não são registrados.
O que é medido está declarado no campo `o_que_e_medido` da fixture; o `cenario_1848` é a
reconstrução declarada no campo `o_que_e_cenario` (números escolhidos para reproduzir o
agregado medido: conjunto de vítimas, `protect_s=0`, `sacrifice_s=734,85 s`).
"""
from __future__ import annotations

import itertools
import json
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "t2824_sweep_20261205.json"

from pool_proxy import kvvalue as kv  # noqa: E402


class Cand:
    """Candidato pronto para as duas políticas (`value_s` dado, não derivado do score)."""

    __slots__ = ("session_id", "bytes", "score", "last_active_at", "tokens", "turns",
                 "p_cont", "p_return", "e_remaining", "cold_s", "pattern", "product")

    def __init__(self, sid, nbytes, valor, *, idle_s=0.0, tokens=0, turns=1, pattern="oneshot",
                 product="27b"):
        self.session_id = sid
        self.bytes = int(nbytes)
        self.cold_s = float(valor)          # p_cont=p_return=e_rem=1 => value_s == cold_s
        self.p_cont = 1.0
        self.p_return = 1.0
        self.e_remaining = 1.0
        self.score = self.cold_s / max(1, self.bytes)
        self.last_active_at = -float(idle_s)
        self.tokens = tokens
        self.turns = turns
        self.pattern = pattern
        self.product = product


def _aleatorio(rng, n, max_bytes=40, max_valor=50.0):
    return [Cand(f"s{i}", rng.randint(1, max_bytes), round(rng.uniform(0.5, max_valor), 2),
                 idle_s=float(i)) for i in range(n)]


def _forca_bruta(itens, need, cap):
    """Ótimo por enumeração: (valor, cardinalidade) de cobertura de `need` com `<= cap`."""
    melhor = None
    for k in range(1, min(cap, len(itens)) + 1):
        for comb in itertools.combinations(range(len(itens)), k):
            if sum(int(itens[i].bytes) for i in comb) < need:
                continue
            valor = sum(kv.value_s(itens[i]) for i in comb)
            if melhor is None or valor < melhor[0] - 1e-9:
                melhor = (valor, k)
    return melhor


# ---------------------------------------------------------------------------
# 1. a DP é exata (unidade = 1 byte) contra força bruta
# ---------------------------------------------------------------------------


def test_dp_exata_contra_forca_bruta_com_e_sem_teto():
    rng = random.Random(20261207)
    for _ in range(120):
        itens = _aleatorio(rng, rng.randint(2, 8))
        need = rng.randint(1, 60)
        cap = rng.randint(1, len(itens))
        otimo = _forca_bruta(itens, need, cap)
        dp = kv.knapsack_victims(itens, need, cap, unit=1)
        if otimo is None:
            assert dp["method"] == "inviavel", (need, cap, dp["method"])
            continue
        assert dp["method"] == "dp"
        assert dp["value_s"] == pytest.approx(otimo[0], abs=1e-9)
        assert sum(int(s.bytes) for s in dp["items"]) >= need
        assert len(dp["items"]) <= cap
        # o otimo SEM teto vem no mesmo passe
        sem = _forca_bruta(itens, need, len(itens))
        assert dp["uncapped"]["value_s"] == pytest.approx(sem[0], abs=1e-9)
        assert dp["uncapped"]["value_s"] <= dp["value_s"] + 1e-9


def test_dp_nao_cobre_menos_que_o_need_com_unidade_grossa():
    """O teto arredondado para CIMA fazia o DP "cobrir" 144 B de um `need` de 147 B."""
    rng = random.Random(7)
    for _ in range(200):
        itens = _aleatorio(rng, rng.randint(2, 10), max_bytes=4000)
        total = sum(int(s.bytes) for s in itens)
        need = rng.randint(1, total)
        sel = kv.select_victims(itens, need)
        assert sum(int(s.bytes) for s in sel["items"]) >= need, (need, sel["ids"])


# ---------------------------------------------------------------------------
# 2. garantias: valor <= LRU, nº de sessões <= LRU, need coberto
# ---------------------------------------------------------------------------


def test_garantias_contra_o_lru_em_casos_aleatorios():
    rng = random.Random(4242)
    for _ in range(400):
        itens = _aleatorio(rng, rng.randint(2, 10))
        need = rng.randint(1, sum(int(s.bytes) for s in itens))
        sel = kv.select_victims(itens, need)
        lru = kv.lru_victims(itens, need)
        valor_novo = sum(kv.value_s(s) for s in sel["items"])
        valor_lru = sum(kv.value_s(s) for s in lru)
        # (a) cobertura: o despejo TEM de liberar `need`
        assert sum(int(s.bytes) for s in sel["items"]) >= need
        # (b) valor: nunca pior que a política viva (é o piso `lru` do comparador)
        assert valor_novo <= valor_lru + 1e-9
        # (c) cardinalidade: critério 1 da t2823 §3.6
        assert len(sel["items"]) <= len(lru)
        assert sel["method"] in ("dp", "greedy2", "lru")
        assert sel["value_lru_s"] == pytest.approx(valor_lru, abs=1e-9)


def test_densidade_antiga_despeja_mais_sessoes_pelo_mesmo_need():
    """O defeito da t2823 §3.3 isolado: densidade (valor/byte) não é valor absoluto.

    O LRU tira UMA sessão antiga e grande (2 GiB, 400 s). A política de densidade começa
    pelas três pequenas (valor/byte pior), mas elas somam só 900 MiB — então ela tira também
    a grande: MESMOS bytes + 1 sessão a mais e 15 s de prefill a mais. É a assinatura exata
    do que a t2823 mediu ("as mesmas 4 vítimas do LRU mais 2").
    """
    itens = [Cand("grande-antiga", 2 * 1024 ** 3, 400.0, idle_s=900),
             Cand("pequena-a", 300 * 1024 ** 2, 5.0, idle_s=60),
             Cand("pequena-b", 300 * 1024 ** 2, 5.0, idle_s=50),
             Cand("pequena-c", 300 * 1024 ** 2, 5.0, idle_s=40)]
    need = 1536 * 1024 ** 2                             # 1,5 GiB
    lru = kv.lru_victims(itens, need)
    densidade = kv.greedy_value_density_victims(itens, need)
    nova = kv.select_victims(itens, need)
    assert [s.session_id for s in lru] == ["grande-antiga"]           # 1 sessão, 2 GiB
    assert len(densidade) == 4                                        # 3 pequenas + a grande
    assert sum(int(s.bytes) for s in densidade) >= need
    valor_lru = sum(kv.value_s(s) for s in lru)
    valor_dens = sum(kv.value_s(s) for s in densidade)
    assert valor_dens == pytest.approx(415.0) and valor_dens > valor_lru
    assert [s.session_id for s in nova["items"]] == ["grande-antiga"]
    assert nova["value_s"] == pytest.approx(valor_lru)


def test_sem_pressao_nao_ha_vitima_e_need_maior_que_o_total_nao_explode():
    itens = [_C() for _C in (lambda: Cand("a", 100, 5.0), lambda: Cand("b", 100, 7.0))]
    vazio = kv.select_victims(itens, 0)
    assert vazio["ids"] == [] and vazio["method"] == "vazio"
    assert kv.knapsack_victims(itens, 0)["method"] == "vazio"
    # need acima do total disponível: melhor esforço, sem exceção (o cofre nunca pede isso)
    esforco = kv.select_victims(itens, 10_000)
    assert esforco["ids"]
    assert kv.knapsack_victims(itens, 10_000, 1)["method"] == "inviavel"


def test_custo_do_dp_cabe_no_orcamento_de_operacoes():
    """14 sessões / 3 GiB: unidade cresce, operações ficam no teto e a decisão sai em ms."""
    rng = random.Random(3)
    itens = [Cand(f"s{i}", rng.randint(200, 2200) * 1024 ** 2, rng.uniform(1, 900))
             for i in range(14)]
    sel = kv.select_victims(itens, 3 * 1024 ** 3)
    assert sel["method"] == "dp"
    assert sel["ops"] <= kv.DP_OP_BUDGET
    assert sel["unit"] >= kv.DP_UNIT_BYTES
    assert sum(int(s.bytes) for s in sel["items"]) >= 3 * 1024 ** 3
    # o número de sessões do DP tem teto próprio (não é o PIB do processo)
    assert len(sel["items"]) <= kv.DP_MAX_ITEMS


# ---------------------------------------------------------------------------
# 3. a varredura real de 05/12 18:18-19:03 (fixture da t2823)
# ---------------------------------------------------------------------------


def _fixture():
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def test_fixture_reproduz_o_agregado_da_varredura():
    """O dado MEDIDO: 10 varreduras logadas de uma encarnação de 106 avaliações."""
    fx = _fixture()
    assert fx["janela"] == ["2026-12-05T18:18", "2026-12-05T19:04"]
    assert len(fx["scans"]) == 10
    inc = fx["incarnacao"]
    assert (inc["ini"], inc["fim"]) == ("2026-12-05T18:18:08+00:00",
                                        "2026-12-05T19:03:33+00:00")
    assert inc["evaluations"] == 106 and inc["differ"] == 66
    assert inc["protect_s"] == pytest.approx(973.07)
    assert inc["sacrifice_s"] == pytest.approx(39425.54)
    # o número que a t2823 publicou: net −38 452,5 s em 45 minutos
    assert inc["net_s"] == pytest.approx(-38452.47, abs=0.01)
    # 100 % das varreduras logadas perderam valor (protect 0); 7 das 10 têm sacrifício > 0
    assert all(s["protect_s"] == 0 for s in fx["scans"])
    com_perda = [s for s in fx["scans"] if s["sacrifice_s"] > 0]
    assert len(com_perda) == 7
    assert all(s["net_s"] < 0 for s in com_perda)


def test_varredura_de_1838_reproduz_o_defeito_e_a_mochila_corrige():
    """Mesmo `need`, mesmos bytes, mesmas sessões: a política antiga paga 734,85 s; a nova não."""
    fx = _fixture()
    cen = fx["cenario_1848"]
    med = cen["medido"]
    itens = [Cand(d["session_id"], d["bytes"], d["value_s"], idle_s=d["idle_s"],
                  tokens=d["tokens"], turns=d["turns"]) for d in cen["candidatos"]]
    need = cen["need_bytes"]
    assert sum(int(s.bytes) for s in itens) == cen["bytes_total"] == 10_866_295_296

    lru = kv.lru_victims(itens, need)
    densidade = kv.greedy_value_density_victims(itens, need)
    assert [s.session_id for s in lru] == med["victims_lru"]
    assert [s.session_id for s in densidade] == med["victims_value"]
    ids_lru = {s.session_id for s in lru}
    ids_dens = {s.session_id for s in densidade}
    protect = sum(kv.value_s(s) for s in lru if s.session_id not in ids_dens)
    sacrifice = sum(kv.value_s(s) for s in densidade if s.session_id not in ids_lru)
    assert protect == pytest.approx(med["protect_s"], abs=0.01)          # 0,00
    assert sacrifice == pytest.approx(med["sacrifice_s"], abs=0.01)      # 734,85
    assert protect - sacrifice == pytest.approx(med["net_s"], abs=0.01)  # −734,85

    nova = kv.select_victims(itens, need, len(lru))
    valor_lru = sum(kv.value_s(s) for s in lru)
    valor_nova = sum(kv.value_s(s) for s in nova["items"])
    assert nova["method"] == "dp"
    assert len(nova["items"]) <= len(lru)
    assert sum(int(s.bytes) for s in nova["items"]) >= need
    assert valor_nova < valor_lru                     # ganho estrito nesta varredura
    assert valor_lru - valor_nova == pytest.approx(20.0, abs=1e-6)
    assert nova["value_nocap_s"] <= nova["value_s"] + 1e-9


def test_o_teto_de_sessoes_mostra_o_preco_e_nao_esconde_a_decisao():
    """Critério 1 da t2823 ("nunca mais sessões que o LRU") tem preço: o relatório o mostra.

    Sem o teto, o ótimo de valor usa mais sessões e perde menos segundos — o número vai no
    `/stats`/log (`value_nocap_s`, `victims_nocap_count`) para o dono decidir com dado.
    """
    itens = [Cand("grande-antiga", 2 * 1024 ** 3, 800.0, idle_s=900),
             Cand("pequena-a", 400 * 1024 ** 2, 5.0, idle_s=60),
             Cand("pequena-b", 400 * 1024 ** 2, 5.0, idle_s=50),
             Cand("pequena-c", 400 * 1024 ** 2, 5.0, idle_s=40)]
    need = 1024 * 1024 ** 2
    sel = kv.select_victims(itens, need)
    assert len(sel["items"]) <= 1                    # cabem quantas o LRU usaria (1)
    assert sel["value_nocap_s"] <= sel["value_s"] + 1e-9
    assert sel["count_nocap"] >= len(sel["items"])
    # sem teto o ótimo é 3 sessões pequenas (15 s) contra a grande (800 s)
    assert sel["count_nocap"] == 3
    assert sel["value_nocap_s"] == pytest.approx(15.0)


# ---------------------------------------------------------------------------
# 4. `evaluate` publica a decisão (e o preço do teto de sessões)
# ---------------------------------------------------------------------------


def _settings(**over):
    from types import SimpleNamespace
    base = dict(kv_value_shadow=True, kv_value_horizon_s=21600, kv_value_admit_floor=0.25,
                kv_value_prefill_tps=0.0, kv_value_log_every_s=0.0,
                kv_value_max_candidates=64, kv_value_probe_bytes=0)
    base.update(over)
    return SimpleNamespace(**base)


def test_evaluate_reporta_metodo_valor_e_recusas():
    dados = [
        dict(session_id="velha-grande", prefix_tokens=90000, v4_bytes=2 * 1024 ** 3,
             dispatch_count=40, last_active_at=100.0),
        dict(session_id="nova-pequena", prefix_tokens=1200, v4_bytes=240 * 1024 ** 2,
             dispatch_count=1, last_active_at=999.0),
        dict(session_id="media", prefix_tokens=40000, v4_bytes=700 * 1024 ** 2,
             dispatch_count=6, last_active_at=700.0),
    ]
    from types import SimpleNamespace
    cands = [SimpleNamespace(product="27b", **d) for d in dados]
    shadow = kv.RetainValueShadow(kv.Config(_settings()))
    rep = shadow.evaluate("vault_lru_bytes", cands, 1000.0, 1024 ** 3)
    assert rep["need_bytes"] > 0
    assert rep["selection"] == "dp" and rep["guarantee"] == "dp_exato_quantizado"
    assert rep["dp"]["ops"] > 0 and rep["dp"]["cap"] == rep["victims_lru_count"]
    assert rep["victims_value_count"] <= rep["victims_lru_count"]
    assert rep["value_value_s"] <= rep["value_lru_s"] + 1e-6
    assert rep["net_s"] == pytest.approx(rep["protect_s"] - rep["sacrifice_s"], abs=0.01)
    assert rep["value_nocap_s"] <= rep["value_value_s"] + 1e-6
    assert rep["victims_nocap_count"] >= rep["victims_value_count"]
    # contador cumulativo do `admit_floor` (t2823 sugestão 5) e decisão REAL contada
    snap = shadow.snapshot()
    assert snap["would_refuse_total"] == rep["would_refuse_n"] >= 1
    assert snap["decisions"] == 1
    assert snap["selection"] == {"dp": 1}
    # avaliação do teto SINTÉTICO não conta como decisão (não é exposição a despejo real)
    shadow.evaluate("vault_probe", cands, 1000.0, 512 * 1024 ** 2)
    assert shadow.snapshot()["decisions"] == 1
    assert shadow.exposure()["blocked_by"]["so_probe"] == 1
