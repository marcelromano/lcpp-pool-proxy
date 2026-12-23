"""t2941 — politica por TRAFEGO: o perfil de setup segue a mistura de demanda.

O que esta suite prova, e por que cada caso existe:

1. **A matriz da config e' a regra** (`choose_profile`, funcao pura): so' `qwen4` -> o perfil
   solo-maximo do Qwen4; so' `35b` -> o compartilhado que o contem; mistura -> o perfil que
   contem TODOS os ativos com o menor numero de produtos a despejar; mistura impossivel
   (`qwen4` + `35b`) -> `conflict`, nunca um alvo inventado.
2. **A janela de demanda** (`DemandWindow`): fracao por produto e' a MEDIA das fracoes por
   amostra, requisicoes nao amostradas esperam a proxima amostra, e uma recusa
   (`503 setup_unavailable`) promove o produto a ativo mesmo com `requests == 0`.
3. **Os guardas** (`TrafficPolicy`): pinned, cooldown, min_dwell, settle, flap, janela
   `gpu-run`, pedido de produto que o alvo nao serve, sessao viva e sessao maior que o slot
   de destino. Cada um protege uma coisa diferente.
4. **Os cinco tracos** que o item 2 do brief pede, com relogio falso e fakes: so' Qwen4, so'
   35B, misto, alternancia rapida (nao pode oscilar) e sessao longa migrando (cabe / nao cabe).
5. **Shadow nao toca no parque e `mode: active` executa** — com o `GlobalScheduler` de
   producao e os duplos de `test_t2160_setups` (sem GPU, sem rede, sem atuador real).
6. **Config**: `policy` invalido, perfil apontando para setup/produto errado, perfil repetido,
   `on_demand`/`load_switch` ligados junto (dois donos) e `active_min_share > share_min`.

Nada aqui usa GPU, rede, atuador real ou relogio de verdade.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from pool_proxy import config as cfgmod
from pool_proxy.config import TrafficCfg, TrafficProfileCfg
from pool_proxy.obs.metrics import Metrics
from pool_proxy.scheduler import BoardHealthSample, GlobalScheduler, ThermalState
from pool_proxy.traffic import DemandWindow, TrafficPolicy, choose_profile

from bench.fakes import FakeClock, FakeProbe
from test_t2160_setups import GGUF_27B, GGUF_35B_IQ4, Health, Park

#: Setups do parque falso. Os nomes sao os da config viva; as capacidades tambem
#: (`rtx3090-q4` np 1 x 131072, `amd-block-q4` np 2 x 262144) — a sessao longa do traco 5
#: depende disso.
S_MIX = "S-MIX"
S_AG = "S-AG"
S_Q4 = "S-Q4"


def _modes() -> dict:
    return {
        S_MIX: {"block": True, "placements": [
            {"product": "27b", "backend": "rtx3090-27b", "units": ["u-3090"],
             "model": "mi50-27b", "ctx": 131072},
            {"product": "35b", "backend": "amd-block-35b", "units": ["u-rx", "u-mi50"],
             "model": "qwen3.6-35b-mhip", "ctx": 262144},
        ]},
        S_AG: {"block": True, "placements": [
            {"product": "27b", "backend": "rtx3090-27b", "units": ["u-3090"],
             "model": "mi50-27b", "ctx": 131072},
            {"product": "27b", "backend": "rx-27b", "units": ["u-rx"],
             "model": "qwen3.8-27b-rx", "ctx": 131072},
        ]},
        S_Q4: {"block": True, "placements": [
            {"product": "qwen4", "backend": "rtx3090-q4", "units": ["u-3090"],
             "model": "qwen4-35b", "ctx": 131072},
            {"product": "qwen4", "backend": "amd-block-q4", "units": ["u-rx", "u-mi50"],
             "model": "qwen4-35b", "ctx": 262144},
        ]},
    }


#: Perfis "de fabrica": os da matriz do desenho, so' os que o parque falso consegue montar.
PERFIS = [
    {"setup": S_AG, "products": ["27b"]},
    {"setup": S_Q4, "products": ["qwen4"]},
    {"setup": S_MIX, "products": ["27b", "35b"]},
    {"setup": S_MIX, "products": ["35b"]},
]


def _cfg(**over) -> TrafficCfg:
    """Bloco `units.traffic` com janela curta (o relogio e' falso) e os perfis da matriz."""
    base = dict(mode="active", window_s=60.0, sample_s=1.0, min_samples=3,
                settle_s=0.0, cooldown_s=0.0, min_dwell_s=0.0, idle_s=0.0,
                live_grace_s=0.0, profiles=[TrafficProfileCfg(**p) for p in PERFIS])
    base.update(over)
    return TrafficCfg(**base)


# ---------------------------------------------------------------------------
# 1. a matriz demanda -> perfil (funcao pura)
# ---------------------------------------------------------------------------


def _profiles():
    return [TrafficProfileCfg(**p) for p in PERFIS]


def test_matriz_solo_por_produto():
    """Um produto ativo -> o perfil cujo `products` e' exatamente aquele produto."""
    assert choose_profile(_profiles(), {"qwen4"}) == (S_Q4, "solo:qwen4")
    assert choose_profile(_profiles(), {"27b"}) == (S_AG, "solo:27b")
    # o 35B declara `S-MIX` como solo (e' o maximo que o parque tem para ele hoje)
    assert choose_profile(_profiles(), {"35b"}) == (S_MIX, "solo:35b")


def test_matriz_sem_perfil_solo_cai_no_compartilhado_que_o_contem():
    """Sem perfil solo declarado, o produto usa o compartilhado que o serve (fallback)."""
    perfis = [p for p in _profiles() if set(p.products) != {"35b"}]
    assert choose_profile(perfis, {"35b"}) == (S_MIX, "fallback:35b")


def test_matriz_compartilhada_e_desempate_por_produto_despejado():
    assert choose_profile(_profiles(), {"27b", "35b"}) == (S_MIX, "shared:27b+35b")
    # `qwen4` + `35b` nao cabem juntos (mesma GPU): a politica NAO inventa alvo
    alvo, motivo = choose_profile(_profiles(), {"qwen4", "35b"})
    assert alvo is None and motivo == "conflict:35b+qwen4"


def test_matriz_prioridade_desempata_dois_perfis_para_a_mesma_mistura():
    perfis = [TrafficProfileCfg(setup=S_MIX, products=["27b", "35b"], priority=0),
              TrafficProfileCfg(setup=S_AG, products=["27b", "35b"], priority=5)]
    # mesmo numero de produtos despejados (0): ganha a MAIOR prioridade
    assert choose_profile(perfis, {"27b", "35b"}) == (S_AG, "shared:27b+35b")


def test_matriz_trafego_zero_vai_para_o_repouso_so_com_idle():
    assert choose_profile(_profiles(), set()) == (None, "sem_trafego_sem_repouso")
    assert choose_profile(_profiles(), set(), rest_setup=S_MIX) == (None, "sem_trafego")
    assert choose_profile(_profiles(), set(), rest_setup=S_MIX, idle=True) == (S_MIX, "rest")


# ---------------------------------------------------------------------------
# 2. a janela de demanda
# ---------------------------------------------------------------------------


def test_janela_share_e_media_das_fracoes_por_amostra():
    win = DemandWindow(_cfg())
    # amostra 1: 9 qwen4 + 1 27b; amostra 2: 1 qwen4 + 9 27b
    for _ in range(9):
        win.note_request("qwen4", 1000)
    win.note_request("27b", 1000)
    win.sample(100.0)
    for _ in range(1):
        win.note_request("qwen4", 1000)
    for _ in range(9):
        win.note_request("27b", 1000)
    win.sample(102.0)
    dem = win.demand(102.0)
    # media de (0,9 ; 0,1) = 0,5 para os dois — a razao dos totais daria o mesmo aqui, mas
    # o teste fica no contrato: uma amostra grande nao apaga as outras.
    assert dem["qwen4"]["share"] == pytest.approx(0.5, abs=1e-3)
    assert dem["27b"]["share"] == pytest.approx(0.5, abs=1e-3)
    assert dem["qwen4"]["requests"] == 10 and dem["qwen4"]["tokens"] == 10000


def test_janela_nao_amostra_antes_do_sample_s():
    win = DemandWindow(_cfg(sample_s=5.0))
    win.note_request("qwen4", 10)
    primeiro = win.sample(100.0)
    win.note_request("qwen4", 10)
    segundo = win.sample(101.0)            # 1 s < sample_s: devolve a MESMA amostra
    assert segundo is primeiro
    assert win.demand(101.0)["qwen4"]["requests"] == 1      # o 2o pedido espera a amostra
    terceiro = win.sample(106.0)
    assert terceiro is not primeiro
    assert win.demand(106.0)["qwen4"]["requests"] == 2


def test_recusa_promove_o_produto_a_ativo_sem_pedido_na_janela():
    """`503 setup_unavailable` e' demanda: o cliente que repete esta' pedindo o produto."""
    win = DemandWindow(_cfg())
    win.note_unserved("35b")
    win.sample(100.0)
    assert win.active(100.0) == frozenset({"35b"})


def test_janela_poda_o_que_saiu_do_window_s():
    win = DemandWindow(_cfg(window_s=10.0, sample_s=1.0))
    win.note_request("qwen4", 10)
    win.sample(100.0)
    win.note_request("27b", 10)
    win.sample(130.0)                      # 30 s depois: a amostra de 100 s caiu
    dem = win.demand(130.0)
    assert "qwen4" not in dem and dem["27b"]["requests"] == 1


# ---------------------------------------------------------------------------
# 3. a politica com um scheduler falso (guardas e tracos)
# ---------------------------------------------------------------------------


def _mode(placements):
    return SimpleNamespace(placements=[SimpleNamespace(**p) for p in placements])


class FakeSched:
    """O minimo que o `TrafficPolicy` le: setups, fila, cofre, pin e janela gpu-run."""

    def __init__(self, setup: str = S_MIX, *, pinned: bool = False) -> None:
        saltos = _modes()
        self.units_cfg = SimpleNamespace(
            modes={nome: _mode(m["placements"]) for nome, m in saltos.items()},
            scheduler=SimpleNamespace(policy="traffic"))
        self.setup = setup
        self.switching = None
        self.queue: list = []
        self.vault = SimpleNamespace(records={})
        self.metrics = Metrics()
        self.unit_router = SimpleNamespace(pinned=pinned)
        self.gpu_windows = SimpleNamespace(enabled=False, active=False,
                                           blocked=lambda units: False)


def _sessao(sid: str, product: str, tokens: int, last_active_at: float, board=None):
    return SimpleNamespace(session_id=sid, product=product, tokens=tokens,
                           prefix_tokens=0, last_active_at=last_active_at, board=board)


class Bancada:
    """Politica + scheduler falso + relogio falso, com o mesmo desfecho do `_traffic_tick`."""

    def __init__(self, setup: str = S_MIX, *, cfg: TrafficCfg | None = None,
                 pinned: bool = False) -> None:
        self.clock = FakeClock()
        self.sched = FakeSched(setup, pinned=pinned)
        self.pol = TrafficPolicy(cfg or _cfg(), self.sched, clock=self.clock.now)
        self.switches: list[tuple[str, str]] = []

    def pede(self, product: str, tokens: int = 1000, n: int = 1) -> None:
        for _ in range(n):
            self.pol.note_request(product, tokens)

    def tick(self) -> tuple[str, str] | None:
        decisao = self.pol.decide()
        if decisao is None:
            return None
        alvo, motivo = decisao
        if self.pol.shadow:
            self.pol.note_shadow(alvo, motivo)
            return decisao
        ancoragem, self.sched.setup = self.sched.setup, alvo
        self.pol.note_switch(alvo)
        self.pol.note_success()
        self.switches.append((ancoragem, alvo))
        return decisao

    def corre(self, segundos: float, trafego=None, passo: float = 1.0) -> None:
        """Roda o parque por `segundos`, chamando `trafego(pol, t)` a cada passo."""
        alvo = self.clock.now() + segundos
        while self.clock.now() < alvo:
            if trafego is not None:
                trafego(self, self.clock.now())
            self.tick()
            self.clock.t += passo


def _so(produto: str, cada_s: float = 10.0, tokens: int = 1000):
    """Traco de trafego exclusivo de um produto (1 pedido a cada `cada_s`)."""
    def trafego(b: Bancada, t: float) -> None:
        if abs((t - 100.0) % cada_s) < 0.001:
            b.pede(produto, tokens)
    return trafego


# --- traco 1: so' Qwen4 ----------------------------------------------------


def test_traco_so_qwen4_vai_para_o_solo_maximo_e_nao_oscila():
    b = Bancada(S_MIX)
    b.corre(900, _so("qwen4"))
    assert b.switches == [(S_MIX, S_Q4)]
    assert b.sched.setup == S_Q4
    assert b.pol.snapshot()["active"] == ["qwen4"]
    assert b.pol.snapshot()["last_decision"]["reason"] == "solo:qwen4"


# --- traco 2: so' 35B ------------------------------------------------------


def test_traco_so_35b_escolhe_o_perfil_que_o_serve_sem_despejar_nada():
    b = Bancada(S_Q4)                       # parque no perfil do Qwen4
    b.corre(900, _so("35b", tokens=4000))
    # `S-MIX` e' o perfil declarado como solo do 35B: o Qwen4 sai e o 35B entra
    assert b.switches == [(S_Q4, S_MIX)]
    assert b.sched.setup == S_MIX
    assert b.pol.snapshot()["last_decision"]["reason"] == "solo:35b"


# --- traco 3: misto -------------------------------------------------------


def test_traco_misto_fica_no_compartilhado():
    b = Bancada(S_MIX)

    def trafego(bancada: Bancada, t: float) -> None:
        if abs((t - 100.0) % 10.0) < 0.001:
            bancada.pede("27b", 1000)
            bancada.pede("35b", 2000)

    b.corre(900, trafego)
    assert b.switches == []                 # ja' estava no perfil da mistura
    assert b.sched.setup == S_MIX
    assert b.pol.snapshot()["active"] == ["27b", "35b"]
    assert b.pol.snapshot()["blocked_by"] in ("in_profile", "settling")


def test_traco_misto_sem_perfil_declara_conflito_e_nao_troca():
    b = Bancada(S_MIX)

    def trafego(bancada: Bancada, t: float) -> None:
        if abs((t - 100.0) % 10.0) < 0.001:
            bancada.pede("qwen4", 1000)
            bancada.pede("35b", 2000)

    b.corre(600, trafego)
    assert b.switches == []
    assert b.sched.setup == S_MIX
    assert b.pol.snapshot()["blocked_by"].startswith("conflict:")


# --- traco 4: alternancia rapida -----------------------------------------


def test_traco_alternancia_rapida_nao_oscila(caplog):
    """Duas cargas de ~5 min alternando por 3 h: a politica troca, mas nao vira metronomo.

    O contraste e' o proprio teste: o MESMO traco com as guardas de custo desligadas troca
    muito mais vezes. Sem settle/cooldown/flap a politica segue cada fase (5 min = 24
    trocas em 3 h); com elas o numero fica limitado e o flapping e' declarado.
    """
    def trafego(bancada: Bancada, t: float) -> None:
        fase = int((t - 100.0) // 300) % 2      # 5 min de Qwen4, 5 min de 27B
        produto = "qwen4" if fase == 0 else "27b"
        if abs((t - 100.0) % 20.0) < 0.001:
            bancada.pede(produto, 1000)

    solto = Bancada(S_MIX, cfg=_cfg(flap_max_swaps=0))
    solto.corre(3 * 3600, trafego, passo=5.0)

    b = Bancada(S_MIX, cfg=_cfg(settle_s=120.0, cooldown_s=900.0, min_dwell_s=300.0,
                                flap_max_swaps=2, flap_window_s=3600.0,
                                flap_cooldown_s=1800.0))
    b.corre(3 * 3600, trafego, passo=5.0)
    trocas = len(b.switches)
    assert trocas >= 1, "a politica precisa reagir a uma carga de 5 min"
    assert trocas <= 8, f"oscilou: {trocas} trocas em 3 h ({b.switches})"
    assert len(solto.switches) >= 20, (
        "o traco sem guardas precisa oscilar de verdade (senao o contraste nao prova nada): "
        f"{len(solto.switches)} trocas")
    assert trocas * 2 < len(solto.switches), (
        f"as guardas nao seguram nada: {trocas} com guardas x {len(solto.switches)} sem")
    snap = b.pol.snapshot()
    assert snap["fails"] == 0
    # o motivo do bloqueio aparece no histograma (auditavel no shadow)
    assert snap["blocked_by_counts"].get("flap", 0) > 0


# --- traco 5: sessao longa migrando --------------------------------------


def _sessao_longa(b: Bancada, tokens: int, *, age_s: float = 5.0,
                  produto: str = "qwen4") -> None:
    b.sched.vault.records["s-longa"] = _sessao(
        "s-longa", produto, tokens, b.clock.now() - age_s, board="rtx3090-q4")


def test_traco_sessao_longa_que_cabe_no_slot_do_alvo_troca():
    """200 000 tokens cabem no slot de 262 144 do par (t2934): a troca acontece."""
    b = Bancada(S_MIX, cfg=_cfg(live_grace_s=9000.0))
    _sessao_longa(b, 200_000)
    b.corre(900, _so("qwen4"))
    assert b.switches == [(S_MIX, S_Q4)]
    assert b.sched.setup == S_Q4


def test_traco_sessao_longa_maior_que_o_slot_do_alvo_bloqueia():
    """300 000 tokens nao cabem em nenhum slot do `S-Q4` (131 072 / 262 144): nao troca."""
    b = Bancada(S_MIX, cfg=_cfg(live_grace_s=9000.0))     # sessao viva no traco inteiro
    _sessao_longa(b, 300_000)
    b.corre(900, _so("qwen4"))
    assert b.switches == []
    assert b.sched.setup == S_MIX
    assert b.pol.snapshot()["blocked_by"].startswith("session_too_big:qwen4:300000")


def test_traco_sessao_viva_de_produto_que_o_alvo_perde_bloqueia_e_libera():
    """Sessao de 27B usada agora impede a troca; ociosa alem de `live_grace_s`, nao."""
    b = Bancada(S_MIX, cfg=_cfg(live_grace_s=600.0))
    _sessao_longa(b, 4_000, age_s=30.0, produto="27b")
    b.corre(300, _so("qwen4"))
    assert b.switches == []
    assert b.pol.snapshot()["blocked_by"] == "live_session:27b"
    # o cliente do 27B parou de usar: a sessao continua no cofre, mas ja' esta' ociosa
    b.corre(900, _so("qwen4"))
    assert b.switches == [(S_MIX, S_Q4)]


# ---------------------------------------------------------------------------
# 4. guardas pontuais
# ---------------------------------------------------------------------------


def test_pin_manual_silencia_a_politica():
    b = Bancada(S_MIX, pinned=True)
    b.corre(900, _so("qwen4"))
    assert b.switches == []
    assert b.pol.snapshot()["blocked_by"] == "pinned"


def test_cooldown_segura_a_troca_seguinte():
    b = Bancada(S_MIX, cfg=_cfg(cooldown_s=1800.0))
    b.corre(300, _so("qwen4"))                       # troca para S-Q4
    assert b.switches == [(S_MIX, S_Q4)]
    b.corre(300, _so("27b"))                         # quer voltar para S-AG
    assert b.switches == [(S_MIX, S_Q4)]
    assert b.pol.snapshot()["blocked_by"] == "cooldown"
    assert b.pol.snapshot()["cooldown_left_s"] > 0


def test_min_dwell_protege_o_perfil_recem_montado():
    b = Bancada(S_MIX, cfg=_cfg(min_dwell_s=3600.0))
    b.corre(600, _so("qwen4"))
    assert b.switches == []
    assert b.pol.snapshot()["blocked_by"] == "min_dwell"


def test_settle_exige_a_mistura_estavel():
    b = Bancada(S_MIX, cfg=_cfg(settle_s=120.0))
    b.corre(60, _so("qwen4"))                        # 60 s de Qwen4: ainda nao e' evidencia
    assert b.switches == []
    assert b.pol.snapshot()["blocked_by"] == "settling"
    b.corre(120, _so("qwen4"))
    assert b.switches == [(S_MIX, S_Q4)]


def test_janela_gpu_run_bloqueia_o_destino():
    b = Bancada(S_MIX)
    b.sched.gpu_windows = SimpleNamespace(enabled=True, active=True,
                                          blocked=lambda units: "u-3090" in units)
    b.corre(600, _so("qwen4"))
    assert b.switches == []
    assert b.pol.snapshot()["blocked_by"] == "gpu_window"


def test_pedido_na_fila_de_produto_que_o_alvo_nao_serve_adia():
    b = Bancada(S_MIX)
    b.sched.queue.append(SimpleNamespace(dispatched=False, cancelled=False, product="27b"))
    b.corre(600, _so("qwen4"))
    assert b.switches == []
    assert b.pol.snapshot()["blocked_by"] == "foreign_queue:27b"


def test_repoiso_so_depois_de_idle_s_sem_trafego():
    b = Bancada(S_Q4, cfg=_cfg(rest_setup=S_MIX, idle_s=900.0))
    b.corre(600)                                     # sem trafego, mas < idle_s
    assert b.switches == []
    b.corre(600)
    assert b.switches == [(S_Q4, S_MIX)]
    assert b.pol.snapshot()["last_decision"]["reason"] == "rest"


def test_shadow_decide_e_nao_troca():
    b = Bancada(S_MIX, cfg=_cfg(mode="shadow"))
    b.corre(900, _so("qwen4"))
    assert b.switches == []
    assert b.sched.setup == S_MIX
    snap = b.pol.snapshot()
    assert snap["shadow"] is True
    assert snap["last_decision"]["outcome"] == "shadow"
    assert snap["last_decision"]["setup"] == S_Q4
    assert b.sched.metrics.traffic_decisions[(S_Q4, "solo:qwen4", S_MIX, "shadow")] >= 1
    assert b.sched.metrics.traffic_state["shadow"] is True


# ---------------------------------------------------------------------------
# 5. config
# ---------------------------------------------------------------------------


def _raw(*, traffic: dict | None = None, policy: str = "mode", extra: dict | None = None):
    unidades = {
        "enabled": True,
        "default_mode": S_MIX,
        "units": {"u-3090": {"arch": "cuda", "vram_gib": 23.5, "host": "rtx3090"},
                  "u-rx": {"arch": "hip", "vram_gib": 19.2, "host": "rx"},
                  "u-mi50": {"arch": "hip", "vram_gib": 15.4, "host": "rx"}},
        "products": {"27b": {"ctx_min": 131072, "prefer": ["u-3090", "u-rx"]},
                     "35b": {"ctx_min": 262144, "prefer": ["u-rx", "u-mi50"]},
                     "qwen4": {"ctx_min": 131072, "prefer": ["u-3090", "u-rx"]}},
        "modes": _modes(),
        "scheduler": {"enabled": True, "policy": policy},
        "drain_timeout_s": 5.0,
        "eval_interval_s": 3600.0,
    }
    if traffic is not None:
        unidades["traffic"] = traffic
    if extra:
        unidades = {**unidades, **extra}
    return {
        "models": ["local/pool", "qwen3.8-27b", "qwen3.6-35b", "qwen4-35b"],
        "backends": [
            {"name": "rtx3090-27b", "url": "http://127.0.0.1:8001", "np": 2,
             "ctx_max": 131072, "models": ["local/pool", "qwen3.8-27b"]},
            {"name": "rx-27b", "url": "http://127.0.0.1:8002", "np": 2, "ctx_max": 131072,
             "models": ["qwen3.8-27b"]},
            {"name": "amd-block-35b", "url": "http://127.0.0.1:8005", "np": 3,
             "ctx_max": 262144, "models": ["qwen3.6-35b"]},
            {"name": "rtx3090-q4", "url": "http://127.0.0.1:8001", "np": 1,
             "ctx_max": 131072, "models": ["qwen4-35b"]},
            {"name": "amd-block-q4", "url": "http://127.0.0.1:8006", "np": 2,
             "ctx_max": 262144, "models": ["qwen4-35b"]},
        ],
        "settings": {"units": unidades},
    }


PERFIS_YAML = [{"setup": S_AG, "products": ["27b"]},
               {"setup": S_Q4, "products": ["qwen4"]},
               {"setup": S_MIX, "products": ["27b", "35b"]}]


def test_config_policy_traffic_aceita_a_matriz():
    cfg = cfgmod.from_dict(_raw(traffic={"mode": "shadow", "profiles": PERFIS_YAML},
                                policy="traffic"))
    un = cfg.settings.units
    assert un.scheduler.policy == "traffic"
    assert [p.setup for p in un.traffic.profiles] == [S_AG, S_Q4, S_MIX]
    assert un.traffic.mode == "shadow"


def test_config_policy_traffic_sem_perfis_reprova():
    with pytest.raises(ValueError, match="profiles"):
        cfgmod.from_dict(_raw(traffic={"mode": "shadow"}, policy="traffic"))


def test_config_policy_desconhecida_reprova():
    with pytest.raises(ValueError, match="policy deve ser"):
        cfgmod.from_dict(_raw(traffic={"profiles": PERFIS_YAML}, policy="trafego"))


@pytest.mark.parametrize("perfil, trecho", [
    ({"setup": "S-NAO-EXISTE", "products": ["27b"]}, "modo desconhecido"),
    ({"setup": S_AG, "products": []}, "products vazio"),
    ({"setup": S_AG, "products": ["35b"]}, "nao serve"),
    ({"setup": S_AG, "products": ["produto-fantasma"]}, "produto nao declarado"),
])
def test_config_perfil_invalido_reprova(perfil, trecho):
    with pytest.raises(ValueError, match=trecho):
        cfgmod.from_dict(_raw(traffic={"profiles": [perfil]}))


def test_config_perfil_repetido_reprova():
    with pytest.raises(ValueError, match="perfil repetido"):
        cfgmod.from_dict(_raw(traffic={"profiles": PERFIS_YAML + [PERFIS_YAML[0]]}))


def test_config_rest_setup_desconhecido_reprova():
    with pytest.raises(ValueError, match="rest_setup"):
        cfgmod.from_dict(_raw(traffic={"profiles": PERFIS_YAML, "rest_setup": "S-XX"}))


def test_config_dois_donos_da_troca_reprovam():
    """`policy: traffic` em `mode: active` e' dono UNICO: os outros dois ligados brigam.

    t2942: a regra passou a valer so' em `active` — em `mode: shadow` a convivencia e' o caso
    de uso (a politica observa e nao troca; ver `test_t2942_traffic_shadow.py`).
    """
    ativo = {"mode": "active"}
    carga = {"enabled": True, "mode": "shadow", "product": "27b", "setup": S_AG}
    with pytest.raises(ValueError, match="load_switch"):
        cfgmod.from_dict(_raw(traffic={"profiles": PERFIS_YAML, **ativo}, policy="traffic",
                              extra={"load_switch": carga}))
    demanda = {"enabled": True, "profiles": [
        {"enabled": True, "product": "27b", "setup": S_AG, "back_setup": S_MIX}]}
    with pytest.raises(ValueError, match="on_demand"):
        cfgmod.from_dict(_raw(traffic={"profiles": PERFIS_YAML, **ativo}, policy="traffic",
                              extra={"on_demand": demanda}))


def test_config_thresholds_invertidos_reprovam():
    with pytest.raises(ValueError, match="active_min_share"):
        cfgmod.from_dict(_raw(traffic={"profiles": PERFIS_YAML, "share_min": 0.5,
                                       "active_min_share": 0.9}))
    with pytest.raises(ValueError, match="share_min"):
        cfgmod.from_dict(_raw(traffic={"profiles": PERFIS_YAML, "share_min": 1.5}))


def test_config_bloco_declara_que_e_inerte_com_policy_mode():
    """Com `policy: mode` (default) o bloco existe, e' validado e nao constroi politica."""
    cfg = cfgmod.from_dict(_raw(traffic={"profiles": PERFIS_YAML}))
    assert cfg.settings.units.scheduler.policy == "mode"
    assert len(cfg.settings.units.traffic.profiles) == 3


# ---------------------------------------------------------------------------
# 6. GlobalScheduler: shadow nao toca no parque, `active` executa
# ---------------------------------------------------------------------------


def _sched(**over):
    traffic = {"mode": "shadow", "profiles": PERFIS_YAML,
               "window_s": 60.0, "sample_s": 1.0, "min_samples": 2,
               "settle_s": 0.0, "cooldown_s": 0.0, "min_dwell_s": 0.0}
    traffic.update(over)
    clock = FakeClock()
    park = Park(clock)
    park.ready["amd-block-35b"] = True
    for nome in ("rtx3090-q4", "amd-block-q4"):
        park.ready[nome] = True
    cfg = make_cfg(traffic)
    sched = GlobalScheduler(
        cfg.settings.units, {b.name: b for b in cfg.backends}, ops=park, transport=park,
        clock=clock.now, sleep=clock.sleep, host_probe=FakeProbe(),
        health_collector=Health(), metrics=Metrics(),
    )
    thermal = ThermalState(required=True, power_cap_w=238.0, sclk_mhz=2075,
                           sclk_level="2", perf_level="manual")
    for b in sched.boards.values():
        sched.update_board_health(b.backend, BoardHealthSample(
            http_ok=True, engine_on_gpu=True,
            thermal=thermal if b.thermal.required else None))
    return sched, park, clock


def make_cfg(traffic: dict) -> cfgmod.Config:
    raw = _raw(traffic=traffic, policy="traffic")
    # o scheduler de producao precisa dos fatos/contrato que o `Park` publica
    for backend, gguf in (("rtx3090-27b", GGUF_27B), ("rx-27b", GGUF_27B),
                          ("amd-block-35b", GGUF_35B_IQ4)):
        for b in raw["backends"]:
            if b["name"] == backend:
                b["handoff_model_path"] = gguf
                b["handoff_gguf_path"] = gguf
    raw["settings"]["units"]["actuator"] = {"enabled": True, "engines": {
        "rtx3090-27b": {"host": "engine-rtx3090", "unit": "nvidia-ik"},
        "rx-27b": {"host": "engine-rx", "unit": "u-rx-27b"},
        "amd-block-35b": {"host": "engine-rx", "unit": "u-hip-35b"},
    }}
    return cfgmod.from_dict(raw)


async def _trafego_qwen4(sched, clock, *, segundos: float = 400.0) -> None:
    """`segundos` de trafego exclusivo de 27B (o produto do parque falso), 1 pedido/10 s."""
    for _ in range(int(segundos // 10)):
        sched.traffic.note_request("27b", 1000)
        clock.t += 1
        await sched._traffic_tick()
        for _ in range(9):
            clock.t += 1


async def test_shadow_do_scheduler_decide_e_nao_toca_no_parque():
    sched, park, clock = _sched()
    sched.traffic.cfg.min_samples = 2
    await _trafego_qwen4(sched, clock)
    snap = sched.traffic.snapshot()
    assert snap["last_decision"] is not None
    assert snap["last_decision"]["outcome"] == "shadow"
    assert snap["last_decision"]["setup"] == S_AG
    assert sched.setup == S_MIX
    assert not any(ev[0] in ("activate", "deactivate", "drain") for ev in park.events)
    assert sched.snapshot()["traffic"]["shadow"] is True
    assert sched.metrics.traffic_state is not None


async def test_ativo_executa_a_troca_de_setup():
    sched, park, clock = _sched(mode="active")
    sched.traffic.cfg.min_samples = 2
    await _trafego_qwen4(sched, clock)
    assert sched.setup == S_AG
    assert ("drain", "amd-block-35b") in park.events
    assert ("activate", "rx-27b") in park.events
    assert sched.traffic.snapshot()["switches"] >= 1


def test_policy_mode_nao_constroi_politica():
    sched, _, _ = _sched()
    assert sched.traffic is not None
    raw = _raw()                              # `policy: mode`
    cfg = cfgmod.from_dict(raw)
    sched2 = GlobalScheduler(cfg.settings.units, {b.name: b for b in cfg.backends},
                             ops=None, transport=None, clock=FakeClock().now,
                             host_probe=FakeProbe(), health_collector=Health())
    assert sched2.traffic is None
    assert sched2.snapshot()["traffic"] is None


async def test_enfileirar_alimenta_a_janela_do_scheduler():
    """O gancho de verdade e' o `submit`: chegada do pedido entra na janela da politica."""
    sched, _park, clock = _sched()
    await sched.submit("s1", "27b", 1000, 64)
    clock.t += 1
    sched.traffic.sample(clock.t)
    dem = sched.traffic.win.demand(clock.t)
    assert dem["27b"]["requests"] == 1
    assert dem["27b"]["tokens"] == 1064          # prompt + max_tokens prometidos


def test_metricas_do_bloco_saem_no_expositor():
    """Sem isto a serie nova existiria no codigo e nao no `/metrics` (dashboard cego)."""
    b = Bancada(S_MIX, cfg=_cfg(mode="shadow"))
    b.corre(200, _so("qwen4"))
    texto = b.sched.metrics.render({})
    assert "pool_traffic_share{product=\"qwen4\"}" in texto
    assert "pool_traffic_profile{setup=\"S-MIX\"} 1" in texto
    assert "pool_traffic_shadow 1" in texto
    assert "pool_traffic_decisions_total" in texto
    assert "result=\"shadow\"" in texto
