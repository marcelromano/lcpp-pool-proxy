"""t2578/F-416 — troca de setup dirigida por CARGA (`units.load_switch`, S-MIX <-> S-AG).

O que esta suite prova, e por que cada caso existe:

1. **shadow e' o default e nao toca no parque.** A politica decide (sinal de janela,
   `confirm_s`) e o tick registra `result="shadow"`; `sched.setup` continua `S-MIX` e
   nenhum evento de dreno/stop/start aparece no parque falso. E' a garantia do deploy em
   shadow: ligar a chave nao muda o comportamento.
2. **`mode: active` executa a troca** — e o parque fica no `S-AG`, com o 35B parado.
3. **os guardas**: 35B em voo / usado agora, pedido na fila de produto que o `S-AG` nao
   serve, janela `gpu-run`, piso do 35B (`floor_ctx`) e cooldown. Cada um tem um caso
   porque cada um protege uma coisa diferente (turno em andamento, cliente na fila, placa
   cercada, contrato de ctx).
4. **a volta**: ocioso (27B acalmou), demanda do produto perdido (503 repetido) e o teto
   `max_hold_s`; `min_dwell_s` e `cooldown_s` seguram as duas direcoes.
5. **o sinal de despejo**: `BoardState.evicted_lru` conta o despejo LRU unificado E o
   reuso de slot que de fato ocorre na viva (t2823/F-516), e a janela do detector ve' o
   delta (sem isso o detector seria so' fila + ocupacao).
6. **config**: chave desconhecida reprova, setup que nao serve o produto reprova, par sem
   produto perdido reprova, `on_demand` e `load_switch` no mesmo setup reprovam.
7. **metricas**: `pool_load_switch_active`, `pool_load_switch_signal`,
   `pool_load_switch_shadow` e `pool_load_switch_decisions_total{result=...}`.

Nada aqui usa GPU, rede, atuador real ou relogio de verdade: o `GlobalScheduler` e' o de
producao e o parque e' o duplo de `test_t2160_setups` (mesma bancada do `on_demand`).
"""
from __future__ import annotations

import asyncio

import pytest

from pool_proxy import config as cfgmod
from pool_proxy.loadswitch import LoadSwitch
from pool_proxy.obs.metrics import Metrics
from pool_proxy.scheduler import BoardHealthSample, GlobalScheduler, ThermalState

from test_t2160_setups import (FakeClock, FakeProbe, GGUF_27B, GGUF_35B_IQ4, Health, Park)

#: Modos do par: `S-MIX` (producao, 27B na 3090 + 35B no par AMD) e `S-AG` (duas replicas
#: de 27B: 3090 + RX solo; o 35B NAO existe). `S-AG` e' o modo de sobrecarga da F-416.
S_MIX = "S-MIX"
S_AG = "S-AG"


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
    }


def make_cfg(load: dict | None = None, *, sobre: dict | None = None) -> cfgmod.Config:
    """Config com o par S-MIX/S-AG e o bloco `units.load_switch` (desligado sem `load`)."""
    unidades = {
        "enabled": True,
        "default_mode": S_MIX,
        "units": {
            "u-3090": {"arch": "cuda", "vram_gib": 23.5, "host": "rtx3090"},
            "u-rx": {"arch": "hip", "vram_gib": 19.2, "host": "rx"},
            "u-mi50": {"arch": "hip", "vram_gib": 15.4, "host": "rx"},
        },
        "products": {
            "27b": {"ctx_min": 131072, "prefer": ["u-3090", "u-rx", "u-mi50"],
                    "models": ["local/pool", "qwen3.8-27b"]},
            "35b": {"ctx_min": 262144, "prefer": ["u-rx", "u-mi50"],
                    "models": ["qwen3.6-35b"]},
        },
        "modes": _modes(),
        "actuator": {"enabled": True, "engines": {
            "rtx3090-27b": {"host": "engine-rtx3090", "unit": "nvidia-ik"},
            "rx-27b": {"host": "engine-rx", "unit": "u-rx-27b"},
            "amd-block-35b": {"host": "engine-rx", "unit": "u-hip-35b"},
        }},
        "handoff": {"enabled": True, "min_tokens": 8192, "state_version": 4,
                    "cache_type_k": "q8_0", "cache_type_v": "q4_0"},
        "scheduler": {"enabled": True, "interactive_timeout_s": 600.0,
                      "migration_saturation_wait_s": 0.2},
        "drain_timeout_s": 5.0,
        "eval_interval_s": 3600.0,
    }
    if load is not None:
        unidades = {**unidades, "load_switch": load}
    if sobre:
        unidades = {**unidades, **sobre}
    raw = {
        "models": ["local/pool", "qwen3.8-27b", "qwen3.6-35b"],
        "backends": [
            {"name": "rtx3090-27b", "url": "http://127.0.0.1:8001", "np": 2,
             "ctx_max": 131072, "kv_unified_ctx": 131072, "prefill_tps": 630,
             "decode_tps": 65, "engine_id": "e-3090-27", "engine_owner": "pool-proxy",
             "handoff_model_path": GGUF_27B, "handoff_gguf_path": GGUF_27B},
            {"name": "rx-27b", "url": "http://127.0.0.1:8002", "np": 2, "ctx_max": 131072,
             "kv_unified_ctx": 131072, "prefill_tps": 700, "decode_tps": 56,
             "engine_id": "e-rx-27", "engine_owner": "pool-proxy",
             "handoff_model_path": GGUF_27B, "handoff_gguf_path": GGUF_27B},
            {"name": "amd-block-35b", "url": "http://127.0.0.1:8005", "np": 2,
             "ctx_max": 262144, "prefill_tps": 1270, "decode_tps": 108,
             "engine_id": "e-amd-35", "engine_owner": "pool-proxy",
             "handoff_model_path": GGUF_35B_IQ4, "handoff_gguf_path": GGUF_35B_IQ4},
        ],
        "settings": {"units": unidades},
    }
    return cfgmod.from_dict(raw)


#: Perfil "de fabrica": o par S-MIX -> S-AG com os tempos que a operacao vai usar no shadow.
#: `window_s` curto nas provas: a janela de 300 s e' a da producao, mas um relogio falso
#: precisa de poucas amostras para descrever o mesmo estado.
CARGA = {"enabled": True, "mode": "shadow", "product": "27b", "setup": S_AG,
         "back_setup": S_MIX, "window_s": 60.0}


def make_sched(load: dict | None = None, *, metrics: Metrics | None = None,
               ready_35b: bool = True):
    clock = FakeClock()
    park = Park(clock)
    park.ready["amd-block-35b"] = ready_35b
    cfg = make_cfg(CARGA if load is None else load)
    sched = GlobalScheduler(
        cfg.settings.units, {b.name: b for b in cfg.backends}, ops=park, transport=park,
        clock=clock.now, sleep=clock.sleep, host_probe=FakeProbe(),
        health_collector=Health(), metrics=metrics,
    )
    thermal = ThermalState(required=True, power_cap_w=238.0, sclk_mhz=2075,
                           sclk_level="2", perf_level="manual")
    for b in sched.boards.values():
        sched.update_board_health(b.backend, BoardHealthSample(
            http_ok=True, engine_on_gpu=True,
            thermal=thermal if b.thermal.required else None))
    return sched, park, clock, cfg


async def fill(sched, *, n: int = 2, prompt: int = 1000) -> list:
    """Ocupa os `n` slots do 27B na 3090 (leases em voo) — a placa fica saturada."""
    leases = []
    for i in range(n):
        lease = await sched.submit(f"sat{i}", "27b", prompt, 64)
        leases.append(lease)
    return leases


async def queue_27b(sched, sid: str = "espera"):
    """Deixa um pedido do 27B na FILA (sem soltar slot): o sinal de espera do detector."""
    fut = asyncio.ensure_future(sched.submit(sid, "27b", 1000, 64, timeout_s=600.0))
    await asyncio.sleep(0)
    await sched._dispatch_pending()
    return fut


async def saturado(sched, clock, *, espera_s: float = 20.0, n: int = 2):
    """Estado de sobrecarga: slots cheios + um pedido esperando ha' `espera_s`."""
    leases = await fill(sched, n=n)
    fut = await queue_27b(sched)
    clock.t += espera_s
    for _ in range(4):                       # amostras espalhadas pela janela
        sched.load_switch.sample(clock.t)
        clock.t += 5
    return leases, fut


async def solta(leases, fut=None):
    for lease in leases:
        try:
            lease.release()
        except Exception:                    # noqa: BLE001 - lease de teste
            pass
    if fut is not None:
        fut.cancel()
        await asyncio.gather(fut, return_exceptions=True)


# ---------------------------------------------------------------------------
# 1. shadow: decide, registra e NAO toca no parque
# ---------------------------------------------------------------------------


async def test_shadow_decide_e_nao_troca_nada():
    metrics = Metrics()
    sched, park, clock, _cfg = make_sched(metrics=metrics)
    ls = sched.load_switch
    ls.cfg.min_samples = 2               # janela curta: 2 amostras ja' descrevem o estado
    ls.cfg.confirm_s = 10.0
    assert ls.shadow is True

    # o parque precisa de `lost_idle_s` de 35B ocioso a partir do primeiro ciclo observado
    assert sched._load_switch_tick is not None
    await sched._load_switch_tick()
    clock.t += 130                       # passou o `lost_idle_s` (120 s) com o 35B parado

    leases, fut = await saturado(sched, clock, espera_s=25.0)
    for _ in range(3):                   # confirmacao: condicao continua por 10 s+
        clock.t += 6
        await sched._load_switch_tick()
    snap = ls.snapshot()
    assert snap["overloaded"] is True
    assert snap["last_decision"] is not None
    assert snap["last_decision"]["setup"] == S_AG
    assert snap["last_decision"]["reason"] == "load"
    assert snap["last_decision"]["outcome"] == "shadow"
    assert snap["shadow_decisions"] >= 1
    # NADA foi trocado
    assert sched.setup == S_MIX
    assert ("drain", "amd-block-35b") not in park.events
    assert not any(ev[0] in ("activate", "deactivate") for ev in park.events)
    # e a metrica diz "decidiu, nao executou"
    assert metrics.load_switch_decisions[("27b", S_AG, "load", "shadow")] >= 1
    assert metrics.load_switch_state["shadow"] is True
    assert metrics.load_switch_state["active"] is False
    await solta(leases, fut)


async def test_ativo_executa_a_troca_e_o_35b_sai():
    metrics = Metrics()
    sched, park, clock, _cfg = make_sched({**CARGA, "mode": "active"}, metrics=metrics)
    ls = sched.load_switch
    ls.cfg.min_samples = 2
    ls.cfg.confirm_s = 10.0
    await sched._load_switch_tick()
    clock.t += 130
    leases, fut = await saturado(sched, clock, espera_s=25.0)
    for _ in range(3):                   # confirmacao: condicao continua por 10 s+
        clock.t += 6
        await sched._load_switch_tick()
    assert sched.setup == S_AG
    assert sched.serves_product("27b") and not sched.serves_product("35b")
    # a troca pagou o protocolo: drenou/parou o 35B e subiu a segunda replica de 27B
    assert ("drain", "amd-block-35b") in park.events
    assert ("deactivate", "amd-block-35b") in park.events
    assert ("activate", "rx-27b") in park.events
    assert metrics.load_switch_decisions[("27b", S_AG, "load", "applied")] == 1
    assert ls.snapshot()["in_overload"] is True
    await solta(leases, fut)


# ---------------------------------------------------------------------------
# 2. os guardas da entrada
# ---------------------------------------------------------------------------


async def test_nao_troca_com_35b_em_voo():
    """Turno de 35B em andamento: o setup que o mataria espera (`lost_inflight`)."""
    sched, _park, clock, _cfg = make_sched()
    ls = sched.load_switch
    ls.cfg.min_samples = 2
    ls.cfg.confirm_s = 10.0
    await sched._load_switch_tick()
    clock.t += 130
    lease35 = await sched.submit("s35", "35b", 2000, 64)      # 35B na placa AMD
    leases, fut = await saturado(sched, clock, espera_s=25.0)
    for _ in range(4):
        clock.t += 6
        await sched._load_switch_tick()
    assert sched.setup == S_MIX
    assert ls.snapshot()["blocked_by"] == "lost_inflight:35b"
    lease35.release()
    await solta(leases, fut)


async def test_nao_troca_com_35b_usado_agora():
    """`lost_idle_s`: o 35B usado ha' pouco nao perde a placa (sessao do dono)."""
    sched, _park, clock, _cfg = make_sched()
    ls = sched.load_switch
    ls.cfg.min_samples = 2
    ls.cfg.confirm_s = 10.0
    await sched._load_switch_tick()
    clock.t += 130
    ls.note_use("35b")                    # um turno de 35B acabou de sair
    leases, fut = await saturado(sched, clock, espera_s=25.0)
    for _ in range(3):
        clock.t += 6
        await sched._load_switch_tick()
    assert sched.setup == S_MIX
    assert ls.snapshot()["blocked_by"].startswith("lost_in_use:35b")
    await solta(leases, fut)


async def test_nao_troca_com_pedido_de_outro_produto_na_fila():
    """Fila de produto de FORA do par (`flashnext` esperando o `on_demand`): adia a troca."""
    sched, _park, clock, _cfg = make_sched()
    ls = sched.load_switch
    ls.cfg.min_samples = 2
    ls.cfg.confirm_s = 10.0
    await sched._load_switch_tick()
    clock.t += 130
    # um pedido de `flashnext` espera a troca do `on_demand` na fila global
    futfx = asyncio.ensure_future(sched.submit("fx", "flashnext", 2000, 64, timeout_s=900.0))
    await asyncio.sleep(0)
    leases, fut = await saturado(sched, clock, espera_s=25.0)
    for _ in range(3):
        clock.t += 6
        await sched._load_switch_tick()
    assert sched.setup == S_MIX
    assert ls.snapshot()["blocked_by"] == "foreign_queue:flashnext"
    futfx.cancel()
    await asyncio.gather(futfx, return_exceptions=True)
    await solta(leases, fut)


async def test_piso_do_35b_bloqueia_setup_degradado():
    """`floor_ctx` (decisao 01/12): o 35B do S-MIX declara 262 144/slot, abaixo de 380k."""
    sched, _park, clock, _cfg = make_sched({**CARGA, "floor_ctx": 380000})
    ls = sched.load_switch
    ls.cfg.min_samples = 2
    ls.cfg.confirm_s = 10.0
    await sched._load_switch_tick()
    clock.t += 130
    leases, fut = await saturated_via_queue(sched, clock)
    for _ in range(3):
        clock.t += 6
        await sched._load_switch_tick()
    assert sched.setup == S_MIX
    assert ls.snapshot()["blocked_by"].startswith("floor_ctx:35b")
    await solta(leases, fut)


async def saturated_via_queue(sched, clock, *, espera_s: float = 25.0):
    """Sobrecarga medida pela FILA (necessaria quando o piso bloqueia antes da ocupacao)."""
    return await saturado(sched, clock, espera_s=espera_s)


async def test_cooldown_impede_duas_trocas_seguidas():
    """`cooldown_s` conta do FIM de cada troca: depois de voltar, a ida espera."""
    sched, _park, clock, _cfg = make_sched({**CARGA, "mode": "active"})
    ls = sched.load_switch
    ls.cfg.cooldown_s = 600.0
    ls.cfg.min_dwell_s = 60.0
    # a troca manual para o S-AG e' o que o cooldown enxerga (fim da troca = agora)
    assert await sched.switch_setup(S_AG, "manual") is True
    clock.t += 61                        # passou o min_dwell
    ls.cfg.min_samples = 2
    ls.cfg.confirm_s = 0.0
    leases, fut = await saturado(sched, clock, espera_s=25.0)
    for _ in range(3):
        clock.t += 6
        await sched._load_switch_tick()
    assert ls.snapshot()["blocked_by"] == "cooldown"
    assert ls.snapshot()["cooldown_left_s"] > 0
    await solta(leases, fut)


async def test_janela_gpu_run_bloqueia_a_entrada():
    sched, _park, clock, _cfg = make_sched()
    ls = sched.load_switch
    ls.cfg.min_samples = 2
    ls.cfg.confirm_s = 0.0
    await sched._load_switch_tick()
    clock.t += 130

    class Janela:
        """Duplo do `GpuWindows`: a RX (unidade do `S-AG`) esta' cercada por uma janela."""
        enabled = True
        active = True

        async def tick(self, product=None):
            return None

        def blocked(self, units):
            return "u-rx" in tuple(units)

        def available_products(self, tokens=None):
            return {"27b", "35b"}

        def hold_ok(self, product):
            return True

        def plan(self, product):
            return None

        def snapshot(self):
            return {"enabled": True, "active": True}

    sched.gpu_windows = Janela()
    leases, fut = await saturado(sched, clock, espera_s=25.0)
    for _ in range(3):
        clock.t += 6
        await sched._load_switch_tick()
    assert sched.setup == S_MIX
    assert ls.snapshot()["blocked_by"] == "gpu_window"
    await solta(leases, fut)


async def test_confirmacao_exige_janela_cheia_e_tempo_continuo():
    """Sem `min_samples` na janela (ou antes de `confirm_s`) a troca nao acontece."""
    sched, _park, clock, _cfg = make_sched()
    ls = sched.load_switch
    ls.cfg.min_samples = 20              # 20 amostras: a janela mal comecou
    ls.cfg.confirm_s = 120.0
    await sched._load_switch_tick()
    clock.t += 130
    leases, fut = await saturado(sched, clock, espera_s=25.0)
    clock.t += 6
    await sched._load_switch_tick()
    assert ls.snapshot()["blocked_by"] == "sem_sobrecarga"
    # com a janela cheia, ainda falta o `confirm_s`
    ls.cfg.min_samples = 2
    for _ in range(3):
        clock.t += 6
        await sched._load_switch_tick()
    assert ls.snapshot()["blocked_by"] == "confirmando"
    assert sched.setup == S_MIX
    await solta(leases, fut)


# ---------------------------------------------------------------------------
# 3. a volta
# ---------------------------------------------------------------------------


async def ir_para_sobrecarga(sched, clock):
    """Leva o parque ao S-AG por um caminho manual (a entrada tem suite propria).

    Aquece a janela e chama `decide()` uma vez logo depois da troca: e' o primeiro ciclo em
    que a politica olha o setup novo, e e' dali que os relogios de calma/confirmacao contam.
    """
    assert await sched.switch_setup(S_AG, "load") is True
    ls = sched.load_switch
    for passo in (0, 5, 10):
        ls.sample(clock.t + passo)
    ls.decide()
    return clock.t


async def test_volta_quando_o_27b_acalma():
    """`return_calm_s` manda: o 27B sem sobrecarga por 200 s devolve o parque ao S-MIX.

    `min_dwell_s` (60 s) sozinho nao basta — e' a prova de que a volta nao e' um relogio
    fixo como o do incidente de 29/11 (`on-demand-back` em 60,0 s).
    """
    metrics = Metrics()
    sched, _park, clock, _cfg = make_sched({**CARGA, "mode": "active"}, metrics=metrics)
    ls = sched.load_switch
    ls.cfg.min_samples = 2
    ls.cfg.min_dwell_s = 60.0
    ls.cfg.cooldown_s = 0.0
    ls.cfg.return_calm_s = 200.0
    ls.cfg.return_queue_idle_s = 20.0
    t0 = await ir_para_sobrecarga(sched, clock)
    # 27B ocioso: nada em voo, nada na fila (a janela e' amostrada como no ciclo real)
    for dt in (30, 60, 90, 130, 199):
        clock.t = t0 + dt
        for passo in range(3):          # amostras dentro da janela, como o worker faria
            ls.sample(clock.t - 10 + 5 * passo)
        await sched._load_switch_tick()
        assert sched.setup == S_AG, dt
    assert ls.snapshot()["calm_age_s"] is not None
    clock.t = t0 + 205
    for passo in range(3):
        ls.sample(clock.t - 10 + 5 * passo)
    await sched._load_switch_tick()
    assert sched.setup == S_MIX
    assert ls.snapshot()["last_decision"]["reason"] == "load-back-idle"
    assert metrics.load_switch_decisions[("27b", S_MIX, "load-back-idle", "applied")] == 1


async def test_volta_por_demanda_do_produto_perdido():
    """Em S-AG o 35B leva 503; `return_demand_hits` recusas com `return_demand_s` voltam."""
    sched, _park, clock, _cfg = make_sched({**CARGA, "mode": "active"})
    ls = sched.load_switch
    ls.cfg.min_dwell_s = 60.0
    ls.cfg.cooldown_s = 0.0
    ls.cfg.return_calm_s = 3600.0        # a calma nao e' o gatilho deste caso
    ls.cfg.max_hold_s = 0.0
    ls.cfg.return_demand_s = 30.0
    t0 = await ir_para_sobrecarga(sched, clock)
    # uma recusa isolada nao volta
    clock.t = t0 + 61
    assert sched.note_absent_demand("35b") is not False
    assert sched.load_switch.note_demand("35b") is True
    await sched._load_switch_tick()
    assert sched.setup == S_AG
    # o cliente repete (Retry-After: 30) e a demanda persiste
    clock.t = t0 + 95
    sched.load_switch.note_demand("35b")
    await sched._load_switch_tick()
    assert sched.setup == S_MIX
    assert ls.snapshot()["last_decision"]["reason"] == "load-back-demand"


async def test_max_hold_devolve_o_35b_mesmo_sob_recarga():
    sched, _park, clock, _cfg = make_sched({**CARGA, "mode": "active"})
    ls = sched.load_switch
    ls.cfg.min_dwell_s = 60.0
    ls.cfg.cooldown_s = 0.0
    ls.cfg.return_calm_s = 3600.0
    ls.cfg.max_hold_s = 600.0
    t0 = await ir_para_sobrecarga(sched, clock)
    clock.t = t0 + 599
    await sched._load_switch_tick()
    assert sched.setup == S_AG
    clock.t = t0 + 601
    await sched._load_switch_tick()
    assert sched.setup == S_MIX
    assert ls.snapshot()["last_decision"]["reason"] == "load-back-maxhold"


async def test_min_dwell_segura_a_volta():
    sched, _park, clock, _cfg = make_sched({**CARGA, "mode": "active"})
    ls = sched.load_switch
    ls.cfg.min_dwell_s = 300.0
    ls.cfg.cooldown_s = 0.0
    ls.cfg.return_calm_s = 0.0
    ls.cfg.max_hold_s = 0.0
    t0 = await ir_para_sobrecarga(sched, clock)
    for dt in (30, 120, 299):
        clock.t = t0 + dt
        await sched._load_switch_tick()
        assert sched.setup == S_AG, dt
    assert ls.snapshot()["blocked_by"] == "min_dwell"


# ---------------------------------------------------------------------------
# 4. o sinal de despejo e a medicao
# ---------------------------------------------------------------------------


async def test_despejo_lru_conta_na_janela():
    """`evicted_lru` e' monotono e a janela ve' o delta (o terceiro gatilho)."""
    sched, _park, clock, _cfg = make_sched()
    ls = sched.load_switch
    board = sched.boards["rtx3090-27b"]
    assert board.kv_unified_ctx > 0
    # dois slots ocupados (KV) e um pedido grande entrando: despeja o LRU
    board.mark_slot_used(0, "s0", 60000)
    board.mark_slot_used(1, "s1", 1000)
    antes = board.evicted_lru
    duros = board.evict_unified_if_needed(1, 80000)
    assert duros and board.evicted_lru == antes + len(duros)
    # a janela de 300 s ve' o delta entre a amostra antiga e a nova
    ls.cfg.min_samples = 1
    ls.sample(clock.t)
    # o slot 0 volta a ter KV de outra sessao e e' despejado de novo
    board.mark_slot_used(0, "s2", 60000)
    assert board.evict_unified_if_needed(1, 80000)
    clock.t += 5
    ls.sample(clock.t)
    assert ls.signals()["evictions"] >= 1


async def test_reuso_de_slot_conta_despejo_que_a_viva_faz():
    """t2823/F-516: o despejo que ACONTECE (rebinding de slot) alimenta `evicted_lru`.

    `evict_unified_if_needed` so' despeja com `kv_unified_ctx > 0` e o empacotamento
    unificado estourando — na viva de 03-07/12 isso deu 0 eventos, enquanto o 27B perdeu o
    KV do vizinho 44 vezes por reuso de slot (journal `idle LRU eviction`). Sem este caso o
    terceiro gatilho do detector de carga fica zerado por construcao.
    """
    sched, _park, _clock, _cfg = make_sched()
    board = sched.boards["rtx3090-27b"]
    board.mark_slot_used(0, "s-antigo", 4096)
    antes = board.evicted_lru
    sched._bind_slot_owner(board, 0, "s-novo", 4096)
    assert board.evicted_lru == antes + 1          # o KV do vizinho saiu da VRAM
    # a mesma sessao reusando o PROPRIO slot nao e' despejo
    sched._bind_slot_owner(board, 0, "s-novo", 5000)
    assert board.evicted_lru == antes + 1
    # e a janela do detector ve' o delta (o terceiro gatilho volta a existir)
    ls = sched.load_switch
    ls.cfg.min_samples = 1
    ls.sample(_clock.t)
    _clock.t += 5
    sched._bind_slot_owner(board, 0, "s-terceiro", 4096)
    ls.sample(_clock.t)
    assert ls.signals()["evictions"] >= 1


async def test_saturacao_tambem_e_sinal_sem_fila():
    """Slots cheios em toda a janela ja' bastam (`busy_ratio`), sem pedido esperando."""
    sched, _park, clock, _cfg = make_sched()
    ls = sched.load_switch
    ls.cfg.min_samples = 3
    ls.cfg.confirm_s = 0.0
    await sched._load_switch_tick()
    clock.t += 130                       # a amostra do primeiro ciclo sai da janela
    leases = await fill(sched, n=2)
    for _ in range(4):
        ls.sample(clock.t)
        clock.t += 5
    sinais = ls.signals()
    assert sinais["busy_ratio"] == 1.0 and sinais["queue_depth"] == 0
    assert ls.snapshot()["overloaded"] is True
    await solta(leases)


# ---------------------------------------------------------------------------
# 5. metricas
# ---------------------------------------------------------------------------


def test_metricas_do_load_switch():
    m = Metrics()
    m.set_load_switch("27b", "shadow", False, True,
                      {"busy_ratio": 0.95, "queue_depth": 2, "queue_wait_s": 31.0,
                       "evictions": 1})
    m.load_switch_decision("27b", "S-AG", "load", "shadow")
    m.load_switch_decision("27b", "S-MIX", "load-back-idle", "applied")
    texto = m.render({})
    assert 'pool_load_switch_active{product="27b",mode="shadow"} 0' in texto
    assert 'pool_load_switch_shadow{product="27b"} 1' in texto
    assert 'pool_load_switch_signal{product="27b",signal="queue_depth"} 2' in texto
    assert ('pool_load_switch_decisions_total{product="27b",setup="S-AG",reason="load",'
            'result="shadow"} 1') in texto
    assert ("pool_load_switch_decisions_total{product=\"27b\",setup=\"S-MIX\","
            "reason=\"load-back-idle\",result=\"applied\"} 1") in texto


def test_pool_nao_publica_metricas_sem_politica():
    """Sem `units.load_switch` as chaves nao aparecem (a viva de hoje nao muda)."""
    sched, _park, _clock, _cfg = make_sched()
    assert sched.load_switch is not None
    sem = make_cfg()                       # sem bloco nenhum
    sched2 = GlobalScheduler(
        sem.settings.units, {b.name: b for b in sem.backends},
        clock=lambda: 100.0, sleep=asyncio.sleep, host_probe=FakeProbe(),
        health_collector=Health(), metrics=Metrics(),
    )
    assert sched2.load_switch is None
    assert sched2.snapshot()["load_switch"] is None
    assert "pool_load_switch_active" not in sched2.metrics.render({})


# ---------------------------------------------------------------------------
# 6. config
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("patch, trecho", [
    ({"setup": "S-FN"}, "S-FN"),
    ({"setup": S_MIX}, "back_setup igual"),
    ({"product": "99b"}, "produto nao declarado"),
    ({"mode": "maybe"}, "mode deve ser"),
    ({"busy_ratio": 1.5}, "busy_ratio"),
    ({"min_samples": 0}, "min_samples"),
    ({"queue_depth": -1}, "queue_depth"),
    ({"evictions": 0.5}, "evictions"),
    ({"floor_ctx": -1}, "floor_ctx"),
    ({"return_demand_hits": 0}, "return_demand_hits"),
    ({"window_s": 0}, "window_s"),
    ({"confirm_s": -1}, "confirm_s"),
])
def test_validacao_recusa_config_invalida(patch, trecho):
    with pytest.raises(ValueError, match=trecho):
        make_cfg({**CARGA, **patch})


def test_validacao_exige_que_o_destino_perca_um_produto():
    """Um par onde o setup de sobrecarga nao perde nada nao teria efeito nenhum."""
    with pytest.raises(ValueError, match="nao perde nenhum produto"):
        cfgmod.from_dict(_raw_com_modos({
            S_MIX: {"block": True, "placements": [
                {"product": "27b", "backend": "rtx3090-27b", "units": ["u-3090"],
                 "model": "m27", "ctx": 131072}]},
            S_AG: {"block": True, "placements": [
                {"product": "27b", "backend": "rtx3090-27b", "units": ["u-3090"],
                 "model": "m27", "ctx": 131072},
                {"product": "27b", "backend": "rx-27b", "units": ["u-rx"],
                 "model": "m27x", "ctx": 131072}]},
        }))


def test_validacao_recusa_dois_donos_no_mesmo_setup():
    """`on_demand` e `load_switch` no mesmo setup = dois donos da mesma troca."""
    with pytest.raises(ValueError, match="dois donos"):
        cfgmod.from_dict(_raw_com_on_demand_em(S_AG))


def test_config_desligada_nao_cria_politica():
    sched, _park, _clock, cfg = make_sched({**CARGA, "enabled": False})
    assert cfg.settings.units.load_switch.enabled is False
    assert sched.load_switch is None


def test_fragmento_carrega_junto_da_combinada():
    """O bloco entregue em `deploy/load-switch-shadow.yaml` e' o da config VIVA.

    E' o contrato do deploy em shadow, e ele vale nas DUAS fases:

    * antes do commit de deploy, o coordenador INSERE o `load_switch` do fragmento em
      `deploy/config-t2318-combined.yaml` e este teste prova que o resultado passa no parser
      real (que recusa chave desconhecida e valida o par de setups);
    * depois (t2581), o bloco ja' esta' na combinada — entao o teste cobra que o da combinada
      seja **identico** ao do fragmento, folha a folha: e' o que impede o fragmento de virar
      documentacao morta e o que faz o rollback (`remover o bloco`) ser o mesmo nos dois lados.

    Nos dois caminhos o teste tambem fixa o que o fragmento promete: `mode: shadow`, o par
    `S-MIX`/`S-AG` do 27B e o piso DESLIGADO (o piso np2/ctx380k do 35B so' vale para o
    fallback na MI50, que o F-417 ainda nao mediu).
    """
    import yaml
    from pathlib import Path

    pool = Path(__file__).resolve().parents[1]
    vivo = yaml.safe_load((pool / "deploy" / "config-t2318-combined.yaml")
                          .read_text(encoding="utf-8"))
    frag = yaml.safe_load((pool / "deploy" / "load-switch-shadow.yaml")
                         .read_text(encoding="utf-8"))
    bloco = frag["units"]["load_switch"]
    unidades = vivo["settings"]["units"]
    from f870_rollback import rollback_to_legacy

    # F-870: somente a chave mestre diverge. Fixe as demais folhas e valide
    # o bloco ainda ligado em shadow na config de rollback.
    assert bloco["enabled"] is True
    assert unidades["load_switch"] == {**bloco, "enabled": False}
    cfg = cfgmod.from_dict(rollback_to_legacy(vivo))
    ls = cfg.settings.units.load_switch
    assert (ls.enabled, ls.mode) == (True, "shadow")
    assert (ls.product, ls.setup, ls.back_setup) == ("27b", "S-AG", "S-MIX")
    assert (ls.floor_ctx, ls.floor_np) == (0, 0)
    # o par tem de existir na viva e o `S-AG` tem de PERDER o 35B (senao nao ha ganho)
    modos = cfg.settings.units.modes
    assert ls.setup in modos and ls.back_setup in modos
    servidos = {p.product for p in modos[ls.setup].placements}
    perdidos = {p.product for p in modos[ls.back_setup].placements} - servidos
    assert perdidos == {"35b"}
    assert ls.product in servidos


def test_get_pool_setup_resume_a_politica_de_carga():
    """`GET /pool/setup` passa a trazer o resumo de `load_switch` (F-416/t2578).

    O snapshot completo fica em `/stats`; aqui basta o que responde "quer trocar agora, e se
    nao, por que nao" — `in_overload`, `blocked_by` e a ultima decisao.
    """
    import json
    import os

    from pool_proxy.http.setup import SetupMixin

    sched, _park, clock, _cfg = make_sched()
    sched.load_switch.cfg.min_samples = 2
    sched.load_switch.cfg.confirm_s = 0.0

    class App(SetupMixin):
        scheduler = sched
        units = None

    class Req:
        method = "GET"
        headers = {"Authorization": "Bearer k"}

    app = App()
    os.environ["POOL_SETUP_KEY"] = "k"          # a rota exige chave (fail-closed sem ela)

    async def go():
        await sched._load_switch_tick()
        clock.t += 130
        return json.loads((await app.setup_ep(Req())).text)

    body = asyncio.run(go())
    assert body["setup"] == S_MIX
    assert body["load_switch"]["mode"] == "shadow"
    assert body["load_switch"]["in_overload"] is False
    assert body["load_switch"]["blocked_by"].startswith(("sem_sobrecarga", "lost_in_use",
                                                         "amostrando"))


def test_loadswitch_direto_nao_decide_sem_scheduler():
    """A politica e' defensiva: sem scheduler ou desligada, `decide()` e' `None`."""
    cfg = make_cfg(CARGA).settings.units.load_switch
    ls = LoadSwitch(cfg, None, clock=lambda: 0.0)
    assert ls.decide() is None
    assert ls.enabled is True and ls.shadow is True


def _raw_com_modos(modos: dict) -> dict:
    raw = {
        "models": ["local/pool"],
        "backends": [
            {"name": "rtx3090-27b", "url": "http://127.0.0.1:8001", "np": 2,
             "ctx_max": 131072},
            {"name": "rx-27b", "url": "http://127.0.0.1:8002", "np": 2, "ctx_max": 131072},
        ],
        "settings": {"units": {
            "enabled": True, "default_mode": S_MIX,
            "units": {"u-3090": {"arch": "cuda", "vram_gib": 23.5},
                      "u-rx": {"arch": "hip", "vram_gib": 19.2}},
            "products": {"27b": {"ctx_min": 131072}},
            "modes": modos,
            "scheduler": {"enabled": True},
            "load_switch": {"enabled": True, "product": "27b", "setup": S_AG,
                            "back_setup": S_MIX},
        }},
    }
    return raw


def _raw_com_on_demand_em(setup: str) -> dict:
    """Config com `on_demand` valido apontando para `setup` E `load_switch` no mesmo setup.

    Para o perfil `on_demand` ser VALIDO ele precisa de um produto que o setup de destino
    sirva e o de volta NAO (e' o gatilho dele): aqui o `inkling` existe so' no `S-AG`.
    """
    modos = {
        S_MIX: {"block": True, "placements": [
            {"product": "27b", "backend": "rtx3090-27b", "units": ["u-3090"],
             "model": "m27", "ctx": 131072},
            {"product": "35b", "backend": "amd-block-35b", "units": ["u-rx", "u-mi50"],
             "model": "m35", "ctx": 262144},
        ]},
        S_AG: {"block": True, "placements": [
            {"product": "27b", "backend": "rtx3090-27b", "units": ["u-3090"],
             "model": "m27", "ctx": 131072},
            {"product": "inkling", "backend": "rx-inkling", "units": ["u-rx"],
             "model": "mink", "ctx": 131072},
        ]},
    }
    raw = _raw_com_modos(modos)
    raw["backends"].append({"name": "amd-block-35b", "url": "http://127.0.0.1:8005",
                            "np": 2, "ctx_max": 262144})
    raw["backends"].append({"name": "rx-inkling", "url": "http://127.0.0.1:8003",
                            "np": 2, "ctx_max": 131072})
    raw["settings"]["units"]["units"]["u-mi50"] = {"arch": "hip", "vram_gib": 15.4}
    raw["settings"]["units"]["products"]["35b"] = {"ctx_min": 262144}
    raw["settings"]["units"]["products"]["inkling"] = {"ctx_min": 131072}
    raw["settings"]["units"]["on_demand"] = {
        "enabled": True,
        "profiles": [{"product": "inkling", "setup": setup, "back_setup": S_MIX,
                      "hold": True, "wait_s": 900}],
    }
    return raw
