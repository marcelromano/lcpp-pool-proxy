"""t2840 (F-522) — `on_demand.fallback_setup`: o Inkling disponivel quando a 3090 esta' cercada.

O buraco medido em 07/12 (producao, t2840 §3): o perfil do `inkling` aponta para o `S-INK-35`
(Inkling na 3090, 2x131 072/slot — o melhor por turno), mas com a 3090 cercada por uma janela
`gpu-run` o `switch_setup` recusa o start do placement novo (`blocked_starts`) e o pedido do
Inkling levava **503**, mesmo com a backend-e do par livre. O pool ja' tinha o setup que serve o
mesmo produto sem tocar a 3090 (`S-INK-backend-o`: Inkling na backend-e + 27B mantido na 3090) —
faltava a politica saber escolhe-lo.

O que este arquivo fixa:

1. sem `fallback_setup` NADA muda: entrada cercada => nenhuma decisao (comportamento anterior);
2. com `fallback_setup`, entrada cercada => troca para o fallback com motivo
   `on-demand-fallback`, e a volta (`on-demand-idle`/`on-demand-back`) vale **montado no
   fallback** — senao o parque ficaria preso nele;
3. o fallback so' e' escolhido se o `switch_setup` realmente puder subir: a checagem e' a mesma
   dele (placement NOVO cercado bloqueia; placa MANTIDA cercada nao — o 27B da 3090 e' mantido
   dos dois lados e nao impede o `S-INK-backend-o`);
4. fallback cercado tambem => nenhuma decisao (nao troca "para pior");
5. validacao de config: fallback desconhecido, igual ao `setup`/`back_setup`, que nao serve o
   produto ou que ja' e' o `setup` de outro perfil => `ValueError`.
"""
from __future__ import annotations

import pytest

from pool_proxy import config as cfgmod
from pool_proxy.gpu_windows import GpuWindows
from pool_proxy.ondemand import OnDemandSetup
from pool_proxy.scheduler import BoardHealthSample, GlobalScheduler, ThermalState

from test_t2160_setups import EndpointFacts, FakeClock, FakeProbe, GGUF_27B, GGUF_35B_IQ4, Health, Park, V4

GGUF_INK = "/models/inkling-2-mini-q4km/model.gguf"


class ParkInk(Park):
    def __init__(self, clock: FakeClock, **kw) -> None:
        super().__init__(clock, **kw)
        self.ready["backend-ca"] = False
        self.ready["rx-inkling"] = False
        self.ready["backend-t"] = False
        for nome, sha in (("backend-ca", "e"), ("rx-inkling", "f"), ("backend-t", "f")):
            ctx = 131072 if nome == "backend-ca" else (65536 if nome == "rx-inkling" else 32768)
            self.facts[nome] = EndpointFacts(model_path=GGUF_INK, gguf_sha256=sha * 64,
                                             state_contract=dict(V4), ctx_slot=ctx, np=2)


MODES = {
    "S-MIX": {"block": True, "placements": [
        {"product": "27b", "backend": "backend-au", "units": ["u-3090"],
         "model": "backend-h", "ctx": 131072},
        {"product": "35b", "backend": "backend-b", "units": ["u-rx", "u-backend-e"],
         "model": "qwen3.6-35b-mhip", "ctx": 262144},
    ]},
    "S-INK-35": {"block": True, "placements": [
        {"product": "inkling", "backend": "backend-ca", "units": ["u-3090"],
         "model": "inkling-2-mini", "ctx": 131072},
        {"product": "35b", "backend": "backend-b", "units": ["u-rx", "u-backend-e"],
         "model": "qwen3.6-35b-mhip", "ctx": 262144},
    ]},
    "S-27": {"block": True, "placements": [
        {"product": "27b", "backend": "backend-au", "units": ["u-3090"],
         "model": "backend-h", "ctx": 131072},
    ]},
    "S-INK-backend-o": {"block": True, "placements": [
        {"product": "inkling", "backend": "backend-t", "units": ["u-backend-e"],
         "model": "inkling-2-mini", "ctx": 32768},
        {"product": "27b", "backend": "backend-au", "units": ["u-3090"],
         "model": "backend-h", "ctx": 131072},
    ]},
}

PERFIL = {"product": "inkling", "setup": "S-INK-35", "back_setup": "S-MIX", "hold": True,
          "retry_after_s": 300, "demand_ttl_s": 900, "wait_s": 360, "dwell_s": 0,
          "defer_max_s": 120, "min_dwell_s": 60, "idle_s": 900,
          "back_demand_persist_s": 120, "back_min_idle_s": 600, "min_switch_interval_s": 600}


def _raw(profiles: list[dict]) -> dict:
    return {
        "models": ["local/pool", "qwen3.8-27b", "qwen3.6-35b", "inkling-2-mini"],
        "backends": [
            {"name": "backend-au", "url": "http://127.0.0.1:8001", "np": 2,
             "ctx_max": 131072, "kv_unified_ctx": 131072, "prefill_tps": 630, "decode_tps": 65,
             "engine_id": "e-3090-27", "engine_owner": "pool-proxy",
             "handoff_model_path": GGUF_27B, "handoff_gguf_path": GGUF_27B},
            {"name": "backend-b", "url": "http://127.0.0.1:8005", "np": 2,
             "ctx_max": 262144, "prefill_tps": 1270, "decode_tps": 108,
             "engine_id": "e-amd-35", "engine_owner": "pool-proxy",
             "handoff_model_path": GGUF_35B_IQ4, "handoff_gguf_path": GGUF_35B_IQ4},
            {"name": "backend-ca", "url": "http://127.0.0.1:8001", "np": 2,
             "ctx_max": 131072, "prefill_tps": 1282, "decode_tps": 90,
             "engine_id": "e-3090-ink", "engine_owner": "pool-proxy",
             "handoff_model_path": GGUF_INK, "handoff_gguf_path": GGUF_INK},
            {"name": "backend-t", "url": "http://127.0.0.1:8007", "np": 3,
             "ctx_max": 32768, "prefill_tps": 362, "decode_tps": 54,
             "engine_id": "e-backend-s", "engine_owner": "pool-proxy",
             "handoff_model_path": GGUF_INK, "handoff_gguf_path": GGUF_INK},
        ],
        "settings": {"units": {
            "enabled": True, "default_mode": "S-MIX",
            "units": {
                "u-3090": {"arch": "cuda", "vram_gib": 23.5, "host": "backend-at"},
                "u-rx": {"arch": "hip", "vram_gib": 19.2, "host": "rx"},
                "u-backend-e": {"arch": "hip", "vram_gib": 15.4, "host": "backend-e"},
            },
            "products": {
                "27b": {"ctx_min": 131072, "prefer": ["u-3090", "u-rx"], "models": ["local/pool"]},
                "35b": {"ctx_min": 262144, "prefer": ["u-rx", "u-backend-e"],
                        "models": ["qwen3.6-35b"]},
                "inkling": {"ctx_min": 32768, "prefer": [], "ctx_presets": [131072, 32768],
                            "models": ["inkling-2-mini"]},
            },
            "modes": MODES,
            "actuator": {"enabled": True, "engines": {
                "backend-au": {"host": "engine-backend-at", "unit": "backend-ae"},
                "backend-b": {"host": "engine-rx", "unit": "backend-ch"},
                "backend-ca": {"host": "engine-backend-at", "unit": "backend-ag"},
                "backend-t": {"host": "engine-rx", "unit": "u-backend-t"},
            }},
            "handoff": {"enabled": True, "min_tokens": 8192, "state_version": 4,
                        "cache_type_k": "q8_0", "cache_type_v": "q8_0"},
            "scheduler": {"enabled": True, "interactive_timeout_s": 5.0,
                          "migration_saturation_wait_s": 0.2},
            "on_demand": {"enabled": True, "profiles": profiles},
            "drain_timeout_s": 5.0, "eval_interval_s": 3600.0,
        }},
    }


def make(profiles: list[dict], *, queue=None):
    clock = FakeClock()
    park = ParkInk(clock)
    cfg = cfgmod.from_dict(_raw(profiles))
    sched = GlobalScheduler(
        cfg.settings.units, {b.name: b for b in cfg.backends}, ops=park, transport=park,
        clock=clock.now, sleep=clock.sleep, host_probe=FakeProbe(),
        health_collector=Health())
    thermal = ThermalState(required=True, power_cap_w=238.0, sclk_mhz=2075,
                           sclk_level="2", perf_level="manual")
    for b in sched.boards.values():
        sched.update_board_health(b.backend, BoardHealthSample(
            http_ok=True, engine_on_gpu=True, thermal=thermal if b.thermal.required else None))
    # `gpu_queue_sources` so' pode ser escrito depois do parse (exige o executor do testjobs
    # declarado na config); o `GpuWindows` le' este MESMO objeto de config.
    sched.cfg.gpu_queue_sources = {"u-3090": "cuda", "u-rx": "rx", "u-backend-e": "backend-e"}
    q = {"u-3090": [], "u-rx": [], "u-backend-e": []} if queue is None else queue

    async def fetch(unit):
        rows = q.get(unit)
        return {"tickets": rows} if rows is not None else None

    sched.gpu_windows = GpuWindows(sched, fetch)
    return sched, park, clock, q


def ticket():
    return {"id": "t2840-janela", "state": "running", "max_s": 600, "age_s": 30, "lane": "slow"}


def demanda(sched, product="inkling"):
    """Registra a demanda como o `warmup_retry_after`/fila do perfil faria."""
    prof = sched.on_demand.for_product(product)
    assert prof is not None
    assert prof.note_demand(product) is True


@pytest.mark.asyncio
async def test_sem_fallback_nada_muda_com_a_3090_cercada():
    """Comportamento anterior preservado: entrada cercada => nenhuma decisao."""
    sched, park, clock, q = make([PERFIL])
    q["u-3090"] = [ticket()]
    await sched.gpu_windows.refresh()
    assert sched.gpu_windows.active
    demanda(sched)
    clock.t += 1
    assert sched.on_demand.decide() is None
    assert sched.setup == "S-MIX"


@pytest.mark.asyncio
async def test_com_fallback_a_entrada_vai_para_a_mi50_e_volta_do_fallback():
    perfil = {**PERFIL, "fallback_setup": "S-INK-backend-o"}
    sched, park, clock, q = make([perfil])
    q["u-3090"] = [ticket()]                 # 3090 cercada: o S-INK-35 nao pode subir
    await sched.gpu_windows.refresh()
    park.ready["backend-t"] = True
    demanda(sched)
    clock.t += 1
    alvo = sched.on_demand.decide()
    assert alvo == ("S-INK-backend-o", "on-demand-fallback"), alvo

    # a troca de verdade (a backend-e e' placement NOVO; a 3090 fica mantida com o 27B)
    assert await sched.switch_setup(alvo[0], alvo[1]) is True
    assert sched.setup == "S-INK-backend-o"
    assert ("activate", "backend-t") in park.events
    assert not any(e[0] == "deactivate" and e[1] == "backend-au" for e in park.events)

    # montado no FALLBACK, a volta por ociosidade vale (senao o parque ficaria preso nele):
    # `cur` = S-INK-backend-o nao e' o `setup` do perfil, e' o fallback — o ramo de
    # ociosidade tem de valer nos DOIS (era so' `cur == cfg.setup` antes da t2840).
    sched.on_demand.note_switch("S-INK-backend-o")
    assert sched.on_demand.decide() is None            # `min_dwell_s` (60 s) ainda
    clock.t += 961                                     # > min_dwell_s e > idle_s
    assert sched.on_demand.decide() == ("S-MIX", "on-demand-idle")


@pytest.mark.asyncio
async def test_fallback_cercado_tambem_nao_troca():
    perfil = {**PERFIL, "fallback_setup": "S-INK-backend-o"}
    sched, park, clock, q = make([perfil])
    q["u-3090"] = [ticket()]                 # 3090 cercada (principal impossivel)
    q["u-backend-e"] = [ticket()]                 # backend-e cercada (fallback impossivel)
    await sched.gpu_windows.refresh()
    demanda(sched)
    clock.t += 1
    assert sched.on_demand.decide() is None


@pytest.mark.asyncio
async def test_o_principal_tem_preferencia_quando_esta_livre():
    """O fallback e' excecao: sem janela, o perfil continua indo ao `setup` principal."""
    perfil = {**PERFIL, "fallback_setup": "S-INK-backend-o"}
    sched, park, clock, q = make([perfil])
    park.ready["backend-ca"] = True
    await sched.gpu_windows.refresh()
    demanda(sched)
    clock.t += 1
    assert sched.on_demand.decide() == ("S-INK-35", "on-demand")


def test_validacao_do_fallback():
    base = [PERFIL]
    # desconhecido
    with pytest.raises(ValueError, match="fallback_setup: modo desconhecido"):
        cfgmod.from_dict(_raw([{**base[0], "fallback_setup": "S-NAO-EXISTE"}]))
    # igual ao setup principal
    with pytest.raises(ValueError, match="fallback_setup igual ao setup"):
        cfgmod.from_dict(_raw([{**base[0], "fallback_setup": "S-INK-35"}]))
    # igual ao back_setup
    with pytest.raises(ValueError, match="fallback_setup igual ao back_setup"):
        cfgmod.from_dict(_raw([{**base[0], "fallback_setup": "S-MIX"}]))
    # nao serve o produto
    with pytest.raises(ValueError, match="nao serve o produto"):
        cfgmod.from_dict(_raw([{**base[0], "fallback_setup": "S-27"}]))
    # valido
    cfg = cfgmod.from_dict(_raw([{**base[0], "fallback_setup": "S-INK-backend-o"}]))
    prof = cfg.settings.units.on_demand.profiles[0]
    assert prof.fallback_setup == "S-INK-backend-o"


def test_o_perfil_publica_o_fallback_no_stats():
    """`/stats.scheduler.on_demand.profiles[].fallback_setup` — chave aditiva (contrato)."""
    cfg = cfgmod.from_dict(_raw([{**PERFIL, "fallback_setup": "S-INK-backend-o"}]))
    sched = GlobalScheduler(
        cfg.settings.units, {b.name: b for b in cfg.backends},
        clock=lambda: 100.0, sleep=lambda _s: None, host_probe=FakeProbe(),
        health_collector=Health())
    snap = sched.on_demand.snapshot()          # um perfil = forma plana (t2198)
    assert snap["fallback_setup"] == "S-INK-backend-o"
    # e o perfil sem fallback publica a chave vazia (forma estavel)
    cfg2 = cfgmod.from_dict(_raw([PERFIL]))
    sched2 = GlobalScheduler(
        cfg2.settings.units, {b.name: b for b in cfg2.backends},
        clock=lambda: 100.0, sleep=lambda _s: None, host_probe=FakeProbe(),
        health_collector=Health())
    assert sched2.on_demand.snapshot()["fallback_setup"] == ""
