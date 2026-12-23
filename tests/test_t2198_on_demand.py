"""t2198/P1 — troca automatica de setup por demanda: `S-MIX` -> `S-FN` -> `S-MIX`.

O que este modulo prova (tudo em CPU, sem GPU, sem deploy — o smoke real da RX fica para
uma janela autorizada):

1. **config opt-in**: `units.on_demand` nasce desligado, reprova chave valor errada (setup
   desconhecido, produto que o setup de volta tambem serve, `wait_s` <= 0, chave extra) e o
   contrato vivo (`deploy/config-r1-candidate.yaml`) declara o par `flashnext`/`S-FN`/`S-MIX`.
2. **politica** (`OnDemandSetup`): quem espera a troca (e nao leva 503), qual prazo de fila
   ganha cada produto (so quem PRECISA da troca) e quando a troca e pedida (dwell, defer de
   turno em voo no produto que sai, `min_dwell`/`idle_s` da volta, `pin` manual manda).
3. **simulacao do ciclo completo** com o `GlobalScheduler` real e duplos de `ParkOps`/
   `StateTransport`: pedido de Flash-Next em S-MIX -> troca pelo mesmo caminho do
   `/pool/setup` -> lease em `rx-flashnext` -> ociosidade -> volta ao S-MIX **com o KV do
   35B restaurado do cofre** (0 sessao perdida) e o 27B intocado na 3090. Inclui o turno de
   35B que chega com o S-FN no ar: ele espera na fila (nao leva 503) e a volta e pedida por
   demanda.
"""
from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

from pool_proxy import config as cfgmod
from pool_proxy.app import App
from pool_proxy.config import validate as cfgvalidate
from pool_proxy.scheduler import BoardHealthSample, GlobalScheduler, ThermalState
from pool_proxy.units import EndpointFacts

from test_t2160_setups import (FakeClock, FakeProbe, GGUF_27B, GGUF_35B_IQ4, Health, Park,
                               V4)

GGUF_FN = "/models/qwen3.8-flashnext-avalon-iq3ks/model.gguf"


class ParkFN(Park):
    """Parque duplo com a quinta engine (Flash-Next na RX solo, `:8003`)."""

    def __init__(self, clock: FakeClock, **kw) -> None:
        super().__init__(clock, **kw)
        self.ready["rx-flashnext"] = False
        self.facts["rx-flashnext"] = EndpointFacts(
            model_path=GGUF_FN, gguf_sha256="f" * 64, state_contract=dict(V4),
            ctx_slot=49152, np=4,
        )


def make_cfg(*, on_demand: dict | None = None, sched_over: dict | None = None):
    """S-AG / S-MIX (27B + 35B M-HIP) / S-FN (27B + Flash-Next) / S-35N."""
    modes = {
        "S-AG": {"block": True, "placements": [
            {"product": "27b", "backend": "rtx3090-27b", "units": ["u-3090"], "model": "mi50-27b", "ctx": 131072},
            {"product": "27b", "backend": "rx-27b", "units": ["u-rx"], "model": "qwen3.8-27b-rx", "ctx": 131072},
        ]},
        "S-MIX": {"block": True, "placements": [
            {"product": "27b", "backend": "rtx3090-27b", "units": ["u-3090"], "model": "mi50-27b", "ctx": 131072},
            {"product": "35b", "backend": "amd-block-35b", "units": ["u-rx", "u-mi50"], "model": "qwen3.6-35b-mhip", "ctx": 262144},
        ]},
        "S-FN": {"block": True, "placements": [
            {"product": "27b", "backend": "rtx3090-27b", "units": ["u-3090"], "model": "mi50-27b", "ctx": 131072},
            {"product": "flashnext", "backend": "rx-flashnext", "units": ["u-rx"], "model": "qwen3.8-flashnext", "ctx": 49152},
        ]},
        "S-35N": {"block": True, "placements": [
            {"product": "35b", "backend": "rtx3090-35b", "units": ["u-3090"], "model": "qwen3.6-35b-iq3s", "ctx": 262144},
            {"product": "27b", "backend": "rx-27b", "units": ["u-rx"], "model": "qwen3.8-27b-rx", "ctx": 131072},
        ]},
    }
    scheduler = {"enabled": True, "interactive_timeout_s": 5.0,
                 "migration_saturation_wait_s": 0.2}
    if sched_over:
        scheduler.update(sched_over)
    raw = {
        "models": ["local/pool", "qwen3.8-27b", "qwen3.6-35b", "qwen3.8-flashnext"],
        "backends": [
            {"name": "rtx3090-27b", "url": "http://127.0.0.1:8001", "np": 2, "ctx_max": 131072,
             "kv_unified_ctx": 131072, "prefill_tps": 630, "decode_tps": 65,
             "engine_id": "e-3090-27", "engine_owner": "pool-proxy",
             "handoff_model_path": GGUF_27B, "handoff_gguf_path": GGUF_27B},
            {"name": "rtx3090-35b", "url": "http://127.0.0.1:8001", "np": 2, "ctx_max": 262144,
             "prefill_tps": 3340, "decode_tps": 235,
             "engine_id": "e-3090-35", "engine_owner": "pool-proxy",
             "handoff_model_path": GGUF_35B_IQ4, "handoff_gguf_path": GGUF_35B_IQ4},
            {"name": "rx-27b", "url": "http://127.0.0.1:8002", "np": 2, "ctx_max": 131072,
             "kv_unified_ctx": 131072, "prefill_tps": 700, "decode_tps": 56,
             "engine_id": "e-rx-27", "engine_owner": "pool-proxy",
             "handoff_model_path": GGUF_27B, "handoff_gguf_path": GGUF_27B},
            {"name": "amd-block-35b", "url": "http://127.0.0.1:8005", "np": 2, "ctx_max": 262144,
             "prefill_tps": 1270, "decode_tps": 108,
             "engine_id": "e-amd-35", "engine_owner": "pool-proxy",
             "handoff_model_path": GGUF_35B_IQ4, "handoff_gguf_path": GGUF_35B_IQ4},
            {"name": "rx-flashnext", "url": "http://127.0.0.1:8003", "np": 4, "ctx_max": 49152,
             "prefill_tps": 220, "decode_tps": 15,
             "engine_id": "e-rx-fn", "engine_owner": "pool-proxy",
             "slot_pick": "engine", "permit_wait": "deadline"},
        ],
        "settings": {
            "units": {
                "enabled": True,
                "default_mode": "S-MIX",
                "units": {
                    "u-3090": {"arch": "cuda", "vram_gib": 23.5, "host": "rtx3090"},
                    "u-rx": {"arch": "hip", "vram_gib": 19.2, "host": "rx", "thermal_gate": True},
                    "u-mi50": {"arch": "hip", "vram_gib": 15.4, "host": "mi50"},
                },
                "products": {
                    "27b": {"ctx_min": 131072, "prefer": ["u-3090", "u-rx", "u-mi50"],
                            "models": ["local/pool", "qwen3.8-27b"]},
                    "35b": {"ctx_min": 262144, "prefer": ["u-rx", "u-3090", "u-mi50"],
                            "models": ["qwen3.6-35b"]},
                    "flashnext": {"ctx_min": 32768, "prefer": ["u-rx"],
                                  "models": ["qwen3.8-flashnext"]},
                },
                "modes": modes,
                "actuator": {"enabled": True, "engines": {
                    "rtx3090-27b": {"host": "engine-rtx3090", "unit": "nvidia-ik"},
                    "rx-27b": {"host": "engine-rx", "unit": "u-rx-27b"},
                    "amd-block-35b": {"host": "engine-rx", "unit": "u-hip-35b"},
                    "rx-flashnext": {"host": "engine-rx", "unit": "u-rx-flashnext"},
                }},
                "handoff": {"enabled": True, "min_tokens": 8192, "state_version": 4,
                            "cache_type_k": "q8_0", "cache_type_v": "q4_0",
                            "per_product": {"35b": {"cache_type_k": "q8_0", "cache_type_v": "q8_0"}}},
                "scheduler": scheduler,
                "drain_timeout_s": 5.0,
                "eval_interval_s": 3600.0,
            }
        },
    }
    if on_demand is not None:
        raw["settings"]["units"]["on_demand"] = on_demand
    return cfgmod.from_dict(raw)


OD = {"enabled": True, "product": "flashnext", "setup": "S-FN", "back_setup": "S-MIX",
      "wait_s": 900, "dwell_s": 0, "defer_max_s": 120, "min_dwell_s": 60,
      "idle_s": 600}


def make_sched(*, on_demand: dict | None = OD, **kw):
    clock = FakeClock()
    park = ParkFN(clock, controls_engines=kw.pop("controls_engines", True))
    cfg = make_cfg(on_demand=on_demand, **kw)
    sched = GlobalScheduler(
        cfg.settings.units, {b.name: b for b in cfg.backends}, ops=park, transport=park,
        clock=clock.now, sleep=clock.sleep, host_probe=FakeProbe(),
        health_collector=Health(),
    )
    healthy = BoardHealthSample(
        http_ok=True, engine_on_gpu=True,
        thermal=ThermalState(required=True, power_cap_w=238.0, sclk_mhz=2075,
                             sclk_level="2", perf_level="manual"))
    for b in sched.boards.values():
        sched.update_board_health(b.backend, BoardHealthSample(
            http_ok=True, engine_on_gpu=True, thermal=healthy.thermal if b.thermal.required else None))
    return sched, park, cfg, clock


async def pump(sched, clock, until=None, *, ticks: int = 60, step: float = 1.0) -> bool:
    """Emula o ciclo do `_worker` (on-demand + despacho) com relogio de teste."""
    for _ in range(ticks):
        if until is not None and until():
            return True
        if sched.on_demand is not None:
            await sched._on_demand_tick()
        await sched._dispatch_pending()
        clock.t += step
        await asyncio.sleep(0)
        await asyncio.sleep(0)
    return bool(until()) if until is not None else False


# ---------------------------------------------------------------------------
# 1. config: opt-in, validacao e contrato do repo
# ---------------------------------------------------------------------------


def test_config_default_is_off():
    cfg = make_cfg()
    od = cfg.settings.units.on_demand
    assert od.enabled is False and od.product == "" and od.setup == ""
    assert od.wait_s == 900.0 and od.idle_s == 600.0


def test_config_parses_the_pair():
    cfg = make_cfg(on_demand=OD)
    od = cfg.settings.units.on_demand
    assert (od.enabled, od.product, od.setup, od.back_setup) == (True, "flashnext", "S-FN", "S-MIX")
    assert od.wait_s == 900 and od.idle_s == 600 and od.defer_max_s == 120


@pytest.mark.parametrize("over, trecho", [
    ({"setup": "S-NOPE"}, "modo desconhecido"),
    ({"back_setup": "S-FN"}, "back_setup igual"),
    ({"back_setup": "S-NOPE"}, "back_setup: modo desconhecido"),
    ({"product": "vision"}, "produto nao declarado"),
    ({"product": "27b"}, "tambem serve"),           # o setup de volta tambem serve 27b
    ({"wait_s": 0}, "wait_s"),
    ({"idle_s": -1}, "wait_s"),
    ({"teimosia": 1}, "chaves desconhecidas"),
    ({"product": ""}, "exige `product`"),
])
def test_config_rejects_bad_on_demand(over, trecho):
    with pytest.raises(ValueError, match=trecho):
        make_cfg(on_demand={**OD, **over})


def test_config_rejects_enabled_without_scheduler():
    with pytest.raises(ValueError, match="exige"):
        make_cfg(on_demand=OD, sched_over={"enabled": False})


def test_repo_config_declares_the_pair():
    root = Path(__file__).resolve().parents[1]
    live = cfgmod.load(str(root / "deploy" / "config-r1-candidate.yaml"))
    od = live.settings.units.on_demand
    assert (od.enabled, od.product, od.setup, od.back_setup) == (True, "flashnext", "S-FN", "S-MIX")
    assert od.wait_s > 300                     # > troca medida (t2191 §4)
    assert od.wait_s < 1200                    # < request_timeout do LiteLLM
    assert od.idle_s > 0 and od.min_dwell_s > 0 and od.defer_max_s > 0
    # o espelho com `default_mode: S-FN` NAO liga a troca automatica (brigaria com o default)
    mirror = cfgmod.load(str(root / "deploy" / "setups" / "s-fn.yaml"))
    assert mirror.settings.units.on_demand.enabled is False
    # e o S-MIX (setup padrao) nao ganha a chave
    smix = cfgmod.load(str(root / "deploy" / "setups" / "s-mix.yaml"))
    assert smix.settings.units.on_demand.enabled is False


# ---------------------------------------------------------------------------
# 2. politica: quem espera, com que prazo, e quando trocar
# ---------------------------------------------------------------------------


def test_accepts_only_the_products_that_change_sides():
    sched, _park, _cfg, _clock = make_sched()
    od = sched.on_demand
    assert od.members() == {"flashnext", "35b"}       # 27b esta nos dois setups
    assert od.accepts("flashnext") and od.accepts("35b")
    assert not od.accepts("27b") and not od.accepts("vision")


def test_wait_budget_only_for_who_needs_the_switch():
    sched, _park, _cfg, _clock = make_sched()
    od = sched.on_demand
    # S-MIX no ar: flashnext precisa da troca (prazo longo); 35b e servido (prazo normal)
    assert sched.setup == "S-MIX"
    assert od.wait_s_for("flashnext") == 900.0
    assert od.wait_s_for("35b") is None
    assert od.wait_s_for("27b") is None
    assert sched.queue_budget_s("flashnext") == 900.0
    assert sched.queue_budget_s("35b") is None
    # no meio da troca para o S-FN, quem o destino nao serve tambem ganha prazo longo
    sched.switching = "S-FN"
    assert od.wait_s_for("35b") == 900.0             # o S-FN nao serve 35B
    assert od.wait_s_for("flashnext") == 900.0       # `setup` ainda e S-MIX: nao servido
    sched.switching = None
    sched.setup = "S-FN"                             # S-FN no ar
    assert od.wait_s_for("flashnext") is None        # servido: prazo normal
    assert od.wait_s_for("35b") == 900.0


def test_accepts_is_off_outside_the_pair_and_without_config():
    sched, _park, _cfg, _clock = make_sched()
    sched.setup = "S-AG"                            # setup posto a mao, fora do par
    assert sched.on_demand.accepts("flashnext") is False
    assert sched.queue_budget_s("flashnext") is None
    sched2, _p2, _c2, _k2 = make_sched(on_demand=None)
    assert sched2.on_demand is None
    assert sched2.queue_budget_s("flashnext") is None
    assert sched2.snapshot()["on_demand"] is None


def test_app_helper_passes_the_budget_and_keeps_503_for_the_rest():
    sched, _park, _cfg, _clock = make_sched()
    app = App.__new__(App)                          # so o helper: sem aiohttp/estado
    app.scheduler = sched
    assert app._on_demand_wait_s("flashnext") == 900.0
    assert app._on_demand_wait_s("35b") is None
    assert app._on_demand_wait_s("27b") is None
    off = App.__new__(App)
    off.scheduler = sched
    off.scheduler = None
    assert off._on_demand_wait_s("flashnext") is None


async def test_decide_defers_while_the_35b_has_work_in_flight():
    sched, park, _cfg, clock = make_sched()
    park.ready["amd-block-35b"] = True
    lease = await sched.submit("s35a", "35b", 20000, 64)
    assert lease.board == "amd-block-35b"
    req = asyncio.ensure_future(sched.submit("s-fn", "flashnext", 4000, 32, timeout_s=900))
    await asyncio.sleep(0)
    await sched._dispatch_pending()
    # turno de 35B em voo: nao corta o setup atual antes de `defer_max_s`
    assert sched.on_demand.decide() is None
    clock.t += 60
    assert sched.on_demand.decide() is None
    clock.t += 61                                   # passou de defer_max_s (120 s)
    assert sched.on_demand.decide() == ("S-FN", "on-demand")
    # o 35B termina: agora a troca e pedida na hora
    await sched.complete_turn(lease, 20064)
    lease.release()
    assert sched.on_demand.decide() == ("S-FN", "on-demand")
    req.cancel()
    await asyncio.gather(req, return_exceptions=True)


async def test_decide_respects_dwell_and_pin():
    sched, _park, _cfg, clock = make_sched(on_demand={**OD, "dwell_s": 30})
    req = asyncio.ensure_future(sched.submit("s-fn", "flashnext", 4000, 32, timeout_s=900))
    await asyncio.sleep(0)
    await sched._dispatch_pending()
    assert sched.on_demand.decide() is None          # demanda ainda nova (dwell)
    clock.t += 31
    assert sched.on_demand.decide() == ("S-FN", "on-demand")
    sched.unit_router = SimpleNamespace(pinned=True)  # `/pool/setup` manual manda
    assert sched.on_demand.decide() is None
    sched.unit_router.pinned = False
    req.cancel()
    await asyncio.gather(req, return_exceptions=True)


async def test_decide_returns_after_idle_and_on_lost_product_demand():
    sched, park, _cfg, clock = make_sched()
    assert await sched.switch_setup("S-FN", "manual") is True
    clock.t += 1
    sched.on_demand.decide()                         # registra a entrada no S-FN
    assert sched.on_demand.decide() is None          # min_dwell_s (60 s) ainda
    clock.t += 59
    assert sched.on_demand.decide() is None
    clock.t += 1
    assert sched.on_demand.decide() is None          # idle_s (600 s) ainda nao
    clock.t += 600
    assert sched.on_demand.decide() == ("S-MIX", "on-demand-idle")
    # uso do Flash-Next renova a ociosidade
    sched.on_demand.note_use("flashnext")
    clock.t += 300
    assert sched.on_demand.decide() is None
    sched.on_demand.note_use("27b")                  # 27B nao conta: os dois setups servem
    assert sched.on_demand.snapshot()["idle_s"] == 600.0
    # demanda de 35B (produto que o S-FN nao tem) pede a volta na hora
    clock.t += 400
    req = asyncio.ensure_future(sched.submit("s35", "35b", 20000, 64,
                                             timeout_s=sched.queue_budget_s("35b")))
    await asyncio.sleep(0)
    await sched._dispatch_pending()
    assert sched.on_demand.decide() == ("S-MIX", "on-demand-back")
    req.cancel()
    await asyncio.gather(req, return_exceptions=True)


async def test_second_failure_releases_waiters_fast():
    sched, _park, _cfg, clock = make_sched()
    req = asyncio.ensure_future(sched.submit("s-fn", "flashnext", 4000, 32, timeout_s=900))
    await asyncio.sleep(0)
    await sched._dispatch_pending()
    sched.on_demand.note_failure("on-demand")
    assert sched.on_demand._fails == 1
    assert sched.on_demand.decide() == ("S-FN", "on-demand")   # primeira falha: tenta de novo
    sched.on_demand.note_failure("on-demand")
    await sched._dispatch_pending()
    with pytest.raises(Exception) as exc:
        await asyncio.wait_for(req, 2)
    assert "troca automatica falhou" in str(exc.value)
    assert sched.on_demand.snapshot()["last_error"].endswith("troca automatica falhou")


# ---------------------------------------------------------------------------
# 3. simulacao do ciclo completo (scheduler real + duplos de ParkOps/StateTransport)
# ---------------------------------------------------------------------------


async def test_simulacao_smix_sfn_smix_sem_perder_sessao():
    sched, park, _cfg, clock = make_sched()
    park.ready["amd-block-35b"] = True

    # --- estado de entrada: um turno de 27B na 3090 e um de 35B no bloco AMD, no S-MIX
    for sid, product, tokens, board in (("s27", "27b", 16000, "rtx3090-27b"),
                                        ("s35", "35b", 24000, "amd-block-35b")):
        lease = await sched.submit(sid, product, tokens, 32)
        assert lease.board == board
        await sched.complete_turn(lease, tokens + 32)
        lease.release()
    assert ("save_v4", "amd-block-35b", 0, "s35") in park.events   # KV do 35B ja no cofre

    # --- pedido de Flash-Next em S-MIX: nao leva 503, espera a troca na fila global
    req = asyncio.ensure_future(sched.submit(
        "s-fn", "flashnext", 4000, 32, timeout_s=sched.queue_budget_s("flashnext")))
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    queue = [q for q in sched.queue]
    assert queue and queue[0].product == "flashnext"
    assert queue[0].deadline - clock.t == pytest.approx(900.0, abs=1.0)

    # um turno de 27B que chega NA JANELA da troca: a fila nao para (a 3090 fica de pe)
    req27 = asyncio.ensure_future(sched.submit("s27b", "27b", 9000, 32))
    await asyncio.sleep(0)
    await sched._dispatch_pending()

    assert await pump(sched, clock, lambda: sched.setup == "S-FN" and sched.switching is None) is True
    lease27 = await asyncio.wait_for(req27, 5)
    assert lease27.board == "rtx3090-27b"            # 27B servido durante a troca, sem espera
    await sched.complete_turn(lease27, 9032)
    lease27.release()
    lease = await asyncio.wait_for(req, 5)
    assert lease.board == "rx-flashnext"
    assert ("drain", "amd-block-35b") in park.events
    assert ("deactivate", "amd-block-35b") in park.events
    assert ("activate", "rx-flashnext") in park.events
    assert sched.serves_product("flashnext") and not sched.serves_product("35b")
    # 27B intocado (placement mantido nos dois setups) e 35B estacionado no cofre (0 perda)
    assert ("deactivate", "rtx3090-27b") not in park.events
    assert sched.vault.get("s35").board is None
    assert sched.vault.get("s35").v4_snapshot is not None
    await sched.complete_turn(lease, 4032)
    lease.release()

    # --- ociosidade: volta ao S-MIX sozinho, com o KV do 35B restaurado do cofre
    clock.t += 601

    assert await pump(sched, clock, lambda: sched.setup == "S-MIX" and sched.switching is None) is True
    assert sched.last_switch["reason"] == "on-demand-idle"
    assert sched.last_switch["ok"] is True
    assert ("deactivate", "rx-flashnext") in park.events
    assert ("activate", "amd-block-35b") in park.events
    assert sched.vault.get("s35").board == "amd-block-35b"          # sessao de 35B de volta
    assert any(ev[0] == "restore_v4" and ev[3] == "s35" for ev in park.events)
    assert sched.vault.get("s27").board == "rtx3090-27b"            # 27B nunca saiu da 3090
    assert sched.snapshot()["on_demand"]["waiting"] == 0


async def test_simulacao_35b_que_chega_com_o_sfn_no_ar():
    sched, park, _cfg, clock = make_sched()
    sched.unit_router = SimpleNamespace(pinned=False)  # troca manual nao pinada
    assert await sched.switch_setup("S-FN", "manual") is True
    clock.t += 61

    req = asyncio.ensure_future(sched.submit(
        "s35b", "35b", 20000, 64, timeout_s=sched.queue_budget_s("35b")))
    await asyncio.sleep(0)
    await sched._dispatch_pending()
    assert req.done() is False                       # nao e 503: fica na fila esperando a volta
    assert sched.queue_budget_s("35b") == 900.0

    assert await pump(sched, clock, lambda: sched.setup == "S-MIX" and sched.switching is None) is True
    lease = await asyncio.wait_for(req, 5)
    assert lease.board == "amd-block-35b"
    lease.release()


async def test_simulacao_nao_troca_com_config_desligada():
    sched, park, _cfg, clock = make_sched(on_demand=None)
    req = asyncio.ensure_future(sched.submit("s-fn", "flashnext", 4000, 32, timeout_s=2.0))
    await asyncio.sleep(0)
    assert await pump(sched, clock, ticks=5) is False
    assert sched.setup == "S-MIX"                     # comportamento de antes (t2160)
    assert req.done() is True
    with pytest.raises(Exception):
        await req
    assert ("activate", "rx-flashnext") not in park.events


# ---------------------------------------------------------------------------
# 4. app: o pedido do par chega na fila com o prazo da troca (nao leva 503)
# ---------------------------------------------------------------------------


async def _none(*a, **kw):
    return None


class _Req:
    """Request minimo do aiohttp para `_chat_scheduled` (headers + `get`)."""

    def __init__(self, headers: dict | None = None) -> None:
        self.headers = headers or {}

    def get(self, key, default=None):
        return default


def _app_for_chat(sched, product_fn):
    app = App.__new__(App)
    app.scheduler = sched
    app.units = SimpleNamespace(product_of=product_fn)
    app.sessions = SimpleNamespace(sid=lambda info: "sid-app")
    app.testjobs = None
    app.swap35 = SimpleNamespace(active=False, wait_free=None, attempt=_none)
    app.kv_privacy = SimpleNamespace(session=lambda sid: False)
    # handoff/contention/swap35 ficam no caminho antes do submit: devolvem None (= nao atendeu)
    app.contention = SimpleNamespace(attempt=_none)
    app.cold_handoff = SimpleNamespace(attempt=_none)

    async def probe(info, body):
        return None

    app._probe = probe
    return app


def _info(model: str):
    return SimpleNamespace(model=model, est_prompt_tokens=4000, max_tokens=32, chain=[],
                           no_kv_persist=False)


async def test_app_queues_flashnext_with_the_switch_budget():
    sched, _park, _cfg, _clock = make_sched()
    app = _app_for_chat(sched, lambda model: "flashnext")
    calls: dict = {}

    async def fake_submit(*a, **kw):
        calls["args"], calls["kw"] = a, kw
        raise RuntimeError("pare aqui")          # nao interessa o resto do caminho

    sched.submit = fake_submit
    with pytest.raises(RuntimeError, match="pare aqui"):
        await app._chat_scheduled(_Req(), b"{}", {}, _info("qwen3.8-flashnext"))
    assert calls["args"][1] == "flashnext"
    assert calls["kw"]["timeout_s"] == 900.0     # prazo da troca, nao os 240 s do interativo
    assert sched.queue_budget_s("flashnext") == 900.0


async def test_app_still_answers_503_for_product_outside_the_pair():
    sched, _park, _cfg, _clock = make_sched()
    app = _app_for_chat(sched, lambda model: "vision")

    async def never(*a, **kw):                    # nao pode chegar no submit
        raise AssertionError("produto fora do par nao entra na fila")

    sched.submit = never
    resp = await app._chat_scheduled(_Req(), b"{}", {}, _info("vision"))
    assert resp.status == 503
    assert resp.headers.get("Retry-After") == "30"
