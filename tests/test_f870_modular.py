"""F-870: planner por placas modulares (`pool_proxy/modular.py`) — CPU, sem I/O."""
from __future__ import annotations

import asyncio
import copy
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from pool_proxy import config as cfgmod
from pool_proxy import modular as M

DEPLOY = Path(__file__).resolve().parents[1] / "deploy"
COMBINED = DEPLOY / "config-t2318-combined.yaml"


@pytest.fixture(scope="module")
def live_cfg():
    # Testes da fase compat (F-870): fixam modular_slots=False; o atuador por slot
    # (produção desde 12/12) é coberto por test_f936_* / test_t3015_* / test_t3017_*.
    cfg = cfgmod.load(str(COMBINED))
    cfg.settings.units.scheduler.modular_slots = False
    return cfg


@pytest.fixture(scope="module")
def mcfg(live_cfg):
    units = copy.deepcopy(live_cfg.settings.units)
    # O bloco `units.modular` e' o da VIVA (t2991): `exclude_named` + o override `gguf` do 35B
    # (os dois backends servem o mesmo IQ3_S 3.06, t2172 -> migracao quente).
    units.modular = copy.deepcopy(live_cfg.settings.units.modular)
    return M.build_cfg(units)


def st(setup, mcfg, **kw):
    return M.ParkState(assign=M.combo_of(mcfg, setup), **kw)


# ---------------------------------------------------------------- traducao / compat

def test_live_config_is_active_and_valid(live_cfg):
    units = live_cfg.settings.units
    assert units.scheduler.modular == "active"
    assert (units.scheduler.policy, units.traffic.mode) == ("traffic", "shadow")
    assert not units.on_demand.enabled and not units.load_switch.enabled
    assert units.modular["exclude_named"] == ["S-INK-3", "S-COMFY-3090"]  # t3003
    assert units.modular["presets"]["rtx3090-35b"]["gguf"] == "qwen3.6-35b-iq3s"
    assert units.modular["presets"]["amd-block-35b"]["gguf"] == "qwen3.6-35b-iq3s"
    m = M.build_cfg(units)
    assert m.mode == "active"
    assert "S-INK-3" not in m.named and "M-sep" not in m.named and "S-COMFY-3090" not in m.named
    # o 35B migra QUENTE entre a 3090 e o par (mesma chave de migracao)
    assert m.presets["rtx3090-35b"].gguf == m.presets["amd-block-35b"].gguf


def test_translation_slots_and_presets(mcfg):
    assert mcfg.named["S-MIX"] == {"3090": "rtx3090-27b", "par": "amd-block-35b"}
    assert mcfg.named["S-Q4"] == {"3090": "rtx3090-q4", "par": "amd-block-q4"}
    assert mcfg.named["S-INK-AMD"]["rx"] == "rx-inkling"
    assert "M-sep" not in mcfg.named
    assert mcfg.presets["rtx3090-27b"].systemd_unit == "nvidia-ik"
    assert mcfg.presets["amd-block-35b"].systemd_unit == "u-hip-35b"
    assert mcfg.presets["mi50-27b-low"].declared_only
    by_slot = {}
    for p in mcfg.presets.values():
        by_slot.setdefault(p.slot, set()).add(p.product)
    assert {"27b", "35b", "qwen4", "inkling"} <= by_slot["3090"]
    assert by_slot["par"] == {"35b", "qwen4"}
    assert {"27b", "inkling"} <= by_slot["rx"]


def test_named_for_roundtrip(mcfg):
    for name, combo in mcfg.named.items():
        assert M.named_for(mcfg, combo) in mcfg.named
        assert mcfg.named[M.named_for(mcfg, combo)] == combo


def test_unknown_key_rejected(live_cfg):
    units = copy.deepcopy(live_cfg.settings.units)
    units.modular = {"bogus": 1}
    with pytest.raises(ValueError):
        M.build_cfg(units)
    units.modular = {"presets": {"x": {"slot": "nope", "product": "27b"}}}
    with pytest.raises(ValueError):
        M.build_cfg(units)


def test_validate_rejects_bad_flag(tmp_path):
    raw = yaml.safe_load(COMBINED.read_text(encoding="utf-8"))
    raw["settings"]["units"]["scheduler"]["modular"] = "maybe"
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError):
        cfgmod.load(str(p))


@pytest.mark.parametrize("owner,key,value", [
    ("on_demand", "enabled", True),
    ("load_switch", "enabled", True),
    ("traffic", "mode", "active"),
])
def test_validate_active_requires_single_owner(owner, key, value):
    raw = yaml.safe_load(COMBINED.read_text(encoding="utf-8"))
    raw["settings"]["units"][owner][key] = value
    with pytest.raises(ValueError, match="dono unico"):
        cfgmod.from_dict(raw)


def test_full_rollback_reenables_legacy_owners():
    from f870_rollback import legacy_config

    units = legacy_config(COMBINED).settings.units
    assert units.scheduler.modular == "shadow"
    assert units.on_demand.enabled and any(p.enabled for p in units.on_demand.profiles)
    assert units.load_switch.enabled and units.load_switch.mode == "shadow"
    assert units.traffic.mode == "shadow"


def test_validate_shadow_ok(tmp_path):
    raw = yaml.safe_load(COMBINED.read_text(encoding="utf-8"))
    raw["settings"]["units"]["scheduler"]["modular"] = "shadow"
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(raw), encoding="utf-8")
    assert cfgmod.load(str(p)).settings.units.scheduler.modular == "shadow"


# ---------------------------------------------------------------- exclusoes

def test_candidates_never_overlap_physical_units(mcfg):
    for c in M._candidates(mcfg, {}, set()):
        used = []
        for s in c:
            used += list(mcfg.phys(s))
        assert len(used) == len(set(used))
        assert "mi50-27b-low" not in c.values()
        if "par" in c:
            assert "rx" not in c and "mi50" not in c


def test_explicit_exclusion(live_cfg):
    units = copy.deepcopy(live_cfg.settings.units)
    units.modular = {"exclusions": [["rtx3090-inkling", "rx-27b"]]}
    cfg = M.build_cfg(units)
    for c in M._candidates(cfg, {}, set()):
        assert not {"rtx3090-inkling", "rx-27b"} <= set(c.values())


# ---------------------------------------------------------------- planner

def test_no_demand_keeps_current(mcfg):
    pl = M.plan(mcfg, st("S-MIX", mcfg), 1000.0)
    assert not pl.switch and pl.reason == "keep"


def test_served_demand_keeps_current(mcfg):
    s = st("S-MIX", mcfg, demand={"27b": M.ProductDemand(queued=2), "35b": M.ProductDemand(queued=1)})
    assert not M.plan(mcfg, s, 1000.0).switch


def test_unserved_product_gets_a_board(mcfg):
    s = st("S-MIX", mcfg, demand={"qwen4": M.ProductDemand(queued=3, waiting_s=60)})
    pl = M.plan(mcfg, s, 1000.0)
    assert pl.switch
    assert "qwen4" in {mcfg.presets[p].product for p in pl.target.values()}


def test_fence_freezes_board(mcfg):
    # 3090 cercada: o qwen4 so' pode ir para o par; a 3090 fica intacta
    s = st("S-MIX", mcfg, fenced={"u-3090"},
           demand={"qwen4": M.ProductDemand(queued=3, waiting_s=60)})
    pl = M.plan(mcfg, s, 1000.0)
    assert pl.target.get("3090") == "rtx3090-27b"
    assert all(c[0] != "3090" for c in pl.changes)


def test_all_fenced_no_switch(mcfg):
    s = st("S-MIX", mcfg, fenced={"u-3090", "u-rx", "u-mi50"},
           demand={"qwen4": M.ProductDemand(queued=9, waiting_s=900)})
    assert not M.plan(mcfg, s, 1000.0).switch


def test_hysteresis_holds_and_prefetches(mcfg):
    s = st("S-MIX", mcfg, last_switch_end={"u-3090": 990.0, "u-rx": 990.0, "u-mi50": 990.0},
           demand={"qwen4": M.ProductDemand(queued=3, waiting_s=60)})
    pl = M.plan(mcfg, s, 1000.0)
    assert not pl.switch and pl.reason == "held"
    assert pl.prefetch and any(h.startswith("u-") for h in pl.held)
    # passado o piso, troca
    pl2 = M.plan(mcfg, s, 990.0 + 301)
    assert pl2.switch


def test_entry_interval_on_empty_board(live_cfg):
    units = copy.deepcopy(live_cfg.settings.units)
    units.modular = {"slots": {"rx": {"entry_min_switch_interval_s": 30},
                               "mi50": {"entry_min_switch_interval_s": 30},
                               "par": {"entry_min_switch_interval_s": 30}}}
    cfg = M.build_cfg(units)
    s = M.ParkState(assign={"3090": "rtx3090-27b"}, last_switch_end={"u-rx": 950.0, "u-mi50": 950.0},
                    demand={"inkling": M.ProductDemand(queued=2)})
    assert M.plan(cfg, s, 1000.0).switch          # 50 s > piso de entrada (30 s)
    s.assign["par"] = "amd-block-35b"
    s.last_switch_end["u-3090"] = 950.0
    assert not M.plan(cfg, s, 1000.0).switch      # ocupada: piso cheio (300 s)


def test_starvation_aging(mcfg):
    # inkling compete com 27b ativo; espera longa vence o custo da troca
    dem = {"27b": M.ProductDemand(queued=1), "35b": M.ProductDemand(queued=1)}
    s0 = st("S-MIX", mcfg, demand={**dem, "inkling": M.ProductDemand(queued=1, waiting_s=0)})
    s1 = st("S-MIX", mcfg, demand={**dem, "inkling": M.ProductDemand(queued=1, waiting_s=3000)})
    p0, p1 = M.plan(mcfg, s0, 1e4), M.plan(mcfg, s1, 1e4)
    assert p1.switch
    assert p1.score - p1.current_score >= p0.score - p0.current_score


def test_ctx_need_routes_to_big_ctx(mcfg):
    s = st("S-MIX", mcfg, demand={"inkling": M.ProductDemand(queued=1, ctx_need=100000)})
    pl = M.plan(mcfg, s, 1e4)
    assert pl.switch
    ink = [p for p in pl.target.values() if mcfg.presets[p].product == "inkling"]
    assert ink and all(mcfg.presets[p].ctx >= 100000 for p in ink)


def test_idle_protect(mcfg):
    # 35B usado ha' 10 s: trafego (rate) de qwen4 sem fila NAO derruba o par
    s = st("S-MIX", mcfg, demand={"35b": M.ProductDemand(idle_s=10),
                                  "qwen4": M.ProductDemand(rate=5)})
    pl = M.plan(mcfg, s, 1e4)
    assert "amd-block-35b" in pl.target.values()


def test_warm_migration_when_same_gguf(mcfg):
    # 35B com sessoes vivas no par; qwen4 pede o par -> 35B migra quente para a 3090
    s = st("S-MIX", mcfg, live={"amd-block-35b": 2},
           demand={"qwen4": M.ProductDemand(queued=4, waiting_s=600, ctx_need=200000),
                   "35b": M.ProductDemand(live_sessions=2)})
    pl = M.plan(mcfg, s, 1e4)
    if "amd-block-35b" not in pl.target.values():
        assert pl.migrations
        prod, frm, to, warm = pl.migrations[0]
        assert prod == "35b" and frm == "amd-block-35b"
        assert warm == (to == "rtx3090-35b")


def test_named_compat(mcfg):
    s = st("S-MIX", mcfg, demand={"qwen4": M.ProductDemand(queued=8, waiting_s=900, ctx_need=200000)})
    pl = M.plan(mcfg, s, 1e4)
    assert pl.switch
    assert pl.named is None or mcfg.named[pl.named] == pl.target


def test_switching_freezes(mcfg):
    s = st("S-MIX", mcfg, switching=True, demand={"qwen4": M.ProductDemand(queued=3)})
    assert not M.plan(mcfg, s, 1e4).switch


def test_media_preset_interface(live_cfg):
    units = copy.deepcopy(live_cfg.settings.units)
    units.modular = {"presets": {"tts-kokoro-3090": {
        "slot": "3090", "product": "tts", "kind": "media", "backend": "estudio-voz",
        "stages": ["kokoro"], "vram_gib": 1.0, "switch_in_s": 8, "coexist": ["rtx3090-27b"]}}}
    cfg = M.build_cfg(units)
    assert cfg.presets["tts-kokoro-3090"].kind == "media"
    s = M.ParkState(assign={"par": "amd-block-35b"}, demand={"tts": M.ProductDemand(queued=1)})
    pl = M.plan(cfg, s, 1e4)
    assert pl.target.get("3090") == "tts-kokoro-3090"


# ---------------------------------------------------------------- sombra / ativo

class _GW:
    def __init__(self, fenced=()):
        self.f = set(fenced)

    def blocked(self, units):
        return any(u in self.f for u in units)


def _sched(setup, queue=()):
    calls = []

    async def run(target, reason, origin=""):
        calls.append((target, reason, origin))
        return True
    sch = SimpleNamespace(setup=setup, gpu_windows=_GW(), queue=list(queue), traffic=None,
                          switching=False, _run_setup_switch=run)
    return sch, calls


def _q(product, t=0.0):
    return SimpleNamespace(product=product, enqueued_at=t, prompt_tokens=100, max_tokens=100,
                           dispatched=False, cancelled=False)


def test_shadow_never_switches(mcfg):
    cfg = copy.deepcopy(mcfg)
    cfg.mode = "shadow"
    sch, calls = _sched("S-MIX", [_q("qwen4")] * 3)
    sh = M.ModularShadow(cfg, sch, clock=lambda: 1e4)
    pl = asyncio.run(sh.tick())
    assert pl.switch and not calls and sh.divergences == 1
    assert sh.snapshot()["last"]["reason"] == "demand"


def test_sombra_nao_derruba_o_ciclo_do_dono(mcfg):
    """t2991: uma excecao no planner fica DENTRO do tick (loga e devolve None).

    O `tick()` e' chamado no mesmo `try` do laco que decide a troca (`on_demand`/
    `load_switch`) e ANTES dele: sem esta guarda, estado inesperado de fila/placa (
    aqui simulado) pularia a decisao do dono e, se fosse sistemico, para sempre.
    """
    cfg = copy.deepcopy(mcfg)
    cfg.mode = "shadow"

    class Quebrada(SimpleNamespace):
        @property
        def queue(self):
            raise RuntimeError("fila ilegivel")

    sch = Quebrada(setup="S-MIX", gpu_windows=_GW(), traffic=None, switching=False)
    sh = M.ModularShadow(cfg, sch, clock=lambda: 1e4)
    assert asyncio.run(sh.tick()) is None          # nao levanta: a sombra e' observacao
    assert sh.last is None and sh.divergences == 0


def test_shadow_counts_agreement(mcfg):
    cfg = copy.deepcopy(mcfg)
    cfg.mode = "shadow"
    t = [1e4]
    sch, _ = _sched("S-MIX", [_q("qwen4")] * 3)
    sh = M.ModularShadow(cfg, sch, clock=lambda: t[0])
    pl = asyncio.run(sh.tick())
    sch.setup = pl.named or "S-Q4"
    sch.queue = []
    t[0] += 10
    asyncio.run(sh.tick())
    assert sh.agree + sh.diverge == 1


@pytest.mark.parametrize("pinned", [False, True])
def test_active_applies_named_setup_unless_pinned(mcfg, pinned):
    # A demanda de Qwen4 usa capacidade das duas placas do setup nomeado S-Q4.
    sch, calls = _sched("S-MIX", [_q("qwen4")] * 10)
    sch.unit_router = SimpleNamespace(pinned=pinned)
    sh = M.ModularShadow(mcfg, sch, clock=lambda: 1e4)
    pl = asyncio.run(sh.tick())
    assert pl.switch and pl.named == "S-Q4"
    if pinned:
        assert not calls and pl.held == ["pinned"] and sh.applied == 0
    else:
        assert calls == [("S-Q4", "modular:demand", "modular")]
        assert sh.applied == 1


def test_active_holds_unnamed_target(mcfg):
    cfg = copy.deepcopy(mcfg)
    unnamed = cfg.named.pop("S-Q4")
    sch, calls = _sched("S-MIX", [_q("qwen4")] * 10)
    sh = M.ModularShadow(cfg, sch, clock=lambda: 1e4)
    pl = asyncio.run(sh.tick())
    assert pl.switch and pl.target == unnamed and pl.named is None
    assert not calls and pl.held == ["sem_combinacao_nomeada"]
    assert sh.held_unnamed == 1 and sh.applied == 0


@pytest.mark.parametrize("mode,window,legacy_calls,modular_calls", [
    ("active", False, [], [("S-Q4", "modular:demand", "modular")]),
    ("shadow", False, [("S-INK-3", "demand")], []),
    ("active", True, [], []),
])
async def test_worker_respects_active_ownership_and_window(
        mcfg, mode, window, legacy_calls, modular_calls):
    from unittest.mock import AsyncMock, Mock

    from pool_proxy.scheduler import GlobalScheduler

    cfg = copy.deepcopy(mcfg)
    cfg.mode = mode
    sch, calls = _sched("S-MIX", [_q("qwen4")] * 10)
    sch.modular = M.ModularShadow(cfg, sch, clock=lambda: 1e4)
    sch.unit_router = SimpleNamespace(enabled=True, pinned=False,
                                      decide_mode=Mock(return_value="S-INK-3"))
    sch.gpu_windows.enabled = True
    sch.gpu_windows.active = window
    sch.gpu_windows.return_setup = None
    sch.gpu_windows.tick = AsyncMock()
    sch._waiters = set()
    sch.declared_pending = sch.on_demand = sch.load_switch = None
    sch.traffic_owns = False
    sch.switch_setup = AsyncMock()
    sch._dispatch_pending = AsyncMock(side_effect=asyncio.CancelledError)
    with pytest.raises(asyncio.CancelledError):
        await GlobalScheduler._worker(sch)
    sch._dispatch_pending.assert_awaited_once()
    assert [call.args for call in sch.switch_setup.await_args_list] == legacy_calls
    assert calls == modular_calls
    assert not sch._waiters


async def test_active_switch_rechecks_manual_pin_under_lock():
    from test_t2160_setups import make_sched

    sch, park, _ = make_sched()
    sch.setup = "S-35N"
    sch.unit_router = SimpleNamespace(pinned=False)
    async with sch._switch_lock:
        pending = asyncio.create_task(sch._run_setup_switch(
            sch.units_cfg.default_mode, "modular:demand", origin="modular"))
        await asyncio.sleep(0)
        assert not pending.done()
        sch.unit_router.pinned = True
    assert not await pending
    assert sch.last_switch["refused"]["reason"] == "pinned"
    assert sch.setup == "S-35N" and sch.switching is None
    assert sch.declared_pending is None
    assert not park.events


def test_off_does_not_instantiate(live_cfg):
    # compat: com a flag em `off` o scheduler NAO cria o planner (nem valida o bloco).
    # A config do deploy roda em active; off continua desativando todo o planner.
    from pool_proxy.scheduler import _modular_attach  # noqa: F401

    units = copy.deepcopy(live_cfg.settings.units)
    units.scheduler.modular = "off"
    units.modular = {}
    assert _modular_attach(units, object(), None) is None
    # e o modo da viva (active) INSTANCIA — o contrario do caso acima.
    assert _modular_attach(live_cfg.settings.units, object(), None) is not None
