"""F-792: limite quente por produto, separado da capacidade de contexto."""
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from pool_proxy import config
from pool_proxy.scheduler import ProductContract, check_v4_compatibility
from pool_proxy.units import HandoffRejected
from test_t2098_units import handoff_park, park, router  # noqa: F401
from test_t2415_state_versions import contract, facts27, hcfg

CONFIG = Path(__file__).resolve().parents[1] / 'deploy/config-t2318-combined.yaml'


def test_s_q4_geometry_and_handoff_contract():
    cfg = config.load(str(CONFIG))
    units = cfg.settings.units
    assert units.products['qwen4'].ctx_min == 262144
    assert list(units.products['qwen4'].ctx_presets) == [262144]
    placements = [p for p in units.modes['S-Q4'].placements if p.product == 'qwen4']
    assert {p.backend: p.ctx for p in placements} == {'rtx3090-q4': 262144, 'amd-block-q4': 262144}
    assert next(b.ctx_max for b in cfg.backends if b.name == 'rtx3090-q4') == 262144
    assert units.handoff.per_product['qwen4'].handoff_max_tokens == 250000
    assert units.handoff.per_product['35b'].handoff_max_tokens == 0


@pytest.mark.parametrize('bad', [-1, 8191, True, '250000', 250000.5])
def test_invalid_cap_rejected(bad):
    data = yaml.safe_load(CONFIG.read_text(encoding='utf-8'))
    data['settings']['units']['handoff']['per_product']['qwen4']['handoff_max_tokens'] = bad
    with pytest.raises(ValueError, match='handoff_max_tokens'):
        config.from_dict(data)


def test_scheduler_warm_limit_is_inclusive_and_preserves_ctx_check():
    pc = ProductContract(product='qwen4', handoff_max_tokens=250000)
    facts = replace(facts27(4), ctx_slot=262144)
    assert check_v4_compatibility(pc, facts, facts, 250000).compatible
    assert check_v4_compatibility(pc, facts, facts, 250001).reason == 'handoff_max_tokens:250001>250000'
    assert check_v4_compatibility(pc, facts, replace(facts, ctx_slot=249999), 250000).reason.startswith('ctx_insufficient:')
    assert check_v4_compatibility(replace(pc, handoff_max_tokens=0), facts, facts, 250001).compatible


@pytest.mark.asyncio
async def test_unit_router_caps_handoff_before_checking_endpoints(park):
    handoff_park(park, contract=contract(4))
    r = await router(park, hcfg(per_product={'27b': {'handoff_max_tokens': 9000}}))
    assert (await r.plan_handoff('27b', 9000)).contract['state_version'] == 4
    with pytest.raises(HandoffRejected, match='handoff_max_tokens:9001>9000'):
        await r.plan_handoff('27b', 9001)
