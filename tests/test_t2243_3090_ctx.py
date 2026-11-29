"""Contrato por sessao da 3090; CPU only, sem iniciar engines."""
from pathlib import Path
from types import SimpleNamespace

import pytest

from pool_proxy import config
from pool_proxy.scheduler import BoardState, BoardStatus, GlobalScheduler

ROOT = Path(__file__).resolve().parents[3]
DEPLOY = ROOT / "containers/pool-proxy/deploy"
CONFIGS = ["config-r1-candidate.yaml", "config-units-hip35b.yaml",
           "setups/s-mix.yaml", "setups/s-ag.yaml", "setups/s-ag-mhip.yaml",
           "setups/s-fn.yaml", "setups/s-35n.yaml"]


def engine_slot():
    env = dict(line.split("=", 1) for line in
               (ROOT / "scripts/nvidia-ik-35b.env.example").read_text().splitlines()
               if line and not line.startswith("#"))
    total, np = int(env["NVIDIA_IK_CTX_SIZE"]), int(env["NVIDIA_IK_PARALLEL"])
    assert total == 524288 and np == 2
    assert "--no-kv-unified" in env["NVIDIA_IK_EXTRA_ARGS"]
    # t2269/F6 t2265: 524288/2 = 262144/slot, ja multiplo do pad 256 da FA (sem rounding).
    return ((total // np + 255) // 256) * 256


@pytest.mark.parametrize("relative", CONFIGS)
def test_3090_slot_contract_and_amd_capacity(relative):
    cfg = config.load(str(DEPLOY / relative))
    slot = engine_slot()
    assert slot == 262144
    backends = {b.name: b for b in cfg.backends}
    amd = backends["amd-block-35b"]
    assert amd.ctx_max == 262144  # nao reduzir a capacidade AMD
    has_3090 = "rtx3090-35b" in backends
    assert has_3090 == (relative != "config-units-hip35b.yaml")
    assert cfg.settings.units.products["35b"].ctx_min == (slot if has_3090 else 262144)
    placements = [p for mode in cfg.settings.units.modes.values() for p in mode.placements]
    assert all(p.ctx == 262144 for p in placements if p.backend == "amd-block-35b")
    gpu = [p for p in placements if p.backend == "rtx3090-35b"]
    if has_3090:
        assert backends["rtx3090-35b"].ctx_max == slot
        assert backends["rtx3090-35b"].np == 2
        assert gpu and all(p.ctx == slot for p in gpu)
    else:
        assert not gpu


@pytest.mark.parametrize("prompt,output,accepted", [
    (262143, 1, True), (262144, 1, False), (262144, 0, True),
    (300000, 32, False), (524288, 32, False),
])
def test_admission_respects_prompt_plus_output(prompt, output, accepted):
    board = BoardState(backend="rtx3090-35b", units=("u-3090",), arch="cuda",
                       setup="S-35N", product="35b", model="qwen3.6-35b-iq3s",
                       slots_total=2, ctx_max=engine_slot())
    assert board.status == BoardStatus.AVAILABLE
    scheduler = SimpleNamespace(_admission_ok=lambda board: True)
    assert GlobalScheduler.board_accepts(scheduler, board, "35b", prompt, output) is accepted
