"""MIGRACAO-KV em HTTP real: App + GlobalScheduler + FakeEngine (save/restore de slot por
arquivo, `/props` com contrato v4), inclusive restore que falha no meio da migracao.

A placa de afinidade (3090) e' saturada segurando os dois slots dela por leases do proprio
scheduler; o turno seguinte da sessao vai pela rota HTTP de verdade e a decisao sai no
registro final do request-log (`migration_econ`).
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from bench import PROFILE_3090_27B, PROFILE_MI50_27B, make_rig
from pool_proxy.obs import request_log
from pool_proxy.scheduler import BoardHealthSample, ThermalState

SRC, DST = "backend-au", "backend-a"
SID = "sess-migra-1"


def _settings(econ: dict) -> dict:
    return {"units": {
        "enabled": True, "default_mode": "S-AG",
        "units": {"u-3090": {"arch": "cuda", "vram_gib": 23.5},
                  "u-rx": {"arch": "hip", "vram_gib": 19.2, "thermal_gate": True},
                  "u-backend-e": {"arch": "hip", "vram_gib": 15.4}},
        "products": {"27b": {"ctx_min": 131072, "prefer": ["u-3090", "u-rx", "u-backend-e"]}},
        "modes": {"S-AG": {"block": True, "placements": [
            {"product": "27b", "backend": SRC, "units": ["u-3090"], "ctx": 131072},
            {"product": "27b", "backend": DST, "units": ["u-rx", "u-backend-e"], "ctx": 131072}]}},
        "handoff": {"enabled": True, "min_tokens": 8192},
        "scheduler": {"enabled": True, "checkpoint_on_turn": True,
                      "migration_saturation_wait_s": 0.0,
                      "migration_econ": {"mode": econ.pop("mode"),
                                         "pairs": [f"{SRC}->{DST}", f"{DST}->{SRC}"],
                                         "min_samples": 1, "wait_max_s": 0.0, **econ}},
        "eval_interval_s": 3600.0}}


async def _rig(tmp_path, econ: dict):
    gguf = tmp_path / "m.gguf"
    gguf.write_bytes(b"gguf-bytes-migra")
    same = {"np": 2, "models": ["local/pool", "qwen3.8-27b"], "gguf": "/models/m.gguf",
            "handoff_model_path": "/models/m.gguf", "handoff_gguf_path": str(gguf)}
    rig = await make_rig(tmp_path, [
        {"name": SRC, "profile": PROFILE_3090_27B, **same},
        {"name": DST, "profile": PROFILE_MI50_27B, **same},
    ], settings=_settings(dict(econ)), models=["local/pool", "qwen3.8-27b"])
    for eng in rig.engines.values():
        eng.state_layout = "ss-aaaaaaaaaaaaaaaa"     # mesmo state_contract nas duas pontas
    rig.app.scheduler.update_board_health(DST, BoardHealthSample(
        http_ok=True, engine_on_gpu=True,
        thermal=ThermalState(required=True, power_cap_w=238.0, sclk_mhz=2075,
                             sclk_level="2", perf_level="manual")))
    seen: list[dict] = []
    prev = request_log._response_observer

    def obs(rec):
        seen.append(rec)
        if prev is not None:
            prev(rec)
    request_log.set_response_observer(obs)
    return rig, seen


def _seed(sched, *, dst_tps: float, mig_s_per_tok: float):
    # medidas pela MESMA API do runtime (registro final / `_record_migration`)
    sched.econ.observe_record({"backend": DST, "timings": {"prompt_n": 100000,
                                                           "prompt_ms": 100000 / dst_tps * 1000}})
    sched.econ.observe_migration(SimpleNamespace(
        outcome="warm_v4", plan=SimpleNamespace(source_board=SRC, target_board=DST),
        tokens_migrated=100000, save_s=mig_s_per_tok * 50000, transfer_s=0.0,
        restore_s=mig_s_per_tok * 50000))


async def _turns_then_saturate(rig):
    msg1 = [{"role": "user", "content": "prefixo " * 60}]
    s1, h1, _ = await rig.request("/v1/chat/completions",
                                  {"model": "qwen3.8-27b", "messages": msg1, "max_tokens": 16},
                                  headers={"x-session-id": SID})
    assert s1 == 200 and h1["X-Pool-Backend"] == SRC
    sched = rig.app.scheduler
    await sched._facts_for(SRC)
    await sched._facts_for(DST)
    held = [await sched.submit(f"other-{i}", "27b", 512, 16) for i in range(2)]
    assert all(h.board == SRC for h in held) and sched.boards[SRC].slots_free == 0
    msg2 = msg1 + [{"role": "assistant", "content": "ok"}, {"role": "user", "content": "passo 2"}]
    return msg2, held


async def _turn2(rig, msg2):
    return await rig.request("/v1/chat/completions",
                             {"model": "qwen3.8-27b", "messages": msg2, "max_tokens": 16},
                             headers={"x-session-id": SID})


def _econ_records(seen):
    return [r["migration_econ"] for r in seen if isinstance(r.get("migration_econ"), dict)]


async def test_http_on_migrates_warm_and_logs_decision(tmp_path):
    rig, seen = await _rig(tmp_path, {"mode": "on"})
    try:
        msg2, held = await _turns_then_saturate(rig)
        _seed(rig.app.scheduler, dst_tps=1.0, mig_s_per_tok=1e-6)
        s2, h2, _ = await _turn2(rig, msg2)
        assert s2 == 200 and h2["X-Pool-Backend"] == DST
        assert h2["X-Pool-Reason"] == "scheduler_migrated"
        (d,) = _econ_records(seen)
        assert d["mode"] == "on" and d["applied"] == "migrate" and d["outcome"] == "warm_v4"
        assert rig.app.scheduler.econ.inflight == 0
        for h in held:
            h.release()
    finally:
        await rig.stop()


async def test_http_on_recompute_skips_save_restore(tmp_path):
    rig, seen = await _rig(tmp_path, {"mode": "on"})
    try:
        msg2, held = await _turns_then_saturate(rig)
        _seed(rig.app.scheduler, dst_tps=1e9, mig_s_per_tok=1.0)
        saves = len(rig.engines[SRC].saves)
        s2, h2, _ = await _turn2(rig, msg2)
        assert s2 == 200 and h2["X-Pool-Backend"] == DST
        (d,) = _econ_records(seen)
        assert d["applied"] == "recompute" and d["outcome"] == "cold_fallback"
        assert len(rig.engines[SRC].saves) == saves, "recompute nao salva KV"
        for h in held:
            h.release()
    finally:
        await rig.stop()


async def test_http_restore_failure_mid_migration_recomputes_and_serves(tmp_path):
    rig, seen = await _rig(tmp_path, {"mode": "on"})
    try:
        msg2, held = await _turns_then_saturate(rig)
        _seed(rig.app.scheduler, dst_tps=1.0, mig_s_per_tok=1e-6)
        rig.engines[DST].fail = "restore"
        n_mig = rig.app.scheduler.econ.mig_s_per_tok[f"{SRC}->{DST}"].n
        saves = len(rig.engines[SRC].saves)
        s2, h2, _ = await _turn2(rig, msg2)
        assert s2 == 200 and h2["X-Pool-Backend"] == DST, "falha no restore vira recompute, nao erro"
        (d,) = _econ_records(seen)
        assert d["applied"] == "migrate" and d["outcome"] == "cold_fallback"
        res = rig.app.scheduler.migration_history[-1]
        # o snapshot v4 da origem existia (checkpoint do turno); o restore no destino falhou
        assert res.outcome.value == "cold_fallback" and "restore" in res.error
        assert res.plan.mode == "warm_v4", "a migracao quente comecou e caiu no meio"
        assert rig.app.scheduler.econ.inflight == 0
        assert rig.app.scheduler.econ.mig_s_per_tok[f"{SRC}->{DST}"].n == n_mig
        for h in held:
            h.release()
    finally:
        await rig.stop()


async def test_http_shadow_only_logs(tmp_path):
    rig, seen = await _rig(tmp_path, {"mode": "shadow"})
    try:
        msg2, held = await _turns_then_saturate(rig)
        _seed(rig.app.scheduler, dst_tps=1e9, mig_s_per_tok=1.0)
        s2, h2, _ = await _turn2(rig, msg2)
        assert s2 == 200 and h2["X-Pool-Backend"] == DST
        assert h2["X-Pool-Reason"] == "scheduler_migrated"
        (d,) = _econ_records(seen)
        assert d["mode"] == "shadow" and d["action"] == "recompute" and "applied" not in d
        assert d["outcome"] == "warm_v4", "o despacho seguiu o legado (migracao quente)"
        for h in held:
            h.release()
    finally:
        await rig.stop()


async def test_http_off_has_no_field(tmp_path):
    rig, seen = await _rig(tmp_path, {"mode": "off"})
    try:
        msg2, held = await _turns_then_saturate(rig)
        s2, h2, _ = await _turn2(rig, msg2)
        assert s2 == 200 and h2["X-Pool-Backend"] == DST
        assert _econ_records(seen) == []
        for h in held:
            h.release()
    finally:
        await rig.stop()


async def test_http_divergent_state_contract_never_migrates(tmp_path):
    rig, seen = await _rig(tmp_path, {"mode": "on"})
    try:
        rig.engines[DST].state_layout = "ss-bbbbbbbbbbbbbbbb"
        msg2, held = await _turns_then_saturate(rig)
        _seed(rig.app.scheduler, dst_tps=1.0, mig_s_per_tok=1e-6)
        saves = len(rig.engines[SRC].saves)
        s2, h2, _ = await _turn2(rig, msg2)
        assert s2 == 200 and h2["X-Pool-Backend"] == DST
        (d,) = _econ_records(seen)
        assert d["applied"] == "recompute" and d["reason"] == "state_contract_mismatch"
        assert len(rig.engines[SRC].saves) == saves
        for h in held:
            h.release()
    finally:
        await rig.stop()
