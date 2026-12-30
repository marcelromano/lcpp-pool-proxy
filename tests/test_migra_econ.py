"""MIGRACAO-KV: decisao migrar x recomputar x esperar (`scheduler/migrate_econ.py`).

As medidas entram pela MESMA API que o runtime usa (`observe_record` = registro final do
request-log; `observe_migration` = `_record_migration`), nunca por constante.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from pool_proxy.obs import request_log
from pool_proxy.scheduler import MigrationOutcome
from pool_proxy.scheduler.migrate_econ import MigrationEcon, parse_econ

from test_r0_scheduler import make_sched, set_v4_facts

SRC, DST = "backend-au", "backend-a"
PAIRS = [f"{SRC}->{DST}", f"{DST}->{SRC}"]


def _seed(sched, *, dst_tps=4000.0, mig_s_per_tok=1e-3, src_turn_s=60.0, n=3):
    e = sched.econ
    for _ in range(n):
        e.observe_record({"backend": DST, "timings": {"prompt_n": 4000, "prompt_ms": 4000 / dst_tps * 1000}})
        e.observe_record({"backend": SRC, "timings": {"prompt_n": 4000, "prompt_ms": 1.0,
                                                       "predicted_ms": src_turn_s * 1000 - 1.0}})
        e.observe_migration(SimpleNamespace(
            outcome="warm_v4", plan=SimpleNamespace(source_board=SRC, target_board=DST),
            tokens_migrated=10000, save_s=mig_s_per_tok * 10000 / 2, transfer_s=0.0,
            restore_s=mig_s_per_tok * 10000 / 2))


async def _saturate(mode, *, wait_s=5.0, pairs=PAIRS, seed=None, **econ_over):
    econ = {"mode": mode, "pairs": pairs, **econ_over}
    sched, park, clock, _m, _p = make_sched(
        "S-AG", scheduler_over={"migration_saturation_wait_s": wait_s, "checkpoint_on_turn": True,
                                "migration_econ": econ})
    l1 = await sched.submit("s1", "27b", 20000, 64)
    assert l1.board == SRC
    await sched.complete_turn(l1, 20064)
    l1.release()
    await sched._facts_for(SRC)
    await sched._facts_for(DST)
    b0 = await sched.submit("other-0", "27b", 8192, 32)
    b1 = await sched.submit("other-1", "27b", 8192, 32)
    assert sched.boards[SRC].slots_free == 0
    if seed is not None:
        _seed(sched, **seed)
    return sched, park, clock, (b0, b1)


async def _settle(task, n=5):
    for _ in range(n):
        await asyncio.sleep(0)
        if task.done():
            break


def test_parse_econ_defaults_off_and_strict():
    assert parse_econ(None).mode == "off" and not parse_econ({}).active
    c = parse_econ({"mode": "shadow", "pairs": ["a->b"]})
    assert c.active and c.pairs == frozenset({"a->b"})
    for bad in ({"mode": "x"}, {"pairs": ["a-b"]}, {"pairs": ["a->a"]}, {"margin_frac": -1},
                {"nope": 1}, {"max_concurrent": 0}, {"ewma_alpha": float("nan")}, []):
        with pytest.raises(ValueError):
            parse_econ(bad)


async def test_off_keeps_legacy_and_logs_nothing():
    sched, _park, clock, _b = await _saturate("off", wait_s=0.1, seed={"mig_s_per_tok": 1.0})
    assert not sched.econ.cfg.active
    t = asyncio.create_task(sched.submit("s1", "27b", 20100, 64))
    await _settle(t)
    assert not t.done()
    clock.t += 0.2
    lease = await t
    assert lease.board == DST and lease.migration_result.outcome == MigrationOutcome.WARM_V4
    assert lease.econ_decision is None
    assert sched.econ.prefill == {} and sched.econ.mig_s_per_tok == {}


async def test_shadow_records_decision_but_dispatch_is_legacy():
    sched, _park, clock, _b = await _saturate("shadow", wait_s=0.1, seed={})
    t = asyncio.create_task(sched.submit("s1", "27b", 20100, 64))
    await _settle(t)
    assert not t.done(), "shadow nao antecipa o despacho"
    clock.t += 0.2
    lease = await t
    assert lease.migration_result.outcome == MigrationOutcome.WARM_V4
    d = lease.econ_decision
    assert d["mode"] == "shadow" and "applied" not in d
    assert d["action"] == "recompute" and d["legacy"] == "migrate" and d["reason"] == "cheaper"
    assert d["costs_s"]["recompute"] == pytest.approx(20064 / 4000.0, rel=1e-3)
    assert d["costs_s"]["migrate"] == pytest.approx(20.064, rel=1e-3)
    assert d["outcome"] == "warm_v4"


async def test_on_recompute_when_prefill_is_cheaper_and_does_not_wait():
    sched, _park, _clock, _b = await _saturate("on", wait_s=5.0, seed={})
    lease = await asyncio.wait_for(sched.submit("s1", "27b", 20100, 64), 1.0)
    assert lease.board == DST
    res = lease.migration_result
    assert res.outcome == MigrationOutcome.COLD_FALLBACK
    assert res.cold_fallback_reason == "econ_recompute"
    assert lease.cache_reuse_tokens == 0
    assert lease.econ_decision["applied"] == "recompute"


async def test_on_migrates_early_when_transfer_is_cheaper():
    sched, _park, _clock, _b = await _saturate("on", wait_s=5.0, seed={"mig_s_per_tok": 1e-5})
    lease = await asyncio.wait_for(sched.submit("s1", "27b", 20100, 64), 1.0)
    assert lease.board == DST
    assert lease.migration_result.outcome == MigrationOutcome.WARM_V4
    assert lease.cache_reuse_tokens == 20064
    assert lease.econ_decision["applied"] == "migrate" and lease.econ_decision["legacy"] == "wait"
    assert sched.econ.inflight == 0


async def test_on_waits_for_hot_board_when_it_frees_soon():
    sched, _park, clock, (b0, b1) = await _saturate(
        "on", wait_s=0.1, seed={"src_turn_s": 0.5, "dst_tps": 400.0})
    t = asyncio.create_task(sched.submit("s1", "27b", 20100, 64))
    await _settle(t)
    clock.t += 0.2          # passou do wait legado (0.1 s): o legado migraria
    await _settle(t)
    assert not t.done(), "esperar a placa quente sai mais barato"
    b0.release()
    lease = await asyncio.wait_for(t, 1.0)
    # placa quente: no maximo o restore do proprio cofre NA MESMA placa, nunca o destino frio
    assert lease.board == SRC
    assert lease.migration_result is None or lease.migration_result.plan.target_board == SRC
    assert lease.econ_decision["applied"] == "wait"
    assert lease.cache_reuse_tokens > 0
    b1.release()


async def test_private_request_never_migrates():
    sched, _park, _clock, _b = await _saturate("on", wait_s=0.1, seed={"mig_s_per_tok": 1e-6})
    lease = await asyncio.wait_for(sched.submit("s1", "27b", 20100, 64, no_kv_persist=True), 1.0)
    assert lease.migration_result.outcome == MigrationOutcome.COLD_FALLBACK
    assert lease.cache_reuse_tokens == 0
    assert lease.econ_decision["reason"].endswith(":private")
    assert "migrate" not in lease.econ_decision["costs_s"]


async def test_undeclared_pair_or_contract_mismatch_is_fail_closed():
    sched, _park, _clock, _b = await _saturate("on", wait_s=0.1, pairs=[f"{DST}->{SRC}"],
                                               seed={"mig_s_per_tok": 1e-6})
    lease = await asyncio.wait_for(sched.submit("s1", "27b", 20100, 64), 1.0)
    assert lease.econ_decision["reason"].endswith(":pair_not_declared")
    assert lease.migration_result.outcome == MigrationOutcome.COLD_FALLBACK

    e = MigrationEcon(parse_econ({"mode": "on", "pairs": PAIRS, "min_samples": 1}))
    e.contracts = {SRC: {"state_layout": "a"}, DST: {"state_layout": "b"}}
    d = e.decide(session_id="x", tokens=1000, src=SRC, dst=DST, waited_s=9, legacy="migrate",
                 private=False, allow_cold=True)
    assert d.action == "recompute" and d.reason == "state_contract_mismatch"
    e.contracts = {SRC: {"state_layout": "a"}}      # destino nunca anunciou: veda
    d = e.decide(session_id="x", tokens=1000, src=SRC, dst=DST, waited_s=9, legacy="migrate",
                 private=False, allow_cold=True)
    assert d.reason == "state_contract_mismatch"


async def test_concurrency_limit_vetoes_migration():
    sched, _park, _clock, _b = await _saturate("on", wait_s=0.1, seed={"mig_s_per_tok": 1e-6})
    sched.econ.inflight = 1
    lease = await asyncio.wait_for(sched.submit("s1", "27b", 20100, 64), 1.0)
    assert lease.econ_decision["reason"].endswith(":concurrency")
    assert lease.migration_result.outcome == MigrationOutcome.COLD_FALLBACK


async def test_restore_failure_mid_migration_falls_back_to_recompute():
    sched, park, _clock, _b = await _saturate("on", wait_s=5.0, seed={"mig_s_per_tok": 1e-5})
    calls = []

    async def broken_restore(backend, slot, session_id, state, model=""):
        calls.append(backend)
        return False, 0.3

    park.restore_v4 = broken_restore
    lease = await asyncio.wait_for(sched.submit("s1", "27b", 20100, 64), 1.0)
    assert calls == [DST], "o save rodou e o restore no destino falhou no meio"
    res = lease.migration_result
    assert res.outcome == MigrationOutcome.COLD_FALLBACK and "restore_v4_failed" in res.error
    assert lease.board == DST and lease.cache_reuse_tokens == 0
    assert sched.econ.inflight == 0
    assert sched.econ.mig_s_per_tok[f"{SRC}->{DST}"].n == 3, "falha nao vira amostra de taxa"


async def test_insufficient_data_keeps_legacy():
    sched, _park, clock, _b = await _saturate("on", wait_s=0.1, seed=None)
    t = asyncio.create_task(sched.submit("s1", "27b", 20100, 64))
    await _settle(t)
    assert not t.done()
    clock.t += 0.2
    lease = await t
    assert lease.migration_result.outcome == MigrationOutcome.WARM_V4
    assert lease.econ_decision["reason"].startswith("insufficient_data")


def test_hysteresis_holds_previous_choice_near_the_boundary():
    e = MigrationEcon(parse_econ({"mode": "on", "pairs": PAIRS, "min_samples": 1,
                                  "margin_frac": 0.2, "hysteresis_frac": 0.1}))
    e.contracts = {SRC: {"v": 1}, DST: {"v": 1}}
    e.prefill[DST] = SimpleNamespace(value=1000.0, n=5)
    e.mig_s_per_tok[f"{SRC}->{DST}"] = SimpleNamespace(value=1e-3, n=5)
    kw = dict(session_id="s", src=SRC, dst=DST, waited_s=99, legacy="migrate", private=False,
              allow_cold=True)
    # recompute 1000/1000=1 s x migrate 1000*1e-3=1 s: empate -> legado
    assert e.decide(tokens=1000, **kw).action == "migrate"
    e.prefill[DST].value = 2000.0          # recompute 0,5 s: muito mais barato
    assert e.decide(tokens=1000, **kw).action == "recompute"
    e.commit("s", "recompute")
    e.prefill[DST].value = 1300.0          # 0,77 s x 1 s: dentro da margem, mas segura a escolha
    d = e.decide(tokens=1000, **kw)
    assert d.action == "recompute" and d.reason == "hysteresis"
    e.prefill[DST].value = 1050.0          # 0,95 s: some a vantagem -> volta ao legado
    assert e.decide(tokens=1000, **kw).action == "migrate"


def test_request_log_field_is_labels_and_numbers_only():
    req = {request_log.REQLOG_KEY: {}}
    request_log.migration_econ(req, {"mode": "shadow", "action": "wait", "costs_s": {"wait": 1.0}})
    request_log.migration_econ(req, None)
    assert req[request_log.REQLOG_KEY]["migration_econ"]["action"] == "wait"


def test_observer_ignores_short_or_bad_samples():
    e = MigrationEcon(parse_econ({"mode": "shadow"}))
    e.observe_record({"backend": DST, "timings": {"prompt_n": 10, "prompt_ms": 1.0}})
    e.observe_record({"backend": DST, "timings": {"prompt_n": 4000, "prompt_ms": float("nan")}})
    e.observe_record({"timings": {"prompt_n": 4000, "prompt_ms": 10}})
    assert DST not in e.prefill
    e.observe_migration(SimpleNamespace(outcome="cold_fallback", plan=None, tokens_migrated=5))
    assert e.mig_s_per_tok == {}
