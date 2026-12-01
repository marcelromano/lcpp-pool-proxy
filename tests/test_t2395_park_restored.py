"""t2395 — F-051: `SlotStateStore.save()` nao falha mais em silencio (destrava o G4b).

O que este arquivo prova (CPU puro, sem GPU, sem deploy), na ordem do brief da t2395:

1. **Slots restaurados e sem tarefa**: quando o slot esta em `vram` sem tarefa (sessao
   restaurada do cofre e ainda nao servida), o `/slots` do 35B **nao** publica
   `n_prompt_tokens`/`prompt_n`/`cache_n` — so `kv_capacity`. O `save()` deriva os tokens
   de `used_cells`/`seq_cells` (a ocupacao real do KV) e o despejo funciona.
2. **Fallback no cofre** apenas quando o `/slots` nao traz **nenhum** dado de ocupacao; com
   `kv_capacity.known` e `used_cells == 0` o engine afirma slot vazio e o pool recusa (nao
   inventa token).
3. **Nunca recusa em silencio**: toda recusa de save sai no log com o motivo e conta em
   `pool_unit_state_ops_total{op="save",result="refused:<motivo>"}` — o BUG-1 da t2393
   devolvia `None` sem uma linha no journal (0 parks, 87 `park_failed`, 503 na 4a sessao).
4. **Reproducao da t2393 na bancada**: 6 sessoes sobre `np=3`, com uma sessao restaurada
   **sem turno** como vitima do despejo -> park ok e `park_failures == 0` (antes: 503).
5. **Reconciliacao `sessions_state` x `/slots`** depois de troca de epoch/setup: nenhuma
   sessao `vram` fantasma (t2393 §5.2: 3 sessoes `vram`, duas com `tokens: 0`, 0 slots).
6. **O 503 de admissao publica o motivo real** no corpo e no `X-Pool-Reason` (sug. 4).
"""
from __future__ import annotations

import logging
from types import SimpleNamespace

import aiohttp
import pytest
from aiohttp import web

from bench import FakeEngine
from bench.clock import VirtualClock
from bench.cost import CostModel
from pool_proxy import config as cfgmod
from pool_proxy.app import App
from pool_proxy.config.schema import VirtSlotsCfg
from pool_proxy.obs.metrics import Metrics
from pool_proxy.scheduler import (BoardHealthSample, MigrationOutcome, MigrationTrigger)
from pool_proxy.units import SlotStateStore
from pool_proxy.virtual_slots import (KV_BYTES_PER_TOKEN_35B, RESTORE_MBPS,
                                      VirtualSlotPolicy, slot_tokens)

PROFILE_35B_PAIR = CostModel(prefill_tps=1270, decode_tps=108,
                             save_mbps=1030, restore_mbps=RESTORE_MBPS["amd_pair"],
                             kv_bytes_per_token=KV_BYTES_PER_TOKEN_35B, load_s=35)

V4 = {
    "contract": "mainline-v1.0.0+fork-t2395",
    "family": "mainline-v1.0.0+fork",
    "kv_layout": "upstream-v1.0.0-rotation",
    "state_version": 4,
    "read_versions": [4],
    "write_versions": [4],
}

BACKEND = "amd-block-35b"


# ---------------------------------------------------------------------------
# 1-3. `SlotStateStore.save`: tokens, fallback e recusa logada
# ---------------------------------------------------------------------------

class _Handoff:
    """`ColdHandoff.req` falso: `GET /slots` + envelope terminal no save."""

    def __init__(self, slots: list[dict], response: dict | None = None) -> None:
        self.slots = slots
        self.response = response if response is not None else {"status": "completed",
                                                               "n_written": 4096}
        self.saves = 0

    async def req(self, st, method, path, body=None, **kw):
        if method == "GET":
            return self.slots
        self.saves += 1
        publish = kw.get("publish")
        if publish is not None:
            publish(self.response)
        return self.response


def _store(slots: list[dict], *, response: dict | None = None, vault_tokens: int | None = None,
           metrics: Metrics | None = None):
    handoff = _Handoff(slots, response)
    vault = None
    if vault_tokens is not None:
        vault = SimpleNamespace(get=lambda sid: SimpleNamespace(tokens=vault_tokens))
    app = SimpleNamespace(
        cold_handoff=handoff,
        pool=SimpleNamespace(states={
            BACKEND: SimpleNamespace(operation_blocked=False, dirty_fenced=False)}),
        cfg=SimpleNamespace(settings=SimpleNamespace(handoff_target_dir="")),
        scheduler=SimpleNamespace(vault=vault) if vault is not None else None,
        metrics=metrics,
    )
    return SlotStateStore(app), handoff


def _restored_slot(tokens: int, *, with_kv: bool = True) -> dict:
    """`/slots` do 35B para um slot restaurado e ainda nao servido (t2393 §3).

    Sem `n_prompt_tokens`/`n_cached_tokens`/`prompt_n`/`cache_n`: so o `kv_capacity` que a
    engine publica de verdade (arquivo `work/t2393/data/engine-slots-slot0-before.json`).
    """
    slot = {"id": 0, "n_ctx": 262144, "speculative": True, "is_processing": False}
    if with_kv:
        slot["kv_capacity"] = {"known": True, "scope": "attention_kv_stream", "unit": "cells",
                              "stream_id": 0, "stream_count": 3, "capacity_cells": 262144,
                              "used_cells": tokens, "seq_cells": tokens,
                              "seq_exclusive_cells": tokens}
    return slot


def test_slot_tokens_prefere_contadores_da_tarefa_e_cai_no_kv_capacity():
    assert slot_tokens({"n_prompt_tokens": 8180, "kv_capacity": {"known": True,
                                                                 "used_cells": 5}}) == (8180, "task")
    assert slot_tokens(_restored_slot(19)) == (19, "kv_capacity")
    # `used_cells` e `seq_cells` sao a mesma coisa no fork, mas vale o maior
    kv = {"known": True, "used_cells": 10, "seq_cells": 40}
    assert slot_tokens({"kv_capacity": kv}) == (40, "kv_capacity")
    # engine afirmando slot vazio != ausencia de dado
    assert slot_tokens(_restored_slot(0)) == (0, "kv_vazio")
    assert slot_tokens({"id": 0}) == (0, "sem_contadores")
    # `null`/string nao estouram (engine antiga publica string)
    assert slot_tokens({"n_prompt_tokens": None, "prompt_n": "12"}) == (12, "task")


@pytest.mark.asyncio
async def test_save_de_slot_restaurado_deriva_tokens_do_kv_capacity():
    """BUG-1 da t2393: slot restaurado sem tarefa -> save OK com os cells do KV."""
    store, handoff = _store([_restored_slot(8180)])
    out = await store.save(BACKEND, "35b", slot=0, session_id="s0")
    assert out is not None and handoff.saves == 1
    assert out["tokens"] == 8180 and out["slot"] == 0
    # 19 cells tambem: o dado existe, nao ha motivo para recusar
    store2, _ = _store([_restored_slot(19)])
    out2 = await store2.save(BACKEND, "35b", slot=0, session_id="s1")
    assert out2 is not None and out2["tokens"] == 19


@pytest.mark.asyncio
async def test_save_usa_o_registro_do_cofre_quando_o_slots_nao_traz_ocupacao():
    store, _ = _store([{"id": 0, "is_processing": False}], vault_tokens=4096)
    out = await store.save(BACKEND, "35b", slot=0, session_id="s0")
    assert out is not None and out["tokens"] == 4096


@pytest.mark.asyncio
async def test_save_recusa_slot_vazio_do_engine_mesmo_com_cofre_cheio():
    """`kv_capacity.known` + `used_cells == 0` = engine dizendo "slot vazio": nao inventa."""
    store, handoff = _store([_restored_slot(0)], vault_tokens=8180)
    assert await store.save(BACKEND, "35b", slot=0, session_id="s0") is None
    assert handoff.saves == 0


@pytest.mark.asyncio
async def test_recusa_de_save_vira_log_com_motivo_e_metrica(caplog):
    """Sem dado nenhum: `None` continua sendo a resposta, mas com o motivo no journal."""
    metrics = Metrics()
    store, handoff = _store([{"id": 0, "is_processing": False}], metrics=metrics)
    with caplog.at_level(logging.INFO, logger="pool_proxy.units"):
        assert await store.save(BACKEND, "35b", slot=0, session_id="s0") is None
    assert handoff.saves == 0
    texto = caplog.text
    assert "recusado" in texto and "sem_tokens" in texto and "s0" in texto
    assert metrics.unit_states[(BACKEND, "save", "refused:sem_tokens")] == 1

    # slot com tarefa em voo e slot inexistente tambem deixam rastro
    metrics2 = Metrics()
    store2, _ = _store([{"id": 0, "is_processing": True, "n_prompt_tokens": 8192}],
                       metrics=metrics2)
    assert await store2.save(BACKEND, "35b", slot=0) is None
    assert await store2.save(BACKEND, "35b", slot=7) is None
    assert metrics2.unit_states[(BACKEND, "save", "refused:slot_com_tarefa_em_voo")] == 1
    assert metrics2.unit_states[(BACKEND, "save", "refused:slot_inexistente_no_engine")] == 1


@pytest.mark.asyncio
async def test_save_automatico_aceita_slot_restaurado_acima_do_minimo():
    """Sem `slot` explicito a escolha tambem enxerga a ocupacao do `kv_capacity`."""
    store, handoff = _store([{"id": 0, "is_processing": False},
                            _restored_slot(8180) | {"id": 2}])
    out = await store.save(BACKEND, "35b")
    assert out is not None and out["slot"] == 2 and out["tokens"] == 8180 and handoff.saves == 1


# ---------------------------------------------------------------------------
# 4. Reproducao da t2393: 6 sessoes sobre np=3, restaurada sem turno como vitima
# ---------------------------------------------------------------------------
# t2409: o comportamento do 35B nao mora mais numa subclasse — o `FakeEngine` da bancada
# publica `kv_capacity` (`kv_capacity=True`) e esconde os contadores de tarefa do slot
# restaurado ate ele servir um turno (`restored_taskless=True`). Ver `bench/engine.py`.


def _config(tmp_path, url: str, engine, *, np: int = 3, host_cap_bytes: int = 0):
    shared = tmp_path / "slots"
    shared.mkdir(exist_ok=True)
    gguf = tmp_path / "m.gguf"
    gguf.write_bytes(b"gguf-t2395")
    return cfgmod.from_dict({
        "models": ["pool", "35b"],
        "backends": [{
            "name": BACKEND, "url": url, "np": np, "ctx_max": 262144,
            "models": ["pool", "qwen3.6-35b-mhip"], "engine_id": engine.engine_id,
            "engine_owner": "pool-proxy",
            "handoff_model_path": str(gguf), "handoff_gguf_path": str(gguf),
            "handoff_preset": {"cache-type-k": "q8_0", "cache-type-v": "q8_0"},
            "slotops_ledger_dir": str(tmp_path / "ledger"),
            "prefill_tps": 1270, "decode_tps": 108,
        }],
        "settings": {
            "health_interval_s": 3600.0,
            "handoff_source_dir": str(shared),
            "handoff_target_dir": str(shared),
            "units": {
                "enabled": True, "default_mode": "S-MIX",
                "units": {"u-hip-35b": {"arch": "hip", "vram_gib": 19.2}},
                "products": {"35b": {"ctx_min": 262144, "prefer": ["u-hip-35b"]}},
                "modes": {"S-MIX": {"placements": [{
                    "product": "35b", "backend": BACKEND,
                    "units": ["u-hip-35b"], "model": "qwen3.6-35b-mhip", "ctx": 262144,
                }]}},
                "scheduler": {
                    "enabled": True, "checkpoint_on_turn": False,
                    "rx_thermal_gate": False, "migration_saturation_wait_s": 0.1,
                    "virtual_slots": {
                        # t2503 passo 0: o piso de vítima one-shot tem regressao propria;
                        # este cenario mede cap/restore com a estimativa da bancada.
                        "enabled": True, "host_cap_bytes": host_cap_bytes,
                        "min_park_tokens": 0,
                        "max_park_bytes": 3_758_096_384,
                        "restore_mbps": 950.0, "save_mbps": 1_030.0,
                        "profile": "amd_pair",
                        "backends": [BACKEND], "products": ["35b"],
                    },
                    "vault": {"max_bytes": 20 * 1024 ** 3},
                },
            },
        },
    })


async def _start(tmp_path, *, np: int = 3, host_cap_bytes: int = 0):
    clock = VirtualClock()
    slot_dir = tmp_path / "amd"
    slot_dir.mkdir(exist_ok=True)
    engine = FakeEngine(BACKEND, slot_dir, PROFILE_35B_PAIR, clock=clock, np=np)
    engine.snapshot_bytes = True
    # t2409: o `/slots` fiel ao 35B e o contrato v4 autenticado (sem ele `plan_migration`
    # cairia em cold_fallback) agora sao opcoes do FakeEngine, nao uma subclasse no teste.
    engine.kv_capacity = True
    engine.restored_taskless = True
    engine.wire_contract = dict(V4)
    await engine.start()
    app = App(_config(tmp_path, engine.url, engine, np=np, host_cap_bytes=host_cap_bytes),
              clock=clock)
    runner = web.AppRunner(app.build(), handler_cancellation=True)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    url = f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"
    return app, runner, url, engine, clock


def _prompt(tag: str, tokens: int) -> list[dict]:
    body = (tag + "-") * ((tokens * 4) // (len(tag) + 1) + 1)
    return [{"role": "user", "content": body[: tokens * 4]}]


async def _chat(client, url, tag, tokens, max_tokens=8):
    payload = {"model": "35b", "messages": _prompt(tag, tokens),
               "max_tokens": max_tokens, "cache_prompt": True}
    async with client.post(url + "/v1/chat/completions", json=payload) as resp:
        return resp.status, await resp.text()


@pytest.mark.asyncio
async def test_seis_sessoes_np3_restaurada_sem_turno_park_ok(tmp_path):
    """t2393/BUG-1 na bancada: a vitima do despejo e' a sessao restaurada sem tarefa.

    Sequencia fiel a producao: 3 residentes, a mais antiga vai ao cofre (save v4), volta
    por restore em background (troca de setup: nenhum turno no slot restaurado, o `/slots`
    so tem `kv_capacity`), as outras duas servem turno (viram MRU) e entao a 4a sessao
    precisa despejar a restaurada. Antes do fix: `park_failed` -> 503; agora: park ok.
    """
    app, runner, url, engine, clock = await _start(tmp_path)
    sched = app.scheduler
    tokens = 8192
    try:
        async with aiohttp.ClientSession() as client:
            for i in range(3):
                status, text = await _chat(client, url, f"s{i}", tokens)
                assert status == 200, text
            board = sched.boards[BACKEND]
            sid0 = board.slot_sessions[0]
            assert sid0 in sched.vault.records

            # (a) a sessao mais antiga vai para o cofre pelo caminho normal do despejo
            plan = await sched.plan_migration(sid0, None, MigrationTrigger.SETUP_SWITCH,
                                              source_board=BACKEND)
            res = await sched.execute_migration(plan)
            assert res.outcome == MigrationOutcome.PARKED_V4, res
            assert board.slot_sessions[0] is None

            # (b) volta por restore em background (readmissao de troca de setup, sem turno)
            assert board.slot_sessions[0] is None
            plan2 = await sched.plan_migration(sid0, BACKEND, MigrationTrigger.SETUP_SWITCH,
                                               target_slot=0)
            res2 = await sched.execute_migration(plan2)
            assert res2.outcome == MigrationOutcome.WARM_V4, res2
            assert 0 in engine.taskless, "o engine nao publica contadores de tarefa aqui"

            # (c) as outras duas servem turno -> a restaurada vira a LRU do board
            for tag in ("s1", "s2"):
                status, text = await _chat(client, url, tag, tokens)
                assert status == 200, text
            assert board.pick_slot_for("entrando") == 0

            # (d) 4a sessao: precisa despejar a restaurada (o BUG-1 da t2393)
            for i in range(3, 6):
                status, text = await _chat(client, url, f"s{i}", tokens)
                assert status == 200, text

            snap = sched.snapshot()["virtual_slots"]
            assert snap["stats"]["park_failures"] == 0, snap["stats"]
            assert snap["stats"]["refused"] == {}, snap["stats"]
            assert snap["stats"]["parks"] >= 2, snap["stats"]
            assert snap["resident"] == 3 and snap["host"] >= 1
            # o despejo da restaurada gravou o KV inteiro (nao 0 token)
            saved = [entry for entry in engine.saves.values() if entry["slot"] == 0]
            assert saved and saved[0]["tokens"] >= tokens - 16, saved
    finally:
        await runner.cleanup()
        await engine.stop()


# ---------------------------------------------------------------------------
# 5. Reconciliacao `sessions_state` x `/slots` (sem sessao `vram` fantasma)
# ---------------------------------------------------------------------------

def test_policy_reconcile_marca_ausente_quem_o_engine_nao_confirma():
    policy = VirtualSlotPolicy(VirtSlotsCfg(enabled=True))
    policy.mark_resident("ok", BACKEND, 1, 8180)
    policy.mark_resident("fora", BACKEND, 7, 8180)          # slot que a placa nao tem
    policy.mark_resident("dono_trocou", BACKEND, 2, 8180)
    policy.mark_resident("sem_kv", BACKEND, 0, 0)           # slot vazio no engine
    fixed = policy.reconcile(BACKEND, slots_total=3,
                             occupied={1: 8060}, owners={1: "ok", 2: "outra"})
    assert sorted(fixed) == ["dono_trocou", "fora", "sem_kv"]
    assert policy.residency("ok") == "vram"
    assert policy.get("ok").tokens == 8060                   # tokens reais do engine
    for sid in ("fora", "dono_trocou", "sem_kv"):
        assert policy.residency(sid) == "absent"
        assert policy.get(sid).backend is None and policy.get(sid).slot is None
    assert policy.stats.reconciled == 3
    assert policy.snapshot()["reconciled"] == 3


@pytest.mark.asyncio
async def test_epoch_nova_reconcilia_e_nao_deixa_sessao_vram_fantasma(tmp_path):
    """t2393 §5.2: depois do restart da engine nenhuma sessao segue `vram` sem KV."""
    app, runner, url, engine, clock = await _start(tmp_path)
    sched = app.scheduler
    try:
        async with aiohttp.ClientSession() as client:
            for i in range(3):
                status, text = await _chat(client, url, f"s{i}", 8192)
                assert status == 200, text
        snap = sched.snapshot()["virtual_slots"]
        assert snap["resident"] == 3

        # a placa ja conhece a epoch viva (primeiro sample nao invalida nada)
        sched.update_board_health(BACKEND, BoardHealthSample(
            http_ok=True, engine_on_gpu=True, engine_epoch=engine.engine_epoch))
        # engine reinicia: epoch nova, KV por slot perdido, `/slots` tudo vazio
        engine.engine_epoch = "epoch-2"
        for slot in list(engine.slot_tokens):
            engine.slot_tokens[slot] = []
        sched.update_board_health(BACKEND, BoardHealthSample(
            http_ok=True, engine_on_gpu=True, engine_epoch="epoch-2"))
        assert BACKEND in sched._virt_reconcile_pending

        # fantasma que o drop de epoch NAO cobriria (ex.: nasceu depois da invalidacao)
        sched.virt.mark_resident("fantasma", BACKEND, 2, 0)
        await sched._reconcile_pending_virtual()

        snap2 = sched.snapshot()["virtual_slots"]
        assert snap2["resident"] == 0
        assert all(row["state"] != "vram" for row in snap2["sessions_state"].values())
        assert snap2["sessions_state"]["fantasma"]["state"] == "absent"
        assert snap2["stats"]["reconciled"] >= 1
        # o engine continua vazio: a reconciliacao nao inventou ocupacao
        assert not any(engine.slot_tokens.values())
    finally:
        await runner.cleanup()
        await engine.stop()


# ---------------------------------------------------------------------------
# 6. O 503 de admissao publica o motivo real (corpo + X-Pool-Reason)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_503_de_admissao_traz_o_motivo_e_o_header(tmp_path):
    """Sug. 4: `sessoes virtuais: host_cap` no corpo **e** no `X-Pool-Reason`."""
    app, runner, url, engine, clock = await _start(tmp_path, host_cap_bytes=1024)
    try:
        async with aiohttp.ClientSession() as client:
            for i in range(3):
                status, text = await _chat(client, url, f"s{i}", 8192)
                assert status == 200, text
            status, headers, text = await _chat_full(client, url, "s3", 8192)
            assert status == 503, text
            assert "virtual_slots:host_cap" in headers.get("X-Pool-Reason", "")
            assert headers.get("Retry-After") == "5"
            assert "sessoes virtuais: host_cap" in text
    finally:
        await runner.cleanup()
        await engine.stop()


async def _chat_full(client, url, tag, tokens):
    payload = {"model": "35b", "messages": _prompt(tag, tokens),
               "max_tokens": 8, "cache_prompt": True}
    async with client.post(url + "/v1/chat/completions", json=payload) as resp:
        return resp.status, dict(resp.headers), await resp.text()


def test_503_da_janela_publica_o_board_reason():
    """`absent (engine_not_on_gpu)` deixa de ser mascarado por "janela gpu-run" (t2393 §4)."""
    from test_t2160_setups import make_sched
    sched, _park, _clock = make_sched()
    sched.units_cfg.default_mode = "S-MIX"
    sched.setup = "S-MIX"
    sched._init_boards_for_setup("S-MIX")
    from pool_proxy.scheduler import ThermalState
    for b in sched.boards.values():
        b.thermal = ThermalState(required=False)
        sched.update_board_health(b.backend, BoardHealthSample(
            http_ok=True, engine_on_gpu=True, thermal=None))
    sched.update_board_health(BACKEND, BoardHealthSample(
        http_ok=True, engine_on_gpu=False, thermal=None))
    reason = sched.product_board_reason("35b")
    assert f"{BACKEND}:engine_not_on_gpu" in reason
    refuse = sched.window_unavailable("35b")
    assert "sem placement fora da janela gpu-run" in str(refuse)
    assert f"{BACKEND}:engine_not_on_gpu" in str(refuse)
    assert refuse.reason.startswith("gpu_window:") and "engine_not_on_gpu" in refuse.reason
    assert isinstance(refuse.retry_after_s, int)
