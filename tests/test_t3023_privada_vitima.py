"""t3023 — sessao privada ociosa e' vitima de ultimo recurso; despejo descarta sem save.

Incidente em producao: `x-no-kv-persist` deixava `movable=False` para sempre; a sessao
privada ociosa nunca era vitima (`victim_block`/`_victim_rank`/`_park_slot_for`) e o backend
com `virtual_slots` parava de admitir (`queue_timeout`, `no_admissible_slot`).

O que estes testes fixam:

1. 1 slot: pedido privado termina; outro pedido de outra sessao tem de ser admitido;
2. posse velha de sessao (privada) residente noutra placa libera o slot local sem tocar no
   registro real;
3. rtx+amd com pedido privado no amd: o amd volta a admitir;
4. privada nunca e salva (inclusive com erase recusado), erase e best-effort, posse/virt
   limpos, marcas de privacidade mantidas; sessao privada que volta recomputa;
5. caminho de despejo unificado e migracao privada tambem nao salvam.
"""
from __future__ import annotations

import asyncio
from pathlib import Path

import pytest


from bench.cost import PROFILE_3090_27B, CostModel
from bench.harness import make_rig
from pool_proxy.scheduler import MigrationOutcome, MigrationTrigger

A = "backend-b"
R = "backend-au"
AMD = "backend-a"
PROFILE_35B = CostModel(prefill_tps=1350, decode_tps=150, save_mbps=1030,
                        restore_mbps=950.0, kv_bytes_per_token=12_980, load_s=5)


def _settings(backends, *, product: str = "35b", model: str = "qwen3.6-35b-mhip",
              ctx: int = 262144) -> dict:
    units = {f"u-{b}": {"arch": "hip" if "amd" in b else "cuda", "vram_gib": 19.2}
             for b in backends}
    return {
        "units": {
            "enabled": True, "default_mode": "S-MIX",
            "units": units,
            "products": {product: {"ctx_min": ctx, "prefer": [f"u-{b}" for b in backends]}},
            "modes": {"S-MIX": {"placements": [
                {"product": product, "backend": b, "units": [f"u-{b}"],
                 "model": model, "ctx": ctx} for b in backends]}},
            "scheduler": {
                "enabled": True, "rx_thermal_gate": False, "checkpoint_on_turn": False,
                "interactive_timeout_s": 1.5, "migration_saturation_wait_s": 0.1,
                "virtual_slots": {"enabled": True, "host_cap_bytes": 0,
                                  "restore_mbps": 950.0, "save_mbps": 1030.0,
                                  "profile": "amd_pair", "min_park_tokens": 0},
                "vault": {"max_bytes": 4 * 1024 ** 3},
            },
        },
    }


def _prompt(tokens: int, tag: str = "p") -> str:
    return (tag + "-") * (tokens * 4 // (len(tag) + 1) + 1)


async def _chat(rig, content: str, *, sid: str | None = None, private: bool = False,
                max_tokens: int = 8):
    headers = {}
    if sid:
        headers["x-session-id"] = sid
    if private:
        headers["x-no-kv-persist"] = "1"
    return await rig.request(
        "/v1/chat/completions",
        {"model": "pool", "messages": [{"role": "user", "content": content}],
         "max_tokens": max_tokens},
        headers=headers,
    )


def _priv_resident(sched, engine, backend: str, slot: int, sid: str, tokens: int = 1000):
    board = sched.boards[backend]
    board.mark_slot_used(slot, sid, tokens)
    engine.slot_tokens[slot] = list(range(tokens))
    sched.virt.mark_resident(sid, backend, slot, tokens, movable=False)
    rec = sched.vault.ensure(sid, board.product, now=sched.clock())
    rec.no_kv_persist = True
    rec.board = backend
    rec.slot = slot
    rec.tokens = tokens
    return board, rec


# --------------------------------------------------------------------------- 1. 1 slot
@pytest.mark.parametrize("explicit_sid", [False, True], ids=["anonima", "x-session-id"])
@pytest.mark.asyncio
async def test_privada_ociosa_sai_sem_save_e_outra_sessao_e_admitida(tmp_path, explicit_sid):
    rig = await make_rig(tmp_path, [{"name": A, "np": 1, "profile": PROFILE_35B}],
                         settings=_settings([A]))
    try:
        priv_content = _prompt(100, "priv")
        sid = "priv-1" if explicit_sid else None
        status, _h, text = await _chat(rig, priv_content, sid=sid, private=True)
        assert status == 200, text
        sched = rig.app.scheduler
        engine = rig.engines[A]
        if sid is None:
            ids = [k for k, r in sched.vault.records.items() if r.no_kv_persist]
            assert len(ids) == 1
            sid = ids[0]
        assert sched.vault.get(sid).no_kv_persist is True
        assert sched.virt.get(sid).movable is False
        assert engine.saves == {}

        status, hdrs, text = await _chat(rig, _prompt(100, "novo"), sid="novo-1")
        assert status == 200, (text, hdrs)
        assert hdrs.get("X-Pool-Backend") == A
        assert engine.saves == {}, "a vitima privada nao pode ser salva"
        assert engine.restores == {}
        assert sched.boards[A].slot_sessions[0] == "novo-1"
        assert sched.virt.residency(sid) == "absent"
        rec = sched.vault.get(sid)
        assert rec is not None and rec.no_kv_persist is True
        assert rec.board is None and rec.slot is None and rec.v4_snapshot is None
        # marcas de privacidade permanecem (sessao sempre; slot so sai com erase confirmado)
        assert rig.app.kv_privacy.session(sid) is True

        # a sessao privada que volta recomputa: sem snapshot/restore/cache
        status, _h, text = await _chat(rig, priv_content, sid=sid, private=True)
        assert status == 200, text
        assert sid not in {r.session_id for r in sched.vault.snapshotted()}
        assert sched.vault.get(sid).no_kv_persist is True
        assert engine.restores == {}
        assert engine.chats[-1]["cache_n"] == 0
    finally:
        await rig.stop()


@pytest.mark.asyncio
async def test_privada_com_erase_recusado_ainda_libera_o_slot(tmp_path):
    rig = await make_rig(tmp_path, [{"name": A, "np": 1, "profile": PROFILE_35B}],
                         settings=_settings([A]))
    try:
        status, _h, text = await _chat(rig, _prompt(100, "priv"), private=True)
        assert status == 200, text
        sched = rig.app.scheduler
        engine = rig.engines[A]
        sid = next(k for k, r in sched.vault.records.items() if r.no_kv_persist)
        engine.fail = "erase"
        await sched._park_slot_for(sched.boards[A], 0, "novo")
        assert sched.boards[A].slot_sessions.get(0) is None
        assert engine.saves == {}
        assert sched.virt.residency(sid) == "absent"
        rec = sched.vault.get(sid)
        assert rec is not None and rec.no_kv_persist is True
        assert rig.app.kv_privacy.session(sid) is True
        assert rig.app.kv_privacy.slot(A, 0) is True   # erase recusado: marca nao sai
    finally:
        await rig.stop()


# ------------------------------------------------------- 2. posse velha noutra placa
@pytest.mark.asyncio
async def test_posse_velha_privada_residente_noutra_placa_libera_slot(tmp_path):
    rig = await make_rig(tmp_path, [{"name": A, "np": 1, "profile": PROFILE_35B},
                                    {"name": "amd-b", "np": 1, "profile": PROFILE_35B}],
                         settings=_settings([A, "amd-b"]))
    try:
        sched = rig.app.scheduler
        B = "amd-b"
        _b, rec = _priv_resident(sched, rig.engines[B], B, 0, "priv-migrada")
        # slot local na placa A ficou com posse velha da mesma sessao (residente em B)
        sched.boards[A].mark_slot_used(0, "priv-migrada", 1000)
        rig.engines[A].slot_tokens[0] = list(range(1000))
        sched.set_board_draining(B, True)      # forca o novo pedido para A

        status, hdrs, text = await _chat(rig, _prompt(100, "novo"), sid="novo-a")
        assert status == 200, (text, hdrs)
        assert hdrs.get("X-Pool-Backend") == A
        assert sched.boards[A].slot_sessions[0] == "novo-a"
        assert rig.engines[A].saves == {}
        # registro real na outra placa intocado
        assert sched.boards[B].slot_sessions[0] == "priv-migrada"
        vrec = sched.virt.get("priv-migrada")
        assert vrec is not None and vrec.backend == B and vrec.slot == 0
        assert vrec.movable is False
        assert rec.no_kv_persist is True and rec.board == B
    finally:
        await rig.stop()


# ---------------------------------------------------------------- 3. rtx + amd no amd
@pytest.mark.asyncio
async def test_rtx_amd_privada_no_amd_volta_a_admitir(tmp_path):
    rig = await make_rig(
        tmp_path,
        [{"name": R, "np": 1, "profile": PROFILE_3090_27B},
         {"name": AMD, "np": 1, "profile": PROFILE_3090_27B}],
        settings=_settings([R, AMD], product="27b", model="qwen3.8-27b-mhip", ctx=131072),
    )
    try:
        sched = rig.app.scheduler
        sched.set_board_draining(R, True)      # pedido privado cai no amd
        status, hdrs, text = await _chat(rig, _prompt(100, "priv"), private=True)
        assert status == 200, (text, hdrs)
        assert hdrs.get("X-Pool-Backend") == AMD
        sid = next(k for k, r in sched.vault.records.items() if r.no_kv_persist)
        assert sched.virt.get(sid).backend == AMD

        status, hdrs, text = await _chat(rig, _prompt(100, "novo"), sid="novo-amd")
        assert status == 200, (text, hdrs)
        assert hdrs.get("X-Pool-Backend") == AMD
        assert rig.engines[AMD].saves == {}
        assert rig.engines[R].saves == {}
        assert sched.boards[AMD].slot_sessions[0] == "novo-amd"
        assert sched.virt.residency(sid) == "absent"
        assert rig.app.kv_privacy.session(sid) is True
    finally:
        await rig.stop()


# ------------------------------------------- 4. unified/migracao privada nao salvam
@pytest.mark.asyncio
async def test_despejo_unificado_de_privada_nao_salva(tmp_path):
    spec = {"name": A, "np": 2, "profile": PROFILE_35B, "kv_unified_ctx": 40_000}
    rig = await make_rig(tmp_path, [spec], settings=_settings([A]))
    try:
        status, _h, text = await _chat(rig, _prompt(26_000, "priv"), sid="priv-unif",
                                       private=True, max_tokens=4)
        assert status == 200, text
        status, hdrs, text = await _chat(rig, _prompt(20_000, "novo"), sid="novo-unif",
                                         max_tokens=4)
        assert status == 200, (text, hdrs)
        sched = rig.app.scheduler
        assert rig.engines[A].saves == {}
        assert sched.vault.get("priv-unif").no_kv_persist is True
        assert sched.vault.get("priv-unif").board is None
        assert sched.virt.residency("priv-unif") == "absent"
    finally:
        await rig.stop()


@pytest.mark.asyncio
async def test_migracao_de_privada_e_cold_fallback_sem_save(tmp_path):
    rig = await make_rig(tmp_path, [{"name": A, "np": 1, "profile": PROFILE_35B},
                                    {"name": "amd-b", "np": 1, "profile": PROFILE_35B}],
                         settings=_settings([A, "amd-b"]))
    try:
        sched = rig.app.scheduler
        B = "amd-b"
        _board, rec = _priv_resident(sched, rig.engines[A], A, 0, "priv-mig")
        plan = await sched.plan_migration("priv-mig", B, MigrationTrigger.DRAIN,
                                          target_slot=0, allow_cold_fallback=True)
        assert plan.mode == "cold_fallback" and plan.cold_fallback_reason == "no_kv_persist"
        res = await sched.execute_migration(plan)
        assert res.outcome == MigrationOutcome.COLD_FALLBACK
        assert rig.engines[A].saves == {} and rig.engines[B].saves == {}
        assert sched.boards[A].slot_sessions.get(0) is None
        assert sched.boards[B].slot_sessions.get(0) == "priv-mig"
        assert rec.no_kv_persist is True and rec.v4_snapshot is None
    finally:
        await rig.stop()


# ---------------------------------------------------------------- R4: regra unica kv_privacy.slot
@pytest.mark.asyncio
async def test_r4_cena_b_publica_com_erase_recusado_200_limpa_marca_e_p3_200(tmp_path):
    rig = await make_rig(tmp_path, [{"name": A, "np": 1, "profile": PROFILE_35B}],
                         settings=_settings([A]))
    try:
        prompt = _prompt(100, "priv")
        status, _h, text = await _chat(rig, prompt, sid="r4-p1", private=True)
        assert status == 200, text
        engine = rig.engines[A]
        engine.fail = "erase"

        status, hdrs, text = await _chat(rig, prompt, sid="r4-p2")
        assert status == 200, (status, text, hdrs)
        assert hdrs.get("X-Pool-Backend") == A
        assert engine.requests[-1]["body"]["cache_prompt"] is False
        assert engine.chats[-1]["cache_n"] == 0, engine.chats[-1]
        assert rig.app.kv_privacy.slot(A, 0) is True  # marca so sai erase confirmado/TTL

        status, hdrs, text = await _chat(rig, prompt, sid="r4-p3")
        assert status == 200, (status, text, hdrs)
        assert hdrs.get("X-Pool-Backend") == A
        assert engine.requests[-1]["body"]["cache_prompt"] is False
        assert engine.saves == {}
    finally:
        await rig.stop()


@pytest.mark.asyncio
async def test_r4_cena_c_restart_mantem_marca_e_forca_cache_prompt_false(tmp_path):
    rig = await make_rig(tmp_path, [{"name": A, "np": 1, "profile": PROFILE_35B}],
                         settings=_settings([A]))
    try:
        prompt = _prompt(100, "priv")
        status, _h, text = await _chat(rig, prompt, sid="r4-restart-p1", private=True)
        assert status == 200, text
        sched = rig.app.scheduler
        engine = rig.engines[A]
        # restart simulado: marca persistente permanece; posse do KV no proxy/scheduler e' desconhecida
        rig.app.pool.states[A].slot_sid.clear()
        sched.boards[A].clear_slot(0)
        sched.virt.forget("r4-restart-p1")

        status, hdrs, text = await _chat(rig, prompt, sid="r4-restart-p2", private=True)
        assert status == 200, (status, text, hdrs)
        assert engine.requests[-1]["body"]["cache_prompt"] is False
        assert engine.chats[-1]["cache_n"] == 0, engine.chats[-1]
        assert rig.app.kv_privacy.slot(A, 0) is True  # sessao privada mantem a marca
    finally:
        await rig.stop()


@pytest.mark.asyncio
async def test_r4_descarte_privado_nao_espera_engine_suspensa(tmp_path, monkeypatch):
    rig = await make_rig(tmp_path, [{"name": A, "np": 1, "profile": PROFILE_35B}],
                         settings=_settings([A]))
    try:
        prompt = _prompt(100, "priv")
        status, _h, text = await _chat(rig, prompt, sid="r4-susp-p1", private=True)
        assert status == 200, text
        sched = rig.app.scheduler

        erase_chamados = 0

        async def hang_erase(*_a, **_k):
            nonlocal erase_chamados
            erase_chamados += 1
            await asyncio.Event().wait()
            return True
        monkeypatch.setattr(sched.transport, "erase_slot", hang_erase)
        status, hdrs, text = await asyncio.wait_for(
            _chat(rig, prompt, sid="r4-susp-p2", private=True), timeout=30)
        assert status == 200, (status, text, hdrs)
        assert rig.engines[A].chats[-1]["cache_n"] == 0
        assert erase_chamados == 0, 'descarte privado nao deve acionar erase na engine'
    finally:
        await rig.stop()


@pytest.mark.asyncio
async def test_r4_descarte_unificado_privado_nao_espera_erase(tmp_path, monkeypatch):
    spec = {"name": A, "np": 2, "profile": PROFILE_35B, "kv_unified_ctx": 40_000}
    rig = await make_rig(tmp_path, [spec], settings=_settings([A]))
    try:
        status, _h, text = await _chat(rig, _prompt(26_000, "priv"), sid="r4-unif-p1",
                                       private=True, max_tokens=4)
        assert status == 200, text
        sched = rig.app.scheduler

        async def hang_erase(*_a, **_k):
            await asyncio.Event().wait()
            return True
        monkeypatch.setattr(sched.transport, "erase_slot", hang_erase)
        status, hdrs, text = await asyncio.wait_for(
            _chat(rig, _prompt(20_000, "novo"), sid="r4-unif-p2", max_tokens=4), timeout=0.5)
        assert status == 200, (status, text, hdrs)
        assert sched.vault.get("r4-unif-p1").board is None
        assert rig.app.kv_privacy.slot(A, 0) is True
    finally:
        await rig.stop()


@pytest.mark.asyncio
async def test_r4_publico_em_falha_do_turno_mantem_marca(tmp_path, monkeypatch):
    rig = await make_rig(tmp_path, [{"name": A, "np": 1, "profile": PROFILE_35B}],
                         settings=_settings([A]))
    try:
        prompt = _prompt(100, "priv")
        status, _h, text = await _chat(rig, prompt, sid="r4-fail-p1", private=True)
        assert status == 200, text
        from pool_proxy.handoff import HandoffError
        original = rig.app.cold_handoff.req

        async def refuse_erase(st, method, path, body=None, *a, **kw):
            if "erase" in path:
                raise HandoffError("recusado")
            return await original(st, method, path, body, *a, **kw)
        monkeypatch.setattr(rig.app.cold_handoff, "req", refuse_erase)
        rig.engines[A].fail = "decode"
        status, _h, _text = await _chat(rig, prompt, sid="r4-fail-p2")
        assert status != 200
        assert rig.app.kv_privacy.slot(A, 0) is True
    finally:
        await rig.stop()


@pytest.mark.asyncio
async def test_r4_publica_slot_marcado_preserva_snapshot_e_nao_vira_privada(tmp_path):
    rig = await make_rig(tmp_path, [{"name": A, "np": 1, "profile": PROFILE_35B}],
                         settings=_settings([A]))
    try:
        sched = rig.app.scheduler
        board = sched.boards[A]
        sid = "r4-pub-snap"
        board.mark_slot_used(0, sid, 1000)
        rig.engines[A].slot_tokens[0] = list(range(1000))
        sched.virt.mark_resident(sid, A, 0, 1000, movable=True)
        rec = sched.vault.ensure(sid, board.product, now=sched.clock())
        rec.board, rec.slot, rec.tokens = A, 0, 1000
        sched.snapshot_dir = str(tmp_path)
        rec.v4_snapshot = {"filename": "unit-pub-snap.bin", "session_id": sid, "bytes": 8}
        rec.v4_bytes = 8
        snap_path = tmp_path / "unit-pub-snap.bin"
        snap_path.write_bytes(b"snapshot")
        sched._vault_index_put(rec)
        idx_before = sched.vault_index.rows()
        rig.app.kv_privacy.mark("slot", f"{A}:0")
        await sched._park_slot_for(board, 0, "r4-nova")
        assert board.slot_sessions.get(0) is None
        assert rec.no_kv_persist is False
        assert rig.app.kv_privacy.session(sid) is False
        assert rec.v4_snapshot is not None and rec.v4_bytes == 8
        assert snap_path.exists()
        assert sched.vault_index.rows() == idx_before
        assert rig.engines[A].saves == {}
    finally:
        await rig.stop()


@pytest.mark.asyncio
async def test_r4_handoff_direto_usa_cache_prompt_false_com_marca_sem_dono(tmp_path):
    from types import SimpleNamespace
    from pool_proxy.handoff import ColdHandoff, HandoffError
    from pool_proxy.kvprivacy import KVPrivacy
    privacy = KVPrivacy(tmp_path / "kv.sqlite3")
    privacy.mark("slot", "b:0")

    class Engine:
        def __init__(self):
            self.completions = []

        def target(self, st):
            return st

        async def completion(self, target, body, timeout=None, model="", path="/completion"):
            self.completions.append(body)

    engine = Engine()

    class App:
        pass
    app = App()
    app.kv_privacy = privacy
    app.engine = engine

    async def flush(*_a, **_k):
        return None
    app._flush_dirty = flush
    h = ColdHandoff.__new__(ColdHandoff)
    h.app = app
    paths = []

    async def req(st, method, path, body=None, *, timeout=None, **kw):
        paths.append(path)
        if "erase" in path:
            raise HandoffError("recusado")
        return {"n_saved": 2, "n_written": 8}
    h.req = req
    h.model_of = lambda st: "m"
    source = SimpleNamespace(cfg=SimpleNamespace(name="b", np=1), slot_sid={0: "outra"})
    result = await h._source_leg_run(source, "f.bin", [1, 2], 0,
                                     request_sid="nova", protected=False)
    assert result == 8
    assert any("erase" in p for p in paths)
    assert engine.completions[-1]["cache_prompt"] is False
    assert privacy.slot("b", 0) is True  # marca so sai erase confirmado/TTL
