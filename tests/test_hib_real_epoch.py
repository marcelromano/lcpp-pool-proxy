"""Strata be4367b6: `engine_epoch` gira no restart, 409 OLD_EPOCH / ENGINE_RESTART_ERROR
e `slot_held` / `/slots.held_tokens` NAO zeram. Lado do pool (flags Strata opt-in).

Prova: (a) 409 de epoch antiga nao trava o ledger e cai para retry/cold fallback;
(b) troca de epoch observada descarta a crenca local de residencia/posse mesmo com
`held_tokens` ainda positivo na engine; (c) fork/default inalterado.
"""
from __future__ import annotations

import aiohttp
import pytest
from aiohttp import web

from bench.strata_fake import StrataServe, strata_contract
from pool_proxy import strata
from pool_proxy.routerctl import RouterError
from pool_proxy.scheduler.boards import BoardHealthSample
from pool_proxy.slotops import SlotOperationError, SlotOperations
from tests.test_hib_real_np1 import HIB, MODEL, _chat, _start


@pytest.fixture(autouse=True)
def _estado_isolado(tmp_path, monkeypatch):
    monkeypatch.setenv("POOL_PROXY_STATE_DIR", str(tmp_path / "state"))


def _old_epoch_body(code: str = "OLD_EPOCH", kind: str = "ENGINE_RESTART_ERROR") -> dict:
    return {"error": {"code": code, "type": kind,
                      "message": "engine restarted; the client epoch is old"}}


def _cap(epoch: str) -> dict:
    return {"capability": "op_id-terminal-v1", "engine_id": HIB, "engine_epoch": epoch,
            "owner": "proxy", "next_seq": 1, "kv_gen": {"0": 0},
            "state_contract": strata_contract()}


@pytest.mark.parametrize("code,kind", [
    ("OLD_EPOCH", "ENGINE_RESTART_ERROR"),
    ("ENGINE_RESTART_ERROR", "engine_restart"),
])
@pytest.mark.asyncio
async def test_409_old_epoch_nao_trava_ledger_e_invalida_posse(tmp_path, code, kind):
    """409 OLD_EPOCH / ENGINE_RESTART_ERROR no POST: op vira `stale_epoch` (nao `pending`),
    o hook de invalidacao registra o motivo e a operacao seguinte ja' entra no ledger novo."""
    epochs = iter(["epoch-old", "epoch-new", "epoch-new", "epoch-new"])
    reasons: list[tuple[str, str]] = []
    old_epoch = "epoch-old"

    async def request(method, path, body):
        nonlocal old_epoch
        if method == "GET" and path == "/slot-operations":
            return _cap(next(epochs))
        if method == "POST" and path.startswith("/slots/"):
            raise RouterError("409 " + code, 409, _old_epoch_body(code, kind))
        raise AssertionError((method, path))

    store = SlotOperations(tmp_path / "epoch.sqlite3", "router:test", poll_s=0.01,
                           engine_id=HIB, engine_owner="proxy", endpoint="http://x",
                           model=MODEL, strata_compat=True)
    store.on_epoch_restart = lambda ep, reason: reasons.append((ep, reason))
    with pytest.raises(SlotOperationError) as err:
        await store.execute(request, "save", 0, "s0.bin", {"n": 1}, publish=None)
    assert err.value.status == 409 and err.value.outcome == "stale_epoch"
    assert reasons and reasons[0][0] == old_epoch
    assert reasons[0][1] == ("strata_409_engine_restart_error"
                             if "engine_restart_error" in kind.lower() or code == "ENGINE_RESTART_ERROR"
                             else "strata_409_old_epoch")
    import sqlite3
    with sqlite3.connect(store.path) as db:
        states = db.execute("SELECT state FROM operations").fetchall()
    assert states == [] or all(s[0] == "stale_epoch" for s in states)  # sem 'pending'

    # Prova de que o ledger nao travou: nova operacao na epoch nova e' aceita e terminada.
    async def ok_request(method, path, body):
        if method == "GET" and path == "/slot-operations":
            return _cap("epoch-new")
        if method == "POST" and path.startswith("/slots/"):
            op = {"op_id": body["op_id"], "engine_id": HIB,
                  "engine_epoch": "epoch-new", "owner": "proxy",
                  "owner_seq": body["owner_seq"], "action": "save",
                  "status": "completed", "slot": 0, "filename": body["filename"]}
            return {**op, "result": {"n_saved": 1, "n_written": 64}}
        if method == "POST" and path.endswith("/ack"):
            return {}
        raise AssertionError((method, path))

    res = await store.execute(ok_request, "save", 0, "s1.bin", {"n": 1}, publish=None)
    assert res["n_written"] == 64


@pytest.mark.asyncio
async def test_409_old_epoch_por_http_sem_travar_ledger(tmp_path):
    """Restart real da fake entre capability e POST: 409 OLD_EPOCH / ENGINE_RESTART_ERROR,
    ledger livre, cold fallback e turnos seguintes respondem 200."""
    app, runner, url, hib = await _start(tmp_path)
    hib.epoch_restart_error = True
    hib.restart_on_action = True
    hib.slot_held = [7, 7, 7, 7]
    hib.held_tokens[0] = 4
    try:
        async with aiohttp.ClientSession() as client:
            assert (await _chat(client, url, "s0"))[0] == 200
            # s1 provoca o save de s0: capability le a epoch antiga, POST ve a epoch nova
            status, text, _ = await _chat(client, url, "s1")
            assert status == 200, text
            inv = getattr(app.scheduler, "epoch_invalidations", [])
            assert inv and inv[-1]["reason"] in ("strata_409_old_epoch",
                                                 "strata_409_engine_restart_error")
            assert inv[-1]["slot_held_trusted"] is False
            assert inv[-1]["held_tokens_trusted"] is False
            # ledger: nenhuma operacao pendente do dono
            import sqlite3
            dbs = list((tmp_path / "ledger").glob("*.sqlite3"))
            with sqlite3.connect(dbs[0]) as db:
                pend = db.execute("SELECT COUNT(*) FROM operations WHERE state='pending'").fetchone()[0]
            assert pend == 0
            assert not hib.ops                       # nenhum op sem ACK na engine
            # pedidos seguintes provam que o ledger nao ficou travado
            for tag in ("s0", "s1", "s0"):
                assert (await _chat(client, url, tag))[0] == 200
            assert not hib.ops
    finally:
        await runner.cleanup()
        await hib.stop()


@pytest.mark.asyncio
async def test_mudanca_de_epoch_descarta_slot_held_e_held_tokens_velhos(tmp_path):
    """A engine NAO zera `slot_held` nem `/slots.held_tokens` no restart (ressalva
    be4367b6); ao observar `engine_epoch` nova, o pool zera a crenca local de
    residencia/posse e registra o motivo."""
    app, runner, url, hib = await _start(tmp_path)
    try:
        async with aiohttp.ClientSession() as client:
            assert (await _chat(client, url, "s0"))[0] == 200
            assert (await _chat(client, url, "s1"))[0] == 200
        board = app.scheduler.boards[HIB]
        assert any(board.slot_sessions.values())
        old_epoch = board.engine_epoch or hib.engine_epoch
        cfg = app.pool.states[HIB].cfg

        hib.epoch_restart_error = True
        hib.slot_held = [11] * 4096
        hib.held_tokens[0] = 4096
        new_epoch = hib.restart()                    # held_tokens e slot_held NAO zeram
        assert hib.held_tokens[0] == 4096 and len(hib.slot_held) == 4096
        assert strata.held_tokens_trustworthy(cfg, new_epoch, old_epoch) is False
        assert strata.held_tokens_trustworthy(cfg, old_epoch, old_epoch) is True

        # /slots ainda publica held_tokens velho; o pool observa a epoch nova pela saude
        async with aiohttp.ClientSession() as client:
            async with client.get(hib.url + "/slots") as resp:
                assert (await resp.json())[0]["held_tokens"] == 4096
        app.probe._slots_cache[HIB] = (0.0, [{"id": 0, "held_tokens": 4096}])
        app.scheduler.update_board_health(HIB, BoardHealthSample(engine_epoch=new_epoch))
        await app.scheduler._drain_window_epoch_parks()

        assert board.engine_epoch == new_epoch
        assert all(v is None for v in board.slot_sessions.values())
        assert all(v == 0 for v in board.slot_tokens.values())
        assert HIB not in app.probe._slots_cache
        assert all(r.board != HIB or r.slot is not None
                   for r in app.scheduler.vault.records.values())
        inv = app.scheduler.epoch_invalidations
        assert inv and inv[-1] == {
            "backend": HIB, "reason": "health_epoch_changed",
            "old_epoch": old_epoch, "new_epoch": new_epoch,
            "slot_held_trusted": False, "held_tokens_trusted": False,
        }
        # depois da invalidacao o pool volta a atender com a engine nova
        async with aiohttp.ClientSession() as client:
            assert (await _chat(client, url, "s0"))[0] == 200
    finally:
        await runner.cleanup()
        await hib.stop()


def test_fork_default_intacto(tmp_path):
    """Sem as flags Strata, nenhum helpers opt-in atua e o 409 antigo segue o caminho
    original (outcome unknown, op pendente para reconciliacao)."""
    fork_cfg = type("Cfg", (), {"strata_dialect": False,
                                "slotops_strata_compat": False})()
    hib_cfg = type("Cfg", (), {"strata_dialect": True,
                               "slotops_strata_compat": True})()

    assert strata.strata_flags(fork_cfg) is False
    assert strata.strata_flags(hib_cfg) is True
    assert strata.held_tokens_trustworthy(fork_cfg, "e-new", "e-old") is True
    assert strata.held_tokens_trustworthy(hib_cfg, "e-new", "e-old") is False
    assert strata.invalidate_epoch_residency(
        type("App", (), {"pool": type("Pool", (), {"states": {HIB: type("St", (), {"cfg": fork_cfg})()}})(),
                         "scheduler": None})(),
        HIB, "health_epoch_changed", "e-old", "e-new") is None
    assert strata.old_epoch_error(RouterError("409", 409, _old_epoch_body())) is True
    assert strata.old_epoch_error(RouterError("409", 409, {"error": {"code": "other"}})) is False
    assert strata.old_epoch_error(RouterError("409", 500, _old_epoch_body())) is False

    async def _fork_409():
        epochs = iter(["epoch-old", "epoch-old"])
        called: list[str] = []

        async def request(method, path, body):
            if method == "GET" and path == "/slot-operations":
                return _cap(next(epochs))
            if method == "POST" and path.startswith("/slots/"):
                raise RouterError("409", 409, _old_epoch_body())
            raise AssertionError((method, path))

        store = SlotOperations(tmp_path / "fork.sqlite3", "router:test", poll_s=0.01,
                               engine_id=HIB, engine_owner="proxy", endpoint="http://x",
                               model=MODEL, strata_compat=False)
        store.on_epoch_restart = lambda ep, reason: called.append(reason)
        with pytest.raises(SlotOperationError) as err:
            await store.execute(request, "save", 0, "s0.bin", {"n": 1}, publish=None)
        assert err.value.status == 409 and err.value.outcome == "unknown"
        assert not called
        import sqlite3
        with sqlite3.connect(store.path) as db:
            states = db.execute("SELECT state FROM operations").fetchall()
        assert states == [] or all(s[0] == "pending" for s in states)
    import asyncio
    asyncio.run(_fork_409())
