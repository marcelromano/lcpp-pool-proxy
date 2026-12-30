"""swap35: slot marcado ou sessao privada nunca e salvo em disco; o swap cai sem travar slot.

O prefill+save do swap35 roda no ctl do prefill35-3090. Antes de gravar o snapshot da
origem o swap precisa consultar o mesmo predicado de privacidade de `kv.snapshot`
(`kv_privacy.slot` + `kv_privacy.session` + `info.no_kv_persist`). Quando bloqueado,
o pedido segue para o 35B direto nas backend-e (retorno `None` do plano de handoff) e a
origem e' liberada: sem prefill/save, sem `operation_blocked`, com permits devolvidos.

Cobre tambem a corrida TOCTOU: marca que surge durante o prefill, durante/depois do
save ou durante o restore do destino precisa barrar o save/restore e descartar o
arquivo salvo sem restaurar.
"""
from __future__ import annotations

import asyncio
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import pytest

from pool_proxy.kvprivacy import KVPrivacy
from pool_proxy.swap35 import Handoff35Error, Swap35

MODES = ("slot", "session", "wildcard")


def _mark(privacy, mode, *, target=False):
    backend = 'backend-u' if target else 'backend-au'
    if mode in ('slot', 'target_slot'):
        privacy.mark("slot", f"{backend}:0")
    elif mode == "wildcard":
        privacy.mark("slot", f"{backend}:*")
    elif mode == "session":
        privacy.mark("session", "conv-sid")
    else:                                           # pragma: no cover - parametrizacao
        raise AssertionError(mode)


async def _noop_flush(*_a, **_k):
    return None


class _FakeCtl:
    def __init__(self, np: int = 1, *, on_prefill=None, on_link=None):
        self.np = np
        self.on_prefill = on_prefill
        self.on_link = on_link
        self.calls: list[tuple[str, str]] = []
        self.prefills: list[dict] = []

    async def call(self, method, path, body=None, timeout=None):
        self.calls.append((method, path))
        if method == "POST" and path == "/open":
            return {"token": "tok", "steps": {}}
        if method == "POST" and path == "/close":
            return {"ok": True, "steps": {}, "cleanup": {"absent": True}}
        if method == "POST" and path == "/link":
            if self.on_link is not None:
                self.on_link()
            return {"bytes": 10}
        raise AssertionError(f"ctl inesperado: {method} {path}")

    async def engine(self, method, path, body=None, timeout=None):
        self.calls.append((method, "/engine" + path))
        if method == "GET" and path == "/slots":
            return [{"id": i, "is_processing": False, "n_cached_tokens": 0}
                    for i in range(self.np)]
        if method == "POST" and path == "/completion":
            self.prefills.append(dict(body or {}))
            if self.on_prefill is not None:
                self.on_prefill()
            return {"ok": True}
        raise AssertionError(f"engine inesperado: {method} {path}")


class _FakeOps:
    """Ledger de slotops falso; por default registra qualquer save e falha."""

    def __init__(self, saves: list[dict], *, on_save=None):
        self.saves = saves
        self.on_save = on_save
        self.tier_adapter = None

    async def execute(self, request, action, slot, filename, body=None, *,
                      publish=None, metadata=None):
        self.saves.append({"action": action, "slot": slot, "filename": filename,
                           "metadata": metadata or {}})
        if self.on_save is None:
            raise RuntimeError("save-called")
        return self.on_save(filename, action, slot, metadata or {})


class _Lease:
    def release(self):
        return None


def _settings(tmp_path, np=1):
    return SimpleNamespace(
        enabled=True, models=["pool"], min_tokens=1, max_cached_tokens=0,
        source="backend-au", target="backend-u", router_model="backend-l",
        source_np=np, target_np=np, source_ctx_slot=1000,
        expected_preset={}, ctl_url="http://127.0.0.1:1", engine_id="prefill35-3090",
        engine_owner="proxy", ledger_dir=str(tmp_path), stage_timeout_s=1.0,
        open_timeout_s=1.0, close_timeout_s=1.0, lease_timeout_s=1.0,
        reconcile_timeout_s=1.0, tokens_timeout_s=1.0, open_ttl_s=60.0,
        prefill_budget_s=lambda n: 1.0, health_interval_s=30.0,
    )


def _info(*, no_kv_persist=False):
    return SimpleNamespace(
        model="pool", chain=["m1", "conv-sid", "m3"], no_kv_persist=no_kv_persist,
        has_image=False, hint=None, est_prompt_tokens=100, reuse={}, max_tokens=4,
    )


async def _run_case(tmp_path, privacy, *, info=None, request=None, np=1,
                    on_prefill=None, on_link=None, on_save=None, on_restore=None,
                    setup=None):
    s = _settings(tmp_path, np)
    ctl = _FakeCtl(np, on_prefill=on_prefill, on_link=on_link)
    saves: list[dict] = []
    record = SimpleNamespace(cleanups=[], restores=[], forwards=[], slots_calls=[])
    handoff_dir = tmp_path / "handoff"
    handoff_dir.mkdir(parents=True, exist_ok=True)

    async def _cleanup_async(filename):
        record.cleanups.append(filename)
        for p in handoff_dir.glob(filename + "*"):
            p.unlink(missing_ok=True)
        return True

    source = SimpleNamespace(
        cfg=SimpleNamespace(name="backend-au", np=np),
        handoff_busy=False, sem=asyncio.Semaphore(np), inflight=0,
        slot_dirty={}, operation_blocked=False, dirty_fenced=False,
        slotops_fenced=False, low_inflight=0,
    )
    target = SimpleNamespace(
        cfg=SimpleNamespace(name="backend-u", np=np),
        slot_busy=set(), slot_dirty={}, dirty_fenced=False, operation_blocked=False,
    )

    def _new_permit(st, classe=None):
        return st

    def _release_permit(item, classe=None, low=False):
        item.inflight -= 1
        item.sem.release()

    app = SimpleNamespace(
        cfg=SimpleNamespace(settings=SimpleNamespace(
            handoff_35b=s, default_max_tokens=16,
            handoff_source_dir=str(handoff_dir), handoff_target_dir=str(handoff_dir))),
        metrics=SimpleNamespace(handoffs=defaultdict(int)),
        kv_privacy=privacy,
        sessions=SimpleNamespace(sid=lambda i: (i.chain[1] if len(i.chain) >= 2 else None)),
        pool=SimpleNamespace(states={"backend-au": source, "backend-u": target},
                             new_permit=_new_permit, release_permit=_release_permit),
        cold_handoff=SimpleNamespace(cleanup_async=_cleanup_async),
        _flush_dirty=_noop_flush,
    )

    async def _forward(req, tgt, reason, payload, **kw):
        record.forwards.append({"reason": reason, "payload": payload, **kw})
        return SimpleNamespace(), "200", 2

    app._forward = _forward

    sw = object.__new__(Swap35)
    sw.app = app
    sw.s = s
    sw.ctl = ctl
    sw.ready = True
    sw.active = False
    sw.last_error = ""
    sw.stages = {}
    sw._free = asyncio.Event()
    sw._free.set()
    sw._pending_close = None
    sw._source_ops = _FakeOps(saves, on_save=on_save)
    state_pair = (
        {"engine_epoch": "e-src", "state_contract": {"v": 1}},
        {"engine_epoch": "e-dst", "state_contract": {"v": 1}},
    )

    async def _contract(mgr):
        return None

    async def _pair(mgr):
        return state_pair

    async def _tokens(body, source=True):
        return [10, 11, 12]

    sw._target_contract = _contract
    sw._state_pair = _pair
    sw._tokens = _tokens

    async def _acquire(model, timeout):
        return _Lease()

    async def _slots(model):
        record.slots_calls.append(model)
        return [{"id": i, "is_processing": False, "n_cached_tokens": 0}
                for i in range(np)]

    async def _slot_restore(model, slot, filename, metadata=None):
        record.restores.append({"model": model, "slot": slot, "filename": filename})
        if on_restore is not None:
            value = on_restore()
            if value is not None:
                return value
        return {"n_restored": 2}

    mgr = SimpleNamespace(
        acquire_for_handoff=_acquire,
        ctl=SimpleNamespace(slots=_slots, slot_restore=_slot_restore),
    )
    if setup is not None:
        setup(SimpleNamespace(sw=sw, app=app, mgr=mgr, source=source, target=target,
                              ctl=ctl, privacy=privacy, record=record,
                              saves=saves, handoff_dir=handoff_dir))
    body = {"messages": [], "max_tokens": 4}
    req = request if request is not None else SimpleNamespace(headers={})
    result = await sw._run(req, b"{}", body, info or _info(), source, target, mgr)
    for _ in range(100):
        if not sw.active and source.inflight == 0:
            break
        await asyncio.sleep(0)
    return SimpleNamespace(result=result, sw=sw, source=source, target=target, ctl=ctl,
                           saves=saves, record=record, privacy=privacy,
                           handoff_dir=handoff_dir)


def _assert_slot_free(out):
    source = out.source
    assert out.result is None
    assert source.operation_blocked is False
    assert source.handoff_busy is False
    assert source.inflight == 0
    assert not source.sem.locked()
    assert out.sw.active is False


def _saved_file(out, filename):
    return out.handoff_dir / filename


async def test_source_slot_skips_marked_and_refuses_when_all_marked(tmp_path):
    privacy = KVPrivacy(tmp_path / "kv-privacy.sqlite3")
    obj = object.__new__(Swap35)
    obj.s = SimpleNamespace(source="backend-au", source_np=2, stage_timeout_s=1.0)
    obj.app = SimpleNamespace(kv_privacy=privacy)
    slots = [
        {"id": 0, "is_processing": False, "n_cached_tokens": 0},
        {"id": 1, "is_processing": False, "n_cached_tokens": 100},
    ]

    async def engine(method, path, body=None, timeout=None):
        assert (method, path) == ("GET", "/slots")
        return slots

    obj.ctl = SimpleNamespace(engine=engine)
    privacy.mark("slot", "backend-au:0")
    assert await obj._source_slot() == 1

    privacy.mark("slot", "backend-au:1")
    with pytest.raises(Handoff35Error) as exc:
        await obj._source_slot()
    assert exc.value.reason == "privacy"


def test_privacy_guard_blocks_marked_slot_and_fails_closed(tmp_path):
    privacy = KVPrivacy(tmp_path / "kv-privacy.sqlite3")
    privacy.mark("slot", "backend-au:0")
    sw = object.__new__(Swap35)
    sw.s = SimpleNamespace(source="backend-au")
    sw.app = SimpleNamespace(
        kv_privacy=privacy,
        sessions=SimpleNamespace(sid=lambda info: None),
    )
    info = _info()
    src = SimpleNamespace(cfg=SimpleNamespace(name="backend-au", np=2))
    assert sw._privacy_blocked(None, info, src, slot=0) is True
    assert sw._privacy_blocked(None, info, src, slot=1) is False

    class _Boom:
        def slot(self, *_a):
            raise RuntimeError("privacidade ilegivel")

        def session(self, *_a):
            raise RuntimeError("privacidade ilegivel")

    sw.app = SimpleNamespace(kv_privacy=_Boom(),
                             sessions=SimpleNamespace(sid=lambda info: "x"))
    assert sw._privacy_blocked(None, info, src, slot=1) is True


@pytest.mark.parametrize("kind", ["info_flag", "session_mark", "header_flag"])
async def test_private_session_never_saves_and_slot_is_not_blocked(tmp_path, kind):
    privacy = KVPrivacy(tmp_path / "kv-privacy.sqlite3")
    if kind == "session_mark":
        privacy.mark("session", "conv-sid")
    request = SimpleNamespace(headers={"x-no-kv-persist": "1"} if kind == "header_flag" else {})
    info = _info(no_kv_persist=(kind == "info_flag"))
    out = await _run_case(tmp_path, privacy, info=info, request=request)

    assert out.result is None
    assert out.saves == [], "sessao privada nao pode salvar o snapshot da origem"
    assert out.ctl.prefills == [], "nem prefill na origem para sessao privada"
    _assert_slot_free(out)


async def test_marked_source_slot_never_saves_and_slot_is_not_blocked(tmp_path):
    privacy = KVPrivacy(tmp_path / "kv-privacy.sqlite3")
    privacy.mark("slot", "backend-au:0")
    out = await _run_case(tmp_path, privacy, np=1)

    assert out.result is None
    assert out.saves == [], "slot marcado nao pode ser salvo em disco"
    assert out.ctl.prefills == []
    _assert_slot_free(out)


async def test_origin_slotops_receive_privacy_and_identity(tmp_path):
    privacy = KVPrivacy(tmp_path / "kv-privacy.sqlite3")
    out = await _run_case(tmp_path, privacy, np=1)
    ops = out.sw._source_operations()
    assert getattr(ops, "kv_privacy", None) is privacy
    assert getattr(ops, "backend", None) == "backend-au"


@pytest.mark.parametrize("mode", MODES)
async def test_mark_during_prefill_is_not_saved(tmp_path, mode):
    privacy = KVPrivacy(tmp_path / "kv-privacy.sqlite3")
    out = await _run_case(
        tmp_path, privacy, np=1,
        on_prefill=lambda: _mark(privacy, mode),
    )

    assert len(out.ctl.prefills) == 1
    assert out.saves == [], "marca surgida no prefill nao pode salvar a origem"
    assert out.record.restores == []
    _assert_slot_free(out)


@pytest.mark.parametrize("mode", MODES)
async def test_mark_during_save_discards_file_without_restore(tmp_path, mode):
    privacy = KVPrivacy(tmp_path / "kv-privacy.sqlite3")

    def on_save(filename, _action, _slot, _metadata):
        _mark(privacy, mode)
        (tmp_path / "handoff" / filename).write_bytes(b"kv")
        (tmp_path / "handoff" / (filename + ".ckpt")).write_bytes(b"ckpt")
        return {"n_saved": 2, "n_written": 10}

    out = await _run_case(tmp_path, privacy, np=1, on_save=on_save)

    assert out.saves, "save aconteceu antes da marca"
    filename = out.saves[0]["filename"]
    assert out.record.restores == [], "marca durante/depois do save nao pode restaurar"
    assert out.record.forwards == []
    assert out.record.cleanups == [filename]
    assert not _saved_file(out, filename).exists()
    assert not (out.handoff_dir / (filename + ".ckpt")).exists()
    _assert_slot_free(out)


async def test_save_metadata_carries_privacy_identity(tmp_path):
    privacy = KVPrivacy(tmp_path / "kv-privacy.sqlite3")

    def on_save(filename, _action, _slot, _metadata):
        (tmp_path / "handoff" / filename).write_bytes(b"kv")
        return {"n_saved": 2, "n_written": 10}

    out = await _run_case(tmp_path, privacy, np=1, on_save=on_save,
                          on_restore=lambda: {"n_restored": 0})
    assert out.saves
    meta = out.saves[0]["metadata"]
    assert meta.get("backend") == "backend-au"
    assert meta.get("slot") == 0
    assert meta.get("session_id") == "conv-sid"
    assert meta.get("is_private") is False


@pytest.mark.parametrize("mode", MODES + ("target_slot",))
async def test_mark_during_transfer_discards_file_without_restore(tmp_path, mode):
    privacy = KVPrivacy(tmp_path / "kv-privacy.sqlite3")

    def on_save(filename, _action, _slot, _metadata):
        (tmp_path / "handoff" / filename).write_bytes(b"kv")
        return {"n_saved": 2, "n_written": 10}

    out = await _run_case(
        tmp_path, privacy, np=1, on_save=on_save,
        on_link=lambda: _mark(privacy, mode, target=(mode == "target_slot")),
    )

    filename = out.saves[0]["filename"]
    assert out.record.restores == [], "marca no transfer nao pode restaurar"
    assert out.record.forwards == []
    assert out.record.cleanups == [filename]
    assert not _saved_file(out, filename).exists()
    _assert_slot_free(out)


@pytest.mark.parametrize("mode", ("target_slot", "session", "wildcard"))
async def test_mark_during_restore_discards_file_and_aborts(tmp_path, mode):
    privacy = KVPrivacy(tmp_path / "kv-privacy.sqlite3")

    def on_save(filename, _action, _slot, _metadata):
        (tmp_path / "handoff" / filename).write_bytes(b"kv")
        return {"n_saved": 2, "n_written": 10}

    def on_restore():
        _mark(privacy, mode, target=True)
        return {"n_restored": 2}

    out = await _run_case(tmp_path, privacy, np=1, on_save=on_save, on_restore=on_restore)

    filename = out.saves[0]["filename"]
    assert len(out.record.restores) == 1
    assert out.record.forwards == [], "marca durante restore nao pode seguir para decode"
    assert out.record.cleanups == [filename]
    assert not _saved_file(out, filename).exists()
    _assert_slot_free(out)


async def test_mark_after_destination_selection_blocks_restore(tmp_path):
    privacy = KVPrivacy(tmp_path / "kv-privacy.sqlite3")

    def on_save(filename, _action, _slot, _metadata):
        (tmp_path / "handoff" / filename).write_bytes(b"kv")
        return {"n_saved": 2, "n_written": 10}

    def setup(ctx):
        orig = ctx.sw._dst_slot

        async def dst_slot(mgr):
            slot = await orig(mgr)
            privacy.mark("slot", "backend-u:0")
            return slot

        ctx.sw._dst_slot = dst_slot

    out = await _run_case(tmp_path, privacy, np=1, on_save=on_save, setup=setup)

    filename = out.saves[0]["filename"]
    assert out.record.restores == [], "slot destino marcado antes do restore nao restaura"
    assert out.record.forwards == []
    assert out.record.cleanups == [filename]
    assert not _saved_file(out, filename).exists()
    _assert_slot_free(out)


@pytest.mark.parametrize("mode", MODES)
async def test_mark_during_failed_save_discards_file(tmp_path, mode):
    privacy = KVPrivacy(tmp_path / "kv-privacy.sqlite3")

    def on_save(filename, _action, _slot, _metadata):
        _mark(privacy, mode)
        (tmp_path / "handoff" / filename).write_bytes(b"kv")
        raise RuntimeError("save-failed")

    out = await _run_case(tmp_path, privacy, np=1, on_save=on_save)

    filename = out.saves[0]["filename"]
    assert out.result is None
    assert out.record.restores == []
    assert out.record.forwards == []
    assert out.record.cleanups == [filename]
    assert not _saved_file(out, filename).exists()
    _assert_slot_free(out)


async def test_mark_during_failed_restore_discards_file(tmp_path):
    privacy = KVPrivacy(tmp_path / "kv-privacy.sqlite3")

    def on_save(filename, _action, _slot, _metadata):
        (tmp_path / "handoff" / filename).write_bytes(b"kv")
        return {"n_saved": 2, "n_written": 10}

    def on_restore():
        privacy.mark("slot", "backend-u:0")
        raise RuntimeError("restore-failed")

    out = await _run_case(tmp_path, privacy, np=1, on_save=on_save, on_restore=on_restore)

    filename = out.saves[0]["filename"]
    assert len(out.record.restores) == 1
    assert out.result is None
    assert out.record.forwards == []
    assert out.record.cleanups == [filename]
    assert not _saved_file(out, filename).exists()
    _assert_slot_free(out)
