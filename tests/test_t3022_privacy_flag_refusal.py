"""P-012: com a flag OFF o `x-session-id` explicito so' e' tocado depois do aceite.

Cobre cada tipo de recusa (inicializacao, tier, JSON invalido, setup indisponivel, fila
cheia, contexto e `request_id` duplicado) nos dois estados da flag, o hash da conversa
marcado na hora na recusa (como no master) e o pedido aceito.
"""
from __future__ import annotations

import asyncio
import types

import pytest
from aiohttp import web

from pool_proxy.app import App
from pool_proxy.kvprivacy import KVPrivacy
from pool_proxy.scheduler import (CompatibilityVerdict, MigrationOutcome, MigrationPlan,
                                  MigrationRejected, MigrationTrigger, Priority)
from test_t2503_vault_cold import _geracoes, _hotdir, _make
from test_t3022_privacy_refusal import _Req, _persistida


async def _sem_probe(*_a, **_k):
    return None


def _info(model="qwen3.8-27b", tokens=100, max_tokens=16):
    return types.SimpleNamespace(
        model=model, est_prompt_tokens=tokens, max_tokens=max_tokens,
        chain=["msg"], no_kv_persist=True, messages=[],
    )


def _app(tmp_path, sched, cfg, *, flag, produto="27b"):
    """App minimo para o caminho `_chat_scheduled` (sem rede, sem motor)."""
    cfg.settings.privacy.purge_refused_by_session_header = flag
    app = object.__new__(App)
    app._started = True
    app.scheduler = sched
    app.cfg = cfg
    app.kv_privacy = KVPrivacy(tmp_path / "kv-privacy.sqlite3")
    app.sessions = types.SimpleNamespace(sid=lambda info: "hash-conv")
    app.units = types.SimpleNamespace(product_of=lambda model: produto)
    app.testjobs = None
    app.pool = None
    app.swap35 = types.SimpleNamespace(active=False)
    app.metrics = None
    app._probe = _sem_probe
    app._virtual_residency = lambda sid: "absent"
    return app


def _intacta(tmp_path, sched, rec, victim):
    return (rec.no_kv_persist is False and isinstance(rec.v4_cold, dict)
            and bool(_geracoes(tmp_path)) and bool(sched.vault_index.rows()))


def _purgada(tmp_path, sched, rec):
    return rec.v4_cold is None and not _geracoes(tmp_path) and not sched.vault_index.rows()


# -- recusas antes da fila (nao leem o corpo) --------------------------------------------
@pytest.mark.parametrize("flag", [False, True], ids=["flag_off", "flag_on"])
@pytest.mark.parametrize("modo", ["startup", "tier"])
async def test_recusa_de_startup_e_tier_com_header(tmp_path, flag, modo):
    victim = f"s-vitima-{modo}"
    sched, rec, hot, idx, cfg = _persistida(tmp_path, victim)
    app = _app(tmp_path, sched, cfg, flag=flag)
    app._started = modo != "startup"
    app.tier_worker = types.SimpleNamespace(last_error="tier quebrado") if modo == "tier" else None
    resp = await app.chat(_Req({"x-session-id": victim, "x-no-kv-persist": "1"}))
    assert resp.status == 503 and resp.headers.get("X-Pool-Reason") == "starting"
    if flag:
        assert app.kv_privacy.session(victim) is True
        assert _purgada(tmp_path, sched, rec)
    else:
        assert app.kv_privacy.session(victim) is False
        assert app.kv_privacy.session("hash-conv") is False   # sem parse nao ha' hash
        assert _intacta(tmp_path, sched, rec, victim)


@pytest.mark.parametrize("flag", [False, True], ids=["flag_off", "flag_on"])
async def test_recusa_por_json_invalido_com_header(tmp_path, flag):
    victim = "s-vitima-json"
    sched, rec, hot, idx, cfg = _persistida(tmp_path, victim)
    app = _app(tmp_path, sched, cfg, flag=flag)

    class _ReqInvalido:
        def __init__(self):
            self.headers = {"x-session-id": victim, "x-no-kv-persist": "1"}

        def get(self, key, default=None):
            return default

        async def read(self):
            return b"{"

    resp = await app.chat(_ReqInvalido())
    assert resp.status == 400
    if flag:
        assert app.kv_privacy.session(victim) is True
        assert _purgada(tmp_path, sched, rec)
    else:
        assert app.kv_privacy.session(victim) is False
        assert _intacta(tmp_path, sched, rec, victim)


# -- recusas depois do parse -------------------------------------------------------------
@pytest.mark.parametrize("flag", [False, True], ids=["flag_off", "flag_on"])
async def test_recusa_de_setup_indisponivel_com_header(tmp_path, flag):
    victim = "s-vitima-setup"
    sched, rec, hot, idx, cfg = _persistida(tmp_path, victim)
    app = _app(tmp_path, sched, cfg, flag=flag, produto="35b")
    req = _Req({"x-session-id": victim, "x-no-kv-persist": "1"})
    resp = await app._chat_scheduled(req, b"{}", {}, _info(model="qwen3.6-35b"))
    assert resp.status == 503 and resp.headers.get("X-Pool-Reason") == "setup_unavailable"
    assert app.kv_privacy.session("hash-conv") is True      # hash marcado na hora
    if flag:
        assert app.kv_privacy.session(victim) is True
        assert _purgada(tmp_path, sched, rec)
    else:
        assert app.kv_privacy.session(victim) is False
        assert _intacta(tmp_path, sched, rec, victim)


@pytest.mark.parametrize("flag", [False, True], ids=["flag_off", "flag_on"])
async def test_recusa_por_fila_cheia_com_header(tmp_path, flag):
    victim = "s-vitima-fila"
    sched, rec, hot, idx, cfg = _persistida(tmp_path, victim)
    sched.cfg.max_queue_depth = 0
    app = _app(tmp_path, sched, cfg, flag=flag)
    req = _Req({"x-session-id": victim, "x-no-kv-persist": "1"})
    resp = await app._chat_scheduled(req, b"{}", {}, _info())
    assert resp.status == 503 and resp.headers.get("X-Pool-Reason") == "admission_refused"
    assert app.kv_privacy.session("hash-conv") is True
    if flag:
        assert app.kv_privacy.session(victim) is True
        assert _purgada(tmp_path, sched, rec)
    else:
        assert app.kv_privacy.session(victim) is False
        assert _intacta(tmp_path, sched, rec, victim)


@pytest.mark.parametrize("flag", [False, True], ids=["flag_off", "flag_on"])
async def test_recusa_por_contexto_com_header(tmp_path, flag):
    victim = "s-vitima-ctx"
    sched, rec, hot, idx, cfg = _persistida(tmp_path, victim)
    app = _app(tmp_path, sched, cfg, flag=flag)
    req = _Req({"x-session-id": victim, "x-no-kv-persist": "1"})
    resp = await app._chat_scheduled(req, b"{}", {}, _info(tokens=10 ** 9))
    assert resp.status == 503 and resp.headers.get("X-Pool-Reason") == "ctx_insufficient"
    assert app.kv_privacy.session("hash-conv") is True
    if flag:
        assert app.kv_privacy.session(victim) is True
        assert _purgada(tmp_path, sched, rec)
    else:
        assert app.kv_privacy.session(victim) is False
        assert _intacta(tmp_path, sched, rec, victim)


@pytest.mark.parametrize("flag", [False, True], ids=["flag_off", "flag_on"])
async def test_recusa_por_request_id_duplicado_com_header(tmp_path, flag):
    victim = "s-vitima-dup"
    sched, rec, hot, idx, cfg = _persistida(tmp_path, victim)
    sched._dispatched_ids["dup-1"] = sched.clock()
    app = _app(tmp_path, sched, cfg, flag=flag)
    req = _Req({"x-session-id": victim, "x-no-kv-persist": "1",
                "x-request-id": "dup-1"})
    resp = await app._chat_scheduled(req, b"{}", {}, _info())
    assert resp.status == 409
    assert app.kv_privacy.session("hash-conv") is True
    if flag:
        assert app.kv_privacy.session(victim) is True
        assert _purgada(tmp_path, sched, rec)
    else:
        assert app.kv_privacy.session(victim) is False
        assert _intacta(tmp_path, sched, rec, victim)


# -- recusa DURANTE a espera no submit: timeout e cancelamento --------------------------
async def _saturar(sched):
    held = []
    try:
        for i in range(4):
            held.append(await sched.submit(f"h-{i}", "27b", 100, 16))
    except BaseException:
        for lease in held:
            lease.release()
        raise
    return held


async def _espera_na_fila(sched, task):
    for _ in range(200):
        if len(sched.queue) == 1:
            return
        assert not task.done(), "pedido saiu da espera antes de enfileirar"
        await asyncio.sleep(0)
    raise AssertionError("pedido nao chegou a fila global")


async def _pedido_aguardando(app, victim):
    req = _Req({"x-session-id": victim, "x-no-kv-persist": "1"})
    return asyncio.create_task(app._chat_scheduled(req, b"{}", {}, _info()))


def _confere_espera(tmp_path, sched, rec, app, victim, flag):
    assert app.kv_privacy.session("hash-conv") is True
    if flag:
        assert app.kv_privacy.session(victim) is True
        assert _purgada(tmp_path, sched, rec)
    else:
        assert app.kv_privacy.session(victim) is False
        assert _intacta(tmp_path, sched, rec, victim)


@pytest.mark.parametrize("flag", [False, True], ids=["flag_off", "flag_on"])
async def test_recusa_por_timeout_na_fila_com_header(tmp_path, flag):
    victim = "s-vitima-timeout"
    sched, rec, hot, idx, cfg = _persistida(tmp_path, victim)
    sched.cfg.interactive_timeout_s = 0.1
    app = _app(tmp_path, sched, cfg, flag=flag)
    held = await _saturar(sched)
    try:
        task = await _pedido_aguardando(app, victim)
        await _espera_na_fila(sched, task)
        if not flag:
            assert rec.no_kv_persist is False   # ainda na espera: nao marcou
        sched.clock.__self__.t += 0.2
        resp = await asyncio.wait_for(task, timeout=5)
        assert resp.status == 503 and resp.headers.get("X-Pool-Reason") == "queue_timeout"
        _confere_espera(tmp_path, sched, rec, app, victim, flag)
    finally:
        for lease in held:
            lease.release()


@pytest.mark.parametrize("flag", [False, True], ids=["flag_off", "flag_on"])
async def test_recusa_por_cancelamento_na_fila_com_header(tmp_path, flag):
    victim = "s-vitima-cancel"
    sched, rec, hot, idx, cfg = _persistida(tmp_path, victim)
    app = _app(tmp_path, sched, cfg, flag=flag)
    held = await _saturar(sched)
    try:
        task = await _pedido_aguardando(app, victim)
        await _espera_na_fila(sched, task)
        if not flag:
            assert rec.no_kv_persist is False
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        _confere_espera(tmp_path, sched, rec, app, victim, flag)
    finally:
        for lease in held:
            lease.release()


# -- aceito: o id explicito so' e' marcado/purgo depois que o submit aceita ---------------
class _Lease:
    def __init__(self):
        self.board = "backend-au"
        self.slot = 0
        self.migrated = False
        self.cache_reuse_tokens = 0
        self.model = None
        self.released = False

    def release(self):
        self.released = True


class _SchedAceite:
    boards = {}

    def __init__(self, real, app, victim, rec, visto):
        self.real = real
        self.app = app
        self.victim = victim
        self.rec = rec
        self.visto = visto

    async def submit(self, *args, **kwargs):
        self.visto["defer"] = kwargs.get("defer_private_mark")
        self.visto["marcada_no_submit"] = self.app.kv_privacy.session(self.victim)
        self.visto["rec_no_submit"] = self.rec.v4_cold
        return _Lease()

    def mark_session_private(self, sid):
        self.real.mark_session_private(sid)

    def take_cold_lost(self, sid):
        return None


@pytest.mark.parametrize("flag", [False, True], ids=["flag_off", "flag_on"])
async def test_pedido_aceito_aplica_marca_e_purga_depois_do_submit(tmp_path, flag):
    victim = "s-vitima-ok"
    sched, rec, hot, idx, cfg = _persistida(tmp_path, victim)
    app = _app(tmp_path, sched, cfg, flag=flag)
    visto = {}
    sched_aceite = _SchedAceite(sched, app, victim, rec, visto)
    app.scheduler = sched_aceite
    st = types.SimpleNamespace(
        cfg=types.SimpleNamespace(name="backend-au", router=False, permit_wait="legacy"),
        modes=None, slot_busy=set(), slot_dirty=set(), slot_sid={}, slot_seq=0,
        slot_used={}, queued=0,
    )
    app.pool = types.SimpleNamespace(
        states={st.cfg.name: st},
        acquire=_sem_probe,
        release=lambda *_a, **_k: None,
        record_affinity=lambda *_a, **_k: None,
    )
    app.metrics = types.SimpleNamespace(decision=lambda *_a, **_k: None,
                                       request=lambda *_a, **_k: None)
    app.tiers = None
    app.contention = types.SimpleNamespace(enabled=lambda: False)

    async def _forward(*_a, **_k):
        return web.Response(text="ok"), "200", 0

    app._forward = _forward
    app._flush_dirty = _sem_probe

    info = _info()
    req = _Req({"x-session-id": victim, "x-no-kv-persist": "1"})
    assert app._note_private(req, victim, "hash-conv", private=True, info=info) is True
    resp, recusado = await app._dispatch_scheduled(
        req, b"{}", {}, info, product="27b", session_id=victim,
        prio=Priority.INTERACTIVE, req_id=None, exclude=set(), on_demand_wait=None,
        protected=True, seats=None, started=app.clock.now(), seat_cap=None, log_id="log-1",
    )
    assert resp.status == 200 and recusado == ""
    if flag:
        assert visto["defer"] is False
        assert visto["marcada_no_submit"] is True
        assert visto["rec_no_submit"] is None
    else:
        assert visto["defer"] is True
        assert visto["marcada_no_submit"] is False
        assert isinstance(visto["rec_no_submit"], dict)
    assert app.kv_privacy.session(victim) is True
    assert app.kv_privacy.session("hash-conv") is True
    assert _purgada(tmp_path, sched, rec)
    assert rec.no_kv_persist is True and rec.v4_snapshot is None and rec.v4_owner == ""

@pytest.mark.parametrize("flag", [False, True], ids=["flag_off", "flag_on"])
async def test_pedido_aceito_no_submit_real_continua_marcado(tmp_path, flag):
    victim = "s-vitima-ok-real"
    sched, rec, hot, idx, cfg = _persistida(tmp_path, victim)
    app = _app(tmp_path, sched, cfg, flag=flag)
    info = _info()
    req = _Req({"x-session-id": victim, "x-no-kv-persist": "1"})
    assert app._note_private(req, victim, "hash-conv", private=True, info=info) is True
    defer = getattr(info, "_private_pending", None) is not None
    assert defer is (not flag)
    lease = await sched.submit(victim, "27b", 100, 16, no_kv_persist=True,
                               defer_private_mark=defer)
    try:
        if not flag:
            # aceito mas a marca/purga do id explicito ainda nao rodou no submit
            assert rec.no_kv_persist is False and isinstance(rec.v4_cold, dict)
            app._apply_private_pending(info)
        assert app.kv_privacy.session(victim) is True
        assert app.kv_privacy.session("hash-conv") is True
        assert _purgada(tmp_path, sched, rec)
        assert rec.no_kv_persist is True and rec.v4_snapshot is None and rec.v4_owner == ""
    finally:
        lease.release()


# -- despacho MIGRADO de pedido privado: nenhum save/promote/restore no disco ------------
async def _submit_privado(sched, park, victim, *, defer, clock=None, prompt=20100):
    promovidas = []
    orig_promote = sched._vault_promote

    async def _espia_promote(*a, **k):
        promovidas.append(a[1:])
        return await orig_promote(*a, **k)

    sched._vault_promote = _espia_promote
    park.events.clear()
    if clock is None:
        lease = await asyncio.wait_for(sched.submit(
            victim, "27b", prompt, 64, no_kv_persist=True, defer_private_mark=defer), 5)
    else:
        task = asyncio.create_task(sched.submit(
            victim, "27b", prompt, 64, no_kv_persist=True, defer_private_mark=defer))
        await _espera_na_fila(sched, task)
        clock.t += 0.2
        lease = await asyncio.wait_for(task, 5)
    return lease, promovidas


def _confere_migracao_privada(lease, promovidas, park, trigger):
    assert lease.migration_result is not None
    assert lease.migration_result.plan.trigger == trigger
    assert lease.migration_result.outcome == MigrationOutcome.COLD_FALLBACK
    assert lease.migration_result.cold_fallback_reason == "no_kv_persist"
    assert [e for e in park.events if e and e[0] in ("save_v4", "restore_v4")] == []
    assert promovidas == []


@pytest.mark.parametrize("flag", [False, True], ids=["flag_off", "flag_on"])
async def test_privado_com_snapshot_e_saturacao_nao_restaura_do_cofre(tmp_path, flag):
    victim = "s-vitima-mig-hot"
    hot = _hotdir(tmp_path / "hot")
    sched, park, clock, cfg = _make(
        hot, index_dir=tmp_path / "idx",
        migration_saturation_wait_s=0.1, checkpoint_on_turn=True,
    )
    l1 = await sched.submit(victim, "27b", 20000, 64)
    await sched.complete_turn(l1, 20064)
    l1.release()
    rec = sched.vault.get(victim)
    assert rec.v4_snapshot is not None
    b0 = await sched.submit("other-0", "27b", 8192, 32)
    b1 = await sched.submit("other-1", "27b", 8192, 32)
    app = _app(tmp_path, sched, cfg, flag=flag)
    info = _info(tokens=20100)
    req = _Req({"x-session-id": victim, "x-no-kv-persist": "1"})
    assert app._note_private(req, victim, "hash-conv", private=True, info=info) is True
    defer = getattr(info, "_private_pending", None) is not None
    assert defer is (not flag)
    try:
        lease, promovidas = await _submit_privado(sched, park, victim, defer=defer, clock=clock)
        _confere_migracao_privada(lease, promovidas, park, MigrationTrigger.SATURATION)
        if not flag:
            assert rec.no_kv_persist is False
            app._apply_private_pending(info)
        assert app.kv_privacy.session(victim) is True
    finally:
        lease.release() if 'lease' in locals() else None
        b0.release(); b1.release()


@pytest.mark.parametrize("flag", [False, True], ids=["flag_off", "flag_on"])
async def test_privado_com_copia_fria_e_drain_nao_promove_nem_restaura(tmp_path, flag):
    victim = "s-vitima-mig-cold"
    sched, rec, hot, idx, cfg = _persistida(tmp_path, victim)
    assert isinstance(rec.v4_cold, dict)
    sched.boards["backend-au"].slot_sessions[0] = victim
    sched.set_board_draining("backend-au", True)
    app = _app(tmp_path, sched, cfg, flag=flag)
    info = _info(tokens=20100)
    req = _Req({"x-session-id": victim, "x-no-kv-persist": "1"})
    assert app._note_private(req, victim, "hash-conv", private=True, info=info) is True
    defer = getattr(info, "_private_pending", None) is not None
    assert defer is (not flag)
    park = sched.transport
    lease = None
    try:
        lease, promovidas = await _submit_privado(sched, park, victim, defer=defer)
        _confere_migracao_privada(lease, promovidas, park, MigrationTrigger.DRAIN)
        if not flag:
            assert rec.no_kv_persist is False
            assert isinstance(rec.v4_cold, dict)
            app._apply_private_pending(info)
        assert app.kv_privacy.session(victim) is True
    finally:
        if lease is not None:
            lease.release()


@pytest.mark.parametrize("flag", [False, True], ids=["flag_off", "flag_on"])
async def test_privado_migrado_allow_cold_false_recusa_e_execute_nao_faz_io(tmp_path, flag):
    victim = "s-vitima-mig-semcold"
    sched, rec, hot, idx, cfg = _persistida(tmp_path, victim)
    sched.boards["backend-au"].slot_sessions[0] = victim
    sched.set_board_draining("backend-au", True)
    app = _app(tmp_path, sched, cfg, flag=flag)
    info = _info(tokens=20100)
    req = _Req({"x-session-id": victim, "x-no-kv-persist": "1"})
    assert app._note_private(req, victim, "hash-conv", private=True, info=info) is True
    defer = getattr(info, "_private_pending", None) is not None
    assert defer is (not flag)
    park = sched.transport
    promovidas = []
    orig_promote = sched._vault_promote

    async def _espia_promote(*a, **k):
        promovidas.append(a[1:])
        return await orig_promote(*a, **k)

    sched._vault_promote = _espia_promote
    park.events.clear()
    with pytest.raises(MigrationRejected, match="no_kv_persist"):
        await sched.plan_migration(
            victim, "backend-a", MigrationTrigger.DRAIN,
            allow_cold_fallback=False, no_kv_persist=True,
        )
    forged = MigrationPlan(
        session_id=victim, product="27b", source_board="backend-au",
        target_board="backend-a", source_slot=0, target_slot=0,
        tokens=rec.tokens, trigger=MigrationTrigger.DRAIN, mode="warm_v4",
        compatibility=CompatibilityVerdict(True, "ok"),
    )
    res = await sched.execute_migration(forged, no_kv_persist=True)
    assert res.outcome == MigrationOutcome.COLD_FALLBACK
    assert res.cold_fallback_reason == "no_kv_persist"
    assert park.events == [] and promovidas == []
    if not flag:
        assert rec.no_kv_persist is False
