"""S3: laco `/pd`, classe por backend, boot_id, kill switch e shutdown."""
from __future__ import annotations

import asyncio

import aiohttp
import pytest
from aiohttp.test_utils import TestClient, TestServer

from bench.engine import FakeEngine
from bench.fakes import FakeClock
from conftest import be, make_cfg
from pool_proxy.app import App

BASE_DOC = {
    "effective_prompt_cap": 0, "boot_id": "b1", "n_decoding": 2,
    "n_prompting": 1, "oldest_prompt_wait_ms": 0.0,
    "itl_p50_ms": None, "itl_p99_ms": None, "itl_samples": 0,
    "itl_window_ms": None,
}


def _doc(**kw):
    return {**BASE_DOC, **kw}


def _posts(engine):
    return [c for c in engine.pd_calls if c["method"] == "POST"]


def _gets(engine):
    return [c for c in engine.pd_calls if c["method"] == "GET"]


@pytest.fixture
async def rig(tmp_path):
    feitos = []

    async def make(**pd):
        engine = await FakeEngine("a", tmp_path / "engine", latency=False).start()
        engine.pd_doc = _doc()
        cfg = make_cfg(
            [be(engine, np=2)],
            # timeout de parede folgado: o GET/POST e' local e instantaneo; 0.2 s
            # sob carga do portao produzia `timeout` em vez do resultado esperado.
            pd={"enabled": True, "tick_s": 60.0, "timeout_s": 5.0, **pd},
        )
        app = App(cfg, clock=FakeClock())
        app.session = aiohttp.ClientSession()
        feitos.append((engine, app))
        return engine, app

    yield make
    for engine, app in feitos:
        if getattr(app.pd, "_task", None) is not None:
            await app.pd.stop()
        if app.session is not None and not app.session.closed:
            await app.session.close()
        await engine.stop()


async def test_default_off_zero_chamadas_pd(rig):
    engine, app = await rig(enabled=False)
    assert app.pd.start() is None
    assert app.pd._task is None
    await app.pd.step()
    await app.pd.step()
    await app.pd.stop()
    assert engine.pd_calls == []
    assert app.pd.states["a"].last_reason == ""


async def test_lote_misto_gera_post_com_corpo_exato(rig, monkeypatch):
    engine, app = await rig()
    engine.pd_n_batch, engine.pd_n_ubatch = 2048, 512
    engine.pd_doc = _doc(effective_prompt_cap=0, n_decoding=2, n_prompting=1)
    app.pool.states["a"].cfg.key_env = "PD_LOOP_KEY"
    monkeypatch.setenv("PD_LOOP_KEY", "segredo-loop")
    await app.pd.step()
    posts = _posts(engine)
    assert len(posts) == 1
    assert posts[0]["path"] == "/pd"
    assert posts[0]["body"] == {"mode": "static", "share": 0, "max_prompt_tok": 512}
    assert type(posts[0]["body"]["share"]) is int
    assert posts[0]["headers"]["Authorization"] == "Bearer segredo-loop"
    assert _gets(engine)[0]["headers"]["Authorization"] == "Bearer segredo-loop"
    st = app.pd.states["a"]
    assert st.last_class == "lote"
    assert st.last_target == 512 and st.last_reason == "medida_ausente_fallback"
    assert st.posts["aplicado"] == 1 and st.decisions[("lote", "medida_ausente_fallback")] == 1
    # proximo GET ja' ve effective_prompt_cap=512; fallback 512 == efetivo => sem POST
    await app.pd.step()
    assert len(_posts(engine)) == 1
    assert app.pd.states["a"].last_effective_cap == 512
    assert app.pd.states["a"].last_reason == "medida_ausente_fallback"


async def test_interativo_presente_desce_e_lote_puro_usa_alvo_500(rig):
    engine, app = await rig()
    engine.pd_n_batch, engine.pd_n_ubatch = 2048, 512
    engine.pd_doc = _doc(effective_prompt_cap=1024, boot_id="b1",
                         n_decoding=2, n_prompting=1, itl_samples=10,
                         itl_p50_ms=100.0, itl_p99_ms=200.0, itl_window_ms=1000.0)
    st_pool = app.pool.states["a"]
    st_pool.pd_active["interativo"] = 1
    await app.pd.step()
    assert app.pd.states["a"].last_class == "interativo"
    assert app.pd.states["a"].last_reason == "acima_alvo"
    assert app.pd.states["a"].last_target == 768
    assert _posts(engine)[-1]["body"]["max_prompt_tok"] == 768
    # sem interativo presente: lote puro; ITL 500 fica na faixa morta de 500 (+-25%)
    st_pool.pd_active["interativo"] = 0
    engine.pd_doc = _doc(effective_prompt_cap=1024, boot_id="b1",
                         n_decoding=2, n_prompting=1, itl_samples=10,
                         itl_p50_ms=250.0, itl_p99_ms=500.0, itl_window_ms=1000.0)
    antes = len(_posts(engine))
    await app.pd.step()
    assert app.pd.states["a"].last_class == "lote"
    assert len(_posts(engine)) == antes
    assert app.pd.states["a"].last_target == 1024
    assert app.pd.states["a"].last_reason == "sem_mudanca"


async def test_pool_acquire_release_conta_classe_por_backend(rig):
    _engine, app = await rig()
    pool, st = app.pool, app.pool.states["a"]
    assert app.pd.classe(st) == "lote"
    permit = await pool.acquire(st, classe="interativo")
    assert st.pd_active == {"interativo": 1, "lote": 0}
    assert app.pd.classe(st) == "interativo"
    pool.release(permit, None)
    assert st.pd_active == {"interativo": 0, "lote": 0}
    permit = await pool.acquire(st, classe="lote")
    assert st.pd_active == {"interativo": 0, "lote": 1}
    assert app.pd.classe(st) == "lote"
    pool.release(permit, None, low=True)
    assert st.pd_active == {"interativo": 0, "lote": 0}
    # acquire que estoura volta o contador (nao vaza presenca interativa)
    st.sem = asyncio.Semaphore(0)
    with pytest.raises(Exception):
        await pool.acquire(st, timeout_s=0.01, classe="interativo")
    assert st.pd_active == {"interativo": 0, "lote": 0}


async def test_quarentena_devolve_permit_e_classe(rig):
    """A classe viaja com o permit: quarentena e release devolvem a classe certa."""
    _engine, app = await rig()
    pool, st = app.pool, app.pool.states["a"]
    permit = await pool.acquire(st, classe="interativo")
    assert st.pd_active == {"interativo": 1, "lote": 0}
    app.cold_handoff.retain_quarantine(st, "q.handoff", [permit], [], None)
    (hold_key,) = app.cold_handoff._quarantined_holds
    assert st.inflight == 1 and st.handoff_busy
    app.cold_handoff._release_quarantined(hold_key)
    assert st.inflight == 0 and st.sem._value == st.cfg.np
    assert st.pd_active == {"interativo": 0, "lote": 0}
    assert app.pd.classe(st) == "lote"


async def test_quarentena_preserva_classe_do_permit_lote(rig):
    """Repro: np=2 com interativo+lote; quarentena/release do lote nao toca interativo."""
    _engine, app = await rig()
    pool, st = app.pool, app.pool.states["a"]
    p_int = await pool.acquire(st, classe="interativo")
    p_lote = await pool.acquire(st, classe="lote")
    assert st.pd_active == {"interativo": 1, "lote": 1}
    app.cold_handoff.retain_quarantine(st, "q-lote.handoff", [p_lote], [], None)
    assert st.pd_active == {"interativo": 1, "lote": 1}
    (hold_key,) = app.cold_handoff._quarantined_holds
    app.cold_handoff._release_quarantined(hold_key)
    assert st.pd_active == {"interativo": 1, "lote": 0}
    assert st.inflight == 1 and st.sem._value == 1
    pool.release(p_int, None)
    assert st.pd_active == {"interativo": 0, "lote": 0}
    assert st.inflight == 0 and st.sem._value == 2


async def test_swap35_close_permit_direto_nao_mexe_pd_active(rig, monkeypatch):
    """Caminho direto swap35._close: permit sem classe nao adivinha pd_active."""
    _engine, app = await rig()
    pool_st = st = app.pool.states["a"]
    await pool_st.sem.acquire()
    pool_st.inflight += 1
    permit = app.pool.new_permit(st)
    st.pd_active["interativo"] = 1
    st.pd_active["lote"] = 1

    class _Ctl:
        async def call(self, *a, **kw):
            return {"ok": True}

    async def _health():
        return None

    monkeypatch.setattr(app.swap35, "ctl", _Ctl())
    monkeypatch.setattr(app.swap35, "_refresh_source_health", _health)
    monkeypatch.setattr(app.swap35, "_finish", lambda: None)
    await app.swap35._close("tok", "abort", "s35.handoff", [permit], st)
    assert pool_st.inflight == 0 and pool_st.sem._value == pool_st.cfg.np
    assert pool_st.pd_active == {"interativo": 1, "lote": 1}


async def test_swap35_abort_permit_direto_nao_mexe_pd_active(rig, monkeypatch):
    """Caminho direto swap35._run (finally abort): idem, sem heuristica."""
    _engine, app = await rig()
    st = app.pool.states["a"]
    st.pd_active["interativo"] = 1
    st.pd_active["lote"] = 1

    async def _flush(*a, **kw):
        raise RuntimeError("falha antes de abrir a janela")

    monkeypatch.setattr(app, "_flush_dirty", _flush)
    await app.swap35._run(None, b"", {}, None, st, st, None)
    assert st.inflight == 0 and st.sem._value == st.cfg.np
    assert st.pd_active == {"interativo": 1, "lote": 1}


async def test_nontext_release_direto_nao_mexe_pd_active():
    """Caminho direto nontext.py: release com low=True nao adivinha classe."""
    import types
    from aiohttp import web
    from pool_proxy.config import from_dict
    from pool_proxy.nontext import NonText
    from pool_proxy.routing.pool import Pool

    cfg = from_dict({
        "backends": [{"name": "a", "url": "http://127.0.0.1:1", "np": 1}],
        "settings": {"nontext_enabled": True,
                     "nontext_routes": {"m": {"backend": "a", "model": "m",
                                              "route": "/v1/embeddings",
                                              "upstream": "/v1/embeddings"}},
                     "nontext_max_queue": 1, "nontext_wait_s": 0.2, "low_idle_s": 0.0},
    })
    pool = Pool(cfg)
    st = pool.states["a"]
    st.cfg.nontext_modes = ["modo"]
    class _Dem:
        def __contains__(self, item):
            return True

    st.modes = types.SimpleNamespace(
        known={"m"}, mode_for=lambda _m: "modo", low_switch_possible=lambda _m: True,
        record_low=lambda _m: [None, None, True], _low_demand=_Dem(),
        try_enter_low=lambda _m: types.SimpleNamespace(release=lambda: None))
    st.healthy = True
    st.idle_since = 0.0
    st.pd_active = {"interativo": 1, "lote": 1}

    async def forward(*a, **kw):
        return web.Response(text="ok"), 200, None

    app = types.SimpleNamespace(cfg=cfg, _started=True, tier_worker=None,
                                pool=pool, _forward=forward)

    class Req:
        headers = {}
        path = "/v1/embeddings"

        async def json(self):
            return {"model": "m"}

    reply = await NonText(app).handle(Req())
    assert reply.status == 200
    assert st.inflight == 0 and st.sem._value == st.cfg.np
    assert st.pd_active == {"interativo": 1, "lote": 1}


async def test_contention_defer_owned_release_direto_nao_mexe_pd_active():
    """Caminho direto contention.py (release callback): sem classe nao adivinha."""
    import types
    from pool_proxy.config import from_dict
    from pool_proxy.contention import ContentionHandoff
    from pool_proxy.routing.pool import Pool

    cfg = from_dict({"backends": [{"name": "a", "url": "http://127.0.0.1:1", "np": 2}]})
    pool = Pool(cfg)
    st = pool.states["a"]
    await st.sem.acquire()
    st.inflight += 1
    st.pd_active = {"interativo": 1, "lote": 1}
    cold = types.SimpleNamespace(client_for_st=lambda _st: None,
                                 _refresh_backend_busy=lambda _st: None)
    ch = ContentionHandoff(types.SimpleNamespace(cfg=cfg, pool=pool, cold_handoff=cold))
    callbacks = []

    class _Postsaves:
        async def defer(self, request, response, st, info, slot, release, owned_permits=1):
            callbacks.append((release, owned_permits))
            return True

    ch.postsaves = _Postsaves()
    held, leases = [st], []
    assert await ch.defer_owned(None, None, st, None, 0, held, leases) is True
    assert held == [] and callbacks[0][1] == 1
    callbacks[0][0]()
    assert st.inflight == 0 and st.sem._value == st.cfg.np
    assert st.pd_active == {"interativo": 1, "lote": 1}



@pytest.mark.parametrize("status", [501, 404, 405])
async def test_status_sem_suporte_e_noop_com_recheck(rig, status):
    engine, app = await rig(recheck_s=300.0)
    engine.pd_get_status = status
    engine.pd_n_batch, engine.pd_n_ubatch = 2048, 512
    await app.pd.step()
    assert _posts(engine) == []
    st = app.pd.states["a"]
    assert st.supported is False and st.last_reason == "sem_suporte"
    assert len(_gets(engine)) == 1
    await app.pd.step()
    assert len(_gets(engine)) == 1 and _posts(engine) == []
    # recheck apos recheck_s
    app.clock.t += 301.0
    engine.pd_get_status = 200
    app.pool.states["a"].pd_active["interativo"] = 1
    await app.pd.step()
    assert len(_gets(engine)) == 2
    assert app.pd.states["a"].supported is True
    assert len(_posts(engine)) == 1 and _posts(engine)[0]["body"]["max_prompt_tok"] == 128


async def test_transicao_de_saude_down_para_ok_reproba_unsupported(rig):
    engine, app = await rig(recheck_s=300.0)
    engine.pd_get_status = 501
    await app.pd.step()
    assert len(_gets(engine)) == 1
    st = app.pool.states["a"]
    st.healthy = False
    await app.pd.step()
    st.healthy = True
    engine.pd_get_status = 200
    engine.pd_n_batch, engine.pd_n_ubatch = 2048, 512
    await app.pd.step()
    assert len(_gets(engine)) == 2
    assert app.pd.states["a"].supported is True


async def test_corpo_invalido_e_outros_status_nao_postam(rig):
    engine, app = await rig()
    engine.pd_n_batch, engine.pd_n_ubatch = 2048, 512
    engine.pd_bad_body = True
    await app.pd.step()
    assert _posts(engine) == []
    assert app.pd.states["a"].last_reason == "resposta_invalida"
    # corpo invalido continua consultando GET no proximo tick (nao e' unsupported)
    await app.pd.step()
    assert len(_gets(engine)) == 2 and _posts(engine) == []
    engine.pd_bad_body = False
    engine.pd_get_status = 500
    await app.pd.step()
    assert app.pd.states["a"].last_reason == "http_500" and _posts(engine) == []


async def test_boot_id_novo_reaplica_mesmo_sem_mudar_valor(rig):
    engine, app = await rig()
    engine.pd_n_batch, engine.pd_n_ubatch = 2048, 512
    engine.pd_doc = _doc(effective_prompt_cap=0, boot_id="b1")
    app.pool.states["a"].pd_active["interativo"] = 1
    await app.pd.step()
    assert _posts(engine)[-1]["body"]["max_prompt_tok"] == 128
    assert app.pd.states["a"].last_boot_id == "b1"
    await app.pd.step()
    assert len(_posts(engine)) == 1
    # reinicio da engine: boot_id novo com o MESMO effective_prompt_cap=128
    engine.pd_doc["boot_id"] = "b2"
    await app.pd.step()
    posts = _posts(engine)
    assert len(posts) == 2 and posts[-1]["body"]["max_prompt_tok"] == 128
    assert app.pd.states["a"].last_boot_id == "b2"
    assert app.pd.states["a"].last_effective_cap == 128


async def test_limites_get_ou_config_sem_fonte_nao_posta(rig, tmp_path):
    engine, app = await rig()
    engine.pd_doc = _doc(effective_prompt_cap=0, boot_id="b1")
    app.pool.states["a"].pd_active["interativo"] = 1
    await app.pd.step()
    assert _posts(engine) == []
    st = app.pd.states["a"]
    assert st.last_reason == "sem_limites" and st.last_boot_id is None
    # configura por backend: usa config quando o GET nao traz os campos
    engine2 = await FakeEngine("b", tmp_path / "engine-b", latency=False).start()
    engine2.pd_doc = _doc(effective_prompt_cap=0, boot_id="b1")
    cfg = make_cfg([be(engine2, np=2)], pd={
        "enabled": True, "tick_s": 60.0, "timeout_s": 5.0,
        "limites": {"b": {"n_batch": 2048, "n_ubatch": 512}}})
    app2 = App(cfg, clock=FakeClock())
    app2.session = aiohttp.ClientSession()
    try:
        app2.pool.states["b"].pd_active["interativo"] = 1
        await app2.pd.step()
        assert _posts(engine2)[-1]["body"]["max_prompt_tok"] == 128
    finally:
        await app2.pd.stop()
        await app2.session.close()
        await engine2.stop()
    # GET com campos novos vence a config
    engine.pd_n_batch, engine.pd_n_ubatch = 1024, 256
    app.pool.states["a"].pd_active["interativo"] = 1
    await app.pd.step()
    assert _posts(engine)[-1]["body"]["max_prompt_tok"] == 64


async def test_kill_file_reset_0_uma_vez_e_para_chamadas(rig, tmp_path):
    kill = tmp_path / "pd.disabled"
    engine, app = await rig(kill_file=str(kill))
    engine.pd_n_batch, engine.pd_n_ubatch = 2048, 512
    engine.pd_doc = _doc(effective_prompt_cap=0, boot_id="b1")
    st_pool = app.pool.states["a"]
    st_pool.pd_active["interativo"] = 1
    await app.pd.step()
    assert len(_posts(engine)) == 1
    kill.write_text("1", encoding="utf-8")
    await app.pd.step()
    posts = _posts(engine)
    assert len(posts) == 2 and posts[-1]["body"]["max_prompt_tok"] == 0
    assert app.pd.states["a"].last_reason == "kill_file"
    total = len(engine.pd_calls)
    await app.pd.step()
    await app.pd.step()
    assert len(engine.pd_calls) == total
    # shutdown depois do reset do kill nao repete POST 0
    await app.pd.stop()
    assert sum(1 for c in _posts(engine) if c["body"]["max_prompt_tok"] == 0) == 1


async def test_flag_desabilitada_em_runtime_reseta_uma_vez(rig):
    engine, app = await rig()
    engine.pd_n_batch, engine.pd_n_ubatch = 2048, 512
    engine.pd_doc = _doc(effective_prompt_cap=0, boot_id="b1")
    app.pool.states["a"].pd_active["interativo"] = 1
    await app.pd.step()
    assert len(_posts(engine)) == 1
    app.cfg.settings.pd.enabled = False
    await app.pd.step()
    posts = _posts(engine)
    assert len(posts) == 2 and posts[-1]["body"]["max_prompt_tok"] == 0
    total = len(engine.pd_calls)
    await app.pd.step()
    assert len(engine.pd_calls) == total


async def test_post_400_rejeitado_nao_reenvia_mesmo_corpo(rig):
    engine, app = await rig()
    engine.pd_n_batch, engine.pd_n_ubatch = 2048, 512
    engine.pd_doc = _doc(effective_prompt_cap=1024, boot_id="b1",
                         n_decoding=2, n_prompting=1, itl_samples=10,
                         itl_p50_ms=100.0, itl_p99_ms=200.0, itl_window_ms=1000.0)
    engine.pd_post_status = 400
    app.pool.states["a"].pd_active["interativo"] = 1
    await app.pd.step()
    assert len(_posts(engine)) == 1
    assert app.pd.states["a"].last_reason == "rejeitado"
    assert app.pd.states["a"].posts["rejeitado"] == 1
    await app.pd.step()
    assert len(_posts(engine)) == 1
    engine.pd_doc["boot_id"] = "b2"
    await app.pd.step()
    assert len(_posts(engine)) == 2
    assert app.pd.states["a"].posts["rejeitado"] == 2


async def test_post_erro_nao_derruba_laco(rig):
    engine, app = await rig()
    engine.pd_n_batch, engine.pd_n_ubatch = 2048, 512
    engine.pd_doc = _doc(effective_prompt_cap=0, boot_id="b1")
    engine.pd_post_status = 500
    app.pool.states["a"].pd_active["interativo"] = 1
    await app.pd.step()
    assert app.pd.states["a"].posts["erro"] == 1
    assert app.pd.states["a"].last_reason == "post_http_500"
    engine.pd_post_status = 200
    await app.pd.step()
    assert _posts(engine)[-1]["body"]["max_prompt_tok"] == 128


async def test_router_e_overflow_ignorados(rig, tmp_path):
    engine_a, app = await rig()
    extras = []
    for nome in ("r", "o"):
        eng = await FakeEngine(nome, tmp_path / f"engine-{nome}", latency=False).start()
        extras.append(eng)
    # acrescenta os dois backends ao pool/controller manualmente (router/overflow)
    from pool_proxy.config import BackendCfg
    from pool_proxy.routing.pool import BackendState
    from pool_proxy.pd import PdBackendState
    for nome, cfg_kw, motivo in (("r", {"router": True}, "router_nao_suportado"),
                                 ("o", {"overflow": True}, "overflow_ignorado")):
        cfg_b = BackendCfg(name=nome, url=extras[0 if nome == "r" else 1].url, **cfg_kw)
        st_b = BackendState(cfg_b, 10.0)
        app.pool.states[nome] = st_b
        app.pd.states[nome] = PdBackendState(supported=True,
                                             last_healthy=bool(st_b.healthy))
    try:
        engine_a.pd_n_batch, engine_a.pd_n_ubatch = 2048, 512
        await app.pd.step()
        assert extras[0].pd_calls == [] and extras[1].pd_calls == []
        assert app.pd.states["r"].last_reason == "router_nao_suportado"
        assert app.pd.states["o"].last_reason == "overflow_ignorado"
        assert app.pd.states["r"].supported is False
    finally:
        for eng in extras:
            await eng.stop()


async def test_timeout_nao_derruba_laco(rig):
    engine, app = await rig(timeout_s=0.05, tick_s=0.02)
    engine.pd_n_batch, engine.pd_n_ubatch = 2048, 512
    engine.pd_delay = 0.5
    app.pd.start()
    try:
        for _ in range(100):
            if app.pd.states["a"].last_reason == "timeout":
                break
            await asyncio.sleep(0.01)
        assert app.pd.states["a"].last_reason == "timeout"
        assert app.pd._task is not None and not app.pd._task.done()
        assert _posts(engine) == []
        engine.pd_delay = 0.0
        app.pool.states["a"].pd_active["interativo"] = 1
        for _ in range(100):
            if app.pd.states["a"].posts.get("aplicado"):
                break
            await asyncio.sleep(0.01)
        assert app.pd.states["a"].posts.get("aplicado") == 1
    finally:
        await app.pd.stop()
    assert app.pd._task is None


async def test_timeout_pd_nao_afeta_pedido_chat(tmp_path):
    engine = await FakeEngine("a", tmp_path / "engine-chat", latency=False).start()
    engine.pd_doc = _doc()
    engine.pd_delay = 0.5
    cfg = make_cfg(
        [be(engine, np=1)],
        probe_enabled=False, health_interval_s=3600, start_timeout_s=5,
        pd={"enabled": True, "tick_s": 0.02, "timeout_s": 0.05},
    )
    app = App(cfg, clock=FakeClock())
    try:
        async with TestClient(TestServer(app.build())) as client:
            reply = await asyncio.wait_for(
                client.post("/v1/chat/completions",
                            json={"model": "pool", "max_tokens": 4,
                                  "messages": [{"role": "user", "content": "oi"}]}),
                timeout=2.0,
            )
            assert reply.status == 200, await reply.text()
            assert app.pd is not None and app.pd._task is not None
            assert not app.pd._task.done()
    finally:
        await engine.stop()


async def test_shutdown_cancela_e_reseta_0_uma_vez_via_app_stop(rig):
    engine, app = await rig()
    engine.pd_n_batch, engine.pd_n_ubatch = 2048, 512
    engine.pd_doc = _doc(effective_prompt_cap=0, boot_id="b1")
    app.pool.states["a"].pd_active["interativo"] = 1
    await app.pd.step()
    assert len(_posts(engine)) == 1
    app.pd.start()
    assert app.pd._task is not None
    await app._stop(None)
    assert app.pd._task is None
    posts = _posts(engine)
    assert len(posts) == 2 and posts[-1]["body"]["max_prompt_tok"] == 0
    total = len(engine.pd_calls)
    await app.pd.stop()
    assert len(engine.pd_calls) == total


async def test_share_por_classe_vai_no_post_junto_do_teto(rig):
    engine, app = await rig(share={"lote": 25})
    engine.pd_n_batch, engine.pd_n_ubatch = 2048, 512
    engine.pd_doc = _doc(effective_prompt_cap=0, n_decoding=2, n_prompting=1)
    await app.pd.step()
    assert _posts(engine)[-1]["body"] == {"mode": "static", "share": 25,
                                         "max_prompt_tok": 512}
    assert type(_posts(engine)[-1]["body"]["share"]) is int
    assert app.pd.states["a"].applied_share == 25.0
    # classe interativo usa o share dela; share diferente no mesmo teto reaplica
    app.pool.states["a"].pd_active["interativo"] = 1
    app.cfg.settings.pd.share = {"interativo": 10, "lote": 25}
    engine.pd_doc = _doc(effective_prompt_cap=512, n_decoding=2, n_prompting=1,
                         itl_samples=10, itl_p50_ms=150.0, itl_p99_ms=150.0,
                         itl_window_ms=1000.0)
    await app.pd.step()
    posts = _posts(engine)
    assert len(posts) == 2 and posts[-1]["body"]["share"] == 10
    assert type(posts[-1]["body"]["share"]) is int
    assert posts[-1]["body"]["max_prompt_tok"] == 512


async def test_share_aplicado_mesmo_sem_mudar_teto(rig):
    engine, app = await rig(share={"interativo": 25})
    engine.pd_n_batch, engine.pd_n_ubatch = 2048, 512
    engine.pd_doc = _doc(effective_prompt_cap=0, n_decoding=2, n_prompting=1,
                         itl_samples=10, itl_p50_ms=100.0, itl_p99_ms=100.0,
                         itl_window_ms=1000.0)
    app.pool.states["a"].pd_active["interativo"] = 1
    await app.pd.step()
    posts = _posts(engine)
    assert len(posts) == 1
    assert posts[-1]["body"] == {"mode": "static", "share": 25, "max_prompt_tok": 0}
    assert type(posts[-1]["body"]["share"]) is int
    await app.pd.step()
    assert len(_posts(engine)) == 1  # share ja' aplicado: nao repete


async def test_share_sem_lote_misto_nao_muda_nada(rig):
    engine, app = await rig(share={"lote": 25})
    engine.pd_n_batch, engine.pd_n_ubatch = 2048, 512
    for doc in (_doc(effective_prompt_cap=0, n_decoding=0, n_prompting=1),
                _doc(effective_prompt_cap=0, n_decoding=2048, n_prompting=1)):
        engine.pd_doc = doc
        await app.pd.step()
    assert _posts(engine) == []
    assert app.pd.states["a"].applied_share == 0.0


async def test_share_400_nao_reenvia_e_boot_id_reaplica(rig):
    engine, app = await rig(share={"lote": 25})
    engine.pd_n_batch, engine.pd_n_ubatch = 2048, 512
    engine.pd_doc = _doc(effective_prompt_cap=0, n_decoding=2, n_prompting=1)
    engine.pd_post_status = 400
    await app.pd.step()
    assert len(_posts(engine)) == 1
    assert _posts(engine)[0]["body"] == {"mode": "static", "share": 25,
                                         "max_prompt_tok": 512}
    assert type(_posts(engine)[0]["body"]["share"]) is int
    await app.pd.step()
    assert len(_posts(engine)) == 1  # 400 do mesmo corpo nao e' reenviado
    assert app.pd.states["a"].applied_share == 0.0
    engine.pd_post_status = 200
    engine.pd_doc["boot_id"] = "b2"
    await app.pd.step()
    posts = _posts(engine)
    assert len(posts) == 2
    assert posts[-1]["body"] == {"mode": "static", "share": 25,
                                 "max_prompt_tok": 512}
    assert app.pd.states["a"].applied_share == 25.0


async def test_kill_file_zera_teto_e_share(rig, tmp_path):
    kill = tmp_path / "pd.disabled"
    engine, app = await rig(kill_file=str(kill), share={"lote": 25})
    engine.pd_n_batch, engine.pd_n_ubatch = 2048, 512
    engine.pd_doc = _doc(effective_prompt_cap=0, n_decoding=2, n_prompting=1)
    await app.pd.step()
    assert _posts(engine)[-1]["body"] == {"mode": "static", "share": 25,
                                         "max_prompt_tok": 512}
    kill.write_text("1", encoding="utf-8")
    await app.pd.step()
    posts = _posts(engine)
    assert len(posts) == 2
    assert posts[-1]["body"] == {"mode": "static", "share": 0, "max_prompt_tok": 0}
    st = app.pd.states["a"]
    assert st.applied == 0 and st.applied_share == 0.0
    total = len(engine.pd_calls)
    await app.pd.step()
    assert len(engine.pd_calls) == total


async def test_kill_file_reseta_quando_so_share_foi_aplicado(rig, tmp_path):
    kill = tmp_path / "pd.disabled"
    engine, app = await rig(kill_file=str(kill), share={"interativo": 25})
    engine.pd_n_batch, engine.pd_n_ubatch = 2048, 512
    engine.pd_doc = _doc(effective_prompt_cap=0, n_decoding=2, n_prompting=1,
                         itl_samples=10, itl_p50_ms=100.0, itl_p99_ms=100.0,
                         itl_window_ms=1000.0)
    app.pool.states["a"].pd_active["interativo"] = 1
    await app.pd.step()
    assert _posts(engine)[-1]["body"] == {"mode": "static", "share": 25,
                                         "max_prompt_tok": 0}
    kill.write_text("1", encoding="utf-8")
    await app.pd.step()
    posts = _posts(engine)
    assert len(posts) == 2
    assert posts[-1]["body"] == {"mode": "static", "share": 0, "max_prompt_tok": 0}

async def test_boot_novo_falha_post_nao_consome_boot_e_retenta(rig):
    """Repro: boot_id novo + POST 500 nao pode consumir o boot nem manter applied antigo."""
    engine, app = await rig(share={"lote": 25})
    engine.pd_n_batch, engine.pd_n_ubatch = 2048, 512
    engine.pd_doc = _doc(effective_prompt_cap=0, n_decoding=2, n_prompting=1,
                         itl_samples=10, itl_p50_ms=100.0, itl_p99_ms=100.0,
                         itl_window_ms=1000.0)
    await app.pd.step()
    st = app.pd.states["a"]
    assert _posts(engine)[-1]["body"] == {"mode": "static", "share": 25,
                                         "max_prompt_tok": 0}
    assert st.last_boot_id == "b1" and st.applied_share == 25.0
    engine.pd_doc["boot_id"] = "b2"
    engine.pd_post_status = 500
    await app.pd.step()
    assert len(_posts(engine)) == 2
    assert st.last_boot_id == "b1"
    assert st.applied == 0 and st.applied_share == 0.0
    engine.pd_post_status = 200
    await app.pd.step()
    posts = _posts(engine)
    assert len(posts) == 3
    assert posts[-1]["body"] == {"mode": "static", "share": 25, "max_prompt_tok": 0}
    assert st.last_boot_id == "b2" and st.applied_share == 25.0
    await app.pd.step()
    assert len(_posts(engine)) == 3


async def test_boot_novo_sem_limites_nao_consome_boot_e_aplica_depois(rig):
    """1o GET pos-boot sem n_batch/n_ubatch nao consome o boot; volta a POSTar depois."""
    engine, app = await rig(share={"lote": 25})
    engine.pd_n_batch, engine.pd_n_ubatch = 2048, 512
    engine.pd_doc = _doc(effective_prompt_cap=0, n_decoding=2, n_prompting=1,
                         itl_samples=10, itl_p50_ms=100.0, itl_p99_ms=100.0,
                         itl_window_ms=1000.0)
    await app.pd.step()
    st = app.pd.states["a"]
    assert len(_posts(engine)) == 1 and st.last_boot_id == "b1"
    assert st.applied_share == 25.0
    engine.pd_doc["boot_id"] = "b2"
    engine.pd_n_batch = engine.pd_n_ubatch = None
    await app.pd.step()
    assert len(_posts(engine)) == 1
    assert st.last_reason == "sem_limites"
    assert st.last_boot_id == "b1"
    assert st.applied == 0 and st.applied_share == 0.0
    engine.pd_n_batch, engine.pd_n_ubatch = 2048, 512
    await app.pd.step()
    posts = _posts(engine)
    assert len(posts) == 2
    assert posts[-1]["body"] == {"mode": "static", "share": 25, "max_prompt_tok": 0}
    assert st.last_boot_id == "b2" and st.applied_share == 25.0


async def test_kill_reset_apos_falha_de_post_no_boot_novo(rig, tmp_path):
    """Kill/reset continua saindo depois de falha de reapply (estado incerto)."""
    kill = tmp_path / "pd.disabled"
    engine, app = await rig(kill_file=str(kill), share={"lote": 25})
    engine.pd_n_batch, engine.pd_n_ubatch = 2048, 512
    engine.pd_doc = _doc(effective_prompt_cap=0, n_decoding=2, n_prompting=1,
                         itl_samples=10, itl_p50_ms=100.0, itl_p99_ms=100.0,
                         itl_window_ms=1000.0)
    await app.pd.step()
    st = app.pd.states["a"]
    assert len(_posts(engine)) == 1 and st.applied_share == 25.0
    engine.pd_doc["boot_id"] = "b2"
    engine.pd_post_status = 500
    await app.pd.step()
    assert st.last_boot_id == "b1" and st.applied_share == 0.0
    engine.pd_post_status = 200
    kill.write_text("1", encoding="utf-8")
    await app.pd.step()
    posts = _posts(engine)
    assert len(posts) == 3
    assert posts[-1]["body"] == {"mode": "static", "share": 0, "max_prompt_tok": 0}
    assert st.applied == 0 and st.applied_share == 0.0 and st.last_share == 0.0
    total = len(engine.pd_calls)
    await app.pd.step()
    assert len(engine.pd_calls) == total


async def test_boot_400_nao_reenvia_no_mesmo_boot_e_kill_reseta(rig, tmp_path):
    """400 no boot novo nao reenvia no mesmo boot; kill/reset ainda zera teto/share."""
    kill = tmp_path / "pd.disabled"
    engine, app = await rig(kill_file=str(kill), share={"lote": 25})
    engine.pd_n_batch, engine.pd_n_ubatch = 2048, 512
    engine.pd_doc = _doc(effective_prompt_cap=0, n_decoding=2, n_prompting=1,
                         itl_samples=10, itl_p50_ms=100.0, itl_p99_ms=100.0,
                         itl_window_ms=1000.0)
    await app.pd.step()
    st = app.pd.states["a"]
    assert len(_posts(engine)) == 1 and st.last_boot_id == "b1"
    engine.pd_doc["boot_id"] = "b2"
    engine.pd_post_status = 400
    await app.pd.step()
    assert len(_posts(engine)) == 2
    assert st.last_boot_id == "b1" and st.applied_share == 0.0
    assert st.last_reason == "rejeitado"
    await app.pd.step()
    assert len(_posts(engine)) == 2  # mesmo boot: 400 nao reenvia
    assert st.last_reason == "rejeitado"
    engine.pd_post_status = 200
    kill.write_text("1", encoding="utf-8")
    await app.pd.step()
    posts = _posts(engine)
    assert len(posts) == 3
    assert posts[-1]["body"] == {"mode": "static", "share": 0, "max_prompt_tok": 0}
    assert st.applied == 0 and st.applied_share == 0.0 and st.last_share == 0.0


@pytest.mark.parametrize("status", [404, 405, 501])
async def test_post_sem_suporte_marca_unsupported_e_para(rig, status):
    """POST 404/405/501 no modo estatico desliga o backend ate o recheck."""
    engine, app = await rig(recheck_s=300.0)
    engine.pd_n_batch, engine.pd_n_ubatch = 2048, 512
    engine.pd_doc = _doc(effective_prompt_cap=1024, boot_id="b1",
                         n_decoding=2, n_prompting=1, itl_samples=10,
                         itl_p50_ms=100.0, itl_p99_ms=200.0, itl_window_ms=1000.0)
    engine.pd_post_status = status
    app.pool.states["a"].pd_active["interativo"] = 1
    await app.pd.step()
    st = app.pd.states["a"]
    assert len(_posts(engine)) == 1
    assert st.supported is False and st.last_reason == "sem_suporte"
    # durante o recheck: nenhum GET/POST novo
    total = len(engine.pd_calls)
    await app.pd.step()
    assert len(engine.pd_calls) == total
