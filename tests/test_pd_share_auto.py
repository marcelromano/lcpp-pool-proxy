"""Share automatico do `/pd` (`mode: off|on|auto`) com histerese e fail-safe."""
from __future__ import annotations

import asyncio

import aiohttp
import pytest

from bench.engine import FakeEngine
from bench.fakes import FakeClock
from conftest import be, make_cfg
from pool_proxy.app import App

BASE_DOC = {
    "effective_prompt_cap": 0, "boot_id": "b1", "n_decoding": 2,
    "n_prompting": 0, "oldest_prompt_wait_ms": 0.0,
    "itl_p50_ms": None, "itl_p99_ms": None, "itl_samples": 0,
    "itl_window_ms": None,
}


def _doc(**kw):
    return {**BASE_DOC, **kw}


def _posts(engine):
    return [c for c in engine.pd_calls if c["method"] == "POST"]


class _PdGatedEngine(FakeEngine):
    """FakeEngine que registra a ordem `/pd` x chat e pode travar `/pd` no prefill."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.order: list[str] = []
        self.first_chat = asyncio.Event()
        self.chat_started: dict[int, asyncio.Event] = {}
        self.pd_release = asyncio.Event()
        self.pd_blocked = False
        self.pd_blocked_after_chat = 0
        self.pd_post_attempts = 0
        self._chat_no = 0

    async def wait_chat(self, number: int) -> None:
        while number not in self.chat_started:
            await asyncio.sleep(0)
        await asyncio.wait_for(self.chat_started[number].wait(), timeout=3)

    async def _chat(self, request):
        self._chat_no += 1
        self.chat_started.setdefault(self._chat_no, asyncio.Event()).set()
        self.order.append(f"chat{self._chat_no}")
        if self.pd_blocked_after_chat and self._chat_no >= self.pd_blocked_after_chat:
            self.pd_blocked = True
        if self._chat_no == 1:
            self.first_chat.set()
        return await super()._chat(request)

    async def pd_get_ep(self, request):
        if self.pd_blocked:
            await self.pd_release.wait()
        return await super().pd_get_ep(request)

    async def pd_post_ep(self, request):
        self.pd_post_attempts += 1
        if self.pd_blocked:
            await self.pd_release.wait()
        self.order.append("pd_post")
        return await super().pd_post_ep(request)


@pytest.fixture
async def rig(tmp_path):
    feitos = []

    async def make(**pd):
        engine = await FakeEngine("a", tmp_path / "engine", latency=False).start()
        engine.pd_doc = _doc()
        clock = FakeClock()
        cfg = make_cfg(
            [be(engine, np=2)],
            pd={"enabled": True, "tick_s": 60.0, "timeout_s": 5.0, **pd},
        )
        app = App(cfg, clock=clock)
        app.session = aiohttp.ClientSession()
        feitos.append((engine, app))
        return engine, app, clock

    yield make
    for engine, app in feitos:
        if getattr(app.pd, "_task", None) is not None:
            await app.pd.stop()
        if app.session is not None and not app.session.closed:
            await app.session.close()
        await engine.stop()


async def test_mode_off_nao_liga_share(rig):
    engine, app, _clock = await rig(mode="off")
    engine.pd_doc = _doc(n_decoding=2, n_prompting=1, prompt_tokens=16384)
    await app.pd.step()
    assert _posts(engine) == []
    st = app.pd.states["a"]
    assert st.share_on_active is False
    assert st.applied_share == 0.0


async def test_mode_on_aplica_share_on(rig):
    engine, app, _clock = await rig(mode="on")
    await app.pd.step()
    posts = _posts(engine)
    assert len(posts) == 1
    assert posts[0]["body"] == {"mode": "static", "share": 25, "max_prompt_tok": 0}
    assert type(posts[0]["body"]["share"]) is int
    st = app.pd.states["a"]
    assert st.share_on_active is True
    assert st.applied_share == 25.0
    assert st.on_since is not None
    assert app.metrics.pd_switches["a"] == 1
    assert app.metrics.pd_state["a"] == 1
    # ja' aplicado: proximo tick nao repete o POST
    await app.pd.step()
    assert len(_posts(engine)) == 1


async def test_mode_auto_liga_mantem_dwell_e_desliga_com_histerese(rig, caplog):
    engine, app, clock = await rig(
        mode="auto", share_on=25, min_prefill_tokens=4096,
        min_dwell_s=15.0, cooldown_s=10.0,
    )
    st = app.pd.states["a"]
    # sem decode: nao liga mesmo com prefill longo
    engine.pd_doc = _doc(n_decoding=0, prompt_tokens=8192)
    await app.pd.step()
    assert _posts(engine) == []
    # decode + prefill longo: liga
    caplog.set_level("INFO", logger="pool_proxy")
    engine.pd_doc = _doc(n_decoding=2, prompt_tokens=4096)
    with caplog.at_level("INFO", logger="pool_proxy"):
        await app.pd.step()
    posts = _posts(engine)
    assert len(posts) == 1
    assert posts[0]["body"] == {"mode": "static", "share": 25, "max_prompt_tok": 0}
    assert type(posts[0]["body"]["share"]) is int
    assert st.share_on_active is True and st.applied_share == 25.0
    assert st.on_since == pytest.approx(clock.now())
    assert app.metrics.pd_switches["a"] == 1
    assert app.metrics.pd_state["a"] == 1
    assert any("backend=a" in r.message and "from=off" in r.message
               and "to=on" in r.message and "share=25.0" in r.message
               and "motivo=share_on_auto" in r.message and "boot_id=b1" in r.message
               for r in caplog.records)
    # prefill curto, mas dentro de min_dwell: mantem ligado
    engine.pd_doc = _doc(n_decoding=2, prompt_tokens=2048)
    clock.advance(14.0)
    await app.pd.step()
    assert len(_posts(engine)) == 1
    assert st.share_on_active is True
    # passou min_dwell + cooldown sem prefill longo: desliga
    clock.advance(11.5)
    await app.pd.step()
    posts = _posts(engine)
    assert len(posts) == 2
    assert posts[-1]["body"] == {"mode": "static", "share": 0, "max_prompt_tok": 0}
    assert type(posts[-1]["body"]["share"]) is int
    assert st.share_on_active is False and st.applied_share == 0.0
    assert st.on_since is None
    assert app.metrics.pd_switches["a"] == 2
    assert app.metrics.pd_state["a"] == 0
    assert app.metrics.pd_on_seconds["a"] == pytest.approx(25.5, abs=0.01)


async def test_mode_auto_usa_proxy_n_prompting_sem_leitura_de_tokens(rig):
    engine, app, clock = await rig(mode="auto", min_dwell_s=1.0, cooldown_s=1.0)
    engine.pd_doc = _doc(n_decoding=2, n_prompting=1, oldest_prompt_wait_ms=50.0)
    await app.pd.step()
    assert len(_posts(engine)) == 1
    assert app.pd.states["a"].share_on_active is True
    engine.pd_doc = _doc(n_decoding=2, n_prompting=0, oldest_prompt_wait_ms=0.0)
    clock.advance(2.1)
    await app.pd.step()
    assert len(_posts(engine)) == 2
    assert app.pd.states["a"].share_on_active is False


async def test_fail_safe_em_off_com_backoff_exponencial(rig):
    """Timeout/5xx no POST de ativacao deixa estado incerto e reset a share=0."""
    engine, app, clock = await rig(
        mode="auto", share_on=25, min_prefill_tokens=4096,
        min_dwell_s=15.0, cooldown_s=10.0,
    )
    engine.pd_doc = _doc(n_decoding=2, prompt_tokens=8192)
    engine.pd_post_status = 500
    st = app.pd.states["a"]
    t0 = clock.now()
    await app.pd.step()
    assert len(_posts(engine)) == 1
    assert _posts(engine)[0]["body"]["share"] == 25
    assert type(_posts(engine)[0]["body"]["share"]) is int
    assert st.share_on_active is False
    assert st.applied_share == 0.0
    assert st.reset_pending is True
    assert st.fail_until > t0
    assert app.metrics.pd_failures["a"] == 1
    # dentro do backoff: nenhum POST novo
    await app.pd.step()
    assert len(_posts(engine)) == 1
    # backoff expira; ainda falhando, o intervalo dobra
    t1 = clock.now()
    clock.advance((st.fail_until - t1) + 0.5)
    await app.pd.step()
    assert len(_posts(engine)) == 2
    assert app.metrics.pd_failures["a"] == 2
    assert st.fail_until > clock.now()
    assert (st.fail_until - clock.now()) > (t0 + 20.0 - t0)
    # POST normal volta e o reset fail-safe aplica share=0 antes de religar
    engine.pd_post_status = 200
    clock.advance((st.fail_until - clock.now()) + 0.5)
    await app.pd.step()
    posts = _posts(engine)
    assert posts[-2]["body"] == {"mode": "static", "share": 0, "max_prompt_tok": 0}
    assert posts[-1]["body"] == {"mode": "static", "share": 25, "max_prompt_tok": 0}
    assert type(posts[-2]["body"]["share"]) is int
    assert type(posts[-1]["body"]["share"]) is int
    assert st.share_on_active is True and st.applied_share == 25.0
    assert st.fail_count == 0 and st.fail_until == 0.0


async def test_400_rejeitado_nao_reenvia_mesmo_corpo_e_nao_faz_loop(rig):
    """400 na ativacao e' rejeitado (nao erro_post) e nao vira loop de retry."""
    engine, app, clock = await rig(mode="on", share_on=25, cooldown_s=10.0)
    engine.pd_post_status = 400
    st = app.pd.states["a"]
    await app.pd.step()
    posts = _posts(engine)
    assert len(posts) == 1
    assert posts[0]["body"] == {"mode": "static", "share": 25, "max_prompt_tok": 0}
    assert type(posts[0]["body"]["share"]) is int
    assert st.last_reason == "rejeitado"
    assert st.posts.get("rejeitado") == 1
    assert st.posts.get("erro", 0) == 0
    assert st.share_on_active is False and st.reset_pending is False
    # mesmo boot + mesmo share_on: 400 nao reenvia o mesmo corpo, nem apos backoff
    await app.pd.step()
    assert len(_posts(engine)) == 1 and st.last_reason == "rejeitado"
    clock.advance(1000.0)
    await app.pd.step()
    assert len(_posts(engine)) == 1 and st.last_reason == "rejeitado"
    # boot novo: pode tentar de novo
    engine.pd_post_status = 200
    engine.pd_doc["boot_id"] = "b2"
    await app.pd.step()
    assert len(_posts(engine)) == 2
    assert st.share_on_active is True and st.applied_share == 25.0


async def test_timeout_na_ativacao_marca_reset_pending_e_reseta_depois(rig):
    """Timeout do POST share>0 nao deixa a engine ligada sem o pool saber."""
    engine, app, clock = await rig(
        mode="auto", share_on=25, min_prefill_tokens=4096,
        timeout_s=5.0, http_timeout_s=0.05,
    )
    engine.pd_doc = _doc(n_decoding=2, prompt_tokens=8192)
    # GET passa (timeout_s=5); POST estoura http_timeout_s=0.05
    engine.pd_delay = 0.2
    st = app.pd.states["a"]
    await app.pd.step()
    posts = _posts(engine)
    assert len(posts) == 1
    assert posts[0]["body"] == {"mode": "static", "share": 25, "max_prompt_tok": 0}
    assert type(posts[0]["body"]["share"]) is int
    assert st.last_reason == "timeout"
    assert st.share_on_active is False
    assert st.reset_pending is True
    # durante o backoff: sem POST novo
    engine.pd_delay = 0.0
    await app.pd.step()
    assert len(_posts(engine)) == 1
    # backoff venceu: primeiro reseta share=0, depois reaplica share=25
    clock.advance((st.fail_until - clock.now()) + 0.5)
    await app.pd.step()
    posts = _posts(engine)
    assert len(posts) == 3
    assert posts[1]["body"] == {"mode": "static", "share": 0, "max_prompt_tok": 0}
    assert posts[2]["body"] == {"mode": "static", "share": 25, "max_prompt_tok": 0}
    assert type(posts[1]["body"]["share"]) is int
    assert type(posts[2]["body"]["share"]) is int
    assert st.reset_pending is False and st.share_on_active is True


async def test_kill_file_forca_off_e_religa_sem_restart(rig, tmp_path):
    kill = tmp_path / "pd.disabled"
    engine, app, _clock = await rig(mode="auto", kill_file=str(kill),
                                     min_prefill_tokens=4096)
    engine.pd_doc = _doc(n_decoding=2, prompt_tokens=8192)
    st = app.pd.states["a"]
    await app.pd.step()
    assert st.share_on_active is True
    assert _posts(engine)[-1]["body"]["share"] == 25
    assert type(_posts(engine)[-1]["body"]["share"]) is int
    kill.write_text("1", encoding="utf-8")
    await app.pd.step()
    assert _posts(engine)[-1]["body"] == {
        "mode": "static", "share": 0, "max_prompt_tok": 0}
    assert type(_posts(engine)[-1]["body"]["share"]) is int
    assert st.share_on_active is False and st.applied_share == 0.0
    assert app.metrics.pd_state["a"] == 0
    kill.unlink()
    await app.pd.step()
    assert _posts(engine)[-1]["body"]["share"] == 25
    assert st.share_on_active is True


async def test_releitura_de_cfg_para_off_reverte_sem_restart(rig):
    engine, app, _clock = await rig(mode="on")
    st = app.pd.states["a"]
    await app.pd.step()
    assert st.share_on_active is True
    app.cfg.settings.pd.mode = "off"
    await app.pd.step()
    assert _posts(engine)[-1]["body"] == {
        "mode": "static", "share": 0, "max_prompt_tok": 0}
    assert type(_posts(engine)[-1]["body"]["share"]) is int
    assert st.share_on_active is False and st.applied_share == 0.0


async def test_post_sem_suporte_marca_unsupported_e_para_de_postar(rig):
    """POST 404/405/501 (ex.: rx-inkling) marca supported=False e para o spam."""
    engine, app, clock = await rig(mode="on", share_on=25, recheck_s=300.0)
    engine.pd_post_status = 404
    st = app.pd.states["a"]
    await app.pd.step()
    assert len(_posts(engine)) == 1
    assert st.supported is False and st.last_reason == "sem_suporte"
    assert st.share_on_active is False and st.reset_pending is False
    total = len(engine.pd_calls)
    await app.pd.step()
    assert len(engine.pd_calls) == total  # sem GET/POST durante o recheck
    # apos recheck_s re-sonda; 405 continua sem suporte e volta a parar
    clock.advance(301.0)
    engine.pd_post_status = 405
    await app.pd.step()
    assert len(_posts(engine)) == 2
    assert st.supported is False and st.last_reason == "sem_suporte"


async def test_metricas_pd_renderizam(rig):
    engine, app, _clock = await rig(mode="on")
    await app.pd.step()
    text = app.metrics.render(app.pool.states.values())
    assert "pool_pd_switches_total" in text
    assert "pool_pd_failures_total" in text
    assert "pool_pd_state" in text
    assert "pool_pd_on_seconds_total" in text


async def test_admissao_preativa_antes_do_prefill_com_pd_bloqueado(env, tmp_path, caplog):
    """Decode ativo + prefill longo: POST /pd sai antes do chat entrar na engine."""
    engine = _PdGatedEngine("a", tmp_path / "engine", latency=False)
    engine.delay = 0.4
    engine.pd_doc = _doc(n_decoding=2)
    engine.pd_blocked_after_chat = 2
    proxy = await env([engine], [{"np": 2}], pd={
        "enabled": True, "mode": "auto", "tick_s": 60.0, "timeout_s": 1.0,
        "http_timeout_s": 0.2, "share_on": 25, "min_prefill_tokens": 8,
        "min_dwell_s": 15.0, "cooldown_s": 10.0,
    })
    caplog.set_level("INFO", logger="pool_proxy")
    primeiro = asyncio.create_task(proxy.chat([{"role": "user", "content": "decode"}]))
    await asyncio.wait_for(engine.first_chat.wait(), timeout=3)
    segundo = await asyncio.wait_for(
        proxy.chat([{"role": "user", "content": "x" * 400}], body={"max_tokens": 4}),
        timeout=5,
    )
    assert (await asyncio.wait_for(primeiro, timeout=5))[0] == 200
    assert segundo[0] == 200
    posts = _posts(engine)
    assert len(posts) == 1
    assert posts[0]["body"] == {"mode": "static", "share": 25, "max_prompt_tok": 0}
    assert type(posts[0]["body"]["share"]) is int
    assert engine.order[:3] == ["chat1", "pd_post", "chat2"], engine.order
    st = proxy.app.pd.states["a"]
    assert st.share_on_active is True
    assert st.last_reason == "admissao"
    assert any("motivo=admissao" in r.message for r in caplog.records)


async def test_admissao_apos_restart_preenche_boot_id(env, tmp_path, caplog):
    """Primeira admissao apos reiniciar o controlador le `/pd` e loga o boot_id."""
    engine = _PdGatedEngine("a", tmp_path / "engine", latency=False)
    engine.delay = 0.4
    engine.pd_doc = _doc(boot_id="boot-reinicio", n_decoding=2)
    proxy = await env([engine], [{"np": 2}], pd={
        "enabled": True, "mode": "auto", "tick_s": 3600.0, "timeout_s": 1.0,
        "http_timeout_s": 0.5, "share_on": 25, "min_prefill_tokens": 8,
        "min_dwell_s": 15.0, "cooldown_s": 10.0,
    })
    caplog.set_level("INFO", logger="pool_proxy")
    primeiro = asyncio.create_task(proxy.chat([{"role": "user", "content": "decode"}]))
    await asyncio.wait_for(engine.first_chat.wait(), timeout=3)
    segundo = await asyncio.wait_for(
        proxy.chat([{"role": "user", "content": "x" * 400}], body={"max_tokens": 4}),
        timeout=5,
    )
    assert (await asyncio.wait_for(primeiro, timeout=5))[0] == 200
    assert segundo[0] == 200
    st = proxy.app.pd.states["a"]
    assert st.share_on_active is True
    assert st.last_boot_id == "boot-reinicio"
    assert any("motivo=admissao" in r.message and "boot_id=boot-reinicio" in r.message
               for r in caplog.records)


async def test_admissao_apos_remover_kill_file_ignora_reset_e_backoff(env, tmp_path, caplog):
    """Depois de falha/reset pendente, a primeira admissao pos-kill nao espera backoff."""
    kill = tmp_path / "pd.disabled"
    engine = _PdGatedEngine("a", tmp_path / "engine", latency=False)
    engine.delay = 0.4
    engine.pd_doc = _doc(boot_id="boot-kill", n_decoding=2, prompt_tokens=8192)
    engine.pd_post_status = 500
    proxy = await env([engine], [{"np": 2}], pd={
        "enabled": True, "mode": "auto", "tick_s": 3600.0, "timeout_s": 1.0,
        "http_timeout_s": 0.2, "share_on": 25, "min_prefill_tokens": 8,
        "min_dwell_s": 15.0, "cooldown_s": 60.0, "kill_file": str(kill),
    })
    caplog.set_level("INFO", logger="pool_proxy")
    primeiro = asyncio.create_task(proxy.chat([{"role": "user", "content": "decode"}]))
    await asyncio.wait_for(engine.first_chat.wait(), timeout=3)
    segundo = await asyncio.wait_for(
        proxy.chat([{"role": "user", "content": "x" * 400}], body={"max_tokens": 4}),
        timeout=5,
    )
    assert (await asyncio.wait_for(primeiro, timeout=5))[0] == 200
    assert segundo[0] == 200
    st = proxy.app.pd.states["a"]
    assert st.reset_pending is True
    assert st.fail_until > proxy.app.pd._now()

    kill.write_text("1", encoding="utf-8")
    await proxy.app.pd.step()
    assert st.reset_pending is True
    assert st.fail_until > proxy.app.pd._now()

    kill.unlink()
    engine.pd_post_status = 200
    posts_antes = len(_posts(engine))
    terceiro = asyncio.create_task(proxy.chat([{"role": "user", "content": "decode2"}]))
    await engine.wait_chat(3)
    quarto = await asyncio.wait_for(
        proxy.chat([{"role": "user", "content": "x" * 400}], body={"max_tokens": 4}),
        timeout=5,
    )
    assert (await asyncio.wait_for(terceiro, timeout=5))[0] == 200
    assert quarto[0] == 200
    posts = _posts(engine)[posts_antes:]
    assert len(posts) == 2
    assert posts[-2]["body"] == {"mode": "static", "share": 0, "max_prompt_tok": 0}
    assert posts[-1]["body"] == {"mode": "static", "share": 25, "max_prompt_tok": 0}
    assert st.share_on_active is True and st.reset_pending is False
    assert st.last_reason == "admissao"
    assert any("motivo=admissao" in r.message and "boot_id=boot-kill" in r.message
               for r in caplog.records)


async def test_admissao_pd_timeout_fail_open_marca_reset_pending(env, tmp_path):
    """Timeout no POST de admissao nao bloqueia o cliente; deixa reset/backoff."""
    engine = _PdGatedEngine("a", tmp_path / "engine", latency=False)
    engine.delay = 0.4
    engine.pd_blocked = True
    proxy = await env([engine], [{"np": 2}], pd={
        "enabled": True, "mode": "auto", "tick_s": 60.0, "timeout_s": 0.3,
        "http_timeout_s": 0.1, "share_on": 25, "min_prefill_tokens": 8,
        "min_dwell_s": 15.0, "cooldown_s": 10.0,
    })
    try:
        primeiro = asyncio.create_task(proxy.chat([{"role": "user", "content": "decode"}]))
        await asyncio.wait_for(engine.first_chat.wait(), timeout=3)
        segundo = await asyncio.wait_for(
            proxy.chat([{"role": "user", "content": "x" * 400}], body={"max_tokens": 4}),
            timeout=5,
        )
        assert (await asyncio.wait_for(primeiro, timeout=5))[0] == 200
        assert segundo[0] == 200
        assert engine.pd_post_attempts == 1
        st = proxy.app.pd.states["a"]
        assert st.share_on_active is False
        assert st.reset_pending is True
        assert st.fail_count == 1
        assert st.fail_until > 0.0
    finally:
        engine.pd_release.set()


async def test_dois_backends_mesma_url_um_estado_e_um_post(tmp_path):
    """Aliases da mesma URL normalizada compartilham estado e nunca brigam no /pd."""
    engine = await FakeEngine("compartilhada", tmp_path / "engine", latency=False).start()
    clock = FakeClock()
    engine.pd_doc = _doc(n_decoding=2, prompt_tokens=8192)
    base = {"url": engine.url, "np": 2, "prefill_tps": 500, "decode_tps": 30,
            "engine_owner": "pool-proxy"}
    cfg = make_cfg(
        [
            {**base, "name": "backend-d", "engine_id": "engine-amd"},
            {**base, "name": "rx-inkling", "url": engine.url + "/",
             "engine_id": "engine-rx"},
        ],
        pd={"enabled": True, "mode": "auto", "tick_s": 60.0, "timeout_s": 5.0,
            "share_on": 25, "min_prefill_tokens": 4096,
            "min_dwell_s": 15.0, "cooldown_s": 10.0},
    )
    app = App(cfg, clock=clock)
    app.session = aiohttp.ClientSession()
    try:
        assert app.pd.states["backend-d"] is app.pd.states["rx-inkling"]
        await app.pd.step()
        posts = _posts(engine)
        assert len(posts) == 1
        assert posts[0]["body"] == {"mode": "static", "share": 25, "max_prompt_tok": 0}
        assert type(posts[0]["body"]["share"]) is int
        st = app.pd.states["backend-d"]
        assert st.share_on_active is True
        # trafego no alias nao-canonico: escolhe canonico com trafego, sem novo POST
        app.pool.states["rx-inkling"].pd_active["interativo"] = 1
        await app.pd.step()
        assert len(_posts(engine)) == 1
        assert await app.pd.ensure_pd_before_prefill(
            app.pool.states["rx-inkling"], 8192) is True
        assert len(_posts(engine)) == 1
        # desliga uma vez so; os dois nomes veem o mesmo estado, sem cruzamento
        app.pool.states["rx-inkling"].pd_active["interativo"] = 0
        engine.pd_doc = _doc(n_decoding=1, prompt_tokens=128)
        clock.advance(30.0)
        await app.pd.step()
        posts = _posts(engine)
        assert len(posts) == 2
        assert posts[-1]["body"] == {"mode": "static", "share": 0, "max_prompt_tok": 0}
        assert type(posts[-1]["body"]["share"]) is int
        assert st.share_on_active is False
        assert app.pd.states["rx-inkling"].share_on_active is False
    finally:
        await app.session.close()
        await engine.stop()


@pytest.mark.parametrize("settings", [
    {"mode": "ligado"},
    {"mode": 1},
    {"share_on": -1},
    {"share_on": 96},
    {"share_on": True},
    {"share_on": 25.0},
    {"min_prefill_tokens": -1},
    {"min_prefill_tokens": True},
    {"min_dwell_s": -0.1},
    {"min_dwell_s": "15"},
    {"cooldown_s": -1},
    {"http_timeout_s": 0},
    {"http_timeout_s": -1},
    {"http_timeout_s": True},
])
def test_pd_cfg_valida_novos_campos(settings):
    from pool_proxy import config as cfgvalidate
    with pytest.raises(ValueError):
        cfgvalidate.from_dict({"backends": [{"name": "a", "url": "http://x"}],
                               "settings": {"pd": settings}})


async def test_reset_pending_respeita_backoff_em_admissoes_normais(env, tmp_path):
    """Com reset_pending e fail_until no futuro, admissao normal nao repete POST /pd de reset."""
    engine = _PdGatedEngine("a", tmp_path / "engine", latency=False)
    engine.pd_doc = _doc(boot_id="boot-a", n_decoding=2)
    proxy = await env([engine], [{"np": 2}], pd={
        "enabled": True, "mode": "auto", "tick_s": 3600.0, "timeout_s": 1.0,
        "http_timeout_s": 0.5, "share_on": 25, "min_prefill_tokens": 8,
        "min_dwell_s": 15.0, "cooldown_s": 10.0,
    })
    ctrl = proxy.app.pd
    st = ctrl.states["a"]
    stp_pool = proxy.app.pool.states["a"]
    agora = ctrl._now()
    st.last_boot_id = "boot-a"
    st.supported = True
    st.reset_pending = True
    st.fail_until = agora + 30.0
    gets_antes = len([c for c in engine.pd_calls if c["method"] == "GET"])
    posts_antes = len(_posts(engine))

    boot = await ctrl._preparar_boot_admissao(st, stp_pool)
    assert boot == "boot-a"
    assert len([c for c in engine.pd_calls if c["method"] == "GET"]) == gets_antes

    ok = await ctrl._ensure_share_on("a", st, stp_pool, agora)
    assert ok is False
    assert st.last_reason == "backoff"
    assert len(_posts(engine)) == posts_antes

    # Apos o backoff expirar (ou ser zerado na saida do kill_file), tenta o reset novamente.
    st.fail_until = agora
    boot2 = await ctrl._preparar_boot_admissao(st, stp_pool)
    assert boot2 == "boot-a"
    assert len([c for c in engine.pd_calls if c["method"] == "GET"]) > gets_antes
    ok2 = await ctrl._ensure_share_on("a", st, stp_pool, agora + 0.1)
    assert ok2 is True
    assert st.reset_pending is False
    assert len(_posts(engine)) >= posts_antes + 1


@pytest.mark.parametrize("last_boot_id", [None, ""])
async def test_admissao_em_backoff_sem_boot_id_nao_faz_get(env, tmp_path, last_boot_id):
    """Backoff na admissao nao consulta `/pd`, mesmo sem boot_id conhecido."""
    engine = _PdGatedEngine("a", tmp_path / "engine", latency=False)
    engine.pd_doc = _doc(boot_id="boot-a", n_decoding=2)
    proxy = await env([engine], [{"np": 2}], pd={
        "enabled": True, "mode": "auto", "tick_s": 3600.0, "timeout_s": 1.0,
        "http_timeout_s": 0.5, "share_on": 25, "min_prefill_tokens": 8,
        "min_dwell_s": 15.0, "cooldown_s": 10.0,
    })
    ctrl = proxy.app.pd
    st = ctrl.states["a"]
    stp_pool = proxy.app.pool.states["a"]
    agora = ctrl._now()
    st.last_boot_id = last_boot_id
    st.supported = True
    st.reset_pending = True
    st.fail_until = agora + 30.0
    gets_antes = len([c for c in engine.pd_calls if c["method"] == "GET"])

    boot = await ctrl._preparar_boot_admissao(st, stp_pool)

    assert boot == last_boot_id
    assert len([c for c in engine.pd_calls if c["method"] == "GET"]) == gets_antes
