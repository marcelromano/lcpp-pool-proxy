"""t1754: falha de UM backend nao pode derrubar o pool na ativacao do D2/tier.

Incidente 2026-11-08 (control-host): com o `mi50-router` parado (janela de GPU da t1745),
`ctl.list_models()` levantava `RouterError` FORA do try por backend em `_start_tiers`;
a ativacao inteira era recusada, `kv_tiers_blocker` ficava `save_budget_v1_unverified`
e `/health` + `POST /v1/chat/completions` respondiam 503 para o pool todo (3090 incluida).

O que esta suite prova:
1. backend parado/sem contrato apenas sai do D2 e o pool continua servindo os saos;
2. o tier volta sozinho quando o backend volta (`_reconcile_tiers`, sem restart);
3. o gate do writer `save_budget_v1` continua fechado e identico para quem entra;
4. recusa GLOBAL (storage/ledger do tier) continua fechando o pool.
"""
import asyncio
import socket
from dataclasses import fields

import aiohttp
import pytest
from aiohttp import web

from pool_proxy import config as cfgmod
from pool_proxy.app import App
from pool_proxy.slotops import CAPABILITY

SETTINGS_KEYS = {field.name for field in fields(cfgmod.Settings)}


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def capability(engine_id, owner, hot, cold, *, enforced=True, bound=1024**3, roots=None):
    save_roots = [str(hot), str(cold)] if roots is None else [str(r) for r in roots]
    return {"capability": CAPABILITY, "engine_epoch": "epoch-1", "next_seq": 1,
            "owner": owner, "engine_id": engine_id,
            "save_budget_v1": {"enforced": enforced, "upper_bound_bytes": bound},
            "snapshot_namespace_v1": {"enforced": True, "symlinks": False,
                                      "save_roots": save_roots, "restore_roots": save_roots,
                                      "layout": "<root>/<generation>/state.bin"}}


class Engine:
    """llama-server falso: /health, /v1/chat/completions, /slot-operations e /models."""

    def __init__(self, name, *, port=0, hot=None, cold=None, owner="pool-proxy",
                 models=None, contract=True, roots=None, loaded=True, health=200):
        self.name = name
        # port=0 = porta efemera escolhida no bind (sem corrida com outros testes);
        # port=free_port() so quando o backend tem de ficar parado e voltar depois.
        self.port = port
        self.hot, self.cold = hot, cold
        self.owner = owner
        self.models = dict(models or {})     # modelo -> engine_id (router mode)
        self.contract = contract
        self.roots = roots
        self.loaded = loaded
        self.health_status = health
        self.runner = None
        self.capability_calls = 0
        self.url = f"http://127.0.0.1:{self.port}" if self.port else ""

    async def start(self):
        app = web.Application()
        app.router.add_get("/health", self._health)
        app.router.add_get("/models", self._models)
        app.router.add_get("/slot-operations", self._ops)
        app.router.add_post("/v1/chat/completions", self._chat)
        self.runner = web.AppRunner(app)
        await self.runner.setup()
        site = web.TCPSite(self.runner, "127.0.0.1", self.port)
        await site.start()
        self.port = site._server.sockets[0].getsockname()[1]
        self.url = f"http://127.0.0.1:{self.port}"
        return self

    async def stop(self):
        if self.runner:
            await self.runner.cleanup()
            self.runner = None

    async def _health(self, _request):
        return web.json_response({"status": "ok"}, status=self.health_status)

    async def _models(self, _request):
        return web.json_response({"data": [
            {"id": model, "status": {"value": "loaded" if self.loaded else "unloaded"}}
            for model in self.models]})

    async def _ops(self, request):
        self.capability_calls += 1
        engine_id = self.models.get(request.query.get("model")) if request.query.get("model") else None
        if not engine_id:
            engine_id = next(iter(self.models.values()), "engine-" + self.name)
        if not self.contract:
            # Sem save_budget_v1: o gate do writer TEM de recusar (nunca afrouxar).
            return web.json_response({"capability": CAPABILITY, "engine_epoch": "epoch-1",
                                      "next_seq": 1, "owner": self.owner, "engine_id": engine_id})
        return web.json_response(capability(engine_id, self.owner, self.hot, self.cold,
                                            roots=self.roots))

    async def _chat(self, request):
        await request.read()
        return web.json_response({"choices": [{"message": {"role": "assistant", "content": self.name}}],
                                  "backend": self.name})


class Mute:
    """TCP que aceita a conexao e nunca responde (LXC/engine parado sem RST)."""

    def __init__(self, name="mi50-router", port=0):
        self.name = name
        self.models = {}
        self.owner = "pool-proxy"
        self.port = port
        self.url = ""
        self.server = None
        self.writers = []

    async def start(self):
        self.server = await asyncio.start_server(self._hold, "127.0.0.1", self.port)
        self.port = self.server.sockets[0].getsockname()[1]
        self.url = f"http://127.0.0.1:{self.port}"
        return self

    async def _hold(self, reader, writer):
        self.writers.append(writer)
        try:
            await reader.read()          # nunca responde: o cliente estoura o prazo
        finally:
            writer.close()

    async def stop(self):
        if self.server:
            self.server.close()
            await self.server.wait_closed()
        for writer in self.writers:
            writer.close()


def tier_settings(tmp_path, **over):
    hot, cold = tmp_path / "hot", tmp_path / "cold"
    hot.mkdir(exist_ok=True)
    cold.mkdir(exist_ok=True)
    base = {"health_interval_s": 3600.0, "health_timeout_s": 2.0, "queue_timeout_s": 5.0,
            "connect_timeout_s": 1.0, "handoff_timeout_s": 3.0,
            "kv_tiers_enabled": True, "kv_tiers_hot": str(hot), "kv_tiers_cold": str(cold),
            "kv_tiers_require_mounts": False, "kv_tiers_hot_bytes": 64 * 1024**2,
            "kv_tiers_cold_bytes": 128 * 1024**2, "kv_tiers_low_water_bytes": 32 * 1024**2,
            "kv_tiers_margin_bytes": 1024**2, "kv_tiers_save_bytes": 8 * 1024**2,
            "kv_tiers_retry_s": 0.0, "kv_tiers_handshake_timeout_s": 2.0}
    base.update(over)
    # Chaves que ainda nao existem nesta arvore sao ignoradas: o MESMO arquivo de teste
    # roda na arvore sem o patch e comprova a regressao (reproducao t1754).
    return {key: value for key, value in base.items() if key in SETTINGS_KEYS}


def direct_backend(engine, **over):
    cfg = {"name": engine.name, "url": engine.url, "np": 1,
           "engine_id": "engine-" + engine.name, "engine_owner": engine.owner}
    cfg.update(over)
    return cfg


def router_backend(engine, model="mi50-35b", **over):
    cfg = {"name": engine.name, "url": engine.url, "np": 2, "router": True,
           "modes": {"m35": [model]}, "default_mode": "m35",
           "model_engine_ids": {model: engine.models.get(model, "engine-" + model)},
           "model_engine_owners": {model: engine.owner},
           "mode_policy": {"alive_check_s": 0, "recover_interval_s": 3600.0,
                           "eval_interval_s": 3600.0, "switch_timeout_s": 5.0,
                           "min_mode_s": 0.0}}
    cfg.update(over)
    return cfg


def build_cfg(tmp_path, backends, **settings):
    for index, backend in enumerate(backends):
        backend.setdefault("slotops_ledger_dir", str(tmp_path / f"slotops-{index}"))
    return cfgmod.from_dict({"backends": backends, "settings": tier_settings(tmp_path, **settings),
                             "models": ["pool"]})


async def open_session(app) -> App:
    """`_start_tiers` roda dentro do `_start`, com a sessao aiohttp ja criada."""
    app.session = aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=None, sock_connect=app.cfg.settings.connect_timeout_s),
        auto_decompress=False)
    return app


class Proxy:
    def __init__(self, app):
        self.app = app
        self.runner = None
        self.url = ""

    async def start(self):
        self.runner = web.AppRunner(self.app.build())
        await self.runner.setup()
        site = web.TCPSite(self.runner, "127.0.0.1", 0)
        await site.start()
        self.url = f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"
        return self

    async def stop(self):
        await self.runner.cleanup()


@pytest.fixture
async def start_proxy():
    started = []

    async def make(cfg):
        proxy = await Proxy(App(cfg)).start()
        started.append(proxy)
        return proxy

    yield make
    for proxy in started:
        await proxy.stop()


async def test_router_parado_nao_mantem_o_blocker(tmp_path):
    """Reproducao do incidente: RouterError de um backend nao pode recusar o D2 inteiro."""
    dead = Engine("mi50-router", port=free_port(),                         # nunca sobe
                  models={"mi50-35b": "engine-mi50-35b"})
    distante = Engine("rtx3090-27b")
    app = await open_session(App(build_cfg(tmp_path, [direct_backend(distante), router_backend(dead)])))
    try:
        assert await app._start_tiers() is True
        assert app.kv_tiers_blocker is None
        assert app.tier_backends == set()
        assert app.tiers is None
        assert app.tiers_for("mi50-router") is None
    finally:
        if app.session and not app.session.closed:
            await app.session.close()


async def test_pool_serve_a_3090_com_o_router_parado(tmp_path, start_proxy):
    """O pool inteiro segue de pe (health 200 e POST 200) com o mi50-router parado."""
    dead = Engine("mi50-router", port=free_port(), models={"mi50-35b": "engine-mi50-35b"})
    saudavel = Engine("rtx3090-27b")
    await saudavel.start()
    try:
        proxy = await start_proxy(build_cfg(tmp_path, [direct_backend(saudavel),
                                                      router_backend(dead)]))
        async with proxy.app.session.get(proxy.url + "/health") as resp:
            assert resp.status == 200
            body = await resp.json()
        assert body["backends_up"] == ["rtx3090-27b"]
        assert body["backends_down"] == ["mi50-router"]
        async with proxy.app.session.post(proxy.url + "/v1/chat/completions",
                                          json={"model": "pool", "messages": [{"role": "user", "content": "oi"}]}) as resp:
            assert resp.status == 200
            assert (await resp.json())["backend"] == "rtx3090-27b"
        # nenhum backend com contrato => D2 desligado, nao bloqueado
        assert proxy.app.kv_tiers_blocker is None
        assert proxy.app.tiers is None
    finally:
        await saudavel.stop()


async def test_backend_sem_contrato_sai_do_d2_e_o_router_fica(tmp_path):
    router = Engine("mi50-router", hot=tmp_path / "hot", cold=tmp_path / "cold",
                    models={"mi50-35b": "engine-mi50-35b"})
    legado = Engine("rtx3090-27b")          # nao anuncia save_budget_v1
    await router.start()
    await legado.start()
    app = await open_session(App(build_cfg(tmp_path, [direct_backend(legado), router_backend(router)])))
    try:
        assert await app._start_tiers() is True
        assert app.kv_tiers_blocker is None
        assert app.tier_backends == {"mi50-router"}
        assert app.tiers_for("mi50-router") is app.tiers
        assert app.tiers is not None
        assert app.tiers_for("rtx3090-27b") is None
        assert app.modes["mi50-router"].ctl.tiers is app.tiers
    finally:
        if app.session and not app.session.closed:
            await app.session.close()
        await router.stop()
        await legado.stop()


async def test_tier_reativa_quando_o_router_volta(tmp_path, start_proxy):
    """Backend volta: o D2 entra sozinho, sem restart do proxy."""
    port = free_port()
    router = Engine("mi50-router", port=port, hot=tmp_path / "hot", cold=tmp_path / "cold",
                    models={"mi50-35b": "engine-mi50-35b"})
    saudavel = Engine("rtx3090-27b")
    await saudavel.start()
    try:
        proxy = await start_proxy(build_cfg(tmp_path, [direct_backend(saudavel),
                                                      router_backend(router)]))
        app = proxy.app
        assert app.tier_backends == set()
        assert app.tiers is None
        await router.start()                       # mi50-router volta
        await app.check_all()                      # health o ve de pe e agenda a reativacao
        for _ in range(50):
            if app.tiers is not None and "mi50-router" in app.tier_backends:
                break
            if app._tier_retry_task is not None:
                await app._tier_retry_task
            else:
                await app._reconcile_tiers()
            await asyncio.sleep(0.01)
        assert app.tiers is not None
        assert app.tier_backends == {"mi50-router"}
        assert app.tiers_for("mi50-router") is app.tiers
        assert app.kv_tiers_blocker is None
        async with app.session.get(proxy.url + "/health") as resp:
            assert resp.status == 200
    finally:
        await router.stop()
        await saudavel.stop()


async def test_gate_do_writer_save_budget_v1_permanece_fechado(tmp_path):
    """Sem `enforced`/bound valido ou com raizes erradas o backend NAO entra no D2."""
    sem_gate = Engine("mi50-router", hot=tmp_path / "hot", cold=tmp_path / "cold",
                      models={"mi50-35b": "engine-mi50-35b"}, contract=False)
    raizes_erradas = Engine("rtx3090-27b", hot=tmp_path / "hot", cold=tmp_path / "cold",
                            roots=["/outro/hot", "/outro/cold"])
    await sem_gate.start()
    await raizes_erradas.start()
    app = await open_session(App(build_cfg(tmp_path, [direct_backend(raizes_erradas), router_backend(sem_gate)])))
    try:
        assert await app._start_tiers() is True
        assert app.tier_backends == set()
        assert app.tiers is None
        assert app.kv_tiers_blocker is None
        assert sem_gate.capability_calls and raizes_erradas.capability_calls
    finally:
        if app.session and not app.session.closed:
            await app.session.close()
        await sem_gate.stop()
        await raizes_erradas.stop()


async def test_recusa_global_do_storage_ainda_fecha_a_ativacao(tmp_path):
    """Cold root ausente e recusa GLOBAL: o pool continua fechado (gate intacto)."""
    ausente = tmp_path / "nao-existe"
    router = Engine("mi50-router", hot=tmp_path / "hot", cold=ausente,
                    models={"mi50-35b": "engine-mi50-35b"})
    await router.start()
    try:
        cfg = build_cfg(tmp_path, [router_backend(router)], kv_tiers_cold=str(ausente))
        app = await open_session(App(cfg))
        try:
            assert await app._start_tiers() is False
            assert app.kv_tiers_blocker == 'save_budget_v1_unverified'
            assert app.tier_backends == set()
        finally:
            if app.session and not app.session.closed:
                await app.session.close()
    finally:
        await router.stop()


async def test_backend_mudo_nao_atrasa_a_subida_do_pool(tmp_path):
    """Connect pendurado (sem RST) nao pode segurar a ativacao: prazo proprio por backend."""
    mudo = Mute()
    await mudo.start()
    saudavel = Engine("rtx3090-27b", hot=tmp_path / "hot", cold=tmp_path / "cold",
                      roots=[str(tmp_path / "hot"), str(tmp_path / "cold")])
    await saudavel.start()
    try:
        backends = [direct_backend(saudavel), router_backend(mudo)]
        app = await open_session(App(build_cfg(tmp_path, backends,
                                              kv_tiers_handshake_timeout_s=0.5)))
        try:
            inicio = asyncio.get_running_loop().time()
            assert await app._start_tiers() is True
            demora = asyncio.get_running_loop().time() - inicio
            assert demora < 5, f"ativacao travada por backend mudo ({demora:.1f}s)"
            assert app.tier_backends == {"rtx3090-27b"}
            assert app.tiers_for("rtx3090-27b") is app.tiers
            assert app.tiers_for("mi50-router") is None
            assert app.kv_tiers_blocker is None
        finally:
            if app.session and not app.session.closed:
                await app.session.close()
    finally:
        await mudo.stop()
        await saudavel.stop()
