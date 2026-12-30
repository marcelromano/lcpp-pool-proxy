"""t1754: falha de UM backend nao pode derrubar o pool na ativacao do D2/tier.

Incidente 2026-11-08 (control-host): com o `backend-u` parado (janela de GPU da t1745),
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

    def __init__(self, name, *, port=0, hot=None, cold=None, owner_value="pool-proxy",
                 models=None, contract=True, roots=None, loaded=True, health=200):
        self.name = name
        # port=0 = porta efemera escolhida no bind (sem corrida com outros testes);
        # port=free_port() so quando o backend tem de ficar parado e voltar depois.
        self.port = port
        self.hot, self.cold = hot, cold
        setattr(self, 'owner', owner_value)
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
    """TCP que aceita a conexao e nunca responde (LXC/engine parado sem RST).

    t2720: contabiliza o que a prova estrutural do boot precisa — quantas conexoes abriram,
    quantas o POOL fechou (`closed`) e quantas foram respondidas (`answered`, tem de ficar
    em zero: e' o que prova que a ativacao nao esperou a resposta).
    """

    def __init__(self, name="backend-u", port=0):
        self.name = name
        self.models = {}
        self.owner = "${PUBLIC_VALUE_006}"
        self.port = port
        self.url = ""
        self.server = None
        self.writers = []
        self.opens = 0
        self.closed = 0
        self.answered = 0
        self.lifetimes: list[float] = []

    @property
    def max_lifetime(self) -> float:
        return max(self.lifetimes, default=0.0)

    async def start(self):
        self.server = await asyncio.start_server(self._hold, "127.0.0.1", self.port)
        self.port = self.server.sockets[0].getsockname()[1]
        self.url = f"http://127.0.0.1:{self.port}"
        return self

    async def _hold(self, reader, writer):
        self.opens += 1
        self.writers.append(writer)
        aberto = asyncio.get_running_loop().time()
        try:
            await reader.read()          # nunca responde: o cliente estoura o prazo
            self.closed += 1             # EOF = o POOL desistiu e fechou o connect
        except (ConnectionResetError, OSError):
            self.closed += 1             # reset tambem e' o pool abandonando
        finally:
            # t2720: quanto tempo o POOL segurou esta conexao. E' a medida direta do
            # "prazo por backend": com o bootstrap pendurado no connect (o defeito da
            # t1754), este numero cresce ate o timeout do socket, nao ate o prazo do
            # handshake — e nenhuma carga de maquina o confunde com o resto da subida.
            self.lifetimes.append(asyncio.get_running_loop().time() - aberto)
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
    # Prazos de handshake/localhost folgados para o portao paralelo (`pytest -n 4`):
    # com `connect_timeout_s=1.0`/`kv_tiers_handshake_timeout_s=2.0` uma pausa de
    # agendamento no host de medicao estourava `_tier_handshake` ANTES do GET /slot-operations
    # chegar ao engine falso, e `capability_calls` ficava em zero (a unica assercao
    # sensivel a relogio deste arquivo). Nao afrouxa nenhum gate: o contrato
    # `save_budget_v1` segue fechado, e o caso do backend mudo mantem o proprio
    # orcamento explicito (`orcamento=3.0`) como discriminador estrutural.
    base = {"health_interval_s": 3600.0, "health_timeout_s": 2.0, "queue_timeout_s": 5.0,
            "connect_timeout_s": 5.0, "handoff_timeout_s": 15.0,
            "kv_tiers_enabled": True, "kv_tiers_hot": str(hot), "kv_tiers_cold": str(cold),
            "kv_tiers_require_mounts": False, "kv_tiers_hot_bytes": 64 * 1024**2,
            "kv_tiers_cold_bytes": 128 * 1024**2, "kv_tiers_low_water_bytes": 32 * 1024**2,
            "kv_tiers_margin_bytes": 1024**2, "kv_tiers_save_bytes": 8 * 1024**2,
            "kv_tiers_retry_s": 0.0, "kv_tiers_handshake_timeout_s": 15.0}
    base.update(over)
    # Chaves que ainda nao existem nesta arvore sao ignoradas: o MESMO arquivo de teste
    # roda na arvore sem o patch e comprova a regressao (reproducao t1754).
    return {key: value for key, value in base.items() if key in SETTINGS_KEYS}


def direct_backend(engine, **over):
    cfg = {"name": engine.name, "url": engine.url, "np": 1,
           "engine_id": "engine-" + engine.name, "engine_owner": engine.owner}
    cfg.update(over)
    return cfg


def router_backend(engine, model="backend-l", **over):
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
    dead = Engine("backend-u", port=free_port(),                         # nunca sobe
                  models={"backend-l": "engine-backend-l"})
    distante = Engine("backend-au")
    app = await open_session(App(build_cfg(tmp_path, [direct_backend(distante), router_backend(dead)])))
    try:
        assert await app._start_tiers() is True
        assert app.kv_tiers_blocker is None
        assert app.tier_backends == set()
        assert app.tiers is None
        assert app.tiers_for("backend-u") is None
    finally:
        if app.session and not app.session.closed:
            await app.session.close()


async def test_pool_serve_a_3090_com_o_router_parado(tmp_path, start_proxy):
    """O pool inteiro segue de pe (health 200 e POST 200) com o backend-u parado."""
    dead = Engine("backend-u", port=free_port(), models={"backend-l": "engine-backend-l"})
    saudavel = Engine("backend-au")
    await saudavel.start()
    try:
        proxy = await start_proxy(build_cfg(tmp_path, [direct_backend(saudavel),
                                                      router_backend(dead)]))
        async with proxy.app.session.get(proxy.url + "/health") as resp:
            assert resp.status == 200
            body = await resp.json()
        assert body["backends_up"] == ["backend-au"]
        assert body["backends_down"] == ["backend-u"]
        async with proxy.app.session.post(proxy.url + "/v1/chat/completions",
                                          json={"model": "pool", "messages": [{"role": "user", "content": "oi"}]}) as resp:
            assert resp.status == 200
            assert (await resp.json())["backend"] == "backend-au"
        # nenhum backend com contrato => D2 desligado, nao bloqueado
        assert proxy.app.kv_tiers_blocker is None
        assert proxy.app.tiers is None
    finally:
        await saudavel.stop()


async def test_backend_sem_contrato_sai_do_d2_e_o_router_fica(tmp_path):
    router = Engine("backend-u", hot=tmp_path / "hot", cold=tmp_path / "cold",
                    models={"backend-l": "engine-backend-l"})
    legado = Engine("backend-au")          # nao anuncia save_budget_v1
    await router.start()
    await legado.start()
    app = await open_session(App(build_cfg(tmp_path, [direct_backend(legado), router_backend(router)])))
    try:
        assert await app._start_tiers() is True
        assert app.kv_tiers_blocker is None
        assert app.tier_backends == {"backend-u"}
        assert app.tiers_for("backend-u") is app.tiers
        assert app.tiers is not None
        assert app.tiers_for("backend-au") is None
        assert app.modes["backend-u"].ctl.tiers is app.tiers
    finally:
        if app.session and not app.session.closed:
            await app.session.close()
        await router.stop()
        await legado.stop()


async def test_tier_reativa_quando_o_router_volta(tmp_path, start_proxy):
    """Backend volta: o D2 entra sozinho, sem restart do proxy."""
    port = free_port()
    router = Engine("backend-u", port=port, hot=tmp_path / "hot", cold=tmp_path / "cold",
                    models={"backend-l": "engine-backend-l"})
    saudavel = Engine("backend-au")
    await saudavel.start()
    try:
        proxy = await start_proxy(build_cfg(tmp_path, [direct_backend(saudavel),
                                                      router_backend(router)]))
        app = proxy.app
        assert app.tier_backends == set()
        assert app.tiers is None
        await router.start()                       # backend-u volta
        await app.check_all()                      # health o ve de pe e agenda a reativacao
        for _ in range(50):
            if app.tiers is not None and "backend-u" in app.tier_backends:
                break
            if app._tier_retry_task is not None:
                await app._tier_retry_task
            else:
                await app._reconcile_tiers()
            await asyncio.sleep(0.01)
        assert app.tiers is not None
        assert app.tier_backends == {"backend-u"}
        assert app.tiers_for("backend-u") is app.tiers
        assert app.kv_tiers_blocker is None
        async with app.session.get(proxy.url + "/health") as resp:
            assert resp.status == 200
    finally:
        await router.stop()
        await saudavel.stop()


async def test_gate_do_writer_save_budget_v1_permanece_fechado(tmp_path):
    """Sem `enforced`/bound valido ou com raizes erradas o backend NAO entra no D2."""
    sem_gate = Engine("backend-u", hot=tmp_path / "hot", cold=tmp_path / "cold",
                      models={"backend-l": "engine-backend-l"}, contract=False)
    raizes_erradas = Engine("backend-au", hot=tmp_path / "hot", cold=tmp_path / "cold",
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
    router = Engine("backend-u", hot=tmp_path / "hot", cold=ausente,
                    models={"backend-l": "engine-backend-l"})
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
    """Connect pendurado (sem RST) nao pode segurar a ativacao: prazo proprio por backend.

    t2720 (#3 do brief `t-pool-admissao-p3`): o limiar ABSOLUTO de 5 s saiu. Ele reprovava
    por carga da maquina, nao por codigo — a t2716 mediu 1 falha em 5 repeticoes no control-host
    com load 15-18 (`work/t2716/gates.md` §3), e nenhuma delas era regressao.

    A prova agora e' estrutural e **por backend**, sem comparar duas subidas inteiras (essa
    subtracao carregava o ruido de agendamento do CT e reprovava sem regressao):

    1. a conexao do backend mudo e' ABANDONADA pelo pool — o servidor falso registra o
       fechamento **sem nunca ter respondido** (`answered == 0`);
    2. o tempo que o pool **segurou** aquela conexao (`max_lifetime`) cabe no prazo POR
       BACKEND declarado (`kv_tiers_handshake_timeout_s`) vezes o fator de cancelamento. E'
       a medida da coisa certa: com o bootstrap pendurado no connect (o defeito da t1754),
       esse numero vai ate' o timeout do socket, nao ate' o prazo do handshake — e nao se
       mistura com o tempo dos outros backends;
    3. o backend sao entra no tier e o mudo fica de fora, com o pool de pe.
    """
    # Prazo POR BACKEND generoso para o caminho sadio (o handshake completo sao duas
    # leituras + a montagem do store) e folgado para a carga de um CT compartilhado; o
    # `handoff_timeout_s` alto de proposito: assim o UNICO limite do connect pendurado e'
    # o prazo por backend — se o `wait_for` do `_tier_handshake` sumir, o mute vive ate'
    # esse timeout (120 s) e a prova reprova na hora.
    orcamento = 3.0
    fator = 1.5             # cancelamento de connect pendurado em CT carregado

    mudo = Mute()
    await mudo.start()
    saudavel = Engine("backend-au", hot=tmp_path / "hot", cold=tmp_path / "cold",
                      roots=[str(tmp_path / "hot"), str(tmp_path / "cold")])
    await saudavel.start()
    app = None
    try:
        app = App(build_cfg(tmp_path, [direct_backend(saudavel), router_backend(mudo)],
                            kv_tiers_handshake_timeout_s=orcamento,
                            handoff_timeout_s=120.0, connect_timeout_s=30.0))
        await open_session(app)
        assert await app._start_tiers() is True
        # (1) estrutural: o mudo nunca respondeu e a conexao foi abandonada pelo pool.
        #     O EOF chega ao servidor falso no proximo ciclo do laco (o pool fecha o socket
        #     ao cancelar o handshake), entao espera-se o FATO observavel, nao um tempo: o
        #     limite aqui e' de iteracoes, nao de relogio.
        for _ in range(100):
            if mudo.closed:
                break
            await asyncio.sleep(0.01)
        assert mudo.answered == 0, "o backend mudo respondeu — a prova estrutural perdeu o sentido"
        assert mudo.opens >= 1 and mudo.closed >= 1, (
            f"o pool nao abandonou o connect do backend mudo (abertos={mudo.opens}, "
            f"fechados={mudo.closed})")
        # (2) o custo do mudo e' o prazo POR BACKEND, nao a subida inteira
        assert mudo.max_lifetime <= orcamento * fator, (
            f"o pool segurou o connect do backend mudo por {mudo.max_lifetime:.2f}s "
            f"(prazo por backend {orcamento:.2f}s x {fator:g}): a ativacao esperou o connect")
        # (3) o resultado funcional da subida
        assert app.tiers is not None
        assert app.tier_backends == {"backend-au"}
        assert app.tiers_for("backend-au") is app.tiers
        assert app.tiers_for("backend-u") is None
        assert app.kv_tiers_blocker is None
    finally:
        if app is not None and app.session and not app.session.closed:
            await app.session.close()
        await mudo.stop()
        await saudavel.stop()
