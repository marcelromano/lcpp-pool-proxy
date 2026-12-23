"""F-1139 — as cinco rotas `/pool/media/*` passam pela auth do cliente.

O middleware real (`App._client_auth`) e o registro real (`MediaService.add_routes`)
sao exercidos sobre servidores HTTP falsos: nenhum executor, engine, GPU ou relogio de
parede. As rotas autenticadas que chegam ao handler caem em 400/404 locais (modelo
desconhecido / corpo ausente), provando apenas que a porta de auth passou.

Regras fixadas:

* com `client_key_env` configurado: sem chave ou chave errada = 401; chave certa passa;
* sem `client_key_env` (default): 403 `auth_unconfigured` — `media.enabled` nunca abre
  TTS/STT/Comfy sem chave;
* o restante de `/pool/*` (drain, resume, vault/purge, setup, testjobs, gpu-window)
  continua isento do middleware porque cada handler tem chave propria; `/pool/plan`
  e as rotas `/v1/*` continuam com a chave do cliente; `/health` continua aberto.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from pool_proxy.app import App
from pool_proxy.config.media import parse_media
from pool_proxy.media.broker import LocalCardBroker
from pool_proxy.media.service import MediaService
from pool_proxy.poolplan import PLAN_PATH

pytestmark = pytest.mark.fast

KEY_ENV = "F1139_POOL_CLIENT_KEY"
KEY = "chave-f1139-nao-e-segredo-de-producao"

#: (metodo, caminho concreto, template registrado por `MediaService.add_routes`)
ROTAS_MIDIA = [
    ("POST", "/pool/media/v1/audio/transcriptions",
     "/pool/media/v1/audio/transcriptions"),
    ("POST", "/pool/media/comfy/imagem/jobs",
     "/pool/media/comfy/{product}/jobs"),
    ("GET", "/pool/media/comfy/jobs/job-inexistente",
     "/pool/media/comfy/jobs/{job_id}"),
    ("DELETE", "/pool/media/comfy/jobs/job-inexistente",
     "/pool/media/comfy/jobs/{job_id}"),
    ("GET", "/pool/media/stats", "/pool/media/stats"),
]

#: Rotas cuja chave e' do proprio handler — o middleware NAO pode exigir a do cliente.
ROTAS_ISENTAS = [
    ("POST", "/pool/drain"), ("POST", "/pool/resume"),
    ("POST", "/pool/vault/purge"), ("POST", "/pool/setup"),
    ("GET", "/pool/setup"), ("POST", "/pool/gpu-window"),
    ("POST", "/pool/gpu-window/evacuate"), ("GET", "/pool/stats"),
    ("GET", "/pool/testjobs"), ("POST", "/pool/testjobs"),
    ("DELETE", "/pool/testjobs/job-inexistente"),
]


def _raw_media() -> dict:
    """Config minima com um produto STT e um Comfy — registra exatamente as 5 rotas."""
    return {
        "enabled": True,
        "backends": {
            "stt-fake": {"kind": "stt", "host": "estudio", "unit": "u-3090",
                         "url": "http://127.0.0.1:1", "card": "u-3090", "vram_mib": 100},
            "comfy-fake": {"kind": "comfy", "host": "estudio", "unit": "u-3090",
                           "url": "http://127.0.0.1:1", "health_path": "/system_stats",
                           "card": "u-3090", "vram_mib": 100},
        },
        "products": {
            "stt": {"kind": "stt", "wait_s": 5, "idle_s": 0,
                    "aliases": {"stt/fake": {"chain": ["stt-fake"]}}},
            "imagem": {"kind": "comfy", "wait_s": 5, "idle_s": 0, "poll_s": 0.02,
                       "instances": ["comfy-fake"],
                       "workflows": {"wf": {"vram_mib": 100, "stages": ["diffusion"],
                                            "cards": ["u-3090"], "max_s": 10}}},
        },
    }


async def _probe(url):
    return False


def _web_app(client_key_env: str) -> web.Application:
    # `App.__new__`: os middlewares so' leem `cfg.settings.client_key_env`.
    dono = App.__new__(App)
    dono.cfg = SimpleNamespace(settings=SimpleNamespace(client_key_env=client_key_env))
    cfg = parse_media(_raw_media(), known_units={"u-3090"})
    svc = MediaService(cfg, broker=LocalCardBroker(lambda _u: None, {"u-3090": 23500}),
                       actuator=None, probe=_probe, session_getter=lambda: None)
    app = web.Application(middlewares=[dono._request_metrics, dono._client_auth])
    svc.add_routes(app)

    async def sentinel(request):
        return web.json_response({"passou": request.path})

    app.router.add_get(PLAN_PATH, sentinel)
    app.router.add_get("/v1/models", sentinel)
    app.router.add_get("/health", sentinel)
    for method, path in ROTAS_ISENTAS:
        app.router.add_route(method, path, sentinel)
    return app


async def _client(client_key_env: str):
    client = TestClient(TestServer(_web_app(client_key_env)))
    await client.start_server()
    return client


def _headers(chave: str | None) -> dict[str, str]:
    return {} if chave is None else {"Authorization": "Bearer " + chave}


async def _request(client, method: str, path: str, chave: str | None = None):
    return await client.request(method, path, headers=_headers(chave))


def test_registro_real_cobre_as_cinco_rotas_da_tabela():
    """A tabela do teste nao inventa caminho: sai do propio `add_routes`."""
    registradas = {(r.method, r.resource.canonical)
                   for r in _web_app(KEY_ENV).router.routes()}
    # GET e DELETE compartilham o mesmo template; as cinco operacoes devem existir.
    assert registradas >= {("POST", "/pool/media/v1/audio/transcriptions"),
                           ("POST", "/pool/media/comfy/{product}/jobs"),
                           ("GET", "/pool/media/comfy/jobs/{job_id}"),
                           ("DELETE", "/pool/media/comfy/jobs/{job_id}"),
                           ("GET", "/pool/media/stats")}


@pytest.mark.parametrize("metodo,caminho,_template", ROTAS_MIDIA)
async def test_sem_chave_e_chave_errada_dao_401(monkeypatch, metodo, caminho, _template):
    monkeypatch.setenv(KEY_ENV, KEY)
    client = await _client(KEY_ENV)
    try:
        for chave in (None, "errada"):
            r = await _request(client, metodo, caminho, chave)
            assert r.status == 401, (metodo, caminho, chave, r.status)
            assert (await r.json())["error"]["message"] == "unauthorized"
    finally:
        await client.close()


@pytest.mark.parametrize("metodo,caminho,_template", ROTAS_MIDIA)
async def test_chave_certa_passa_pela_porta_de_auth(monkeypatch, metodo, caminho, _template):
    monkeypatch.setenv(KEY_ENV, KEY)
    client = await _client(KEY_ENV)
    try:
        r = await _request(client, metodo, caminho, KEY)
        # O handler local pode responder 200/400/404; nao pode responder 401/403.
        assert r.status not in (401, 403), (metodo, caminho, r.status)
    finally:
        await client.close()


@pytest.mark.parametrize("metodo,caminho,_template", ROTAS_MIDIA)
async def test_sem_client_key_env_midia_e_fail_closed(monkeypatch, metodo, caminho, _template):
    # Mesmo que alguem exporte uma variavel qualquer, sem o nome configurado ha 403.
    monkeypatch.setenv(KEY_ENV, KEY)
    client = await _client("")
    try:
        r = await _request(client, metodo, caminho, KEY)
        assert r.status == 403, (metodo, caminho, r.status)
        assert "client_key_env" in (await r.json())["error"]["message"]
    finally:
        await client.close()


async def test_env_configurado_sem_valor_da_401(monkeypatch):
    monkeypatch.setenv(KEY_ENV, "")
    client = await _client(KEY_ENV)
    try:
        r = await _request(client, "GET", "/pool/media/stats")
        assert r.status == 401
    finally:
        await client.close()


@pytest.mark.parametrize("metodo,caminho", ROTAS_ISENTAS)
async def test_demais_rotas_pool_continuam_isentas(monkeypatch, metodo, caminho):
    monkeypatch.setenv(KEY_ENV, KEY)
    client = await _client(KEY_ENV)
    try:
        r = await _request(client, metodo, caminho)
        assert r.status == 200, (metodo, caminho, r.status)
        assert (await r.json())["passou"] == caminho
    finally:
        await client.close()


async def test_plan_v1_e_health_mantem_comportamento(monkeypatch):
    monkeypatch.setenv(KEY_ENV, KEY)
    client = await _client(KEY_ENV)
    try:
        for caminho in (PLAN_PATH, "/v1/models"):
            assert (await _request(client, "GET", caminho)).status == 401
            r = await _request(client, "GET", caminho, KEY)
            assert r.status == 200 and (await r.json())["passou"] == caminho
        assert (await _request(client, "GET", "/health")).status == 200
    finally:
        await client.close()
