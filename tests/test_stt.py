import asyncio
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import aiohttp
import pytest
import yaml
from aiohttp import web

from conftest import Fake
from pool_proxy.config import from_dict
from pool_proxy.stt import LEGACY, OPENAI, SMALL, TURBO


class Whisper(Fake):
    status = 200
    hold = None

    def extra_routes(self, app):
        app.router.add_post(LEGACY, self.infer)

    async def infer(self, req):
        reader = await req.multipart()
        parts = {}
        async for field in reader:
            if field.name == 'file':
                assert field.filename == 'audio'
            parts[field.name] = bytes(await field.read())
        assert 'Authorization' not in req.headers
        self.requests.append(parts)
        if self.hold:
            await self.hold.wait()
        if self.status != 200:
            return web.json_response({'error': 'private body not for client'}, status=self.status)
        if parts.get('response_format') == b'text':
            return web.Response(text=f'{self.name} transcription')
        return web.json_response({'text': f'{self.name} transcription'})


def form(model=TURBO, audio=b'as-if-wav', text=False):
    f = aiohttp.FormData()
    f.add_field('language', 'pt')
    if model:
        f.add_field('model', model)
    if text:
        f.add_field('response_format', 'text')
    f.add_field('file', audio, filename='private-user-filename.ogg')
    return f


async def post(p, path=OPENAI, data=None, auth='secret'):
    async with p.http.post(p.url + path, data=data or form(),
                           headers={'Authorization': 'Bearer '+auth}) as r:
        return r.status, r.headers.get('X-Pool-STT-Backend'), await r.text()


@pytest.fixture
async def service(env, monkeypatch):
    monkeypatch.setenv('STT_TEST_KEY', 'secret')
    cpu, gpu = await Whisper('cpu').start(), await Whisper('gpu').start()
    p = await env([cpu], [{}], client_key_env='STT_TEST_KEY',
                  stt={'cpu_url': cpu.url, 'max_file_bytes': 20})
    yield p, cpu, gpu
    await gpu.stop()


def mock_gpu(p, gpu, monkeypatch):
    stt = p.app.stt
    state = p.app.pool.states['cpu']
    s = NS(setup='S-MIX', switching=None, boards={'cpu': NS(inflight=0, draining=False, switching=False)},
           gpu_windows=NS(enabled=True, fine_active=False, blocked=lambda _: False,
                          refresh=AsyncMock()))
    a = NS(run=AsyncMock(return_value=True))
    monkeypatch.setattr(stt, 'actuator', a)
    monkeypatch.setattr(stt.profile, 'url', gpu.url)
    monkeypatch.setattr(stt.profile, 'companion', 'cpu')
    monkeypatch.setattr(stt.profile, 'idle_s', .04)
    monkeypatch.setattr(stt.profile, 'inference_s', .15)
    # t2447: as instancias de teste rodam com o sidecar "ligado" (o hedge exige isso)
    monkeypatch.setattr(stt.profile, 'enabled', True)
    monkeypatch.setattr(p.app, 'scheduler', s)
    state.healthy = True
    return stt, a, s


async def test_cpu_routes_auth_limits_and_metrics(service):
    p, cpu, _ = service
    assert (await post(p, auth='bad'))[0] == 401
    assert (await post(p, data=form(None)))[0] == 400
    assert (await post(p, data=form(audio=b'x'*21)))[0] == 413
    assert not cpu.requests
    assert await post(p, LEGACY, form(None, text=True)) == (200, SMALL, 'cpu transcription')
    assert (await post(p, data=form(SMALL)))[:2] == (200, SMALL)
    assert all('model' not in parts for parts in cpu.requests)
    async with p.http.get(p.url+'/metrics', headers={'Authorization': 'Bearer secret'}) as r:
        out = await r.text()
    assert 'pool_stt_total{backend="fallback",result="disabled"} 1' in out
    assert 'pool_http_requests_total{route="/inference",status="200"}' in out


async def test_gpu_warm_reuse_expires_without_llm_lifecycle(service, monkeypatch):
    p, cpu, gpu = service
    with monkeypatch.context() as m:
        stt, a, _ = mock_gpu(p, gpu, m)
        try:
            assert (await post(p))[:2] == (200, 'whisper-turbo')
            assert (await post(p))[:2] == (200, 'whisper-turbo')
            await asyncio.wait_for(stt.ttl, timeout=1)
            assert [c.args for c in a.run.await_args_list] == [('start', TURBO), ('stop', TURBO)]
            assert not stt.warm and not cpu.requests
        finally:
            await stt.close()


@pytest.mark.parametrize('refusal', ['window', 'busy', 'setup'])
async def test_blocked_gpu_never_starts(service, monkeypatch, refusal):
    p, cpu, gpu = service
    with monkeypatch.context() as m:
        stt, a, s = mock_gpu(p, gpu, m)
        # t2441: a espera limitada pela placa tem teste próprio (test_t2441_stt_wait.py);
        # aqui o contrato é só "recusa não sobe engine".
        stt.profile.wait_s = 0
        if refusal == 'window':
            s.gpu_windows.blocked = lambda _: True
        elif refusal == 'busy':
            s.boards['cpu'].inflight = 1
        else:
            s.switching = 'S-INK'
        assert (await post(p))[:2] == (200, SMALL)
        assert stt.counts['fallback', refusal] == 1
        a.run.assert_not_awaited()
        assert not gpu.requests


@pytest.mark.parametrize('status', [400, 503])
async def test_gpu_replays_only_on_backend_failure(service, monkeypatch, status):
    p, cpu, gpu = service
    gpu.status = status
    with monkeypatch.context() as m:
        stt, a, _ = mock_gpu(p, gpu, m)
        try:
            r = await post(p)
            if status == 400:
                assert r[0] == 400 and 'private' not in r[2] and not cpu.requests
            else:
                assert r[:2] == (200, SMALL) and len(cpu.requests) == 1
                a.run.assert_awaited_with('stop', TURBO)
        finally:
            await stt.close()


async def test_inference_timeout_and_stop_failure_do_not_wedge_cpu(service, monkeypatch):
    p, cpu, gpu = service
    gpu.hold = asyncio.Event()
    with monkeypatch.context() as m:
        stt, a, _ = mock_gpu(p, gpu, m)
        a.run.side_effect = lambda action, _name: action != 'stop'
        try:
            assert (await post(p))[:2] == (200, SMALL)
            assert stt.need_stop and not stt.gpu_busy and not stt.warm
            assert not await stt.fence('u-3090')
            assert stt.counts['fallback', 'upstream'] == 1
        finally:
            gpu.hold.set()
            await stt.close()


def test_gpu_requires_disjoint_unit_and_real_queue():
    path = Path(__file__).resolve().parents[1] / 'deploy/config-t2318-combined.yaml'
    doc = yaml.safe_load(path.read_text(encoding='utf-8'))
    stt = doc['settings']['stt']['on_demand']
    stt['enabled'] = True
    assert from_dict(doc).settings.stt.on_demand.enabled
    stt['service'] = 'backend-ae'
    with pytest.raises(ValueError, match='unit própria'):
        from_dict(doc)
    stt['service'] = 'whisper-turbo'
    stt['unit'] = 'nowhere'
    with pytest.raises(ValueError, match='fila'):
        from_dict(doc)
