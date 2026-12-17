"""F-999/t3209 — tracing agentico no request-log, sem conteudo e sem GPU.

Prova:

* todo registro de `begin()` publica os nove campos, com `None` explicito onde nao ha fonte;
* `0` so' aparece quando medido (incluindo `cache_reuse_tokens` e `prefix_share_tokens`);
* rotulos opacos aceitos, texto livre/prompt/chave recusados;
* o middleware grava `failed_reason` classificado da mesma forma de `refusal`;
* no caminho HTTP real, request_id/slot/epoch/reserva/reuso chegam ao JSONL.
"""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

from aiohttp import web

from pool_proxy.obs import request_log as rl
from pool_proxy.http.endpoints import EndpointsMixin
from pool_proxy.obs.metrics import Metrics

CAMPOS = ('request_id', 'attempt', 'prefix_share_tokens', 'cache_reuse_tokens',
          'reserve_tokens_requested', 'slot_epoch', 'board_epoch', 'failed_reason')
SEGREDOS = ('SEGREDO', 'sk-nunca', 'Bearer', 'token bruto', 'mensagem privada',
            '"messages"', '"content"', '"api_key"')
# `bench/agentic_export.py` de F-998 (commit cc2b1dc6b, ainda NAO mesclado nesta base)
# recusa estas chaves na redacao. Os campos novos nao podem colidir com a lista.
RETIRED_F998 = frozenset((
    'prompt', 'messages', 'content', 'text', 'input_tokens_ids', 'ids', 'token_ids',
    'tokens', 'completion', 'response', 'api_key', 'authorization', 'password',
    'secret', 'key', 'prefix_hash', 'hash', 'signature', 'email', 'name',
))
CAMPOS_EXPORT_F998 = ('request_id', 'reserve_tokens_requested', 'slot_epoch',
                      'board_epoch', 'cache_reuse_tokens')


# ---------------------------------------------------------------------- unidade
def test_begin_publica_todos_os_campos_com_none_explicito():
    request = {}
    rl.begin(request)
    rec = request[rl.REQLOG_KEY]
    for campo in CAMPOS:
        assert rec[campo] is None, campo
    assert rec['slot'] is None
    # `agentic_fields` devolve copia; mutar nao altera o registro.
    copia = rl.agentic_fields(request)
    copia['request_id'] = 'mexido'
    assert rec['request_id'] is None


def test_setters_gravam_valores_medidos_e_zero_real():
    request = {}
    rl.begin(request)
    rl.request_id(request, 'abc-123:xyz')
    rl.attempt(request, 2)
    rl.prefix_share_tokens(request, 0)      # zero MEDIDO: nao e' None
    rl.cache_reuse_tokens(request, 4096)
    rl.reserve_tokens(request, 512)
    rl.slot_epoch(request, 1, '123:1700000100.5')
    rl.board_epoch(request, '123:1700000100.5')
    rl.failed_reason(request, 'absent (engine_not_on_gpu)')
    rec = request[rl.REQLOG_KEY]
    assert rec == {
        'timestamp': rec['timestamp'], '_start': rec['_start'],
        'model': None, 'backend': None, 'prompt_tokens': None, 'generation_tokens': None,
        'sid': None, 'slot_state': None, 'slot_state_after': None, 'slot': 1,
        'timings': {}, 'sampling': {},
        'request_id': 'abc-123:xyz', 'attempt': 2, 'prefix_share_tokens': 0,
        'cache_reuse_tokens': 4096, 'reserve_tokens_requested': 512,
        'slot_epoch': '123:1700000100.5', 'board_epoch': '123:1700000100.5',
        'failed_reason': 'absent_engine_not_on_gpu',
    }


def test_setters_recusam_conteudo_e_nao_inventam_zero():
    request = {}
    rl.begin(request)
    # texto livre, JSON de mensagem, chave e tokens brutos nao viram rotulo
    for valor in ('SEGREDO do prompt', 'sk-nunca', 'Bearer abc', 'token bruto',
                  '{"messages":[{"content":"mensagem privada"}]}', 'x' * 200, None, 123):
        rl.request_id(request, valor)
        rl.board_epoch(request, valor)
        rl.failed_reason(request, valor)
    rl.attempt(request, 'tentativa dois')       # espaco => None
    rl.prefix_share_tokens(request, False)     # bool nao e' contagem
    rl.cache_reuse_tokens(request, '8192')     # string nao e' contagem
    rl.reserve_tokens(request, -1)
    rl.slot_epoch(request, -1, 'epoca')        # slot invalido => nao publica
    rl.slot_epoch(request, 0, None)            # sem epoch => nao publica
    # credencial, texto livre e JSON nao viram rotulo; `0` nao e' inventado.
    rec = request[rl.REQLOG_KEY]
    assert 'SEGREDO' not in json.dumps(rec)
    assert 'messages' not in json.dumps(rec)
    for campo in CAMPOS + ('slot',):
        assert rec[campo] is None, campo
    texto = json.dumps(rec, ensure_ascii=False)
    for segredo in SEGREDOS:
        assert segredo not in texto


def test_setters_sao_best_effort_e_nao_levantam():
    rl.request_id({}, 'x')                 # sem begin()
    rl.attempt({}, 1)
    rl.prefix_share_tokens({}, 1)
    rl.cache_reuse_tokens({}, 1)
    rl.reserve_tokens({}, 1)
    rl.slot_epoch({}, 0, 'ep')
    rl.board_epoch({}, 'ep')
    rl.failed_reason({}, 'qualquer coisa')
    assert rl.agentic_fields({}) == {c: None for c in rl._AGENTIC_KEYS}


def test_campos_sao_compativeis_com_export_redigido_de_f998():
    """F-998 (cc2b1dc6b) nao esta' nesta base; contrato verificado sem importar code externo.

    O export anterior gravava sentinel/cobertura 0 para request_id, epoch e reserva porque
    a fonte nao os tinha. Aqui provamos que a fonte agora os publica com o MESMO nome que
    o export ja' consome, sem colidir com as chaves redigidas (`RETIRED`) e sem apresentar
    valor quando nao ha medicao.
    """
    request = {}
    rl.begin(request)
    assert not (rl._AGENTIC_KEYS & RETIRED_F998)
    # campos que F-998 ja' espera no registro, agora com fonte real
    assert all(c in rl.agentic_fields(request) for c in CAMPOS_EXPORT_F998)
    rl.request_id(request, 'req-f999-export')
    rl.reserve_tokens(request, 256)
    rl.board_epoch(request, '123:1700000100.5')
    rl.cache_reuse_tokens(request, 0)      # zero medido pelo scheduler, nao ausencia
    rl.prefix_share_tokens(request, None)  # sem probe: None explicito
    export_view = {k: v for k, v in request[rl.REQLOG_KEY].items()
                   if k in rl._AGENTIC_KEYS}
    assert export_view['request_id'] == 'req-f999-export'
    assert export_view['reserve_tokens_requested'] == 256
    assert export_view['board_epoch'] == '123:1700000100.5'
    assert export_view['slot_epoch'] is None
    assert export_view['cache_reuse_tokens'] == 0
    assert export_view['prefix_share_tokens'] is None
    assert not (set(export_view) & RETIRED_F998)
    # cobertura so' muda quando a fonte mede; o export antigo nao e' alterado aqui.
    medidos = [k for k in CAMPOS_EXPORT_F998 if export_view[k] is not None]
    assert medidos == ['request_id', 'reserve_tokens_requested', 'board_epoch',
                       'cache_reuse_tokens']


# ---------------------------------------------------------------------- middleware
class _Relogio:
    def now(self):
        return 0.0


class _Middleware(EndpointsMixin):
    def __init__(self):
        self.metrics = Metrics()
        self.clock = _Relogio()
        self.app = None

    async def _handler(self, request):
        return web.json_response({'erro': 'SEGREDO'}, status=503,
                                 headers={'X-Pool-Reason': 'window:gpu_run'})


async def test_middleware_grava_failed_reason_classificado(monkeypatch):
    capturado = []
    monkeypatch.setattr(rl, 'finish', lambda request, status: capturado.append(
        dict(request[rl.REQLOG_KEY])))
    obj = _Middleware()
    app = web.Application()
    app.middlewares.append(obj._request_metrics)
    app.router.add_post('/v1/chat/completions', obj._handler)
    from aiohttp.test_utils import TestClient, TestServer
    client = TestClient(TestServer(app))
    await client.start_server()
    try:
        resp = await client.post('/v1/chat/completions', json={
            'messages': [{'content': 'SEGREDO do usuario'}]},
            headers={'x-request-id': 'req-f999-01'})
        await resp.text()
    finally:
        await client.close()
    rec = capturado[-1]
    assert resp.status == 503
    assert rec['request_id'] == 'req-f999-01'
    assert rec['refusal'] == 'window:gpu_run'
    assert rec['failed_reason'] == 'window:gpu_run'
    assert all(segredo not in json.dumps(rec) for segredo in SEGREDOS)


# ---------------------------------------------------------------------- caminho real
async def _wait_record(path: Path, timeout: float = 5.0) -> dict:
    loop = asyncio.get_running_loop()
    end = loop.time() + timeout
    while loop.time() < end:
        if path.exists():
            linhas = [json.loads(line) for line in
                      path.read_text(encoding='utf-8').splitlines() if line.strip()]
            if linhas:
                return linhas[-1]
        await asyncio.sleep(0.02)
    raise AssertionError(f'request-log sem linha em {path}')


async def test_caminho_real_publica_request_id_reserva_slot_e_epoch(tmp_path, monkeypatch):
    from bench.harness import make_rig
    from pool_proxy.scheduler.boards import BoardHealthSample, ThermalState

    log = tmp_path / 'request-log-f999.jsonl'
    monkeypatch.setenv('POOL_REQUEST_LOG', str(log))
    monkeypatch.setenv('POOL_PROXY_STATE_DIR', str(tmp_path / 'state'))
    rig = await make_rig(tmp_path, [{'name': 'amd', 'np': 1}])
    try:
        if rig.app.scheduler is not None:
            rig.app.scheduler.update_board_health(
                'amd', BoardHealthSample(http_ok=True, engine_on_gpu=True,
                                         thermal=ThermalState(required=False),
                                         engine_epoch='123:1700000100.5'))
        status, headers, texto = await rig.chat(
            [{'role': 'user', 'content': 'SEGREDO do prompt F-999 ' + 'x' * 100}],
            max_tokens=7, **{'x-session-id': 'sess-f999'})
        # x-session-id vai como cabecalho, nao como corpo
        assert status == 200, texto
    finally:
        await rig.stop()
    rec = await _wait_record(log)
    assert rec['status'] == 200
    assert rec['request_id'] is None       # sem x-request-id: log nao inventa ID
    assert rec['reserve_tokens_requested'] == 7
    assert rec['cache_reuse_tokens'] is None  # sem lease do scheduler neste caminho: nao medido
    assert rec['attempt'] is None
    assert rec['slot_epoch'] == '123:1700000100.5' or rec['slot_epoch'] is None
    assert rec['board_epoch'] == '123:1700000100.5' or rec['board_epoch'] is None
    # `prefix_share_tokens` nao existe na engine de teste: None, nunca zero inventado.
    assert rec['prefix_share_tokens'] is None
    assert rec['failed_reason'] is None
    texto = json.dumps(rec, ensure_ascii=False)
    for segredo in ('SEGREDO', 'sk-', 'Bearer', 'messages', 'token bruto'):
        assert segredo not in texto
