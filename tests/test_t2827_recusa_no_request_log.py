"""t2827 — o motivo da recusa vai ao request-log; a serie de status sobrevive ao restart.

Contexto (t2827 §4): de 03/12 00:00 a 07/12 08:30 o pool respondeu 503 em 2 654 de 4 811
pedidos (55%). O motivo real de cada recusa ja' era calculado e viajava no cabecalho
`X-Pool-Reason` (t2395/t2523), mas nunca era gravado: classificar aquele 55% exigia cruzar
o journal com o codigo a mao. E `pool_http_requests_total{route,status}` — o unico contador
de saida do pool — era o unico fora do retrato do `CounterStore`, entao cada um dos 36
restarts do periodo (todos deploy) apagava a serie.
"""
import time

from aiohttp import web

from pool_proxy.http.endpoints import EndpointsMixin
from pool_proxy.obs import request_log as rl
from pool_proxy.obs.metrics import Metrics


# --------------------------------------------------------------- request-log: motivo
def test_refusal_grava_motivo_normalizado():
    request = {}
    rl.begin(request)
    rl.refusal(request, 'gpu_window:setup_warmup')
    assert request[rl.REQLOG_KEY]['refusal'] == 'gpu_window:setup_warmup'


def test_refusal_normaliza_espaco_e_parentese():
    """`absent (engine_not_on_gpu)` e' um motivo real do scheduler: vira rotulo opaco."""
    request = {}
    rl.begin(request)
    rl.refusal(request, 'absent (engine_not_on_gpu)')
    valor = request[rl.REQLOG_KEY]['refusal']
    assert valor == 'absent_engine_not_on_gpu'
    assert rl._LABEL.match(valor)


def test_refusal_recusa_valor_invalido_ou_ausente():
    request = {}
    rl.begin(request)
    for invalido in (None, '', '   ', 42, ['window']):
        rl.refusal(request, invalido)
    assert 'refusal' not in request[rl.REQLOG_KEY]


def test_refusal_trunca_em_64_e_nao_quebra_o_registro():
    request = {}
    rl.begin(request)
    rl.refusal(request, 'x' * 200)
    assert len(request[rl.REQLOG_KEY]['refusal']) == 64
    # sem `begin` o helper nunca levanta
    rl.refusal({}, 'window')


def test_refusal_nao_aparece_em_200_por_ter_rota():
    """O campo e' o motivo da RECUSA: nao colide com `reason` (motivo da rota) de 200."""
    request = {}
    rl.begin(request)
    rl.backend(request, 'amd-block-35b', reason='scheduler_affinity')
    rec = request[rl.REQLOG_KEY]
    assert rec['reason'] == 'scheduler_affinity'
    assert 'refusal' not in rec


# --------------------------------------------------------------- borda HTTP
class _Clock:
    def now(self):
        return time.monotonic()

class _Handler(EndpointsMixin):
    """Só o middleware: nao precisa de App/pool para exercitar o caminho do cabecalho."""

    def __init__(self, status, headers=None, raise_status=None):
        self.metrics = Metrics()
        self.clock = _Clock()
        self.app = None
        self._status = status
        self._headers = headers or {}
        self._raise = raise_status

    async def _handler(self, request):
        if self._raise is not None:
            raise web.HTTPException(reason='x', status=self._raise)
        return web.json_response({'ok': True}, status=self._status, headers=self._headers)


async def _post(middleware_obj, headers=None):
    app = web.Application()
    app.middlewares.append(middleware_obj._request_metrics)
    app.router.add_post('/v1/chat/completions', middleware_obj._handler)
    from aiohttp.test_utils import TestClient, TestServer
    client = TestClient(TestServer(app))
    await client.start_server()
    try:
        visao = {}
        resp = await client.post('/v1/chat/completions', json={'model': 'x'})
        visao['status'] = resp.status
        visao['headers'] = dict(resp.headers)
        await resp.text()
        return visao
    finally:
        await client.close()


async def test_middleware_grava_motivo_da_recusa_no_request_log(monkeypatch):
    """503 com `X-Pool-Reason`: o registro final do pedido leva o motivo."""
    escritos = []
    monkeypatch.setattr(rl, 'finish', lambda request, status: escritos.append(
        (dict(request[rl.REQLOG_KEY]), status)))

    obj = _Handler(503, headers={'X-Pool-Reason': 'window'})
    visao = await _post(obj)
    assert visao['status'] == 503
    rec, status = escritos[-1]
    assert status == '503'
    assert rec['refusal'] == 'window'


async def test_middleware_nao_grava_motivo_em_200(monkeypatch):
    escritos = []
    monkeypatch.setattr(rl, 'finish', lambda request, status: escritos.append(
        (dict(request[rl.REQLOG_KEY]), status)))
    obj = _Handler(200, headers={'X-Pool-Reason': 'scheduler+cold:no_snapshot'})
    visao = await _post(obj)
    assert visao['status'] == 200
    rec, status = escritos[-1]
    assert status == '200'
    assert 'refusal' not in rec


# --------------------------------------------------------------- serie de status
def test_http_requests_entra_no_retrato_e_volta_somado():
    antigo = Metrics()
    antigo.http_request('/v1/chat/completions', '503')
    antigo.http_request('/v1/chat/completions', '503')
    antigo.http_request('/v1/embeddings', '502')
    retrato = antigo.counters_payload()
    # serializavel em JSON como o resto do retrato
    import json
    json.dumps(retrato)
    assert ['/v1/chat/completions', '503', 2] in retrato['http_requests']

    novo = Metrics()
    restored = novo.restore_counters(retrato)
    assert restored >= 2
    assert novo.http_requests[('/v1/chat/completions', '503')] == 2
    assert novo.http_requests[('/v1/embeddings', '502')] == 1
    # idempotente quanto a forma: segunda restauracao soma de novo (contador monotonico)
    novo.restore_counters(retrato)
    assert novo.http_requests[('/v1/chat/completions', '503')] == 4


def test_restore_counters_ignora_linha_malformada_de_http_requests():
    novo = Metrics()
    assert novo.restore_counters({'http_requests': [[1, 2], ['a', 'b', -3], None,
                                                     ['r', 's', 'x']]}) == 0
    assert sum(novo.http_requests.values()) == 0
