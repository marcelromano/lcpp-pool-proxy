"""F-1015 — `prefix_share_tokens` alimentado pelo `n_prefix_shared` do `/slots`.

Semana de testa:

1. `prefix_share_count` so aceita o inteiro publicado pela engine (0 medido entra; bool,
   negativo, texto, float, ausente e valor fora do teto nao viram contagem);
2. o probe guarda o contador do SLOT ESCOLHIDO, nao o de outro slot, e nao muda a escolha;
3. `App._record_prefix` grava o valor do BACKEND atendido e `None` quando a fonte e' de outro
   backend;
4. caminho HTTP real com engine falsa exp24 + `--prefix-share`: a linha do request-log traz
   o numero publicado, `0` publicado ou `None` explicito sem o campo.

O contador e' o da ultima requisicao lida no slot (`/slots` snapshot do probe, com TTL), NAO
uma medida do pedido corrente. Nenhum valor e' derivado de `kv_capacity`, `cache_n`,
`prefix_reusable_tokens` ou tamanho do prompt.
"""
from __future__ import annotations

import asyncio
import json
import types

import pytest
from aiohttp import web

from pool_proxy.app import DROP_REQ, App
from pool_proxy.config import Settings
from pool_proxy.obs import request_log as rl
from pool_proxy.routing import RequestInfo
from pool_proxy.routing.probe import Affinity, prefix_share_count
from test_probe import Exp24Fake, conv, follow, prime


# ----------------------------------------------------------- validação da fonte
@pytest.mark.parametrize("valor, esperado", [
    (0, 0), (77, 77), (2**31 - 1, 2**31 - 1),
    (True, None), (False, None), (-1, None), (2**31, None),
    ("77", None), (77.0, None), (None, None), ({}, None),
])
def test_prefix_share_count_valor_inteiro_publicado(valor, esperado):
    assert prefix_share_count(valor) == esperado


def test_affinity_nova_coluna_nao_muda_contrato_dos_outros_campos():
    a = Affinity(8192, 1, 2048, 6144)
    assert a.prefix_share_tokens is None
    assert (a.reuse, a.slot, a.exclusive_cells, a.shared_cells) == (8192, 1, 2048, 6144)


# ------------------------------------------------------------- probe -> Affinity
class ShareFake(Exp24Fake):
    """Exp24Fake com `n_prefix_shared` por slot (coleta o JSON que o pai ja' publica)."""

    def __init__(self, name, **kw):
        super().__init__(name, **kw)
        self.share: dict[int, object] = {}

    async def _slots(self, request):
        resp = await super()._slots(request)
        rows = json.loads(resp.text)
        for row in rows:
            if row["id"] in self.share:
                row["n_prefix_shared"] = self.share[row["id"]]
        return web.json_response(rows)


async def _affinity(env, share, *, nslots=2):
    a = ShareFake("a", nslots=nslots)
    a.share = share
    p = await env([a], [{"np": nslots, "decode_tps": 30}],
                  probe_slots_ttl_s=0, probe_prefix_hash_exact=True)
    base = conv(2000, "q1")
    prime(a, 1, base)                      # slot 1 e' o dono do prefixo
    res = await p.app.probe.analyze([p.app.pool.states["a"]],
                                    {"messages": follow(base, "q2")})
    return p, a, res


async def test_probe_guarda_contador_do_slot_escolhido(env):
    p, _a, res = await _affinity(env, {0: 999, 1: 512})
    try:
        affinity = res.backends["a"]
        assert affinity.slot == 1
        assert affinity.reuse > 0
        assert affinity.prefix_share_tokens == 512       # NAO o 999 do outro slot
    finally:
        await p.stop()


async def test_probe_zero_publicado_e_zero_medido(env):
    p, _a, res = await _affinity(env, {0: 8, 1: 0})
    try:
        assert res.backends["a"].prefix_share_tokens == 0
    finally:
        await p.stop()


@pytest.mark.parametrize("valor", [True, -1, "256", 1.5, 2**31])
async def test_probe_descarta_contador_invalido_sem_inventar_zero(env, valor):
    p, _a, res = await _affinity(env, {0: 4, 1: valor})
    try:
        assert res.backends["a"].slot == 1                # rota intacta
        assert res.backends["a"].prefix_share_tokens is None
    finally:
        await p.stop()


async def test_probe_sem_campo_fica_sem_contador(env):
    p, _a, res = await _affinity(env, {0: 4})
    try:
        assert res.backends["a"].slot == 1
        assert res.backends["a"].prefix_share_tokens is None
    finally:
        await p.stop()


# ------------------------------------------------------- App._record_prefix
def _info(prefix_share=None, reuse=None):
    info = RequestInfo.from_body(
        {"model": "pool", "messages": [{"role": "user", "content": "oi"}]}, Settings())
    info.est_prompt_tokens, info.exact_tokens = 1000, True
    info.reuse = reuse if reuse is not None else {"a": 256}
    info.prefix_share = prefix_share or {}
    return info


def _app():
    app = object.__new__(App)
    app.scheduler = types.SimpleNamespace(boards={})
    app.pool = types.SimpleNamespace(states={})
    app.metrics = None
    return app


@pytest.mark.parametrize("valor, esperado", [(512, 512), (0, 0), (None, None)])
def test_record_prefix_grava_contador_do_backend_atendido(valor, esperado):
    app, request = _app(), {}
    rl.begin(request)
    app._record_prefix(request, _info({"a": valor}), types.SimpleNamespace(
        cfg=types.SimpleNamespace(name="a")))
    assert request[rl.REQLOG_KEY]["prefix_share_tokens"] == esperado
    assert request[rl.REQLOG_KEY]["prefix_reusable_tokens"]["backend"] == 256


def test_record_prefix_nao_pega_contador_de_outro_backend():
    app, request = _app(), {}
    rl.begin(request)
    app._record_prefix(request, _info({"b": 999}), types.SimpleNamespace(
        cfg=types.SimpleNamespace(name="a")))
    assert request[rl.REQLOG_KEY]["prefix_share_tokens"] is None


def test_record_prefix_invalido_nao_vira_contagem():
    app, request = _app(), {}
    rl.begin(request)
    app._record_prefix(request, _info({"a": True}), types.SimpleNamespace(
        cfg=types.SimpleNamespace(name="a")))
    assert request[rl.REQLOG_KEY]["prefix_share_tokens"] is None


# -------------------------------------------------------- caminho HTTP real
async def _wait_record(path, expected=2, timeout=2.0):
    """Espera `expected` registros COMPLETOS (nao apenas a 1a linha do escritor).

    O request-log e' escrito por uma thread em background: ler `rows[-1]` na 1a
    linha disponivel devolvia o registro da 1a conversa (sem prefixo) antes de a
    thread ter gravado o da 2a (t2774/F-1015). Esperar o evento de quantidade de
    linhas completas remove a corrida sem depender de sleep.
    """
    loop = asyncio.get_running_loop()
    end = loop.time() + timeout
    rows = []
    while loop.time() < end:
        if path.exists():
            lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
            if all(line.endswith("\n") for line in lines):
                rows = [json.loads(line) for line in lines if line.strip()]
                if len(rows) >= expected:
                    assert len(rows) == expected, (
                        f"request-log com {len(rows)} registros, esperado {expected} em {path}")
                    return rows[-1]
        await asyncio.sleep(0.02)
    raise AssertionError(
        f"request-log com {len(rows)} linha(s) completa(s), esperado {expected} em {path}")


async def _real_chat(tmp_path, monkeypatch, share):
    path = tmp_path / "request-log-f1015.jsonl"
    monkeypatch.setenv("POOL_REQUEST_LOG", str(path))
    monkeypatch.setenv("POOL_PROXY_STATE_DIR", str(tmp_path / "state"))
    rl.reset()                         # aplica o caminho novo ao handler singleton
    from bench import engine as bench_engine
    from bench.harness import make_rig

    # A fake do harness publica /slots; envolve o handler ANTES de registrar as rotas.
    slots_orig = bench_engine.FakeEngine.slots

    async def slots(self, request):
        resp = await slots_orig(self, request)
        rows = json.loads(resp.text)
        for row in rows:
            if row["id"] in share:
                row["n_prefix_shared"] = share[row["id"]]
        return web.json_response(rows)

    monkeypatch.setattr(bench_engine.FakeEngine, "slots", slots)
    rig = await make_rig(tmp_path, [{"name": "a", "exp24": True, "np": 2}],
                         settings={"probe_enabled": True, "probe_slots_ttl_s": 0.0,
                                   "probe_prefix_hash_exact": True})
    try:
        msgs = conv(2000, "q1")
        status, _headers, _text = await rig.chat(msgs, max_tokens=4)
        assert status == 200
        follow_msgs = follow(msgs, "q2")
        status, _headers, _text = await rig.chat(follow_msgs, max_tokens=4)
        assert status == 200
    finally:
        await rig.stop()
    # drena a fila do escritor singleton antes de ler (evento, nao sleep):
    # `rl.reset()` faz `_queue.join()` e fecha o handler.
    rl.reset()
    rec = await _wait_record(path, expected=2)
    assert rec["status"] == 200
    return rec


async def test_request_log_publica_prefix_share_do_slots(tmp_path, monkeypatch):
    rec = await _real_chat(tmp_path, monkeypatch, {0: 77, 1: 77})
    assert rec["status"] == 200
    assert rec["prefix_share_tokens"] == 77
    assert rec["prefix_reusable_tokens"]["backend"] >= 256
    texto = json.dumps(rec, ensure_ascii=False)
    for segredo in ("SEGREDO", "sk-", "Bearer", "messages"):
        assert segredo not in texto
    assert {"x-park-campaign", "x-pool-model-group"} <= DROP_REQ


async def test_request_log_zero_publicado_nao_e_ausencia(tmp_path, monkeypatch):
    rec = await _real_chat(tmp_path, monkeypatch, {0: 0, 1: 0})
    assert rec["prefix_share_tokens"] == 0


async def test_request_log_sem_contador_nao_inventa_zero(tmp_path, monkeypatch):
    rec = await _real_chat(tmp_path, monkeypatch, {})
    assert rec["prefix_share_tokens"] is None
