"""P-012: recusa antes da fila com `x-session-id` explicito forjado nao apaga/marca a vitima.

Flag `settings.privacy.purge_refused_by_session_header` (default OFF):
* OFF: recusa antes da fila com `x-session-id` explicito nao purga nem marca sob esse id;
* ON: mantem o comportamento P-010/t3022 (os testes antigos rodam com a flag ligada);
* sempre ativas: id derivado da conversa sem cabecalho, pedido que chega a' fila,
  KV em voo nao regravado, falha de sqlite nao impede a purga e marca que nao vaza.
"""
from __future__ import annotations

import types

import pytest

from pool_proxy.kvprivacy import KVPrivacy
from pool_proxy.routing.request_info import RequestInfo
from test_t2503_vault_cold import _geracoes
from test_t3022_privacy_refusal import _Info, _Req, _persistida
from test_t3022_privacy_refusal_review import (SETTINGS, UMA, _ReqCorpo, _app, _purgada)


def _recusa_sem_tocar(tmp_path, app, sched, rec, victim, resp):
    assert resp.status == 503
    assert app.kv_privacy.session(victim) is False
    assert rec.no_kv_persist is False
    assert isinstance(rec.v4_cold, dict) and _geracoes(tmp_path)
    assert sched.vault_index.rows()


async def test_flag_off_startup_forjado_nao_purga_nem_marca(tmp_path):
    victim = "s-vitima-start"
    sched, rec, _hot, _idx, _cfg = _persistida(tmp_path, victim)
    app = _app(tmp_path, sched, flag=False)
    resp = await app.chat(_Req({"x-session-id": victim, "x-no-kv-persist": "1"}))
    assert resp.headers.get("X-Pool-Reason") == "starting"
    _recusa_sem_tocar(tmp_path, app, sched, rec, victim, resp)


async def test_flag_off_tier_forjado_nao_purga_nem_marca(tmp_path):
    victim = "s-vitima-tier"
    sched, rec, _hot, _idx, _cfg = _persistida(tmp_path, victim)
    app = _app(tmp_path, sched, flag=False)
    app._started = True
    app.tier_worker = types.SimpleNamespace(last_error = "tier quebrado")
    resp = await app.chat(_Req({"x-session-id": victim, "x-no-kv-persist": "1"}))
    assert resp.headers.get("X-Pool-Reason") == "starting"
    _recusa_sem_tocar(tmp_path, app, sched, rec, victim, resp)


async def test_flag_off_setup_forjado_nao_purga_nem_marca(tmp_path):
    victim = "s-vitima-setup"
    sched, rec, _hot, _idx, _cfg = _persistida(tmp_path, victim)
    app = _app(tmp_path, sched, flag=False,
               units=types.SimpleNamespace(product_of=lambda model: "35b"),
               sessions=types.SimpleNamespace(sid=lambda info: "hash-vitima"))
    resp = await app._chat_scheduled(_Req({"x-session-id": victim, "x-no-kv-persist": "1"}),
                                     b"{}", {}, _Info())
    assert resp.headers.get("X-Pool-Reason") == "setup_unavailable"
    _recusa_sem_tocar(tmp_path, app, sched, rec, victim, resp)


async def test_flag_off_sem_cabecalho_purga_pelo_id_da_conversa(tmp_path):
    msgs = UMA
    sid = RequestInfo.from_body({"messages": msgs}, SETTINGS).chain[0]
    sched, rec, _hot, _idx, _cfg = _persistida(tmp_path, sid)
    app = _app(tmp_path, sched, flag=False)
    resp = await app.chat(_ReqCorpo({"x-no-kv-persist": "1"}, {"messages": msgs}))
    assert resp.status == 503 and app.kv_privacy.session(sid)
    assert _purgada(tmp_path, sched, rec)


async def test_flag_off_falha_do_sqlite_ainda_purga_sem_cabecalho(tmp_path):
    sid = RequestInfo.from_body({"messages": UMA}, SETTINGS).chain[0]
    sched, rec, _hot, _idx, _cfg = _persistida(tmp_path, sid)
    app = _app(tmp_path, sched, flag=False)

    def quebra(*_a, **_k):
        raise OSError("disco cheio")
    app.kv_privacy.mark = quebra
    with pytest.raises(OSError):
        await app.chat(_ReqCorpo({"x-no-kv-persist": "1"}, {"messages": UMA}))
    assert _purgada(tmp_path, sched, rec)


async def test_flag_off_marca_herdada_nao_vaza_para_x_session_id_alheio(tmp_path):
    sched, _rec, _hot, _idx, _cfg = _persistida(tmp_path, "s-publica")
    app = _app(tmp_path, sched, flag=False,
               units=types.SimpleNamespace(product_of=lambda model: "35b"),
               sessions=types.SimpleNamespace(sid=lambda info: "hash-conv"))
    app.kv_privacy.mark("session", "hash-conv")
    resp = await app._chat_scheduled(_Req({"x-session-id": "s-publica"}), b"{}", {}, _Info())
    assert resp.status == 503 and not app.kv_privacy.session("s-publica")


async def test_flag_on_startup_forjado_mantem_purga_e_marca(tmp_path):
    victim = "s-vitima-on"
    sched, rec, _hot, _idx, _cfg = _persistida(tmp_path, victim)
    app = _app(tmp_path, sched, flag=True)
    resp = await app.chat(_Req({"x-session-id": victim, "x-no-kv-persist": "1"}))
    assert resp.status == 503 and app.kv_privacy.session(victim)
    assert _purgada(tmp_path, sched, rec)
