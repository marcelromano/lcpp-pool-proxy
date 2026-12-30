"""B3 (decisao do dono): erase recusado 400/501 e tolerado por backend com Strata.

Com `slotops_strata_compat` ligado, recusa de erase nao condena/quarentena o slot, nao arma
fence/dirty, nao reduz a capacidade (np) e nao e' contado como apagado (log + metrica
`erase_unsupported`); o slot segue reusavel/sobrescrito e a marca privada permanece, entao
nada de KV privado vai para disco/frio/handoff. Default OFF mantem o comportamento llama.
"""
from __future__ import annotations

import asyncio
import logging
from types import SimpleNamespace

import pytest
from aiohttp import web

from conftest import Fake
from pool_proxy.engine import slot_op_path
from pool_proxy.handoff import HandoffError


def _reset_privacy(p):
    for kind, key in list(p.app.kv_privacy.marks):
        p.app.kv_privacy.unmark(kind, key)


class EraseRefusingFake(Fake):
    """Strata falsa: capability/slot-operations validos, erase recusa com 400 ou 501."""

    def __init__(self, name="a", erase_status=501, np=1, **kw):
        super().__init__(name, **kw)
        self.erase_status = erase_status
        self.np_slots = np
        self.slot_calls: list[tuple] = []

    def extra_routes(self, app):
        app.router.add_get("/slots", self._slots)
        app.router.add_post("/slots/{slot}", self._slot_action)
        app.router.add_get("/slot-operations", self._capability)
        app.router.add_get("/slot-operations/{op}", self._unknown_op)
        app.router.add_post("/slot-operations/{op}/ack", self._ack)

    async def _slots(self, request):
        return web.json_response([
            {"id": i, "is_processing": False, "n_cached_tokens": 0, "n_prompt_tokens": 0}
            for i in range(self.np_slots)])

    async def _capability(self, request):
        return web.json_response({
            "capability": "op_id-terminal-v1", "engine_id": f"engine-{self.name}",
            "engine_epoch": "ep-1", "owner": "pool-proxy", "next_seq": 1})

    async def _unknown_op(self, request):
        return web.json_response({"error": {"message": "unknown"}}, status=404)

    async def _ack(self, request):
        return web.json_response({})

    async def _slot_action(self, request):
        slot = int(request.match_info["slot"])
        action = request.query.get("action", "")
        body = await request.json()
        self.slot_calls.append((action, slot, body))
        if action == "erase":
            if self.erase_status == 400:
                return web.json_response({"error": {"code": 400, "message": "no per-slot files",
                                                    "kind": "unsupported"}}, status=400)
            return web.json_response({"error": {"code": 501, "message": "erase unsupported"}},
                                     status=501)
        return web.json_response({"error": {"message": "unexpected slot action"}}, status=409)

    def erases(self):
        return [c for c in self.slot_calls if c[0] == "erase"]


@pytest.mark.parametrize("erase_status", [400, 501])
async def test_b3_strata_erases_recusados_mantem_todos_os_slots_admitindo(env, caplog, erase_status):
    n = 4
    name = f"e{erase_status}"
    a = EraseRefusingFake(name, erase_status=erase_status, np=n, delay=0.08)
    p = await env([a], [{"np": n, "slotops_strata_compat": True}])
    st = p.app.pool.states[name]
    for i in range(n):
        p.app.kv_privacy.mark("slot", f"{name}:{i}")
    with caplog.at_level(logging.WARNING, logger="pool_proxy.handoff"):
        results = await asyncio.gather(*(
            p.chat([{"role": "user", "content": f"turno {i}"}], body={"id_slot": i})
            for i in range(n)))
    assert [r[0] for r in results] == [200] * n
    assert {r[1] for r in results} == {name}
    assert {c[1] for c in a.erases()} == set(range(n))       # 1 erase por slot, sem retry loop
    assert len(a.erases()) == n
    assert len(a.requests) == n                              # cada slot admitiu e serviu
    # nada condenado/quarentenado/fenced; capacidade e saude intactas
    assert st.healthy is True and st.fails == 0
    assert st.cfg.np == n
    assert not st.slotops_fenced and not st.dirty_fenced and not st.operation_blocked
    assert st.handoff_busy is False and not st.slot_dirty
    client = p.app.cold_handoff.operations_for(st)
    with client._db() as db:
        assert db.execute("SELECT COUNT(*) FROM operations").fetchone()[0] == 0
    # erase recusado nao e' contado como apagado: marca privada fica e KV privado nao persiste
    assert all(p.app.kv_privacy.slot(name, i) for i in range(n))
    before = len(a.slot_calls)
    with pytest.raises(HandoffError, match="x-no-kv-persist"):
        await p.app.cold_handoff.req(st, "POST", slot_op_path("save", 0), {"filename": "priv.bin"})
    assert len(a.slot_calls) == before                       # nem chega ao engine
    # log e metrica proprios
    assert "erase_unsupported" in caplog.text
    metrics = p.app.metrics.render(p.app.pool.states.values())
    assert f'pool_erase_unsupported_total{{backend="{name}"}} {n}' in metrics
    _reset_privacy(p)


async def test_b3_strata_erase_recusado_nao_apaga_marca_no_ttl(env):
    a = EraseRefusingFake("ttla", erase_status=501, np=1)
    p = await env([a], [{"np": 1, "slotops_strata_compat": True}])
    _reset_privacy(p)
    st = p.app.pool.states["ttla"]
    p.app.kv_privacy.mark("slot", "ttla:0", created_at=0.0)
    cleared = await p.app.sessions.expire_privacy_ttl(now=100.0, ttl=1.0)
    assert cleared == []
    assert p.app.kv_privacy.slot("ttla", 0) is True
    assert len(a.erases()) == 1
    metrics = p.app.metrics.render(p.app.pool.states.values())
    assert 'pool_erase_unsupported_total{backend="ttla"} 1' in metrics
    assert st.healthy is True and not st.slotops_fenced
    _reset_privacy(p)


async def test_b3_strata_despejo_unificado_nao_falha_com_erase_recusado(env):
    a = EraseRefusingFake("unifa", erase_status=501, np=2)
    p = await env([a], [{"np": 2, "kv_unified_ctx": 6000, "slotops_strata_compat": True}])
    st = p.app.pool.states["unifa"]
    p.app.kv_privacy.mark("slot", "unifa:0")
    st.slot_tokens = {0: 2000}
    info = SimpleNamespace(est_prompt_tokens=1000, exact_tokens=True)
    await p.app._fit_unified(st, 1, info)             # nao levanta; libera o slot 0 logicamente
    assert 0 not in st.slot_tokens
    assert p.app.kv_privacy.slot("unifa", 0) is True      # marca privada nao apagada
    assert len(a.erases()) == 1
    assert not st.slotops_fenced and not st.operation_blocked
    _reset_privacy(p)


async def test_b3_strata_erase_recusado_default_off_continua_falhando(env, caplog):
    a = EraseRefusingFake("offa", erase_status=501, np=1)
    p = await env([a], [{"np": 1}])                   # flag desligada = fork llama identico
    st = p.app.pool.states["offa"]
    p.app.kv_privacy.mark("slot", "offa:0")
    with caplog.at_level(logging.WARNING, logger="pool_proxy.handoff"):
        with pytest.raises(HandoffError):
            await p.app.cold_handoff.req(st, "POST", slot_op_path("erase", 0), {})
    assert p.app.kv_privacy.slot("offa", 0) is True
    assert len(a.erases()) == 1
    assert "erase_unsupported" not in caplog.text
    metrics = p.app.metrics.render(p.app.pool.states.values())
    assert "pool_erase_unsupported_total" not in metrics
    client = p.app.cold_handoff.operations_for(st)
    with client._db() as db:
        assert db.execute("SELECT COUNT(*) FROM operations").fetchone()[0] == 0
    _reset_privacy(p)


async def test_b3_strata_erase_recusado_mantem_marca_de_sessao_no_ttl(env):
    a = EraseRefusingFake("ttlb", erase_status=501, np=1)
    p = await env([a], [{"np": 1, "slotops_strata_compat": True}])
    _reset_privacy(p)
    p.app.pool.states["ttlb"].slot_sid[0] = "s-privada"
    p.app.kv_privacy.mark("slot", "ttlb:0", created_at=0.0)
    p.app.kv_privacy.mark("session", "s-privada", created_at=0.0)
    cleared = await p.app.sessions.expire_privacy_ttl(now=100.0, ttl=1.0)
    assert cleared == []
    assert p.app.kv_privacy.slot("ttlb", 0) is True
    assert p.app.kv_privacy.session("s-privada") is True
    assert len(a.erases()) == 1
    _reset_privacy(p)


async def test_b3_strata_erase_recusado_mantem_marca_privada_contra_disco_frio_handoff(env):
    a = EraseRefusingFake("exp1", erase_status=400, np=1)
    p = await env([a], [{"np": 1, "slotops_strata_compat": True}])
    st = p.app.pool.states["exp1"]
    p.app.kv_privacy.mark("slot", "exp1:0", created_at=0.0)
    res = await p.app.cold_handoff.req(st, "POST", slot_op_path("erase", 0), {})
    assert res.get("erase_unsupported") is True
    assert p.app.kv_privacy.slot("exp1", 0) is True
    before = len(a.slot_calls)
    with pytest.raises(HandoffError, match="x-no-kv-persist"):
        await p.app.cold_handoff.req(st, "POST", slot_op_path("save", 0), {"filename": "priv.bin"})
    assert len(a.slot_calls) == before
    await p.chat([{"role": "user", "content": "outra sessao"}], body={"id_slot": 0})
    assert p.app.kv_privacy.slot("exp1", 0) is True
    with pytest.raises(HandoffError, match="x-no-kv-persist"):
        await p.app.cold_handoff.req(st, "POST", slot_op_path("save", 0), {"filename": "priv2.bin"})
    _reset_privacy(p)


async def test_b3_ttl_off_identico_base_limpa_sessao_com_erase_501(env, caplog):
    a = EraseRefusingFake("ttloff", erase_status=501, np=1)
    p = await env([a], [{"np": 1}])                    # flag OFF
    _reset_privacy(p)
    p.app.kv_privacy.mark("slot", "ttloff:0", created_at=0.0)
    p.app.kv_privacy.mark("session", "s-off", created_at=0.0)
    with caplog.at_level(logging.WARNING, logger="pool_proxy.sessions"):
        cleared = await p.app.sessions.expire_privacy_ttl(now=100.0, ttl=1.0)
    assert "session:s-off" in cleared
    assert not p.app.kv_privacy.session("s-off")
    assert p.app.kv_privacy.slot("ttloff", 0) is True
    assert "exposicao" not in caplog.text
    _reset_privacy(p)


async def test_b3_ttl_on_reten_somente_sessao_ligada_ao_slot_nao_confirmado(env, caplog):
    a = EraseRefusingFake("ttll", erase_status=501, np=1)
    p = await env([a], [{"np": 1, "slotops_strata_compat": True}])
    _reset_privacy(p)
    st = p.app.pool.states["ttll"]
    st.slot_sid[0] = "s-link"
    p.app.kv_privacy.mark("slot", "ttll:0", created_at=0.0)
    p.app.kv_privacy.mark("session", "s-link", created_at=0.0)
    p.app.kv_privacy.mark("session", "s-outra", created_at=0.0)
    with caplog.at_level(logging.WARNING, logger="pool_proxy.sessions"):
        cleared = await p.app.sessions.expire_privacy_ttl(now=100.0, ttl=1.0)
    assert cleared == ["session:s-outra"]
    assert p.app.kv_privacy.session("s-link") is True
    assert not p.app.kv_privacy.session("s-outra")
    assert "exposicao" in caplog.text
    _reset_privacy(p)


async def test_b3_ttl_on_sem_vinculo_volta_base_e_registra_exposicao(env, caplog):
    a = EraseRefusingFake("ttln", erase_status=501, np=1)
    p = await env([a], [{"np": 1, "slotops_strata_compat": True}])
    _reset_privacy(p)
    p.app.kv_privacy.mark("slot", "ttln:0", created_at=0.0)
    p.app.kv_privacy.mark("session", "s-sem-vinculo", created_at=0.0)
    with caplog.at_level(logging.WARNING, logger="pool_proxy.sessions"):
        cleared = await p.app.sessions.expire_privacy_ttl(now=100.0, ttl=1.0)
    assert cleared == ["session:s-sem-vinculo"]
    assert not p.app.kv_privacy.session("s-sem-vinculo")
    assert p.app.kv_privacy.slot("ttln", 0) is True
    assert "exposicao" in caplog.text
    _reset_privacy(p)


async def test_b3_ttl_on_backend_ghost_volta_base_e_registra_exposicao(env, caplog):
    a = EraseRefusingFake("ttlgh", erase_status=501, np=1)
    p = await env([a], [{"np": 1, "slotops_strata_compat": True}])
    _reset_privacy(p)
    p.app.kv_privacy.mark("slot", "ghost:0", created_at=0.0)
    p.app.kv_privacy.mark("session", "s-ghost", created_at=0.0)
    with caplog.at_level(logging.WARNING, logger="pool_proxy.sessions"):
        cleared = await p.app.sessions.expire_privacy_ttl(now=100.0, ttl=1.0)
    assert cleared == ["session:s-ghost"]
    assert not p.app.kv_privacy.session("s-ghost")
    assert "exposicao" in caplog.text
    _reset_privacy(p)


async def test_b3_ttl_on_ligada_expira_em_prazo_limitado(env, caplog):
    a = EraseRefusingFake("ttle", erase_status=501, np=1)
    p = await env([a], [{"np": 1, "slotops_strata_compat": True}])
    _reset_privacy(p)
    st = p.app.pool.states["ttle"]
    st.slot_sid[0] = "s-link"
    p.app.kv_privacy.mark("slot", "ttle:0", created_at=0.0)
    p.app.kv_privacy.mark("session", "s-link", created_at=0.0)
    cleared = await p.app.sessions.expire_privacy_ttl(now=100.0, ttl=1.0)
    assert cleared == [] and p.app.kv_privacy.session("s-link") is True
    with caplog.at_level(logging.WARNING, logger="pool_proxy.sessions"):
        cleared = await p.app.sessions.expire_privacy_ttl(now=103.0, ttl=1.0)
    assert cleared == ["session:s-link"]
    assert not p.app.kv_privacy.session("s-link")
    assert "exposicao" in caplog.text
    _reset_privacy(p)


async def test_b3_ttl_on_teto_de_sessoes_retidas(env, caplog):
    a = EraseRefusingFake("ttlc", erase_status=501, np=3)
    p = await env([a], [{"np": 3, "slotops_strata_compat": True}])
    _reset_privacy(p)
    st = p.app.pool.states["ttlc"]
    sids = ("cap-ttlc-0", "cap-ttlc-1", "cap-ttlc-2")
    st.slot_sid.update(dict(enumerate(sids)))
    p.app.sessions.PRIVACY_TTL_RETAIN_MAX = 2
    p.app.kv_privacy.mark("slot", "ttlc:*", created_at=0.0)
    for sid in sids:
        p.app.kv_privacy.mark("session", sid, created_at=0.0)
    with caplog.at_level(logging.WARNING, logger="pool_proxy.sessions"):
        cleared = await p.app.sessions.expire_privacy_ttl(now=100.0, ttl=1.0)
    assert cleared == ["session:cap-ttlc-2"]
    assert sum(p.app.kv_privacy.session(sid) for sid in sids) == 2
    assert "exposicao" in caplog.text
    _reset_privacy(p)
