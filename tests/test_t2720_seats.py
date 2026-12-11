"""t2720/F-591 — admissao por ASSENTO (P3 da auditoria TRT-LLM, `work/t2715` §4.6).

O que esta suite prova, item por item do brief `t-pool-admissao-p3`:

1. **contagem de assentos por backend** com a fonte declarada (`np` da config; `slots_total`
   do `/props` quando o scheduler tem a leitura) e o bloco `seats` do `/stats`;
2. **teto de espera derivado do custo real** — cada parcela (prefill frio do prompt,
   `spill_after_s`, custo MEDIDO da troca de setup) e o `min` entre elas, com piso/teto;
3. **`503 kv_capacity_error` = assento perdido**: metrica `pool_seat_lost_total`, e — so'
   quando ha espera viavel — **uma** retentativa, em outro backend, com a flag ligada. Com
   a flag desligada (default) a resposta e' exatamente a de hoje;
4. **rollback de 1 chave**: `admission_by_seat: false` = comportamento atual (teto `None`,
   1 tentativa, nenhuma serie nova com valor diferente de zero).

Tudo CPU puro (nenhuma GPU, nenhum `/kvslots*`): `SeatBook` e' decisao de dados e os casos
de integracao usam a bancada do `test_r0_fix` (engines falsas em `127.0.0.1`).
"""
from __future__ import annotations

import json
import os
import sys

import pytest
from aiohttp import web

sys.path.insert(0, os.path.dirname(__file__))

from conftest import Fake  # noqa: E402
from test_r0_fix import _start_app, _stop_app  # noqa: E402  (bancada do R0)

from pool_proxy import config as cfgmod  # noqa: E402
from pool_proxy.routing import seats as seatsmod  # noqa: E402
from pool_proxy.routing.seats import SeatBook  # noqa: E402


class _Info:
    """O pedaco de `RequestInfo` que o teto usa (tokens estimados e reuso por backend)."""

    def __init__(self, tokens: int, reuse: dict | None = None, max_tokens: int = 256) -> None:
        self.est_prompt_tokens = int(tokens)
        self.max_tokens = int(max_tokens)
        self.reuse = dict(reuse or {})


class _Backend:
    """`BackendState` de mentira: o teto so' le `cfg.name/np/prefill_tps` e `inflight`."""

    def __init__(self, name="b1", np=2, prefill_tps=500.0, inflight=0, wait_est=0.0) -> None:
        self.cfg = cfgmod.BackendCfg(name=name, url="http://127.0.0.1:1", np=np,
                                     prefill_tps=prefill_tps)
        self.inflight = int(inflight)
        self._wait_est = float(wait_est)

    def wait_est(self) -> float:
        return self._wait_est


class _Pool:
    def __init__(self, *states) -> None:
        self.states = {st.cfg.name: st for st in states}

    def _eligible(self, info, exclude=frozenset()):
        return [st for name, st in self.states.items() if name not in set(exclude)]


def _settings(**over):
    base = {"admission_by_seat": True, "spill_after_s": 60.0,
            "admission_seat_min_s": 1.0, "admission_seat_max_s": 120.0}
    base.update(over)
    return cfgmod.Settings(**{k: v for k, v in base.items()
                              if k in {f for f in cfgmod.Settings.__dataclass_fields__}})


# ---------------------------------------------------------------------------
# 1. contagem
# ---------------------------------------------------------------------------


def test_assentos_saem_da_config_e_do_props():
    """`np` da config e' o assento; o `slots_total` do `/props` vence quando existe."""
    book = SeatBook(_settings())
    st = _Backend(np=3, inflight=1)
    assert book.seats_of(st) == 3
    assert book.used_of(st) == 1
    snap = book.snapshot({"b1": st})
    assert snap["backends"]["b1"]["seats"] == 3
    assert snap["backends"]["b1"]["used"] == 1
    assert snap["backends"]["b1"]["free"] == 2
    assert snap["backends"]["b1"]["source"] == "config"
    # leitura do scheduler (n_slots real do /props) vence a config
    class _Board:
        slots_total, slots_occupied, slots_free = 4, 3, 1
    class _Sched:
        boards = {"b1": _Board()}
    snap2 = book.snapshot({"b1": st}, _Sched())
    assert snap2["backends"]["b1"]["seats"] == 4
    assert snap2["backends"]["b1"]["used"] == 3
    assert snap2["backends"]["b1"]["free"] == 1
    assert snap2["backends"]["b1"]["source"] == "props"


# ---------------------------------------------------------------------------
# 2. teto derivado do custo real
# ---------------------------------------------------------------------------


def test_flag_desligada_nao_tem_teto_e_uma_tentativa():
    book = SeatBook(_settings(admission_by_seat=False))
    st = _Backend(prefill_tps=500.0)
    assert book.enabled is False
    assert book.ceiling_s(st, _Info(1000)) is None
    assert book.admit_timeout(st, _Info(1000), 120.0) == 120.0
    assert book.max_attempts() == 1
    assert book.viable(st, _Info(1000), 0.0) is False


def test_teto_e_o_prefill_frio_do_prompt():
    """20 000 tokens a 500 tok/s = 40 s de prefill frio: esperar mais que isso nao paga."""
    book = SeatBook(_settings(spill_after_s=120.0))
    st = _Backend(prefill_tps=500.0)
    assert book.ceiling_s(st, _Info(20000)) == pytest.approx(40.0, abs=0.01)
    # o prefixo reaproveitavel nao se paga de novo
    assert book.ceiling_s(st, _Info(20000, reuse={"b1": 15000})) == pytest.approx(10.0, abs=0.01)


def test_teto_e_o_menor_entre_prefill_spill_e_troca():
    st = _Backend(prefill_tps=2000.0)        # prompt grande: prefill frio = 100 s
    info = _Info(200000)
    assert SeatBook(_settings(spill_after_s=60.0)).ceiling_s(st, info) == pytest.approx(60.0)
    # troca de setup MEDIDA vence quando e' menor que spill e prefill
    book = SeatBook(_settings(spill_after_s=600.0, admission_seat_max_s=600.0))
    book.observe_switch(30.0)
    assert book.switch_s == pytest.approx(30.0)
    assert book.ceiling_s(st, info) == pytest.approx(30.0)
    # ... e a media da medicao anda com o valor novo
    book.observe_switch(60.0)
    assert book.switch_s > 30.0


def test_teto_respeita_piso_e_teto():
    st = _Backend(prefill_tps=1e9)           # prefill frio ~0 s
    book = SeatBook(_settings(admission_seat_min_s=2.0, admission_seat_max_s=50.0,
                             spill_after_s=600.0))
    assert book.ceiling_s(st, _Info(1000)) == pytest.approx(2.0)
    st2 = _Backend(prefill_tps=1.0)          # prefill frio = 1000 s
    assert book.ceiling_s(st2, _Info(1000)) == pytest.approx(50.0)


def test_admit_timeout_e_o_menor_entre_o_de_hoje_e_o_teto():
    book = SeatBook(_settings(spill_after_s=600.0))
    st = _Backend(prefill_tps=500.0)
    info = _Info(20000)                      # teto = 40 s
    assert book.admit_timeout(st, info, 120.0) == pytest.approx(40.0)
    assert book.admit_timeout(st, info, 5.0) == pytest.approx(5.0)
    assert book.admit_timeout(st, info, None) == pytest.approx(40.0)


def test_viabilidade_olha_assento_livre_e_espera_estimada():
    info = _Info(20000)                      # teto 40 s
    livre = _Backend(prefill_tps=500.0, np=2, inflight=1)
    cheio = _Backend(prefill_tps=500.0, np=2, inflight=2, wait_est=90.0)
    book = SeatBook(_settings(spill_after_s=600.0))
    assert book.viable(livre, info, 0.0) is True
    assert book.viable(cheio, info, 90.0) is False      # espera estimada > teto
    assert book.viable(cheio, info, 10.0) is True       # dentro do teto
    assert book.viable(cheio, info, 10.0, spent_s=45.0) is False   # o teto ja' passou


def test_espera_estimada_e_o_menor_custo_dos_elegiveis():
    a = _Backend("a", wait_est=12.0)
    b = _Backend("b", wait_est=3.0)
    book = SeatBook(_settings())
    pool = _Pool(a, b)
    assert book.estimate_wait_s(pool, _Info(1000), set()) == pytest.approx(3.0)
    assert book.estimate_wait_s(pool, _Info(1000), {"b"}) == pytest.approx(12.0)
    assert book.estimate_wait_s(pool, _Info(1000), {"a", "b"}) is None


# ---------------------------------------------------------------------------
# 3. assento perdido + retentativa (integracao, bancada do R0)
# ---------------------------------------------------------------------------


class _KvRefuse(Fake):
    """Engine que recusa por capacidade (o `503 kv_capacity_error` do `--kv-admission`)."""

    def __init__(self, name, fail_first: int = 1000) -> None:
        super().__init__(name)
        self.fail_first = fail_first
        self.calls = 0

    async def _chat(self, request):
        await request.read()
        self.calls += 1
        if self.calls <= self.fail_first:
            return web.Response(status=503, body=b'{"error":"kv_capacity_error"}',
                                content_type="application/json")
        return web.json_response({"choices": [], "backend": self.name,
                                  "timings": {"cache_n": 0}})


async def _start(fakes, **settings):
    return await _start_app(fakes, extra_settings=settings)


async def test_kv_capacity_vira_assento_perdido_e_retenta_em_outro_backend():
    """Flag LIGADA: a recusa do primeiro backend nao chega ao cliente; a metrica conta."""
    recusa = _KvRefuse("b-a")
    sao = Fake("b-b")
    proxy = await _start([recusa, sao], admission_by_seat=True,
                         admission_seat_min_s=1.0, admission_seat_max_s=30.0)
    app, _runner, url, http = proxy
    try:
        async with http.post(url + "/v1/chat/completions",
                             json={"model": "pool", "messages": [{"role": "user", "content": "oi"}]}) as r:
            corpo = await r.text()
            assert r.status == 200, corpo
            assert r.headers.get("X-Pool-Backend") == "b-b"
        assert recusa.calls == 1, "uma tentativa no backend que recusou"
        assert sao.requests, "a retentativa foi para o outro backend"
        snap = app._seat_book().snapshot(app.pool.states, app.scheduler)
        assert snap["lost_total"] == 1
        assert snap["backends"]["b-a"]["refusals_lost"] == 1
        # e a metrica existe com o nome que o alerta usa
        texto = app._seat_book().prometheus(app.pool.states, app.scheduler)
        assert 'pool_seat_lost_total{backend="b-a"} 1' in texto
        assert 'pool_admission_by_seat 1' in texto
    finally:
        await _stop_app(proxy, [recusa, sao])


async def test_flag_desligada_devolve_o_503_do_engine_como_hoje():
    """Default: o corpo e o status do engine chegam intactos (comportamento da t2144/F2)."""
    recusa = _KvRefuse("b-a")
    sao = Fake("b-b")
    proxy = await _start([recusa, sao])
    app, _runner, url, http = proxy
    try:
        async with http.post(url + "/v1/chat/completions",
                             json={"model": "pool", "messages": [{"role": "user", "content": "oi"}]}) as r:
            corpo = await r.text()
        assert r.status == 503
        assert json.loads(corpo) == {"error": "kv_capacity_error"}
        # a metrica do assento perdido existe desligada tambem (so' nao ha retentativa)
        snap = app._seat_book().snapshot(app.pool.states, app.scheduler)
        assert snap["enabled"] is False
        assert snap["lost_total"] == 1
        assert app._seat_book().max_attempts() == 1
    finally:
        await _stop_app(proxy, [recusa, sao])


async def test_sem_espera_viavel_o_503_do_engine_continua_sendo_a_resposta():
    """Um backend so' + recusa por capacidade = sem assento alternativo: nada de laco."""
    recusa = _KvRefuse("b-a")
    proxy = await _start([recusa], admission_by_seat=True,
                        admission_seat_min_s=1.0, admission_seat_max_s=30.0)
    app, _runner, url, http = proxy
    try:
        async with http.post(url + "/v1/chat/completions",
                             json={"model": "pool", "messages": [{"role": "user", "content": "oi"}]}) as r:
            corpo = await r.text()
        assert r.status == 503
        assert json.loads(corpo) == {"error": "kv_capacity_error"}
        assert recusa.calls == 1, "sem espera viavel nao ha segunda chamada"
        assert app._seat_book().snapshot(app.pool.states)["lost_total"] == 1
    finally:
        await _stop_app(proxy, [recusa])


# ---------------------------------------------------------------------------
# 4. config e superficie
# ---------------------------------------------------------------------------


def _raw(settings: dict):
    return {"models": ["pool"],
            "backends": [{"name": "b1", "url": "http://127.0.0.1:1", "np": 1}],
            "settings": settings}


def test_parser_aceita_o_bloco_e_reprova_valores_sem_sentido():
    cfg = cfgmod.from_dict(_raw({"admission_by_seat": True, "admission_seat_max_s": 45.0,
                                 "admission_seat_retries": 2}))
    s = cfg.settings
    assert s.admission_by_seat is True and s.admission_seat_max_s == 45.0
    assert s.admission_seat_retries == 2
    with pytest.raises(ValueError):
        cfgmod.from_dict(_raw({"admission_seat_min_s": 90.0, "admission_seat_max_s": 10.0}))
    with pytest.raises(ValueError):
        cfgmod.from_dict(_raw({"admission_seat_retries": -1}))
    with pytest.raises(ValueError):
        cfgmod.from_dict(_raw({"admission_seat_switch_s": -5.0}))


def test_stats_e_metrics_publicam_o_bloco_mesmo_desligado():
    """Forma estavel: o bloco `seats` e as series existem com a flag OFF (gauge em zero)."""
    book = SeatBook(_settings(admission_by_seat=False))
    st = _Backend("b1", np=2, inflight=2)
    snap = book.snapshot({"b1": st})
    assert snap["enabled"] is False
    assert snap["backends"]["b1"] == {
        "seats": 2, "used": 2, "free": 0, "source": "config",
        "waits_ok": 0, "waits_timeout": 0, "refusals_lost": 0, "last_ceiling_s": None,
    }
    texto = book.prometheus({"b1": st})
    assert 'pool_seats_total{backend="b1"} 2' in texto
    assert 'pool_seats_used{backend="b1"} 2' in texto
    assert 'pool_seats_free{backend="b1"} 0' in texto
    assert "pool_admission_by_seat 0" in texto
    assert "pool_seat_lost_total" in texto


def test_contadores_de_espera_e_recusa():
    book = SeatBook(_settings())
    book.note_wait("b1", 2.5, seatsmod.WAIT_OK)
    book.note_wait("b1", 30.0, seatsmod.WAIT_TIMEOUT)
    book.note_lost("b1")
    snap = book.snapshot({"b1": _Backend("b1")})
    assert snap["backends"]["b1"]["waits_ok"] == 1
    assert snap["backends"]["b1"]["waits_timeout"] == 1
    assert snap["backends"]["b1"]["refusals_lost"] == 1
    assert book.wait_sum["b1"] == pytest.approx(2.5)
    texto = book.prometheus({"b1": _Backend("b1")})
    assert 'pool_seat_waits_total{backend="b1",result="ok"} 1' in texto
    assert 'pool_seat_waits_total{backend="b1",result="timeout"} 1' in texto
    assert 'pool_seat_wait_seconds_count{backend="b1"} 1' in texto


def test_teto_da_fila_global_e_o_menor_entre_os_elegiveis():
    """O prazo da fila (P3) e' o menor teto dos backends que poderiam servir o pedido."""
    lento = _Backend("b-lento", prefill_tps=100.0)     # 200 000 tok -> 2000 s
    rapido = _Backend("b-rapido", prefill_tps=2000.0)  # 200 000 tok -> 100 s
    book = SeatBook(_settings(spill_after_s=600.0, admission_seat_max_s=600.0))
    info = _Info(200000)
    assert book.ceiling_for_pool(_Pool(lento, rapido), info) == pytest.approx(100.0)
    assert book.ceiling_for_pool(_Pool(lento), info) == pytest.approx(600.0)
    assert book.ceiling_for_pool(_Pool(lento, rapido), info, {"b-rapido"}) == pytest.approx(600.0)
    assert book.ceiling_for_pool(_Pool(), info) is None
    # flag desligada: nenhum teto, o prazo de hoje continua valendo
    assert SeatBook(_settings(admission_by_seat=False)).ceiling_for_pool(
        _Pool(rapido), info) is None
