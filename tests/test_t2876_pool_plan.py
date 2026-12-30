"""t2876/L3 — `GET /pool/plan` read-only ("o que aconteceria se eu pedisse X agora").

Alavanca L3 do estudo t2866 (F-727), tirada do `Evictions()` do llama-swap: a decisao do
pool passa a ser um **contrato de leitura**. O incidente que isto teria encurtado foi o
t2862: a troca `S-Q4 -> S-MIX` voltou `ok:false, error:null` em 2-6 ms e levou ~2 h de
plantao para achar o `blocked_starts` (ticket `gpu-run` no par).

O que este arquivo fixa (o portao de CPU do brief):

1. **golden**: estado congelado (placas + fila + filas nativas), 3 cenarios — tudo
   elegivel / janela bloqueando / engine fora — comparados com o JSON esperado em
   `tests/fixtures/t2876/`;
2. **nao mutacao**: `metrics.counters_payload()` + `/metrics` renderizado, fila global,
   `pool.states` (`fails`, `drain_until`, slots), placas, `gpu_windows._last_refresh` e os
   registros do scheduler IDENTICOS antes e depois de varias chamadas ao `/plan`;
3. **equivalencia**: para os 3 cenarios, a decisao prevista e' a MESMA que o `submit` toma
   no mesmo estado (lease na placa X, espera na fila, ou a troca de setup que ele dispara);
   e o `?setup=` previsto bate com o `preflight_setup_switch` real;
4. **auth**: sem chave o `/plan` responde 401 como o `/stats` (quando `client_key_env` esta'
   setado) e o kill switch `settings.plan_endpoint: false` responde 404;
5. **erro como dado**: produto desconhecido = 404, estado nao reconciliado = 409 com
   `computed_at: null`, sem plano inventado.

Sem GPU, sem CT, sem relogio de parede: duplos do `test_t2160_setups` + `FakeClock`.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

import pool_proxy.poolplan as poolplan
from pool_proxy.gpu_windows import GpuWindows
from pool_proxy.obs.metrics import Metrics
from pool_proxy.scheduler import BoardHealthSample, ThermalState
from pool_proxy.poolplan import PLAN_PATH, PlanUnavailable, UnknownProduct
from test_t2160_setups import make_cfg, make_sched

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "t2876"

#: Instante fixo do golden: o `computed_at` e' o UNICO campo que anda entre duas leituras,
#: entao o retrato e' comparado com ele injetado.
COMPUTED_AT = "2026-12-08T00:00:00Z"

#: Pedido congelado do golden (os `cost`/`rank` saem dele).
TOKENS, MAX_TOKENS = 8000, 512


def ticket(state="running", max_s=600, age_s=100, kind="broad"):
    return {"id": "native-ticket", "state": state, "max_s": max_s, "age_s": age_s,
            "lane": "fast", "kind": kind}


# ------------------------------------------------------------------ estado congelado
def cenario(nome):
    """Fixture do cenario: `(sched, park, cfg, queue)` — tudo o que o `/plan` le'.

    `A` tudo elegivel (S-MIX servindo 27b e 35b) / `B` janela `gpu-run` na RX cercando a
    placa do 35B / `C` engine do 35B fora (a placa existe e esta' reconciliada, sem engine).
    """
    sched, park, cfg = make_sched(controls_engines=(nome != "C"))
    sched.units_cfg.default_mode = "S-MIX"
    sched.setup = "S-MIX"
    for backend in ("backend-b", "backend-au", "rx-27b", "backend-bx"):
        park.ready[backend] = not (nome == "C" and backend == "backend-b")
    sched._init_boards_for_setup("S-MIX")
    for board in sched.boards.values():
        board.thermal = ThermalState(required=False)
        fora = nome == "C" and board.backend == "backend-b"
        sched.update_board_health(board.backend, BoardHealthSample(
            http_ok=not fora, engine_on_gpu=not fora, thermal=None))
    sched.cfg.gpu_queue_sources = {"u-rx": "rx", "u-3090": "cuda", "u-backend-e": "backend-e"}
    sched.cfg.gpu_window_products = {
        "35b": {"priority": 100, "allow_displace": True, "min_ctx": 262144, "min_np": 2},
        "27b": {"priority": 10}}
    queue = {unit: [] for unit in sched.cfg.gpu_queue_sources}
    if nome == "B":
        queue["u-rx"] = [ticket()]

    async def fetch(unit):
        rows = queue[unit]
        return {"tickets": rows} if rows is not None else None

    sched.gpu_windows = GpuWindows(sched, fetch)
    return sched, park, cfg, queue


async def _reconciliado(sched):
    """As filas nativas ja' foram lidas uma vez (o `refresh` do worker)."""
    await sched.gpu_windows.refresh()
    return sched


def _app(sched, cfg, *, plan_endpoint=True):
    """`App` minimo com o que o `/plan` e os middlewares leem (nada de servico inteiro)."""
    from pool_proxy.app import App
    from pool_proxy.routing.pool import Pool

    app = App.__new__(App)
    app.cfg = cfg
    cfg.settings.plan_endpoint = bool(plan_endpoint)
    app.scheduler = sched
    app.units = sched.unit_router
    app.metrics = Metrics()
    app.pool = Pool(cfg)
    app.testjobs = None
    return app


def _plan_app(app):
    """So' a rota nova, com os MESMOS middlewares do `build()` (auth inclusive)."""
    wa = web.Application(middlewares=[app._request_metrics, app._client_auth])
    wa.router.add_get(PLAN_PATH, app.plan_ep)
    return wa


async def _client(app):
    client = TestClient(TestServer(_plan_app(app)))
    await client.start_server()
    return client


# --------------------------------------------------------------------------- golden
async def _retrato(nome):
    sched, _park, cfg, _queue = cenario(nome)
    await _reconciliado(sched)
    return poolplan.build(sched, product="35b", tokens=TOKENS, max_tokens=MAX_TOKENS,
                          computed_at=COMPUTED_AT)


def _jsonable(valor):
    if isinstance(valor, dict):
        return {str(k): _jsonable(v) for k, v in valor.items()}
    if isinstance(valor, (list, tuple)):
        return [_jsonable(v) for v in valor]
    if isinstance(valor, float):
        return round(valor, 6)
    return valor


@pytest.mark.parametrize("nome", ["A", "B", "C"])
async def test_golden_do_plano_em_estado_congelado(nome):
    """Estado congelado -> JSON esperado (`tests/fixtures/t2876/<cenario>.json`).

    Regeneracao proposital: `python - <<'EOF'` equivalente ao `_retrato` (ver o RESULT da
    t2876) — o diff destes JSON e' a revisao da superficie.
    """
    esperado = json.loads((FIXTURES / f"cenario-{nome}.json").read_text(encoding="utf-8"))
    obtido = _jsonable(await _retrato(nome))
    assert obtido == esperado


@pytest.mark.parametrize("nome", ["A", "B", "C"])
async def test_o_plano_e_previsao_e_diz_isso(nome):
    corpo = await _retrato(nome)
    assert corpo["dry_run"] is True
    assert corpo["plan"]["action"] in poolplan.ACTIONS
    assert corpo["computed_at"] == COMPUTED_AT
    assert corpo["product"] == "35b" and corpo["setup"] == "S-MIX"
    assert corpo["declared"] == "S-MIX"
    # o vocabulario do `plan` e' o do journal (nenhum nome novo inventado aqui)
    if corpo["plan"]["action"] == "failover_on_demand":
        assert corpo["plan"]["reason"] == poolplan.REASON_FAILOVER
    if corpo["plan"]["action"] == "idle_return":
        assert corpo["plan"]["reason"] == poolplan.REASON_IDLE_RETURN
    if corpo["plan"]["action"] == "switch_setup":
        assert corpo["plan"]["to"] in ("S-MIX", "S-35N", "S-AG")


# --------------------------------------------------------------------- nao mutacao
def _estado(app, sched):
    """Tudo o que o brief manda fotografar (e um pouco mais: nada pode andar)."""
    windows = sched.gpu_windows
    return {
        "counters": json.dumps(_jsonable(app.metrics.counters_payload()), sort_keys=True),
        "metrics": app.metrics.render(app.pool.states.values()),
        "queue": [(q.request_id, q.session_id, q.product, q.prompt_tokens) for q in sched.queue],
        "pool_states": [
            (nome, st.fails, float(st.drain_until), st.healthy, st.inflight, st.queued,
             st.operation_blocked, dict(st.slot_sid), dict(st.slot_used), st.slot_seq)
            for nome, st in sorted(app.pool.states.items())],
        "boards": [
            (nome, b.status.value, b.health_reconciled, b.inflight, sorted(b.slot_busy),
             dict(b.slot_sessions), dict(b.slot_tokens), b.engine_epoch)
            for nome, b in sorted(sched.boards.items())],
        "windows": {
            "last_refresh": windows._last_refresh,
            "demand": dict(windows.demand), "last_use": dict(windows.last_use),
            "displaced": {k: list(v) for k, v in windows.displaced.items()},
            "refusals": sorted(windows._refusals), "fine_logged": windows._fine_refusal_logged,
            "return_setup": windows.return_setup, "clear_since": windows.clear_since,
            "next_switch_at": windows.next_switch_at,
            "restore_events": windows.restore_events,
            "observed_active": windows.observed_active,
            "rows": {u: None if r is None else [dict(x) for x in r]
                     for u, r in windows.rows.items()},
        },
        "scheduler": {
            "setup": sched.setup, "switching": sched.switching,
            "last_switch": sched.last_switch and dict(sched.last_switch),
            "last_refusal": sched.last_refusal, "declared_pending": sched.declared_pending,
            "dispatched": list(sched._dispatched_ids), "inflight": sorted(sched._inflight_ids),
            "vault": len(sched.vault.records),
            "host_sample": (sched._host_sample[0],
                            None if sched._host_sample[1] is None
                            else vars(sched._host_sample[1])),
            "cold_lost": dict(sched._cold_lost),
        },
    }


@pytest.mark.parametrize("nome", ["A", "B", "C"])
async def test_o_plan_nao_muta_nada(nome):
    """Zero efeito: contadores, fila, placas, cofre, janela e registros do scheduler iguais."""
    sched, park, cfg, _queue = cenario(nome)
    await _reconciliado(sched)
    app = _app(sched, cfg)
    antes = _estado(app, sched)
    eventos = list(park.events)
    # varias leituras (produtos diferentes, setup pedido, tokens diferentes)
    for corpo in (
        poolplan.build(sched, product="35b", tokens=8000, max_tokens=512),
        poolplan.build(sched, product="27b", tokens=100, max_tokens=10),
        poolplan.build(sched, product="35b", setup="S-35N", reason="manual"),
        poolplan.build(sched, product="35b", backend="backend-b"),
    ):
        assert corpo["dry_run"] is True
    depois = _estado(app, sched)
    assert depois == antes
    assert park.events == eventos, "o /plan acionou engine/dreno (nunca)"


async def test_o_plan_nao_le_o_relogio_de_parede_do_scheduler():
    """`computed_at` e' de parede (`time.time`), mas `next_switch_at`/`idle` nao andam."""
    sched, _park, _cfg, _queue = cenario("B")
    await _reconciliado(sched)
    relogio = sched.clock()
    poolplan.build(sched, product="35b")
    assert sched.clock() == relogio


# --------------------------------------------------------------------- equivalencia
async def _expira_submit(task, sched, limite=400):
    """Deixa o `submit` rodar alguns turnos do loop (sem relogio de parede).

    Devolve o que a FILA tinha enquanto o pedido esperava (o cancelamento do pedido a
    esvazia: e' o `except BaseException` do `submit` removendo o proprio pedido).
    """
    import asyncio
    vistos: list[tuple] = []
    for _ in range(limite):
        await asyncio.sleep(0)
        vistos = [(q.product, q.dispatched) for q in sched.queue]
        if task.done() or vistos:
            break
    if not task.done():
        task.cancel()
        try:
            await task
        except BaseException:
            pass
    return vistos


async def test_equivalencia_a_lease_na_mesma_placa_e_slot():
    """Cenario A: o `/plan` preve lease e o `submit` entrega lease na MESMA placa/slot."""
    sched, _park, _cfg, _queue = cenario("A")
    await _reconciliado(sched)
    corpo = poolplan.build(sched, product="35b", tokens=100, max_tokens=10)
    previsto = corpo["admission"]
    assert previsto["outcome"] == "lease"
    lease = await sched.submit("sessao-A", "35b", 100, 10)
    try:
        assert (previsto["backend"], previsto["slot"]) == (lease.board, lease.slot)
        assert corpo["plan"]["action"] == "none"
        assert corpo["plan"]["reason"] == "product_available"
    finally:
        lease.release()


async def test_equivalencia_b_janela_segura_ou_troca_o_setup():
    """Cenario B: o `/plan` preve failover e o `submit` REALMENTE troca para S-35N."""
    sched, park, _cfg, _queue = cenario("B")
    await _reconciliado(sched)
    corpo = poolplan.build(sched, product="35b", tokens=100, max_tokens=10)
    assert corpo["plan"] == {"action": "failover_on_demand", "to": "S-35N",
                             "reason": poolplan.REASON_FAILOVER,
                             "sacrificed": {"S-35N": ["27b"]}}
    assert corpo["admission"]["outcome"] == "hold"
    # a verdade: o submit (com o mesmo estado) segura o pedido e troca o setup
    task = __import__("asyncio").create_task(sched.submit("sessao-B", "35b", 100, 10))
    lease = await __import__("asyncio").wait_for(task, timeout=30)
    try:
        assert sched.setup == "S-35N"
        assert lease.board == "backend-bx"          # a placa que o failover sobe
        assert ("activate", "backend-bx") in park.events
    finally:
        lease.release()


async def test_equivalencia_b_sem_hold_a_recusa_e_a_mesma():
    """Sem modo sob demanda (`hold_s: 0`) o `/plan` e o `submit` recusam igual (503/ETA)."""
    from pool_proxy.scheduler import WindowUnavailable

    sched, _park, _cfg, _queue = cenario("B")
    sched.cfg.gpu_window_demand_hold_s = 0
    await _reconciliado(sched)
    corpo = poolplan.build(sched, product="35b", tokens=100, max_tokens=10)
    assert corpo["admission"]["outcome"] == "refuse"
    assert corpo["admission"]["reason"] == "gpu_window"
    assert corpo["on_demand"]["holds"] is False
    with pytest.raises(WindowUnavailable) as erro:
        await sched.submit("sessao-B0", "35b", 100, 10)
    assert corpo["admission"]["retry_after_s"] == erro.value.retry_after_s


async def test_equivalencia_c_engine_fora_enfileira_e_nao_da_lease():
    """Cenario C: nenhuma placa aceita -> o `/plan` diz fila e o `submit` fica na fila."""
    import asyncio

    sched, _park, _cfg, _queue = cenario("C")
    await _reconciliado(sched)
    corpo = poolplan.build(sched, product="35b", tokens=100, max_tokens=10)
    assert corpo["admission"]["outcome"] == "queue"
    assert corpo["candidates"][0]["eligible"] is False
    assert corpo["candidates"][0]["why"] == "engine_down"
    # a frase da fila diz o motivo REAL da placa (`health_down` = engine fora), nao um
    # "sem vaga" generico: e' o que o operador le e o que o 503 entregaria.
    assert corpo["admission"]["detail"] == "backend-b:health_down"
    task = asyncio.create_task(sched.submit("sessao-C", "35b", 100, 10))
    fila = await _expira_submit(task, sched)
    assert fila, "o submit tinha de estar esperando na fila global"
    assert not any(dispatched for _produto, dispatched in fila)


async def test_previsao_do_pedido_de_setup_bate_com_o_preflight_real():
    """`?setup=` preve o MESMO desfecho do `preflight_setup_switch` (F-719/t2862)."""
    sched, _park, _cfg, queue = cenario("A")
    await _reconciliado(sched)
    # sem ticket: o pedido seria ACEITO (202) — e o `/plan` preve o aceite
    corpo = poolplan.build(sched, product="35b", setup="S-35N")
    assert corpo["plan"]["action"] == "switch_setup"
    assert corpo["plan"]["to"] == "S-35N" and corpo["plan"]["status"] == 202
    assert sched.preflight_setup_switch("S-35N", "manual")["accepted"] is True
    # com ticket na 3090 (a troca teria de SUBIR backend-bx): recusa nomeada
    queue["u-3090"] = [ticket()]
    await sched.gpu_windows.refresh(force=True)
    corpo = poolplan.build(sched, product="35b", setup="S-35N")
    plano = corpo["plan"]
    assert plano["action"] == "none" and plano["reason"] == "gpu_window"
    assert plano["status"] == 409 and plano["retry_after_s"] >= 1
    com_ticket = [c for c in corpo["candidates"] if c["starts"]]
    assert com_ticket and com_ticket[0]["ticket"] == "held"
    # a verdade: o aceite real recusa, com o mesmo motivo e sem subir nada
    from pool_proxy.scheduler import SetupSwitchRefused
    with pytest.raises(SetupSwitchRefused) as erro:
        sched.preflight_setup_switch("S-35N", "manual")
    assert erro.value.reason == plano["reason"]
    assert erro.value.status == plano["status"]
    assert not _park.events


async def test_volta_por_ociosidade_e_prevista_como_idle_return():
    """`displaced` + deslocador ocioso + pedido da vitima = `idle_return` previsto.

    O retrato de DEPOIS do failover: o parque esta' em `S-35N` (35B na 3090) e a janela na
    RX cerca o `rx-27b`, entao o 27B deslocado nao tem placa. O 35B esta' ocioso ha' mais
    que `gpu_window_idle_return_s` e um pedido de 27B chega: e' a volta que o journal
    registraria como `gpu-window-idle-return`.
    """
    sched, park, _cfg, queue = cenario("B")
    sched.setup = "S-35N"
    park.ready["backend-bx"] = True
    sched._init_boards_for_setup("S-35N")
    for board in sched.boards.values():
        board.thermal = ThermalState(required=False)
        sched.update_board_health(board.backend, BoardHealthSample(
            http_ok=True, engine_on_gpu=True, thermal=None))
    await sched.gpu_windows.refresh(force=True)
    sched.gpu_windows.return_setup = "S-MIX"
    sched.gpu_windows.displaced = {"35b": ("27b",)}
    sched.gpu_windows.last_use = {"35b": sched.clock() - sched.cfg.gpu_window_idle_return_s - 1}
    corpo = poolplan.build(sched, product="27b")
    assert corpo["admission"]["outcome"] != "lease"       # o 27B nao tem placa agora
    assert corpo["plan"] == {"action": "idle_return", "to": "S-MIX",
                             "reason": poolplan.REASON_IDLE_RETURN,
                             "displacer": "35b", "victims": ["27b"]}
    # e o caminho real, com o mesmo estado, faz a volta: o `tick(product)` que todo
    # `submit` dispara registra a demanda do 27B (sem placa) e devolve o parque ao S-MIX.
    await sched.gpu_windows.tick("27b")
    assert sched.setup == "S-MIX"
    assert sched.gpu_windows.displaced == {}


# ------------------------------------------------------------------------------- auth
async def test_auth_do_plan_e_a_do_stats(monkeypatch):
    """`client_key_env` setado: sem chave = ${TEST_SECRET_006} (como o `/stats`), com chave = ${TEST_SECRET_007}"""
    monkeypatch.setenv("POOL_CLIENT_KEY_T2876", "s3cr3t")
    sched, _park, cfg, _queue = cenario("A")
    await _reconciliado(sched)
    cfg.settings.client_key_env = "POOL_CLIENT_KEY_T2876"
    app = _app(sched, cfg)
    client = await _client(app)
    try:
        r = await client.get(PLAN_PATH + "?product=35b")
        assert r.status == 401
        assert (await r.json())["error"]["message"] == "unauthorized"
        r = await client.get(PLAN_PATH + "?product=35b",
                             headers={"Authorization": "Bearer errada"})
        assert r.status == 401
        r = await client.get(PLAN_PATH + "?product=35b",
                             headers={"Authorization": "Bearer s3cr3t"})
        assert r.status == 200
        corpo = await r.json()
        assert corpo["dry_run"] is True and corpo["product"] == "35b"
    finally:
        await client.close()


async def test_sem_client_key_o_plan_e_aberto_como_o_stats():
    """Sem `client_key_env` (o default) o `/plan` responde 200 — igual ao `/stats`."""
    sched, _park, cfg, _queue = cenario("A")
    await _reconciliado(sched)
    app = _app(sched, cfg)
    client = await _client(app)
    try:
        r = await client.get(PLAN_PATH + "?product=27b")
        assert r.status == 200
    finally:
        await client.close()


# ------------------------------------------------------------------- kill switch/erros
async def test_kill_switch_settings_plan_endpoint():
    sched, _park, cfg, _queue = cenario("A")
    await _reconciliado(sched)
    app = _app(sched, cfg, plan_endpoint=False)
    client = await _client(app)
    try:
        r = await client.get(PLAN_PATH + "?product=35b")
        assert r.status == 404
        assert "plan_endpoint" in (await r.json())["error"]["message"]
    finally:
        await client.close()


async def test_produto_desconhecido_e_404_com_mensagem_e_lista():
    sched, _park, cfg, _queue = cenario("A")
    await _reconciliado(sched)
    app = _app(sched, cfg)
    client = await _client(app)
    try:
        r = await client.get(PLAN_PATH + "?product=flashnext")
        assert r.status == 404
        body = await r.json()
        assert "flashnext" in body["error"]["message"]
        assert body["error"]["known"] == ["27b", "35b"]
        assert body["computed_at"] is None
        # sem produto = 400 (erro do cliente, nao do estado)
        assert (await client.get(PLAN_PATH)).status == 400
    finally:
        await client.close()


async def test_estado_nao_reconciliado_e_409_sem_inventar_plano():
    """`gpu_windows.reconciled()` falso = 409 com `computed_at: null` (nada previsto)."""
    sched, _park, cfg, _queue = cenario("B")
    # nunca foi lido: a fila nativa e' desconhecida
    app = _app(sched, cfg)
    client = await _client(app)
    try:
        r = await client.get(PLAN_PATH + "?product=35b")
        assert r.status == 409
        body = await r.json()
        assert body["computed_at"] is None
        assert body["error"]["reason"] == "unreconciled"
        assert "plano" not in body
    finally:
        await client.close()


async def test_placa_nao_reconciliada_tambem_e_409():
    """A outra metade da reconciliacao: placa sem a primeira amostra de saude."""
    sched, _park, _cfg, _queue = cenario("A")
    await _reconciliado(sched)
    sched.boards["backend-b"].health_reconciled = False
    with pytest.raises(PlanUnavailable):
        poolplan.build(sched, product="35b")
    with pytest.raises(UnknownProduct):
        poolplan.build(sched, product="nao-existe")


async def test_parque_sem_janela_gpu_run_ainda_responde():
    """Sem `gpu_queue_sources` o `reconciled()` do `GpuWindows` e' sempre False.

    Exigir aquele metodo sem a janela configurada daria 409 para sempre num parque sem
    tickets — que seria mentira. A reconciliacao que resta (a das placas) e' a exigida.
    """
    sched, _park, _cfg, _queue = cenario("A")
    sched.cfg.gpu_queue_sources = {}
    sched.gpu_windows = GpuWindows(sched, None)
    corpo = poolplan.build(sched, product="35b")
    assert corpo["gpu_window"]["enabled"] is False
    assert corpo["admission"]["outcome"] == "lease"
    assert corpo["plan"]["action"] == "none"


# ----------------------------------------------------------------- fonte unica (risco)
async def test_o_plan_usa_a_mesma_conta_do_plan_e_nao_uma_segunda_heuristica():
    """Risco do brief: `/plan` virar segunda fonte de verdade.

    Nos 3 cenarios o alvo de troca do `/plan` e' o MESMO que o `GpuWindows.plan()` (a funcao
    que o despacho chama) devolve para o mesmo estado.
    """
    for nome in ("A", "B", "C"):
        sched, _park, _cfg, _queue = cenario(nome)
        await _reconciliado(sched)
        corpo = poolplan.build(sched, product="35b")
        alvo_real = sched.gpu_windows.plan("35b")
        if corpo["plan"]["action"] == "failover_on_demand":
            assert corpo["plan"]["to"] == alvo_real
        else:
            assert alvo_real is None or corpo["plan"]["action"] != "failover_on_demand"
    # e nao existe heuristica paralela: o modulo so' chama o scheduler/janela
    fonte = Path(poolplan.__file__).read_text(encoding="utf-8")
    assert "_rank_board" in fonte and "_victim_rank" in fonte
    assert "eviction_rank(" not in fonte, "o /plan nao reimplementa o ranking de vitima"
