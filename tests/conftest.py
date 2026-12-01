import asyncio
import os
from pathlib import Path
import tempfile

import aiohttp
import pytest
from aiohttp import web

from pool_proxy import config as cfgmod
from pool_proxy.app import App

# Logs de request vao para arquivo temporario; sem isso a suite escreve no caminho de producao.
os.environ["POOL_REQUEST_LOG"] = str(Path(tempfile.mkdtemp(prefix="pool-proxy-test-reqlog-")) / "request-log.jsonl")
if "POOL_PROXY_STATE_DIR" not in os.environ:
    os.environ["POOL_PROXY_STATE_DIR"] = str(Path(tempfile.mkdtemp(prefix="pool-proxy-test-statedir-")))


# --------------------------------------------------------------- suite rapida (`-m fast`)
#: N2 (RESTRUCTURE §3): a suite inteira leva ~5-6 min, quase todo em **espera de relogio
#: real** (retry, dreno, timeout de subprocesso), nao em CPU. Para o ciclo de trabalho dos
#: passos de refatoracao existe a suite rapida: `pytest -q -m fast`, que exclui o que
#: depende de parede e mantem o que verifica as camadas em movimento.
#:
#: Um **dono**: a lista abaixo. Marcador por arquivo espalhado em 20 arquivos envelhece
#: sem ninguem ver; aqui o motivo esta escrito ao lado, e `tests/test_suite_layout.py`
#: reprova quando um arquivo da lista deixa de existir.
#:
#: Medido em 2026-11-30 (`--junit-xml`, por arquivo, Windows): total 333 s.
SLOW_FILES: dict[str, str] = {
    # --- subprocesso/sysfs com espera de parede: nada a ver com a refatoracao do pool ---
    "tests/test_t2143_u_hip_35b.py": "67 s — wrapper HIP: subprocesso + espera de VRAM/contrato",
    "tests/test_t2179_hip27b.py": "54 s — idem (27B), mesmos timeouts do wrapper",
    "tests/test_t2119_u_rx.py": "41 s — gate termico da RX: amostras de sysfs/placa",
    "tests/test_t2165_hip35b_slotops.py": "24 s — slot-ops contra engine falsa com ledger",
    # --- handoff/dreno/retry: esperam o relogio de verdade de proposito ---
    "tests/test_t2405_state_layout.py": "17 s — layout de estado: criacao/sweep de arquivos",
    "tests/test_pool.py": "13 s — ponta a ponta com backend falso (health/retry de parede)",
    "tests/test_modes.py": "12 s — troca de modelo no router falso (espera de status)",
    "tests/test_t2447_stt_hedge.py": "12 s — hedge do STT: corrida de relogio real",
    "tests/test_t2460_pool_batch.py": "7 s — batch vs interativo: espera de admissao",
    "tests/test_t2441_stt_wait.py": "6 s — janela de espera do STT",
    "tests/test_handoff.py": "6 s — handoff: estagios com timeout",
    "tests/test_t2480_pool_batch.py": "5 s — batch: espera de watchdog",
    "tests/test_handoff_router.py": "5 s — transporte do handoff contra router falso",
    "tests/test_t2471_pool_policy.py": "5 s — politica de admissao com relogio real",
    "tests/test_t2474_stt_failover.py": "4 s — failover do STT (timeout de leg)",
    "tests/test_low_priority.py": "4 s — faixa low: idle/espera de parede",
    "tests/test_contention.py": "4 s — contencao: espera de liberacao",
    "tests/test_drain.py": "4 s — dreno: TTL/lease de parede",
    "tests/test_t2151_http_health.py": "3 s — coletor de saude HTTP com intervalo real",
    "tests/test_postsave.py": "3 s — escritor pos-resposta esperando o job",
    "tests/test_t1856_repro.py": "2 s — fence de KV sujo com poll de parede",
    "tests/test_state_contract.py": "2 s — contrato de estado com timeouts",
}

#: S26 (RESTRUCTURE §4, onda 5): **intencao** de cada arquivo de teste.
#:
#: O plano pedia `tests/unit`, `tests/integration` e `tests/bench` em diretorios. A entrega
#: da t2511 manteve **os arquivos onde estao** e separou por marcador, pelo mesmo motivo do
#: `SLOW_FILES`: mover 111 arquivos exige reescrever `Path(__file__).parents[N]` em 60 deles
#: (todos os que chegam ao pacote, ao `deploy/` ou ao `bench/`) e o ganho seria organizacional,
#: nao comportamental — risco alto, retorno zero. O que o plano quer garantir e' **rodar por
#: intencao** sem que a classificacao apodreca, e isso este arquivo da':
#:
#: * `bench`  — `tests/bench/` (cenarios com engine falsa + relogio virtual), por caminho;
#: * `integration` — a lista abaixo: o teste sobe o `App`/um servidor HTTP falso, ou exercita
#:   o `GlobalScheduler` como um todo (fila, leases, migracao, cofre);
#: * `unit` — todo o resto: funcao pura, modulo isolado, contrato de texto.
#:
#: A guarda (`tests/test_suite_layout.py`) reprova lista mentirosa: arquivo listado que nao
#: existe, e arquivo **fora** da lista que sobe servidor (`AppRunner`/`TCPSite`) — e' a direcao
#: que apodrece sozinha quando alguem escreve um teste de integracao novo.
INTEGRATION_FILES: dict[str, str] = {
    # -- sobe o pool inteiro (App + servidor HTTP ou so' o build) --
    "tests/test_pool.py": "ponta a ponta com backend falso",
    "tests/test_metrics_integration.py": "middleware + endpoints do App",
    "tests/test_metrics_gates.py": "gates do App com engine falsa",
    "tests/test_handoff.py": "handoff com transporte real (estagios/timeout)",
    "tests/test_handoff_router.py": "transporte do handoff contra router falso",
    "tests/test_modes.py": "troca de modelo no router falso",
    "tests/test_mi50_modes.py": "modos do router MI50 (config + engine falsa)",
    "tests/test_snapshot_reboot.py": "boot com estado em disco",
    "tests/test_drain.py": "dreno/lease do App",
    "tests/test_contention.py": "contencao com espera de liberacao",
    "tests/test_low_priority.py": "faixa low ponta a ponta",
    "tests/test_postsave.py": "escritor pos-resposta",
    "tests/test_r0_fix.py": "suite R0 do pool (App + engines falsas)",
    "tests/test_r0_fix2.py": "suite R0 do pool (App + engines falsas)",
    "tests/test_json_object.py": "resposta JSON do App",
    "tests/test_estrutura_f1.py": "monta o App para checar composicao",
    "tests/test_contract_surface.py": "superficie do App montado com a config viva",
    "tests/test_t1690_privacy_kvtier.py": "privacidade do KV com App+ledger (POSIX)",
    "tests/test_t1754_tier_isolation.py": "isolamento de tier com App",
    "tests/test_t1780_tier_phases.py": "fases do tier com App (POSIX)",
    "tests/test_t1782_stat_verify_demote_lock.py": "lock/verify do tier (POSIX)",
    "tests/test_t1784_handoff_tier_prefetch.py": "pre-busca do tier com App (POSIX)",
    "tests/test_t1856_repro.py": "fence do KV sujo com App",
    "tests/test_t2151_http_health.py": "coletor de saude HTTP com servidor falso",
    "tests/test_t2154_drain_fence.py": "dreno com App",
    "tests/test_t2156_multi_bridge.py": "pontes de saude com servidores falsos",
    "tests/test_t2160_setups.py": "trocas de setup no scheduler+App",
    "tests/test_t2168_epoch_invalidation.py": "epoch com App",
    "tests/test_t2169_setup_kept_down.py": "setup mantido caido",
    "tests/test_t2196_sfn_pool.py": "setup S-FN no pool",
    "tests/test_t2198_on_demand.py": "on-demand com atuador falso",
    "tests/test_t2232_session_slots.py": "slots de sessao com App",
    "tests/test_t2299_virtual_slots.py": "sessoes virtuais ponta a ponta",
    "tests/test_t2311_slots_resident.py": "residencia de slots com App",
    "tests/test_t2314_canario_g4b.py": "canario G4b com App",
    "tests/test_t2317_inkling.py": "modo inkling com App",
    "tests/test_t2369_request_log_origin.py": "request-log do App",
    "tests/test_t2377_prefix_metrics.py": "metricas de prefixo no App",
    "tests/test_t2395_park_restored.py": "park/restore com engine falsa",
    "tests/test_t2401_canary_fences.py": "fences do canario",
    "tests/test_t2401_counters.py": "retrato de contadores do App",
    "tests/test_t2401_observability.py": "observabilidade do App",
    "tests/test_t2401_request_log.py": "request-log de ponta a ponta",
    "tests/test_t2416_health_direct_hysteresis.py": "histerese de saude com servidor falso",
    "tests/test_t2446_boot_stt_stats.py": "boot + bloco stt do /stats",
    "tests/test_t2447_stt_hedge.py": "hedge do STT com relogio de parede",
    "tests/test_t2460_pool_batch.py": "batch vs interativo no pool",
    "tests/test_t2471_pool_policy.py": "politica de admissao com relogio real",
    "tests/test_t2474_stt_failover.py": "failover do STT",
    "tests/test_t2480_pool_batch.py": "batch com watchdog",
    "tests/test_t2511_stats_values.py": "valores do /stats montado com a config viva",
    "tests/test_t2511_stop_session.py": "ciclo de vida do App (stop)",
    "tests/test_testjobs_executor.py": "executor HTTP de jobs (servidor falso)",
}


def pytest_collection_modifyitems(config, items):
    """Marca tudo como `fast`, menos o que esta' em `SLOW_FILES` (ou ja' marcado `slow`).

    Um marcador por arquivo custaria 22 edicoes espalhadas e nenhum lugar unico para ler
    "o que e' lento e por que". Aqui `-m fast` e' "a suite menos a lista", e a lista e' o
    diff.

    S26 acrescenta a **intencao** (`unit`/`integration`/`bench`) pela mesma regra: um dono
    so' (`INTEGRATION_FILES`) e o resto derivado pelo caminho.
    """
    root = Path(__file__).resolve().parent.parent
    for item in items:
        try:
            relative = item.path.resolve().relative_to(root).as_posix()
        except ValueError:          # teste fora da arvore (nao deveria existir)
            relative = ""
        if relative in SLOW_FILES or "slow" in item.keywords:
            item.add_marker(pytest.mark.slow)
        else:
            item.add_marker(pytest.mark.fast)
        if relative.startswith("tests/bench/"):
            item.add_marker(pytest.mark.bench)
        elif relative in INTEGRATION_FILES:
            item.add_marker(pytest.mark.integration)
        else:
            item.add_marker(pytest.mark.unit)


@pytest.fixture(autouse=True)
def _request_log_isolation():
    """t2493: o escritor do request-log e' singleton de processo e congela o caminho no 1o
    registro. Sem esse reset, um teste que aponta `POOL_REQUEST_LOG` para o proprio
    `tmp_path` (ex.: `test_t2369_request_log_origin`) herda o handler de um arquivo
    anterior e falha de forma dependente da ordem.
    """
    from pool_proxy.obs import request_log as _rl
    _rl.reset()
    yield
    _rl.reset()



class Fake:
    """llama-server falso: /health, /v1/chat/completions (json ou SSE), registra o que recebe."""

    def __init__(self, name, delay=0.0, chunks=3, health=200):
        self.name, self.delay, self.chunks, self.health_status = name, delay, chunks, health
        self.requests: list[dict] = []
        self.active = 0
        self.max_active = 0
        self.disconnected = asyncio.Event()
        self.runner = None
        self.url = ""

    async def start(self):
        app = web.Application()
        app.router.add_get("/health", self._health)
        app.router.add_post("/v1/chat/completions", self._chat)
        self.extra_routes(app)
        self.runner = web.AppRunner(app, handler_cancellation=True)
        await self.runner.setup()
        site = web.TCPSite(self.runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        self.url = f"http://127.0.0.1:{port}"
        return self

    def extra_routes(self, app):
        pass

    async def stop(self):
        await self.runner.cleanup()

    async def _health(self, request):
        return web.json_response({"status": "ok"}, status=self.health_status)

    async def _chat(self, request):
        body = await request.json()
        self.requests.append({"headers": dict(request.headers), "body": body})
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            if body.get("stream"):
                resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
                await resp.prepare(request)
                for i in range(self.chunks):
                    await resp.write(f'data: {{"b":"{self.name}","i":{i}}}\n\n'.encode())
                    await asyncio.sleep(self.delay / self.chunks)
                await resp.write(b"data: [DONE]\n\n")
                return resp
            await asyncio.sleep(self.delay)
            return web.json_response({"backend": self.name, "choices": []})
        except asyncio.CancelledError:
            self.disconnected.set()
            raise
        finally:
            self.active -= 1


def make_cfg(backends, models=None, **settings):
    # Tests use an isolated persistent ledger sibling to the snapshot dirs.
    test_ledger = settings.get("slotops_ledger_dir")
    if not test_ledger and settings.get("handoff_source_dir"):
        test_ledger = str(Path(settings["handoff_source_dir"]).parent / "slotops-ledgers")
    if not test_ledger:
        test_ledger = tempfile.mkdtemp(prefix="pool-proxy-test-ledger-")
    if test_ledger:
        for backend in backends:
            backend.setdefault("slotops_ledger_dir", test_ledger)
    s = {"health_interval_s": 3600, "queue_timeout_s": 5, **settings}
    return cfgmod.from_dict({"backends": backends, "settings": s, "models": models or ["pool"]})


def be(fake, **kw):
    d = {"name": fake.name, "url": fake.url, "np": 1, "prefill_tps": 500, "decode_tps": 30,
         "engine_id": "engine-" + fake.name, "engine_owner": "pool-proxy"}
    d.update(kw)
    return d


class Proxy:
    def __init__(self, app: App):
        self.app = app
        self.runner = None
        self.url = ""
        self.http = None

    async def start(self):
        self.runner = web.AppRunner(self.app.build(), handler_cancellation=True)
        await self.runner.setup()
        site = web.TCPSite(self.runner, "127.0.0.1", 0)
        await site.start()
        self.url = f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"
        self.http = aiohttp.ClientSession()
        return self

    def extra_routes(self, app):
        pass

    async def stop(self):
        await self.http.close()
        await self.runner.cleanup()

    async def chat(self, messages, **kw):
        body = {"model": "pool", "messages": messages, **kw.pop("body", {})}
        async with self.http.post(self.url + "/v1/chat/completions", json=body, **kw) as r:
            txt = await r.text()
            return r.status, r.headers.get("X-Pool-Backend"), r.headers.get("X-Pool-Reason"), txt


@pytest.fixture
async def env(tmp_path):
    """Fabrica: env(fakes, backends_cfg, **settings) -> Proxy; limpa tudo no final."""
    things = []

    async def make(fakes, backends, **settings):
        for f in fakes:
            if not f.runner:
                await f.start()
        configured = [be(f, **b) if isinstance(b, dict) else b for f, b in zip(fakes, backends)]
        for index, backend in enumerate(configured):
            backend.setdefault("slotops_ledger_dir", str(tmp_path / f"slotops-{index}"))
        cfg = make_cfg(configured, **settings)
        p = await Proxy(App(cfg)).start()
        things.append((fakes, p))
        return p

    yield make
    for fakes, p in things:
        await p.stop()
        for f in fakes:
            if f.runner:
                try:
                    await f.stop()
                except Exception:
                    pass


# -- contrato ADITIVO do `/stats` (t2480/F-220) ------------------------------

class _Any:
    """Sentinela de `assert_subset`: "a chave existe, o valor nao importa"."""

    def __repr__(self):        # pragma: no cover - so' mensagem de falha
        return 'ANY'


ANY = _Any()


def assert_subset(bloco, esperado, onde=''):
    """Contrato ADITIVO de um bloco do `/stats`: as chaves esperadas existem e valem isto.

    Motivo (t2480/F-220, sugestao 5 da t2471): o `/stats` e' um contrato **aditivo** — cada
    lote que instrumenta acrescenta chaves. Um teste com igualdade de dicionario reprova
    todo lote seguinte so' porque ele acrescentou um campo, e o atrito empurra para "nao
    instrumentar". Aqui o teste declara o que ele de fato verifica:

        assert_subset(body['stt']['on_demand'], {'wait_s': 3.0, 'idle_policy': 'window'})

    `esperado` e' `chave -> valor` (comparado com `==`) ou `chave -> ANY` (so' presenca).
    Chave AUSENTE ou valor DIVERGENTE reprova; chave A MAIS passa (use `assert_keys` quando
    o objetivo for justamente provar que nada vazou).
    """
    assert isinstance(bloco, dict), f"{onde or 'bloco'}: esperava dict, veio {type(bloco).__name__}"
    faltando = sorted(set(esperado) - set(bloco))
    assert not faltando, (f"{onde or 'bloco'}: faltam chaves {faltando} "
                          f"(presentes: {sorted(bloco)})")
    divergentes = {k: (bloco[k], v) for k, v in esperado.items()
                   if v is not ANY and bloco[k] != v}
    assert not divergentes, f"{onde or 'bloco'}: valores divergentes {divergentes}"


def assert_keys(bloco, conhecidas, onde=''):
    """O bloco NAO tem chave fora da lista declarada (guarda de vazamento do `/stats`).

    Complemento do `assert_subset`: ali o campo novo passa livre (aditivo); aqui o teste
    diz "estas sao TODAS as chaves que este bloco pode ter" — e um lote que acrescenta campo
    precisa declarar a chave nova de proposito. Use nos blocos onde vazamento e' o risco
    (caminho local, conteudo de audio, config inteira), nao como contrato de rotina.
    """
    assert isinstance(bloco, dict), f"{onde or 'bloco'}: esperava dict, veio {type(bloco).__name__}"
    extras = sorted(set(bloco) - set(conhecidas))
    assert not extras, (f"{onde or 'bloco'}: chaves NAO declaradas {extras} "
                        f"(declaradas: {sorted(conhecidas)})")
