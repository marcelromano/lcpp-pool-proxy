import asyncio
import json
import os
from pathlib import Path
import sys
import tempfile

import aiohttp
import pytest
from aiohttp import web

from pool_proxy import config as cfgmod
from pool_proxy.app import App

# F-449/t2529: a fixture autouse `threads_e_audit_do_plugin` (registrada aqui por import)
# fecha as threads `kvtier-audit` que cada teste do plugin deixava no ar, e — com
# `POOL_TEST_THREADS=1` — mede `threading.active_count()` por teste e imprime o mapa no fim.
# O defeito e a medicao estao documentados em `tests/threads_probe.py`.
from threads_probe import threads_e_audit_do_plugin  # noqa: F401  (fixture autouse)

#: t2527/F-400: `parkpipe` (o dono do preset do parque, `preset_contract`) mora em
#: `scripts/build-registry/`, FORA do pacote do pool. Dois testes de contrato do parque
#: (t2143-backend-ch, t2179-hip27b) o importam; sem esta linha o import dependia de quem roda
#: ter a raiz no `PYTHONPATH` — foi o que reprovou no venv limpo do CT (t2520 §3, grupo 3).
#: Na arvore publica a pasta nao existe e o `importorskip` daqueles testes pulam com motivo.
_BUILD_REGISTRY = Path(__file__).resolve().parents[3] / "scripts" / "build-registry"
if _BUILD_REGISTRY.is_dir() and str(_BUILD_REGISTRY) not in sys.path:
    sys.path.insert(0, str(_BUILD_REGISTRY))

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
#: F-401 (t2518): o **dono** da lista deixou de ser este arquivo e passou a ser o dado
#: `tests/cortados.json` — arquivo, motivo, segundos medidos, plataforma da medicao e data
#: de revisao. Duas consequencias que o dict nao dava:
#:
#: * a lista tem **validade** (`revisao` + `validade_dias`): `tests/test_cortados.py` reprova
#:   quando vence, entao "cortado para sempre" custa uma revisao, nao um esquecimento;
#: * a medida e' **medida** (`tools/revisar_lentos.py`), nao um numero escrito a mao no
#:   comentario — drift entre declarado e medido vira aviso do runner.
#:
#: Nada muda para o pytest: `SLOW_FILES` continua sendo `{arquivo: motivo}` e e' derivado do
#: JSON (uma fonte so'; o guarda reprova se o JSON e o conftest divergirem).
CORTADOS = json.loads((Path(__file__).resolve().parent / "cortados.json")
                      .read_text(encoding="utf-8"))
SLOW_FILES: dict[str, str] = {arquivo: str(entrada.get("motivo") or "")
                              for arquivo, entrada in CORTADOS["arquivos"].items()}

#: F-274 (t2518): arquivos que **exercem o plugin** de KV em tiers diretamente (importam
#: `kvtiers`/`kvtier_ledger`/`kvtier_worker`/`vaultcold`/`vaultindex`, ou montam o `App` com
#: o D2 ligado). O plugin e' opcional e POSIX (`kvtiers` importa `fcntl`): a marcacao `plugin`
#: e' a classificacao e a lista; onde `fcntl` nao existe o conftest **pula** esses itens com
#: o motivo escrito (o plugin so' roda no CT — e' la' que a medicao oficial acontece).
PLUGIN_FILES: dict[str, str] = {
    "tests/test_t1690_privacy_kvtier.py": "privacidade do KV no TierStore (importa kvtiers)",
    "tests/test_t1754_tier_isolation.py": "isolamento do D2 com o App ligado (kvtiers)",
    "tests/test_t1780_tier_phases.py": "fases do tier (kvtiers/ledger/worker)",
    "tests/test_t1782_stat_verify_demote_lock.py": "verify/lock do demote (kvtiers/ledger)",
    "tests/test_t1784_handoff_tier_prefetch.py": "pre-busca do tier (kvtiers/ledger)",
    "tests/test_t2529_audit_threads.py": "thread do audit do TierStore: sobe e morre no stop (kvtiers)",
    "tests/test_t2503_vault_cold.py": "cofre frio: ColdVault + VaultIndex (plugin)",
    "tests/test_t2720_cold_hash.py": "digest do frio na propria copia (ColdVault + ledger)",
    "tests/test_t2509_vault_saves.py": "historico de despejos do indice duravel (plugin)",
}


def _has_fcntl() -> bool:
    try:
        import fcntl  # noqa: F401
        return True
    except ImportError:
        return False


#: Subconjunto de `PLUGIN_FILES` que **precisa de POSIX**: esses importam (direto ou via
#: boot do `App` com o D2 ligado) o `kvtiers`, que usa `fcntl`. Sem `fcntl` os itens ficam
#: `skipped` com o motivo escrito — nao "falham por ambiente".
#:
#: A outra metade do plugin (`vaultcold`/`vaultindex`) e' portavel e continua rodando no
#: Windows: um plugin nao-POSIX nao tem por que perder cobertura.
PLUGIN_POSIX_ONLY: tuple[str, ...] = (
    "tests/test_t1690_privacy_kvtier.py",
    "tests/test_t1754_tier_isolation.py",
    "tests/test_t1780_tier_phases.py",
    "tests/test_t1782_stat_verify_demote_lock.py",
    "tests/test_t1784_handoff_tier_prefetch.py",
    "tests/test_t2529_audit_threads.py",
)

#: F-412/t2519#2: `tests/test_estrutura_f1.py` SAIU de `PLUGIN_FILES`/POSIX-only. O arquivo
#: inteiro era pulado no Windows porque UM caso importa o `kvtiers`; os outros tres (snapshot
#: de contrato do `Settings`, config viva, tabela de rotas) rodam em qualquer plataforma. Com
#: o pulo por arquivo o `Settings` apodreceu de 106 para 115 campos e a tabela de rotas ficou
#: sem as rotas do STT sem ninguem ver: agora o `importorskip("fcntl")` e' do CASO do plugin.

PLUGIN_SKIP_REASON = ("plugin de KV em tiers: este arquivo importa o `kvtiers` (fcntl) e "
                      "roda no control-host/Linux, nao no Windows")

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
    "tests/test_pd_engine_config.py": "cliente /pd e rotas negativas com servidor falso (S2)",
    "tests/test_b1_strata_tokenize.py": "probe/tokenize nativo Strata contra engine falsa (B1)",
    "tests/test_b2_readiness_health.py": "health readiness/loaded como loading com engine falsa (B2)",
    "tests/test_hib_e2e_handoff.py": "hibrida + fork: roteamento, handoff, recusas e privacidade em HTTP real",
    "tests/test_hib_real_np1.py": "troca da 3090 para a hibrida Strata real (np=1): cofre, fila, privado e ledger em HTTP",
    "tests/test_strata72_portable_restore.py": "restore cross-engine STRSESS v3 portavel e recusas de legado em HTTP",
    "tests/test_b3_slotops_compat.py": "condemned/400 unsupported no ledger slotops com Strata falsa (B3)",
    "tests/test_b3_strata_erase_unsupported.py": "erase recusado 400/501 tolerado por backend Strata (B3)",
    "tests/test_b4_prefill_completions.py": "prefill /v1/completions opt-in no handoff/swap35 (B4)",
    "tests/test_pd_loop.py": "laco /pd com engine falsa e relogio controlado (S3)",
    "tests/test_f106_media.py": "midia F-106 contra estudio/ComfyUI falsos (TestServer)",
    "tests/test_metrics_integration.py": "middleware + endpoints do App",
    "tests/test_metrics_gates.py": "gates do App com engine falsa",
    "tests/test_handoff.py": "handoff com transporte real (estagios/timeout)",
    "tests/test_handoff_router.py": "transporte do handoff contra router falso",
    "tests/test_modes.py": "troca de modelo no router falso",
    "tests/test_mi50_modes.py": "modos do router backend-e (config + engine falsa)",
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
    # F-300/t2497#2: contrato proprio da migracao e do setup (sobe o App minimo do
    # `/pool/setup` com `TestServer`, como o `test_t2160_setups` de onde vem os duplos)
    "tests/test_contract_migration_setup.py": "contrato HTTP do /pool/setup (servidor falso)",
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
    "tests/test_t2513_engine_client.py": "cliente unico de engine contra engine falsa",
    "tests/test_t2654_embed.py": "embedder sob demanda (App + engine de embedding falsa)",
    "tests/test_t2514_http_return_reason.py": "motivo da volta do setup por HTTP (App + engines falsas)",
    "tests/test_t2520_pool_contention.py": "contencao em 2 slots (App + engines falsas, socket/HTTP)",
    "tests/test_t2520_logredact.py": "redacao de cabecalho no journal ponta a ponta (socket cru)",
    "tests/test_t2589_admissao_vitima.py": "admissao da vitima ociosa com App + engines falsas",
    "tests/test_t2597_state_layout_symmetry.py": "layout simetrico do blob x engine (App + engine falsa, sessoes virtuais)",
    # t2653/F-523: politica do descarte do cofre no scheduler + a rota HTTP num App real
    "tests/test_t2653_vault_purge.py": "descarte do cofre (scheduler + /pool/vault/purge no App)",
    "tests/test_t2605_posse_board_cofre.py": "invariante de posse board x cofre (App + engines falsas, despacho/migracao/reconcile)",
    "tests/test_t2720_seats.py": "admissao por assento (App + engines falsas: recusa/retentativa de assento)",
    "tests/test_testjobs_executor.py": "executor HTTP de jobs (servidor falso)",
    # F-719/t2862: recusa nomeada do /pool/setup (TestServer) + restore/reconciliacao no
    # scheduler com a janela gpu-run falsa
    "tests/test_t2862_restore_declarado.py":
        "recusa nomeada da troca e volta ao setup declarado (App + janela falsa)",
    # t2876/L3: `GET /pool/plan` no App (TestServer: auth do /stats) + scheduler com a
    # janela gpu-run falsa e o despacho real como prova de equivalencia
    "tests/test_t2876_pool_plan.py":
        "previsao read-only da decisao (App + janela falsa + submit real)",
    # t2877/L1: espera in-band (200 + SSE de posicao) com backend falso, engine falso e o
    # caminho do `GlobalScheduler` reduzido a um scheduler minimo
    "tests/test_t2877_wait_stream.py":
        "espera in-band: chunk, emenda, recusa tardia e flag desligada (App + backend falso)",
}


def pytest_collection_modifyitems(config, items):
    """Marca tudo como `fast`, menos o que esta' em `SLOW_FILES` (ou ja' marcado `slow`).

    Um marcador por arquivo custaria 22 edicoes espalhadas e nenhum lugar unico para ler
    "o que e' lento e por que". Aqui `-m fast` e' "a suite menos a lista", e a lista e' o
    diff.

    S26 acrescenta a **intencao** (`unit`/`integration`/`bench`) pela mesma regra: um dono
    so' (`INTEGRATION_FILES`) e o resto derivado pelo caminho.

    F-274 acrescenta a marcacao `plugin` (a lista `PLUGIN_FILES`): o plugin de KV em tiers
    tem marcador proprio e **so' roda onde existe `fcntl`** — no Windows os itens ficam
    `skipped` com o motivo escrito, em vez de falharem por ambiente.
    """
    root = Path(__file__).resolve().parent.parent
    plugin_ok = _has_fcntl()
    for item in items:
        try:
            relative = item.path.resolve().relative_to(root).as_posix()
        except ValueError:          # teste fora da arvore (nao deveria existir)
            relative = ""
        if relative in PLUGIN_FILES:
            item.add_marker(pytest.mark.plugin)
            if not plugin_ok and relative in PLUGIN_POSIX_ONLY:
                item.add_marker(pytest.mark.skip(reason=PLUGIN_SKIP_REASON))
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
