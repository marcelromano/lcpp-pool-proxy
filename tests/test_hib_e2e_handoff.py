"""Hibrida (Strata) ao lado do fork: roteamento + handoff real por HTTP, ponta a ponta.

Dois tipos de engine falsa em servidores HTTP reais:
- fork (`bench.engine.FakeEngine`, llama.cpp): `/apply-template`, `/completion`, erase ok;
- hibrida (`StrataEngine`, fiel ao `int-slots` da Strata): `/health` 200 com `loaded`,
  sem `/apply-template`/`/completion`/`input_tokens` (404), `/tokenize` nativo de chat
  (`count`/`tokens`), prefill em `/v1/completions` (`max_tokens:0`), erase 400
  `kind=unsupported`, `state_contract` so' quando publicado (futuro; hoje ausente).

O par do handoff e' o configurado (`handoff_source`/`handoff_target`); "aceito" exige duas
hibridas com o MESMO contrato publicado. Nada de GPU: ganho NAO_MEDIDO.
"""
from __future__ import annotations

import asyncio

import pytest
from aiohttp import web

from bench.engine import FakeEngine, make_contract
from conftest import Proxy, be, make_cfg
from pool_proxy.app import App

STRATA_CONTRACT = make_contract("ss-00000000005a7a70", base="strata-strsess-v1",
                                family="strata-0.2", name="strata-0.2.33-qwen4")


class StrataEngine(FakeEngine):
    """Engine hibrida falsa: so' as rotas que a Strata `int-slots` serve, nos formatos dela."""

    def __init__(self, name, directory, *, contract=None, loaded=True, **kw):
        super().__init__(name, directory, **kw)
        self.wire_contract = contract       # None = como a Strata de hoje (nao publica)
        self.loaded = loaded
        self.chat_tokens = "tokenize"
        self.not_found: list[str] = []

    async def start(self):
        app = web.Application()
        app.router.add_get("/health", self.health_ep)
        app.router.add_post("/v1/chat/completions", self._chat)
        app.router.add_get("/props", self.props)
        app.router.add_get("/slots", self.slots)
        app.router.add_post("/tokenize", self.tokenize)
        app.router.add_post("/v1/completions", self.v1_completions)
        app.router.add_post("/slots/{slot}", self.action)
        app.router.add_get("/slot-operations", self.capability)
        app.router.add_get("/slot-operations/{op_id}", self.operation)
        app.router.add_post("/slot-operations/{op_id}/ack", self.ack)
        for path in ("/apply-template", "/completion", "/v1/chat/completions/input_tokens"):
            app.router.add_post(path, self._absent)
        self.runner = web.AppRunner(app, handler_cancellation=True)
        await self.runner.setup()
        site = web.TCPSite(self.runner, "127.0.0.1", 0)
        await site.start()
        self.url = f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"
        return self

    async def _absent(self, request):
        self.not_found.append(request.path)
        return web.json_response({"error": {"code": 404, "message": "Not Found",
                                            "type": "not_found_error"}}, status=404)

    async def health_ep(self, request):
        return web.json_response({"status": "ok", "loaded": self.loaded})

    async def props(self, request):
        payload = {"model_path": self.gguf, "total_slots": self.np, "model_alias": self.name,
                   "default_generation_settings": {"n_ctx": self.n_ctx}}
        if self.wire_contract is not None:
            payload["state_contract"] = self.wire_contract
        return web.json_response(payload)

    async def tokenize(self, request):
        body = await request.json()
        self.events.append(("tokenize", body))
        if "messages" not in body:
            return web.json_response({"error": {"message": "messages required"}}, status=400)
        return web.json_response({"count": len(self.tokens), "tokens": list(self.tokens),
                                  "max_model_len": self.n_ctx})

    async def v1_completions(self, request):
        body = await request.json()
        if "n_predict" in body or body.get("max_tokens") != 0:
            return web.json_response({"error": {"message": "max_tokens:0 expected"}}, status=400)
        self.events.append(("prefill_v1", body))
        prompt = list(body.get("prompt") or [])
        slot = self._pick_slot(body.get("id_slot"))
        self.prefilled = prompt
        self.slot_tokens[slot] = prompt
        self.prefilling.set()
        return web.json_response({"choices": [{"text": ""}],
                                  "usage": {"prompt_tokens": len(prompt), "completion_tokens": 0}})

    async def action(self, request):
        if request.query.get("action") == "erase":
            self.events.append(("erase_refused", request.match_info["slot"]))
            return web.json_response({"error": {"code": 400, "kind": "unsupported",
                                                "message": "erase unsupported"}}, status=400)
        return await super().action(request)


STRATA_CFG = {"engine_kind": "strata", "strata_dialect": True, "slotops_strata_compat": True,
              "prefill_completion_path": "/v1/completions", "health_loaded_field": "loaded"}


@pytest.fixture
async def hib(tmp_path):
    live = []

    async def make(kinds, *, source=None, target=None, handoff=True, np=1, state_format=None):
        shared = tmp_path / "snap"
        shared.mkdir(exist_ok=True)
        gguf = tmp_path / "qwen4.gguf"
        gguf.write_bytes(b"same model")
        engines, backends = [], []
        for name, kind in kinds:
            if kind == "fork":
                e = FakeEngine(name, shared, np=np)
                e.chat_tokens = "tokenize"
                extra = {}
            else:
                e = StrataEngine(name, shared, np=np,
                                 contract=STRATA_CONTRACT if kind == "strata+contrato" else None)
                extra = dict(STRATA_CFG)
            e.gguf = "/models/qwen4.gguf"
            await e.start()
            engines.append(e)
            backends.append(be(e, np=np, prefill_tps=1000 if name == source else 100,
                               handoff_model_path=e.gguf, handoff_gguf_path=str(gguf),
                               handoff_state_format=state_format or (
                                   "mainline-q8-q4" if kind == "fork" else "strata-strsess-v1"),
                               **extra))
        settings = dict(probe_enabled=False, long_prompt_tokens=1, handoff_models=["pool"],
                        handoff_min_tokens=8, handoff_transport="shared",
                        handoff_source_dir=str(shared), handoff_target_dir=str(shared),
                        handoff_stage_overhead_s=0.5)
        if handoff:
            settings.update(handoff_enabled=True, handoff_source=source, handoff_target=target)
        p = await Proxy(App(make_cfg(backends, **settings))).start()
        live.append((p, engines))
        if handoff:
            for _ in range(400):
                if p.app.cold_handoff.ready_digest(str(gguf)) is not None:
                    break
                await asyncio.sleep(0.005)
            else:
                raise AssertionError("hash de partida nao terminou")
        return p, {e.name: e for e in engines}, shared

    yield make
    for p, engines in live:
        await p.stop()
        for e in engines:
            await e.stop()


U = [{"role": "user", "content": "a" * 60}]


def _files(directory):
    return sorted(x.name for x in directory.iterdir())


def _idle(p):
    return all(st.inflight == 0 and not st.handoff_busy for st in p.app.pool.states.values())


async def test_roteamento_fork_e_hibrida_lado_a_lado(hib):
    p, e, _ = await hib([("fork", "fork"), ("hib", "strata")], handoff=False)
    assert p.app.pool.states["hib"].cfg.engine_kind == "strata"
    assert p.app.pool.states["fork"].cfg.engine_kind == ""
    # engine_kind: strata liga o B6 na carga da config; o fork fica como na base.
    assert p.app.pool.states["hib"].cfg.state_contract_require_published is True
    assert p.app.pool.states["fork"].cfg.state_contract_require_published is False
    served = set()
    p.app.pool.mark_failure(p.app.pool.states["fork"], hard=True, reason="teste")
    status, backend, _, _ = await p.chat(U)
    assert status == 200
    served.add(backend)
    assert backend == "hib" and e["hib"].requests and not e["fork"].requests
    assert served == {"hib"}


async def test_config_recusa_par_fork_hibrida_com_formatos_diferentes(hib):
    with pytest.raises(ValueError, match="contratos de estado diferentes"):
        await hib([("fork", "fork"), ("hib", "strata+contrato")], source="fork", target="hib")


async def test_engine_kind_invalido_recusado_na_config():
    from pool_proxy import config as cfgmod
    with pytest.raises(ValueError, match="engine_kind"):
        cfgmod.from_dict({"backends": [{"name": "a", "url": "http://x", "engine_kind": "vllm"}]})


async def test_handoff_entre_hibridas_recusado_antes_do_prefill(hib):
    """A Strata real (90ea30e85) nao tem prefill de handoff: `/v1/completions` so' aceita
    `prompt` texto e le `max_tokens: 0` como SEM teto (core.token_limit), `/completion` e' 404.
    Mesmo com o MESMO contrato nas duas pontas o pool recusa antes de tokenizar/prefill/save
    (era o "handoff aceito" desta frente, que so' passava com a fake infiel)."""
    p, e, shared = await hib([("h1", "strata+contrato"), ("h2", "strata+contrato")],
                             source="h1", target="h2")
    status, backend, reason, _ = await p.chat(U)
    assert status == 200 and backend == "h1" and reason != "handoff"
    assert not any(x[0] in ("tokenize", "prefill_v1", "save", "restore")
                   for eng in e.values() for x in eng.events)
    assert not e["h2"].requests
    assert p.app.metrics.handoffs["refused:strata_prefill_unsupported"] == 1
    assert _files(shared) == [] and _idle(p)


@pytest.mark.parametrize("par,motivo", [
    ((("h1", "strata"), ("h2", "strata")), "sem_contrato"),
    ((("h1", "strata+contrato"), ("h2", "strata")), "sem_contrato_destino"),
    ((("fork", "fork"), ("hib", "strata+contrato")), "fork_para_hibrida"),
    ((("hib", "strata+contrato"), ("fork", "fork")), "hibrida_para_fork"),
])
async def test_handoff_recusado_fail_closed(hib, par, motivo):
    (a, _), (b, _) = par
    # mesmo `handoff_state_format` nas duas pontas: a config aceita o par e a recusa tem de vir
    # do runtime (engine_kind / contrato publicado), nao da validacao estatica.
    p, e, shared = await hib(list(par), source=a, target=b, state_format="mesmo-formato")
    status, backend, reason, _ = await p.chat(U)
    assert status == 200 and backend == a and reason != "handoff"
    # nada salvo, nada restaurado, nenhum arquivo de estado e o destino nao recebeu o pedido.
    for eng in e.values():
        assert not any(x[0] in ("save", "restore") for x in eng.events), motivo
    assert not e[b].requests
    assert _files(shared) == [] and _idle(p)
    assert p.app.metrics.handoffs["fallback"] == 1
    if motivo in ("fork_para_hibrida", "hibrida_para_fork"):
        assert p.app.metrics.handoffs["refused:engine_kind_mismatch"] == 1
        # recusado antes de qualquer chamada de estado a origem (sem prefill)
        assert not any(x[0].startswith("prefill") for x in e[a].events)


async def test_hibrida_sem_kind_e_sem_flag_continua_como_base(hib):
    """Regressao: dois forks (default) seguem o handoff legado como hoje."""
    p, e, shared = await hib([("f1", "fork"), ("f2", "fork")], source="f1", target="f2")
    status, backend, reason, _ = await p.chat(U)
    assert (status, backend, reason) == (200, "f2", "handoff")
    assert _files(shared) == []


@pytest.mark.parametrize("kinds", [
    (("h1", "strata+contrato"), ("h2", "strata+contrato")),
    (("f1", "fork"), ("f2", "fork")),
])
async def test_pedido_privado_nunca_vai_a_disco_nem_handoff(hib, kinds):
    (a, _), (b, _) = kinds
    p, e, shared = await hib(list(kinds), source=a, target=b)
    status, backend, reason, _ = await p.chat(U, headers={"x-no-kv-persist": "1"})
    assert status == 200 and reason != "handoff"
    for eng in e.values():
        assert not any(x[0] in ("save", "restore") or x[0].startswith("prefill")
                       for x in eng.events)
        for r in eng.requests:              # o header nunca chega ao motor
            assert "x-no-kv-persist" not in {k.lower() for k in r["headers"]}
    assert _files(shared) == [] and _idle(p)
    assert p.app.metrics.handoffs["ok"] == 0


async def test_fork_x_hibrida_nao_trocam_estado_em_swap35_migracao_e_vault(hib, tmp_path):
    """Mesmo contrato publicado nas duas pontas nao autoriza troca fork x hibrida."""
    import aiohttp
    from types import SimpleNamespace

    from pool_proxy import state_contract, units
    from pool_proxy.modes import ModeManager
    from pool_proxy.scheduler.migration import ProductContract, check_v4_compatibility
    from pool_proxy.swap35 import Handoff35Error, Swap35

    p, e, shared = await hib([("fork", "fork"), ("hib", "strata+contrato")],
                             source="fork", target="hib", state_format="mesmo-formato")
    e["fork"].wire_contract = STRATA_CONTRACT   # identico ao da hibrida

    async def request(method, path, body=None, **kw):
        async with aiohttp.ClientSession() as s:
            async with s.request(method, e["fork"].url + path, json=body) as r:
                return await r.json()

    sw = Swap35(p.app)
    sw.app = p.app
    sw.s = SimpleNamespace(source="fork", target="hib", engine_id=e["fork"].engine_id,
                           ctl_key_env="", router_model="pool", ledger_dir=str(tmp_path),
                           stage_timeout_s=5, engine_owner="pool-proxy", ctl_url="http://127.0.0.1:1")
    sw.ctl = SimpleNamespace(engine=request)
    mgr = SimpleNamespace(name="hib", ctl=SimpleNamespace(
        slotop_request=lambda m: request, slot_operations_for=lambda m: None))
    with pytest.raises(Handoff35Error, match="engine_kind_mismatch"):
        await sw._state_pair(mgr)

    sf = await units.endpoint_facts(p.app, "fork")
    sh = await units.endpoint_facts(p.app, "hib")
    assert (sf.engine_kind, sh.engine_kind) == ("fork", "strata")
    prod = ProductContract(product="pool", family=STRATA_CONTRACT["family"],
                           kv_layout=state_contract.base_layout(STRATA_CONTRACT["kv_layout"]),
                           state_version=STRATA_CONTRACT["state_version"])
    verdict = check_v4_compatibility(prod, sf, sh, tokens=60)
    assert not verdict.compatible and verdict.reason == "engine_kind_mismatch"

    ctl = SimpleNamespace(pending_operation_models=lambda: [], snapshot_dir=str(shared),
                          tiers=None, kv_privacy=None,
                          slotop_request=lambda m: request, slot_operations_for=lambda m: None)
    vm = ModeManager(p.app.pool.states["hib"].cfg, ctl)
    (shared / "slot-pool-0.bin").write_bytes(b"x")
    vm.saved[("pool", 0)] = "slot-pool-0.bin"
    vm.saved_contracts[("pool", 0)] = STRATA_CONTRACT
    await vm._restore({"pool"})
    assert not any(x[0] == "restore" for x in e["hib"].events)
