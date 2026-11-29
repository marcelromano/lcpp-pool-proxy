"""Testes de fluxo do router de unidade (t2098/R7) — sem producao, sem GPU.

Cobre o que a fila S2 pede:

* troca M-sep -> M-HIP drena (pedidos em voo + estado de sessao) e volta **sem perder
  sessao**;
* unidade ausente (como a 3090 hoje) nao derruba os outros produtos nem o bloco AMD;
* roteamento por produto com troca de modo da unidade compartilhada (S2) e drain;
* admissao por RAM/CPU dos backends com offload (fail-closed);
* handoff v4 entre unidades (GGUF, contrato, slot livre, produto ativo);
* config (`settings.units.*`) reprovando o que nao pode e ficando inerte por default.
"""
from __future__ import annotations

import asyncio

import pytest

from conftest import Fake, make_cfg
from pool_proxy import config as cfgmod
from pool_proxy.units import (HandoffRejected, HostSample, Placement, ProductUnavailable,
                              UnitRouter, units_backends)

V4 = {"contract": "mainline-v1.0.0+fork-cd18e6ef5",
      "family": "mainline-v1.0.0+fork", "kv_layout": "upstream-v1.0.0-rotation",
      "state_version": 4, "read_versions": [4], "write_versions": [4]}


def backend(name, **kw):
    d = {"name": name, "url": f"http://127.0.0.1:9{len(name) % 10}", "engine_id": "e-" + name,
         "engine_owner": "pool-proxy"}
    d.update(kw)
    return d


def base_backends():
    return [
        backend("rtx3090-27b"),
        backend("mi50-router", router=True, modes={"m27": ["mi50-27b"], "m35": ["mi50-35b"]},
                model_engine_ids={"mi50-27b": "c27", "mi50-35b": "c35"},
                model_engine_owners={"mi50-27b": "pool-proxy", "mi50-35b": "pool-proxy"},
                ctx_max=131072, np=2),
        backend("rx-35b", ctx_max=131072),
        backend("amd-block", ctx_max=262144),
        backend("rpc-3090", ctx_max=262144),
    ]


def units_block(**over):
    raw = {
        "enabled": True,
        "units": {"u-3090": {"arch": "cuda", "vram_gib": 23.5},
                  "u-rx": {"arch": "hip", "vram_gib": 19.2},
                  "u-mi50": {"arch": "hip", "vram_gib": 15.4, "shared": True}},
        "products": {"27b": {"ctx_min": 131072, "prefer": ["u-3090", "u-mi50"]},
                     "35b": {"ctx_min": 131072, "prefer": ["u-rx", "u-mi50"]}},
        "modes": {
            "M-sep": {"placements": [
                {"product": "27b", "backend": "rtx3090-27b", "units": ["u-3090"], "ctx": 131072},
                {"product": "27b", "backend": "mi50-router", "units": ["u-mi50"],
                 "model": "mi50-27b", "ctx": 131072},
                {"product": "35b", "backend": "mi50-router", "units": ["u-mi50"],
                 "model": "mi50-35b", "ctx": 131072},
                {"product": "35b", "backend": "rx-35b", "units": ["u-rx"], "ctx": 131072}]},
            "M-HIP": {"block": True, "placements": [
                {"product": "35b", "backend": "amd-block", "units": ["u-rx", "u-mi50"],
                 "ctx": 262144},
                {"product": "27b", "backend": "rtx3090-27b", "units": ["u-3090"],
                 "ctx": 131072}]},
            # bloco cruzado: RX+MI50 num processo HIP e a 3090 como estagio ggml-rpc
            "M-RPC": {"block": True, "placements": [
                {"product": "35b", "backend": "amd-block", "units": ["u-rx", "u-mi50"],
                 "ctx": 262144},
                {"product": "27b", "backend": "rpc-3090", "units": ["u-3090"],
                 "ctx": 131072}]},
        },
        "policy": {"demand_window_s": 300, "min_mode_s": 0, "switch_min_dwell_s": 0,
                   "busy_threshold_requests": 4, "drain_timeout_s": 2.0,
                   "switch_timeout_s": 2.0, "fail_backoff_s": 0},
        "mode_min_s": 0, "mode_dwell_s": 0, "drain_timeout_s": 2.0,
        "mode_switch_timeout_s": 2.0, "mode_fail_backoff_s": 0, "eval_interval_s": 3600,
        "handoff": {"enabled": True, "min_tokens": 8192},
    }
    for key, value in over.items():
        if isinstance(value, dict) and isinstance(raw.get(key), dict):
            raw[key] = {**raw[key], **value}
        else:
            raw[key] = value
    return raw


def config(units=None, backends=None, **settings):
    return cfgmod.from_dict({"backends": backends or base_backends(),
                             "settings": {**settings, "units": units or units_block()}})


class FakePark:
    """Duplo do `ParkOps` com o parque inteiro em memoria.

    Guarda o KV "residente" por `(backend, modelo)`; `save_state` move residente -> handle
    devolvido, `deactivate` derruba o processo (residente morre) e `restore_state` devolve.
    A ordem dos eventos (`drain`/`deactivate`/`activate`/`save`/`restore`) fica em
    `self.events`, que e o que prova o protocolo da troca.
    """

    def __init__(self, running=("rtx3090-27b", "mi50-router", "rx-35b"), present=None):
        self.present = {u: True for u in ("u-3090", "u-rx", "u-mi50")}
        self.present.update(present or {})
        self.ready = {b: b in running for b in ("rtx3090-27b", "mi50-router", "rx-35b",
                                                "amd-block", "rpc-3090")}
        self.model = {}
        self.resident = {}          # (backend, model) -> tokens
        self.saved = {}             # (backend, model) -> tokens (arquivo)
        self.events = []
        self.facts = {}
        self.free = {}
        self.drain_delay = {}
        self.transfers = []
        self.state_ticks = 0

    # -- ParkOps --
    def unit_available(self, unit):
        return self.present.get(unit, True)

    def backend_ready(self, backend):
        return self.ready.get(backend, False)

    def running_backends(self):
        return {b for b, ok in self.ready.items() if ok}

    def active_product(self, unit, candidates):        # dica opcional do adapter
        return self.model.get("mi50-router") if unit == "u-mi50" else None

    async def endpoint_facts(self, backend, model=""):
        return self.facts.get((backend, model or ""))

    def free_slots(self, backend, model=""):
        return self.free.get(backend)

    async def drain(self, backend, timeout):
        self.events.append(("drain", backend))
        delay = self.drain_delay.get(backend, 0)
        if delay <= 0:
            return True
        try:
            await asyncio.wait_for(asyncio.sleep(delay), max(0.01, timeout))
        except asyncio.TimeoutError:
            return False
        return True

    async def activate(self, backend, model=""):
        self.events.append(("activate", backend, model))
        self.ready[backend] = True
        if model:
            self.model[backend] = model

    async def deactivate(self, backend):
        self.events.append(("deactivate", backend))
        self.ready[backend] = False

    async def save_state(self, backend, model=""):
        self.events.append(("save", backend, model))
        tokens = self.resident.pop((backend, model), None)
        if tokens is None:
            return None
        self.saved[(backend, model)] = tokens
        return {"backend": backend, "model": model, "tokens": tokens}

    async def restore_state(self, backend, state, model=""):
        self.events.append(("restore", backend, model))
        if not isinstance(state, dict):
            return False
        self.resident[(backend, model)] = state["tokens"]
        return True

    async def transfer_state(self, source, target, tokens, model="", timeout=180.0):
        self.transfers.append((source, target, tokens, model))
        return True

class AsyncFactsPark(FakePark):
    """Alias: `endpoint_facts` e async no protocolo (o adapter real descobre no engine)."""


@pytest.fixture
def park():
    p = AsyncFactsPark()
    p.resident[("rtx3090-27b", "27b")] = 9000
    p.resident[("mi50-router", "mi50-27b")] = 12000
    p.resident[("rx-35b", "35b")] = 5000
    p.model["mi50-router"] = "mi50-27b"
    return p


async def router(park, cfg=None, host=None):
    cfg = cfg or config()
    r = UnitRouter(cfg.settings.units, park, clock=__import__("time").monotonic, host=host)
    r.sync()
    return r


# ---- (e) troca M-sep -> M-HIP drena e volta sem perder sessao ------------

async def test_troca_m_sep_para_m_hip_drena_e_volta_sem_perder_sessao(park):
    r = await router(park)
    assert r.mode == "M-sep"
    assert r.unit_product("u-mi50") == "27b"

    lease = await r.enter("35b")
    assert lease.backend == "rx-35b"

    task = asyncio.create_task(r.switch_mode("M-HIP", "teste"))
    await asyncio.sleep(0.05)
    assert not task.done(), "a troca nao pode entrar no bloco com pedido em voo"
    lease.release()
    assert await task is True

    # o bloco sobe e as unidades RX+MI50 ficam exclusivas do processo unico
    assert r.mode == "M-HIP"
    assert ("activate", "amd-block", "35b") in park.events
    assert ("deactivate", "mi50-router") in park.events
    assert ("deactivate", "rx-35b") in park.events
    assert ("deactivate", "rtx3090-27b") not in park.events     # a 3090 segue no 27B
    assert not r.allow_backend("rx-35b")
    assert not r.allow_backend("mi50-router")
    assert r.allow_backend("rtx3090-27b")

    # sessao drenada (nao perdida) e o 27B continua sendo servido pela 3090
    assert park.saved[("mi50-router", "mi50-27b")] == 12000
    assert park.saved[("rx-35b", "35b")] == 5000
    lease = await r.enter("27b")
    assert lease.backend == "rtx3090-27b"
    lease.release()

    # volta ao M-sep: reativa as unidades e restaura o KV drenado
    assert await r.switch_mode("M-sep", "teste") is True
    assert r.mode == "M-sep"
    assert ("restore", "mi50-router", "mi50-27b") in park.events
    assert ("restore", "rx-35b", "35b") in park.events
    assert park.resident[("mi50-router", "mi50-27b")] == 12000
    assert park.resident[("rx-35b", "35b")] == 5000
    # o 27B da 3090 nunca foi drenado
    assert ("save", "rtx3090-27b", "27b") not in park.events


async def test_falha_de_dreno_nao_entra_no_bloco_e_mantem_o_modo(park):
    park.drain_delay["rx-35b"] = 5.0
    r = await router(park)
    cfg = r.cfg
    cfg.drain_timeout_s = 0.2
    assert await r.switch_mode("M-HIP", "teste") is False
    assert r.mode == "M-sep"
    assert r.switching is None
    assert park.ready["amd-block"] is False
    assert r.snapshot()["unit_products"]["u-mi50"] == "27b"


async def test_m_rpc_bloco_cruzado_ocupa_as_tres_unidades(park):
    """M-RPC: bloco AMD + 3090 como estagio rpc — exclusao mutua sobre as 3 unidades."""
    r = await router(park)
    assert await r.switch_mode("M-RPC", "teste") is True
    assert r.mode == "M-RPC"
    assert ("deactivate", "rtx3090-27b") in park.events      # a 3090 sai do 27B
    assert ("deactivate", "mi50-router") in park.events
    assert ("activate", "amd-block", "35b") in park.events
    assert ("activate", "rpc-3090", "27b") in park.events
    for name in ("rtx3090-27b", "mi50-router", "rx-35b"):
        assert not r.allow_backend(name), name
    assert r.allow_backend("amd-block") and r.allow_backend("rpc-3090")
    with pytest.raises(ProductUnavailable):
        await r.enter("flash", timeout=0.1)                  # produto fora de qualquer modo

    # as tres sessoes drenadas voltam ao M-sep
    assert park.saved[("rtx3090-27b", "27b")] == 9000
    assert await r.switch_mode("M-sep", "teste") is True
    assert park.resident[("rtx3090-27b", "27b")] == 9000
    assert park.resident[("mi50-router", "mi50-27b")] == 12000
    assert park.resident[("rx-35b", "35b")] == 5000


async def test_unidade_que_volta_religa_o_que_foi_desligado(park):
    """O router so religa o que ELE desligou; drain do operador nunca e removido."""
    r = await router(park)
    assert await r.switch_mode("M-HIP") is True
    park.present["u-rx"] = False                 # a RX cai antes da volta
    assert await r.switch_mode("M-sep") is True
    assert not r.allow_backend("rx-35b")
    park.present["u-rx"] = True                  # volta sem restart do pool
    await r.step()
    assert r.allow_backend("rx-35b")
    lease = await r.enter("35b")
    assert lease.backend == "rx-35b"
    lease.release()


# ---- (e) unidade ausente nao derruba os outros ---------------------------

async def test_unidade_ausente_como_a_3090_nao_derruba_os_outros(park):
    park.present["u-3090"] = False
    park.ready["rtx3090-27b"] = False
    r = await router(park)
    assert r.mode == "M-sep"
    assert not r.allow_backend("rtx3090-27b")

    lease = await r.enter("27b")
    assert lease.backend == "mi50-router", "27B cai na MI50 (preferencia seguinte)"
    lease.release()
    lease = await r.enter("35b")
    assert lease.backend == "rx-35b"
    lease.release()

    # o bloco AMD (RX+MI50) sobe mesmo com a 3090 ausente: a falta fica isolada
    assert await r.switch_mode("M-HIP", "teste") is True
    assert r.mode == "M-HIP"
    lease = await r.enter("35b", ctx=262144)
    assert lease.backend == "amd-block"
    lease.release()
    with pytest.raises(ProductUnavailable):
        await r.enter("27b", timeout=0.2)      # so a 3090 serviria 27B no M-HIP
    assert r.broken is False
    assert r.allow_backend("amd-block")

    # e a volta nao perde a MI50 por causa da 3090 ausente
    assert await r.switch_mode("M-sep", "teste") is True
    lease = await r.enter("27b")
    assert lease.backend == "mi50-router"
    lease.release()


# ---- (b) roteamento por produto + troca de modo da unidade compartilhada --

async def test_troca_por_modo_da_unidade_compartilhada_drena_e_volta(park):
    # sem 3090 e sem RX: o 27B e o 35B so existem na MI50 (unidade compartilhada, S2)
    park.present["u-3090"] = False
    park.present["u-rx"] = False
    park.ready["rtx3090-27b"] = False
    park.ready["rx-35b"] = False
    r = await router(park)
    assert r.unit_product("u-mi50") == "27b"

    waiting = asyncio.create_task(r.enter("35b", timeout=3))
    await asyncio.sleep(0.05)
    assert not waiting.done()
    assert await r.step() is True
    lease = await waiting
    assert lease.backend == "mi50-router"
    assert r.unit_product("u-mi50") == "35b"
    lease.release()

    # protocolo: drenou antes de desligar e salvou o KV do produto que saiu
    deactivate = park.events.index(("deactivate", "mi50-router"))
    assert park.events.index(("drain", "mi50-router")) < deactivate
    assert park.events.index(("save", "mi50-router", "mi50-27b")) < deactivate
    assert ("activate", "mi50-router", "mi50-35b") in park.events

    # volta para o 27B: demanda + step, KV do 27B restaurado
    park.free["mi50-router"] = 2
    waiting = asyncio.create_task(r.enter("27b", timeout=3))
    await asyncio.sleep(0.05)
    assert await r.step() is True
    lease = await waiting
    assert lease.backend == "mi50-router"
    lease.release()
    assert r.unit_product("u-mi50") == "27b"
    assert park.resident[("mi50-router", "mi50-27b")] == 12000


async def test_histerese_impede_troca_com_o_produto_atual_em_uso(park):
    park.present["u-3090"] = False
    park.ready["rtx3090-27b"] = False
    r = await router(park)
    r.policy.min_mode_s = 600
    lease = await r.enter("27b")
    assert r.decide_unit_product("u-mi50") is None
    lease.release()


# ---- (c) admissao por RAM/CPU -------------------------------------------

class Probe:
    def __init__(self, mem=16384.0, load1=0.5, ncpu=8, error=None):
        self.mem, self.load1, self.ncpu, self.error = mem, load1, ncpu, error
        self.calls = 0

    def sample(self):
        self.calls += 1
        if self.error:
            raise self.error
        return HostSample(mem_available_mib=self.mem, load1=self.load1, ncpu=self.ncpu)


def offload_config(**admission):
    raw = units_block()
    raw["admission"] = {"enabled": True, "mem_floor_mib": 4096, "cpu_load_max": 0.8,
                        "sample_ttl_s": 0.0, **admission}
    raw["modes"]["M-sep"]["placements"][3].update(offload=True, working_set_mib=6144)
    return config(units=raw)


async def test_admissao_recusa_offload_sem_ram_e_libera_quando_cabe(park):
    probe = Probe(mem=8192)          # 8192 < 6144 + 4096
    r = await router(park, offload_config(), host=probe)
    placement = [pl for pl in r.placements() if pl.backend == "rx-35b"][0]
    assert r.admission.check(placement) == (False, "mem")
    # o backend segue estruturalmente elegivel (o Pool nao troca de destino por RAM)
    assert r.allow_backend("rx-35b")
    with pytest.raises(ProductUnavailable) as err:
        await r.enter("35b", timeout=0.1)
    assert "admissao mem" in str(err.value)

    probe.mem = 16384
    lease = await r.enter("35b", timeout=1)
    assert lease.backend == "rx-35b"
    lease.release()


async def test_admissao_recusa_cpu_e_falha_fechada_sem_amostra(park):
    r = await router(park, offload_config(), host=Probe(load1=7.0, ncpu=8))
    placement = [pl for pl in r.placements() if pl.backend == "rx-35b"][0]
    assert r.admission.check(placement) == (False, "cpu")

    r = await router(park, offload_config(), host=Probe(error=OSError("sem /proc")))
    assert r.admission.check(placement) == (False, "probe-unavailable")

    # fail_open explicito (nunca default) libera
    open_cfg = offload_config(fail_open=True)
    r = await router(park, open_cfg, host=Probe(error=OSError("sem /proc")))
    placement = [pl for pl in r.placements() if pl.backend == "rx-35b"][0]
    assert r.admission.check(placement) == (True, "probe-unavailable-fail-open")


async def test_admissao_nao_afeta_placement_residente(park):
    r = await router(park, offload_config(), host=Probe(error=OSError("sem /proc")))
    placement = [pl for pl in r.placements() if pl.backend == "rtx3090-27b"][0]
    assert r.admission.check(placement) == (True, "resident")
    lease = await r.enter("27b")
    assert lease.backend == "rtx3090-27b"
    lease.release()


# ---- (d) handoff v4 entre unidades --------------------------------------

def facts(sha="a" * 64, contract=None, ctx=131072, np=2, k="q8_0", v="q4_0"):
    from pool_proxy.units import EndpointFacts
    return EndpointFacts(model_path="/models/qwen3.8-27b.gguf", gguf_sha256=sha,
                         state_contract=dict(contract or V4), ctx_slot=ctx, np=np,
                         cache_type_k=k, cache_type_v=v)


def handoff_park(park, **kw):
    park.facts[("rtx3090-27b", "27b")] = facts(**kw)
    park.facts[("mi50-router", "mi50-27b")] = facts(**kw)
    return park


async def test_handoff_v4_entre_unidades_aprova_e_executa(park):
    handoff_park(park)
    r = await router(park)
    plan = await r.plan_handoff("27b", 9000)
    assert plan.source.backend == "rtx3090-27b"
    assert plan.target.backend == "mi50-router"
    assert set(plan.source.units) & set(plan.target.units) == set()
    assert plan.contract["state_version"] == 4
    assert await r.execute_handoff(plan) is True
    assert park.transfers == [("rtx3090-27b", "mi50-router", 9000, "mi50-27b")]
    assert await r.handoff("27b", 9000) is True


async def test_handoff_v4_recusa_gguf_contrato_slot_e_limiar(park):
    handoff_park(park)
    r = await router(park)

    park.facts[("mi50-router", "mi50-27b")] = facts(sha="b" * 64)
    with pytest.raises(HandoffRejected, match="GGUF SHA256"):
        await r.plan_handoff("27b", 9000)

    v2 = {"contract": "legacy-v2", "family": "fork-v2", "kv_layout": "fork-v2",
          "state_version": 2, "read_versions": [2], "write_versions": [2]}
    handoff_park(park)
    park.facts[("mi50-router", "mi50-27b")] = facts(contract=v2)
    # t2416 (nota): a mensagem virou "contrato <lado> fora do aceito (…; aceitos v…)" quando a
    # config passou a declarar `state_versions_aceitos` (t2415); o regex aceita as duas formas.
    with pytest.raises(HandoffRejected, match="fora do (v4|aceito)"):
        await r.plan_handoff("27b", 9000)

    handoff_park(park, k="f16")
    with pytest.raises(HandoffRejected, match="cache-type"):
        await r.plan_handoff("27b", 9000)

    handoff_park(park)
    with pytest.raises(HandoffRejected, match="minimo"):
        await r.plan_handoff("27b", 1000)

    park.free["mi50-router"] = 0
    with pytest.raises(HandoffRejected, match="slot livre"):
        await r.plan_handoff("27b", 9000)
    park.free.pop("mi50-router")


async def test_handoff_suspenso_com_unidade_compartilhada_no_35b(park):
    handoff_park(park)
    r = await router(park)
    # MI50 carregada no 35B (S2): ela nao pode receber o handoff do 27B enquanto nao voltar
    r._unit_products["u-mi50"] = "35b"
    park.model["mi50-router"] = "mi50-35b"
    with pytest.raises(HandoffRejected, match="unidade_em_outro_produto:u-mi50"):
        await r.plan_handoff("27b", 9000, target_unit="u-mi50")

    # sem a 3090 nao ha segunda unidade para o 27B: recusa por destino, nunca handoff na mesma
    park.present["u-3090"] = False
    park.ready["rtx3090-27b"] = False
    r._unit_products["u-mi50"] = "27b"
    with pytest.raises(HandoffRejected, match="origem|destino"):
        await r.plan_handoff("27b", 9000)


# ---- filtro do Pool (integracao minima) ---------------------------------

async def test_pool_so_oferece_backend_da_unidade_ativa(env):
    cfg_units = {
        "enabled": True,
        "units": {"u-a": {"arch": "cuda"}, "u-b": {"arch": "hip"}},
        "products": {"27b": {"ctx_min": 1}},
        "modes": {
            "M-sep": {"placements": [
                {"product": "27b", "backend": "a", "units": ["u-a"]}]},
            "M-b": {"placements": [
                {"product": "27b", "backend": "b", "units": ["u-b"]}]},
        },
        "mode_min_s": 0, "mode_dwell_s": 0, "drain_timeout_s": 2.0,
        "mode_switch_timeout_s": 2.0, "eval_interval_s": 3600,
    }
    p = await env([Fake("a"), Fake("b")], [{}, {}], units=cfg_units)
    try:
        assert p.app.units is not None
        status, chosen, _reason, _txt = await p.chat([{"role": "user", "content": "oi"}])
        assert status == 200 and chosen == "a"
        assert await p.app.units.switch_mode("M-b") is True
        status, chosen, _reason, _txt = await p.chat([{"role": "user", "content": "oi"}])
        assert status == 200 and chosen == "b"
    finally:
        await p.stop()


async def test_pool_sem_units_nao_muda_nada(env):
    p = await env([Fake("a")], [{}])
    try:
        assert p.app.units is None
        assert p.app.pool.unit_filter is None
        assert (await p.chat([{"role": "user", "content": "oi"}]))[1] == "a"
    finally:
        await p.stop()


# ---- config -------------------------------------------------------------

def test_config_units_inativo_por_default():
    cfg = make_cfg([{"name": "a", "url": "http://127.0.0.1:1", "engine_id": "e", "engine_owner": "p"}])
    assert cfg.settings.units.enabled is False
    assert cfg.settings.units.modes == {}


def test_config_reprova_unidade_modo_e_backend_desconhecidos():
    bad = units_block()
    bad["modes"]["M-sep"]["placements"][0]["units"] = ["u-inexistente"]
    with pytest.raises(ValueError, match="unidade desconhecida"):
        config(units=bad)

    bad = units_block()
    bad["modes"]["M-sep"]["placements"][0]["backend"] = "nao-existe"
    with pytest.raises(ValueError, match="backend inexistente"):
        config(units=bad)

    bad = units_block()
    bad["default_mode"] = "M-nada"
    with pytest.raises(ValueError, match="default_mode"):
        config(units=bad)

    bad = units_block()
    bad["chave-nova"] = 1
    with pytest.raises(ValueError, match="desconhecidas"):
        config(units=bad)


def test_config_reprova_bloco_exclusivo_com_duas_unidades_e_produto_sem_model():
    bad = units_block()
    bad["modes"]["M-HIP"]["placements"].append(
        {"product": "27b", "backend": "rtx3090-27b", "units": ["u-rx"]})
    with pytest.raises(ValueError, match="bloco exclusivo"):
        config(units=bad)

    bad = units_block()
    bad["modes"]["M-sep"]["placements"][2].pop("model")
    with pytest.raises(ValueError, match="sem `model` distinto"):
        config(units=bad)

    bad = units_block()
    bad["units"]["u-rx"]["shared"] = True
    with pytest.raises(ValueError, match="nenhum modo tem mais de um produto"):
        config(units=bad)


def test_config_reprova_admissao_e_handoff_incoerentes():
    bad = units_block()
    bad["admission"] = {"enabled": True, "cpu_load_max": 1.5}
    with pytest.raises(ValueError, match="cpu_load_max"):
        config(units=bad)

    bad = units_block()
    bad["admission"] = {"enabled": True, "offload_backends": ["nao-existe"]}
    with pytest.raises(ValueError, match="backend desconhecido"):
        config(units=bad)

    bad = units_block()
    bad["handoff"] = {"enabled": True, "state_version": 0}
    with pytest.raises(ValueError, match="state_version"):
        config(units=bad)


def test_placement_dos_produtos_declara_as_unidades():
    cfg = config()
    assert units_backends(cfg.settings.units) == {
        "u-3090": {"rtx3090-27b", "rpc-3090"},
        "u-rx": {"rx-35b", "amd-block"},
        "u-mi50": {"mi50-router", "amd-block"},
    }
    # bloco e processo unico sobre VARIAS unidades; 27B na 3090 dentro do M-HIP nao e bloco
    m_hip = {pl.backend: pl for pl in UnitRouter(cfg.settings.units, AsyncFactsPark()
                                                 ).placements("M-HIP")}
    assert m_hip["amd-block"].block is True
    assert m_hip["rtx3090-27b"].block is False
    placement = Placement(mode="M-sep", product="27b", backend="rtx3090-27b", model="27b",
                          units=("u-3090",), block=False, offload=False,
                          working_set_mib=0.0, ctx=131072)
    assert placement.key == ("27b", "rtx3090-27b", ("u-3090",))
