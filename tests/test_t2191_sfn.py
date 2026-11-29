"""Testes offline do setup S-FN (FN7/t2191) — 27B na 3090 + Flash-Next na RX solo.

Sem GPU, sem rede, sem produção: o parser real (`config.load`) carrega o contrato vivo do
control-host (`deploy/config-r1-candidate.yaml`) e o espelho preparado (`deploy/setups/s-fn.yaml`), e o
`UnitRouter` roda contra o `FakePark` da t2136. O que se prova:

* o modo `S-FN` e o produto `flashnext` existem no contrato vivo, com ctx 49152 por slot
  (t2196/FN8b; piso do projeto 32768) e o backend `rx-flashnext` (`:8003`, np 2 = a
  `max_concurrency` da admissao desde a t2216, `engine_id` igual ao
  `--slot-operation-engine-id` da unit);
* o atuador e a ponte de saude do rx-host conhecem a unit nova (`u-rx-flashnext`) — sem isso a
  troca de setup nao sobe a engine e o `require_engine_on_gpu` cai fail-closed;
* a troca `S-MIX -> S-FN` drena e derruba o bloco AMD (`u-hip-35b`) e sobe a `u-rx-flashnext`
  **sem tocar na 3090**; a volta faz o inverso — e nenhuma das duas inventa migracao quente
  (o Flash-Next nao tem par de contrato v4);
* o Flash-Next nao declara `handoff_*` falso (GGUF/arquitetura proprios): o scheduler nao pode
  prometer restore de sessao que nao existe.
"""
from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from pool_proxy import config as cfgmod
from pool_proxy.units import EndpointFacts, HostSample, ProductUnavailable, UnitRouter

HERE = Path(__file__).resolve().parents[1]
LIVE = HERE / "deploy" / "config-r1-candidate.yaml"
SFN = HERE / "deploy" / "setups" / "s-fn.yaml"
GGUF_27B = ("/models/swift15-27b-gsqrco-iq3s-mtp/"
            "Swift-1.5-Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf")
GGUF_FN = ("/models/qwen3.8-flashnext-avalon-iq3ks/"
           "Qwen3.8-Flash-Next-Avalon-IQ3KS-00001-of-00033.gguf")

BACKENDS = ("rtx3090-27b", "rtx3090-35b", "rx-27b", "amd-block-27b", "amd-block-35b",
            "mi50-router", "rx-flashnext")


class FakePark:
    def __init__(self, running=()):
        self.present = {u: True for u in ("u-3090", "u-rx", "u-mi50")}
        self.ready = {b: b in running for b in BACKENDS}
        self.model: dict[str, str] = {}
        self.resident: dict[tuple[str, str], int] = {}
        self.saved: dict[tuple[str, str], int] = {}
        self.events: list[tuple] = []
        self.facts: dict[tuple[str, str], EndpointFacts] = {}
        self.free: dict[str, int] = {}

    def unit_available(self, unit):
        return self.present.get(unit, True)

    def backend_ready(self, backend):
        return self.ready.get(backend, False)

    def running_backends(self):
        return {b for b, ok in self.ready.items() if ok}

    def active_product(self, unit, candidates):
        return self.model.get("mi50-router") if unit == "u-mi50" else None

    async def endpoint_facts(self, backend, model=""):
        return self.facts.get((backend, model))

    def free_slots(self, backend, model=""):
        return self.free.get(backend)

    async def drain(self, backend, timeout):
        self.events.append(("drain", backend))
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
        self.events.append(("transfer", source, target, model, tokens))
        return True


class Probe:
    def __init__(self, mem=16384.0, load1=0.5, ncpu=8):
        self.mem, self.load1, self.ncpu = mem, load1, ncpu

    def sample(self):
        return HostSample(mem_available_mib=self.mem, load1=self.load1, ncpu=self.ncpu)


def load(path=LIVE):
    assert Path(path).is_file(), f"config ausente: {path}"
    return cfgmod.load(str(path))


async def router(running=("rtx3090-27b", "amd-block-35b")):
    park = FakePark(running=running)
    cfg = load()
    r = UnitRouter(cfg.settings.units, park, clock=__import__("time").monotonic,
                   host=Probe())
    r.sync()
    return r, park, cfg


# ------------------------------------------------------------------ contrato declarado
def test_sfn_carrega_no_parser_real_com_default_s_fn():
    cfg = load(SFN)
    units = cfg.settings.units
    assert units.default_mode == "S-FN"
    assert {"M-sep", "S-AG", "S-MIX", "S-FN", "S-35N"} <= set(units.modes)


def test_modo_sfn_no_contrato_vivo():
    cfg = load()
    units = cfg.settings.units
    mode = units.modes["S-FN"]
    assert mode.block is True
    got = {(p.product, p.backend, tuple(p.units), p.model, p.ctx) for p in mode.placements}
    assert got == {
        ("27b", "rtx3090-27b", ("u-3090",), "mi50-27b", 131072),
        ("flashnext", "rx-flashnext", ("u-rx",), "qwen3.8-flashnext", 49152),
    }
    prod = units.products["flashnext"]
    assert prod.ctx_min == 32768, "ctx do Flash-Next nunca abaixo do piso de 32k"
    assert prod.models == ["qwen3.8-flashnext"]
    assert "qwen3.8-flashnext" in cfg.models


def test_backend_rx_flashnext_aponta_para_a_unit_e_a_porta_certas():
    cfg = load()
    be = [b for b in cfg.backends if b.name == "rx-flashnext"][0]
    assert be.url == "http://rx-host:8003"
    assert be.engine_id == "rx-flashnext"
    # t2216: ctx_max e' o ctx POR SLOT da engine (98304/2 = 49 152) e np 2 e' a admissao
    # (max_concurrency do backend: `Semaphore(np)` no BackendState). O np 4/c196608 da t2196
    # fechava no bench direto mas morreu por OOM do cgroup com 2 sessoes pelo pool
    # (t2213 §4.4): o orcamento de RAM vive em containers/amd/rx-flashnext/flashnext.env.
    assert be.ctx_max == 49152
    assert be.np == 2
    assert be.models == ["qwen3.8-flashnext"]
    # sem par v4: nao declarar caminho de handoff (o pool prometeria restore inexistente)
    assert not getattr(be, "handoff_model_path", None)
    assert not getattr(be, "handoff_gguf_path", None)


def test_atuador_e_ponte_de_saude_conhecem_a_unit_nova():
    cfg = load()
    units = cfg.settings.units
    eng = units.actuator.engines["rx-flashnext"]
    assert eng.unit == "u-rx-flashnext"
    assert eng.host.endswith("rx-host")
    bridge = units.scheduler.health_bridges[0]
    assert bridge.engines["rx-flashnext"] == "u-rx-flashnext"
    assert units.scheduler.gpu_log_paths["rx-flashnext"] == "/var/log/llama/u-rx-flashnext.log"
    # a troca so e possivel se o atuador souber parar a outra engine da mesma placa
    assert units.actuator.engines["amd-block-35b"].unit == "u-hip-35b"


# ------------------------------------------------------------------ roteamento/troca
async def test_s_mix_nao_serve_flashnext():
    r, park, _ = await router()
    assert r.mode == "S-MIX"
    with pytest.raises(ProductUnavailable):
        await r.enter("flashnext", timeout=0.1)


async def test_troca_s_mix_para_s_fn_troca_so_a_rx():
    r, park, _ = await router()
    park.resident[("amd-block-35b", "qwen3.6-35b-mhip")] = 20000
    lease = await r.enter("35b")
    assert lease.backend == "amd-block-35b"
    task = asyncio.create_task(r.switch_mode("S-FN", "teste"))
    await asyncio.sleep(0.05)
    assert not task.done(), "a troca nao pode entrar com pedido 35B em voo no bloco AMD"
    lease.release()
    assert await task is True
    assert r.mode == "S-FN"
    events = park.events
    assert ("drain", "amd-block-35b") in events
    assert ("save", "amd-block-35b", "qwen3.6-35b-mhip") in events
    assert ("deactivate", "amd-block-35b") in events
    assert ("activate", "rx-flashnext", "qwen3.8-flashnext") in events
    assert ("drain", "rtx3090-27b") not in events       # a 3090 fica de pe
    assert ("deactivate", "rtx3090-27b") not in events

    lease_fn = await r.enter("flashnext")
    assert lease_fn.backend == "rx-flashnext"
    lease_fn.release()
    lease27 = await r.enter("27b")
    assert lease27.backend == "rtx3090-27b"
    lease27.release()


async def test_volta_s_fn_para_s_mix_sobe_o_bloco_amd_e_nao_promete_restore_do_flashnext():
    r, park, _ = await router(running=("rtx3090-27b", "amd-block-35b"))
    assert r.mode == "S-MIX"
    assert await r.switch_mode("S-FN", "teste") is True
    assert r.mode == "S-FN"
    park.resident[("rx-flashnext", "qwen3.8-flashnext")] = 9000

    park.events.clear()
    park.ready["rtx3090-27b"] = True
    assert await r.switch_mode("S-MIX", "teste") is True
    assert r.mode == "S-MIX"
    assert ("deactivate", "rx-flashnext") in park.events
    assert ("activate", "amd-block-35b", "qwen3.6-35b-mhip") in park.events
    assert ("drain", "rtx3090-27b") not in park.events
    # sem par v4: o KV do Flash-Next nao e restaurado em lugar nenhum (cai a frio)
    assert not any(e[0] == "restore" and e[1] == "rx-flashnext" for e in park.events)


async def test_s_fn_serve_27b_na_3090_e_flashnext_na_rx_e_nao_35b():
    r, park, _ = await router(running=("rtx3090-27b",))
    assert r.mode == "S-FN" or await r.switch_mode("S-FN", "teste") is True
    assert r.mode == "S-FN"
    lease27 = await r.enter("27b")
    assert lease27.backend == "rtx3090-27b"
    lease_fn = await r.enter("flashnext")
    assert lease_fn.backend == "rx-flashnext"
    assert lease_fn.placement.ctx == 49152
    with pytest.raises(ProductUnavailable):
        await r.enter("35b", timeout=0.1)
    lease27.release()
    lease_fn.release()
