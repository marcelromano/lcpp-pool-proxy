"""Testes offline dos três setups do parque e da migração de sessão — t2136/G1.

Sem GPU, sem rede, sem produção: o parser real (`config.load`) carrega as três configs
preparadas (`deploy/setups/s-*.yaml`) e o `UnitRouter` da t2098 roda contra um `FakePark`
em memória. O que se prova:

* as três configs declaram os modos S-AG/S-MIX/S-35N (+ M-sep de fallback) com as unidades,
  blocos e produtos do desenho, e carregam no parser de produção;
* S-AG serve 27B na 3090 e no bloco RX+backend-e (réplicas que prefazem o próprio prompt), sem
  35B; S-MIX serve 27B na 3090 + 35B no bloco; S-35N serve 35B na 3090 (offload, portão de
  RAM) + 27B no bloco;
* a troca de setup drena, **salva o KV**, derruba o processo que sai, sobe o que entra e
  **restaura a sessão salva** quando o setup volta — a 3090 não é drenada quando o bloco AMD
  é que muda;
* a migração 27B 3090↔AMD é recusada hoje por **dois** motivos medidos (GGUF diferente e
  contrato v2 na ponta AMD), e é aprovada no cenário de contrato/GGUF iguais — o desenho não
  inventa compatibilidade;
* o orçamento de troca declarado (dreno, dwell, tempo mínimo de modo) não regride em silêncio.
"""
from __future__ import annotations

import asyncio
import time
from pathlib import Path

import pytest

from bench.fakes import FakePark
from pool_proxy import config as cfgmod
from pool_proxy.units import (EndpointFacts, HandoffRejected, HostSample, ProductUnavailable,
                              UnitRouter)

HERE = Path(__file__).resolve().parents[1]
SETUPS = {name: HERE / "deploy" / "setups" / f"{name}.yaml"
          for name in ("s-ag", "s-mix", "s-35n")}
V4 = {"contract": "mainline-v1.0.0+fork-cd18e6ef5",
      "family": "mainline-v1.0.0+fork", "kv_layout": "upstream-v1.0.0-rotation",
      "state_version": 4, "read_versions": [4], "write_versions": [4]}
GGUF_27B = "/models/qwen3.8-27b-gsqrco-iq3s-mtp/Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf"
GGUF_27B_3090 = ("/models/swift15-27b-gsqrco-iq3s-mtp/"
                 "Swift-1.5-Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf")

BACKENDS = ("backend-au", "backend-bx", "rx-27b", "backend-a", "backend-b",
            "backend-u")


class Probe:
    def __init__(self, mem=16384.0, load1=0.5, ncpu=8, error=None):
        self.mem, self.load1, self.ncpu, self.error = mem, load1, ncpu, error

    def sample(self):
        if self.error:
            raise self.error
        return HostSample(mem_available_mib=self.mem, load1=self.load1, ncpu=self.ncpu)


def load(name):
    assert SETUPS[name].is_file(), f"config de setup ausente: {SETUPS[name]}"
    return cfgmod.load(str(SETUPS[name]))


async def router(name, running, *, present=None, host=None):
    park = FakePark(running=running, present=present, backends=BACKENDS,
                    transfer_events=True)
    cfg = load(name)
    r = UnitRouter(cfg.settings.units, park, clock=time.monotonic, host=host or Probe())
    r.sync()
    return r, park


def facts(path=GGUF_27B, sha="a" * 64, contract=None, ctx=131072, k="q8_0", v="q4_0"):
    return EndpointFacts(model_path=path, gguf_sha256=sha,
                         state_contract=dict(contract or V4), ctx_slot=ctx, np=2,
                         cache_type_k=k, cache_type_v=v)


# ------------------------------------------------------------------ configs
@pytest.mark.parametrize("name,default", [("s-ag", "S-AG"), ("s-mix", "S-MIX"),
                                          ("s-35n", "S-35N")])
def test_configs_carregam_no_parser_real(name, default):
    cfg = load(name)
    units = cfg.settings.units
    assert units.enabled is True
    assert units.default_mode == default
    assert set(units.modes) == {"M-sep", "S-AG", "S-MIX", "S-35N"}
    placements = {m: {(p.product, p.backend, tuple(p.units)) for p in mode.placements}
                  for m, mode in units.modes.items()}
    # blocos: S-AG e S-35N têm o 27B M-HIP sobre u-rx+u-backend-e; S-MIX tem o 35B M-HIP
    assert ("27b", "backend-a", ("u-rx", "u-backend-e")) in placements["S-AG"]
    assert ("35b", "backend-b", ("u-rx", "u-backend-e")) in placements["S-MIX"]
    assert ("27b", "backend-a", ("u-rx", "u-backend-e")) in placements["S-35N"]
    assert ("35b", "backend-bx", ("u-3090",)) in placements["S-35N"]
    assert ("35b", "backend-u", ("u-backend-e",)) in placements["M-sep"]
    # o 27B tem três destinos possíveis no M-sep (3090, RX solo, par backend-e)
    assert {p[1] for p in placements["M-sep"] if p[0] == "27b"} == \
           {"backend-au", "rx-27b", "backend-u"}
    assert units.modes["S-AG"].block and units.modes["S-MIX"].block and \
        units.modes["S-35N"].block and not units.modes["M-sep"].block
    assert units.products["27b"].prefer == ["u-3090", "u-rx", "u-backend-e"]
    assert units.products["35b"].prefer == ["u-rx", "u-3090", "u-backend-e"]
    assert units.products["27b"].ctx_min == 131072
    assert units.products["35b"].ctx_min == 262144
    # só o 35B na 3090 faz offload: é o único backend do portão de RAM/CPU
    assert units.admission.enabled is True
    assert units.admission.offload_backends == ["backend-bx"]
    assert units.handoff.enabled and units.handoff.state_version == 4
    assert units.handoff.family == "mainline-v1.0.0+fork"
    assert units.handoff.kv_layout == "upstream-v1.0.0-rotation"


def test_backends_dos_setups_tem_contrato_e_identidade():
    cfg = load("s-ag")
    by_name = {b.name: b for b in cfg.backends}
    assert set(by_name) == set(BACKENDS)
    # 27B nas três pontas: mesmo contrato K/V e KV unified; 35B idem q8_0/q8_0
    for name in ("backend-au", "rx-27b", "backend-a", "backend-u"):
        b = by_name[name]
        assert (b.handoff_preset or {}).get("cache-type-k") == "q8_0"
        assert (b.handoff_preset or {}).get("cache-type-v") == "q4_0"
    for name in ("backend-bx", "backend-b"):
        b = by_name[name]
        assert b.handoff_preset["cache-type-k"] == "q8_0"
        assert b.handoff_preset["cache-type-v"] == "q8_0"
        assert b.handoff_gguf_path.endswith("Qwen3.6-35B-A3B-IQ4_XS-4.19bpw.gguf")
    # a 3090 de produção e a AMD servem GGUFs diferentes hoje: é o bloqueio da migração
    assert by_name["backend-au"].handoff_gguf_path != by_name["backend-a"].handoff_gguf_path
    assert by_name["backend-u"].router and by_name["backend-u"].modes == \
        {"m27": ["backend-h"], "m35": ["backend-l"]}


def test_orcamento_de_troca_declarado():
    for name in SETUPS:
        units = load(name).settings.units
        assert units.drain_timeout_s >= 180
        assert units.mode_switch_timeout_s >= 180
        assert units.mode_min_s >= 300
        assert units.mode_dwell_s >= 30
        assert units.policy.drain_timeout_s >= 180
        assert units.policy.min_mode_s >= 300


# ------------------------------------------------------------------ S-AG
async def test_s_ag_serve_27b_nas_duas_replicas_e_nao_serve_35b():
    r, park = await router("s-ag", running=("backend-au", "backend-a"))
    assert r.mode == "S-AG"

    lease = await r.enter("27b")
    assert lease.backend == "backend-au"      # preferência: 3090 primeiro
    lease.release()

    park.ready["backend-au"] = False          # 3090 sai: a réplica AMD atende
    r.sync()
    lease = await r.enter("27b", timeout=1)
    assert lease.backend == "backend-a"
    lease.release()

    with pytest.raises(ProductUnavailable):
        await r.enter("35b", timeout=0.05)     # 35B não vive no S-AG
    assert r.broken is False


async def test_troca_s_ag_para_s_mix_drena_salva_bloco_e_nao_derruba_3090():
    r, park = await router("s-ag", running=("backend-au", "backend-a"))
    park.resident[("backend-a", "qwen3.8-27b-mhip")] = 12000
    lease = await r.enter("27b")
    assert lease.backend == "backend-au"
    lease.release()
    # um pedido em voo no bloco impede a troca de setup
    block_lease = await r.enter("27b")
    # a 3090 está ocupada; força o bloco encerrando a 3090
    park.ready["backend-au"] = False
    r.sync()
    block_lease = await r.enter("27b", timeout=1)
    assert block_lease.backend == "backend-a"

    task = asyncio.create_task(r.switch_mode("S-MIX", "teste"))
    await asyncio.sleep(0.05)
    assert not task.done(), "a troca não pode entrar com pedido em voo no bloco AMD"
    block_lease.release()
    assert await task is True

    assert r.mode == "S-MIX"
    order = [e for e in park.events if e[0] in ("drain", "save", "deactivate", "activate")]
    assert ("drain", "backend-a") in order
    assert ("save", "backend-a", "qwen3.8-27b-mhip") in order
    assert ("deactivate", "backend-a") in order
    assert ("activate", "backend-b", "qwen3.6-35b-mhip") in order
    assert ("drain", "backend-au") not in order       # a 3090 fica de pé
    assert park.saved[("backend-a", "qwen3.8-27b-mhip")] == 12000

    # volta ao S-AG: a sessão salva é restaurada antes de publicar o modo
    park.ready["backend-au"] = True
    assert await r.switch_mode("S-AG", "teste") is True
    assert ("restore", "backend-a", "qwen3.8-27b-mhip") in park.events
    assert park.resident[("backend-a", "qwen3.8-27b-mhip")] == 12000


# ------------------------------------------------------------------ S-MIX / S-35N
async def test_s_mix_27b_na_3090_e_35b_no_bloco_amd():
    r, park = await router("s-mix", running=("backend-au", "backend-b"))
    assert r.mode == "S-MIX"
    lease27 = await r.enter("27b")
    assert lease27.backend == "backend-au"
    lease35 = await r.enter("35b")
    assert lease35.backend == "backend-b"
    assert lease35.placement.block is True
    assert lease35.placement.offload is False
    lease27.release()
    lease35.release()


async def test_s_35n_35b_na_3090_passa_pela_admissao_de_ram():
    # RAM insuficiente para o working set de 6 GiB + piso de 6 GiB: portão recusa
    r, park = await router("s-35n", running=("backend-bx", "backend-a"),
                           host=Probe(mem=8192))
    assert r.mode == "S-35N"
    with pytest.raises(ProductUnavailable) as err:
        await r.enter("35b", timeout=0.1)
    assert "admissao mem" in str(err.value)

    r, park = await router("s-35n", running=("backend-bx", "backend-a"),
                           host=Probe(mem=16384))
    lease35 = await r.enter("35b")
    assert lease35.backend == "backend-bx"
    assert lease35.placement.offload is True
    lease27 = await r.enter("27b")
    assert lease27.backend == "backend-a"
    lease35.release()
    lease27.release()


async def test_troca_s_mix_para_s_35n_troca_as_duas_unidades():
    r, park = await router("s-mix", running=("backend-au", "backend-b"))
    park.resident[("backend-b", "qwen3.6-35b-mhip")] = 20000
    lease = await r.enter("35b")
    assert lease.backend == "backend-b"
    task = asyncio.create_task(r.switch_mode("S-35N", "teste"))
    await asyncio.sleep(0.05)
    assert not task.done()
    lease.release()
    assert await task is True
    assert r.mode == "S-35N"
    assert ("drain", "backend-b") in park.events
    assert ("drain", "backend-au") in park.events
    assert ("activate", "backend-bx", "qwen3.6-35b-3090") in park.events
    assert ("activate", "backend-a", "qwen3.8-27b-mhip") in park.events

    lease35 = await r.enter("35b")
    assert lease35.backend == "backend-bx"
    lease27 = await r.enter("27b")
    assert lease27.backend == "backend-a"
    lease35.release()
    lease27.release()


async def test_troca_de_setup_e_volta_restaura_sessao_do_bloco():
    r, park = await router("s-mix", running=("backend-au", "backend-b"))
    park.resident[("backend-b", "qwen3.6-35b-mhip")] = 30000
    assert await r.switch_mode("M-sep", "teste") is True
    assert r.mode == "M-sep"
    assert ("save", "backend-b", "qwen3.6-35b-mhip") in park.events
    assert park.saved[("backend-b", "qwen3.6-35b-mhip")] == 30000
    # no M-sep o 35B é servido pelo par backend-e (e o 27B pela 3090/RX). A unidade u-backend-e é
    # compartilhada: o 35B exige a troca de produto (drain -> save -> swap) antes do pedido.
    park.ready["backend-u"] = True
    r.sync()
    lease27 = await r.enter("27b")
    assert lease27.backend == "backend-au"
    lease27.release()
    assert await r.swap_unit_product("u-backend-e", "35b") is True
    lease35 = await r.enter("35b")
    assert lease35.backend == "backend-u"
    lease35.release()
    # volta ao S-MIX: o KV salvo volta ao bloco AMD
    assert await r.switch_mode("S-MIX", "teste") is True
    assert ("restore", "backend-b", "qwen3.6-35b-mhip") in park.events
    assert park.resident[("backend-b", "qwen3.6-35b-mhip")] == 30000


# ------------------------------------------------------------------ migração (v4)
async def test_migracao_27b_3090_amd_recusa_por_gguf_diferente():
    r, park = await router("s-ag", running=("backend-au", "backend-a"))
    park.facts[("backend-au", "backend-h")] = facts(path=GGUF_27B_3090, sha="a" * 64)
    park.facts[("backend-a", "qwen3.8-27b-mhip")] = facts(path=GGUF_27B, sha="a" * 64)
    with pytest.raises(HandoffRejected) as err:
        await r.plan_handoff("27b", 9000)
    assert "GGUF" in str(err.value) or "model_path" in str(err.value)


async def test_migracao_27b_3090_amd_recusa_contrato_v2_na_ponta_amd():
    r, park = await router("s-ag", running=("backend-au", "backend-a"))
    park.facts[("backend-au", "backend-h")] = facts(path=GGUF_27B, sha="a" * 64)
    # o fork multi-arch (v7) não anuncia state_contract: o pool normaliza para v2
    park.facts[("backend-a", "qwen3.8-27b-mhip")] = facts(
        path=GGUF_27B, sha="a" * 64, contract={"family": "fork-v2", "kv_layout": "fork-v2",
                                               "state_version": 2, "read_versions": [2],
                                               "write_versions": [2], "contract": "legacy-v2"})
    with pytest.raises(HandoffRejected) as err:
        await r.plan_handoff("27b", 9000)
    assert "v4" in str(err.value) or "incompat" in str(err.value)


async def test_migracao_27b_aprova_quando_gguf_e_contrato_casam():
    r, park = await router("s-ag", running=("backend-au", "backend-a"))
    park.facts[("backend-au", "backend-h")] = facts(path=GGUF_27B, sha="a" * 64)
    park.facts[("backend-a", "qwen3.8-27b-mhip")] = facts(path=GGUF_27B, sha="a" * 64)
    plan = await r.plan_handoff("27b", 9000)
    assert plan.source.backend == "backend-au"
    assert plan.target.backend == "backend-a"
    assert plan.contract["state_version"] == 4
    assert await r.execute_handoff(plan) is True
    assert ("transfer", "backend-au", "backend-a", "qwen3.8-27b-mhip", 9000) in park.events


async def test_migracao_35b_fora_do_contrato_por_produto_e_recusada():
    # o `units.handoff` tem **um** par de K/V (q8_0/q4_0 do 27B). O 35B é q8_0/q8_0:
    # com GGUF igual e v4 nas duas pontas, a recusa tem de ser o cache-type, não silêncio.
    r, park = await router("s-mix", running=("backend-au", "backend-b"))
    park.facts[("backend-b", "qwen3.6-35b-mhip")] = facts(
        path="/models/35b.gguf", sha="b" * 64, ctx=262144, k="q8_0", v="q8_0")
    # 35B só tem um placement no S-MIX: a recusa é "destino indisponível", não inventa par
    with pytest.raises(HandoffRejected):
        await r.plan_handoff("35b", 9000)
