"""Testes offline da unidade `u-rx` (RX 7900 XT / rx-host) no router da t2098 — t2119.

Cobre o que a tarefa pede, sem GPU, sem rede, sem producao:

* a config preparada (`deploy/config-units-rx.yaml`) carrega no parser real e declara o
  M-sep desta fase: 27B na RX, 27B/35B na MI50 por troca, 3090 declarada e ausente;
* **u-rx presente**: o 27B e servido pelo backend `rx-27b`; o 35B continua na MI50;
* **u-rx ausente**: o 27B cai para a unidade compartilhada (MI50) sem derrubar o 35B, e a
  volta da RX religa so o que o router desligou;
* **handoff v4 do 27B RX<->MI50** (as duas direcoes), com as recusas que importam
  (GGUF diferente, MI50 carregada no 35B);
* o gate termico (`thermal-check.sh`) e o wrapper da engine (`exec-27b.sh`) falham fechado
  fora do contrato — exercitados contra um `/sys` falso, sem tocar a placa.
"""
from __future__ import annotations

import asyncio
import os
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

from pool_proxy import config as cfgmod
from pool_proxy.units import (EndpointFacts, HandoffRejected, Placement, ProductUnavailable,
                              UnitRouter, units_backends)

HERE = Path(__file__).resolve().parents[1]          # containers/pool-proxy
RX_PKG = HERE.parent / "amd" / "rx-27b"             # containers/amd/rx-27b
DEPLOY_UNITS = HERE / "deploy" / "config-units-rx.yaml"

V4 = {"contract": "mainline-v1.0.0+fork-cd18e6ef5",
      "family": "mainline-v1.0.0+fork", "kv_layout": "upstream-v1.0.0-rotation",
      "state_version": 4, "read_versions": [4], "write_versions": [4]}

GGUF_27B = "/models/qwen3.8-27b-gsqrco-iq3s-mtp/Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf"


def deploy_cfg():
    """A config preparada da t2119, pelo parser de producao (`config.load`)."""
    assert DEPLOY_UNITS.is_file(), f"config de unidade ausente: {DEPLOY_UNITS}"
    return cfgmod.load(str(DEPLOY_UNITS))


def facts(sha="a" * 64, contract=None, ctx=131072, np=2, k="q8_0", v="q4_0", path=GGUF_27B):
    return EndpointFacts(model_path=path, gguf_sha256=sha, state_contract=dict(contract or V4),
                         ctx_slot=ctx, np=np, cache_type_k=k, cache_type_v=v)


class FakePark:
    """Duplo do `ParkOps` para o arranjo da t2119 (RX + MI50 + 3090 ausente).

    Guarda o KV residente por `(backend, modelo)`; `save_state` move residente -> handle,
    `deactivate` derruba o processo e `restore_state` devolve. `events` prova a ordem do
    protocolo (drain -> save -> deactivate -> activate -> restore).
    """

    PRODUCT_BY_MODEL = {"mi50-27b": "27b", "mi50-35b": "35b", "qwen3.8-27b-rx7900xt": "27b"}

    def __init__(self, running=("rx-27b", "mi50-router"), present=None):
        self.present = {"u-rx": True, "u-mi50": True, "u-3090": False}   # 3090 = Fase B
        self.present.update(present or {})
        self.ready = {b: b in running for b in ("rx-27b", "mi50-router", "rtx3090-27b")}
        self.model = {}
        self.resident = {}
        self.saved = {}
        self.events = []
        self.facts = {}
        self.free = {}
        self.transfers = []
        self.drain_delay = {}

    # -- ParkOps --
    def unit_available(self, unit):
        return self.present.get(unit, False)

    def backend_ready(self, backend):
        return self.ready.get(backend, False)

    def running_backends(self):
        return {b for b, ok in self.ready.items() if ok}

    def active_product(self, unit, candidates):
        return self.PRODUCT_BY_MODEL.get(self.model.get("mi50-router"))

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


@pytest.fixture
def park():
    p = FakePark()
    p.resident[("rx-27b", "qwen3.8-27b-rx7900xt")] = 9000
    p.resident[("mi50-router", "mi50-27b")] = 12000
    p.model["mi50-router"] = "mi50-27b"
    return p


async def router(park, cfg=None):
    cfg = cfg or deploy_cfg()
    r = UnitRouter(cfg.settings.units, park)
    r.sync()
    return r


def fast(r):
    """Zera as histereses de tempo: a config preparada usa os valores de PRODUCAO
    (`min_mode_s` 120 s, `switch_min_dwell_s` 10 s, `mode_dwell_s` 10 s) — num teste
    ninguem espera 2 min para ver uma troca."""
    r.policy.min_mode_s = 0
    r.policy.switch_min_dwell_s = 0
    r.policy.switch_min_requests = 1
    r.cfg.mode_min_s = 0
    r.cfg.mode_dwell_s = 0
    return r


# ---- config preparada ----------------------------------------------------

def test_config_u_rx_carrega_no_parser_real_e_declara_o_m_sep_da_fase():
    cfg = deploy_cfg()
    units = cfg.settings.units
    assert units.enabled is True and units.default_mode == "M-sep"
    assert list(units.modes) == ["M-sep"], "esta fase tem um modo so (M-HIP/M-RPC sao t2118/R10)"
    assert units.units["u-rx"].arch == "hip" and units.units["u-rx"].host == "rx"
    assert units.units["u-mi50"].shared is True, "MI50 alterna 27B/35B: uma placa, um produto"
    assert "u-3090" in units.units, "a 3090 e declarada mesmo ausente ate a Fase B"

    # 27B: RX primeiro, MI50 como segunda ponta, 3090 na Fase B; 35B fica na MI50.
    assert units.products["27b"].prefer[0] == "u-rx"
    assert set(units.products["27b"].prefer) == {"u-rx", "u-mi50", "u-3090"}
    assert units.products["35b"].prefer == ["u-mi50"]
    assert units.products["27b"].ctx_min == 131072 == units.products["35b"].ctx_min

    placements = {pl.backend: pl for pl in units.modes["M-sep"].placements}
    assert set(placements) == {"rx-27b", "mi50-router", "rtx3090-27b"}
    assert placements["rx-27b"].product == "27b" and placements["rx-27b"].units == ["u-rx"]
    assert placements["rx-27b"].ctx == 131072
    assert placements["rx-27b"].model == "qwen3.8-27b-rx7900xt", "alias do engine (t2112)"
    assert placements["mi50-router"].units == ["u-mi50"]
    # o mesmo backend com dois produtos precisa de `model` distinto (e tem)
    both = [pl for pl in units.modes["M-sep"].placements if pl.backend == "mi50-router"]
    assert {pl.model for pl in both} == {"mi50-27b", "mi50-35b"}

    assert units_backends(units) == {
        "u-rx": {"rx-27b"},
        "u-mi50": {"mi50-router"},
        "u-3090": {"rtx3090-27b"},
    }
    # handoff v4 ligado e no contrato do 27B; o legado de par fica fora (identidade so do engine)
    assert units.handoff.enabled is True and units.handoff.state_version == 4
    assert (units.handoff.cache_type_k, units.handoff.cache_type_v) == ("q8_0", "q4_0")
    assert cfg.settings.handoff_enabled is False

    # as duas pontas do 27B servem o MESMO GGUF (pre-requisito do handoff v4)
    backends = {b.name: b for b in cfg.backends}
    assert backends["rx-27b"].handoff_gguf_path == backends["mi50-router"].handoff_gguf_path
    assert backends["rx-27b"].ctx_max == 131072 and backends["rx-27b"].np == 2
    assert backends["rx-27b"].url.endswith(":8002")


# ---- u-rx presente -------------------------------------------------------

async def test_u_rx_presente_serve_o_27b_na_rx(park):
    r = fast(await router(park))
    assert r.mode == "M-sep"
    assert r.allow_backend("rx-27b") and r.allow_backend("mi50-router")
    assert not r.allow_backend("rtx3090-27b"), "3090 ausente nao e oferecida"

    lease = await r.enter("27b", timeout=1)
    assert lease.backend == "rx-27b", "27B vai para a RX (preferencia desta fase)"
    assert lease.placement.units == ("u-rx",)
    lease.release()

    # 35B fica na MI50: a MI50 esta no 27B (produto ativo da unidade compartilhada), entao
    # o pedido espera a troca de produto (S2) — drena o 27B da MI50, salva o KV, carrega o
    # 35B e so entao entrega. A RX nao participa da troca.
    waiting = asyncio.create_task(r.enter("35b", timeout=3))
    await asyncio.sleep(0.05)
    assert not waiting.done(), "o 35B nao pode ser servido antes da troca de produto"
    assert await r.step() is True
    lease = await waiting
    assert lease.backend == "mi50-router" and lease.placement.model == "mi50-35b"
    lease.release()
    assert r.unit_product("u-mi50") == "35b"
    assert r.unit_product("u-rx") == "27b", "a RX segue no 27B"
    deactivate = park.events.index(("deactivate", "mi50-router"))
    assert park.events.index(("drain", "mi50-router")) < deactivate
    assert park.events.index(("save", "mi50-router", "mi50-27b")) < deactivate
    assert ("activate", "mi50-router", "mi50-35b") in park.events

    # ctx do contrato: 131 072 cabe; acima disso o placement nao serve
    lease = await r.enter("27b", ctx=131072, timeout=1)
    lease.release()
    with pytest.raises(ProductUnavailable):
        await r.enter("27b", ctx=262144, timeout=0.2)
    assert r.broken is False


async def test_27b_nao_vai_para_a_3090_da_fase_b_enquanto_a_rx_responde(park):
    """A 3090 esta declarada; com a RX de pe, a preferencia mantem o 27B nela."""
    park.present["u-3090"] = True
    park.ready["rtx3090-27b"] = True
    r = await router(park)
    assert r.allow_backend("rtx3090-27b")            # a unidade existe...
    lease = await r.enter("27b", timeout=1)
    assert lease.backend == "rx-27b"                  # ...mas nao e a primeira escolha
    lease.release()


# ---- u-rx ausente --------------------------------------------------------

async def test_u_rx_ausente_cai_na_mi50_sem_derrubar_o_35b(park):
    park.present["u-rx"] = False
    park.ready["rx-27b"] = False
    r = await router(park)
    assert r.mode == "M-sep"
    assert not r.allow_backend("rx-27b"), "backend da unidade ausente nao e oferecido"
    assert r.allow_backend("mi50-router")

    lease = await r.enter("27b", timeout=1)
    assert lease.backend == "mi50-router" and lease.placement.model == "mi50-27b"
    lease.release()

    # o 35B continua servivel: a falta da RX nao contamina a unidade compartilhada
    park.model["mi50-router"] = "mi50-27b"
    assert r.unit_product("u-mi50") == "27b"
    assert r.decide_unit_product("u-mi50") is None   # sem demanda de 35b, nao troca
    assert r.broken is False


async def test_u_rx_ausente_sem_mi50_serve_503_do_produto_e_nada_mais(park):
    """Sem RX e sem MI50: so o 27B falha; o router nao fica `broken` e a volta e limpa."""
    park.present["u-rx"] = False
    park.present["u-mi50"] = False
    park.ready["rx-27b"] = False
    park.ready["mi50-router"] = False
    r = await router(park)
    with pytest.raises(ProductUnavailable) as err:
        await r.enter("27b", timeout=0.2)
    assert "sem placement servivel" in str(err.value)
    assert r.broken is False

    # a RX volta (placa reinstalada, engine religada): religa so o que o router desligou
    park.present["u-rx"] = True
    park.ready["rx-27b"] = True
    await r.step()
    assert r.allow_backend("rx-27b")
    lease = await r.enter("27b", timeout=1)
    assert lease.backend == "rx-27b"
    lease.release()


async def test_dreno_do_operador_na_rx_nao_e_removido_pelo_router(park):
    """O router so religa o que ELE desligou: um dreno do operador na RX continua valendo."""
    park.present["u-rx"] = False
    park.ready["rx-27b"] = False
    r = fast(await router(park))
    assert not r.allow_backend("rx-27b")

    park.present["u-rx"] = True          # a placa voltou...
    park.ready["rx-27b"] = True          # ...e a engine tambem
    r._draining.add("rx-27b")            # mas o operador drenou: o portao fica fechado
    await r.step()
    lease = await r.enter("27b", timeout=1)
    assert lease.backend == "mi50-router", "com a RX drenada o 27B cai para a MI50"
    lease.release()
    assert not any(ev[0] == "activate" and ev[1] == "rx-27b" for ev in park.events),         "o router nao pode reativar uma unidade que o operador drenou"

    r._draining.discard("rx-27b")        # operador liberou (resume)
    await r.step()
    lease = await r.enter("27b", timeout=1)
    assert lease.backend == "rx-27b"
    lease.release()


# ---- handoff v4 do 27B entre RX e MI50 -----------------------------------

def park_with_facts(park, **kw):
    park.facts[("rx-27b", "qwen3.8-27b-rx7900xt")] = facts(**kw)
    park.facts[("mi50-router", "mi50-27b")] = facts(**kw)
    return park


async def test_handoff_v4_do_27b_rx_para_mi50_e_de_volta(park):
    park_with_facts(park)
    park.free["mi50-router"] = 2
    r = await router(park)

    plan = await r.plan_handoff("27b", 9000)
    assert plan.source.backend == "rx-27b" and plan.source.units == ("u-rx",)
    assert plan.target.backend == "mi50-router" and plan.target.units == ("u-mi50",)
    assert set(plan.source.units) & set(plan.target.units) == set(), "unidades distintas"
    assert plan.contract["state_version"] == 4
    assert await r.execute_handoff(plan) is True
    assert park.transfers == [("rx-27b", "mi50-router", 9000, "mi50-27b")]

    # volta MI50 -> RX (o pedido pode cair em qualquer das duas pontas; alvo explicito)
    park.free["mi50-router"] = 2
    plan = await r.plan_handoff("27b", 9000, source_unit="u-mi50", target_unit="u-rx")
    assert plan.source.backend == "mi50-router" and plan.target.backend == "rx-27b"
    assert await r.execute_handoff(plan) is True
    assert park.transfers[-1] == ("mi50-router", "rx-27b", 9000, "qwen3.8-27b-rx7900xt")


async def test_handoff_do_27b_recusa_gguf_contrato_e_mi50_no_35b(park):
    park_with_facts(park)
    r = await router(park)

    # GGUF diferente (fork na RX servindo outro quant) nao viaja
    park.facts[("mi50-router", "mi50-27b")] = facts(sha="b" * 64)
    with pytest.raises(HandoffRejected, match="GGUF SHA256"):
        await r.plan_handoff("27b", 9000)
    park_with_facts(park)

    # contrato fora do v4 (engine antiga na ponta)
    v2 = {"contract": "legacy-v2", "family": "fork-v2", "kv_layout": "fork-v2",
          "state_version": 2, "read_versions": [2], "write_versions": [2]}
    park.facts[("rx-27b", "qwen3.8-27b-rx7900xt")] = facts(contract=v2)
    # t2416 (nota): t2415 passou a listar as versoes aceitas no motivo -> o regex aceita as duas
    # formas ("fora do v4" sem lista, "fora do aceito (…)" com `state_versions_aceitos`).
    with pytest.raises(HandoffRejected, match="fora do (v4|aceito)"):
        await r.plan_handoff("27b", 9000)
    park_with_facts(park)

    # MI50 carregada no 35B (S2): o handoff do 27B fica suspenso ate ela voltar
    r._unit_products["u-mi50"] = "35b"
    park.model["mi50-router"] = "mi50-35b"
    with pytest.raises(HandoffRejected, match="unidade_em_outro_produto:u-mi50"):
        await r.plan_handoff("27b", 9000, target_unit="u-mi50")

    # sem a RX nao ha segunda unidade para o 27B nesta fase
    r._unit_products["u-mi50"] = "27b"
    park.present["u-rx"] = False
    park.ready["rx-27b"] = False
    with pytest.raises(HandoffRejected, match="origem|destino"):
        await r.plan_handoff("27b", 9000)


async def test_handoff_do_27b_nao_aceita_a_propria_unidade(park):
    """`allow_same_unit=False` por default: RX->RX nao e handoff entre unidades."""
    park_with_facts(park)
    park.present["u-mi50"] = False
    park.ready["mi50-router"] = False
    r = await router(park)
    with pytest.raises(HandoffRejected):
        await r.plan_handoff("27b", 9000, target_unit="u-rx")


# ---- gate termico e wrapper da engine (offline, /sys falso) --------------

BASH = shutil.which("bash") or shutil.which("bash.exe")
needs_bash = pytest.mark.skipif(BASH is None, reason="sem bash nesta bancada")

RX_UUID = "2d4056c3af2f7817"


def fake_sys(tmp_path, *, uid=RX_UUID, cap=238000000, perf="manual", sclk_star="2",
             devid="0x744c", card="card2"):
    """Arvore /sys/class/drm falsa com o que `thermal-check.sh` le.

    `sclk_star` e o nivel corrente do `pp_dpm_sclk`: "2" (contrato), "S" (repouso da
    RDNA3, aceito SE perf=manual — decisao de 21/11) ou qualquer outro nivel.
    """
    dev = tmp_path / card / "device"
    hw = dev / "hwmon" / "hwmon7"
    hw.mkdir(parents=True, exist_ok=True)
    (dev / "device").write_text(devid + "\n")
    (dev / "power_dpm_force_performance_level").write_text(perf + "\n")
    niveis = {"S": "0Mhz", "1": "500Mhz", "2": "2075Mhz"}
    linhas = []
    for nivel, mhz in niveis.items():
        marca = " *" if nivel == sclk_star else ""
        linhas.append(f"{nivel}: {mhz}{marca}")
    (dev / "pp_dpm_sclk").write_text("\n".join(linhas) + "\n")
    (hw / "power1_cap").write_text(str(cap) + "\n")
    (dev / "unique_id").write_text(uid + "\n")
    # dois MI50 vizinhos, como no rx-host (a RX e card2)
    for other in ("card0", "card1"):
        d = tmp_path / other / "device"
        d.mkdir(parents=True, exist_ok=True)
        (d / "unique_id").write_text("8b84892172e620fc\n")
    return tmp_path


def run_gate(drm_root, **env):
    e = {**os.environ, "ROCR_VISIBLE_DEVICES": f"GPU-{RX_UUID}",
         "U_RX_EXPECT_CAP_UW": "238000000", "U_RX_EXPECT_SCLK_LEVEL": "2",
         "U_RX_EXPECT_PERF_LEVEL": "manual", "U_RX_DRM_ROOT": str(drm_root), **env}
    return subprocess.run([BASH, str(RX_PKG / "thermal-check.sh")], env=e,
                          capture_output=True, text=True, timeout=60)


@needs_bash
def test_gate_termico_aceita_o_regime_da_t2099(tmp_path):
    r = run_gate(fake_sys(tmp_path))
    assert r.returncode == 0, r.stderr
    assert "OK (cap 238 W, manual, sclk nivel 2)" in r.stdout


@needs_bash
@pytest.mark.parametrize("kw,frag", [
    ({"cap": 190000000}, "power1_cap"),
    ({"perf": "auto"}, "power_dpm_force_performance_level"),
    ({"sclk_star": "3"}, "pp_dpm_sclk"),        # nivel fora do contrato; 0/1 sao repouso permitido
    ({"sclk_star": "S", "perf": "auto"}, "pp_dpm_sclk"),  # S so vale com manual
])
def test_gate_termico_recusa_fora_do_regime(tmp_path, kw, frag):
    r = run_gate(fake_sys(tmp_path, **kw))
    assert r.returncode == 1, r.stdout + r.stderr
    assert frag in r.stderr
    assert "aplicar no HOST" in r.stderr, "o erro tem que dizer onde se aplica"


@needs_bash
@pytest.mark.parametrize("sclk_star", ["S", "2"])
def test_gate_termico_aceita_sclk_de_repouso_com_perf_manual(tmp_path, sclk_star):
    """Decisao de 21/11: a RDNA3 em repouso marca `S` mesmo com o nivel forcado (t2119).

    O gate aceita `S` **somente** com `perf=manual` — o nivel forcado continua no contrato;
    o que nao se pode e confundir repouso com regime fora do contrato.
    """
    r = run_gate(fake_sys(tmp_path, sclk_star=sclk_star, perf="manual"))
    assert r.returncode == 0, r.stdout + r.stderr
    assert "OK (cap 238 W, manual, sclk nivel 2)" in r.stdout
    assert f"sclk={sclk_star}" in r.stdout


@needs_bash
def test_gate_termico_recusa_uuid_ou_placa_errada(tmp_path):
    r = run_gate(fake_sys(tmp_path, uid="deadbeefdeadbeef"))
    assert r.returncode == 2 and "unique_id" in r.stderr
    # cap 238 W numa MI50 nao e o regime da RX
    r = run_gate(fake_sys(tmp_path, devid="0x66a1"))
    assert r.returncode == 2 and "0x744c" in r.stderr


MI50_UUID = "8b84892172e620fc"


@needs_bash
def test_gate_termico_aceita_o_par_de_uuids_do_35b_env(tmp_path):
    """t2314: o `35b.env` exporta `ROCR_VISIBLE_DEVICES=RX,MI50` (o M-HIP usa as duas).

    O gate e da **RX**: ele escolhe na lista o UUID que mapeia para a 0x744c, em qualquer
    ordem, e continua recusando quando nenhum UUID da lista e a RX.
    """
    drm = fake_sys(tmp_path)                      # card2 = RX; card0/card1 = MI50
    r = run_gate(drm, ROCR_VISIBLE_DEVICES=f"GPU-{RX_UUID},GPU-{MI50_UUID}")
    assert r.returncode == 0, r.stderr
    assert f"uid={RX_UUID}" in r.stdout
    # ordem invertida (MI50 primeiro) tambem acha a RX
    r2 = run_gate(drm, ROCR_VISIBLE_DEVICES=f"GPU-{MI50_UUID},GPU-{RX_UUID}")
    assert r2.returncode == 0, r2.stderr
    assert f"uid={RX_UUID}" in r2.stdout
    # com `0x` e sem o prefixo `GPU-` (formato do `unique_id` do sysfs)
    r3 = run_gate(drm, ROCR_VISIBLE_DEVICES=f"0x{RX_UUID},0x{MI50_UUID}")
    assert r3.returncode == 0, r3.stderr
    # `U_RX_UUID` tem precedencia (e o caminho do wrapper do u-hip-35b)
    r4 = run_gate(drm, ROCR_VISIBLE_DEVICES=f"GPU-{MI50_UUID}", U_RX_UUID=f"GPU-{RX_UUID}")
    assert r4.returncode == 0 and f"uid={RX_UUID}" in r4.stdout, r4.stderr
    # lista so com MI50: recusa (a lista nao afrouxa o gate)
    r5 = run_gate(drm, ROCR_VISIBLE_DEVICES=f"GPU-{MI50_UUID},GPU-{MI50_UUID}")
    assert r5.returncode == 2 and "0x744c" in r5.stderr


@needs_bash
def test_exec_27b_falha_fechado_sem_placa_e_com_binario_trocado(tmp_path):
    """`exec-27b.sh` nunca deixa o fork escolher a GPU sozinho nem sobe binario fora do pin."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    server = bindir / "llama-server"
    server.write_text("#!/bin/sh\nexit 0\n")
    server.chmod(server.stat().st_mode | stat.S_IEXEC)
    model = tmp_path / "m.gguf"
    model.write_text("x")
    mmproj = tmp_path / "mm.gguf"
    mmproj.write_text("x")
    base = {**os.environ, "U_RX_BINDIR": str(bindir), "U_RX_MODEL": str(model),
            "U_RX_MMPROJ": str(mmproj), "U_RX_SHA256_POLICY": "fail"}

    # 1) sem ROCR_VISIBLE_DEVICES: recusa (o fork multi-arch pegaria a 1a GPU = uma MI50)
    env = {k: v for k, v in base.items() if k not in ("ROCR_VISIBLE_DEVICES",)}
    r = subprocess.run([BASH, str(RX_PKG / "exec-27b.sh")], env=env,
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 1 and "ROCR_VISIBLE_DEVICES" in r.stderr

    # 2) binario diferente do medido na t2112: recusa antes de tocar a GPU
    env = {**base, "ROCR_VISIBLE_DEVICES": f"GPU-{RX_UUID}",
           "U_RX_SERVER_SHA256": "0" * 64}
    r = subprocess.run([BASH, str(RX_PKG / "exec-27b.sh")], env=env,
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 1 and "sha256" in r.stderr

    # 3) a unit e o gate existem e o argv do contrato esta no wrapper
    unit = (RX_PKG / "u-rx-27b.service").read_text()
    assert "Requires=u-rx-thermal-regime.service" in unit
    assert "EnvironmentFile=/etc/u-rx/27b.env" in unit
    assert "ExecStart=/usr/local/lib/u-rx/exec-27b.sh" in unit
    lines = [ln.strip() for ln in unit.splitlines()]
    assert "Restart=on-failure" in lines
    assert "Restart=always" not in lines, "crash loop com GPU ativa satura o driver"
    script = (RX_PKG / "exec-27b.sh").read_text()
    for token in ("-c 131072 -np 2 --kv-unified", "-ctk q8_0 -ctv q4_0 -fa on",
                  "--spec-type draft-mtp --spec-draft-n-max 2",
                  "-b 2048 -ub 512 -ngl 99", "--metrics --jinja"):
        assert token in script, token
    assert "numactl --cpunodebind" in script
    env_file = (RX_PKG / "27b.env").read_text()
    assert "ROCR_VISIBLE_DEVICES=GPU-2d4056c3af2f7817" in env_file
    assert "/opt/fork-multiarch-t2112" in env_file
