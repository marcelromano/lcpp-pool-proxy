"""t2942 (F-803) — a SOMBRA da politica por TRAFEGO convive com o dono atual.

O que esta suite prova, e por que cada caso existe:

1. **Config**: `policy: traffic` + `traffic.mode: shadow` **convive** com `on_demand` e
   `load_switch` ligados (era recusado como "dois donos" e obrigava a producao a desligar as
   trocas automaticas so' para observar); em `mode: active` a regra de dono unico continua.
2. **Nenhuma troca da sombra**: com o dono presente, o tick da sombra decide, publica e
   registra — e o setup do parque so' muda pelas maos do dono (`on_demand`), que e' quem
   dispara dreno/activate no parque falso.
3. **Concordancia** (`pool_traffic_shadow_agreement_total{origin,result}` e
   `/stats.scheduler.traffic.agreement`): a sombra e' avaliada contra a troca que o dono FEZ
   — `agree` (queria o mesmo), `disagree` (queria outro) e `no_decision` (estava cega).
4. **A decisao da sombra conta por BORDA**: o ciclo do scheduler e' 0,25 s; sem dedup o
   criterio da etapa 1 ("7 dias ou 200 decisoes") contaria ~345 mil ciclos por dia.
5. **Item 3 do brief**: o bloco de producao em sombra (`deploy/t2942-traffic-shadow.yaml` +
   `deploy/t2942-traffic-shadow.diff`) e' valido contra a config VIVA (perfis = setups que
   existem, `on_demand`/`load_switch` convivendo) e, desde a t2946/F-807, e' o que a viva
   DECLARA: `policy: traffic` + `units.traffic.mode: shadow`. O `.diff` passa a ser o registro
   da ativacao (cada `+` na linha que ele diz) e o rollback de 1 passo (a viva menos o bloco)
   fica provado no mesmo teste.

Tudo em CPU: nenhuma GPU, nenhuma rede, nenhum atuador real.
"""
from __future__ import annotations

import asyncio
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from pool_proxy import config as cfgmod
from pool_proxy.config import TrafficCfg, TrafficProfileCfg
from pool_proxy.scheduler import BoardHealthSample, GlobalScheduler, ThermalState
from pool_proxy.traffic import TrafficPolicy

from bench.fakes import FakeClock, FakeProbe
from test_t2160_setups import GGUF_27B, GGUF_35B_IQ4, Health, Park
from test_t2941_traffic_policy import (PERFIS_YAML, S_AG, S_MIX, S_Q4, _cfg, _modes, _raw,
                                       _so, Bancada, FakeSched)

ROOT = Path(__file__).resolve().parents[1]
LIVE = ROOT / "deploy" / "config-t2318-combined.yaml"
FRAGMENTO = ROOT / "deploy" / "t2942-traffic-shadow.yaml"
DIFF = ROOT / "deploy" / "t2942-traffic-shadow.diff"


def _owner(*, on_demand: bool = True, load_switch: bool = True, clock=None) -> FakeSched:
    """O scheduler falso com DONOS de verdade (a sombra nao e' mais a unica politica)."""
    sched = FakeSched(S_MIX)
    sched.on_demand = SimpleNamespace(enabled=True) if on_demand else None
    sched.load_switch = SimpleNamespace() if load_switch else None
    return sched


class SombraBancada:
    """Sombra + dono: a sombra roda o proprio tick, o dono troca (ou nao) por fora."""

    def __init__(self, setup: str = S_MIX, *, cfg: TrafficCfg | None = None,
                 on_demand: bool = True, load_switch: bool = True) -> None:
        self.clock = FakeClock()
        self.sched = _owner(on_demand=on_demand, load_switch=load_switch)
        self.sched.setup = setup
        self.pol = TrafficPolicy(cfg or _cfg(mode="shadow"), self.sched,
                                 clock=self.clock.now)
        self.sched.traffic = self.pol
        self.dono_trocas: list[tuple[str, str, str]] = []

    def pede(self, product: str, tokens: int = 1000, n: int = 1) -> None:
        for _ in range(n):
            self.pol.note_request(product, tokens)

    def tick(self) -> None:
        """O caminho do `_traffic_tick` em `mode: shadow`: decide e registra, nunca troca."""
        decisao = self.pol.decide()
        if decisao is not None:
            self.pol.note_shadow(*decisao)

    def dono_troca(self, alvo: str, origin: str = "on_demand") -> None:
        """A troca que o DONO executa (`switch_setup` do scheduler real)."""
        frm, self.sched.setup = self.sched.setup, alvo
        self.pol.note_switch(alvo, frm, origin=origin)
        self.dono_trocas.append((frm, alvo, origin))

    def corre(self, segundos: float, trafego=None, passo: float = 1.0) -> None:
        alvo = self.clock.now() + segundos
        while self.clock.now() < alvo:
            if trafego is not None:
                trafego(self, self.clock.now())
            self.tick()
            self.clock.t += passo


# ---------------------------------------------------------------------------
# 1. config: sombra convive, ativo continua dono unico
# ---------------------------------------------------------------------------


OD = {"enabled": True, "profiles": [
    {"enabled": True, "product": "qwen4", "setup": S_Q4, "back_setup": S_MIX}]}
LS = {"enabled": True, "mode": "shadow", "product": "27b", "setup": S_AG,
      "back_setup": S_MIX}


def _dois_donos(**traffic):
    return _raw(traffic={"profiles": PERFIS_YAML, **traffic}, policy="traffic",
                extra={"on_demand": OD, "load_switch": LS})


def test_config_sombra_convive_com_on_demand_e_load_switch():
    """O caso que a t2942 libera: a sombra NAO tem autoridade, logo nao ha' dois donos."""
    cfg = cfgmod.from_dict(_dois_donos(mode="shadow"))
    un = cfg.settings.units
    assert un.scheduler.policy == "traffic"
    assert un.traffic.mode == "shadow"
    # os donos de verdade continuam declarados e ligados
    assert un.on_demand.enabled is True and un.on_demand.profiles[0].enabled is True
    assert un.load_switch.enabled is True


@pytest.mark.parametrize("extra, trecho", [("on_demand", "on_demand"),
                                           ("load_switch", "load_switch")])
def test_config_ativo_continua_dono_unico(extra, trecho):
    """Em `mode: active` a troca e' uma so': os outros donos seguem recusados."""
    donos = {"on_demand": OD, "load_switch": LS}
    with pytest.raises(ValueError, match=trecho):
        cfgmod.from_dict(_raw(traffic={"profiles": PERFIS_YAML, "mode": "active"},
                              policy="traffic",
                              extra={extra: donos[extra]}))


def test_config_sombra_sem_dono_tambem_e_valida():
    """Sombra sozinha (ninguem troca) continua valida — a etapa 1 "de laboratorio"."""
    cfg = cfgmod.from_dict(_raw(traffic={"mode": "shadow", "profiles": PERFIS_YAML},
                                policy="traffic"))
    assert cfg.settings.units.traffic.mode == "shadow"


def test_owner_publicado_no_stats():
    """`/stats.scheduler.traffic.owner` diz quem manda no parque — sombra nao manda."""
    sombra = TrafficPolicy(_cfg(mode="shadow"), _owner(), clock=FakeClock().now)
    assert sombra.owner() == "on_demand+load_switch"
    assert sombra.snapshot()["owner"] == "on_demand+load_switch"
    so_load = TrafficPolicy(_cfg(mode="shadow"), _owner(on_demand=False),
                            clock=FakeClock().now)
    assert so_load.owner() == "load_switch"
    ninguem = TrafficPolicy(_cfg(mode="shadow"), FakeSched(S_MIX), clock=FakeClock().now)
    assert ninguem.owner() == "none(shadow)"
    dono = TrafficPolicy(_cfg(mode="active"), FakeSched(S_MIX), clock=FakeClock().now)
    assert dono.owner() == "traffic"


# ---------------------------------------------------------------------------
# 2. a sombra nao troca e registra o que FARIA (por borda)
# ---------------------------------------------------------------------------


def test_sombra_nao_troca_nada_mas_registra_o_que_faria():
    b = SombraBancada(S_MIX)
    b.corre(900, _so("qwen4"))
    assert b.dono_trocas == []                  # o dono nao trocou: ninguem trocou
    assert b.sched.setup == S_MIX
    snap = b.pol.snapshot()
    assert snap["shadow"] is True and snap["switches"] == 0
    assert snap["last_decision"]["setup"] == S_Q4
    assert snap["last_decision"]["outcome"] == "shadow"
    assert snap["shadow_decisions"] >= 1


def test_decisao_da_sombra_conta_por_borda_nao_por_ciclo():
    """345 mil ciclos/dia nao podem virar 345 mil "decisoes" (criterio da etapa 1)."""
    b = SombraBancada(S_MIX)
    b.corre(600, _so("qwen4"))
    snap = b.pol.snapshot()
    assert snap["shadow_decisions"] == 1, "a mesma decisao foi contada por ciclo"
    assert snap["shadow_holds"] > 100, "o tempo de sustentacao da decisao nao foi contado"
    # a mistura muda: e' uma decisao NOVA (nao um ciclo a mais da anterior)
    b.corre(600, _so("27b"))
    assert b.pol.snapshot()["shadow_decisions"] == 2


# ---------------------------------------------------------------------------
# 3. concordancia com a troca que o DONO fez
# ---------------------------------------------------------------------------


def test_concordancia_agree_quando_o_dono_faz_o_que_a_sombra_queria():
    b = SombraBancada(S_MIX)
    b.corre(300, _so("qwen4"))
    assert b.pol.snapshot()["last_decision"]["setup"] == S_Q4
    b.dono_troca(S_Q4, "on_demand")
    agr = b.pol.snapshot()["agreement"]
    assert (agr["agree"], agr["disagree"], agr["no_decision"]) == (1, 0, 0)
    assert agr["agree_ratio"] == 1.0
    assert agr["by_origin"] == {"on_demand": {"agree": 1}}
    assert agr["last"]["from"] == S_MIX and agr["last"]["to"] == S_Q4
    assert agr["last"]["would"] == S_Q4 and agr["last"]["origin"] == "on_demand"
    # a metrica que o operador ve no `/metrics`
    texto = b.sched.metrics.render({})
    assert ("pool_traffic_shadow_agreement_total"
            "{origin=\"on_demand\",result=\"agree\"} 1") in texto


def test_concordancia_disagree_quando_o_dono_faz_outra_coisa():
    b = SombraBancada(S_MIX)
    b.corre(300, _so("qwen4"))                  # a sombra quer S-Q4
    b.dono_troca(S_AG, "load_switch")           # o dono foi para o S-AG
    agr = b.pol.snapshot()["agreement"]
    assert (agr["agree"], agr["disagree"]) == (0, 1)
    assert agr["agree_ratio"] == 0.0
    assert agr["by_origin"] == {"load_switch": {"disagree": 1}}
    assert agr["last"]["would"] == S_Q4 and agr["last"]["to"] == S_AG
    assert agr["last"]["result"] == "disagree"


def test_concordancia_no_decision_quando_a_sombra_estava_cega():
    """Dono que troca antes de a janela ter evidencia: a sombra nao tinha opiniao."""
    b = SombraBancada(S_MIX)
    b.dono_troca(S_AG, "on_demand")
    agr = b.pol.snapshot()["agreement"]
    assert (agr["agree"], agr["disagree"], agr["no_decision"]) == (0, 0, 1)
    assert agr["agree_ratio"] is None           # sem opiniao, nao ha' razao a medir
    assert agr["last"]["would"] == "" and agr["last"]["result"] == "no_decision"


def test_concordancia_conta_por_origem_e_sobra_troca_de_outro_dono():
    """`/pool/setup` e janela gpu-run nao sao o dono automatico: entram como `other`."""
    b = SombraBancada(S_MIX)
    b.corre(300, _so("qwen4"))
    b.dono_troca(S_Q4, "")                      # /pool/setup pinado (origem vazia)
    b.corre(300, _so("27b"))                     # agora a sombra quer o S-AG
    assert b.pol.snapshot()["last_decision"]["setup"] == S_AG
    b.dono_troca(S_MIX, "on_demand")            # o dono volta para o S-MIX: discorda
    agr = b.pol.snapshot()["agreement"]
    assert agr["by_origin"]["other"] == {"agree": 1}
    assert agr["by_origin"]["on_demand"] == {"disagree": 1}
    assert agr["evaluated"] == 2


def test_apos_a_troca_do_dono_a_sombra_recomeca_a_medir():
    """A janela descrevia o setup que saiu: `_shadow_last` e amostras zeram juntos."""
    b = SombraBancada(S_MIX)
    b.corre(300, _so("qwen4"))
    b.dono_troca(S_Q4, "on_demand")
    b.tick()                                    # primeiro ciclo depois da troca
    snap = b.pol.snapshot()
    assert snap["last_decision"]["setup"] == S_Q4     # decisao antiga, ja' consumida
    assert snap["shadow_holds"] == 0
    assert snap["blocked_by"] == "amostrando"          # janela nova, sem evidencia
    assert snap["switches"] == 0 and b.sched.setup == S_Q4


# ---------------------------------------------------------------------------
# 4. GlobalScheduler: sombra + dono de verdade, no parque falso
# ---------------------------------------------------------------------------


OD_Q4 = {"enabled": True, "profiles": [
    {"enabled": True, "product": "qwen4", "setup": S_Q4, "back_setup": S_MIX}]}


def _sched(*, mode: str = "shadow", on_demand: dict | None = OD_Q4,
           load_switch: dict | None = None):
    traffic = {"mode": mode, "profiles": PERFIS_YAML,
               "window_s": 60.0, "sample_s": 1.0, "min_samples": 2,
               "settle_s": 0.0, "cooldown_s": 0.0, "min_dwell_s": 0.0,
               "live_grace_s": 0.0}
    extra: dict = {}
    if on_demand is not None:
        extra["on_demand"] = on_demand
    if load_switch is not None:
        extra["load_switch"] = load_switch
    raw = _raw(traffic=traffic, policy="traffic", extra=extra)
    for backend, gguf in (("backend-au", GGUF_27B), ("rx-27b", GGUF_27B),
                          ("backend-b", GGUF_35B_IQ4)):
        for b in raw["backends"]:
            if b["name"] == backend:
                b["handoff_model_path"] = gguf
                b["handoff_gguf_path"] = gguf
    raw["settings"]["units"]["actuator"] = {"enabled": True, "engines": {
        "backend-au": {"host": "engine-backend-at", "unit": "backend-ae"},
        "rx-27b": {"host": "engine-rx", "unit": "u-rx-27b"},
        "backend-b": {"host": "engine-rx", "unit": "backend-ch"},
    }}
    clock = FakeClock()
    park = Park(clock)
    park.ready["backend-b"] = True
    for nome in ("backend-cd", "backend-d"):
        park.ready[nome] = True
    cfg = cfgmod.from_dict(raw)
    sched = GlobalScheduler(
        cfg.settings.units, {b.name: b for b in cfg.backends}, ops=park, transport=park,
        clock=clock.now, sleep=clock.sleep, host_probe=FakeProbe(),
        health_collector=Health(), metrics=None,
    )
    from pool_proxy.obs.metrics import Metrics
    sched.metrics = Metrics()
    thermal = ThermalState(required=True, power_cap_w=238.0, sclk_mhz=2075,
                           sclk_level="2", perf_level="manual")
    for b in sched.boards.values():
        sched.update_board_health(b.backend, BoardHealthSample(
            http_ok=True, engine_on_gpu=True,
            thermal=thermal if b.thermal.required else None))
    return sched, park, clock


def _pct(ev) -> list:
    return [e for e in ev if e[0] in ("activate", "deactivate", "drain")]


async def _pump(sched, clock, *, product: str | None = None, ticks: int = 80,
                done=None) -> None:
    """O ciclo do worker: sombra, dono (se houver), despacho — com relogio de teste."""
    for _ in range(ticks):
        if done is not None and done():
            return
        if product:
            sched.traffic.note_request(product, 1064)
        await sched._traffic_tick()                  # sombra: decide e registra
        if sched.on_demand is not None:
            await sched._on_demand_tick()            # dono: troca de verdade
        await sched._dispatch_pending()
        clock.t += 1
        await asyncio.sleep(0)


async def test_sombra_convive_com_on_demand_e_so_o_dono_troca():
    """A sombra quer o `S-Q4` pelo trafego; quem troca e' o `on_demand` (mesmo alvo)."""
    task = None
    sched, park, clock = _sched()
    assert sched.traffic is not None and sched.on_demand is not None
    # a sombra nao silencia o dono: ${PUBLIC_VALUE_002}' dona de nada
    assert sched.traffic_owns is False
    # a janela da sombra tem de ter evidencia ANTES da troca do dono: e' isso que a etapa 1
    # do desenho mede (ela opinou? concordou?), nao um "no_decision" por chegar atrasada
    await _pump(sched, clock, product="qwen4", ticks=6)
    assert sched.traffic.snapshot()["last_decision"]["setup"] == S_Q4
    # pedido de qwen4: o `on_demand` retem o turno e o parque vai para o S-Q4
    task = asyncio.create_task(sched.submit("s1", "qwen4", 1000, 64))
    await asyncio.sleep(0)
    await _pump(sched, clock, product="qwen4", done=lambda: sched.setup == S_Q4)
    assert sched.setup == S_Q4
    assert any(e[0] == "activate" for e in _pct(park.events)), (
        "o dono nao subiu engine nenhuma")
    snap = sched.snapshot()["traffic"]
    assert snap["switches"] == 0, "a sombra executou troca (nao podia)"
    assert snap["owner"] == "on_demand"
    agr = snap["agreement"]
    assert agr["by_origin"]["on_demand"]["agree"] >= 1
    assert agr["agree_ratio"] == 1.0
    if task is not None and not task.done():
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def test_mesma_config_em_active_e_dono_e_executa_igual():
    """Contraste: a MESMA politica em `active` e' dona e troca (sem `on_demand` junto)."""
    sched, park, clock = _sched(mode="active", on_demand=None)
    assert sched.traffic_owns is True
    await _pump(sched, clock, product="qwen4", done=lambda: sched.setup == S_Q4)
    assert sched.setup == S_Q4
    assert sched.snapshot()["traffic"]["switches"] >= 1
    assert any(e[0] == "activate" for e in _pct(park.events))


def test_sombra_mantem_o_unit_router_vivo():
    """Sombra nao e' dona: o `unit_router` nao pode ser silenciado por ela (t2942)."""
    sched, _park, _clock = _sched()
    assert sched.traffic_owns is False
    ativo, _park2, _clock2 = _sched(mode="active", on_demand=None)
    assert ativo.traffic_owns is True


# ---------------------------------------------------------------------------
# 5. item 3: o bloco da producao em sombra (fragmento + diff), sem deploy
# ---------------------------------------------------------------------------


def _insercoes(diff: str) -> list[tuple[int, str]]:
    """``[(linha_no_novo, texto)]`` das linhas que o diff da ativacao ACRESCENTA.

    O diff e' de UMA direcao e so' insere (nao existe linha `-`): e' por isso que o rollback do
    §8 da `docs/politica-trafego.md` e' "apagar o bloco" — o preimage e' a viva menos estas
    linhas. A numeracao vem do lado NOVO do cabecalho (`@@ -967,6 +967,11 @@`), que e' onde a
    linha inserida vive hoje.
    """
    saida: list[tuple[int, str]] = []
    for bloco in diff.split("@@ ")[1:]:
        cabecalho, corpo = bloco.split(" @@", 1)
        novo = int(cabecalho.split(" ")[1].lstrip("+").split(",")[0])
        for linha in corpo.splitlines(True)[1:]:     # a 1a linha e' o resto do cabecalho
            if linha.startswith("+") and not linha.startswith("+++"):
                saida.append((novo, linha[1:]))
                novo += 1
            elif linha.startswith("-"):
                raise AssertionError(f"o diff da ativacao remove linhas: {linha!r}")
            elif linha.startswith(" "):
                novo += 1
    return saida


def test_config_viva_declara_traffic_em_sombra():
    """Item 3 ATIVADO: a viva (arquivo do deploy) declara `traffic` em `shadow`.

    A sombra nao tem autoridade nenhuma: F-870 deixa apenas o modular atuar, com
    `on_demand`/`load_switch` inertes. Se alguem apagar o bloco ou trocar o `mode` para `active` sem declarar, este
    teste (e o registro de entregas do `test_t2318_combined_config.py`) fica vermelho.
    """
    viva = yaml.safe_load(LIVE.read_text(encoding="utf-8"))["settings"]["units"]
    assert viva["scheduler"]["policy"] == "traffic"
    assert viva["traffic"]["mode"] == "shadow"
    assert viva["traffic"]["rest_setup"] == ""      # etapa 1 do §8: sem repouso
    assert viva["scheduler"]["modular"] == "active"
    assert viva["on_demand"]["enabled"] is False
    assert viva["load_switch"]["enabled"] is False
    # e a viva passa pela validacao REAL (nao e' so' YAML bem formado)
    un = cfgmod.load(str(LIVE)).settings.units
    assert (un.scheduler.policy, un.traffic.mode, un.scheduler.modular) == (
        "traffic", "shadow", "active")
    assert not un.on_demand.enabled and not un.load_switch.enabled


def test_os_perfis_da_sombra_apontam_para_setups_e_produtos_da_viva():
    """A matriz da sombra so' aponta para setup que existe e para produto que ele serve.

    E fixa o que o bloco promete (numero e linha da matriz): a igualdade
    fragmento x viva do teste seguinte impede o documento de mentir, mas NAO pega um retune
    silencioso nos dois arquivos — este teste pega.
    """
    un = cfgmod.load(str(LIVE)).settings.units
    t = un.traffic
    assert len(t.profiles) == 10
    for prof in t.profiles:
        assert prof.setup in un.modes, prof
        servidos = {p.product for p in un.modes[prof.setup].placements}
        assert set(prof.products) <= servidos, prof
    # os numeros medidos do §4 do desenho (janela, histerese, guardas do incidente de 29/11)
    assert (t.mode, t.rest_setup) == ("shadow", "")      # etapa 1: decide e nao troca
    assert (t.window_s, t.sample_s, t.min_samples) == (300, 5, 12)
    assert (t.share_min, t.active_min_share, t.solo_min_requests) == (0.9, 0.1, 1)
    assert (t.settle_s, t.min_dwell_s, t.max_hold_s) == (120, 300, 1800)
    assert (t.cooldown_s, t.live_grace_s) == (900, 600)
    assert (t.flap_max_swaps, t.flap_window_s, t.flap_cooldown_s) == (4, 3600, 1800)
    # a matriz declarada, linha a linha (perfil solo-maximo primeiro, compartilhado depois)
    assert [(p.setup, tuple(p.products)) for p in t.profiles] == [
        ("S-Q4", ("qwen4",)),
        ("S-AG", ("27b",)),
        ("S-MIX", ("35b",)),
        ("S-INK-AMD", ("inkling",)),
        ("S-INK-LONG", ("inkling-long",)),
        ("S-FN", ("flashnext",)),
        ("S-MIX", ("27b", "35b")),
        ("S-INK-35", ("inkling", "35b")),
        ("S-INK-LONG", ("inkling-long", "35b")),
        ("S-FN", ("27b", "flashnext")),
    ]
    # os pares SEM perfil (topologia do §2.3): `qwen4`+`35b` (Conflicts= na mesma GPU) e
    # `qwen4`+`inkling`. Sem perfil a sombra NAO troca: publica `conflict:...`.
    from pool_proxy.traffic import choose_profile
    assert choose_profile(un.traffic.profiles, {"qwen4", "35b"}) == (
        None, "conflict:35b+qwen4")


def test_o_fragmento_de_referencia_e_o_bloco_da_viva_folha_a_folha():
    """`deploy/t2942-traffic-shadow.yaml` e' a REFERENCIA do que a viva declara.

    Depois da ativacao o fragmento deixa de ser "a proposta" e passa a ser o documento do
    bloco em producao: se a viva ganhar/perder/retunar uma folha sem atualizar os dois, ele
    mente. A comparacao e' do YAML parseado (comentario nao conta; folha conta).
    """
    fragmento = yaml.safe_load(FRAGMENTO.read_text(encoding="utf-8"))
    viva = yaml.safe_load(LIVE.read_text(encoding="utf-8"))["settings"]["units"]
    assert viva["scheduler"]["policy"] == fragmento["scheduler"]["policy"] == "traffic"
    assert viva["traffic"] == fragmento["traffic"]


def test_o_diff_da_ativacao_e_exatamente_o_que_esta_na_viva():
    """As duas insercoes historicas continuam identicas e na mesma ordem no deploy.

    As linhas absolutas mudam quando outra entrega edita o YAML. Remover somente as duas
    insercoes ainda deve produzir config valida sem a politica de trafego.
    """
    viva = LIVE.read_text(encoding="utf-8")
    diff = DIFF.read_text(encoding="utf-8")
    assert diff.startswith("--- a/containers/pool-proxy/deploy/config-t2318-combined.yaml")
    insercoes = _insercoes(diff)
    assert len(insercoes) == 48, (      # 5 do `policy` + 43 do bloco `traffic`
        f"o diff da ativacao declara {len(insercoes)} linhas novas: revisar o arquivo")
    from itertools import groupby

    blocos = ["".join(texto for _, (_, texto) in grupo)
              for _, grupo in groupby(enumerate(insercoes), key=lambda item: item[1][0] - item[0])]
    assert [len(b.splitlines()) for b in blocos] == [5, 43]
    assert all(viva.count(bloco) == 1 for bloco in blocos)
    assert viva.index(blocos[0]) < viva.index(blocos[1])
    preimage = viva
    for bloco in blocos:
        preimage = preimage.replace(bloco, "", 1)
    antes = yaml.safe_load(preimage)["settings"]["units"]
    assert "traffic" not in antes
    assert antes["scheduler"].get("policy", "mode") == "mode"
    assert cfgmod.from_dict(yaml.safe_load(preimage)).settings.units.scheduler.policy == "mode"
