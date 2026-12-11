"""t2169 — ajustes pos-bench da t2168: S-MIX padrao, timeout interativo e placa mantida fora.

Tres propriedades, todas de CPU:

1. **config viva** (`deploy/config-r1-candidate.yaml`): `default_mode: S-MIX` (o setup que venceu
   o bench agentico da t2168) e `interactive_timeout_s: 240` (acima do maior TTFT que terminou
   com 200 no S-MIX N=8: p95 166,9 s / max 205,8 s; com 120 s dois turnos legitimos morriam em
   `timeout na fila`). Com o default declarado o modo sobrevive a restart e o `idle_return`
   **nao** derruba a 35B;
2. **troca de setup religa placement MANTIDO que esta fora do ar** (t2168: `S-35N -> S-AG`
   deixou a `u-rx-27b` parada pelo watchdog termico em `failed` e a troca so ativava placement
   novo — o `reset-failed` + `start` do `engine-ctl` nunca era alcancado);
3. **503 imediato de produto fora do setup** nao passa pela fila, entao nao muda com o
   `interactive_timeout_s` (o `Retry-After: 30` continua saindo na hora).
"""
from __future__ import annotations

import asyncio
import contextlib
import inspect
import os

import pytest

from pool_proxy import config as cfgmod
from pool_proxy.app import App
from pool_proxy.units import UnitRouter
from test_t2160_setups import make_sched

VIVO = os.path.join(os.path.dirname(__file__), "..", "deploy", "config-r1-candidate.yaml")


# ---------------------------------------------------------------------------
# 1. config viva: S-MIX padrao + timeout interativo
# ---------------------------------------------------------------------------
def test_config_viva_declara_s_mix_como_padrao():
    units = cfgmod.load(VIVO).settings.units
    assert units.default_mode == "S-MIX"
    assert units.default_mode in units.modes            # default que existe (senao o pool cai no 1o)
    assert units.scheduler.interactive_timeout_s == 240
    # o setup vencedor do bench continua sendo o mesmo conjunto de placements da t2168
    placements = {(p.product, p.backend, tuple(p.units)) for p in units.modes["S-MIX"].placements}
    assert placements == {
        ("27b", "rtx3090-27b", ("u-3090",)),
        ("35b", "amd-block-35b", ("u-rx", "u-mi50")),
    }


def test_sync_rotula_o_setup_de_pe_com_default_s_mix():
    """Com `default_mode: S-MIX` o sync nao pode rotular um parque S-AG como `M-sep` (t2169).

    O desempate da t2155 era "modo declarado"; trocando o default para S-MIX o empate
    `M-sep` x `S-AG` (mesmos dois placements) sobrou para o primeiro do YAML — o fallback
    fora do escopo do scheduler. O desempate agora e por `block`.
    """
    sched, park, cfg = make_sched()
    cfg.settings.units.default_mode = "S-MIX"
    router = _router(cfg, park)
    assert router.sync(running={"rtx3090-27b", "rx-27b"}) == "S-AG"
    assert router.sync(running={"rtx3090-27b", "amd-block-35b"}) == "S-MIX"
    assert router.sync(running={"rtx3090-35b", "rx-27b"}) == "S-35N"
    assert router.sync(running=set()) == "S-MIX"          # nada de pe: default declarado


def _router(cfg, park):
    return UnitRouter(cfg.settings.units, park, clock=park.clock.now)


def test_idle_return_com_default_declarado_nao_derruba_a_35b():
    """S-MIX e o default: parque ocioso NAO volta para outro setup (o pin deixa de ser preciso)."""
    sched, park, cfg = make_sched()
    cfg.settings.units.default_mode = "S-MIX"
    router = _router(cfg, park)
    router.mode = "S-MIX"
    router.pinned = False
    router._mode_since = router._last_use = park.clock.now() - 10_000
    assert router._idle_return(park.clock.now()) is None
    # ... e com outro default (S-AG), o mesmo parque ocioso e derrubado de volta: era o
    # comportamento antes da t2169, e o motivo do `pinned` manual.
    cfg.settings.units.default_mode = "S-AG"
    assert router._idle_return(park.clock.now()) == "S-AG"
    # pinned continua segurando o modo a mao mesmo fora do default
    router.pinned = True
    assert router._idle_return(park.clock.now()) is None


async def test_timeout_interativo_da_config_manda_na_fila():
    """O valor da config vira o `deadline` do pedido interativo (nao o default 120 do schema)."""
    sched, _park, _cfg = make_sched()
    sched.units_cfg.scheduler.interactive_timeout_s = 240
    # produto que o setup nao serve: o pedido fica na fila (o 503 imediato e do app, ver abaixo)
    task = asyncio.create_task(sched.submit("s-timeout", "35b", 24000, 32))
    await asyncio.sleep(0)
    queued = [q for q in sched.queue if q.session_id == "s-timeout"]
    assert len(queued) == 1
    assert queued[0].deadline - queued[0].enqueued_at == pytest.approx(240, abs=1e-6)
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task


def test_503_de_produto_fora_do_setup_nao_passa_pela_fila():
    """Contrato do app (t2160): o 503 imediato vem ANTES de entrar na fila.

    t2720: o `scheduler.submit` saiu de `_chat_scheduled` para `_dispatch_scheduled`
    (admissao por assento: o despacho virou uma funcao que pode rodar mais de uma vez). O
    contrato nao mudou — a recusa por produto fora do setup continua acontecendo em
    `_chat_scheduled`, **antes** de qualquer chamada ao despacho. O que muda e' o marcador
    da segunda metade da comparacao.
    """
    src = inspect.getsource(App._chat_scheduled)
    assert src.index("nao existe no setup ativo") < src.index("self._dispatch_scheduled(")
    # o despacho e' quem chama `submit` (e o timeout dele), nunca a recusa acima
    despacho = inspect.getsource(App._dispatch_scheduled)
    assert "self.scheduler.submit(" in despacho
    # e nao consulta o timeout interativo (nem o de lote) nesse caminho
    antes = src[:src.index("self._dispatch_scheduled(")]
    assert "interactive_timeout_s" not in antes and "batch_timeout_s" not in antes


# ---------------------------------------------------------------------------
# 2. placement mantido fora do ar: a troca de setup religa
# ---------------------------------------------------------------------------
async def test_switch_religa_placement_mantido_que_ficou_failed():
    """S-35N -> S-AG com a `u-rx-27b` parada pelo watchdog termico (caso real da t2168)."""
    sched, park, _cfg = make_sched()
    assert await sched.switch_setup("S-35N", "manual") is True
    # watchdog termico parou a engine da RX; a placa sai do roteamento mas o placement
    # (27b na RX) existe nos DOIS setups: e "mantido".
    park.ready["rx-27b"] = False
    sched.boards["rx-27b"].http_healthy = False
    park.events.clear()

    assert await sched.switch_setup("S-AG", "manual") is True
    assert sched.setup == "S-AG"
    assert ("activate", "rx-27b") in park.events          # antes da t2169: nunca era chamado
    assert ("deactivate", "rtx3090-35b") in park.events   # a placa que sai continua sendo parada
    assert ("activate", "rtx3090-27b") in park.events     # e a que entra, ativada
    assert park.ready["rx-27b"] is True                   # o atuador subiu (reset-failed + start)


async def test_switch_nao_reativa_placement_mantido_de_pe():
    """Placa mantida e saudavel nao paga stop/start (a troca segue barata: t2168 = 18,9 s)."""
    sched, park, _cfg = make_sched()
    assert await sched.switch_setup("S-35N", "manual") is True
    park.events.clear()
    assert await sched.switch_setup("S-AG", "manual") is True
    assert ("activate", "rx-27b") not in park.events
    assert ("deactivate", "rx-27b") not in park.events


async def test_falha_ao_religar_mantido_nao_derruba_a_troca():
    """Placa mantida que nao sobe (termica/ssh) deixa o setup entrar com ela ABSENT."""
    sched, park, _cfg = make_sched()
    assert await sched.switch_setup("S-35N", "manual") is True
    park.ready["rx-27b"] = False
    sched.boards["rx-27b"].http_healthy = False

    async def boom(backend, model=""):
        if backend == "rx-27b":
            park.events.append(("activate_fail", backend))
            raise RuntimeError("engine nao subiu (termica)")
        await orig(backend, model)

    orig = park.activate
    park.activate = boom
    try:
        assert await sched.switch_setup("S-AG", "manual") is True
    finally:
        park.activate = orig
    assert sched.setup == "S-AG"
    assert sched.switching is None
    assert ("activate_fail", "rx-27b") in park.events
    # a outra placa do setup entrou normalmente
    assert ("activate", "rtx3090-27b") in park.events
