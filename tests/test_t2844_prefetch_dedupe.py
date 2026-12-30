"""t2844 — o prefetch do GGUF nao se repete dentro da MESMA troca.

Aceite da t2841 (journal do control-host, 07/12 15:39): numa unica troca `S-INK-35 -> S-MIX` o
pool chamou `engine-ctl unit prefetch backend-ae` **duas vezes** (15:39:52 e 15:39:54, 2,5 s
cada), as duas rc 1 pelo modelo morto do env. A causa e' o dedupe do `PoolParkOps`: ele
so' gravava o instante em caso de SUCESSO, entao `_start_prefetch` (fase 3, antes do
`deactivate`) falhava sem deixar registro e o `activate` repetia a leitura.

O que fica provado aqui (sem engine, sem GPU, sem ssh):

1. a TENTATIVA entra no dedupe — sucesso, falha (rc != 0) e excecao;
2. a segunda chamada devolve o resultado da primeira sem rodar o atuador de novo;
3. o `deactivate` NAO esquece o prefetch da fase 3 (o page cache nao esfria porque a
   engine parou; um backend que troca de produto faz stop+start na mesma troca);
4. o `activate` esquece no FIM da subida (proximo ciclo de vida reaquece).
"""
from __future__ import annotations

import pytest

from test_t2841_setup_fast import FakeActuator, FakeApp, _ops, _pool
from pool_proxy.units import PoolParkOps


class _AppSaude(FakeApp):
    """`FakeApp` que responde saude: depois do stop o backend precisa VOLTAR (activate)."""

    async def _check(self, st) -> None:
        self.pool.mark_ok(st)


def _prefetches(actuator) -> list[tuple]:
    return [e for e in actuator.events if e[0] == "prefetch"]


@pytest.mark.asyncio
async def test_prefetch_que_falha_nao_se_repete_no_activate():
    """O caso do aceite: rc 1 na fase 3 nao pode custar uma segunda leitura de 2,5 s."""
    pool = _pool("b1")
    actuator = FakeActuator(prefetch_ok=False)
    ops = _ops(pool, actuator)

    assert await ops.prefetch("b1") is False          # fase 3 da troca
    await ops.activate("b1")                          # rede de seguranca

    assert len(_prefetches(actuator)) == 1, actuator.events
    assert ("start", "b1") in actuator.events, actuator.events


@pytest.mark.asyncio
async def test_prefetch_que_explode_tambem_deduplica():
    actuator = FakeActuator(prefetch_exc=RuntimeError("ssh caiu"))
    ops = _ops(_pool("b1"), actuator)

    assert await ops.prefetch("b1") is False
    assert await ops.prefetch("b1") is False          # sem nova tentativa
    assert len(_prefetches(actuator)) == 1, actuator.events


@pytest.mark.asyncio
async def test_dedupe_devolve_o_resultado_da_primeira_tentativa():
    ok = FakeActuator(prefetch_ok=True)
    ops_ok = _ops(_pool("b1"), ok)
    assert await ops_ok.prefetch("b1") is True
    assert await ops_ok.prefetch("b1") is True
    assert len(_prefetches(ok)) == 1, ok.events

    ruim = FakeActuator(prefetch_ok=False)
    ops_ruim = _ops(_pool("b1"), ruim)
    assert await ops_ruim.prefetch("b1") is False
    assert await ops_ruim.prefetch("b1") is False
    assert len(_prefetches(ruim)) == 1, ruim.events


@pytest.mark.asyncio
async def test_deactivate_nao_esquece_o_prefetch_da_mesma_troca():
    """Backend que troca de produto: fase 3 prefaz, depois stop, depois start."""
    pool = _pool("b1")
    actuator = FakeActuator()
    ops = PoolParkOps(_AppSaude(pool), actuator=actuator)

    assert await ops.prefetch("b1") is True           # fase 3 (antes do stop)
    await ops.deactivate("b1")
    await ops.activate("b1")

    assert len(_prefetches(actuator)) == 1, actuator.events
    assert [e[0] for e in actuator.events] == ["prefetch", "stop", "is-active", "start"], \
        actuator.events


@pytest.mark.asyncio
async def test_activate_esquece_o_prefetch_no_fim_da_subida():
    """Engine nova no ar: o proximo ciclo de vida le de novo (nada de cache eterno)."""
    pool = _pool("b1")
    actuator = FakeActuator()
    ops = _ops(pool, actuator)

    await ops.activate("b1")
    assert ops._prefetched == {}, ops._prefetched
    await ops.activate("b1")
    assert len(_prefetches(actuator)) == 2, actuator.events


@pytest.mark.asyncio
async def test_dedupe_e_por_unit_dois_backends_na_mesma_unit_leem_uma_vez():
    """O custo e' a leitura do arquivo: quem manda e' a unit, nao o nome do backend."""
    pool = _pool("b1", "b2")
    actuator = FakeActuator(engines=("b1",))
    actuator.cfg.engines["b2"] = actuator.cfg.engines["b1"]     # mesma unit
    ops = _ops(pool, actuator)

    assert await ops.prefetch("b1") is True
    assert await ops.prefetch("b2") is True
    assert len(_prefetches(actuator)) == 1, actuator.events

    ops.forget_prefetch("b2")                                   # a unit, vista pelo b2
    assert ops._prefetched == {}, ops._prefetched
