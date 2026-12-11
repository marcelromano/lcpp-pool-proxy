"""F-815 — pedido SEM streaming espera a troca `hold: false` (setup_warmup) em vez de 503 seco.

Evidencia (09/12 ~19:20Z, qwen4-35b/S-Q4): chamadas sem streaming levavam
`503 gpu_window:setup_warmup` em <3 ms durante a troca; cliente sem retry falhava 100%.
Agora o pedido sem streaming espera ate' o teto `wait_stream_s` (o mesmo da espera
in-band) e so' com o teto estourado recebe o 503 + Retry-After. Streaming: inalterado.
"""
from __future__ import annotations

import asyncio
import time

from conftest import Fake
from test_t2877_wait_stream import AJUSTES, _StubScheduler, pedido


class _OnDemand:
    """Perfil `hold: false`: warmup enquanto `pronto` nao chega."""

    def __init__(self, sched, pronto_em: float, retry: int = 300) -> None:
        self.sched, self.pronto_em, self.retry = sched, pronto_em, retry
        self.chamadas = 0

    def pronto(self) -> bool:
        return time.monotonic() >= self.pronto_em

    def wait_s_for(self, product):
        return None

    def warmup_retry_after(self, product):
        self.chamadas += 1
        return None if self.pronto() else self.retry


def _sched(atraso_troca: float):
    s = _StubScheduler()
    od = _OnDemand(s, time.monotonic() + atraso_troca)
    s.on_demand = od
    s.serves_product = lambda produto: od.pronto()
    return s, od


async def test_sem_stream_espera_a_troca_e_recebe_200(env):
    p = await env([Fake("a")], [{}], **AJUSTES)
    sched, od = _sched(0.6)
    p.app.scheduler = sched
    t0 = time.monotonic()
    status, headers, _ = await asyncio.wait_for(pedido(p, stream=False), 15)
    assert status == 200
    assert time.monotonic() - t0 >= 0.5
    assert od.chamadas >= 2          # re-consulta (renova a demanda) durante a espera
    assert sched.submits == 1


async def test_sem_stream_teto_estourado_da_503_com_retry_after(env):
    p = await env([Fake("a")], [{}], **{**AJUSTES, "wait_stream_s": 0.5})
    sched, _ = _sched(3600)
    p.app.scheduler = sched
    t0 = time.monotonic()
    status, headers, _ = await asyncio.wait_for(pedido(p, stream=False), 15)
    dur = time.monotonic() - t0
    assert status == 503
    assert headers.get("Retry-After") == "300"
    assert headers.get("X-Pool-Reason") == "gpu_window:setup_warmup"
    assert 0.45 <= dur < 5
    assert sched.submits == 0


async def test_sem_stream_flag_desligada_mantem_503_imediato(env):
    p = await env([Fake("a")], [{}], **{**AJUSTES, "wait_stream_s": 0})
    sched, _ = _sched(3600)
    p.app.scheduler = sched
    t0 = time.monotonic()
    status, headers, _ = await asyncio.wait_for(pedido(p, stream=False), 15)
    assert status == 503 and headers.get("Retry-After") == "300"
    assert time.monotonic() - t0 < 0.4


async def test_stream_inalterado_503_imediato(env):
    p = await env([Fake("a")], [{}], **AJUSTES)
    sched, od = _sched(3600)
    p.app.scheduler = sched
    t0 = time.monotonic()
    status, headers, _ = await asyncio.wait_for(pedido(p, stream=True), 15)
    assert status == 503
    assert headers.get("X-Pool-Reason") == "gpu_window:setup_warmup"
    assert time.monotonic() - t0 < 0.4
    assert od.chamadas == 1
