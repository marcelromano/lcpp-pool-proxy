"""t2835/F-687 — sessao virtual com vitima ocupada vira **espera limitada**, nao 503.

Contexto (importante para quem ler depois): a premissa do brief veio da t2827 §3.3 (198
recusas `victim_busy` em 7 dias, 503 em ~4 ms). Antes de implementar, a sonda no
`request-log`/journal do control-host mostrou que **quase nenhuma** daquelas recusas era uma
vitima em voo (1 de 198 tinha turno concorrente) — a maioria era posse que o cofre
desconhecia. Isso e' exatamente o que a **t2589** (ja' no `origin/master`) resolveu: o
`_victim_rank` devolve `None` para vitima em voo/imovel e a admissao escolhe outra ou
deixa o pedido na fila com `blocked_reason` (`inflight`/`immovable`), em vez de recusar.
`absent` (posse desconhecida) passou a ser candidato, com o `BoardState` como autoridade.

Sobra um caminho: a **corrida** entre escolher a vitima e despeja-la (`_park_slot_for`
reavalia `_virt_busy_sessions`/`is_evictable` e recusa `victim_busy`). Este arquivo cobre
esse caminho e o que este diff acrescenta:

1. a corrida deixa de ser 503 imediato: o pedido volta para a fila e e' atendido quando a
   vitima libera o turno, sem despejar sessao em voo;
2. o teto (`victim_wait_s`) e' respeitado: estourou, vira 503 com `Retry-After` e
   `X-Pool-Reason: virtual_slots:victim_busy` (mesmo rotulo de antes);
3. cliente que desconecta sai da fila (nenhum pedido orfao esperando);
4. `host_cap` continua imediato (teto de bytes nao muda em segundos);
5. `victim_wait_s: 0` restaura o 503 imediato de antes (rollback de deploy);
6. a base atual (t2589) ja' faz a vitima **em voo** esperar na fila — pino de regressao do
   comportamento que torna a espera `victim_busy` uma rede de seguranca e nao a correcao
   principal;
7. config: defaults e validacao dos dois campos novos.
"""
from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

import aiohttp
import pytest

sys.path.insert(0, os.path.dirname(__file__))

from test_t2299_virtual_slots import (  # noqa: E402  (bancada da t2299 reaproveitada)
    _metrics,
    _prompt,
    _start,
)

from pool_proxy import config as cfgmod  # noqa: E402
from pool_proxy.scheduler import BackpressureReject  # noqa: E402

VIRTUAL = {"enabled": True, "restore_mbps": 27.0}
BOARD = "amd-block-35b"


# ---------------------------------------------------------------------------
# bancada
# ---------------------------------------------------------------------------

def _spin():
    """Cede o loop (sem relogio de parede: um sleep real penduraria a bancada)."""
    return asyncio.sleep(0)


async def _until(pred, *, ticks: int = 4000, what: str = "condicao") -> None:
    for _ in range(ticks):
        if pred():
            return
        await _spin()
    raise AssertionError(f"tempo esgotado esperando {what}")


async def _chat_pool(client, url: str, tag: str, tokens: int, max_tokens: int = 8):
    payload = {"model": "35b", "messages": _prompt(tag, tokens),
               "max_tokens": max_tokens, "cache_prompt": True}
    async with client.post(url + "/v1/chat/completions", json=payload) as resp:
        return resp.status, await resp.text()


class _Waiter:
    """Pedido HTTP em voo: status/corpo/headers capturados sem bloquear o teste."""

    def __init__(self, client, url: str, tag: str, tokens: int, max_tokens: int = 8):
        self.task = asyncio.create_task(self._run(client, url, tag, tokens, max_tokens))
        self.status = None
        self.headers: dict = {}
        self.body = ""

    async def _run(self, client, url, tag, tokens, max_tokens):
        payload = {"model": "35b", "messages": _prompt(tag, tokens),
                   "max_tokens": max_tokens, "cache_prompt": True}
        async with client.post(url + "/v1/chat/completions", json=payload) as resp:
            self.status = resp.status
            self.headers = dict(resp.headers)
            self.body = await resp.text()
        return self.status, self.body

    def done(self) -> bool:
        return self.task.done()


async def _serve_victim(client, url: str, tokens: int, tag: str = "s0") -> str:
    """Turno real da vitima (np=1, slot 0): ela fica residente com KV de verdade."""
    status, body = await _chat_pool(client, url, tag, tokens)
    assert status == 200, body
    return tag


class _VictimRace:
    """Simula a **corrida** escolher-vitima -> despejar (o unico `victim_busy` de hoje).

    A nota da vitima continua valida (`_victim_rank` responde com custo), mas no instante
    em que a admissao vai despejar a sessao ja' esta em voo — e' o que
    `_park_slot_for` ve' quando o turno da vitima comeca entre as duas leituras.
    Com `once=True` a corrida acontece so' na primeira tentativa (para o teste em que a
    vitima libera depois); com `once=False` a vitima esta sempre em voo (teto/desconexao).
    """

    def __init__(self, app, *, once: bool, retry_s: float = 1.0):
        self.app = app
        self.sched = app.scheduler
        self.once = once
        self.retry_s = retry_s
        self.armed = True
        self.fired = 0
        self._orig = self.sched._victim_rank

    def install(self) -> None:
        sched, board = self.sched, self.sched.boards[BOARD]
        orig = self._orig

        def holder(b):
            rank = orig(b)
            if rank is None or b is not board:
                return rank

            def wrapped(slot):
                nota = rank(slot)
                if nota is not None and self.armed:
                    sid = board.slot_sessions.get(slot)
                    if sid is not None:
                        self.armed = not self.once
                        self.fired += 1
                        sched._inflight_sessions[sid] = 1     # a vitima entrou em voo
                return nota

            return wrapped

        self.sched._victim_rank = holder

    def restore(self) -> None:
        self.sched._victim_rank = self._orig

    def release_victim(self) -> None:
        """A vitima termina o turno."""
        board = self.sched.boards[BOARD]
        for slot, sid in list(board.slot_sessions.items()):
            self.sched._inflight_sessions.pop(sid, None)
        self.sched._notify_waiters()


@pytest.fixture
def race():
    installed: list[_VictimRace] = []

    def make(app, *, once: bool) -> _VictimRace:
        r = _VictimRace(app, once=once)
        r.install()
        installed.append(r)
        return r

    yield make
    for r in installed:
        r.restore()


def _waiting(sched):
    return [q for q in sched.queue if q.victim_wait_until]


# ---------------------------------------------------------------------------
# 1. a corrida vira espera atendida
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_vitima_ocupada_espera_e_e_atendida(tmp_path, race):
    """A corrida nao vira 503: o pedido espera o turno da vitima e entra em 200."""
    app, runner, url, engine, clock, tokens = await _start(
        tmp_path, np=1, virtual={**VIRTUAL, "victim_wait_s": 60.0,
                                 "victim_wait_retry_s": 1.0})
    try:
        sched = app.scheduler
        async with aiohttp.ClientSession() as client:
            await _serve_victim(client, url, tokens)
            r = race(app, once=True)
            pedido = _Waiter(client, url, "sx", tokens)
            await _until(lambda: bool(_waiting(sched)), what="o pedido entrar na espera")
            assert r.fired == 1, "a corrida tinha de ter disparado uma vez"
            assert not pedido.done(), "o pool respondeu antes de a vitima liberar"
            req = _waiting(sched)[0]
            assert req.blocked_reason.startswith("sessoes virtuais: victim_busy")
            assert req.victim_wait_until > clock.now()
            assert engine.saves == {}, "a sessao em voo nunca pode ser despejada"
            r.release_victim()
            clock.advance(2.0)                 # passa o `not_before` do retry
            status, body = await asyncio.wait_for(pedido.task, 10)
            assert status == 200, body
            assert engine.saves, "a vitima ociosa tinha de ir para o cofre"
            metrics = await _metrics(client, url)
            assert 'pool_scheduler_backpressure_total{action="victim_wait"}' in metrics
            assert 'action="victim_wait_timeout"' not in metrics
    finally:
        await runner.cleanup()
        await engine.stop()


# ---------------------------------------------------------------------------
# 2. teto respeitado
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_teto_da_espera_vira_503_com_retry_after(tmp_path, race):
    """Vitima sempre em voo: 503 no teto, com `Retry-After` e `X-Pool-Reason`."""
    app, runner, url, engine, clock, tokens = await _start(
        tmp_path, np=1, virtual={**VIRTUAL, "victim_wait_s": 10.0,
                                 "victim_wait_retry_s": 1.0})
    try:
        sched = app.scheduler
        async with aiohttp.ClientSession() as client:
            await _serve_victim(client, url, tokens)
            race(app, once=False)
            pedido = _Waiter(client, url, "sx", tokens)
            await _until(lambda: bool(_waiting(sched)), what="o pedido entrar na espera")
            assert not pedido.done()
            clock.advance(11.0)                # passa o teto de 10 s
            status, body = await asyncio.wait_for(pedido.task, 10)
            assert status == 503, body
            assert "victim_busy" in body
            assert pedido.headers.get("X-Pool-Reason") == "virtual_slots:victim_busy"
            assert float(pedido.headers.get("Retry-After")) == pytest.approx(10.0)
            assert engine.saves == {}
            metrics = await _metrics(client, url)
            assert 'pool_scheduler_backpressure_total{action="victim_wait"}' in metrics
            assert 'pool_scheduler_backpressure_total{action="victim_wait_timeout"}' in metrics
    finally:
        await runner.cleanup()
        await engine.stop()


# ---------------------------------------------------------------------------
# 3. cliente que desconecta
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_cliente_que_desconecta_sai_da_fila(tmp_path, race):
    """Cliente cancela durante a espera: nenhum pedido orfao fica na fila."""
    app, runner, url, engine, clock, tokens = await _start(
        tmp_path, np=1, virtual={**VIRTUAL, "victim_wait_s": 60.0,
                                 "victim_wait_retry_s": 1.0})
    try:
        sched = app.scheduler
        async with aiohttp.ClientSession() as client:
            await _serve_victim(client, url, tokens)
            race(app, once=False)
            pedido = _Waiter(client, url, "sx", tokens)
            await _until(lambda: bool(_waiting(sched)), what="o pedido entrar na espera")
            pedido.task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pedido.task
            await _until(lambda: not _waiting(sched), what="o pedido sair da fila")
            assert not sched.queue
            assert engine.saves == {}          # a placa continua intocada
    finally:
        await runner.cleanup()
        await engine.stop()


# ---------------------------------------------------------------------------
# 4. host_cap continua imediato
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_host_cap_continua_imediato(tmp_path):
    """Cofre no teto e' recusa de bytes: 503 na hora, sem gastar a espera."""
    app, runner, url, engine, clock, tokens = await _start(
        tmp_path, np=1, virtual={"enabled": True, "host_cap_bytes": 1024,
                                 "restore_mbps": 25.0,
                                 "victim_wait_s": 60.0, "victim_wait_retry_s": 1.0})
    try:
        sched = app.scheduler
        async with aiohttp.ClientSession() as client:
            await _serve_victim(client, url, tokens)   # snapshot grande, teto de 1 KiB
            t0 = clock.now()
            status, body = await _chat_pool(client, url, "sx", tokens)
            assert status == 503, body
            assert "host_cap" in body
        assert clock.now() == pytest.approx(t0), "host_cap nao pode esperar vitima"
        assert not sched.queue
    finally:
        await runner.cleanup()
        await engine.stop()


# ---------------------------------------------------------------------------
# 5. rollback: flag desligada = 503 imediato de antes
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_victim_wait_zero_volta_ao_503_imediato(tmp_path, race):
    """`victim_wait_s: 0` restaura o comportamento anterior (rollback de deploy)."""
    app, runner, url, engine, clock, tokens = await _start(
        tmp_path, np=1, virtual={**VIRTUAL, "victim_wait_s": 0.0})
    try:
        sched = app.scheduler
        async with aiohttp.ClientSession() as client:
            await _serve_victim(client, url, tokens)
            race(app, once=False)
            t0 = clock.now()
            pedido = _Waiter(client, url, "sx", tokens)
            status, body = await asyncio.wait_for(pedido.task, 10)
            assert status == 503, body
            assert pedido.headers.get("X-Pool-Reason") == "virtual_slots:victim_busy"
        assert clock.now() == pytest.approx(t0)
        assert not sched.queue
    finally:
        await runner.cleanup()
        await engine.stop()


# ---------------------------------------------------------------------------
# 6. pino da base: a vitima EM VOO ja' espera na fila (t2589)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_vitima_em_voo_ja_espera_na_fila_t2589(tmp_path):
    """Sem corrida, vitima em voo **nao** recusa: o pedido espera e entra em 200.

    E' o comportamento que a t2589 entregou e que a sonda da t2835 mediu nas 198 recusas
    de 03/12 (o `request-log` nao mostra turno concorrente: era posse desconhecida, nao
    "vitima ocupada"). Fica pinado aqui porque e' a premissa da espera `victim_busy`: se
    alguem voltar a escolher vitima em voo, este teste falha.
    """
    app, runner, url, engine, clock, tokens = await _start(
        tmp_path, np=1, virtual={**VIRTUAL, "victim_wait_s": 60.0,
                                 "victim_wait_retry_s": 1.0})
    try:
        sched = app.scheduler
        async with aiohttp.ClientSession() as client:
            await _serve_victim(client, url, tokens)
            board = sched.boards[BOARD]
            sched._inflight_sessions[board.slot_sessions[0]] = 1
            pedido = _Waiter(client, url, "sx", tokens)
            await _until(lambda: any(q.blocked_reason for q in sched.queue),
                         what="o pedido ficar na fila com motivo")
            assert not pedido.done()
            assert not _waiting(sched), "virar fila normal, nao espera victim_busy"
            assert "inflight" in sched.queue[0].blocked_reason
            sched._inflight_sessions.clear()
            sched._notify_waiters()
            status, body = await asyncio.wait_for(pedido.task, 10)
            assert status == 200, body
    finally:
        await runner.cleanup()
        await engine.stop()


# ---------------------------------------------------------------------------
# 7. config
# ---------------------------------------------------------------------------

def test_victim_wait_config_defaults_and_validation():
    cfg = cfgmod.from_dict({"backends": [{"name": "a", "url": "http://127.0.0.1:1"}],
                            "settings": {}})
    virt = cfg.settings.units.scheduler.virtual_slots
    assert virt.victim_wait_s == 30.0 and virt.victim_wait_retry_s == 2.0

    def _load(**over):
        return cfgmod.from_dict({
            "backends": [{"name": "a", "url": "http://127.0.0.1:1"}],
            "settings": {"units": {"scheduler": {"virtual_slots": over}}},
        }).settings.units.scheduler.virtual_slots

    off = _load(enabled=True, victim_wait_s=0, victim_wait_retry_s=0)
    assert off.victim_wait_s == 0 and off.victim_wait_retry_s == 0   # 0/0 = desligado
    for bad in ({"victim_wait_s": -1}, {"victim_wait_retry_s": -0.5},
                {"victim_wait_s": 4000},
                {"victim_wait_s": 30, "victim_wait_retry_s": 0}):
        with pytest.raises(ValueError):
            _load(**bad)


def test_victim_wait_reject_carrega_retry_after():
    """A recusa final mantem o rotulo `virtual_slots:victim_busy` e diz o que esperou."""
    cfg = cfgmod.from_dict({
        "backends": [{"name": "a", "url": "http://127.0.0.1:1"}],
        "settings": {"units": {"scheduler": {"virtual_slots": {
            "enabled": True, "victim_wait_s": 45.0}}}},
    })
    from pool_proxy.scheduler.queue import QueueMixin

    class _Stub(QueueMixin):
        def __init__(self, scheduler_cfg):
            self.cfg = scheduler_cfg

    rej = _Stub(cfg.settings.units.scheduler)._victim_wait_reject()
    assert isinstance(rej, BackpressureReject)
    assert rej.reason == "virtual_slots:victim_busy"
    assert rej.retry_after_s == pytest.approx(45.0)
    assert "45s" in str(rej)
