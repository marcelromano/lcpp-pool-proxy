"""t2196/FN8b — o caminho pelo pool do Flash-Next 34x o S-MIX: dois defeitos do proxy.

Contexto medido (t2195 §2 + evidência da janela w6b, journal das duas pontas):

* 4 sessões agênticas, engine com `--parallel 2`: o scheduler dá o lease e o pedido ainda espera
  o *permit* do backend (`np`) em `Pool.acquire`. Esse segundo espera tinha teto próprio
  (`queue_timeout_s` = 120 s), independente do prazo que o pedido já tinha na fila global
  (`interactive_timeout_s` = 240 s). Resultado: um turno morreu com 503 a 0,5 s dos slots
  liberarem (`duration_ms=153394`; 33 s de preparo + 120 s de board) e a sessão inteira caiu
  (os 2 turnos seguintes morreram no prazo de 240 s). É o "503 em cima da hora".
* o proxy fixava `id_slot` + `cache_prompt: true` em TODO pedido. O engine do Flash-Next escolhe
  slot por similaridade de prefixo quando ninguém fixa (`selected slot by LCP similarity,
  f_sim_best = 0,990`, log do bench direto): hit de prefixo 66,5 %. Fixando
  (`selected slot by id`) o mesmo bench deu 46,5 %, porque o slot reservado pelo proxy força
  restore/despejo do estado de outra sessão no cache de RAM.

Os dois consertos são opt-in por backend (`slot_pick: engine`, `permit_wait: deadline`) — o
default é o comportamento histórico, byte a byte, para os backends do S-MIX (que dependem do slot
reservado para slot-ops/cofre v4). Este módulo prova:

1. `slot_payload()`: com `slot_pick: engine` e sem prova de prefixo o corpo NÃO leva `id_slot` e
   preserva `cache_prompt: false` do cliente; com prova de prefixo (`reuse_tokens > 0`) o slot é
   fixado; no default (`proxy`) o comportamento é o de antes, para qualquer reuse.
2. `Pool.acquire(timeout_s=...)`: o teto vem do chamador; sem ele, `queue_timeout_s`.
3. `AdmissionLease.remaining()` e o helper do App: `permit_wait: deadline` passa o prazo restante,
   `legacy` passa `None` (nada muda para o S-MIX).
4. config: o parser aceita `slot_pick`/`permit_wait` e recusa valor inválido ou `engine` em
   backend router; o backend `rx-flashnext` do config vivo e do espelho S-FN declara os dois
   (e os backends do S-MIX NÃO declaram: seguem no default).
"""
from __future__ import annotations

import asyncio
import time

import pytest

from pool_proxy.app import App, slot_payload
from pool_proxy import config as cfgmod
from pool_proxy.config import validate as cfgvalidate
from pool_proxy.routing import Pool, QueueTimeout
from pool_proxy.scheduler import AdmissionLease

CONFIG = "deploy/config-r1-candidate.yaml"
SETUP_SFN = "deploy/setups/s-fn.yaml"


# ------------------------------------------------------------------ 1. slot_payload
def test_slot_payload_engine_cold_has_no_id_slot_and_keeps_cache_prompt():
    body = {"messages": [{"role": "user", "content": "oi"}], "cache_prompt": False, "n_predict": 48}
    out = slot_payload(body, slot=1, reuse_tokens=0, slot_pick="engine")
    assert "id_slot" not in out
    assert out["cache_prompt"] is False           # turno frio do cliente continua frio
    assert out["n_predict"] == 48 and out["messages"] == body["messages"]


def test_slot_payload_engine_warm_pins_the_proven_slot():
    body = {"messages": [{"role": "user", "content": "oi"}], "cache_prompt": True}
    out = slot_payload(body, slot=1, reuse_tokens=11611, slot_pick="engine")
    assert out["id_slot"] == 1
    assert out["cache_prompt"] is True


def test_slot_payload_engine_respects_client_id_slot():
    body = {"messages": [], "id_slot": 0}
    out = slot_payload(body, slot=3, reuse_tokens=0, slot_pick="engine")
    assert out["id_slot"] == 0                    # o cliente já escolheu: não sobrescreve


def test_slot_payload_default_proxy_is_unchanged():
    body = {"messages": [], "cache_prompt": False}
    for reuse in (0, 5000):
        out = slot_payload(body, slot=2, reuse_tokens=reuse)   # slot_pick default
        assert out["id_slot"] == 2
        assert out["cache_prompt"] is True


# ------------------------------------------------------------------ 2. acquire
class _S:
    queue_timeout_s = 120.0
    default_service_s = 10.0


class _Cfg:
    settings = _S()
    backends: list = []
    overflow = None


class _St:
    def __init__(self, np=1):
        class Cfg:
            name = "rx-flashnext"
            np = 1
            overflow = False
        self.cfg = Cfg()
        self.sem = asyncio.Semaphore(np)
        self.snapshot_done = None
        self.operation_blocked = False
        self.paused = False
        self.queued = 0
        self.inflight = 0
        self.low_inflight = 0
        self.idle_since = 0.0
        self.avg_s = 0.0


@pytest.mark.asyncio
async def test_acquire_uses_caller_deadline_instead_of_queue_timeout():
    pool = Pool.__new__(Pool)
    pool.s = _S()
    st = _St(np=1)
    await st.sem.acquire()                        # backend saturado: 1 permit tomado
    st.queued = 1
    t0 = time.monotonic()
    with pytest.raises(QueueTimeout):
        await pool.acquire(st, timeout_s=0.05)    # teto do chamador, não os 120 s
    elapsed = time.monotonic() - t0
    assert elapsed < 2.0, elapsed
    assert st.queued == 0


@pytest.mark.asyncio
async def test_acquire_without_timeout_arg_keeps_queue_timeout_s(monkeypatch):
    pool = Pool.__new__(Pool)
    pool.s = _S()
    pool.s.queue_timeout_s = 0.05                 # legacy: o teto é o do pool
    st = _St(np=1)
    await st.sem.acquire()
    st.queued = 1
    t0 = time.monotonic()
    with pytest.raises(QueueTimeout):
        await pool.acquire(st)
    assert time.monotonic() - t0 < 2.0


# ------------------------------------------------------------------ 3. lease deadline
class _Clock:
    def __init__(self, now):
        self.now_value = now

    def __call__(self):
        return self.now_value


class _Sched:
    def __init__(self, now):
        self.clock = _Clock(now)


def test_lease_remaining_and_app_permit_wait():
    lease = AdmissionLease(scheduler=_Sched(1000.0), request_id="r", session_id="s",
                           board="rx-flashnext", slot=0, product="main", model="m",
                           deadline=1240.0)
    assert lease.remaining() == pytest.approx(240.0)
    lease.scheduler.clock.now_value = 1239.0
    assert lease.remaining() == pytest.approx(1.0)
    lease.scheduler.clock.now_value = 1300.0
    assert lease.remaining() == 0.0               # vencido: 0, nunca negativo

    app = App.__new__(App)                        # só o helper: sem aiohttp/estado

    class St:
        class cfg:
            permit_wait = "deadline"
    assert app._permit_wait_s(St(), lease) == 0.0

    class StLegacy:
        class cfg:
            permit_wait = "legacy"
    assert app._permit_wait_s(StLegacy(), lease) is None
    # lease sem prazo (testes/fakes): não inventa teto
    assert app._permit_wait_s(St(), AdmissionLease(
        scheduler=_Sched(1.0), request_id="r", session_id="s", board="b", slot=0,
        product="p", model="m")) is None


# ------------------------------------------------------------------ 4. config
def _load(path):
    """Carrega um YAML do deploy pelo parser real (mesma porta dos testes do pool)."""
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    return cfgmod.load(str(root / path))


def test_live_config_declares_the_flags_only_for_rx_flashnext():
    cfg = _load(CONFIG)
    by = {b.name: b for b in cfg.backends}
    fn = by["rx-flashnext"]
    # t2216/t2232: pin from the first turn; engine mode cannot prove its slot.
    assert fn.slot_pick == "proxy" and fn.permit_wait == "deadline"
    for name in ("rx-27b", "amd-block-35b", "rtx3090-27b"):
        assert by[name].slot_pick == "proxy", name
        assert by[name].permit_wait == "legacy", name
    sfn = _load(SETUP_SFN)
    assert {b.name: b for b in sfn.backends}["rx-flashnext"].slot_pick == "proxy"


def test_config_rejects_unknown_values():
    v = cfgvalidate
    with pytest.raises(Exception):
        v._backend({"name": "x", "url": "http://127.0.0.1:9000", "slot_pick": "telepathy"})
    with pytest.raises(Exception):
        v._backend({"name": "x", "url": "http://127.0.0.1:9000", "permit_wait": "asap"})
    with pytest.raises(Exception):
        # router depende do slot reservado pelo proxy
        v._backend({"name": "x", "url": "http://127.0.0.1:9000", "router": True,
                    "slot_pick": "engine", "modes": {"m": ["a"]},
                    "model_engine_ids": {"a": "e"}, "model_engine_owners": {"a": "o"}})
