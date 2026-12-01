"""Fakes compartilhados da bancada (RESTRUCTURE §4 S3).

Antes daqui, cada arquivo de teste carregava a sua copia do mesmo duplo: `FakeClock` em
dois lugares (e importado por outros seis), `FakeProbe` em dois, e **quatro** copias de
`_V4Engine` — a engine falsa com o contrato de estado v4 que so' diferia no
identificador de contrato. Quatro copias de um fake significam quatro lugares para
esquecer quando o contrato muda.

Um dono por duplo:

* `FakeClock`   — relogio que anda sozinho (`VirtualClock` com o nome historico e o
  instante inicial dos testes de scheduler, 100.0);
* `FakeProbe`   — `HostSample` fixo (mem/load/ncpu), o `host_probe` que o scheduler espera;
* `V4Engine`    — `FakeEngine` + `/capability` (`op_id-terminal-v1`) + `state_contract` v4;
* `v4_contract` — o dicionario de contrato v4 (um lugar para o `contract`/`state_version`);
* `FakePark`    — o parque inteiro em memoria (`ParkOps` + `StateTransport`), capacidade
  declarada no construtor (era quatro copias em `tests/`).

Importado so' por `tests/` (a regra do runtime e' verificada em
`tests/test_import_boundaries.py`).
"""
from __future__ import annotations

import asyncio

from aiohttp import web

from pool_proxy.units import EndpointFacts, HostSample

from .clock import VirtualClock
from .engine import FakeEngine

#: Contrato v4 de referencia (familia + layout de KV + versoes). Cada teste pode passar o
#: seu `contract` (o identificador do parque) sem reescrever o resto do dicionario.
V4_CONTRACT = "mainline-v1.0.0+fork-cd18e6ef5"


def v4_contract(contract: str = V4_CONTRACT) -> dict:
    """Dicionario de `state_contract` que o pool negocia com a engine (fork v1 + rotacao)."""
    return {
        "contract": contract,
        "family": "mainline-v1.0.0+fork",
        "kv_layout": "upstream-v1.0.0-rotation",
        "state_version": 4,
        "read_versions": [4],
        "write_versions": [4],
    }


class FakeClock(VirtualClock):
    """Relogio de teste que anda sozinho: `sleep(s)` soma `s` e devolve o controle.

    Mesmo contrato de `pool_proxy.clock.Clock` (`now`/`sleep`) e o `start=100.0` que os
    testes de scheduler usavam — `now` bem longe de 0 para que "nunca aconteceu" (`0.0`)
    seja distinguivel de "aconteceu no inicio".
    """

    def __init__(self, start: float = 100.0) -> None:
        super().__init__(start=start, auto_advance=True)

    #: O `FakeClock` historico expunha `t` e varios testes leem/escrevem nele
    #: (`clock.t += 30`). Mantem-se o nome como visao do instante logico.
    @property
    def t(self) -> float:
        return self.now()

    @t.setter
    def t(self, value: float) -> None:
        self._now = float(value)


class FakeProbe:
    """`host_probe` de teste: devolve sempre o mesmo `HostSample`."""

    def __init__(self, mem: float = 16384.0, load1: float = 0.5, ncpu: int = 8) -> None:
        self.mem, self.load1, self.ncpu = (mem, load1, ncpu)

    def sample(self) -> HostSample:
        return HostSample(mem_available_mib=self.mem, load1=self.load1, ncpu=self.ncpu)


class V4Engine(FakeEngine):
    """`FakeEngine` com o contrato de estado v4 publicado em `/capability`.

    `contract` (kwarg) troca so' o identificador do contrato; o resto do dicionario v4 e'
    o mesmo (ver `v4_contract`). O pool negocia por esse bloco: `op_id-terminal-v1`,
    `next_seq` e `state_contract`.
    """

    contract = V4_CONTRACT

    def __init__(self, *args, contract: str | None = None, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.contract = contract or type(self).contract

    async def capability(self, request):
        return web.json_response({
            "capability": "op_id-terminal-v1",
            "engine_epoch": self.engine_epoch,
            "engine_id": self.engine_id,
            "owner": "pool-proxy",
            "next_seq": self.last_acked + 1,
            "state_contract": v4_contract(self.contract),
        })


class FakePark:
    """Duplo de `ParkOps` com o parque inteiro em memoria (um dono, t2497/sug. 5).

    Antes desta classe havia **quatro** copias (`test_t2098_units`, `test_t2119_u_rx`,
    `test_t2136_setups`, `test_t2191_sfn`) com semantica que ja' divergia: `active_product`
    devolvia o modelo numa e o produto na outra, `endpoint_facts` usava chaves diferentes e
    so' duas gravavam `("transfer", ...)` em `events`. O que diferia virou capacidade
    declarada — `backends`, `present_default`, `product_by_model`, `transfer_events` — e o
    que nao diferia (KV residente por `(backend, modelo)`, dreno com atraso, ativacao/
    desativacao, save/restore) fica num lugar so'.

    Guarda o KV "residente" por `(backend, modelo)`; `save_state` move residente -> handle,
    `deactivate` derruba o processo e `restore_state` devolve. `events` prova a ordem do
    protocolo (drain -> save -> deactivate -> activate -> restore).
    """

    #: universo de backends que o duplo conhece (todos nascem fora do ar, ver `running`).
    BACKENDS = ("rtx3090-27b", "rtx3090-35b", "rx-27b", "rx-35b", "rx-flashnext",
                "amd-block", "amd-block-27b", "amd-block-35b", "mi50-router", "rpc-3090",
                "rtx3090-inkling")

    def __init__(self, running=(), present=None, *, backends=None, present_default=True,
                 product_by_model=None, transfer_events=False):
        self.present = {u: True for u in ("u-3090", "u-rx", "u-mi50")}
        self.present.update(present or {})
        self.present_default = bool(present_default)
        self.ready = {b: b in running for b in (backends or self.BACKENDS)}
        self.product_by_model = product_by_model
        self.transfer_events = bool(transfer_events)
        self.model: dict[str, str] = {}
        self.resident: dict[tuple[str, str], int] = {}
        self.saved: dict[tuple[str, str], int] = {}
        self.events: list[tuple] = []
        self.facts: dict[tuple[str, str], EndpointFacts] = {}
        self.free: dict[str, int] = {}
        self.drain_delay: dict[str, float] = {}
        self.transfers: list[tuple] = []

    # -- ParkOps --
    def unit_available(self, unit):
        return self.present.get(unit, self.present_default)

    def backend_ready(self, backend):
        return self.ready.get(backend, False)

    def running_backends(self):
        return {b for b, ok in self.ready.items() if ok}

    def active_product(self, unit, candidates):        # dica opcional do adapter
        if unit != "u-mi50":
            return None
        model = self.model.get("mi50-router")
        if self.product_by_model is not None:
            return self.product_by_model.get(model)
        return model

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
        if self.transfer_events:
            self.events.append(("transfer", source, target, model, tokens))
        return True
