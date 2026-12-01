"""Roteamento do pool-proxy (RESTRUCTURE §2/§4 S2) — a camada que **decide**.

Duas coisas moram aqui e so' elas:

* `request_info.py` — `RequestInfo`: o pedido ja' medido (tokens estimados, cadeia de
  hashes de prefixo, `model`), sem HTTP e sem placa;
* `pool.py` — `BackendState`, `QueueTimeout`, `Pool`, `mark_dirty`/`forget_dirty`: estado
  das placas, afinidade, elegibilidade, custo, fila (`acquire`/`release`) e a histerese
  de saude;
* `probe.py` — `ServerSlotProbe`/`Affinity`/`ProbeResult`/`usable_prefix`: a sonda de
  `/slots` (o que a engine de fato tem no KV).

Regra da camada (verificada por `tests/test_import_boundaries.py`): recebe dados e config,
devolve decisao. Nao importa `pool_proxy.app` nem `pool_proxy.http` — e' testavel sem
servidor, com relogio injetado.

Este `__init__` reexporta a API publica que **era** do modulo historico
`pool_proxy.router`: os chamadores passaram a importar daqui no S4 (quando o shim de alias
saiu), e a API — `RequestInfo`, `BackendState`, `Pool`, `QueueTimeout`, `mark_dirty`,
`forget_dirty` — e' a mesma, nos mesmos objetos.

A onda 3 (S13-S15) trouxe mais tres donos, que **nao** sao reexportados daqui (cada um
importa o que precisa, sem engordar a API do pacote):

* `admission.py` (`AdmissionMixin`) — rota -> gate -> acquire -> forward -> retry/spill;
* `lowband.py` (`LowBandMixin`) — a faixa de baixa prioridade;
* `handoff_chain.py` (`HandoffChain`) — a ordem `contention -> cold -> swap35`.
"""
from .pool import BackendState, Pool, QueueTimeout, forget_dirty, mark_dirty
from .probe import Affinity, ProbeResult, ServerSlotProbe, usable_prefix
from .request_info import RequestInfo

__all__ = [
    "Affinity",
    "BackendState",
    "Pool",
    "ProbeResult",
    "QueueTimeout",
    "RequestInfo",
    "ServerSlotProbe",
    "forget_dirty",
    "mark_dirty",
    "usable_prefix",
]
