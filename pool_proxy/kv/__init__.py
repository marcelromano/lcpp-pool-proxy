"""Camada de KV do pool-proxy (RESTRUCTURE §2/§4 onda 3).


Dono do que o pool faz com o KV **residente** nos slots. Hoje mora aqui um modulo:


* `dirty.py` — `slot_dirty`: save adiado antes de sobrescrever/descarregar (`_flush_dirty`),
  espera do writer/lote (`_wait_writer`, `_wait_free_slot`), fence de KV sujo com saida
  provada por epoch da engine (`_engine_epoch`, `_release_lost_dirty`) e a backpressure do
  backend fora do roteamento so' por KV sujo (`_route_dirty_backpressure`).


As proximas fatias do plano trazem para ca' `sessions.py`, `handoff.py`, `swap35.py` e


`tiers/` (S18, S19 e o plugin do D2, F-298). Regra da camada: so' o `kv/` escreve snapshot


(depois do S18), e `kv/` nao importa `http/` nem `app` — testavel sem servidor, com o


relogio injetado (`pool_proxy.clock`).


"""


from __future__ import annotations


from .dirty import DirtyMixin, DirtySnapshotUnavailable


__all__ = ["DirtyMixin", "DirtySnapshotUnavailable"]
