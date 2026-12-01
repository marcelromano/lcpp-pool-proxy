"""Contrato de erro das chamadas ao engine (primeira fatia do `engine.py` do RESTRUCTURE §2).


A onda 3 moveu o repasse para `http/proxy.py` (S11) e a admissao para `routing/` (S13) —


duas camadas que precisam dos **mesmos** tipos de erro, e a regra do N3 proibe


`routing/` importar `http/`. Os tipos ficam aqui, num modulo folha como `obs/`:


* `UpstreamDown` — o engine nao respondeu/utilizavel (conexao, timeout, 502/503 da faixa
  low); quem chama decide retry/spill/503.


* `KvCapacity` — 503 de admissao do backend (`kv_capacity_error`): carrega a resposta
  original para devolver ao cliente sem re-serializar.


O cliente HTTP unico (S19, onda 4) nasce neste modulo e herda estes tipos; ate' la' quem


abre socket continua sendo o `App` (`self.session`), como antes. Nada aqui importa o


pacote: e' folha, verificado por `tests/test_import_boundaries.py`.


"""


from __future__ import annotations


__all__ = ["KvCapacity", "UpstreamDown"]


class UpstreamDown(Exception):
    pass


class KvCapacity(Exception):
    """503 de admissao do backend (`kv_capacity_error`): carrega a resposta original para devolver ao cliente."""

    def __init__(self, resp):
        super().__init__("kv_capacity_error")
        self.resp = resp
