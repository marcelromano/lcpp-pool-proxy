"""Camada HTTP do pool-proxy (DESENHO §3): rotas, endpoints e o repasse ao engine.

`routes.py` (`RoutesMixin.build`) monta a tabela de rotas; `endpoints.py`
(`EndpointsMixin`) traz `/health`, `/v1/models`, `/stats`, `/metrics` e os middlewares
de autenticacao/metricas; `drain.py`/`setup.py` trazem os endpoints de manutencao e de
troca de setup. `App` herda todos (composicao por mixin, sem mudar comportamento).

`proxy.py` (`ProxyMixin`, onda 3/S11) e' o repasse ao engine — o que era `app._forward`,
com SSE, `X-Pool-*` e `cache_n`; e' o unico lugar que escreve a resposta do pool. Os
**erros** do repasse (`UpstreamDown`/`KvCapacity`) moram em `pool_proxy/engine.py` porque
`routing/` tambem os trata e nao pode importar `http/` (regra do N3).
"""
from .endpoints import EndpointsMixin
from .proxy import ProxyMixin
from .routes import RoutesMixin

__all__ = ["EndpointsMixin", "ProxyMixin", "RoutesMixin"]
