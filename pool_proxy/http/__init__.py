"""Camada HTTP do pool-proxy (DESENHO §3): rotas, endpoints e middlewares.

`routes.py` (`RoutesMixin.build`) monta a tabela de rotas; `endpoints.py`
(`EndpointsMixin`) traz `/health`, `/v1/models`, `/stats`, `/metrics` e os middlewares
de autenticacao/metricas. `App` herda os dois (composicao por mixin, sem mudar
comportamento). O repasse (`_forward`) ainda vive em `app.py` (fatia F10).
"""
from .endpoints import EndpointsMixin
from .routes import RoutesMixin

__all__ = ["EndpointsMixin", "RoutesMixin"]
