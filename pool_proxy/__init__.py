"""Pool proxy v1: roteamento de /v1/chat/completions entre replicas llama-server.

A versao e' a do **release** (tag `vX.Y.Z` no repo publico), nao a do commit: a secao mais
recente do `CHANGELOG.md` e ela tem que bater (guarda: `tests/test_release_hygiene.py`).
"""

#: Versao do release (semver). Atualize junto com a secao do topo do `CHANGELOG.md`.
__version__ = "0.2.0"
