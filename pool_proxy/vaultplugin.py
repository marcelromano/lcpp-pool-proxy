"""Fabrica do **cofre frio** do plugin: indice duravel + `ColdVault` (F-274).

Metade portavel do plugin (nao usa `fcntl`, ao contrario do D2 em `kvtier_plugin`): por isso
e' um modulo proprio. `kvtier_api.build_cold` so' o importa quando `vault.index.enabled`/
`vault.index.history` ou `vault.cold.enabled` esta' ligado — com as flags desligadas o
scheduler recebe os nulos da interface e este arquivo nem entra em `sys.modules`.

So' pode ser importado por `pool_proxy.kvtier_api` (a fronteira e' verificada por
`tests/test_t2518_plugin_isolation.py`).
"""
from __future__ import annotations

import time
from typing import Any

from .vaultcold import ColdVault
from .vaultindex import VaultIndex


def build_cold(vault_cfg: Any, *, snapshot_dir: str = "", index_dir: str = "",
               clock=time.time, score_fn=None, em_uso=None) -> tuple[Any, Any]:
    """Indice duravel + cofre frio do scheduler (flags `vault.index.*`/`vault.cold.*`).

    `score_fn` (t2728) alimenta a descida entre niveis da cascata; ver `kvtier_api`.
    """
    index_cfg = vault_cfg.index
    directory = str(index_dir or getattr(index_cfg, "dir", "") or "")
    index = VaultIndex(
        directory,
        enabled=bool(getattr(index_cfg, "enabled", False)),
        history=bool(getattr(index_cfg, "history", True)),
        max_rows=int(getattr(index_cfg, "max_rows", 20000) or 20000),
        location=bool(getattr(index_cfg, "location", False)),
        snapshot_dir=snapshot_dir, clock=clock,
    )
    index.em_uso = em_uso      # G19: a purga pula o que o scheduler ainda aponta
    cold = ColdVault(vault_cfg.cold, snapshot_dir, clock=clock, score_fn=score_fn)
    return index, cold
