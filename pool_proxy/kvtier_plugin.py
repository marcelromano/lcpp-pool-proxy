"""Fabrica do plugin do D2 (KV em tiers) — F-274: monta os objetos a partir da config.

Este modulo **e' plugin** (e e' POSIX: `kvtiers` importa `fcntl`): so' pode ser importado por
`pool_proxy.kvtier_api` (a fronteira e' verificada por `tests/test_t2518_plugin_isolation.py`).
O nucleo nunca o importa: ele recebe um `TierBox` ja' construido. A metade portavel do plugin
(cofre frio/indice duravel) mora em `vaultplugin.py`, para nao arrastar `fcntl` para o
scheduler num Windows.

Por que a construcao saiu do nucleo: com o plugin desligado, o nucleo nao pode nem **saber**
que existe um `TierStore` com 30 argumentos — o mapa `Settings -> construtor` e' detalhe do
plugin. Com a flag ligada, o comportamento e' exatamente o de antes (mesmos defaults, mesmo
`optional_members=True`, mesmo `migrate_policy`).
"""
from __future__ import annotations

from typing import Any

from . import kvtier_api as api
from .kvtier_api import HotBudgetRefused, Refused  # noqa: F401  (reexport p/ o plugin)
from .kvtier_ledger import LedgerTierAdapter
from .kvtier_worker import TierWorker
from .kvtiers import TierStore


def build(settings: Any, *, privacy: Any = None) -> api.TierBox:
    """Store + adapter de ledger + worker do D2 (o mesmo de antes da extracao, t1754-t1790)."""
    store = TierStore(
        settings.kv_tiers_hot, settings.kv_tiers_cold,
        cap=settings.kv_tiers_hot_bytes, cold_cap=settings.kv_tiers_cold_bytes,
        margin=settings.kv_tiers_margin_bytes, optional_members=True,
        migrate_policy=getattr(settings, "kv_tiers_migrate_policy", False),
        low_water=settings.kv_tiers_low_water_bytes,
        hot_ttl_s=getattr(settings, "hot_ttl_s", 7200),
        cold_ttl_s=getattr(settings, "cold_ttl_s", 172800),
        privacy=privacy,
        inflight_accounting=getattr(settings, "kv_tiers_inflight_accounting", False),
        prefix_protect=getattr(settings, "kv_tiers_prefix_protect", False),
        prefix_spare_age_s=getattr(settings, "kv_tiers_prefix_spare_age_s", 3600),
        stat_verify=getattr(settings, "kv_tiers_stat_verify", False),
        demote_outside_lock=getattr(settings, "kv_tiers_demote_outside_lock", False),
        audit_queue=getattr(settings, "kv_tiers_audit_queue", 64),
        audit_retry_s=getattr(settings, "kv_tiers_audit_retry_s", 30.0),
        audit_sweep_s=getattr(settings, "kv_tiers_audit_sweep_s", 3600.0),
        prefetch=getattr(settings, "kv_tiers_prefetch", False),
        prefetch_mode=getattr(settings, "kv_tiers_prefetch_mode", "pagecache"),
        prefetch_chunk_bytes=getattr(settings, "kv_tiers_prefetch_chunk_bytes", 4 * 1024**2),
        prefetch_max_bytes=getattr(settings, "kv_tiers_prefetch_max_bytes", 4 * 1024**3),
        prefetch_queue=getattr(settings, "kv_tiers_prefetch_queue", 8),
        prefetch_tmpfs=getattr(settings, "kv_tiers_prefetch_tmpfs", "") or None,
    )
    adapter = LedgerTierAdapter(
        store, max_save_bytes=settings.kv_tiers_save_bytes,
        phase_log=getattr(settings, "kv_tiers_phase_log", True),
        phase_samples=getattr(settings, "kv_tiers_phase_samples", 400))
    worker = TierWorker(store, settings.kv_tiers_low_water_bytes,
                        collector=adapter.collect, recorder=adapter.phases)
    adapter.worker = worker
    return api.TierBox(store=store, adapter=adapter, worker=worker)


def contract_bound(capability: Any, hot: str, cold: str) -> None:
    """Gate `save_budget_v1` antes do store existir (mesma regra de sempre)."""
    LedgerTierAdapter.contract_bound(capability, hot, cold)

