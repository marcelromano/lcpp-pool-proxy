"""Validacao estrita dos ajustes opt-in de engine Strata (por backend, OFF por padrao)."""
from __future__ import annotations

BOOL_FIELDS = ("strata_dialect", "slotops_strata_compat", "state_contract_require_published")


def validate_backend(cfg) -> None:
    for name in BOOL_FIELDS:
        if type(getattr(cfg, name)) is not bool:
            raise ValueError(f"backend {cfg.name}: {name} deve ser booleano")
    path = cfg.health_readiness_path
    if not isinstance(path, str) or (path and (not path.startswith("/")
                                               or any(c.isspace() for c in path))):
        raise ValueError(f"backend {cfg.name}: health_readiness_path deve ser vazio ou caminho iniciado em '/'")
    field = cfg.health_loaded_field
    if not isinstance(field, str) or any(c.isspace() for c in field):
        raise ValueError(f"backend {cfg.name}: health_loaded_field deve ser nome de campo sem espacos")
    if cfg.prefill_completion_path not in ("/completion", "/v1/completions"):
        raise ValueError(f"backend {cfg.name}: prefill_completion_path deve ser /completion ou /v1/completions")
    if cfg.engine_kind not in ENGINE_KINDS:
        raise ValueError(f"backend {cfg.name}: engine_kind deve ser vazio, 'fork' ou 'strata'")
    if cfg.engine_kind == "strata":
        # hibrida e' fail-closed por construcao: sem contrato publicado nao entra em handoff/vault/swap.
        cfg.state_contract_require_published = True


ENGINE_KINDS = ("", "fork", "strata")


def engine_kind(cfg) -> str:
    """Familia de engine do backend: `strata` (hibrida) ou `fork` (llama.cpp, default)."""
    return "strata" if getattr(cfg, "engine_kind", "") == "strata" else "fork"


def same_kind(source_cfg, target_cfg) -> bool:
    """Duas pontas podem trocar estado so' na mesma familia (default = mesmo que a base)."""
    return engine_kind(source_cfg) == engine_kind(target_cfg)
