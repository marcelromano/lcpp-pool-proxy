"""Allowlist de restore cross-engine para sessoes (metadata/config, sem carregar modelo)."""
from __future__ import annotations


def cross_restore_allowed(sessions, entry: dict, target, target_identity: dict) -> bool:
    """Prove a configured direct->router compatibility edge without loading either model."""
    app = sessions.app
    states = getattr(getattr(app, "pool", None), "states", {})
    origin = entry.get("origin")
    source = states.get(origin)
    if source is None or source is target:
        return False
    source_cfg = source.cfg
    target_cfg = target.cfg
    alias = entry.get("model_alias", entry.get("model", "")) or ""
    source_identity = sessions._identity(source, alias)
    if (not source_identity.get('format') or source_identity['format'] != entry.get('fmt')
            or source_identity['format'] != target_identity.get('format')):
        return False
    if not source_identity.get("engine_id") or entry.get("model_engine_id") != source_identity["engine_id"]:
        return False
    if entry.get("model_canonical") != source_identity.get("canonical"):
        return False
    source_digest = source_identity.get("config_id")
    target_digest = target_identity.get("config_id")
    if not source_digest or source_digest != entry.get("model_config_id") or source_digest != target_digest:
        return False

    source_router = bool(getattr(source_cfg, "router", False))
    target_router = bool(getattr(target_cfg, "router", False))
    if not source_router and not target_router:
        # Two direct engines can share an explicitly configured GGUF and
        # format even when neither exposes a separate canonical name.
        return (source_identity.get("canonical") == entry.get("model_canonical")
                == target_identity.get("canonical"))

    # The direct source may have been called with an empty model. In that case
    # map the configured public default through router aliases, requiring one
    # unambiguous canonical child. This is metadata/config resolution only;
    # it does not inspect loaded mode state or trigger autoload.
    public_aliases = [alias] if alias else list(getattr(app.cfg, "models", ()))
    mapped = set()
    modes = getattr(app, "modes", {})
    for public_alias in public_aliases:
        for manager in modes.values():
            try:
                if public_alias in manager.known or public_alias in manager.aliases:
                    mapped.add(manager.resolve(public_alias))
            except (KeyError, ValueError):
                continue
    canonical = target_identity.get("canonical")
    if (not canonical or mapped != {canonical}
            or entry.get("model_canonical") not in (None, canonical)):
        return False
    return True
