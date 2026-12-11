"""Explicit legacy policy fixture using the deploy's retained profiles."""
from pathlib import Path

import yaml

from pool_proxy import config as cfgmod


def rollback_to_legacy(raw: dict) -> dict:
    """Re-enable the old owners in a fresh test document, never in the active deploy."""
    units = raw["settings"]["units"]
    units["scheduler"]["modular"] = "shadow"
    units["on_demand"]["enabled"] = True
    units["load_switch"]["enabled"] = True
    return raw


def legacy_config(path: Path) -> cfgmod.Config:
    return cfgmod.from_dict(rollback_to_legacy(yaml.safe_load(path.read_text(encoding="utf-8"))))
