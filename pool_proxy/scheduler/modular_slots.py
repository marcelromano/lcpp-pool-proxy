"""Translate an eligible slot plan into private scheduler placements."""
from __future__ import annotations


def target_placements(units_cfg, cfg, plan):
    """Accept only unambiguous engine placements from the declared inventory."""
    if not plan.target or (plan.target in cfg.excluded and plan.target not in cfg.named.values()):
        return None
    if any(ex <= set(plan.target.values()) for ex in cfg.exclusions):
        return None
    out, occupied, locations = [], set(), set()
    for slot, name in sorted(plan.target.items()):
        p = cfg.presets.get(name)
        if not p or p.slot != slot or p.kind != "engine" or p.declared_only:
            return None
        engine = units_cfg.actuator.engines.get(p.backend)
        if not engine or (p.host, p.systemd_unit) != (engine.host, engine.unit):
            return None
        opts = [x for mode in units_cfg.modes.values() for x in mode.placements
                if x.backend == p.backend]
        if not opts or any(x != opts[0] for x in opts):
            return None
        placement = opts[0]
        phy = set(placement.units)
        loc = (engine.host, engine.unit.removesuffix(".service"))
        if (phy != cfg.phys(slot) or phy & occupied or loc in locations
                or placement.product != p.product or placement.model != p.model):
            return None
        out.append(placement)
        occupied.update(phy)
        locations.add(loc)
    return out
