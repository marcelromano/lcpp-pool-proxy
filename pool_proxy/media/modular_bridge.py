"""Ponte F-106 -> F-870: a midia como `Preset(kind="media")` das placas modulares.

Interface do F-870 (`ai_docs/design/pool-placas-modulares-20261210.md` §1, branch
`fila-f870`): o planner decide QUAL preset em QUAL placa logica; o adaptador de midia expoe
`start(preset)`/`stop(preset)`; a demanda de midia entra por `ModularShadow.note_demand`.

Este modulo nao importa o F-870 (pode nao estar no mesmo deploy): gera o bloco
`units.modular.presets` a partir de `settings.media` e oferece o atuador por preset.
Duck typing no `scheduler.modular` — ausente/`off` = no-op.
"""
from __future__ import annotations

from typing import Any

from ..config.media import CPU, MediaCfg

#: unidade fisica do pool -> placa logica (slot) do F-870 (defaults do desenho §2).
CARD_SLOT = {"u-3090": "3090", "u-rx": "rx", "u-backend-e": "backend-e"}


def _product_of(cfg: MediaCfg) -> dict[str, tuple[str, list[str]]]:
    """backend -> (produto, estagios)."""
    out: dict[str, tuple[str, list[str]]] = {}
    for p in cfg.products.values():
        if p.kind == "comfy":
            stages: list[str] = []
            for w in p.workflows.values():
                stages += [s for s in w.stages if s not in stages]
            for inst in p.instances:
                out.setdefault(inst, (p.name, stages))
        else:
            for a in p.aliases.values():
                for bn in a.chain:
                    out.setdefault(bn, (p.name, [bn]))
    return out


def presets_for(cfg: MediaCfg) -> dict[str, dict[str, Any]]:
    """Entradas `units.modular.presets` (YAML) para cada backend de midia de GPU."""
    owners = _product_of(cfg)
    out: dict[str, dict[str, Any]] = {}
    for name, b in cfg.backends.items():
        if b.card == CPU or name not in owners:
            continue
        slot = CARD_SLOT.get(b.card)
        if slot is None:
            continue
        product, stages = owners[name]
        out[name] = {"slot": slot, "product": product, "kind": "media", "backend": name,
                     "systemd_unit": b.unit, "host": b.host,
                     "vram_gib": round(b.vram_mib / 1024.0, 2),
                     "switch_in_s": float(b.ready_s), "stop_s": 10.0,
                     "stages": list(stages), "coexist": list(b.coexist)}
    return out


def note_demand(app: Any, product: str) -> None:
    """Avisa o planner modular (se houver) que o produto de midia tem demanda."""
    modular = getattr(getattr(app, "scheduler", None), "modular", None)
    fn = getattr(modular, "note_demand", None)
    if callable(fn):
        try:
            fn(product)
        except Exception:      # noqa: BLE001 - sombra nunca derruba o pedido
            pass


class MediaPresetActuator:
    """`start(preset)`/`stop(preset)` que o F-870 fase 3 chama para presets `kind: media`."""

    def __init__(self, service: Any) -> None:
        self.service = service

    async def start(self, preset: str) -> bool:
        be = self.service.backends.get(preset)
        return be is not None and (await be.ensure()) is None

    async def stop(self, preset: str) -> bool:
        be = self.service.backends.get(preset)
        return be is None or await be.stop()
