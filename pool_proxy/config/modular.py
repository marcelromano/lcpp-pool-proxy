"""F-870: dados do pool por placas modulares (slots, presets, combinacoes nomeadas).

Mora em `config/` porque e' traducao/validacao de configuracao (a fronteira de import proibe
`config` de depender de outras camadas). O planner e a sombra ficam em `pool_proxy/modular.py`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, fields
from typing import Any, Iterable

MODES = ("off", "shadow", "active")

#: Placas logicas padrao do parque (sobrescreviveis em `units.modular.slots`).
DEFAULT_SLOTS: dict[str, tuple[str, ...]] = {
    "3090": ("u-3090",),
    "par": ("u-rx", "u-backend-e"),
    "rx": ("u-rx",),
    "backend-e": ("u-backend-e",),
}

#: Presets NOVOS so' declarados (sem unit/backend): nunca ativados (`declared_only`).
DEFAULT_EXTRA_PRESETS: dict[str, dict[str, Any]] = {
    "backend-i": {"slot": "backend-e", "product": "27b", "ctx": 32768, "vram_gib": 15.0,
                     "declared_only": True, "model": "backend-h"},
}

#: Combinacoes fora do escopo de decisao (M-sep e' fallback fora do scheduler).
DEFAULT_EXCLUDE_NAMED = ("M-sep",)


@dataclass
class SlotCfg:
    name: str
    units: tuple[str, ...]
    min_switch_interval_s: float = 300.0
    #: -1 = usa `min_switch_interval_s` (mesma semantica do `OnDemandSetupCfg`).
    entry_min_switch_interval_s: float = -1.0
    idle_s: float = 900.0

    def entry_interval(self) -> float:
        e = self.entry_min_switch_interval_s
        return self.min_switch_interval_s if e < 0 else e


@dataclass
class Preset:
    name: str
    slot: str
    product: str
    kind: str = "engine"            # engine | media (F-106)
    backend: str = ""
    systemd_unit: str = ""
    host: str = ""
    model: str = ""
    ctx: int = 0
    vram_gib: float = 0.0
    capacity: float = 1.0
    gguf: str = ""                  # chave de migracao quente (mesma = v4 possivel)
    switch_in_s: float = 60.0
    stop_s: float = 10.0
    declared_only: bool = False
    stages: list[str] = field(default_factory=list)   # F-106: estagios de midia
    coexist: list[str] = field(default_factory=list)  # F-106: co-reside com estes presets


@dataclass
class Weights:
    switch_cost: float = 0.01       # por segundo de troca estimada
    margin: float = 0.25            # ganho minimo de pontuacao para trocar
    starvation_s: float = 300.0     # envelhecimento: peso dobra a cada `starvation_s` de espera
    live_cold: float = 0.5          # por sessao viva que vai para o cofre sem destino quente
    live_warm: float = 0.05         # por sessao viva que migra quente (v4)


@dataclass
class ModularCfg:
    mode: str = "off"
    modular_slots: bool = False
    base: str = ""
    excluded: list[dict[str, str]] = field(default_factory=list)
    slots: dict[str, SlotCfg] = field(default_factory=dict)
    presets: dict[str, Preset] = field(default_factory=dict)
    named: dict[str, dict[str, str]] = field(default_factory=dict)   # setup -> {slot: preset}
    exclusions: list[frozenset[str]] = field(default_factory=list)
    weights: Weights = field(default_factory=Weights)
    eval_interval_s: float = 5.0

    def phys(self, slot: str) -> frozenset[str]:
        return frozenset(self.slots[slot].units)


# --------------------------------------------------------------------------- traducao

def _build(cls, data: dict[str, Any], label: str):
    allowed = {f.name for f in fields(cls)}
    unknown = set(data) - allowed
    if unknown:
        raise ValueError(f"units.modular.{label}: chaves desconhecidas {sorted(unknown)}")
    return cls(**data)


def _slot_for_units(slots: dict[str, SlotCfg], units: Iterable[str]) -> str | None:
    key = frozenset(units)
    for name, s in slots.items():
        if frozenset(s.units) == key:
            return name
    return None


def build_cfg(units_cfg: Any) -> ModularCfg:
    """Traduz a config atual (`units.modes`/`actuator`) + bloco opcional `units.modular`.

    Levanta `ValueError` em bloco invalido (chave desconhecida, slot/preset inexistente,
    placement cujas unidades nao formam um slot conhecido).
    """
    raw = dict(getattr(units_cfg, "modular", None) or {})
    sched = getattr(units_cfg, "scheduler", None)
    mode = str(getattr(sched, "modular", "off") or "off")
    if mode not in MODES:
        raise ValueError("units.scheduler.modular deve ser off|shadow|active")
    modular_slots = bool(getattr(sched, "modular_slots", False))
    base_mode = str(raw.pop("base", None) or getattr(units_cfg, "default_mode", "") or "")
    raw_slots = dict(raw.pop("slots", None) or {})
    raw_presets = dict(raw.pop("presets", None) or {})
    raw_excl = raw.pop("exclusions", None) or []
    raw_weights = dict(raw.pop("weights", None) or {})
    exclude_named = set(raw.pop("exclude_named", None) or ()) | set(DEFAULT_EXCLUDE_NAMED)
    eval_interval_s = float(raw.pop("eval_interval_s", 5.0))
    if raw:
        raise ValueError(f"units.modular: chaves desconhecidas {sorted(raw)}")

    slots: dict[str, SlotCfg] = {n: SlotCfg(n, u) for n, u in DEFAULT_SLOTS.items()}
    for name, body in raw_slots.items():
        body = dict(body or {})
        units = tuple(body.pop("units", None) or (slots[name].units if name in slots else ()))
        if not units:
            raise ValueError(f"units.modular.slots.{name}: sem unidades")
        base = slots.get(name, SlotCfg(name, units))
        merged = {f.name: getattr(base, f.name) for f in fields(SlotCfg)}
        merged.update(body)
        merged["name"], merged["units"] = name, units
        slots[name] = _build(SlotCfg, merged, f"slots.{name}")

    engines = getattr(getattr(units_cfg, "actuator", None), "engines", None) or {}
    presets: dict[str, Preset] = {}
    named: dict[str, dict[str, str]] = {}
    excluded: list[dict[str, str]] = []
    for mname, mode_cfg in (getattr(units_cfg, "modes", None) or {}).items():
        combo: dict[str, str] = {}
        for p in mode_cfg.placements:
            slot = _slot_for_units(slots, p.units)
            if slot is None:
                raise ValueError(f"units.modes.{mname}: unidades {list(p.units)} sem slot "
                                 "em units.modular.slots")
            eng = engines.get(p.backend)
            pr = presets.get(p.backend)
            if pr is None:
                pr = Preset(name=p.backend, slot=slot, product=p.product, backend=p.backend,
                            systemd_unit=str(getattr(eng, "unit", "") or ""),
                            host=str(getattr(eng, "host", "") or ""),
                            model=p.model, ctx=int(p.ctx or 0), gguf=p.model or p.backend)
                presets[p.backend] = pr
            combo[slot] = p.backend
        if mname not in exclude_named:
            named[mname] = combo
        else:
            excluded.append(combo)

    for name, body in {**DEFAULT_EXTRA_PRESETS, **raw_presets}.items():
        body = dict(body or {})
        base = presets.get(name)
        merged = ({f.name: getattr(base, f.name) for f in fields(Preset)} if base
                  else {"name": name})
        merged.update(body)
        merged["name"] = name
        pr = _build(Preset, merged, f"presets.{name}")
        if not pr.slot or not pr.product:
            raise ValueError(f"units.modular.presets.{name}: exige slot e product")
        if pr.kind not in ("engine", "media"):
            raise ValueError(f"units.modular.presets.{name}: kind deve ser engine|media")
        if not pr.gguf:
            pr.gguf = pr.model or pr.name
        presets[name] = pr

    for pr in presets.values():
        if pr.slot not in slots:
            raise ValueError(f"units.modular.presets.{pr.name}: slot desconhecido {pr.slot}")
        for c in pr.coexist:
            if c not in presets:
                raise ValueError(f"units.modular.presets.{pr.name}: coexist desconhecido {c}")

    exclusions = []
    for pair in raw_excl:
        pair = list(pair or [])
        if len(pair) != 2 or any(x not in presets for x in pair):
            raise ValueError(f"units.modular.exclusions: par invalido {pair}")
        exclusions.append(frozenset(pair))

    weights = _build(Weights, raw_weights, "weights")
    for f in fields(Weights):
        v = getattr(weights, f.name)
        if not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0:
            raise ValueError(f"units.modular.weights.{f.name}: deve ser >= 0 e finito")
    if weights.starvation_s <= 0:
        raise ValueError("units.modular.weights.starvation_s deve ser > 0")
    if modular_slots and (not named.get(base_mode) or any(
            presets[p].declared_only or presets[p].kind != "engine"
            for p in named[base_mode].values())):
        raise ValueError("units.modular.base deve ser setup de engines elegivel")
    return ModularCfg(mode=mode, modular_slots=modular_slots, base=base_mode,
                      excluded=excluded, slots=slots, presets=presets, named=named,
                      exclusions=exclusions, weights=weights, eval_interval_s=eval_interval_s)


def combo_of(cfg: ModularCfg, setup: str | None) -> dict[str, str]:
    return dict(cfg.named.get(setup or "", {}))


def named_for(cfg: ModularCfg, assign: dict[str, str]) -> str | None:
    want = {s: p for s, p in assign.items() if p}
    for name, combo in cfg.named.items():
        if combo == want:
            return name
    return None
