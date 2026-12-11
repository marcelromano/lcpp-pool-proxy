"""t3003/F-106 E2 — midia (ComfyUI) fora do planner enquanto `units.scheduler.modular` e' active.

Producao roda o planner modular em `active`. Um preset `kind: media` ou um modo de midia so'
pode existir na config se (a) o preset for `declared_only` (nunca candidato do planner) e (b) o
modo estiver em `units.modular.exclude_named` (nunca combinacao nomeada escolhida sozinha).
Sem isso o planner poderia trocar a 3090 do LLM para ComfyUI sem pedido explicito.

Le so' o YAML do deploy (sem engine, GPU, rede ou relogio).
"""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

COMBINED = Path(__file__).resolve().parents[1] / "deploy" / "config-t2318-combined.yaml"


def _carregar() -> dict:
    return yaml.safe_load(COMBINED.read_text(encoding="utf-8"))


def _modo_midia(nome: str, modo: dict, cfg: dict) -> bool:
    """Modo e' de midia se o nome diz S-COMFY*, ou se algum placement usa produto/backend de midia."""
    if nome.startswith("S-COMFY"):
        return True
    midia = cfg["settings"].get("media") or {}
    produtos = set((midia.get("products") or {}).keys())
    backends = set((midia.get("backends") or {}).keys())
    for p in (modo.get("placements") or []):
        if p.get("product") in produtos or p.get("backend") in backends:
            return True
    return False


def faltas(cfg: dict) -> list[str]:
    """Lista de violacoes; vazia quando midia esta' fora do planner (ou modular nao e' active)."""
    units = cfg["settings"]["units"]
    if str((units.get("scheduler") or {}).get("modular", "off")) != "active":
        return []
    mod = units.get("modular") or {}
    excluidos = set(mod.get("exclude_named") or [])
    out: list[str] = []
    for nome, preset in (mod.get("presets") or {}).items():
        if isinstance(preset, dict) and preset.get("kind") == "media" \
                and not preset.get("declared_only"):
            out.append(f"preset {nome}: kind media sem declared_only")
    for nome, modo in (units.get("modes") or {}).items():
        if _modo_midia(nome, modo or {}, cfg) and nome not in excluidos:
            out.append(f"modo {nome}: midia fora de units.modular.exclude_named")
    return out


def test_config_viva_do_candidato_passa():
    cfg = _carregar()
    assert cfg["settings"]["units"]["scheduler"]["modular"] == "active"
    assert faltas(cfg) == []


def test_modo_s_comfy_e_reconhecido_como_midia():
    """Sem isso o teste acima poderia passar vazio por nao enxergar o modo."""
    cfg = _carregar()
    assert _modo_midia("S-COMFY-3090", cfg["settings"]["units"]["modes"]["S-COMFY-3090"], cfg)


def test_preset_media_sem_declared_only_falha():
    cfg = copy.deepcopy(_carregar())
    del cfg["settings"]["units"]["modular"]["presets"]["comfyui-3090"]["declared_only"]
    assert any("declared_only" in f for f in faltas(cfg))


def test_modo_midia_fora_de_exclude_named_falha():
    cfg = copy.deepcopy(_carregar())
    cfg["settings"]["units"]["modular"]["exclude_named"] = ["S-INK-3"]
    assert any("S-COMFY-3090" in f for f in faltas(cfg))


def test_com_modular_shadow_a_regra_nao_se_aplica():
    cfg = copy.deepcopy(_carregar())
    cfg["settings"]["units"]["scheduler"]["modular"] = "shadow"
    cfg["settings"]["units"]["modular"]["exclude_named"] = ["S-INK-3"]
    assert faltas(cfg) == []
