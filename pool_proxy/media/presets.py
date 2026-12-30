"""Presets de VRAM por placa para TTS/STT/ComfyUI (E0 da F-106).

Numeros DECLARADOS (arquivo + medicoes antigas do estudio: `app/vram.py`, runbook
`estudio-voz.md`, arranjo `estudio-imagem`); a regua da E0 substitui por medidos.
`fits()` e' o portao estatico usado pela validacao e pela escolha de instancia ComfyUI.
"""
from __future__ import annotations

#: VRAM utilizavel por placa (MiB): total menos reserva do driver/contexto.
CARD_VRAM_MIB = {
    "u-3090": 24_576,   # RTX 3090 24 GB (ComfyUI usa a placa inteira com lease exclusivo)
    "u-rx": 20_464,     # RX 7900 XT (medido no S-INK-AMD, t2693)
    "u-backend-e": 16_368,   # backend-e 16 GB (medido no S-INK-AMD, t2693)
}

#: Pico declarado por workload (MiB) e placas onde e' viavel hoje.
#: `cards` vazio = qualquer GPU; `cpu: True` = tem degrau CPU.
WORKLOADS = {
    # voz
    "tts-kokoro":        {"vram_mib": 1_024, "cards": [], "cpu": True},
    "tts-chatterbox":    {"vram_mib": 3_072, "cards": ["u-3090"], "cpu": False},
    "tts-qwen3":         {"vram_mib": 6_144, "cards": ["u-3090"], "cpu": False},
    "tts-magpie":        {"vram_mib": 2_048, "cards": ["u-3090"], "cpu": False},
    "tts-voxtral":       {"vram_mib": 10_240, "cards": ["u-3090"], "cpu": False},
    "tts-f5":            {"vram_mib": 3_072, "cards": ["u-3090"], "cpu": False},
    "tts-piper":         {"vram_mib": 0, "cards": [], "cpu": True},
    "stt-whisper-fw":    {"vram_mib": 3_993, "cards": ["u-3090"], "cpu": True},
    # imagem/video: pico de USO DA PLACA com offload nativo, medido na 3090 em 2026-09-28
    # (`estudio-voz/comfyui-workflows/README.md`). RX/backend-e = E4 (nao medido; so' declarado).
    "comfy-flux2-klein-4b":  {"vram_mib": 19_354, "cards": ["u-3090", "u-rx"], "cpu": False},
    "comfy-flux2-klein-9b":  {"vram_mib": 22_118, "cards": ["u-3090"], "cpu": False},
    "comfy-qwen-image":      {"vram_mib": 24_269, "cards": ["u-3090"], "cpu": False},
    "comfy-z-image-turbo":   {"vram_mib": 21_700, "cards": ["u-3090", "u-rx"], "cpu": False},
    "comfy-birefnet":        {"vram_mib": 3_380, "cards": [], "cpu": False},
    "comfy-realesrgan-x4":   {"vram_mib": 6_247, "cards": [], "cpu": False},
    "comfy-wan22-ti2v-5b":   {"vram_mib": 24_000, "cards": ["u-3090"], "cpu": False},  # nao medido
}


def card_vram(card: str, overrides: dict[str, int] | None = None) -> int:
    if overrides and card in overrides:
        return int(overrides[card])
    return int(CARD_VRAM_MIB.get(card, 0))


def fits(card: str, vram_mib: int, overrides: dict[str, int] | None = None,
         used_mib: int = 0) -> bool:
    if card == "cpu":
        return True
    total = card_vram(card, overrides)
    return total > 0 and used_mib + int(vram_mib) <= total
