"""Modelo de custo da bancada (TESTES §4.4).

O custo é **calculado**, não esperado: a engine falsa devolve `timings` coerentes com
`CostModel` e, quando o relógio virtual está ligado, gasta esse tempo no relógio
lógico. Assim um prompt de 130k tokens custa os mesmos ~200 s *lógicos* da produção
em ~0 s de parede.

    prefill_s = (tokens - cache_n) / prefill_tps
    decode_s  = n_predict / decode_tps
    save_s    = bytes / save_mbps
    restore_s = bytes / restore_mbps

Perfis vêm dos números de produção do pool (`prefill_tps: 630/220`,
`decode_tps: 65/30`) e do runbook (`35B->27B ~9 s`, restore na MI50 20-38 s).
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CostModel:
    prefill_tps: float = 630.0
    decode_tps: float = 65.0
    save_mbps: float = 400.0
    restore_mbps: float = 250.0
    kv_bytes_per_token: float = 1024.0
    load_s: float = 6.0

    def prefill_s(self, tokens: int, cached: int = 0) -> float:
        fresh = max(0, int(tokens) - int(cached))
        return fresh / self.prefill_tps if self.prefill_tps > 0 else 0.0

    def decode_s(self, tokens: int) -> float:
        return max(0, int(tokens)) / self.decode_tps if self.decode_tps > 0 else 0.0

    def kv_bytes(self, tokens: int) -> int:
        return int(max(0, int(tokens)) * self.kv_bytes_per_token)

    def save_s(self, nbytes: int) -> float:
        return (nbytes / 1e6) / self.save_mbps if self.save_mbps > 0 else 0.0

    def restore_s(self, nbytes: int) -> float:
        return (nbytes / 1e6) / self.restore_mbps if self.restore_mbps > 0 else 0.0

    def timings(self, prompt_n: int, cache_n: int, predicted_n: int) -> dict:
        prompt_ms = round(self.prefill_s(prompt_n, cache_n) * 1000, 3)
        predicted_ms = round(self.decode_s(predicted_n) * 1000, 3)
        return {"prompt_n": int(prompt_n), "cache_n": int(cache_n),
                "prompt_ms": prompt_ms, "predicted_ms": predicted_ms}


PROFILE_3090_27B = CostModel(prefill_tps=630, decode_tps=65, save_mbps=400, restore_mbps=250,
                             kv_bytes_per_token=1024, load_s=6)
PROFILE_MI50_27B = CostModel(prefill_tps=220, decode_tps=30, save_mbps=180, restore_mbps=60,
                             kv_bytes_per_token=1024, load_s=9)
PROFILE_MI50_35B = CostModel(prefill_tps=180, decode_tps=24, save_mbps=180, restore_mbps=60,
                             kv_bytes_per_token=1536, load_s=9)

PROFILES = {"3090-27b": PROFILE_3090_27B, "mi50-27b": PROFILE_MI50_27B, "mi50-35b": PROFILE_MI50_35B}
