"""Validacao da politica 1 (save adiado) fora do teto de `config/validate.py`."""
from __future__ import annotations

import math


def check(scheduler) -> None:
    if type(scheduler.checkpoint_defer_busy) is not bool:
        raise ValueError("units.scheduler.checkpoint_defer_busy: deve ser booleano")
    for nome in ("checkpoint_defer_max_s", "checkpoint_idle_delay_s"):
        valor = getattr(scheduler, nome)
        if type(valor) not in (int, float) or not math.isfinite(float(valor)) or valor < 0:
            raise ValueError(f"units.scheduler.{nome}: numero >= 0 e finito")
