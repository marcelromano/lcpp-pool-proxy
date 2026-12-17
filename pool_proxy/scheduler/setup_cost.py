"""Switch cost telemetry, shared by both ordinary and retained setup switches."""
import math
from typing import Any


def _percentil(amostras: list[float], q: float) -> float | None:
    """Percentil por interpolacao linear de uma lista JA' ordenada (`None` se vazia).

    `None` e nao `0.0`: antes da primeira troca o `/stats` nao tem amostra, e zero falso no
    painel e' pior que ausencia (o snapshot de contrato compara nomes, nunca valores).
    """
    if not amostras:
        return None
    if len(amostras) == 1:
        return round(float(amostras[0]), 3)
    pos = (len(amostras) - 1) * q
    baixo, alto = math.floor(pos), math.ceil(pos)
    if baixo == alto:
        return round(float(amostras[int(pos)]), 3)
    return round(float(amostras[baixo] + (amostras[alto] - amostras[baixo]) * (pos - baixo)), 3)


class SetupCostMixin:
    def _note_switch_cost(self, segundos: float, ok: bool) -> None:
        """Registra o custo de uma troca concluida (t2885) — janela de 20 amostras."""
        self._switch_cost_s.append(round(float(segundos), 3))
        if ok:
            self._switch_ok += 1
        else:
            self._switch_fail += 1

    def switch_cost_snapshot(self) -> dict[str, Any]:
        """`/stats.scheduler.switch_cost` (t2885/F-714) — custo da troca + prefetch do GGUF.

        Aditivo e de FORMA ESTAVEL: as chaves existem com zeros/`null` antes da primeira
        troca (o snapshot de contrato do `/stats` compara nomes, nunca valores).
        """
        amostras = sorted(self._switch_cost_s)
        ultimo = amostras[-1] if amostras else None
        return {
            "switches": len(amostras),
            "ok": int(self._switch_ok),
            "failed": int(self._switch_fail),
            "last_s": ultimo,
            "p50_s": _percentil(amostras, 0.5),
            "p95_s": _percentil(amostras, 0.95),
            "gguf_prefetch": {
                "fired": int(self._prefetch_stats["fired"]),
                "ok": int(self._prefetch_stats["ok"]),
                "fail": int(self._prefetch_stats["fail"]),
                "skipped": int(self._prefetch_stats["skipped"]),
                "last_s": self._prefetch_stats["last_s"],
                "last_error": self._prefetch_stats["last_error"],
            },
        }
