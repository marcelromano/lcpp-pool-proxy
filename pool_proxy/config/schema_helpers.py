"""Metodos de dominio das dataclasses de `schema.py` (fora do arquivo legado)."""
from __future__ import annotations


class SettingsMethods:
    def handoff_prefill_budget_s(self, tokens: int, prefill_tps: float) -> float:
        """Orcamento do prefill+save da origem do handoff: cresce com os tokens exatos e a
        taxa de prefill medida do backend, com margem configuravel; `handoff_timeout_s` e' o
        piso por chamada HTTP (t1385/t1393)."""
        if tokens <= 0 or prefill_tps <= 0:
            return self.handoff_timeout_s
        need = tokens / prefill_tps * self.handoff_prefill_margin + self.handoff_stage_overhead_s
        return max(self.handoff_timeout_s, need)


def checkpoint_view(limits: dict | None, vault_max_bytes: int) -> tuple[dict, int, bool | None]:
    """t2720: `checkpoint_limits` no orcamento, sem contar o mesmo espaco duas vezes.

    Devolve `(limits saneados, soma dos tetos, ok)`. `ok` e' `None` quando nenhum limite foi
    declarado (nada a conferir), `True` quando cada teto por produto cabe no cofre inteiro e
    `False` quando algum promete um blob maior que o proprio `vault.max_bytes` — nesse caso o
    gate do `checkpoint` (t2616/C8) deixaria passar um save que o cofre nao guarda.
    Valores invalidos nao derrubam a leitura: sao descartados (a validacao de config ja'
    reprova a forma em `config/validate.py`).
    """
    out: dict[str, dict] = {}
    for produto, entry in dict(limits or {}).items():
        if not isinstance(entry, dict):
            continue
        try:
            teto = max(0, int(entry.get("max_bytes", 0) or 0))
            intervalo = max(0.0, float(entry.get("min_interval_s", 0) or 0.0))
        except (TypeError, ValueError):
            continue
        out[str(produto)] = {"max_bytes": teto, "min_interval_s": intervalo}
    if not out:
        return {}, 0, None
    total = sum(entry["max_bytes"] for entry in out.values())
    ok = all(entry["max_bytes"] <= int(vault_max_bytes) for entry in out.values())
    return out, total, bool(ok)
