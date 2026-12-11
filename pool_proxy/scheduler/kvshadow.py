"""t2638/F-516b — cola do shadow de KV por valor esperado entre o cofre e o `/stats`.

Por que este modulo existe (dois motivos, os dois medidos na t2637):

1. **Cobertura**: ate a t2637 o `kv_value_evaluate` era chamado em UM caminho de despejo
   (o teto em bytes). Na janela de 03/12 40 de 40 despejos passaram por `_vault_make_room`
   (`lru_admission`) ou pelo TTL — **0% observado**. O chamador agora e' o `VaultMixin`
   (`sweep_vault`, `_vault_make_room`) e esta cola so' sabe ligar/desligar o experimento.
2. **Tamanho**: `scheduler/vault.py` esta' no teto de 900 linhas da onda 2
   (`tests/test_t2497_scheduler_package.py`). A parte de OBSERVACAO (construir o objeto uma
   vez, engolir erro, publicar o bloco do `/stats`) saiu para ca'; o cofre ficou com os
   chamadores.

Regra de seguranca (a mesma da t2591, agora com quatro rotulos): o shadow nunca despeja,
promove, demove ou apaga nada, e qualquer falha dele e' engolida com `log.exception` — um
experimento de observacao nao pode derrubar a varredura do cofre, que e' contrato de espaco
no tmpfs.

Rotulos (`kind`) de `kv_value_evaluate`:

===================  ==========================================================
`vault_lru_bytes`    teto real do cofre (o unico caminho que existia ate a t2637)
`vault_make_room`    admissao/`_vault_make_room` (motivo `lru_admission` no historico)
`vault_ttl`          despejo por TTL do cofre
`vault_probe`        teto SINTETICO (`settings.kv_value_probe_bytes` > 0): avalia a
                     cada varredura contra um orcamento onde ha' pressao, sem tocar
                     no cofre real
===================  ==========================================================
"""
from __future__ import annotations

import logging

log = logging.getLogger("pool_proxy.scheduler.kvshadow")


class KvValueShadowMixin:
    """Dono da construcao e da publicacao do shadow de valor (t2591 + t2638)."""

    # ------------------------------------------------------------------ configuracao
    def kv_value_configured(self) -> bool:
        """A flag esta' ligada na config? (lido de `settings`, nunca do objeto — t2638)."""
        settings = getattr(self, "settings", None)
        return bool(getattr(settings, "kv_value_shadow", False)) if settings is not None else False

    def kv_value_probe_bytes(self) -> int:
        """Teto SINTETICO do shadow em bytes (`0` = desligado). Nunca toca no cofre."""
        settings = getattr(self, "settings", None)
        try:
            return max(0, int(getattr(settings, "kv_value_probe_bytes", 0) or 0))
        except (TypeError, ValueError):
            return 0

    # ------------------------------------------------------------------ avaliacao
    def kv_value_evaluate(self, kind: str, candidates, now: float, budget_bytes: int):
        """Avalia a politica de valor esperado sem aplicar nada (t2591).

        Constroi o objeto na primeira chamada (custo zero com a flag OFF: `build` devolve
        `None`). Qualquer erro aqui e' engolido: um experimento de observacao nunca pode
        derrubar a varredura do cofre, que e' contrato de espaco no tmpfs.
        """
        shadow = getattr(self, "_kv_value", None)
        if shadow is None:
            try:
                from .. import kvvalue                       # noqa: PLC0415 - flag OFF nao importa
                shadow = kvvalue.build(getattr(self, "settings", None), clock=self.clock)
            except Exception:                                # noqa: BLE001
                log.exception("kv_value: falha ao construir o shadow; seguindo sem ele")
                shadow = False
            self._kv_value = shadow
        if not shadow:
            return None
        try:
            return shadow.evaluate(kind, candidates, now, budget_bytes)
        except Exception:                                    # noqa: BLE001
            log.exception("kv_value: falha na avaliacao shadow (%s)", kind)
            return None

    # ------------------------------------------------------------------ /stats
    def kv_value_snapshot(self) -> dict:
        """Bloco `scheduler.vault.value_shadow` do `/stats` (forma estavel com a flag OFF).

        t2638: `configured` sai de `settings`, mesmo quando o objeto nunca foi construido —
        sem isso, "flag desligada" e "ligada mas nunca executada" eram indistinguiveis e a
        revisao do F-516 quase concluiu "flag ausente" (t2637 §3.1).
        """
        from ..kvvalue import disabled_snapshot
        shadow = getattr(self, "_kv_value", None)
        configured = self.kv_value_configured()
        probe = self.kv_value_probe_bytes()
        if not shadow:
            return disabled_snapshot(configured, probe)
        try:
            return shadow.snapshot()
        except Exception:                                    # noqa: BLE001
            return disabled_snapshot(configured, probe)
