"""t2616/C8 — teto e intervalo do checkpoint pos-turno, por produto.

Vive fora de `vault.py` de proposito: `scheduler/` tem teto de 900 linhas por modulo
(`tests/test_t2497_scheduler_package.py`) e o dono de um comportamento deve ser um mixin, nao a
fachada (`GlobalScheduler`).

O que o defeito era: `units.scheduler.checkpoint_on_turn: true` (default) grava um save
**completo** do KV por turno. Isso sempre coube no 35B (1 GiB por slot cheio, tmpfs de 32 GiB) e
nao cabe num produto cujo slot cheio tem 2,4–4,6 GiB (Inkling 2x131k, t2604/t2601): alguns turnos
enchem o `/kvslots` e o proximo save morre em ENOSPC — o incidente de 30/11, de novo.

`units.scheduler.checkpoint_limits.<produto>` = `{max_bytes, min_interval_s}`:

* `max_bytes > 0` e a estimativa do blob do turno acima dele => **nao salva** (o KV segue em VRAM;
  o proximo despejo/troca de setup salva de novo, como antes do turno);
* `min_interval_s > 0` limita a frequencia do save completo do mesmo produto.

Sem `checkpoint_limits` para o produto, o comportamento e' o anterior (todo turno). Pular nao e'
erro: conta em `scheduler_vault_saves{result="refused",reason="precheck"}` e sai no journal com o
motivo, para nao parecer "checkpoint quebrado".
"""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING

log = logging.getLogger("pool_proxy.scheduler")

if TYPE_CHECKING:                     # pragma: no cover - so' para o verificador estatico
    from .queue import AdmissionLease


class CheckpointLimitMixin:
    """Decide se o checkpoint pos-turno cabe no orcamento do produto (t2616/C8)."""

    def _checkpoint_allowed(self, lease: AdmissionLease, rec) -> bool:
        """O checkpoint pos-turno cabe no orcamento **deste produto**? (t2616/C8)

        `checkpoint_on_turn: true` grava um save COMPLETO por turno. Num slot de 131k do Inkling
        o blob e' 2,4–4,6 GiB e o tmpfs do `/kvslots` tem 32 GiB compartilhados com o tier
        quente e a folga de handoff: um punhado de turnos enche o cofre (o ENOSPC de 30/11 veio
        desse caminho no 35B, com blobs de 1 GiB).

        `units.scheduler.checkpoint_limits.<produto>` = `{max_bytes, min_interval_s}`:
        * `max_bytes > 0` e a estimativa do blob do turno acima dele = **nao salva** (o KV segue
          em VRAM; o proximo despejo/troca de setup salva de novo, como antes do turno);
        * `min_interval_s > 0` limita a frequencia do save completo do mesmo produto.

        Sem `checkpoint_limits` para o produto, o comportamento e' o anterior (todo turno).
        Pulado nao e' erro: conta em `scheduler_vault_saves{result="refused",reason="precheck"}`
        e sai no journal com o motivo, para nao parecer "checkpoint quebrado".
        """
        limits = getattr(self.cfg, "checkpoint_limits", None) or {}
        entry = limits.get(str(getattr(lease, "product", "") or "")) if isinstance(limits, dict) else None
        if not isinstance(entry, dict):
            return True
        try:
            teto = max(0, int(entry.get("max_bytes", 0) or 0))
            intervalo = max(0.0, float(entry.get("min_interval_s", 0) or 0.0))
        except (TypeError, ValueError):
            return True
        produto = str(getattr(lease, "product", "") or "")
        if intervalo > 0:
            ultimo = float(self._ckpt_at.get(produto, 0.0) or 0.0)
            if ultimo and (self.clock() - ultimo) < intervalo:
                self._note_ckpt_skipped(lease, "interval")
                return False
        if teto > 0:
            try:
                estimado = int(self._vault_need_bytes(rec))
            except Exception:                      # noqa: BLE001 - estimativa nunca gateia
                estimado = 0
            if estimado > teto:
                self._note_ckpt_skipped(lease, "too_large")
                return False
        self._ckpt_at[produto] = float(self.clock())
        return True

    def _note_ckpt_skipped(self, lease: AdmissionLease, why: str) -> None:
        """Registra (journal + contador) o checkpoint pulado por teto/intervalo do produto."""
        log.info("scheduler: checkpoint de %s pulado (%s do produto %s, t2616)",
                 getattr(lease, "session_id", "?"), why, getattr(lease, "product", "?"))
        if self.metrics is not None:
            self.metrics._safe(self.metrics.scheduler_vault_save, "refused", "precheck")
