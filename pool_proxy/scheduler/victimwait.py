"""F-687/t2835: espera limitada por vitima ocupada (`victim_busy`) — mixin da fila.

O defeito que este modulo corrige: `VirtualSlotRefused("victim_busy")` (a vitima do
despejo esta num turno em voo, entao o slot nao pode ser estacionado) era convertida em
`BackpressureReject` **na hora** — 503 em ~4 ms para uma situacao que se resolve sozinha
em segundos, e o mesmo `sid` repetia a recusa dezenas de vezes (t2827 §3.3).

O que muda: com `units.scheduler.virtual_slots.victim_wait_s > 0` (default 30 s), o pedido
volta para a **fila global** com um prazo curto e e' reescalonado quando o lease da vitima
e' devolvido; as tentativas sao espacadas por `victim_wait_retry_s` (default 2 s), senao o
laco da fila (10 ms) tentaria despejar a vitima ~100 vezes por segundo. Estourou o teto,
o 503 sai com o mesmo rotulo de antes (`virtual_slots:victim_busy`) e `Retry-After` do que
se esperou. `host_cap`/`too_large`/`park_failed` continuam imediatos: sao limites de bytes
e nao mudam em segundos.

Relação com a t2589 (que ja' esta' na base): la' a escolha da vitima passou a **nao**
escolher sessao em voo/imovel (`_victim_rank -> None`) e o pedido fica na fila com
`blocked_reason` (`inflight`/`immovable`) — a espera de 240 s do `interactive_timeout_s`
no lugar da recusa. `victim_busy` sobra para a **corrida** entre escolher e despejar (o
turno da vitima comeca entre as duas leituras). Esta espera e' a rede de seguranca desse
caminho, com teto proprio e mais curto que o da fila.
"""
from __future__ import annotations

import logging

from typing import TYPE_CHECKING

from ..virtual_slots import VirtualSlotRefused

if TYPE_CHECKING:                      # sem ciclo de import: `queue.py` importa este mixin
    from .queue import QueuedRequest

log = logging.getLogger("pool_proxy.scheduler")


class VictimWaitMixin:
    """Metodos de espera por vitima ocupada (`GlobalScheduler` herda via `QueueMixin`)."""

    def _victim_wait_s(self) -> float:
        """Teto (s) da espera por vitima ocupada (`units.scheduler.virtual_slots`).

        0 = desligado: `victim_busy` volta a ser 503 imediato (rollback de deploy).
        """
        virt = getattr(self.cfg, "virtual_slots", None)
        try:
            return max(0.0, float(getattr(virt, "victim_wait_s", 0.0) or 0.0))
        except (TypeError, ValueError):
            return 0.0

    def _victim_wait_retry_s(self) -> float:
        """Intervalo minimo entre duas tentativas de despacho de um pedido em espera."""
        virt = getattr(self.cfg, "virtual_slots", None)
        try:
            return max(0.001, float(getattr(virt, "victim_wait_retry_s", 2.0) or 2.0))
        except (TypeError, ValueError):
            return 2.0

    def _victim_wait_reject(self):
        """503 depois de esgotar o teto: motivo real + `Retry-After` do que se esperou.

        t2395/t2835: o `X-Pool-Reason` continua `virtual_slots:victim_busy` (mesmo rotulo
        de antes, o alerta nao muda); quem chega aqui esperou `victim_wait_s` s de verdade.
        """
        from .queue import BackpressureReject      # import tardio: `queue` ja' esta' carregado
        espera = self._victim_wait_s()
        return BackpressureReject(
            f"sessoes virtuais: victim_busy apos {espera:.0f}s de espera",
            reason="virtual_slots:victim_busy",
            retry_after_s=max(1.0, espera),
        )

    def _requeue_victim_wait(self, req: "QueuedRequest", now: float) -> bool:
        """Devolve `req` a fila quando a recusa e' `victim_busy` **transitoria**.

        A vitima esta num turno em voo: em vez de 503 em ~4 ms, o pedido espera o slot
        liberar (a fila reescala quando o lease da vitima e' devolvido) ate' o teto
        `victim_wait_s`, limitado pelo prazo que o pedido ja' tinha. As tentativas sao
        espacadas (`not_before`), e o teto nao se renova a cada tentativa.

        Devolve False quando nao ha' espera (flag desligada, teto esgotado ou tempo
        restante menor que o intervalo de retry) — o chamador segue o caminho de 503.
        """
        ceiling = self._victim_wait_s()
        if ceiling <= 0:
            return False
        retry_s = self._victim_wait_retry_s()
        until = req.victim_wait_until or min(float(req.deadline), now + ceiling)
        if now + min(retry_s, ceiling) >= until:
            # nao ha' tempo util para outra tentativa: recusar agora e' melhor que esperar
            req.victim_wait_until = until
            return False
        req.victim_wait_until = until
        req.not_before = now + retry_s
        req.dispatched = False
        req.blocked_reason = "sessoes virtuais: victim_busy (esperando a vitima liberar o slot)"
        if not any(q is req for q in self.queue):
            self.queue.append(req)
        log.info("scheduler: %s espera ate' %.0fs por vitima ocupada (%s)",
                 req.session_id, max(0.0, until - now), req.product)
        if self.metrics is not None:
            self.metrics._safe(self.metrics.scheduler_backpressure, "victim_wait")
        self._notify_waiters()
        return True

    def _victim_wait_retry(self, req: "QueuedRequest", exc: BaseException) -> bool:
        """`True` = o pedido voltou para a fila (recusa `victim_busy` transitoria)."""
        if not isinstance(exc, VirtualSlotRefused) or exc.reason != "victim_busy":
            return False
        return self._requeue_victim_wait(req, self.clock())

    def _expire_victim_waits(self, now: float) -> None:
        """Fecha a espera cujo teto estourou: 503 com o motivo real e `Retry-After`."""
        for q in list(self.queue):
            if (q.dispatched or q.cancelled or not q.victim_wait_until
                    or now < q.victim_wait_until):
                continue
            q.cancelled = True
            self._remove_req(q)
            if self.metrics is not None:
                self.metrics._safe(self.metrics.scheduler_backpressure, "victim_wait_timeout")
            if not q.future.done():
                q.future.set_exception(self._victim_wait_reject())

    def _virtual_refuse(self, reason: str):
        """503 da recusa das sessoes virtuais (motivo real + `Retry-After` quando esperou)."""
        from .queue import BackpressureReject
        return BackpressureReject(
            f"sessoes virtuais: {reason}", reason=f"virtual_slots:{reason}",
            retry_after_s=(self._victim_wait_s() if reason == "victim_busy" else None))
