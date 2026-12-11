"""Dono das POLITICAS automaticas de troca de setup: um tick por politica (t2941).

O `queue.py` guarda a fila, a admissao e o lease; o `setup.py` guarda o protocolo da troca
(dreno -> save -> stop -> start -> restore). Este modulo guarda a terceira coisa: **quem
decide** trocar e o que se faz com a decisao. Sao tres politicas, cada uma com o seu dono no
ciclo do scheduler e nenhuma delas executando a troca por conta propria — todas chamam o
MESMO `_run_setup_switch` (que delega ao `switch_setup`).

===================  ==========================================================
`units.on_demand`    chegou pedido de um produto que o setup ativo NAO tem (t2198).
`units.load_switch`  o produto presente esta' sobrecarregado e o outro ocioso (t2578).
`units.traffic`      a MISTURA de demanda mudou de produto (t2941).
===================  ==========================================================

Cada bloco e' opt-in e a config recusa dois donos ligados ao mesmo tempo (dois donos da
mesma troca brigariam pelo setup): `on_demand` x `load_switch` pelo setup de destino,
`traffic` x os dois outros pela flag `units.scheduler.policy` quando o trafego esta' em
`mode: active`. A excecao e' a SOMBRA: `traffic.mode: shadow` (t2942) nao tem autoridade
nenhuma e roda ao lado do dono atual — `on_demand`/`load_switch` continuam trocando e a
sombra decide, publica e compara o proprio alvo com a troca que eles fizeram
(`agree`/`disagree`/`no_decision`).

Por que os ticks saem do `queue.py`: o teto de 900 linhas por modulo de `scheduler/`
(`tests/test_t2497_scheduler_package.py`, criterio de saida da onda 2) existe para o pacote
nao voltar a ser um arquivo unico. Uma politica nova nao pode ser o que estoura o teto — ela
ganha o seu dono. Nenhum nome publico muda: os metodos continuam na fachada
(`GlobalScheduler` herda o mixin), e a suite os chama pelo mesmo atributo.
"""
from __future__ import annotations

import logging

log = logging.getLogger("pool_proxy.scheduler")


class PoliciesMixin:
    """Ticks e ganchos das tres politicas automaticas de troca de setup."""

    # ---- ganchos dos caminhos quentes (fila/lease) ------------------------
    def note_product_use(self, product: str | None) -> None:
        """Uso de um produto (enfileirar ou servir um turno): renova a sua ociosidade."""
        if self.on_demand is not None:
            self.on_demand.note_use(product)
        if self.load_switch is not None:
            self.load_switch.note_use(product)
        modular = getattr(self, "modular", None)
        if modular is not None:
            modular.note_use(product)

    # ---- um tick por politica --------------------------------------------
    async def _on_demand_tick(self) -> None:
        """Uma decisao de troca automatica de setup por ciclo (t2198/P1)."""
        decision = self.on_demand.decide()
        if decision is None:
            return
        target, reason = decision
        if await self._run_setup_switch(target, reason, origin="on_demand"):
            self.on_demand.note_success()
        else:
            self.on_demand.note_failure(reason)

    async def _load_switch_tick(self) -> None:
        """Uma decisao de troca de setup por CARGA por ciclo (F-416/t2578).

        A politica (`LoadSwitch`) decide; aqui so' se executa o que ela pediu — e so' fora
        do `mode: shadow`, onde a decisao fica registrada (journal + `pool_load_switch_*`) e
        o parque nao e' tocado. E' o caminho de deploy seguro: o shadow mede na viva por
        dias e a ativacao e' uma chave de config.
        """
        ls = self.load_switch
        if ls is None:
            return
        decision = ls.decide()
        if decision is None:
            return
        target, reason = decision
        if ls.shadow:
            ls.note_shadow(target, reason)
            return
        metrics = self.metrics
        if await self._run_setup_switch(target, reason, origin="load_switch"):
            ls.note_success()
            if metrics is not None:
                metrics._safe(metrics.load_switch_decision, ls.cfg.product, target, reason,
                              "applied")
        else:
            ls.note_failure(reason)
            if metrics is not None:
                metrics._safe(metrics.load_switch_decision, ls.cfg.product, target, reason,
                              "failed")

    async def _traffic_tick(self) -> None:
        """Uma decisao de perfil por TRAFEGO por ciclo (t2941).

        A politica (`TrafficPolicy`) decide; aqui so' se executa o que ela pediu — e so' fora
        do `mode: shadow`, onde a decisao fica registrada (`/stats.scheduler.traffic`,
        `pool_traffic_*`, journal) e o parque nao e' tocado. Mesmo caminho de deploy seguro
        do `load_switch`: o shadow mede na viva por dias e a ativacao e' uma chave.

        t2942: em `mode: shadow` o dono atual (`on_demand`/`load_switch`) continua rodando no
        proprio tick, nesta mesma volta do worker — a sombra nao interfere nele, e a
        concordancia e' medida em `TrafficPolicy.note_switch`.
        """
        tr = self.traffic
        if tr is None:
            return
        decision = tr.decide()
        if decision is None:
            return
        target, reason = decision
        if tr.shadow:
            tr.note_shadow(target, reason)
            return
        metrics = self.metrics
        if await self._run_setup_switch(target, reason, origin="traffic"):
            tr.note_success()
            if metrics is not None:
                metrics._safe(metrics.traffic_decision, target, reason, "applied")
        else:
            tr.note_failure(reason)
            if metrics is not None:
                metrics._safe(metrics.traffic_decision, target, reason, "failed")
