"""Desligamento do pool-proxy — o dono da ordem e da rede de seguranca (t2511 #3).

O `_stop` era uma corrente de `await` dentro do `app.py`: cada etapa chamava a seguinte e
qualquer falha (ou cancelamento no meio do desligamento) pulava o resto — inclusive o
`ClientSession.close()`. O sintoma ficou no journal de alguns restarts de 27/11 a 30/11:

    ERROR asyncio Unclosed client session
    client_session: <aiohttp.client.ClientSession object at 0x...>

sem traceback (um `CancelledError` nao vira log) e sem dizer qual etapa parou o stop.

Regras deste modulo (o que o proximo a mexer no desligamento precisa manter):

1. **cada etapa e' isolada**: falha de uma vira `log.exception` com o nome dela e as demais
   seguem; um stop nunca deixa de desligar o resto por causa de uma etapa;
2. **a sessao HTTP do pool fecha sempre** (`close_session`), por ultimo e fora da corrente.
   E' o dono unico do fechamento (o `_start_phases` tambem chama, ao abortar a subida);
3. **cancelamento nao e' falha**: ele e' guardado e relancado **depois** de fechar a sessao,
   para o desligamento nao mentir sobre ter terminado;
4. a ordem `stt -> embed -> contadores -> testjobs -> postsaves -> scheduler -> units -> swap35 ->
   handoff -> modes -> sessions -> saude -> tiers -> sessao` e' a de antes (o dreno do STT
   primeiro, a sessao por ultimo), agora so' com rede entre as etapas.

Comportamento observavel identico ao anterior quando **nenhuma** etapa falha (mesmas
chamadas, mesma ordem, nenhuma linha de log nova).
"""
from __future__ import annotations

import asyncio
import logging

log = logging.getLogger("pool_proxy")


async def close_session(app) -> None:
    """Fecha a `ClientSession` do pool (idempotente; t2511 #3).

    Dono unico do fechamento: o `_stop` e o aborto do `_start_phases` chamam daqui. Fechar
    duas vezes e' no-op (`aiohttp` ignora `close()` de sessao ja' fechada). A referencia
    **nao** e' zerada: o `/stats` e o laco de saude leem `app.session`, e um `None` surpresa
    viraria `AttributeError` num caminho de observacao depois do stop.
    """
    session = getattr(app, "session", None)
    if session is None or session.closed:
        return
    await session.close()


async def stop(app) -> None:
    """Executa o desligamento completo (ver as regras no docstring do modulo)."""
    app._started = False
    cancelados: list[BaseException] = []

    async def _passo(nome: str, fn) -> None:
        try:
            resultado = fn()
            if resultado is not None:      # etapa sincrona (`sessions.stop_ttl`)
                await resultado
        except asyncio.CancelledError as exc:
            cancelados.append(exc)         # guardado, nao engolido (relancado no fim)
        except Exception:                  # noqa: BLE001 - shutdown nunca falha por inteiro
            log.exception("stop: etapa %r falhou; seguindo com as demais (a sessao HTTP do "
                          "pool fecha de qualquer forma)", nome)

    def _contadores() -> None:
        # ultimo retrato com o estado final (shutdown/restart do pool)
        app.counters.stop(app._collect_counters)

    async def _health() -> None:
        if app._health_task:
            app._health_task.cancel()
            await asyncio.gather(app._health_task, return_exceptions=True)
            app._health_task = None

    await _passo("stt", app.stt.close)
    # t2654: o embedder sob demanda e' o outro sidecar de GPU do pool; solta a placa antes
    # de qualquer etapa que mexa em admissao/engines.
    if getattr(app, "embed", None) is not None:
        await _passo("embed", app.embed.close)
    # F-106: midia solta placas/units antes dos contadores.
    if getattr(app, "media", None) is not None:
        await _passo("media", app.media.close)
    if app.counters is not None:
        await _passo("counters", _contadores)
    if app.testjobs is not None:
        await _passo("testjobs", app.testjobs.stop)
    await _passo("postsaves", app.contention.postsaves.drain)
    if app.scheduler is not None:
        await _passo("scheduler", app.scheduler.stop)
    if app.units is not None:
        await _passo("units", app.units.stop)
    await _passo("swap35", app.swap35.stop)
    await _passo("handoff", app.cold_handoff.stop)
    for nome, m in app.modes.items():
        await _passo(f"modes[{nome}]", m.stop)
    if hasattr(app.sessions, "stop_ttl"):
        await _passo("sessions", app.sessions.stop_ttl)
    await _passo("health", _health)
    if getattr(app, "pd", None) is not None:
        await _passo("pd", app.pd.stop)
    # F-298: o desligamento do D2 (retry, worker, auditoria, pre-busca) mora no ponto unico
    # de extensao (`kvtier_boot.TiersMixin.close_tiers`); aqui so' se pede.
    await _passo("tiers", app.close_tiers)
    await _passo("session", lambda: close_session(app))
    if cancelados:
        raise cancelados[0]
