"""Amostra de saude do backend: leitura, classificacao e episodio de carga (t2869).

O laco de saude do pool (`App._check`/`App.check_all`) perguntava `/health` e transformava
**qualquer** nao-200 em `pool.mark_failure`, sem ler o corpo. Enquanto uma engine carrega um
modelo ela responde `503 {"error":{"message":"Loading model"}}` — carga legitima —, entao
cada amostra assim incrementava `st.fails`; fechada a histerese a placa virava `absent` e,
com slot sujo, `dirty_fenced` + `operation_blocked` era armado (o pior estado do parque, que
exige prova de epoch para sair).

Este modulo e' o dono dessa leitura: a amostra (`_check`), a classificacao
(`ok` | `loading` | `fail`), o **episodio** de carga (`loading_since`/`loading_noted`/
`loading_expired` no `BackendState`), o teto `loading_max_s` e a leitura de progresso do
router mode (`GET /models` -> `data[].status.progress`). O `App` continua dono do laco
(`check_all` e `_health_loop`): ele chama a amostra e a amostra aplica o resultado no `Pool`
(`mark_ok`/`mark_failure`) e no `scheduler`.

Fronteiras (N3, `tests/test_import_boundaries.py`): `routing/` decide com dados e nao conhece
o servidor — aqui isso significa `Health`, o estado da placa, o relogio do `Pool` e o coletor
de metricas, todos do `App`. Nenhum log leva corpo de resposta: so' o nome do backend, o
motivo e a duracao.
"""
from __future__ import annotations

import logging
from dataclasses import replace

from ..engine import Health

#: Mesmo logger do `App` (as linhas de log sao contrato de runbook; mover o dono do metodo nao
#: pode mudar o canal).
log = logging.getLogger("pool_proxy")


class HealthSampleMixin:
    """Amostra de `/health` do backend: leitura, vocabulario minimo e episodio de carga."""

    async def _check(self, st) -> Health | None:
        """Uma amostra de saude do backend, classificada (t2869: `ok`/`loading`/`fail`).

        Devolve a amostra (`Health`) para quem espera o backend — `units._wait_backend` le o
        `progress` dela para esticar o prazo —, e `None` no caminho do router quebrado.
        """
        # t2513/S19: a amostra (prazo, status e motivo) e' do cliente unico; o vocabulario do
        # `reason` e' o mesmo de antes (`ok`/`http_N`/`timeout`/nome da excecao).
        health_kw = {}
        readiness = getattr(st.cfg, "health_readiness_path", "")
        if readiness:
            health_kw["path"] = readiness
        loaded = getattr(st.cfg, "health_loaded_field", "")
        if loaded:
            health_kw["loaded_field"] = loaded
        sample = await self.engine.health(self.engine.target(st),
                                         timeout=self.cfg.settings.health_timeout_s, **health_kw)
        ok, reason = sample.ok, sample.reason
        if (ok or getattr(sample, "idle_unloaded", False)) and st.modes is not None and st.modes.broken:
            return None     # router responde (ocioso ou ok) mas esta sem o modelo do modo: o ModeManager decide a volta
        # t2869 item 4: com fonte de progresso (router mode), a amostra carrega o progresso
        # de carga e o prazo da espera por saude pode esticar enquanto ele avancar.
        if not ok:
            progress = await self._sample_progress(st)
            if progress is not None:
                sample = replace(sample, progress=progress)
        st.health_progress = sample.progress
        if ok:
            if getattr(st, "slotops_fenced", False):
                if not await self._reconcile_slotops_fence(st):
                    if self.scheduler is not None and st.cfg.name in self.scheduler.boards:
                        await self.scheduler.collect_board_health(st.cfg.name, http_ok=st.healthy)
                        self.scheduler.sync_drain_fence(st.cfg.name, bool(st.paused))
                    return sample
            was_down = not st.healthy
            self._leave_loading(st, motivo="ok")
            if was_down:
                log.info("backend %s voltou", st.cfg.name)
            self.pool.mark_ok(st)
            if st.dirty_fenced:
                # t1856: backend voltou e a engine/epoch provou reinicio: o KV residente sujo morreu
                # com o processo. Sem prova (mesma epoch) o fence continua (t1628).
                await self._release_lost_dirty(st)
            if was_down and st.cfg.name not in self.tier_backends:
                # backend voltou: tenta o D2 na hora, sem restart do proxy (t1754)
                self._schedule_tier_retry()
        elif self._classify_sample(st, sample) == "loading":
            if getattr(sample, "idle_unloaded", False):
                # 200 loaded:false ocioso: engine viva e roteavel (a proxima requisicao recarrega);
                # nao entra no episodio de carga nem expira para falha.
                self._leave_loading(st, motivo="idle_unloaded")
                self.pool.mark_ok(st)
                if st.dirty_fenced:
                    await self._release_lost_dirty(st)
            else:
                # t2869 item 2: `503 Loading model` e' carga legitima. NAO vai para
                # `pool.mark_failure` — a placa mantem o estado anterior (`ok`/`held`), o streak
                # nao cresce e `dirty_fenced` nunca e' armado por carga.
                self._note_loading(st)
        else:
            # t2416/F-088: a histerese (held/absent) e a transicao (com motivo e streak) ficam no
            # `Pool.mark_failure`, o MESMO caminho de log do `mark_failure` do pedido; aqui so o
            # motivo real da amostra (`http_503`, `timeout`, ...) e' passado adiante.
            self._note_loading_expired(st, sample)
            self._leave_loading(st, motivo=reason)
            self.pool.mark_failure(st, reason=reason)
        if self.scheduler is not None and st.cfg.name in self.scheduler.boards:
            await self.scheduler.collect_board_health(st.cfg.name, http_ok=st.healthy)
            # t2154: fence de manutencao (`/pool/drain`) tambem chega ao scheduler, senao a
            # afinidade continua mandando pedidos para uma placa drenada (503 no acquire).
            self.scheduler.sync_drain_fence(st.cfg.name, bool(st.paused))
        return sample

    async def _reconcile_slotops_fence(self, st) -> bool:
        """Try bounded slotops re-reconciliation before un-fencing a same-epoch 404 backend."""
        timeout_s = min(1.0, max(0.1, float(getattr(self.cfg.settings, "health_timeout_s", 1.0) or 1.0)))
        reconciled = False
        cold_handoff = getattr(self, "cold_handoff", None)
        if cold_handoff is not None and hasattr(cold_handoff, "reconcile_backend"):
            try:
                if not await cold_handoff.reconcile_backend(st, timeout_s=timeout_s, clear_fence=False):
                    return False
                reconciled = True
            except Exception as exc:  # noqa: BLE001 - preserve fence on reconcile failure
                log.warning("backend %s: re-reconciliacao de slotops falhou (%s); fence mantido",
                            st.cfg.name, exc)
                return False
        swap35 = getattr(self, "swap35", None)
        if (swap35 is not None and hasattr(swap35, "enabled") and swap35.enabled()
                and hasattr(swap35, "_tiers") and swap35._tiers()
                and getattr(getattr(swap35, "s", None), "source", None) == st.cfg.name
                and not getattr(swap35, "ready", True)):
            try:
                await swap35._source_operations().reconcile_startup(
                    swap35._engine_request, timeout_s=timeout_s)
                reconciled = True
            except Exception as exc:  # noqa: BLE001 - preserve fence on reconcile failure
                log.warning("backend %s: re-reconciliacao swap35 slotops falhou (%s); fence mantido",
                            st.cfg.name, exc)
                return False
        if not reconciled:
            return False
        st.slotops_fenced = False
        st.slotops_fence_reason = None
        if hasattr(st, "sync_operation_blocked"):
            st.sync_operation_blocked()
        else:
            st.operation_blocked = bool(getattr(st, "handoff_busy", False) or getattr(st, "dirty_fenced", False))
        log.info("backend %s: fence de slotops liberado apos reconciliacao", st.cfg.name)
        return True

    def _classify_sample(self, st, sample: Health) -> str:
        """`ok` | `loading` | `fail` para o laco de saude (t2869).

        `loading` exige as tres coisas: o cliente reconheceu o corpo (`sample.loading`), o
        kill switch `settings.engine_loading_hold` esta' ligado e o episodio nao passou do
        teto `settings.loading_max_s`. Fora disso e' `fail` — o caminho de hoje, intacto.
        """
        if sample.ok:
            return "ok"
        if not sample.loading:
            return "fail"
        if getattr(sample, "idle_unloaded", False):
            return "loading"        # ocioso 200 loaded:false: nao expira nem vira falha
        if not bool(getattr(self.cfg.settings, "engine_loading_hold", True)):
            return "fail"
        if self._loading_expired(st):
            return "fail"
        return "loading"

    def _loading_expired(self, st) -> bool:
        """O episodio de carga passou de `loading_max_s` sem virar `ok` (t2869, risco/kill)."""
        if getattr(st, "loading_expired", False):
            return True
        since = getattr(st, "loading_since", None)
        if since is None:
            return False
        max_s = float(getattr(self.cfg.settings, "loading_max_s", 0.0) or 0.0)
        if max_s <= 0:
            return False                    # teto desligado: carga nao expira
        return (self.pool.clock() - since) > max_s

    def _note_loading(self, st) -> None:
        """Amostra de CARGA sem tocar em `fails`/`healthy`/`dirty_fenced` (t2869).

        Duas saidas: o contador `pool_engine_loading_total{backend}` (uma por amostra) e o
        log de **transicao**, uma vez por episodio — a placa pode ficar minutos carregando e
        o laco roda a cada `health_interval_s`.
        """
        if getattr(st, "loading_since", None) is None:
            st.loading_since = self.pool.clock()
        metrics = getattr(self, "metrics", None)
        if metrics is not None:
            metrics._safe(metrics.loading_sample, st.cfg.name, False)
        if not getattr(st, "loading_noted", False):
            st.loading_noted = True
            log.info("backend %s carregando a engine (health 503 \"Loading model\"): "
                     "estado %s mantido, amostra nao conta falha", st.cfg.name,
                     "saudavel" if st.healthy else "sem saude")

    def _note_loading_expired(self, st, sample: Health) -> None:
        """O episodio de carga passou do teto `loading_max_s` sem virar `ok` (t2869).

        Marca o episodio como vencido (a placa volta a contar falha em TODA amostra ate uma
        `ok`, nao so' nesta), emite `pool_engine_loading_expired_total{backend}` UMA vez e
        avisa no log. Fora desse caso e' no-op.
        """
        if not getattr(sample, "loading", False):
            return
        if not bool(getattr(self.cfg.settings, "engine_loading_hold", True)):
            return
        if self._loading_expired(st) is False:
            return
        if getattr(st, "loading_expired", False):
            return                                  # ja' auditado: nao repete a cada amostra
        st.loading_expired = True
        metrics = getattr(self, "metrics", None)
        if metrics is not None:
            metrics._safe(metrics.loading_sample, st.cfg.name, True)
        log.warning("backend %s passou de %.0fs carregando (teto loading_max_s): a amostra "
                    "volta a contar como falha ate a engine responder 200", st.cfg.name,
                    float(getattr(self.cfg.settings, "loading_max_s", 0.0) or 0.0))

    def _leave_loading(self, st, *, motivo: str) -> None:
        """Fecha o episodio de carga (amostra `ok` ou falha que nao e' carga) e loga uma vez.

        Episodio VENCIDO nao fecha aqui: ele fica registrado (`loading_since`/`loading_expired`)
        ate uma amostra boa — e' o que impede a carga expirada de mascarar uma engine travada
        reiniciando o relogio a cada amostra.
        """
        since = getattr(st, "loading_since", None)
        if since is None:
            return
        if getattr(st, "loading_expired", False):
            return
        st.loading_since = None
        st.loading_noted = False
        log.info("backend %s saiu de carregando depois de %.0fs (%s)", st.cfg.name,
                 max(0.0, self.pool.clock() - since), motivo)

    async def _sample_progress(self, st) -> float | None:
        """Progresso de carga do backend, quando a fonte existe (t2869 item 4).

        Router mode ja' publica `data[].status.progress` em `GET /models`; e' a MESMA leitura
        do `RouterCtl` que o `ModeManager` usa. Engine simples (llama-server sem router) nao
        tem fonte: `None`, e a unica prova de progresso passa a ser a amostra `loading`.
        Qualquer erro aqui e' ausencia de progresso — nunca derruba a saude.
        """
        manager = getattr(st, "modes", None)
        ctl = getattr(manager, "ctl", None) if manager is not None else None
        if ctl is None:
            return None
        try:
            states = await ctl.list_models()
        except Exception:                     # noqa: BLE001 - progresso e' opcional
            return None
        if not isinstance(states, dict):
            return None
        mode = getattr(manager, "mode", None)
        ms = states.get(mode) if mode else None
        if ms is None and mode is None and len(states) == 1:
            ms = next(iter(states.values()))
        progress = getattr(ms, "progress", None) if ms is not None else None
        if isinstance(progress, bool) or not isinstance(progress, (int, float)):
            return None
        return float(progress)
