"""Share automatico do `/pd` (`mode: off|on|auto`): histerese, fail-safe e backoff.

Extraido de `pd.py` para manter o laco base pequeno (F-302) sem mudar a API do
`PdController`, que herda este mixin.
"""
from __future__ import annotations

import asyncio
import logging

from .engine import EngineFail
from .pd_policy import LeituraPd, corpo_post

log = logging.getLogger("pool_proxy")


class PdShareMixin:
    def _post_timeout(self) -> float:
        valor = getattr(self.cfg, "http_timeout_s", None)
        return float(self.cfg.timeout_s if valor is None else valor)

    @staticmethod
    def _marcar_sem_suporte(st, agora: float, recheck_s: float) -> None:
        """Backend sem `/pd` (GET ou POST 404/405/501): para de postar ate o recheck."""
        st.supported = False
        st.last_reason = "sem_suporte"
        st.next_probe_at = agora + float(recheck_s)
        st.share_on_active = False
        st.on_since = None
        st.last_toggle_at = agora
        st.applied = 0
        st.applied_share = 0.0
        st.last_share = 0.0
        st.last_target = 0
        st.reset_pending = False
        st.fail_until = 0.0
        st.fail_count = 0

    def _metric_switch(self, name: str, on: bool, on_seconds: float = 0.0) -> None:
        metrics = getattr(self.app, "metrics", None)
        if metrics is not None and hasattr(metrics, "pd_switch"):
            metrics._safe(metrics.pd_switch, name, on, on_seconds)

    def _metric_failure(self, name: str) -> None:
        metrics = getattr(self.app, "metrics", None)
        if metrics is not None and hasattr(metrics, "pd_failure"):
            metrics._safe(metrics.pd_failure, name)

    @staticmethod
    def _log_transicao(name: str, origem: str, destino: str, share: float,
                       motivo: str, boot_id: str | None) -> None:
        log.info("pd: transicao backend=%s from=%s to=%s share=%s motivo=%s boot_id=%s",
                 name, origem, destino, share, motivo, boot_id or "")

    def _backoff_s(self, st) -> float:
        base = max(1.0, float(getattr(self.cfg, "cooldown_s", 0.0) or 0.0))
        return min(base * (2 ** min(int(st.fail_count or 0), 8)), 300.0)

    def _prefill_longo(self, stp_pool, doc, leitura: LeituraPd) -> bool:
        minimo = int(getattr(self.cfg, "min_prefill_tokens", 4096) or 0)
        tok = getattr(stp_pool, "prompt_tokens", None)
        if tok is None and isinstance(doc, dict):
            tok = doc.get("prompt_tokens")
            if tok is None:
                tok = doc.get("n_prompt_tokens")
        if isinstance(tok, (int, float)) and not isinstance(tok, bool):
            valor = float(tok)
            return valor > 0.0 and valor >= float(minimo)
        return leitura.n_prompting > 0 or leitura.oldest_prompt_wait_ms > 0.0

    async def _post_share(self, target, share: float, timeout_s: float) -> str:
        try:
            post = await asyncio.wait_for(
                self.app.engine.pd_post(target, corpo_post(0, share), timeout=timeout_s),
                timeout=timeout_s + 0.05,
            )
        except asyncio.CancelledError:
            raise
        except (asyncio.TimeoutError, TimeoutError):
            return "timeout"
        except EngineFail as exc:
            # `EngineClient` traduz o timeout do aiohttp para `EngineFail` antes
            # do `wait_for`; classificar aqui evita timeout virar `erro_post`.
            if exc.status == 400:
                return "rejeitado"
            if exc.kind == "timeout":
                return "timeout"
            return "erro_post"
        except Exception:                     # noqa: BLE001 - falha de POST nao derruba o laco
            return "erro_post"
        if post.status in (200, 204):
            return "ok"
        if post.status == 400:
            return "rejeitado"
        if post.status in (404, 405, 501):
            return "sem_suporte"
        return f"post_http_{int(post.status)}"

    @staticmethod
    def _decode_ativo(stp_pool, st) -> bool:
        """Backend de destino ja' tem pedido em voo (decode) no momento da admissao."""
        ativos = sum(int(v or 0)
                     for v in (getattr(stp_pool, "pd_active", None) or {}).values())
        return ativos > 0 or int(getattr(stp_pool, "inflight", 0) or 0) > 0

    async def ensure_pd_before_prefill(self, backend, prompt_tokens) -> bool:
        """Pre-ativa o share `auto` na admissao, antes do prefill longo entrar na engine.

        Fail-open por contrato: qualquer guarda, falha ou timeout devolve `False` e o
        pedido do cliente segue; falha de POST deixa `reset_pending` e backoff.
        """
        cfg = self.cfg
        if not getattr(cfg, "enabled", False) or getattr(cfg, "mode", "off") != "auto":
            return False
        if self._kill_present():
            return False
        try:
            tokens = float(prompt_tokens)
        except (TypeError, ValueError):
            return False
        minimo = float(getattr(cfg, "min_prefill_tokens", 4096) or 0)
        if not tokens >= minimo:
            return False
        stp_pool = self._pool_state(backend)
        if stp_pool is None:
            return False
        if getattr(stp_pool.cfg, "router", False) or getattr(stp_pool.cfg, "overflow", False):
            return False
        nome = self._canonical_name(backend) or getattr(stp_pool.cfg, "name", "")
        st = self.states.get(nome) or self.states.get(getattr(stp_pool.cfg, "name", ""))
        if st is None or not st.supported:
            return False
        if not self._decode_ativo(stp_pool, st):
            return False
        url = self._url_key(stp_pool.cfg.url) or nome
        async with self._url_lock(url):
            try:
                return await self._ensure_share_on(nome, st, stp_pool, self._now())
            except asyncio.CancelledError:
                raise
            except Exception:                 # noqa: BLE001 - pre-ativacao nunca barra o pedido
                log.warning("pd: pre-ativacao falhou backend=%s (fail-open)",
                            nome, exc_info=True)
                return False

    async def _ensure_share_on(self, name: str, st, stp_pool, agora: float) -> bool:
        cfg = self.cfg
        share_on = float(getattr(cfg, "share_on", 25))
        if st.reset_pending:
            if agora < st.fail_until:
                st.last_reason = "backoff"
                return False
            await self._force_share_off(name, st, stp_pool, agora, "fail_safe_reset")
            if st.reset_pending or not st.supported:
                return False
        if (st.share_on_active
                and abs(float(st.applied_share or 0.0) - share_on) <= 1e-9):
            return True
        boot = st.last_boot_id
        if st.rejected_key == ("share_on", share_on, boot):
            st.last_reason = "rejeitado"
            return False
        if agora < st.fail_until:
            st.last_reason = "backoff"
            return False
        target = self.app.engine.target(stp_pool)
        timeout_s = self._post_timeout()
        status = await self._post_share(target, share_on, timeout_s)
        era_ligado = bool(st.share_on_active)
        on_seconds = (max(0.0, agora - st.on_since)
                      if st.on_since is not None else 0.0)
        if status == "ok":
            st.applied = 0
            st.applied_share = share_on
            st.last_share = share_on
            st.rejected_key = None
            st.last_target = 0
            st.share_on_active = True
            st.on_since = agora
            st.last_toggle_at = agora
            st.fail_count = 0
            st.fail_until = 0.0
            st.reset_pending = False
            st.last_reason = "admissao"
            st.posts["aplicado"] = int(st.posts.get("aplicado", 0)) + 1
            self._metric_switch(name, True)
            self._log_transicao(name, "on" if era_ligado else "off", "on",
                                share_on, "admissao", boot)
            return True
        if status == "sem_suporte":
            self._marcar_sem_suporte(st, agora, cfg.recheck_s)
            self._metric_failure(name)
            self._log_transicao(name, "off", "off", 0.0, "sem_suporte", boot)
            return False
        self._metric_failure(name)
        self._count_post_fail(st, status)
        if status == "rejeitado":
            st.rejected_key = ("share_on", share_on, boot)
            log.warning("pd: backend=%s post rejeitado (admissao) share=%d boot_id=%s",
                        name, int(round(share_on)), boot)
        self._fail_share_on(name, st, agora, status, boot,
                            era_ligado=era_ligado, on_seconds=on_seconds)
        return False

    async def _force_share_off(self, name: str, st, stp_pool,
                               agora: float, motivo: str) -> None:
        """Zera o share automatico (mode off, kill ou reset fail-safe pendente)."""
        if (not st.share_on_active and not st.reset_pending
                and float(st.applied_share or 0.0) <= 0.0):
            st.share_on_active = False
            st.on_since = None
            return
        timeout_s = self._post_timeout()
        target = self.app.engine.target(stp_pool)
        status = await self._post_share(target, 0, timeout_s)
        on_seconds = (max(0.0, agora - st.on_since)
                      if st.on_since is not None else 0.0)
        era_ligado = st.share_on_active
        st.share_on_active = False
        st.on_since = None
        st.last_toggle_at = agora
        if status == "ok":
            st.applied = 0
            st.applied_share = 0.0
            st.last_share = 0.0
            st.last_target = 0
            st.last_effective_cap = 0
            st.last_reason = motivo
            st.posts["reset"] = int(st.posts.get("reset", 0)) + 1
            st.reset_pending = False
            st.fail_until = 0.0
            st.fail_count = 0
            if era_ligado:
                self._metric_switch(name, False, on_seconds)
                self._log_transicao(name, "on", "off", 0.0, motivo, st.last_boot_id)
        elif status == "sem_suporte":
            self._marcar_sem_suporte(st, agora, self.cfg.recheck_s)
            if era_ligado:
                self._metric_switch(name, False, on_seconds)
                self._log_transicao(name, "on", "off", 0.0, "sem_suporte",
                                    st.last_boot_id)
        elif status == "rejeitado":
            # 400 no reset: o mesmo corpo nao sera' aceito; nao faz loop de retry.
            log.warning("pd: backend=%s post rejeitado (reset share=0) motivo=rejeitado",
                        name)
            st.posts["rejeitado"] = int(st.posts.get("rejeitado", 0)) + 1
            st.last_reason = "rejeitado"
            st.applied = 0
            st.applied_share = 0.0
            st.last_share = 0.0
            st.last_target = 0
            st.reset_pending = False
            st.fail_count = int(st.fail_count or 0) + 1
            st.fail_until = agora + self._backoff_s(st)
            self._metric_failure(name)
            if era_ligado:
                self._metric_switch(name, False, on_seconds)
                self._log_transicao(name, "on", "off", 0.0, "rejeitado",
                                    st.last_boot_id)
        else:
            st.posts["erro"] = int(st.posts.get("erro", 0)) + 1
            st.last_reason = "falha_post"
            st.reset_pending = True
            self._metric_failure(name)
            st.fail_count = int(st.fail_count or 0) + 1
            st.fail_until = agora + self._backoff_s(st)
            if era_ligado:
                st.applied_share = 0.0
                st.last_share = 0.0
                self._metric_switch(name, False, on_seconds)
                self._log_transicao(name, "on", "off", 0.0, "falha_post",
                                    st.last_boot_id)

    def _fail_share_on(self, name: str, st, agora: float,
                       motivo: str, boot_id: str | None, *,
                       era_ligado: bool, on_seconds: float = 0.0) -> None:
        st.fail_count = int(st.fail_count or 0) + 1
        st.fail_until = agora + self._backoff_s(st)
        st.share_on_active = False
        st.on_since = None
        st.last_toggle_at = agora
        st.applied_share = 0.0
        st.last_share = 0.0
        st.last_reason = motivo
        # 400 e' rejeicao deterministica: sem estado incerto a resetar quando a
        # ativacao nem chegou a valer (se ja estava ligado, o reset e' tentado).
        st.reset_pending = motivo != "rejeitado" or era_ligado
        if era_ligado:
            self._metric_switch(name, False, on_seconds)
            self._log_transicao(name, "on", "off", 0.0, motivo, boot_id)
        else:
            self._log_transicao(name, "off", "off", 0.0, motivo, boot_id)

    async def _step_mode_share(self, name: str, st, stp_pool,
                               leitura: LeituraPd, doc, agora: float, modo: str) -> None:
        share_on = float(getattr(self.cfg, "share_on", 25))
        target = self.app.engine.target(stp_pool)
        timeout_s = self._post_timeout()
        boot = leitura.boot_id

        if st.reset_pending:
            if agora < st.fail_until:
                st.last_reason = "backoff"
                return
            await self._force_share_off(name, st, stp_pool, agora, "fail_safe_reset")
            if st.reset_pending or not st.supported:
                return

        if modo == "on":
            quer_ligado = True
        else:
            quer_ligado = (leitura.n_decoding > 0
                           and self._prefill_longo(stp_pool, doc, leitura))

        if st.share_on_active:
            if quer_ligado:
                if (abs(float(st.applied_share or 0.0) - share_on) <= 1e-9
                        and st.last_boot_id == boot):
                    st.last_reason = "share_on_estavel"
                    return
                status = await self._post_share(target, share_on, timeout_s)
                if status == "ok":
                    st.applied = 0
                    st.applied_share = share_on
                    st.last_share = share_on
                    st.last_boot_id = boot
                    st.rejected_key = None
                    st.last_target = 0
                    st.last_reason = "share_on_reaplicado"
                    st.posts["aplicado"] = int(st.posts.get("aplicado", 0)) + 1
                    st.fail_count = 0
                    st.fail_until = 0.0
                elif status == "sem_suporte":
                    on_seconds = (max(0.0, agora - st.on_since)
                                  if st.on_since is not None else 0.0)
                    self._marcar_sem_suporte(st, agora, self.cfg.recheck_s)
                    self._metric_failure(name)
                    self._metric_switch(name, False, on_seconds)
                    self._log_transicao(name, "on", "off", 0.0, "sem_suporte", boot)
                else:
                    self._metric_failure(name)
                    self._count_post_fail(st, status)
                    if status == "rejeitado":
                        st.rejected_key = ("share_on", share_on, boot)
                        log.warning("pd: backend=%s post rejeitado (share on) "
                                    "share=%d boot_id=%s", name,
                                    int(round(share_on)), boot)
                    self._fail_share_on(name, st, agora, status, boot,
                                        era_ligado=True,
                                        on_seconds=(max(0.0, agora - st.on_since)
                                                    if st.on_since is not None else 0.0))
                return
            dwell = float(getattr(self.cfg, "min_dwell_s", 15.0) or 0.0)
            cooldown = float(getattr(self.cfg, "cooldown_s", 10.0) or 0.0)
            desde_on = agora - (st.on_since if st.on_since is not None else agora)
            desde_toggle = agora - (st.last_toggle_at
                                    if st.last_toggle_at is not None else agora)
            if desde_on < dwell or desde_toggle < cooldown:
                st.last_reason = "share_on_dwell"
                return
            on_seconds = max(0.0, agora - st.on_since) if st.on_since is not None else 0.0
            status = await self._post_share(target, 0, timeout_s)
            if status == "ok":
                st.applied = 0
                st.applied_share = 0.0
                st.last_share = 0.0
                st.last_boot_id = boot
                st.rejected_key = None
                st.last_target = 0
                st.last_reason = "share_off_sem_prefill"
                st.posts["reset"] = int(st.posts.get("reset", 0)) + 1
                st.share_on_active = False
                st.on_since = None
                st.last_toggle_at = agora
                st.fail_count = 0
                st.fail_until = 0.0
                st.reset_pending = False
                self._metric_switch(name, False, on_seconds)
                self._log_transicao(name, "on", "off", 0.0,
                                    "sem_prefill_longo", boot)
            elif status == "sem_suporte":
                self._marcar_sem_suporte(st, agora, self.cfg.recheck_s)
                self._metric_failure(name)
                self._metric_switch(name, False, on_seconds)
                self._log_transicao(name, "on", "off", 0.0, "sem_suporte", boot)
            else:
                self._metric_failure(name)
                self._count_post_fail(st, status)
                if status == "rejeitado":
                    log.warning("pd: backend=%s post rejeitado (share off) "
                                "share=0 boot_id=%s", name, boot)
                self._fail_share_on(name, st, agora, status, boot,
                                    era_ligado=True, on_seconds=on_seconds)
            return

        if not quer_ligado:
            st.last_reason = "share_off_sem_prefill"
            return
        if st.rejected_key == ("share_on", share_on, boot):
            st.last_reason = "rejeitado"
            return
        if agora < st.fail_until:
            st.last_reason = "backoff"
            return
        status = await self._post_share(target, share_on, timeout_s)
        if status == "ok":
            st.applied = 0
            st.applied_share = share_on
            st.last_share = share_on
            st.last_boot_id = boot
            st.rejected_key = None
            st.last_target = 0
            st.share_on_active = True
            st.on_since = agora
            st.last_toggle_at = agora
            st.fail_count = 0
            st.fail_until = 0.0
            st.reset_pending = False
            motivo = "share_on_auto" if modo == "auto" else "share_on"
            st.last_reason = motivo
            st.posts["aplicado"] = int(st.posts.get("aplicado", 0)) + 1
            self._metric_switch(name, True)
            self._log_transicao(name, "off", "on", share_on, motivo, boot)
        elif status == "sem_suporte":
            self._marcar_sem_suporte(st, agora, self.cfg.recheck_s)
            self._metric_failure(name)
            self._log_transicao(name, "off", "off", 0.0, "sem_suporte", boot)
        else:
            self._metric_failure(name)
            self._count_post_fail(st, status)
            if status == "rejeitado":
                st.rejected_key = ("share_on", share_on, boot)
                log.warning("pd: backend=%s post rejeitado (share on) share=%d "
                            "boot_id=%s", name, int(round(share_on)), boot)
            self._fail_share_on(name, st, agora, status, boot, era_ligado=False)

    @staticmethod
    def _count_post_fail(st, status: str) -> None:
        chave = "rejeitado" if status == "rejeitado" else "erro"
        st.posts[chave] = int(st.posts.get(chave, 0)) + 1
        if status == "rejeitado":
            st.last_reason = "rejeitado"
