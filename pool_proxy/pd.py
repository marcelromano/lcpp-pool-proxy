"""Laco `/pd` por backend: estado, classe, boot_id e kill switch (fatia S3).

Um unico `PdController` por `App` consulta `GET /pd` dos backends diretos a
cada `settings.pd.tick_s` e so' faz `POST /pd` quando a politica pura
(`pd_policy.decide_http`) pede. Com `settings.pd.enabled=false` (default) nao
existe task nem chamada `/pd`.

Regras fechadas com o plano:

* `n_batch`/`n_ubatch` vem dos campos opcionais do `GET /pd` ou de
  `settings.pd.limites[backend]`; sem fonte e' `sem_limites`, sem POST;
* `404/405/501` no GET ou no POST => `supported=False` (`sem_suporte`),
  re-teste a cada `settings.pd.recheck_s` ou na transicao de saude down->ok;
* `boot_id` so' e' marcado como consumido depois de POST 2xx ou quando a
  decisao prova que nada ha a enviar; falha/timeout/400/sem_limites mantem o
  boot pendente, e ver boot novo invalida applied/applied_share;
* POST `400` registra `rejeitado` e nao reenvia o mesmo corpo (teto+share) ate
  o proximo GET/boot/share mudar o estado;
* `settings.pd.share[classe]` (0..95) viaja no POST com o teto; o share so' e'
  aplicado com lote misto, e o reset/kill switch zera teto e share;
* kill file (`settings.pd.kill_file`) ou flag desligada em runtime: um unico
  `POST max_prompt_tok=0, share=0` se havia teto/share, depois nenhuma chamada;
* `stop()` cancela a task e reseta `0` uma vez (best-effort, com timeout);
* backend router ou overflow fica de fora (no-op, sem chamadas).
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from pathlib import Path

from .engine import EngineFail
from .pd_policy import ConfigItl, LeituraPd, corpo_post, decide_http
from .pd_share import PdShareMixin

log = logging.getLogger("pool_proxy")

CLASSES = ("interativo", "lote")


@dataclass
class PdBackendState:
    supported: bool = True
    last_boot_id: str | None = None
    last_effective_cap: int | None = None
    last_target: int = 0
    last_class: str = ""
    last_reason: str = ""
    last_itl_ms: float | None = None
    last_ok_at: float | None = None
    next_probe_at: float = 0.0
    override: object | None = None
    applied: int = 0
    applied_share: float = 0.0
    last_share: float = 0.0
    last_healthy: bool | None = None
    reset_done: bool = False
    rejected_key: tuple | None = None
    decisions: dict = field(default_factory=dict)
    posts: dict = field(default_factory=dict)
    # share automatico (`mode: on|auto`): estado, janela e backoff de falha
    share_on_active: bool = False
    on_since: float | None = None
    last_toggle_at: float | None = None
    fail_until: float = 0.0
    fail_count: int = 0
    reset_pending: bool = False


class PdController(PdShareMixin):
    def __init__(self, app) -> None:
        self.app = app
        self._task: asyncio.Task | None = None
        self._ativo_anterior = False
        self._desligado = False
        self._shutdown_done = False
        self.states: dict[str, PdBackendState] = {}
        # `/pd` e' por engine (URL normalizada), nao por nome de backend: dois
        # aliases da mesma URL compartilham estado e nunca mandam POSTs cruzados.
        self._url_groups: dict[str, list[str]] = {}
        self._ensure_locks: dict[str, asyncio.Lock] = {}
        compartilhados: dict[str, PdBackendState] = {}
        for name, st in getattr(getattr(app, "pool", None), "states", {}).items():
            direto = not (getattr(st.cfg, "router", False)
                          or getattr(st.cfg, "overflow", False))
            url = self._url_key(st.cfg.url) or f"__backend__:{name}"
            self._url_groups.setdefault(url, []).append(name)
            estado = compartilhados.get(url)
            if estado is None:
                estado = PdBackendState(
                    supported=direto,
                    last_healthy=bool(getattr(st, "healthy", False)),
                )
                compartilhados[url] = estado
            self.states[name] = estado

    @staticmethod
    def _url_key(url) -> str:
        return str(url or "").rstrip("/")

    def _url_lock(self, url) -> asyncio.Lock:
        return self._ensure_locks.setdefault(self._url_key(url), asyncio.Lock())

    def _pool_state(self, backend):
        if isinstance(backend, str):
            return getattr(getattr(self.app, "pool", None), "states", {}).get(backend)
        if hasattr(backend, "cfg") and hasattr(backend, "pd_active"):
            return backend
        cfg = getattr(backend, "cfg", backend)
        nome = getattr(cfg, "name", None)
        if not nome:
            return backend if hasattr(backend, "inflight") else None
        return getattr(getattr(self.app, "pool", None), "states", {}).get(nome)

    def _canonical_name(self, backend) -> str | None:
        """Nome canonico do grupo pela URL: quem tem trafego ativo ou o primeiro."""
        stp = self._pool_state(backend)
        if isinstance(backend, str) and backend in self.states:
            nome = backend
        elif stp is not None:
            nome = getattr(getattr(stp, "cfg", None), "name", "") or ""
        else:
            cfg = getattr(backend, "cfg", None)
            nome = getattr(cfg, "name", "") or ""
        grupos = [nomes for nomes in self._url_groups.values() if nome in nomes]
        if not grupos:
            return nome or None
        nomes = grupos[0]
        pool_states = getattr(getattr(self.app, "pool", None), "states", {}) or {}
        for cand in nomes:
            pool_st = pool_states.get(cand)
            if pool_st is None:
                continue
            ativos = sum(int(v or 0) for v in (getattr(pool_st, "pd_active", None) or {}).values())
            if ativos > 0 or int(getattr(pool_st, "inflight", 0) or 0) > 0:
                return cand
        return nomes[0] if nomes else (nome or None)

    @property
    def cfg(self):
        return self.app.cfg.settings.pd

    def _now(self) -> float:
        clock = getattr(self.app, "clock", None)
        if clock is not None and hasattr(clock, "now"):
            return float(clock.now())
        import time
        return time.monotonic()

    def _kill_present(self) -> bool:
        caminho = getattr(self.cfg, "kill_file", "") or ""
        if not caminho:
            return False
        try:
            return Path(caminho).exists()
        except OSError:
            return True


    # ---- ciclo de vida -------------------------------------------------------
    def start(self) -> None:
        if self._task is not None and not self._task.done():
            return
        if not self.cfg.enabled or self._shutdown_done:
            return
        self._task = asyncio.create_task(self._loop())

    async def _loop(self) -> None:
        tick = max(0.01, float(self.cfg.tick_s))
        while True:
            try:
                await self.step()
            except asyncio.CancelledError:
                raise
            except Exception:                 # noqa: BLE001 - o laco nunca morre
                log.exception("pd: falha no tick")
            await asyncio.sleep(tick)

    async def stop(self) -> None:
        if self._shutdown_done:
            return
        self._shutdown_done = True
        task, self._task = self._task, None
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        await self._reset_all("shutdown")

    # ---- transicoes de desligamento ----------------------------------------
    async def _desligar(self, motivo: str) -> None:
        if self._desligado:
            return
        self._desligado = True
        self._ativo_anterior = False
        await self._reset_all(motivo)
        log.info("pd: desligado motivo=%s", motivo)

    async def _reset_all(self, motivo: str) -> None:
        for name, st in self.states.items():
            if st.reset_done:
                continue
            stp = getattr(getattr(self.app, "pool", None), "states", {}).get(name)
            if stp is None:
                continue
            if getattr(stp.cfg, "router", False) or getattr(stp.cfg, "overflow", False):
                st.reset_done = True
                continue
            if not st.supported:
                st.reset_done = True
                continue
            if (int(st.applied or 0) > 0 or int(st.last_effective_cap or 0) > 0
                    or float(st.applied_share or 0.0) > 0.0
                    or int(st.last_target or 0) > 0
                    or float(st.last_share or 0.0) > 0.0):
                await self._post_reset(name, stp, st, motivo)
            st.reset_done = True

    async def _post_reset(self, name: str, stp, st: PdBackendState, motivo: str) -> None:
        timeout_s = self._post_timeout()
        try:
            reply = await asyncio.wait_for(
                self.app.engine.pd_post(self.app.engine.target(stp), corpo_post(0, 0.0),
                                        timeout=timeout_s),
                timeout=timeout_s + 0.05,
            )
            ok = reply.status in (200, 204)
        except asyncio.CancelledError:
            raise
        except Exception:                     # noqa: BLE001 - reset best-effort
            ok = False
        if ok:
            st.applied = 0
            st.applied_share = 0.0
            st.last_share = 0.0
            st.last_target = 0
            st.last_effective_cap = 0
            st.last_reason = motivo
            st.posts["reset"] = int(st.posts.get("reset", 0)) + 1
            agora = self._now()
            on_seconds = (max(0.0, agora - st.on_since)
                          if st.on_since is not None else 0.0)
            era_ligado = st.share_on_active
            st.share_on_active = False
            st.on_since = None
            st.last_toggle_at = agora
            st.reset_pending = False
            st.fail_until = 0.0
            st.fail_count = 0
            if era_ligado:
                self._metric_switch(name, False, on_seconds)
                self._log_transicao(name, "on", "off", 0.0, motivo, st.last_boot_id)
            else:
                log.info("pd: reset backend=%s motivo=%s", name, motivo)
        else:
            st.posts["erro"] = int(st.posts.get("erro", 0)) + 1
            if st.share_on_active or st.reset_pending:
                self._metric_failure(name)
                st.reset_pending = True
                st.fail_count = int(st.fail_count or 0) + 1
                st.fail_until = self._now() + self._backoff_s(st)


    # ---- um tick -------------------------------------------------------------
    async def step(self) -> None:
        if not self.cfg.enabled:
            if self._ativo_anterior or any(
                    int(st.applied or 0) > 0 or int(st.last_effective_cap or 0) > 0
                    or float(st.applied_share or 0.0) > 0.0
                    or int(st.last_target or 0) > 0
                    or float(st.last_share or 0.0) > 0.0
                    for st in self.states.values()):
                await self._desligar("desabilitado")
            return
        if self._kill_present():
            await self._desligar("kill_file")
            return
        if self._desligado:
            self._desligado = False
            for st in self.states.values():
                st.reset_done = False
                st.rejected_key = None
        self._ativo_anterior = True
        agora = self._now()
        try:
            canonicos: list[str] = []
            vistos: set[int] = set()
            agrupados: set[str] = set()
            for nomes in self._url_groups.values():
                canon = self._canonical_name(nomes[0]) if nomes else None
                if canon is None:
                    continue
                estado = self.states.get(canon)
                if estado is None or id(estado) in vistos:
                    continue
                vistos.add(id(estado))
                canonicos.append(canon)
                agrupados.update(nomes)
            for nome, estado in self.states.items():
                if nome in agrupados or id(estado) in vistos:
                    continue
                vistos.add(id(estado))
                canonicos.append(nome)
            await asyncio.gather(*(self._step_locked(name, agora) for name in canonicos))
        except asyncio.CancelledError:
            raise
        except Exception:                     # noqa: BLE001 - falha isolada nao derruba o laco
            log.exception("pd: gather")

    async def _step_locked(self, name: str, agora: float) -> None:
        stp = getattr(getattr(self.app, "pool", None), "states", {}).get(name)
        url = self._url_key(getattr(getattr(stp, "cfg", None), "url", "")) or name
        async with self._url_lock(url):
            await self._step_one(name, agora)

    def classe(self, st) -> str:
        """Classe do backend pela carga em voo/fila neste backend."""
        active = getattr(st, "pd_active", None) or {}
        if int(active.get("interativo", 0)) > 0:
            return "interativo"
        return "lote"

    def share(self, classe: str) -> float:
        """Share configurado para a classe (0..95; ausente = 0.0)."""
        valor = (getattr(self.cfg, "share", None) or {}).get(classe, 0)
        try:
            return float(valor)
        except (TypeError, ValueError):
            return 0.0

    def _limites(self, doc: dict, stp) -> tuple[int, int] | None:
        nb, nu = doc.get("n_batch"), doc.get("n_ubatch")
        if (type(nb) is int and type(nu) is int and nb >= 1 and 1 <= nu <= nb):
            return nb, nu
        lim = (getattr(self.cfg, "limites", None) or {}).get(stp.cfg.name)
        if lim is not None and int(lim.n_batch) >= 1 and 1 <= int(lim.n_ubatch) <= int(lim.n_batch):
            return int(lim.n_batch), int(lim.n_ubatch)
        return None

    @staticmethod
    def _count(d: dict, key) -> None:
        d[key] = int(d.get(key, 0)) + 1

    async def _step_one(self, name: str, agora: float) -> None:
        stp_pool = getattr(getattr(self.app, "pool", None), "states", {}).get(name)
        st = self.states[name]
        if stp_pool is None:
            return
        if getattr(stp_pool.cfg, "router", False):
            st.supported = False
            st.last_reason = "router_nao_suportado"
            return
        if getattr(stp_pool.cfg, "overflow", False):
            st.supported = False
            st.last_reason = "overflow_ignorado"
            return
        modo = getattr(self.cfg, "mode", "off") or "off"
        if modo == "off" and (st.share_on_active or st.reset_pending):
            if st.reset_pending and agora < st.fail_until:
                st.last_reason = "backoff"
                return
            await self._force_share_off(name, st, stp_pool, agora, "mode_off")
            return
        classe = self.classe(stp_pool)
        st.last_class = classe
        healthy = bool(getattr(stp_pool, "healthy", False))
        if st.last_healthy is None:
            st.last_healthy = healthy
        if not st.last_healthy and healthy:
            st.next_probe_at = 0.0
        st.last_healthy = healthy
        if not st.supported and agora < st.next_probe_at:
            return
        timeout_s = float(self.cfg.timeout_s)
        target = self.app.engine.target(stp_pool)
        try:
            reply = await asyncio.wait_for(
                self.app.engine.pd_get(target, timeout=timeout_s),
                timeout=timeout_s + 0.05,
            )
        except asyncio.CancelledError:
            raise
        except (asyncio.TimeoutError, TimeoutError):
            st.last_reason = "timeout"
            self._count(st.decisions, (classe, "timeout"))
            return
        except EngineFail as exc:
            motivo = "timeout" if exc.kind == "timeout" else "erro_engine"
            st.last_reason = motivo
            self._count(st.decisions, (classe, motivo))
            return
        except Exception:                     # noqa: BLE001 - falha isolada
            st.last_reason = "erro_engine"
            self._count(st.decisions, (classe, "erro_engine"))
            return
        if reply.status in (404, 405, 501):
            self._marcar_sem_suporte(st, agora, self.cfg.recheck_s)
            self._count(st.decisions, (classe, "sem_suporte"))
            return
        if reply.status != 200:
            motivo = f"http_{int(reply.status)}"
            st.last_reason = motivo
            self._count(st.decisions, (classe, motivo))
            return
        doc = reply.data
        leitura = LeituraPd.de_dict(doc)
        if leitura is None:
            st.last_reason = "resposta_invalida"
            self._count(st.decisions, (classe, "resposta_invalida"))
            return
        st.supported = True
        st.next_probe_at = 0.0
        st.last_effective_cap = leitura.effective_prompt_cap
        st.last_ok_at = agora
        if st.last_boot_id is not None and leitura.boot_id != st.last_boot_id:
            st.applied = 0
            st.applied_share = 0.0
        if modo in ("on", "auto"):
            await self._step_mode_share(name, st, stp_pool, leitura, doc, agora, modo)
            return
        limites = self._limites(doc, stp_pool)
        if limites is None:
            st.last_reason = "sem_limites"
            self._count(st.decisions, (classe, "sem_limites"))
            return
        n_batch, n_ubatch = limites
        try:
            cfg_itl = ConfigItl(max_prompt_tok=int(self.cfg.max_prompt_tok))
            dec = decide_http(200, doc, n_batch=n_batch, n_ubatch=n_ubatch,
                              classe=classe, cfg=cfg_itl,
                              boot_id_anterior=st.last_boot_id)
        except ValueError:
            st.last_reason = "config_invalida"
            self._count(st.decisions, (classe, "config_invalida"))
            return
        st.last_target = dec.max_prompt_tok
        st.last_reason = dec.motivo
        st.last_itl_ms = dec.itl_ms
        mesclado = (leitura.n_decoding > 0
                    and max(0, n_batch - max(0, int(leitura.n_decoding))) > 0)
        share = self.share(classe) if mesclado else 0.0
        st.last_share = share
        share_mudou = mesclado and abs(share - float(st.applied_share or 0.0)) > 1e-9
        self._count(st.decisions, (classe, dec.motivo))
        if not dec.aplicar and not share_mudou:
            st.last_boot_id = leitura.boot_id
            return
        chave = (leitura.effective_prompt_cap, leitura.boot_id, dec.max_prompt_tok, share)
        if st.rejected_key == chave:
            st.last_reason = "rejeitado"
            return
        post_timeout_s = self._post_timeout()
        try:
            post = await asyncio.wait_for(
                self.app.engine.pd_post(target, corpo_post(dec.max_prompt_tok, share),
                                        timeout=post_timeout_s),
                timeout=post_timeout_s + 0.05,
            )
        except asyncio.CancelledError:
            raise
        except (asyncio.TimeoutError, TimeoutError):
            st.posts["erro"] = int(st.posts.get("erro", 0)) + 1
            st.last_reason = "timeout"
            return
        except EngineFail as exc:
            if exc.status == 400:
                st.rejected_key = chave
                st.posts["rejeitado"] = int(st.posts.get("rejeitado", 0)) + 1
                st.last_reason = "rejeitado"
            elif exc.status in (404, 405, 501):
                self._marcar_sem_suporte(st, agora, self.cfg.recheck_s)
            elif exc.kind == "timeout":
                st.posts["erro"] = int(st.posts.get("erro", 0)) + 1
                st.last_reason = "timeout"
            else:
                st.posts["erro"] = int(st.posts.get("erro", 0)) + 1
                st.last_reason = "erro_post"
            return
        except Exception:                     # noqa: BLE001 - falha de POST nao derruba o laco
            st.posts["erro"] = int(st.posts.get("erro", 0)) + 1
            st.last_reason = "erro_post"
            return
        if post.status in (200, 204):
            st.applied = dec.max_prompt_tok
            st.applied_share = share
            st.last_boot_id = leitura.boot_id
            st.rejected_key = None
            st.posts["aplicado"] = int(st.posts.get("aplicado", 0)) + 1
        elif post.status == 400:
            st.rejected_key = chave
            st.posts["rejeitado"] = int(st.posts.get("rejeitado", 0)) + 1
            st.last_reason = "rejeitado"
        elif post.status in (404, 405, 501):
            self._marcar_sem_suporte(st, agora, self.cfg.recheck_s)
        else:
            st.posts["erro"] = int(st.posts.get("erro", 0)) + 1
            st.last_reason = f"post_http_{int(post.status)}"


class PdMixin:
    """Acesso ao controlador `/pd` sem ocupar linhas do `App`.

    O controlador nasce sob demanda (depois do `pool` existir) e o boot chama
    hook de inicio do handoff frio; com `settings.pd.enabled` desligado
    `start()` nao cria task nem faz chamada.
    """

    @property
    def pd(self):
        ctl = self.__dict__.get("_pd")
        if ctl is None:
            ctl = self.__dict__["_pd"] = PdController(self)
        return ctl

    @pd.setter
    def pd(self, value):
        self.__dict__["_pd"] = value
