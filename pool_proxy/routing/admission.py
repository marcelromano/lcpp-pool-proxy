"""Admissao do primeiro plano (RESTRUCTURE §4 S13): rota -> gate -> acquire -> forward.

`_chat_scheduled` (o caminho do `GlobalScheduler`: janela de GPU, setup sob demanda,
handoff, fila global, modo, lease, repasse, confirmacao de migracao) e `_chat_ready` (o
caminho sem scheduler: roteamento local, spill, retry por backend) mais
`_foreground_release` (devolucao do slot/lease depois da resposta).

Decisao + repasse; o relogio e' o do `App` (`clock.now`/`clock.sleep`), entao o caminho
roda com `VirtualClock` num teste. Camada `routing/`, regra do `clock.py`: nenhuma
leitura de relogio de parede nem `sleep` real. Logger `pool_proxy` (literal), preservado.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import uuid

from aiohttp import web

from .. import key_binding
from ..clock import SYSTEM as SYSTEM_CLOCK
from ..engine import KvCapacity, UpstreamDown
from ..modes import ModelUnavailable
from ..obs import request_log
from ..pd import PdMixin
from ..postsave import PRIORITY_KEY
from ..routing.pool import QueueTimeout
from ..routing.request_info import RequestInfo

log = logging.getLogger("pool_proxy")


def _pd_lote_models(cfg) -> dict:
    pd = getattr(getattr(cfg, "settings", None), "pd", None)
    return dict(getattr(pd, "lote_models", None) or {})


def slot_payload(body: dict, *, slot: int, reuse_tokens: int, slot_pick: str = "proxy") -> dict:
    """Corpo enviado ao engine: quem escolhe o slot (t2196/FN8b).

    `slot_pick == "proxy"` (default historico) fixa `id_slot` e forca `cache_prompt: true` — e' o
    contrato dos backends com slot-ops/cofre v4 (S-MIX, handoff), onde o slot reservado pelo proxy
    e' o endereco do snapshot.

    `slot_pick == "engine"` (backend direto sem slot-ops) NAO manda `id_slot` quando o scheduler
    nao tem prova de prefixo para esta sessao (`reuse_tokens == 0`) e preserva o `cache_prompt` do
    cliente: o engine escolhe o slot por similaridade de prefixo (LCP), que e' o que o bench
    direto faz e o que sustenta o reuso com `--cache-ram`. Medido na t2195: pelo pool
    ("selected slot by id") hit 46,5 %; no direto ("selected slot by LCP similarity", f_sim 0,99)
    hit 66,5 %. Com prova de prefixo o slot e' fixado como sempre.
    """
    payload = {**body}
    if slot_pick == "engine" and reuse_tokens <= 0:
        # sem prova de prefixo o proxy nao fixa slot algum: o `id_slot` que veio do cliente (se
        # veio) fica como esta, e o `cache_prompt` do cliente e' preservado (turno frio = false).
        payload["cache_prompt"] = bool(body.get("cache_prompt", True))
        return payload
    payload["id_slot"] = slot
    payload["cache_prompt"] = True
    return payload


class AdmissionMixin(PdMixin):

    def _seat_book(self):
        """t2720/F-591: o `SeatBook` da admissao por assento, criado sob demanda.

        Fica aqui (e nao no `App.__init__`) por dois motivos: `app.py` tem teto de linhas
        (`tests/test_t2499_app_split.py`) e o assento e' responsabilidade da admissao —
        `routing/` e' quem decide esperar. Sem `cfg` (App montado por `__new__` em teste)
        nao ha assento: devolve `None` e tudo cai no comportamento de hoje.
        """
        book = getattr(self, "_seats", None)
        if book is not None:
            return book
        cfg = getattr(self, "cfg", None)
        if cfg is None:
            return None
        from .seats import SeatBook
        book = SeatBook(cfg.settings, clock=getattr(getattr(self, "clock", None), "now", None))
        self._seats = book
        return book

    def _key_context(self, request):
        return key_binding.bind_request(self, request)

    def _mark_private_session(self, session_id: str | None, conv_sid: str | None = None,
                              *, persist_sid: bool = True) -> None:
        """P-010: persiste a marca pelo id do scheduler e purga cofre/indice/frio vivos.

        A marca vem antes (o `recover` do boot a rele depois de inserir a sessao) e a purga
        roda mesmo se o sqlite da marca falhar: o pedido cai, o KV nao fica.
        """
        privacy = getattr(self, "kv_privacy", None)
        scheduler = getattr(self, "scheduler", None)
        try:
            if privacy is not None:
                if session_id and persist_sid:
                    privacy.mark('session', session_id)
                if conv_sid:
                    privacy.mark('session', conv_sid)
        finally:
            if scheduler is not None:
                for sid in dict.fromkeys((session_id, conv_sid)):
                    if sid:
                        scheduler.mark_session_private(sid)

    def _purge_refused_header_enabled(self) -> bool:
        """P-012: recusa antes da fila com `x-session-id` explicito purga/marca (default OFF)."""
        settings = getattr(getattr(self, "cfg", None), "settings", None)
        return bool(getattr(getattr(settings, "privacy", None),
                           "purge_refused_by_session_header", False))

    def _apply_private_pending(self, info) -> None:
        """P-012 (flag OFF): aplica a marca/purga adiada ao id explicito quando o pedido
        avanca para a fila/despacho, depois das recusas que nao leem o corpo."""
        pending = getattr(info, "_private_pending", None)
        if pending is None:
            return
        info._private_pending = None
        sid, conv_sid, persist_sid = pending
        self._mark_private_session(sid, conv_sid, persist_sid=persist_sid)

    def _note_private(self, request, session_id: str | None, conv_sid: str | None = None,
                      *, private: bool = False, durable: bool = True, info=None) -> bool:
        """O turno e' privado (cabecalho ou marca)? Se for, purga e marca a sessao.

        `x-session-id` so' ganha marca persistida com o cabecalho no pedido: a marca herdada
        do hash da conversa protege o turno, mas nao torna privada para sempre a sessao de
        outro cliente que comecou com as mesmas mensagens. `durable=False`: id sintetico.
        P-012: com a flag OFF, o id explicito so' e' marcado/purgo depois que o pedido e'
        aceito (`_apply_private_pending`); o hash da conversa continua marcado na hora, como
        no master.
        """
        explicit = request.headers.get("x-no-kv-persist") == "1"
        ctx = key_binding.bind_request(self, request, info)
        privacy = getattr(self, "kv_privacy", None)
        raw_hdr = (request.headers.get("x-session-id") or "").strip()
        if not (private or explicit or key_binding.session_private(
                privacy, info, session_id, conv_sid, extra_ids=(raw_hdr,))):
            return False
        persist_sid = explicit and durable
        hdr_sid = key_binding.bound_header(ctx, raw_hdr)
        if hdr_sid and not self._purge_refused_header_enabled():
            if privacy is not None and conv_sid and conv_sid != hdr_sid:
                privacy.mark('session', conv_sid)   # como o master: hash marcado no parse
            if info is not None:
                info._private_pending = (session_id, conv_sid, persist_sid)
            return True
        self._mark_private_session(session_id, conv_sid, persist_sid=persist_sid)
        return True

    async def _purge_private_early(self, request, ctx=None) -> str:
        """P-010: purga antes das recusas que nao leem o corpo; devolve o `x-session-id`.

        Sem o cabecalho de sessao o id do scheduler sai da conversa: so' nesse caso, e so'
        quando o pool vai recusar sem parse (startup/tier), o corpo e' lido aqui.
        P-012: com a flag OFF o id explicito nao e' tocado nesta recusa antecipada.
        """
        ctx = ctx if ctx is not None else key_binding.bind_request(self, request)
        raw_hdr = (request.headers.get("x-session-id") or "").strip()
        hdr_sid = key_binding.bound_header(ctx, raw_hdr)
        if hdr_sid:
            if self._purge_refused_header_enabled():
                self._note_private(request, hdr_sid)
        elif request.headers.get("x-no-kv-persist") == "1" and (
                not self._started or getattr(getattr(self, "tier_worker", None),
                                             "last_error", None)):
            try:
                info = RequestInfo.from_body(json.loads(await request.read()),
                                             self.cfg.settings, key_ctx=ctx)
            except (ValueError, TypeError, AttributeError):
                return hdr_sid            # corpo invalido: nao ha' sessao a purgar
            conv_sid = self.sessions.sid(info)
            self._note_private(request, conv_sid or (info.chain[0] if info.chain else None),
                               info=info)
        return hdr_sid

    def _scheduled_agentic(self, request, info, product, is_low):
        if is_low:
            return True
        if product != "qwen4":
            return False
        settings = self.cfg.settings
        if (not settings.units.scheduler.qwen4_agentic_queue_s
                or request.headers.get(settings.low_priority_header, "").strip()):
            return False
        # A sessao sintetica do scheduler existe ate num pedido de uma mensagem.
        # Use apenas identidade explicita ou sinais do turno; preserve o chat curto avulso.
        return bool(request.headers.get("x-session-id", "").strip()
                    or info.est_prompt_tokens >= 8192
                    or any(msg.get("role") == "tool" or msg.get("tool_calls")
                           for msg in info.messages))

    def _log_admission_refusal(self, product, prio, req_id, reason, started, timeout, seat_cap):
        opaque = hashlib.sha256(req_id.encode()).hexdigest()[:16]
        log.info("scheduler admission refused id=%s product=%s lane=%s reason=%s "
                 "timeout_s=%s seat_cap_s=%s elapsed_s=%.3f", opaque, product,
                 prio.name, reason, timeout, seat_cap, self.clock.now() - started)

    def _scheduled_queue_budget(self, product, is_low, on_demand_wait):
        if product != "qwen4" or not is_low:
            return on_demand_wait
        settings = self.cfg.settings
        budget = settings.units.scheduler.qwen4_agentic_queue_s
        if not budget:
            return on_demand_wait
        baseline = settings.queue_timeout_s if on_demand_wait is None else on_demand_wait
        return max(baseline, budget)

    def _seat_timeout(self, st, info) -> float | None:
        """t2720/P3: prazo de espera por um assento (`None` = o de hoje, `queue_timeout_s`).

        So' muda alguma coisa com `settings.admission_by_seat` ligada: ai' o prazo e' o menor
        entre o de hoje e o teto derivado do custo real (`SeatBook.admit_timeout`).
        """
        seats = self._seat_book()
        if seats is None:
            return None
        return seats.admit_timeout(st, info, None)

    def _fallback_product(self, pedido: str | None) -> str:
        """F-421/t2523: primeiro produto de fallback que o setup ATIVO serve ('' = nenhum).

        Leitura pura da config (`units.products.<p>.fallback_products`) contra as placas
        montadas (`scheduler.serves_product`): nao troca setup, nao toca em sessao nem em
        `np`. Quem nao tem fallback declarado (todo produto de hoje) recebe '' e o 503 de
        `setup_unavailable` de antes.
        """
        if not pedido or self.units is None or self.scheduler is None:
            return ""
        # `getattr`: o caminho de admissao tambem roda com `units` duck-typed em teste
        # (SimpleNamespace) e um pool sem o metodo nao tem fallback — nunca um AttributeError
        # no meio da admissao.
        lista = getattr(self.units, "fallback_products", None)
        if not callable(lista):
            return ""
        for candidato in lista(pedido):
            if self.scheduler.serves_product(candidato):
                return candidato
        return ""

    async def _await_on_demand_warmup(self, product: str, warm: int) -> int | None:
        """F-815: segura um pedido SEM streaming enquanto a troca `hold: false` corre.

        Teto = `settings.wait_stream_s` (o mesmo da espera in-band do streaming; 0 = desligado,
        comportamento da t2317). A cada passo re-consulta `_on_demand_warmup`, que tambem
        renova a demanda (`note_demand`) — a troca continua acordada enquanto ha' cliente
        esperando. Devolve `None` quando o setup ativo passa a servir o produto (o pedido
        segue a admissao normal) ou o `Retry-After` atual se o teto estourar.
        """
        settings = getattr(getattr(self, "cfg", None), "settings", None)
        try:
            teto = float(getattr(settings, "wait_stream_s", 0) or 0)
        except (TypeError, ValueError):
            teto = 0.0
        if teto <= 0:
            return warm
        clock = getattr(self, "clock", None) or SYSTEM_CLOCK
        passo = 0.25
        fim = clock.now() + teto
        log.info("on_demand: pedido sem streaming de %s espera a troca (teto %.0fs)",
                 product, teto)
        while True:
            resta = fim - clock.now()
            if resta <= 0:
                log.info("on_demand: teto de %.0fs estourado esperando %s; 503 Retry-After %s",
                         teto, product, warm)
                return warm
            await clock.sleep(min(passo, resta))
            atual = self._on_demand_warmup(product)
            if atual is None:
                return None
            warm = atual

    async def _chat_scheduled(self, request, raw, body, info, *, is_low: bool = False):
        """Roteamento pelo GlobalScheduler (R0): fila global por sessao e migracao v4."""
        ctx = key_binding.bind_request(self, request, info)
        # `QueueTimeout` ja' vem do topo do modulo; os tres tipos da fila global vem do
        # `scheduler/` **nesta funcao** (import tardio, como no `app.py` historico) —
        # excecao declarada da regra N3, ver `tests/test_import_boundaries.py`.
        # t2720: `BackpressureReject`/`QueueTimeoutError` passaram para o despacho
        # (`_dispatch_scheduled`), que e' quem trata a recusa agora; aqui fica a prioridade.
        from ..scheduler import Priority
        product = (self.units.product_of(info.model) if self.units is not None else None) or (
            next(iter(self.cfg.settings.units.products), "27b")
        )
        # t2839: DEGRAU DE CONTEXTO do MESMO alias. Um pedido que nao cabe no preset padrao do
        # produto (`ctx` por slot do padrao) e' servido pelo preset LONGO declarado em
        # `products.<p>.preset_overflow` — o cliente continua pedindo o nome de sempre e o pool
        # escolhe o perfil pelo tamanho. A resolucao e' UM passo, aqui, antes de setup/placa:
        # daqui para frente e' um pedido normal do produto do preset longo, e o perfil
        # `on_demand` DELE faz a troca (`hold`) e devolve o parque pela ociosidade (t2826).
        # Sem o bloco declarado nada muda: pedido grande segue com o `503 ctx_insufficient`
        # imediato da t2689 (`CtxUnreachable`).
        _overflow = getattr(self.units, "preset_overflow", None)
        if _overflow is not None and product:
            alvo = _overflow(product, info.est_prompt_tokens + info.max_tokens)
            if alvo:
                log.info("scheduler: %r (produto %s) com %d tokens passa do preset padrao; "
                         "servindo pelo preset longo %s",
                         info.model, product,
                         info.est_prompt_tokens + info.max_tokens, alvo)
                if self.metrics is not None:
                    self.metrics._safe(self.metrics.preset_overflow, product, alvo)
                product = alvo
        # t2689: PSEUDO-produto `any_loaded` (ex.: `local/quick`, o auxiliar de aprovacao do
        # Hermes smart). Nao tem placa: resolve AQUI para o produto da placa mais ociosa que
        # JA ESTEJA CARREGADA no setup ativo. Assim o pedido nasce servido — nao entra na fila
        # de um produto ausente (`hold` = espera) e nao vira demanda de `on_demand` (o gatilho
        # do `on-demand-back` que derrubou a sessao de Inkling em 04/12). Sem placa carregada:
        # 503 imediato com motivo, nunca espera por troca de setup.
        _is_any = getattr(self.units, "is_any_loaded", None)
        if (self.units is not None and self.scheduler is not None and _is_any is not None
                and _is_any(product)):
            escolhido = self.scheduler.least_busy_loaded(info.est_prompt_tokens, info.max_tokens)
            if not escolhido:
                if self.metrics is not None:
                    self.metrics.request(info.model or product, "no_loaded_board", 0.0)
                return web.json_response(
                    {"error": {"message": (
                        f"{info.model or product}: nenhum modelo CARREGADO no setup ativo "
                        f"{self.scheduler.setup!r} aceita este pedido "
                        f"({info.est_prompt_tokens + info.max_tokens} tokens); "
                        f"este alias nao troca setup")}},
                    status=503, headers={"Retry-After": "5",
                                         "X-Pool-Reason": "no_loaded_board"},
                )
            product = escolhido
        raw_hdr = request.headers.get("x-session-id") or ""
        session_id = (
            (key_binding.bound_header(ctx, raw_hdr) if raw_hdr else "")
            or self.sessions.sid(info)
            or (info.chain[0] if info.chain else f"anon-{uuid.uuid4().hex[:12]}")
        )
        # t2401 item 1: a sessao que o scheduler conhece (inclui o fallback anonimo) tambem
        # vai ao request-log — inclusive nas linhas de 503, que saem antes da admissao.
        request_log.session(request, session_id)
        sessions = getattr(self, "sessions", None)
        conv_sid = sessions.sid(info) if sessions is not None else None
        AdmissionMixin._note_private(         # pela classe: ha' App duble sem o mixin
            self, request, session_id, conv_sid, private=getattr(info, "no_kv_persist", False),
            durable=bool(request.headers.get("x-session-id") or getattr(info, "chain", None)),
            info=info)
        # t2160: modelo que NAO EXISTE no setup ativo (ex.: 35B pedido em S-AG) e recusado
        # na hora com erro claro + Retry-After, em vez de esperar o timeout da fila global e
        # devolver "timeout na fila". A sessao do modelo que saiu do parque termina o turno
        # (dreno) e o proximo turno leva este 503; o KV dela fica no cofre ate o TTL.
        # t2198/P1: EXCECAO — produto do par `units.on_demand` (ex.: `flashnext` em S-MIX)
        # nao e recusado: espera na fila global enquanto o scheduler troca o setup e volta
        # sozinho. Quem nao e do par continua levando o 503 imediato de antes.
        # Observe native tickets before probing health or attempting handoffs.
        # t2275: read locally so a pool without scheduler (or with the integration
        # off) never dereferences `None`; `enabled` is False without gpu_queue_sources.
        windows = getattr(self.scheduler, "gpu_windows", None)
        if windows is not None and windows.enabled:
            await windows.tick(product)
            if windows.active and product not in windows.available_products():
                # t2318 (adendo do dono): o pedido que DISPARA o deslocamento espera a
                # troca em fila (segundos de load) em vez de tomar 503 na cara. Sem plano
                # possivel, 503 com o ETA da janela continua sendo a resposta certa.
                if not windows.hold_ok(product):
                    # t2395 (F-051 sug. 4): o 503 diz o motivo REAL da placa
                    # (`absent (engine_not_on_gpu)` era mascarado por "janela gpu-run" na
                    # t2393 §4) e o mesmo motivo vai no `X-Pool-Reason`.
                    refuse = self.scheduler.window_unavailable(product)
                    return web.json_response(
                        {"error": {"message": str(refuse)}},
                        status=503, headers={"Retry-After": str(refuse.retry_after_s),
                                             "X-Pool-Reason": refuse.reason or "gpu_window"})
        on_demand_wait = self._on_demand_wait_s(product)
        # t2317: perfil `hold: false` (produto `inkling`) NAO segura o cliente na fila: o pool
        # registra a demanda (a troca de setup corre em segundo plano) e responde 503 com o
        # `Retry-After` da troca. O cliente repete e encontra o setup pronto — melhor que
        # 5-10 min de conexao aberta esperando o parque tirar a producao da 3090.
        if on_demand_wait is None and self.scheduler is not None and product:
            warm = self._on_demand_warmup(product)
            if warm is not None and body.get("stream") is not True:
                # F-815: sem streaming o cliente nao ve' o 200 antecipado da espera in-band
                # e, sem retry proprio, falhava 100% numa troca. Ele espera a troca aqui,
                # com o MESMO teto `wait_stream_s`; so' o teto estourado devolve o 503.
                warm = await self._await_on_demand_warmup(product, warm)
            if warm is not None:
                return web.json_response(
                    {"error": {"message": (
                        f"{product}: setup sob demanda subindo (troca em segundo plano); "
                        f"repita em {warm}s")}},
                    status=503, headers={"Retry-After": str(warm),
                                         "X-Pool-Reason": "gpu_window:setup_warmup"},
                )
        if (self.scheduler is not None and product and on_demand_wait is None
                and self.scheduler.switching is None
                and not self.scheduler.serves_product(product)):
            # F-421/t2523: produto pedido fora do setup ativo MAS com fallback declarado
            # (`local/aux`: 35b -> 27b fora do S-MIX). Aqui e' o unico ponto: a troca de
            # produto vale para ESTA chamada (nada de mexer em setup, sessao ou np). Sem
            # fallback servido, o 503 com motivo continua exatamente como antes.
            alvo = self._fallback_product(product)
            if alvo:
                log.info("scheduler: %r (produto %s) fora do setup %r; servindo no fallback "
                         "%s", info.model, product, self.scheduler.setup, alvo)
                if self.metrics is not None:
                    self.metrics._safe(self.metrics.scheduler_product_fallback, product, alvo)
                product = alvo
            else:
                modes = ", ".join(self.scheduler.setup_modes())
                # F-416/t2578: a recusa e' a unica evidencia de demanda de um produto que o
                # setup ativo (modo de sobrecarga) perdeu — o `LoadSwitch` conta e volta.
                self.scheduler.note_absent_demand(product)
                return web.json_response(
                    {"error": {"message": (
                        f"modelo {info.model!r} (produto {product}) nao existe no setup ativo "
                        f"{self.scheduler.setup!r}; setups disponiveis: {modes}. "
                        f"Troque o setup com POST /pool/setup {{\"setup\": ...}} e repita.")}},
                    status=503, headers={"Retry-After": "30",
                                         "X-Pool-Reason": "setup_unavailable"},
                )
        await self._probe(info, body)
        if self.testjobs is not None and not (windows is not None and windows.active):
            candidates = {st.cfg.name for st in self.pool._eligible(info, set())}
            candidates.update(
                name for name, b in self.scheduler.boards.items()
                if name in self.pool.states and b.product == product
            )
            tj_exclude, tj_resp = await self.testjobs.prod_gate(info, candidates)
            if tj_resp is not None:
                return tj_resp
        else:
            tj_exclude = set()
        if self.swap35.active:
            await self.swap35.wait_free(info)
        protected = bool(getattr(info, "no_kv_persist", False) or key_binding.session_private(
            self.kv_privacy, info, self.sessions.sid(info), session_id))
        if not is_low and not protected and not (windows is not None and windows.active):
            # S15: ordem unica dos planejadores de handoff (`routing/handoff_chain.py`).
            handoff_resp = await self.handoff_chain.attempt(request, raw, body, info)
            if handoff_resp is not None:
                return handoff_resp
        agentic = self._scheduled_agentic(request, info, product, is_low)
        prio = Priority.AGENTIC_BATCH if agentic else Priority.INTERACTIVE
        pd_classe = _pd_lote_models(getattr(self, "cfg", None)).get(info.model) or (
            "lote" if prio != Priority.INTERACTIVE else "interativo")
        req_id = (request.headers.get("x-request-id") or "").strip() or None
        # L1/t2877: espera in-band. Abre AQUI (depois dos handoffs, que podem responder com o
        # proprio stream) e so' com `stream: true` + `settings.wait_stream_s > 0`: a tarefa
        # dorme `wait_stream_after_s` e, se a admissao nao saiu, abre o 200 e publica a
        # posicao/troca. Com a flag desligada isto e' `None` e o caminho e' o de hoje.
        waiter = self._wait_stream_begin(request, body, product=product)
        if waiter is not None:
            req_id = req_id or waiter.request_id
        # F-999: id opaco do scheduler; `submit` gera UUID quando nao ha cabecalho.
        # Nao ha' tentativa 2 aqui: cada nome de request e' utilizado uma unica vez.
        log_id = req_id or uuid.uuid4().hex
        request_log.request_id(request, log_id)
        # F-999: reserva REAL de saida lida do RequestInfo (max_tokens do cliente/default
        # da config), no ponto em que o scheduler tambem a usa para admissao.
        request_log.reserve_tokens(request, info.max_tokens)
        request_log.attempt(request, 1)
        # t2720/F-591 (P3 da auditoria TRT-LLM): admissao por ASSENTO. Duas coisas mudam com
        # `settings.admission_by_seat` ligada — e nenhuma delas com a flag no default:
        #   1. o prazo de espera por um assento passa a ser o MENOR entre o de hoje e o teto
        #      derivado do custo real (`SeatBook.admit_timeout`);
        #   2. `503 kv_capacity_error` do engine vira **assento perdido** (metrica) e, quando
        #      existe espera viavel dentro do teto, ganha UMA retentativa (outro backend).
        # Sem espera viavel a resposta de hoje continua sendo a resposta certa.
        seats = self._seat_book()
        tentativas = seats.max_attempts() if seats is not None else 1
        inicio = self.clock.now()
        exclude = set(tj_exclude)
        # 1b. o prazo da FILA GLOBAL tambem passa pelo teto derivado: esperar mais que o custo
        #     de servir o pedido nao paga (P3: "o teto de espera e' derivado do custo de
        #     infraestrutura", nao arbitrado). O prazo de `units.on_demand` continua sendo um
        #     teto proprio (t2198/P1: produto que espera troca automatica de setup precisa de
        #     prazo maior que o timeout interativo, senao o turno morre no meio de uma troca de
        #     ~300 s), e o MENOR vence.
        prazo_fila = self._scheduled_queue_budget(product, agentic, on_demand_wait)
        teto = None
        if seats is not None:
            teto = seats.ceiling_for_pool(self.pool, info, exclude)
            if teto is not None:
                prazo_fila = teto if prazo_fila is None else min(float(prazo_fila), teto)
        for tentativa in range(tentativas):
            resposta, recusado = await self._dispatch_scheduled(
                request, raw, body, info, product=product, session_id=session_id,
                prio=prio, req_id=req_id, exclude=exclude,
                on_demand_wait=prazo_fila, protected=protected, seats=seats,
                started=inicio, seat_cap=teto, log_id=log_id, pd_classe=pd_classe)
            if not recusado or tentativa + 1 >= tentativas:
                return resposta
            # Assento perdido: o engine recusou por capacidade. Espera viavel = existe
            # backend elegivel com assento livre ou fila estimada dentro do teto derivado.
            st_rec = self.pool.states.get(recusado)
            gasto = self.clock.now() - inicio
            espera = seats.estimate_wait_s(self.pool, info, exclude | {recusado}) \
                if seats is not None else None
            # Sem backend alternativo elegivel (`espera is None`) nao existe espera viavel: o
            # assento que acabou de recusar nao e' destino de retentativa (a recusa e' do
            # PEDIDO contra aquela engine, nao um vaozinho que se resolve em segundos).
            if (seats is None or st_rec is None or espera is None
                    or not seats.viable(st_rec, info, espera, spent_s=gasto)):
                return resposta       # sem espera viavel: a recusa do engine e' o resultado
            seats.note_wait(recusado, gasto, "refused")
            log.info("assento: %s recusou %r (%d/%d tokens) por capacidade; espera estimada "
                     "%s <= teto (%.1fs gastos) -> 1 retentativa sem ele", recusado,
                     info.model, info.est_prompt_tokens, info.max_tokens,
                     "n/d" if espera is None else f"{espera:.1f}s", gasto)
            exclude = exclude | {recusado}
        return resposta

    async def _pd_before_prefill(self, st, info) -> None:
        pd = getattr(getattr(getattr(self, "cfg", None), "settings", None), "pd", None)
        if pd is None or not getattr(pd, "enabled", False) or getattr(pd, "mode", "off") != "auto":
            return
        await self.pd.ensure_pd_before_prefill(st, getattr(info, "est_prompt_tokens", 0))

    async def _dispatch_scheduled(self, request, raw, body, info, *, product, session_id,
                                  prio, req_id, exclude, on_demand_wait, protected, seats,
                                  started, seat_cap, log_id, pd_classe="interativo"):
        """Um despacho pelo `GlobalScheduler`: submit -> acquire -> forward (t2720/P3).

        Devolve `(resposta, backend_recusado)`; `backend_recusado` nao vazio = a engine
        respondeu `503 kv_capacity_error` com a admissao por assento LIGADA e ainda cabe uma
        tentativa — quem decide se ela vale e' o chamador (`_chat_scheduled`), que conhece o
        teto derivado do custo real. Com a flag desligada este metodo e' o caminho de sempre,
        linha por linha.
        """
        from ..scheduler import BackpressureReject, QueueTimeoutError
        defer_private = getattr(info, "_private_pending", None) is not None
        try:
            lease = await self.scheduler.submit(
                session_id, product, info.est_prompt_tokens, info.max_tokens,
                priority=prio, request_id=req_id, exclude=exclude,
                no_kv_persist=protected, require_cache_n=True,
                timeout_s=on_demand_wait, defer_private_mark=defer_private,
            )
        except ValueError as exc:
            return web.json_response({"error": {"message": str(exc)}}, status=409), ""
        except (BackpressureReject, QueueTimeoutError) as exc:
            # t2395 (F-051 sug. 4): o motivo real da recusa vai no corpo (que ja o traz,
            # ex. `sessoes virtuais: park_failed`) **e** no header `X-Pool-Reason`.
            why = getattr(exc, "reason", "") or (
                "queue_timeout" if isinstance(exc, QueueTimeoutError) else "admission_refused")
            cfg = self.cfg.settings.units.scheduler
            timeout = on_demand_wait if on_demand_wait is not None else (
                cfg.batch_timeout_s if prio.name == "AGENTIC_BATCH" else cfg.interactive_timeout_s)
            self._log_admission_refusal(product, prio, log_id, why, started, timeout, seat_cap)
            return web.json_response(
                {"error": {"message": f"pool indisponivel: {exc}"}},
                status=503,
                headers={"Retry-After": str(getattr(exc, "retry_after_s", 5)),
                         "X-Pool-Reason": str(why)},
            ), ""
        try:
            st = self.pool.states[lease.board]
            # t2409 (t2401 sug. 4): a residencia DEPOIS do despacho (`_finalize_dispatch` ja rodou
            # dentro do `submit`: despejo/restore decididos). `slot_state` (admissao) + este campo
            # provam na propria linha se um `host` virou `vram` com restore.
            request_log.slot_state_after(request, self._virtual_residency(session_id))
            reason = (
                "scheduler_migrated" if lease.migrated
                else ("scheduler_affinity" if lease.cache_reuse_tokens > 0 else "scheduler")
            )
            # F-999: observa o slot/epoch reais do board no instante do despacho. Leitura
            # pura, best-effort; sem epoch conhecida os campos ficam `None` explicitos.
            # Nao e' inferida de nome de engine/backend nem de prompt.
            board = getattr(self.scheduler, "boards", {}).get(st.cfg.name)
            if board is not None:
                request_log.slot_epoch(request, lease.slot,
                                       getattr(board, "engine_epoch", None))
                request_log.board_epoch(request, getattr(board, "engine_epoch", None))
            # F-999: cache_reuse_tokens e' o reuso MEDIDO pelo escalonador (slot proprio,
            # migracao v4 ou cofre); 0 e' medicao real de frio, nao ausencia de probe.
            request_log.cache_reuse_tokens(request, lease.cache_reuse_tokens)
            mode_lease = None
            if st.modes is not None:
                try:
                    mode_lease = await st.modes.enter(lease.model or st.modes.resolve(info.model))
                except ModelUnavailable as exc:
                    self.metrics.request(st.cfg.name, "model_unavailable", 0.0)
                    lease.release()
                    return web.json_response(
                        {"error": {"message": f"pool indisponivel: {exc}"}},
                        status=503,
                        headers={"Retry-After": "5",
                                 "X-Pool-Reason": "model_unavailable"},
                    ), ""
        except BaseException:
            lease.release()
            raise
        st.queued += 1
        espera0 = self.clock.now()
        try:
            permit_wait = self._permit_wait_s(st, lease)
            permit_cap = seats.admit_timeout(st, info, None) if seats is not None else None
            permit_timeout = (seats.admit_timeout(st, info, permit_wait)
                              if seats is not None else permit_wait)
            await self._pd_before_prefill(st, info)
            permit = await self.pool.acquire(st, priority=request.get(PRIORITY_KEY),
                                    timeout_s=permit_timeout, classe=pd_classe)
        except BaseException as exc:
            if mode_lease is not None:
                mode_lease.release()
            lease.release()
            if isinstance(exc, QueueTimeout):
                self._log_admission_refusal(product, prio, log_id, "queue_timeout",
                                            started, permit_timeout, permit_cap)
                if seats is not None:
                    seats.note_wait(st.cfg.name, self.clock.now() - espera0, "timeout")
                self.metrics.request(st.cfg.name, "queue_timeout", self.cfg.settings.queue_timeout_s)
                return web.json_response(
                    {"error": {"message": f"fila de {st.cfg.name} esgotada"}},
                    status=503,
                    headers={"Retry-After": "5",
                             "X-Pool-Reason": "queue_timeout"},
                ), ""
            raise
        if seats is not None:
            # So' conta ESPERA de verdade: o assento livre na hora nao e' espera (senao
            # `pool_seat_wait_seconds_count` viraria o total de pedidos e a serie perderia
            # o unico significado que ela tem).
            espera = self.clock.now() - espera0
            if espera >= 0.001:
                seats.note_wait(st.cfg.name, espera, "ok")
        # L1/t2877: admissao concluida — o emissor de espera para aqui (sincrono) e o
        # `_forward` espera a tarefa antes do primeiro chunk do engine.
        self._wait_stream_admit(request)
        st.slot_busy.add(lease.slot)
        t0 = self.clock.now()
        status, ok = "error", False
        turn_owned = False

        def release_owned(final_status, final_ok):
            held, leases = [permit], ([mode_lease] if mode_lease is not None else [])
            if self.tiers or self.contention.enabled():
                self.contention.retain_pending(st, held, leases)
            if held:
                st.slot_busy.discard(lease.slot)
            for item in leases:
                item.release()
            dt = self.clock.now() - t0
            for item in held:
                self.pool.release(item, dt if final_ok else None)
            lease.release()
            self.metrics.request(st.cfg.name, final_status, dt)

        try:
            dirty_slots = [
                k for k in dict.fromkeys([lease.slot, *list(st.slot_dirty)])
                if k == lease.slot or k not in st.slot_busy
            ]
            if dirty_slots:
                await self._flush_dirty(st, dirty_slots)
            self.metrics.decision(st.cfg.name, reason)
            payload_dict = slot_payload(body, slot=lease.slot,
                                        reuse_tokens=lease.cache_reuse_tokens,
                                        slot_pick=getattr(st.cfg, "slot_pick", "proxy"))
            if st.cfg.router and lease.model:
                payload_dict["model"] = lease.model
            payload = json.dumps(payload_dict, ensure_ascii=False).encode()
            self._apply_private_pending(info)   # P-012: submit aceitou o pedido; vai ao motor
            resp, status, cache_n = await self._forward(request, st, reason, payload)
            ok = True
            ok_2xx = str(status).startswith("2")
            if lease.migrated:
                self.scheduler.confirm_migration(lease, cache_n, ok=ok_2xx)
            request_log.migration_econ(request, getattr(lease, "econ_decision", None))
            if ok_2xx:
                # t2616/C12: se a sessao perdeu o KV numa migracao fria e este e' o turno que
                # volta, marca o request: o `timings.prompt_ms` dele vira
                # `pool_scheduler_cold_s_paid_seconds_total` (o preco real do frio).
                perda = self.scheduler.take_cold_lost(session_id)
                if perda:
                    request_log.cold(request, perda.get("reason") or "cold_fallback",
                                     backend=st.cfg.name, product=perda.get("product"))
                self.pool.record_affinity(info, st.cfg.name)
                st.slot_sid[lease.slot] = session_id
                st.slot_seq += 1
                st.slot_used[lease.slot] = st.slot_seq
                if not info.no_kv_persist and not protected:
                    response_complete = bool(
                        getattr(request, 'get', lambda *a: None)('pool_response_complete'))
                    response_started = bool(
                        getattr(request, 'get', lambda *a: None)('pool_response_started'))
                    if not (response_started and not response_complete):
                        decode = (request_log.generation_tokens(request)
                                  if product == "qwen4" and not protected
                                  and self.cfg.settings.units.scheduler.qwen4_observed_decode else None)
                        if decode is None:
                            total_tokens = info.est_prompt_tokens + info.max_tokens
                        else:
                            self.scheduler.note_turn_decode(lease, decode)
                            total_tokens = info.est_prompt_tokens + decode
                        turn_status, turn_ok = status, ok

                        async def _turn_save():
                            try:
                                await self.scheduler.complete_turn(lease, total_tokens)
                            finally:
                                release_owned(turn_status, turn_ok)

                        turn_task = asyncio.create_task(_turn_save())
                        turn_owned = True
                        tracker = getattr(getattr(self, 'contention', None), 'postsaves', None)
                        track_turn = getattr(tracker, 'track_turn', None)
                        if track_turn is not None:
                            track_turn(turn_task)
                        if response_complete:
                            await asyncio.shield(turn_task)
                        else:
                            await turn_task
            return resp, ""
        except KvCapacity as exc:
            ok = True
            status = "kv_capacity"
            if lease.migrated:
                self.scheduler.confirm_migration(lease, None, ok=False)
            if seats is not None:
                # t2720: o 503 do engine e' assento PERDIDO, nao erro do cliente — o contador
                # existe mesmo sem retentativa (a flag decide so' o que fazer com ele).
                seats.note_lost(st.cfg.name)
                if seats.enabled:
                    return exc.resp, st.cfg.name
            return exc.resp, ""
        except UpstreamDown as exc:
            self.pool.mark_failure(st, hard=True, reason="upstream_down")
            if lease.migrated:
                self.scheduler.confirm_migration(lease, None, ok=False)
            return web.json_response(
                {"error": {"message": f"pool indisponivel: {exc}"}},
                status=503,
                headers={"Retry-After": "5",
                         "X-Pool-Reason": "upstream_error"},
            ), ""
        except asyncio.CancelledError:
            status = "client_cancel"
            raise
        finally:
            if not turn_owned:
                release_owned(status, ok)

    async def _chat_ready(self, request, raw, body, info):
        ctx = key_binding.bind_request(self, request, info)
        is_low = request.headers.get(self.cfg.settings.low_priority_header, "").lower() == "low"
        pd_classe = _pd_lote_models(getattr(self, "cfg", None)).get(info.model) or "interativo"
        # F-999: reserva REAL de saida lida do RequestInfo (max_tokens do cliente/default
        # da config), no ponto em que o scheduler tambem a usa para admissao. O id ja' foi
        # registrado na borda HTTP (ou no wait_stream quando o pool gera o UUID); aqui nao
        # se reescreve: um cabecalho ausente nao pode apagar o id interno ja' medido.
        request_log.reserve_tokens(request, info.max_tokens)
        # No caminho agendado a mesma medicao e' gravada de novo (escrita idempotente
        # do mesmo valor); nos caminhos low/direto esta e' a unica gravacao.
        if self.scheduler is not None:
            return await self._chat_scheduled(request, raw, body, info, is_low=is_low)
        if is_low:
            return await self._chat_low(request, raw, body, info)
        await self._probe(info, body)
        if self.testjobs is not None:
            # placa cedida a um job de teste: cede agora, roteia para a outra placa ou 503 com
            # Retry-After (D2). Sem job rodando isto e uma leitura de dicionario.
            candidates = {st.cfg.name for st in self.pool._eligible(info, set())}
            tj_exclude, tj_resp = await self.testjobs.prod_gate(info, candidates)
            if tj_resp is not None:
                return tj_resp
        else:
            tj_exclude = set()
        if self.swap35.active:
            # pedido que nao e o 35B espera a janela na fila curta, sem forcar troca de modo
            await self.swap35.wait_free(info)
        raw_hdr = request.headers.get('x-session-id') or ''
        hdr_eff = key_binding.bound_header(ctx, raw_hdr) if raw_hdr else ''
        protected = (getattr(info, 'no_kv_persist', False)
                     or request.headers.get('x-no-kv-persist') == '1'
                     or key_binding.session_private(
                         self.kv_privacy, info, self.sessions.sid(info),
                         hdr_eff or self.sessions.sid(info)))
        handoff_resp = None
        if not protected:
            # S15: a ordem (contention -> cold -> swap35) mora num dono so':
            # `routing/handoff_chain.py`. A cadeia le os planejadores do `App` na hora, entao
            # um duplo trocado pelo teste continua valendo.
            handoff_resp = await self.handoff_chain.attempt(request, raw, body, info)
        if handoff_resp is not None:
            return handoff_resp
        # L1/t2877: espera in-band (gated a `stream: true` + `wait_stream_s > 0`). Fica depois
        # dos handoffs (que devolvem stream proprio) e antes do laco que espera backend/slot.
        self._wait_stream_begin(request, body)
        exclude: set[str] = set(tj_exclude)
        spilled = False
        kv_orig = None
        last_err = "sem backend elegivel"
        dirty_deadline = self.clock.now() + self._dirty_wait(None)
        for _ in range(self.cfg.settings.max_attempts + 1):
            dec = self.pool.route(info, exclude)
            if dec is None:
                # t1856: backend fora do roteamento SO por KV sujo (save/writer pendente ou fence)
                # nao vira 503 imediato: espera o writer terminar (ou a prova de reinicio liberar o
                # fence) ate `dirty_wait_s`.
                # Maintenance-only lack of capacity waits for resume/TTL, not a 503.
                deadline = self.clock.now() + self.cfg.settings.queue_timeout_s
                while dec is None and any(st.paused for st in self.pool.states.values()) and self.clock.now() < deadline:
                    await self.clock.sleep(.05)
                    dec = self.pool.route(info, exclude)
                if dec is None:
                    dec = await self._route_dirty_backpressure(info, exclude, dirty_deadline)
            if dec is None:
                break
            st, reason = dec
            self.metrics.decision(st.cfg.name, reason)
            self._note_affinity(info, st)
            lease = None
            if st.modes is not None:
                # demanda e espera pelo modo ANTES de ocupar um slot: com np pequeno, quem espera o
                # modelo segurando o slot impede os outros pedidos de registrarem demanda (sem troca)
                try:
                    lease = await st.modes.enter(st.modes.resolve(info.model))
                except ModelUnavailable as e:
                    last_err = str(e)
                    exclude.add(st.cfg.name)
                    self.metrics.request(st.cfg.name, "model_unavailable", 0.0)
                    continue
                finally:
                    # acquire() consumes the route reservation only after a successful mode wait.
                    if lease is None:
                        st.queued -= 1
            try:
                # t2720/P3: com a admissao por assento ligada, a espera por um slot tem o teto
                # derivado do custo real (None = prazo de hoje, `queue_timeout_s`).
                await self._pd_before_prefill(st, info)
                permit = await self.pool.acquire(st, priority=request.get(PRIORITY_KEY),
                                                 timeout_s=self._seat_timeout(st, info), classe=pd_classe)
                # L1/t2877: saiu o slot — o emissor de espera para antes do primeiro chunk.
                self._wait_stream_admit(request)
            except asyncio.CancelledError:
                if lease is not None:
                    lease.release()
                raise
            except QueueTimeout:
                if lease is not None:
                    lease.release()
                    lease = None
                if st.paused:
                    exclude.add(st.cfg.name)
                    continue
                last_err = f"fila de {st.cfg.name} esgotada"
                self.metrics.request(st.cfg.name, "queue_timeout", self.cfg.settings.queue_timeout_s)
                if spilled or st.cfg.overflow:
                    break
                spilled = True
                dec = self.pool.spill_target(info, exclude)
                if dec is None:
                    break
                st, reason = dec
                self.metrics.decision(st.cfg.name, reason)
                try:
                    await self._pd_before_prefill(st, info)
                    permit = await self.pool.acquire(st, priority=request.get(PRIORITY_KEY),
                                                     timeout_s=self._seat_timeout(st, info), classe=pd_classe)
                except QueueTimeout:
                    self.metrics.request(st.cfg.name, "queue_timeout", self.cfg.settings.queue_timeout_s)
                    break
                self._wait_stream_admit(request)
            t0 = self.clock.now()
            status, ok = "error", False
            hot_slot, detached = None, None
            try:
                hot_slot = self.contention.reserve_slot(st, body, info)
                if hot_slot is not None:
                    await self._flush_dirty(st, [hot_slot])
                payload = self._with_slot(raw, body, info, st)
                if hot_slot is not None:
                    payload = json.dumps({**json.loads(payload), "id_slot": hot_slot,
                                          "cache_prompt": True}).encode()
                if lease is not None:
                    payload = self._with_model(payload, body, st.modes.resolve(info.model))
                await self._flush_dirty(st, [k for k in list(st.slot_dirty) if k not in st.slot_busy])
                self._apply_private_pending(info)   # P-012: pedido aceito; vai ao motor
                resp, status, cache_n = await self._forward(request, st, reason, payload)
                ok = True
                if status.startswith("2"):
                    self.pool.record_affinity(info, st.cfg.name)
                    self.metrics.affinity_result(st.cfg.name, info.reuse.get(st.cfg.name, 0), cache_n)
                    if hot_slot is not None:
                        detached = await self.contention.postsaves.defer(
                            request, resp, st, info, hot_slot,
                            lambda st=st, slot=hot_slot, lease=lease, t=t0, status=status, ok=ok,
                                   pc=pd_classe, permit=permit:
                            self._foreground_release(st, slot, lease, t, status, ok, pc, permit))
                if st.cfg.np == 1:
                    st.slot_sid = {0: self.sessions.sid(info)}
                elif hot_slot is not None:
                    # t1843: o proxy fixou o slot (contention.reserve_slot) -> sabe quem o ocupa;
                    # sem registrar, o turno seguinte caia no LRU e trocava de slot (prefill repetido).
                    sid = self.sessions.sid(info)
                    if sid is not None:
                        st.slot_sid[hot_slot] = sid
                else:
                    st.slot_sid.clear()   # nao sabemos qual slot o primeiro plano usou
                return resp
            except KvCapacity as e:
                ok = True
                status = "kv_capacity"
                # t2720/P3: `503 kv_capacity_error` = assento PERDIDO (metrica), nao erro do
                # cliente. A retentativa unica em outro backend e' a de hoje; sem espera viavel
                # (`kv_orig` ja' preenchido) a resposta original do engine volta intacta.
                seats = self._seat_book()
                if seats is not None:
                    seats.note_lost(st.cfg.name)
                if kv_orig is not None:
                    return kv_orig
                kv_orig = e.resp    # uma unica tentativa em outro backend; sem mark_failure
                exclude.add(st.cfg.name)
                continue
            except ModelUnavailable as e:
                last_err = str(e)
                exclude.add(st.cfg.name)
                status = "model_unavailable"
                continue
            except UpstreamDown as e:
                last_err = str(e)
                self.pool.mark_failure(st, hard=True, reason="upstream_down")
                exclude.add(st.cfg.name)
                status = "connect_error"
                continue
            except asyncio.CancelledError:
                status = "client_cancel"
                raise
            finally:
                if not detached:
                    self._foreground_release(st, hot_slot, lease, t0, status, ok, pd_classe, permit)
        if kv_orig is not None:
            return kv_orig
        return web.json_response({"error": {"message": f"pool indisponivel: {last_err}"}}, status=503,
                                 headers={"Retry-After": "5",
                                          "X-Pool-Reason": "upstream_error"})

    def _foreground_release(self, st, slot, lease, t0, status, ok, classe="interativo", permit=None):
        held = [permit if permit is not None else self.pool.new_permit(st, classe)]
        leases = [lease] if lease is not None else []
        if slot is not None:
            self.contention.retain_pending(st, held, leases)
            if held:
                st.slot_busy.discard(slot)
            st.slot_seq += 1
            st.slot_used[slot] = st.slot_seq
        for item in leases:
            item.release()
        dt = self.clock.now() - t0
        for item in held:
            self.pool.release(item, dt if ok else None)
        self.metrics.request(st.cfg.name, status, dt)
