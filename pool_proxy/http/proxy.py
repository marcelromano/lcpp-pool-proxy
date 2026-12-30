"""Repasse ao engine (RESTRUCTURE §4 S11) — o unico lugar que escreve a resposta do pool.

`ProxyMixin._forward` e' o que o `app.py` chamava assim: abre o POST ao engine, repassa o
corpo, trata SSE (`text/event-stream`), os cabecalhos `X-Pool-*`, `cache_n`/`handoff_cache`
e traduz falha de transporte em `UpstreamDown`/`KvCapacity`. Nada aqui decide rota nem
admissao: recebe `st`, `reason` e o corpo ja' montado.

`INFO_KEY` (o `web.RequestKey` do `RequestInfo`) mora aqui porque e' o modulo que o le no
momento do repasse; o `app.py` importa daqui. Como o `app.py` historico, este modulo usa o
logger `pool_proxy` (nome literal): as linhas de log movidas sao as mesmas.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re

import aiohttp
from aiohttp import web

from .. import key_binding
from ..engine import KvCapacity, EngineFail, UpstreamDown, auth_headers, slot_op_path
from ..obs import request_log
from ..routing.pool import BackendState
from ..routing.request_info import RequestInfo

log = logging.getLogger("pool_proxy")

# Cabecalhos nao repassados a montante. X-Conversation-Id faria a engine ignorar a
# desconexao do cliente (stream retomavel) e continuar gerando: ver doc 21.
DROP_REQ = {"x-pool-key-id", "host", "content-length", "authorization", "x-conversation-id", "connection",
            "transfer-encoding", "keep-alive", "te", "upgrade", "accept-encoding",
            # t2369: cabecalhos de origem sao consumidos pelo pool (request-log) e nao tem
            # significado para a engine; nao vao a montante.
            "x-park-campaign", "x-pool-model-group"}
DROP_RESP = {"content-length", "transfer-encoding", "connection", "keep-alive", "content-encoding"}

_CACHE_N = re.compile(rb'"cache_n"\s*:\s*(\d+)')
# t2369: `RequestInfo` do pedido (com o probe exp24) para o request-log no momento do forward.
INFO_KEY = web.RequestKey('pool_request_info', dict)


def _cache_n(tail: bytes) -> int | None:
    """Ultimo `timings.cache_n` do corpo/ultimo trecho SSE (so engines que o enviam)."""
    m = _CACHE_N.findall(tail)
    return int(m[-1]) if m else None


class ProxyMixin:

    async def _forward(self, request: web.Request, st: BackendState, reason: str, raw: bytes,
                       handoff_cache: int | None = None, retry_unavailable: bool = False,
                       path: str = "/v1/chat/completions"):
        payload = json.loads(raw)
        info = None
        hdr_sid = (request.headers.get('x-session-id') or '').strip()
        protected = request.headers.get('x-no-kv-persist') == '1'
        if path == '/v1/chat/completions':
            ctx = key_binding.context_for(self.cfg.settings, request.headers)
            info = RequestInfo.from_body(payload, self.cfg.settings, key_ctx=ctx)
            # P-014: com key_binding ligado o id do cabecalho e' o vinculado a chave (o mesmo
            # que a admissao grava em `slot_sid`); desligado, bound_header devolve o cru.
            hdr_eff = key_binding.bound_header(ctx, hdr_sid) if hdr_sid else ''
            conv_sid = self.sessions.sid(info)
            protected = protected or key_binding.session_private(
                self.kv_privacy, info, conv_sid, hdr_eff or conv_sid, extra_ids=(hdr_sid,))
            hdr_sid = hdr_eff
        request_sid = hdr_sid or (self.sessions.sid(info) if info is not None else None)
        if not request_sid and info is not None and getattr(info, 'chain', None):
            request_sid = info.chain[0]
        slot_raw = payload.get('id_slot')
        slot_int = slot_raw if type(slot_raw) is int and slot_raw >= 0 else None
        if slot_int is not None:
            had_mark = self.kv_privacy.slot(st.cfg.name, slot_int)
        else:
            had_mark = any(b == st.cfg.name for b, _s, *_ in self.kv_privacy.all_slot_marks())
        owner = (getattr(st, 'slot_sid', None) or {}).get(slot_int) if slot_int is not None else None
        owner_ok = bool(request_sid and owner is not None and str(owner) == str(request_sid))
        needs_no_cache = bool(had_mark and not owner_ok)
        if protected:
            # Unknown engine-selected slot: conservatively quarantine every slot
            # on this backend. Never guess which resident KV contains private data.
            slot = slot_int if slot_int is not None else '*'
            self.kv_privacy.mark('slot', f'{st.cfg.name}:{slot}')
            force_no_cache = needs_no_cache
        else:
            pre_erase_failed = False
            if slot_int is not None and had_mark:
                try:
                    await self.cold_handoff.req(st, "POST", slot_op_path("erase", slot_int), {})
                except Exception as exc:      # noqa: BLE001 - recusa nao vira 500
                    log.warning("pedido: erase pre-forward de %s/%s falhou (%s); "
                                "segue com cache_prompt=false",
                                st.cfg.name, slot_int, type(exc).__name__)
                    pre_erase_failed = True
            force_no_cache = bool(pre_erase_failed or needs_no_cache)
        if force_no_cache:
            payload["cache_prompt"] = False
            raw = json.dumps(payload, ensure_ascii=False).encode()
        hdrs = {k: v for k, v in request.headers.items() if k.lower() not in DROP_REQ}
        if protected:
            hdrs["x-no-kv-persist"] = "1"
        hdrs.update(auth_headers(st))
        hdrs["Content-Type"] = "application/json"
        # t2513/S19: o POST cru (SEM prazo proprio — herda o da sessao) e a traducao da falha
        # sao do cliente unico; a resposta volta VIVA porque o SSE e' lido aqui embaixo.
        try:
            up = await self.engine.chat(self.engine.target(st), raw, hdrs, path=path)
        except EngineFail as exc:
            # mesma mensagem de antes: "<backend>: <nome da excecao>"
            raise UpstreamDown(f"{st.cfg.name}: {exc.origin or exc.kind}") from None
        handoff_outcome = request_log.get_handoff(request)
        log.info("pedido: backend=%s motivo=%s handoff=%s", st.cfg.name, reason, handoff_outcome)
        request_log.backend(request, st.cfg.name, reason=reason, handoff=handoff_outcome)
        if path == '/v1/chat/completions':
            # t2369: o pedido foi aceito por este backend — grava o prefixo medido nele.
            self._record_prefix(request, request.get(INFO_KEY), st)
        out_h = {k: v for k, v in up.headers.items() if k.lower() not in DROP_RESP}
        out_h["X-Pool-Backend"] = st.cfg.name
        out_h["X-Pool-Reason"] = reason
        # t2405/F-055: quando a restore foi recusada ANTES de tentar (layout de estado), o turno
        # segue em cold prefill declarado: `<rota>+state_layout_mismatch`.
        cold = request_log.get_cold_prefill(request)
        if cold:
            out_h["X-Pool-Reason"] = f"{reason}+{cold}"
            out_h["X-Pool-Cold-Prefill"] = cold
        try:
            if up.status == 503 and "text/event-stream" not in up.headers.get("Content-Type", ""):
                data = await up.read()
                if handoff_cache is None and b"kv_capacity_error" in data:
                    self.metrics._safe(self.metrics.kv_refusal, "/v1/chat/completions")
                    raise KvCapacity(web.Response(status=503, body=data, headers=out_h))
            if retry_unavailable and up.status in (502, 503):
                # faixa low: engine recarregando ("Loading model") ou saindo de janela de GPU; o pedido espera de novo
                raise UpstreamDown(f"{st.cfg.name}: HTTP {up.status}")
            if handoff_cache is not None and up.status >= 400:
                from ..handoff import HandoffError
                raise HandoffError("decode HTTP error")
            if up.status == 501:
                # Fail-closed: recusa 501 (ex.: engine nao honra x-no-kv-persist)
                # nunca deve ser embrulhada em HTTP 200 SSE.
                data = await up.read()
                request_log.response(request, data)
                return web.Response(status=501, body=data, headers=out_h), "501", None
            if "text/event-stream" in up.headers.get("Content-Type", ""):
                # L1/t2877: se a espera in-band ja' abriu (200 + SSE de posicao), o MESMO
                # writer recebe os chunks do engine — nao ha' segundo `prepare`, nao ha'
                # reescrita de status e o cliente ve' um stream so'. Antes do primeiro chunk
                # do engine a tarefa emissora e' esperada (nenhuma escrita concorrente).
                await self._wait_stream_stop(request)
                waiter = self._wait_stream(request)
                if waiter is not None and waiter.response is not None:
                    resp = waiter.response
                else:
                    resp = web.StreamResponse(status=up.status, headers=out_h)
                    await resp.prepare(request)
                request[request_log.RESPONSE_STATUS_KEY] = resp.status
                request["pool_response_started"] = True
                tail = b""
                reqlog_sse = request_log.SSE(request)
                try:
                    async for chunk in up.content.iter_any():
                        reqlog_sse.feed(chunk)
                        tail = (tail + chunk)[-8192:]
                        await resp.write(chunk)
                    await resp.write_eof()
                    request['pool_response_complete'] = True
                except (ConnectionResetError, aiohttp.ClientConnectionError):
                    pass  # cliente saiu; o finally fecha a conexao a montante
                return resp, str(up.status), _cache_n(tail)
            try:
                data = await up.read()
            except (aiohttp.ClientError, asyncio.TimeoutError, OSError):
                if handoff_cache is not None:
                    from ..handoff import HandoffError
                    raise HandoffError("decode body unavailable") from None
                raise
            request_log.response(request, data)
            if handoff_cache is not None:
                observed = _cache_n(data[-8192:])
                if observed is not None and observed < handoff_cache:
                    from ..handoff import HandoffError
                    self.metrics.handoffs["cache_miss"] += 1
                    raise HandoffError("decode cache miss")
            return (web.Response(status=up.status, body=data, headers=out_h), str(up.status),
                    _cache_n(data[-8192:]))
        finally:
            up.close()  # desconexao/cancelamento: derruba o socket a montante (engine cancela a geracao)


def _json_object_to_schema(raw: bytes, body: dict) -> tuple[bytes, dict]:
    """llama.cpp (mainline e ik) nao impoe `json_object` sem schema; `json_schema` e imposto. Converte para um
    schema generico de objeto, para o modelo nao devolver JSON dentro de cerca de markdown."""
    rf = body.get("response_format")
    if not isinstance(rf, dict) or rf.get("type") != "json_object" or rf.get("schema"):
        return raw, body
    body = {**body, "response_format": {"type": "json_schema",
                                        "json_schema": {"name": "json_object", "schema": {"type": "object"}}}}
    return json.dumps(body, ensure_ascii=False).encode(), body
