"""L1/t2877 — ESPERA IN-BAND: `200` + SSE de posicao enquanto o pedido nao e' admitido.

**O defeito que este modulo fecha.** Enquanto o pedido espera (fila global ate'
`interactive_timeout_s`; ou a troca de setup, medida em 62,6 s e 16,6 s na t2862) o cliente
nao recebe **um byte**: `routing/admission.py` chama `scheduler.submit(...)`/`pool.acquire(...)`
e o corpo da resposta so' nasce depois. Quem decide desistir e' o cliente — o timeout do
LiteLLM, o `proxy_read_timeout` de um nginx, o cliente HTTP de um agente. O t2317 recusou a
**espera cega** (503 + `Retry-After`), nao a espera: o que faltava era o cliente saber que
algo esta' acontecendo.

**De onde veio o desenho.** O `llama-swap` trata exatamente isso (`internal/router/loading.go`
+ `base.go:639-642`): manda 200 imediato, escreve `chat.completion.chunk` com o texto em
`delta.reasoning_content`, informa "Queue position: #N" e, quando o modelo fica pronto,
entrega o MESMO `ResponseWriter` ao proxy real e o stream continua. O `changelog/v280.md`
registra a armadilha que o nosso cliente (LiteLLM) criou para eles: o chunk de loading ia
**sem** `choices[].index` e o LiteLLM calcula `index + 1` sobre os chunks — travava e matava
o stream. Por isso todo frame daqui sai com `index: 0`, `finish_reason: null` e
`object: chat.completion.chunk`, e o `index`/`finish_reason` sao verificados por teste
(`tests/test_t2877_wait_stream.py`).

**Regras do contrato (o que este modulo NAO faz).**

* So' com `stream: true`, so' em `/v1/chat/completions` e so' com `settings.wait_stream_s > 0`
  (kill switch; default **0** = nenhum byte, nenhum cabecalho, nenhuma metrica — o caminho de
  hoje byte a byte). `stream: false` continua exatamente como era: o cliente nao teria como
  consumir um 200 antecipado.
* O `200` nao pode esconder que nada foi servido: se a admissao falhar **depois** dele, o
  writer emite um frame de erro SSE + `data: [DONE]` (o `loadingWriter.sendError` do
  llama-swap) e o status nao e' reescrito — ja' foi para o fio.
* Nenhum conteudo de prompt, sessao, arquivo de KV ou nome de chave entra em chunk, log ou
  metrica: o texto do chunk e' `fila #<pos>`, `setup <de>-><to>` ou `on_demand <produto>`,
  montado em `WaitStreamMixin._wait_stream_text` a partir de leituras puras.
"""

from __future__ import annotations

import asyncio
import json
import logging
import uuid

from aiohttp import web

from ..obs import request_log

log = logging.getLogger("pool_proxy")

#: Chave do `web.Request` onde vive o `WaitStream` do pedido (ausente = sem espera in-band).
WAIT_KEY = web.RequestKey("pool_wait_stream")

#: Teto do texto de um chunk: o chunk e' um AVISO de estado, nunca um log.
MAX_TEXTO = 120

#: `data: [DONE]` — o terminador que qualquer parser SSE estrito exige (e o LiteLLM tambem).
DONE = b"data: [DONE]\n\n"

#: Cabecalhos do 200 antecipado. `X-Accel-Buffering: no` e' o que impede um nginx de bufferizar
#: o SSE (o mesmo motivo pelo qual o llama-swap o manda no passthrough). `X-Pool-Wait-Stream` e'
#: aditivo: diz ao operador (e ao request-log) que aquele 200 foi o da espera, nao o do engine.
SSE_HEADERS = {
    "Content-Type": "text/event-stream",
    "Cache-Control": "no-cache",
    "X-Accel-Buffering": "no",
    "X-Pool-Wait-Stream": "1",
}


# --------------------------------------------------------------------------- frames (puros)
def chunk_payload(model: str, texto: str, created: float) -> dict:
    """Um chunk OpenAI-vA'lido de ESPERA (o formato do v280, com `index` e `finish_reason`)."""
    return {
        "object": "chat.completion.chunk",
        "created": int(created),
        "model": model or "",
        "choices": [{
            "index": 0,
            "delta": {"reasoning_content": texto},
            "finish_reason": None,
        }],
    }


def error_payload(message: str, *, status: int, reason: str = "") -> dict:
    """O envelope de erro que o pool ja' usa no corpo, para o caso de o 200 ja' ter saido.

    Vai como frame SSE porque o status esta' comprometido: e' a unica forma de o cliente
    (LiteLLM incluso) saber que aquele stream nao vai entregar resposta.
    """
    err = {"message": message,
           "type": "pool_error_after_200",
           "code": int(status)}
    if reason:
        err["reason"] = reason
    return {"error": err}


def frame(payload: dict) -> bytes:
    """`data: <json>\\n\\n` — ASCII puro (`ensure_ascii`), entao o fio nao depende de charset."""
    return b"data: " + json.dumps(payload, ensure_ascii=True).encode() + b"\n\n"


def corpo_mensagem(resp) -> tuple[str, str]:
    """`(mensagem, motivo)` de uma resposta que NAO vai para o fio (o 503 recusado depois do 200).

    Le' o corpo JSON que o pool ja' monta (`{"error": {"message": ...}}`) e o `X-Pool-Reason`;
    qualquer outra coisa vira uma mensagem generica — nunca ecoa corpo arbitrario do engine
    (pode conter o prompt).
    """
    motivo = (getattr(resp, "headers", {}) or {}).get("X-Pool-Reason", "") or ""
    bruto = getattr(resp, "body", b"") or b""
    if isinstance(bruto, str):
        bruto = bruto.encode()
    try:
        dados = json.loads(bruto)
    except (ValueError, TypeError):
        dados = None
    msg = ""
    if isinstance(dados, dict):
        err = dados.get("error")
        if isinstance(err, dict):
            msg = str(err.get("message") or "")
        elif err:
            msg = str(err)
        elif dados.get("message"):
            msg = str(dados["message"])
    return (msg[:400] or "pool indisponivel: admissao nao concluida"), motivo


# ------------------------------------------------------------------------------ o writer
class WaitStream:
    """O writer de espera de UM pedido: 200 tardio, chunks periodicos e o fim honesto.

    Ciclo de vida (todos os passos sao idempotentes):

    ``start()``   abre a tarefa em segundo plano; ela dorme `after_s` e **so'** entao abre o
                  200. Se a admissao acontecer antes disso, nada foi escrito: o pedido segue
                  o caminho de hoje, sem nenhum byte extra.
    ``admit()``   sincrono: a admissao saiu. O emissor para no proximo ciclo (usado no meio
                  de `_dispatch_scheduled`/`_chat_ready`, onde nao se pode esperar).
    ``stop()``    awaitable: espera o emissor terminar (nenhuma escrita concorrente com o
                  engine) e marca o desfecho `servido`.
    ``send_error`` a admissao falhou DEPOIS do 200: frame de erro + `[DONE]`, sem reescrever
                  status.
    ``aclose()``  fecha sem escrever (pedido que nunca chegou a abrir o 200).
    """

    def __init__(self, request, *, model: str, product: str | None, after_s: float,
                 every_s: float, budget_s: float, clock, text_fn, metrics) -> None:
        self.request = request
        self.model = model or ""
        self.product = product or None
        #: `id` que o pedido leva ao scheduler (o `x-request-id` do cliente ou um novo) — e' o
        #: que permite ao writer perguntar a posicao SEM polling do lado do cliente.
        self.request_id = uuid.uuid4().hex
        self.after_s = max(0.0, float(after_s))
        self.every_s = max(0.001, float(every_s))
        self.budget_s = max(0.0, float(budget_s))
        self.clock = clock
        self.text_fn = text_fn
        self.metrics = metrics
        self.response: web.StreamResponse | None = None
        self.started = False
        #: `servido` | `erro_apos_200` | `cliente_saiu` (None = ainda esperando/nunca abriu).
        self.outcome: str | None = None
        self.chunks = 0
        self._aberto_em = 0.0
        self._ultimo_texto: str | None = None
        self._ultimo_envio = 0.0
        self._admitted = asyncio.Event()
        self._task: asyncio.Task | None = None
        self._broken = False
        self._closed = False

    # ---- ciclo de vida ----------------------------------------------------
    def start(self) -> "WaitStream":
        self._task = asyncio.ensure_future(self._run())
        return self

    def admit(self) -> None:
        """A admissao saiu (sincrono): o emissor nao escreve mais nada a partir daqui."""
        self._admitted.set()

    async def stop(self) -> None:
        """Admissao concluida + emissor parado; marca `servido` (idempotente)."""
        self._admitted.set()
        await self._join()
        if self.started and self.outcome is None:
            self._fechar("servido")

    async def aclose(self) -> None:
        """Fecha sem escrever nada: o 200 nunca saiu, o caminho de hoje continua intacto."""
        self._admitted.set()
        if self._task is not None and not self._task.done():
            self._task.cancel()
        await self._join()

    def abandon(self) -> None:
        """Rede de seguranca SINCRONA (finally de handler): cancela a tarefa se ainda dorme.

        Nunca toca num writer ja' comprometido: com o 200 no fio o desfecho e' do `_forward`
        (`stop`) ou do `send_error`.
        """
        if self.started or self._task is None or self._task.done():
            return
        self._admitted.set()
        self._task.cancel()

    async def send_error(self, resp) -> web.StreamResponse:
        """A admissao falhou depois do 200: frame de erro + `[DONE]`, status NAO reescrito."""
        self.admit()                      # o emissor para AQUI: o frame de erro e' o ultimo
        await self._join()
        mensagem, motivo = corpo_mensagem(resp)
        payload = error_payload(mensagem, status=getattr(resp, "status", 503), reason=motivo)
        await self._write(frame(payload) + DONE)
        if self.response is not None:
            try:
                await self.response.write_eof()
            except (ConnectionResetError, RuntimeError):
                self._broken = True
        if self.outcome is None:
            self._fechar("erro_apos_200")
        log.info("espera in-band: admissao falhou depois do 200 (%s); frame de erro enviado",
                 motivo or getattr(resp, "status", "?"))
        return self.response if self.response is not None else resp

    # ---- interno ----------------------------------------------------------
    async def _join(self) -> None:
        task, self._task = self._task, self._task
        if task is None:
            return
        try:
            await task
        except asyncio.CancelledError:
            if not task.cancelled():
                raise
        except Exception:                 # noqa: BLE001 - o aviso nunca derruba o pedido
            log.exception("espera in-band: emissor terminou com erro")

    def _fechar(self, outcome: str) -> None:
        if self._closed:
            return
        self._closed = True
        if self._broken and outcome == "servido":
            outcome = "cliente_saiu"
        self.outcome = outcome
        segundos = max(0.0, self.clock.now() - self._aberto_em) if self.started else 0.0
        if self.metrics is not None:
            self.metrics._safe(self.metrics.wait_stream, outcome, segundos)

    async def _espera_ou_admissao(self, segundos: float) -> bool:
        """`True` se a admissao chegou dentro de `segundos`."""
        if self._admitted.is_set():
            return True
        try:
            await asyncio.wait_for(self._admitted.wait(), timeout=max(0.0, segundos))
            return True
        except asyncio.TimeoutError:
            return self._admitted.is_set()

    async def _run(self) -> None:
        try:
            if await self._espera_ou_admissao(self.after_s):
                return
            await self._abrir()
            while not self._admitted.is_set() and not self._broken:
                if self.clock.now() - self._aberto_em >= self.budget_s:
                    # Teto do `wait_stream_s`: silencio (nunca erro). A conexao continua
                    # aberta porque o pedido continua na fila; o cliente ve' o stream parado,
                    # exatamente como hoje — e o chunk seguinte volta se a admissao demorar.
                    if await self._espera_ou_admissao(max(self.every_s, 0.5)):
                        return
                    continue
                await self._emitir_se_necessario()
                if await self._espera_ou_admissao(self.every_s):
                    return
        except asyncio.CancelledError:
            raise
        except (ConnectionResetError, ConnectionError, RuntimeError):
            # Cliente saiu (ou o transporte ja' fechou): o pedido segue no seu caminho; quem
            # escreve os chunks do engine trata a queda do mesmo jeito que hoje.
            self._broken = True
            if self.outcome is None:
                self._fechar("cliente_saiu")
        except Exception:                 # noqa: BLE001 - aviso nunca derruba a admissao
            self._broken = True
            log.exception("espera in-band: emissor falhou")

    async def _abrir(self) -> None:
        resp = web.StreamResponse(status=200, headers=dict(SSE_HEADERS))
        await resp.prepare(self.request)
        self.response = resp
        self.started = True
        self._aberto_em = self.clock.now()
        # O status do fio e' 200 e e' o que o request-log/metrica devem registrar (o
        # `_request_metrics` le exatamente esta chave).
        self.request[request_log.RESPONSE_STATUS_KEY] = resp.status
        self.request["pool_response_started"] = True
        log.info("espera in-band: 200 antecipado para %r (fila/troca em andamento)",
                 self.model or "?")

    def _texto(self) -> str:
        try:
            texto = self.text_fn(self) if callable(self.text_fn) else ""
        except Exception:                 # noqa: BLE001 - o aviso nunca falha o pedido
            log.exception("espera in-band: texto da fase falhou")
            texto = ""
        return (str(texto or "") or "aguardando")[:MAX_TEXTO]

    async def _emitir_se_necessario(self) -> None:
        agora = self.clock.now()
        texto = self._texto()
        if self._ultimo_texto is not None:
            dt = agora - self._ultimo_envio
            if dt < self.every_s:
                return
            heartbeat_s = max(self.every_s * 3.0, 30.0)
            if texto == self._ultimo_texto and dt < heartbeat_s:
                return
        await self._emitir(texto=texto, agora=agora)

    async def _emitir(self, *, texto: str | None = None, agora: float | None = None) -> None:
        if agora is None:
            agora = self.clock.now()
        if texto is None:
            texto = self._texto()
        payload = chunk_payload(self.model, texto, agora)
        if not await self._write(frame(payload)):
            return
        self._ultimo_texto = texto
        self._ultimo_envio = agora
        self.chunks += 1

    async def _write(self, dados: bytes) -> bool:
        if self.response is None or self._broken:
            return False
        try:
            await self.response.write(dados)
            return True
        except (ConnectionResetError, ConnectionError, RuntimeError):
            self._broken = True
            if self.outcome is None:
                self._fechar("cliente_saiu")
            return False


class WaitStreamMixin:
    """Ligacao do writer de espera ao `App` (flag, texto da fase e o fim do stream).

    Mora aqui (e nao em `app.py`) pela mesma razao das outras fatias do RESTRUCTURE: o
    `routing/admission.py` e' o dono da decisao de esperar e o `http/proxy.py` o dono do
    repasse; a ESPERA atravessa os dois, entao tem dono proprio.
    """

    # ---- consulta -----------------------------------------------------------
    def _wait_stream(self, request) -> WaitStream | None:
        return request.get(WAIT_KEY)

    def _wait_stream_begin(self, request, body, *, product: str | None = None) -> WaitStream | None:
        """Abre o writer de espera deste pedido — ou devolve `None` (flag desligada etc.).

        Nao escreve nada agora: a tarefa dorme `wait_stream_after_s` e so' abre o 200 se a
        admissao ainda nao tiver saido. Por isso o caminho de hoje (flag desligada, request
        rapido, `stream: false`) continua byte a byte identico.
        """
        cfg = getattr(self, "cfg", None)
        settings = getattr(cfg, "settings", None)
        if settings is None:
            return None
        try:
            if float(getattr(settings, "wait_stream_s", 0) or 0) <= 0:
                return None
            if body.get("stream") is not True:
                return None
        except (TypeError, ValueError):
            return None
        if self._wait_stream(request) is not None:
            return None               # um pedido, um writer (retentativa reusa o mesmo)
        ws = WaitStream(
            request,
            model=body.get("model") if isinstance(body.get("model"), str) else "",
            product=product,
            after_s=settings.wait_stream_after_s,
            every_s=settings.wait_stream_every_s,
            budget_s=settings.wait_stream_s,
            clock=getattr(self, "clock", None),
            text_fn=self._wait_stream_text,
            metrics=getattr(self, "metrics", None),
        )
        if ws.clock is None:          # App montado por `__new__` em teste: relogio de sistema
            from .. import clock as clockmod
            ws.clock = clockmod.SYSTEM
        rid = (request.headers.get("x-request-id") or "").strip()
        if rid:
            ws.request_id = rid
        # F-999: o id que o scheduler RECEBE e' sempre o `ws.request_id` — seja o do
        # cliente, seja o UUID gerado acima. Registrar aqui evita duplicar a leitura do
        # cabecalho em `admission.py` e cobre mesmo o pedido sem `x-request-id`.
        request_log.request_id(request, ws.request_id)
        request[WAIT_KEY] = ws
        return ws.start()

    # ---- fim da espera ------------------------------------------------------
    def _wait_stream_admit(self, request) -> None:
        """Marca a admissao (sincrono, usada no meio da admissao)."""
        ws = self._wait_stream(request)
        if ws is not None:
            ws.admit()

    async def _wait_stream_stop(self, request) -> None:
        """Admissao + emissor parado: o `_forward` chama ANTES do primeiro chunk do engine."""
        ws = self._wait_stream(request)
        if ws is not None:
            await ws.stop()

    async def _wait_stream_settle(self, request, resp):
        """Fecha o writer: `resp` e' a resposta que o handler ia devolver.

        Tres desfechos, e so' tres:

        * sem writer: devolve `resp` (caminho de hoje, byte a byte);
        * o `resp` **e'** o stream de espera (o engine escreveu nele): nada a fazer;
        * o 200 ja' saiu e o `resp` e' outro (recusa/timeout/`dispatch_failed`): frame de erro
          + `[DONE]` no stream ja' comprometido e o corpo JSON NAO vai para o fio.
        """
        ws = self._wait_stream(request)
        if ws is None:
            return resp
        if resp is ws.response:
            await ws.stop()
            return resp
        if not ws.started:
            await ws.aclose()
            return resp
        return await ws.send_error(resp)

    def _wait_stream_abandon(self, request) -> None:
        """Rede de seguranca do `finally` do handler (sem await, durante cancelamento)."""
        ws = self._wait_stream(request)
        if ws is not None:
            ws.abandon()

    # ---- o texto do chunk ---------------------------------------------------
    def _wait_stream_text(self, ws: WaitStream) -> str:
        """Texto do proximo chunk: `fila #N`, `setup <de>→<to>`, `on_demand <produto>`.

        Tudo leitura pura (`scheduler.queue_position`, `scheduler.switching`, `on_demand`) e
        so' rotulos do parque: nenhum conteudo de prompt, sessao, cofre ou chave.
        """
        partes: list[str] = []
        sched = getattr(self, "scheduler", None)
        if sched is not None:
            alvo = getattr(sched, "switching", None)
            if alvo:
                partes.append(f"setup {getattr(sched, 'setup', '?')}→{alvo}")
            if ws.product and self._wait_stream_on_demand(sched, ws.product):
                partes.append(f"on_demand {ws.product}")
            if not partes:
                pos = {}
                fn = getattr(sched, "queue_position", None)
                if callable(fn):
                    pos = fn(ws.request_id) or {}
                if pos.get("position"):
                    partes.append(f"fila #{pos['position']}")
        return " ".join(partes) or "aguardando"

    def _wait_stream_on_demand(self, sched, product: str) -> bool:
        """O produto espera uma troca de setup automatica? (`on_demand`, t2198/t2317)."""
        on_demand = getattr(sched, "on_demand", None)
        if on_demand is None or not getattr(on_demand, "enabled", False):
            return False
        try:
            if sched.serves_product(product):
                return False
            return bool(on_demand.accepts(product))
        except Exception:                 # noqa: BLE001 - leitura de rotulo, nunca falha
            return False
