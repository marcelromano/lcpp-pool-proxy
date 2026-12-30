"""O **unico** cliente HTTP de engine do pool (RESTRUCTURE §4, S19) — e o contrato de erro.

Antes da S19 cada camada abria o proprio socket: o `handoff` (`_raw_req`), a sonda de
prefixo (`routing/probe.py`), o laco de saude (`App._check`), o cliente do router mode
(`routerctl.py`) e o repasse (`http/proxy.py`). Quatro deles repetiam a mesma conta de URL
(`st.cfg.url.rstrip("/") + path`), o mesmo `ClientTimeout` e a mesma traducao de excecao —
e cada um traduzia do seu jeito (`HandoffError`, `None`, `reason`, `RouterError`,
`UpstreamDown`). Aqui mora **um** lugar para:

* a URL e os cabecalhos (`Target`/`target_of`), o `Authorization` do `key_env` (`auth_headers`);
* os prazos por papel (`Timeouts`, resolvidos do `Settings` — o schema continua sendo o dono
  dos defaults);
* a classificacao da falha (`Failure`/`EngineFail`: `timeout`, `connection`, `client`, `os`,
  `protocol`) — quem chama decide o que fazer, mas a *leitura* do erro e' a mesma;
* o vocabulario do fio dos endpoints (`props`, `slots`, `tokenize`, `apply_template`,
  `completion`, `chat`, `health`, `slot_op_path`/`parse_slot_op`, `capability`).

Regra de camada (N3, `tests/test_import_boundaries.py`): este modulo e' **folha** — nao
importa nada do pacote. `routing/` (que nao pode importar `http/`) e `http/` usam o mesmo
cliente; o `App` e' quem entrega a `ClientSession` (dono do socket, `app.py`).

O que NAO muda: os tipos `UpstreamDown`/`KvCapacity` (contrato herdado da onda 3, usados em
`routing/` e `http/`), as mensagens de log e os snapshots de contrato do `/stats`.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

import aiohttp

__all__ = [
    "APPLY_TEMPLATE", "CHAT", "COMPLETION", "HEALTH", "INPUT_TOKENS", "MODELS", "PD", "PROPS", "SLOTS",
    "TOKENIZE",
    "Capability", "EngineClient", "EngineFail", "Failure", "Health", "KvCapacity", "Reply",
    "Target", "Timeouts", "UpstreamDown", "auth_headers", "classify", "health_loading",
    "loading_message", "parse_slot_op", "slot_op_path", "target_of",
]

# ---- vocabulario do fio ---------------------------------------------------------------
SLOTS = "/slots"
PROPS = "/props"
PD = "/pd"
MODELS = "/models"
TOKENIZE = "/tokenize"
APPLY_TEMPLATE = "/apply-template"
COMPLETION = "/completion"
CHAT = "/v1/chat/completions"
INPUT_TOKENS = "/v1/chat/completions/input_tokens"
HEALTH = "/health"

#: t2869: prefixo (sem caixa) da mensagem que a engine devolve no `/health` enquanto CARREGA
#: um modelo — `503 {"error":{"message":"Loading model"}}`, a mesma resposta que o nosso
#: proprio teste de faixa low simula. Carga legitima nao e' falha: ver `health_loading`.
LOADING_MESSAGE = "loading model"
#: Teto do corpo lido do `/health` (t2869). Basta a mensagem de erro; o resto e' descartado
#: junto com a conexao — o corpo de uma engine nao e' nosso e nao vai para log nenhum.
HEALTH_BODY_MAX = 64 * 1024

#: `POST /slots/<n>?action=<save|restore|erase>`: o vocabulario das operacoes de slot tem
#: **um** dono (aqui). Quem precisa do caminho usa `slot_op_path`; quem precisa interpretar
#: um caminho que veio do ledger usa `parse_slot_op`.
SLOT_ACTIONS = ("save", "restore", "erase")
_SLOT_OP = re.compile(r"^/slots/(\d+)\?action=(save|restore|erase)$")
#: Mesma expressao que o `aiohttp.ClientResponse.json()` usa para decidir se o corpo e' JSON.
_JSON_CT = re.compile(r"^application/(?:[\w.+-]+?\+)?json", re.I)


def slot_op_path(action: str, slot: int) -> str:
    """Caminho canonico de uma operacao de slot (`save`/`restore`/`erase`)."""
    if action not in SLOT_ACTIONS:
        raise ValueError(f"unknown slot action: {action}")
    return f"{SLOTS}/{int(slot)}?action={action}"


def parse_slot_op(path: str) -> tuple[str, int] | None:
    """`(action, slot)` de um caminho de operacao de slot, ou None se nao for um."""
    m = _SLOT_OP.match(path or "")
    return (m.group(2), int(m.group(1))) if m else None


# ---- contrato de erro (herdado da onda 3: usado por `routing/` e `http/`) --------------
class UpstreamDown(Exception):
    """O engine nao respondeu/utilizavel: quem chama decide retry/spill/503."""


class KvCapacity(Exception):
    """503 de admissao do backend (`kv_capacity_error`): carrega a resposta original para devolver ao cliente."""

    def __init__(self, resp):
        super().__init__("kv_capacity_error")
        self.resp = resp


# ---- classificacao de falha ------------------------------------------------------------
#: `timeout`/`connection`/`os` sao transitorios (o motor de admissao pode tentar de novo);
#: `client` (o resto do `aiohttp.ClientError`) e `protocol` (resposta ilegivel) nao provam
#: que o engine esta' fora do ar.
TRANSIENT_KINDS = frozenset({"timeout", "connection", "os"})


@dataclass(frozen=True)
class Failure:
    """Por que a chamada ao engine falhou — sem corpo, sem prompt, sem credencial."""

    kind: str
    origin: str = ""
    status: int | None = None

    @property
    def transient(self) -> bool:
        return self.kind in TRANSIENT_KINDS

    def as_reason(self) -> str:
        """Rotulo curto para `/stats`/log: `timeout` ou o nome da excecao original.

        E' o mesmo vocabulario que o laco de saude publicava antes da S19
        (`timeout`, `ClientConnectorError`, `ServerDisconnectedError`, ...).
        """
        if self.kind == "timeout":
            return "timeout"
        return self.origin or self.kind

    def __str__(self) -> str:
        return f"{self.kind}:{self.origin}" if self.origin else self.kind


def classify(exc: BaseException) -> Failure:
    """Traduz a excecao de transporte numa `Failure` (o unico lugar que faz essa conta)."""
    origin = type(exc).__name__
    status = getattr(exc, "status", None)
    status = status if type(status) is int else None
    if isinstance(exc, (asyncio.TimeoutError, TimeoutError)):
        return Failure("timeout", origin, status)
    if isinstance(exc, aiohttp.ClientConnectionError):
        return Failure("connection", origin, status)
    if isinstance(exc, aiohttp.ClientError):
        return Failure("client", origin, status)
    if isinstance(exc, OSError):
        return Failure("os", origin, status)
    if isinstance(exc, (ValueError, json.JSONDecodeError)):
        return Failure("protocol", origin, status)
    return Failure("client", origin, status)


class EngineFail(Exception):
    """Falha de transporte/protocolo ja' classificada (`failure`)."""

    def __init__(self, failure: Failure):
        super().__init__(str(failure))
        self.failure = failure

    @property
    def kind(self) -> str:
        return self.failure.kind

    @property
    def origin(self) -> str:
        return self.failure.origin

    @property
    def status(self) -> int | None:
        return self.failure.status

    @property
    def transient(self) -> bool:
        return self.failure.transient


# ---- destino e cabecalhos --------------------------------------------------------------
def auth_headers(st) -> dict[str, str]:
    """`Authorization` do engine a partir do `key_env` do backend (vazio se nao configurado)."""
    key = os.environ.get(st.cfg.key_env, "") if st.cfg.key_env else ""
    return {"Authorization": f"Bearer {key}"} if key else {}


@dataclass(frozen=True)
class Target:
    """Para onde a chamada vai: URL sem barra final, nome para log e cabecalhos de auth."""

    url: str
    name: str = ""
    headers: Mapping[str, str] = field(default_factory=dict)


def target_of(st, headers: Mapping[str, str] | None = None) -> Target:
    """`Target` de um `BackendState` (URL/`key_env`), com cabecalhos extras opcionais."""
    base = Target(url=str(st.cfg.url).rstrip("/"), name=getattr(st.cfg, "name", ""),
                  headers=dict(headers or auth_headers(st)))
    return base


# ---- prazos ----------------------------------------------------------------------------
@dataclass(frozen=True)
class Timeouts:
    """Prazos por **papel** da chamada, em segundos.

    Os valores default espelham o schema (`config/schema.py`), que continua sendo o dono
    deles: `Timeouts.from_settings(s)` le exatamente as chaves vivas, e
    `tests/test_t2513_engine_client.py` reprova a deriva entre os dois. Antes da S19 cada
    chamador montava o seu `aiohttp.ClientTimeout(total=...)` — os numeros eram os mesmos,
    mas ninguem conseguia ver a tabela inteira num lugar.
    """

    connect: float = 5.0            # Settings.connect_timeout_s (sock_connect da sessao)
    health: float = 5.0            # Settings.health_timeout_s
    slots: float = 0.8             # Settings.probe_slots_timeout_s
    pd: float = 0.8                # Settings.pd.timeout_s
    tokenize: float = 3.0          # Settings.probe_tokenize_timeout_s (apply-template tambem)
    handoff: float = 180.0         # Settings.handoff_timeout_s
    op: float = 60.0               # BackendCfg.mode_policy.op_timeout_s (gerencia do router)

    @classmethod
    def from_settings(cls, s) -> "Timeouts":
        return cls(connect=float(s.connect_timeout_s), health=float(s.health_timeout_s),
                   slots=float(s.probe_slots_timeout_s), pd=float(s.pd.timeout_s),
                   tokenize=float(s.probe_tokenize_timeout_s),
                   handoff=float(s.handoff_timeout_s))


# ---- resposta --------------------------------------------------------------------------
@dataclass(frozen=True)
class Reply:
    """Resposta ja' lida: status, corpo decodificado e o texto cru (nunca logado)."""

    status: int
    data: Any = None
    text: str = ""

    @property
    def ok(self) -> bool:
        return 200 <= self.status < 300


@dataclass(frozen=True)
class Health:
    """Amostra de `/health` ja' classificada (`reason` no vocabulario do `/stats`).

    t2869: `state` e' o vocabulario MINIMO do laco de saude — `ok` | `loading` | `fail`:
    `loading` = a engine respondeu `503` com o corpo de carga (`Loading model`), ou seja
    **carga legitima**: nao serve trafego (nao e' `ok`) e nao derruba a placa (nao e' `fail`).
    `progress` (0..1 opcional) e' o progresso de carga quando a fonte existe (router mode:
    `GET /models` -> `data[].status.progress`); `None` = sem fonte.
    """

    ok: bool
    status: int = 0
    reason: str = "ok"
    loading: bool = False
    progress: float | None = None
    #: 200 de engine viva e ociosa (`loaded:false`): roteavel, a proxima requisicao recarrega.
    idle_unloaded: bool = False

    @property
    def state(self) -> str:
        """`ok` | `loading` | `fail` (t2869) — o unico vocabulario que o laco consome."""
        if self.ok:
            return "ok"
        return "loading" if self.loading else "fail"


@dataclass(frozen=True)
class Capability:
    """Leitura de `/slots` para decidir a capability exp24 (patch `prefix_hash`).

    `known=False` = nao sei (transporte/protocolo): o chamador **nao** pode concluir "sem
    exp24" e deve manter o que sabia — era a regra da sonda antes da S19.
    """

    ok: bool = False
    has_exp24: bool = False
    known: bool = True
    slots: list | None = None
    failure: Failure | None = None


_UNSET = object()
#: `parse`: `json` (obrigatorio, igual ao `ClientResponse.json()`), `maybe` (tenta, devolve
#: None) ou `none` (so' drena o corpo; desde a t2869 com `max_body` o `/health` le um teto
#: do corpo para reconhecer a mensagem de carga, sem guardar o resto).
PARSE_MODES = ("json", "maybe", "none")


class EngineClient:
    """O unico cliente HTTP de engine. Recebe a sessao por getter (dona: `App.session`)."""

    def __init__(self, session_getter: Callable[[], Any], *,
                 timeouts: Timeouts | None = None,
                 auth: Callable[[Any], Mapping[str, str]] | None = None) -> None:
        self._session = session_getter
        self.t = timeouts or Timeouts()
        self._auth = auth or auth_headers

    # -- alvo ---------------------------------------------------------------------------
    def target(self, st, headers: Mapping[str, str] | None = None) -> Target:
        """`Target` de um `BackendState`, com o `Authorization` do ambiente por default."""
        return Target(url=str(st.cfg.url).rstrip("/"), name=getattr(st.cfg, "name", ""),
                      headers=dict(headers if headers is not None else self._auth(st)))

    # -- primitiva ----------------------------------------------------------------------
    async def request(self, target: Target, method: str, path: str, *,
                      json_body: Any = _UNSET, params: Mapping[str, Any] | None = None,
                      timeout: float | None = None, headers: Mapping[str, str] | None = None,
                      model: str | None = None, routed: bool = True,
                      parse: str = "json", max_body: int | None = None) -> Reply:
        """Uma chamada ao engine. Levanta `EngineFail` so' quando nao ha' resposta utilizavel.

        `model`+`routed` reproduzem a regra do router mode (o modelo vai no query do GET e
        no corpo do POST, sempre com `autoload=false`); sem modelo, a chamada e' a mesma de
        antes. `timeout=None` herda o prazo **da sessao** (era o que o repasse fazia).
        `max_body` limita quanto do corpo e' lido (t2869: o `/health` le so' o necessario
        para reconhecer a mensagem de carga e descarta o resto).
        """
        if parse not in PARSE_MODES:
            raise ValueError(f"unknown parse mode: {parse}")
        url = target.url.rstrip("/") + path
        hdrs = {**target.headers, **(headers or {})}
        query = dict(params or {})
        body = None if json_body is _UNSET else json_body
        if model and routed:
            query["autoload"] = "false"
            if method == "GET":
                query["model"] = model
            else:
                body = {**(body or {}), "model": model}
        extra = {}
        if timeout is not None:
            extra["timeout"] = aiohttp.ClientTimeout(total=timeout)
        try:
            async with self._session().request(method, url, json=body, params=query or None,
                                               headers=hdrs, **extra) as r:
                return await _read_reply(r, parse, max_body)
        except EngineFail:
            raise
        except asyncio.CancelledError:
            raise
        except Exception as exc:                       # noqa: BLE001 - o tradutor e' aqui
            raise EngineFail(classify(exc)) from exc

    def _budget(self, timeout: float | None, role: str) -> float:
        return float(getattr(self.t, role) if timeout is None else timeout)

    # -- endpoints de leitura -----------------------------------------------------------
    async def props(self, target: Target, *, timeout: float | None = None,
                    model: str | None = None, routed: bool = True) -> dict:
        reply = await self.request(target, "GET", PROPS, timeout=self._budget(timeout, "handoff"),
                                   model=model, routed=routed)
        _require_ok(reply)
        return reply.data if isinstance(reply.data, dict) else {}

    async def slots(self, target: Target, *, timeout: float | None = None,
                    model: str | None = None, routed: bool = True) -> Any:
        reply = await self.request(target, "GET", SLOTS, timeout=self._budget(timeout, "slots"),
                                   model=model, routed=routed)
        _require_ok(reply)
        return reply.data

    async def tokenize(self, target: Target, body: Mapping[str, Any], *,
                       timeout: float | None = None, model: str | None = None,
                       routed: bool = True) -> dict:
        reply = await self.request(target, "POST", TOKENIZE, json_body=dict(body),
                                   timeout=self._budget(timeout, "handoff"), model=model,
                                   routed=routed)
        _require_ok(reply)
        return reply.data if isinstance(reply.data, dict) else {}

    async def apply_template(self, target: Target, body: Mapping[str, Any], *,
                             timeout: float | None = None, model: str | None = None,
                             routed: bool = True) -> dict:
        reply = await self.request(target, "POST", APPLY_TEMPLATE, json_body=dict(body),
                                   timeout=self._budget(timeout, "handoff"), model=model,
                                   routed=routed)
        _require_ok(reply)
        return reply.data if isinstance(reply.data, dict) else {}

    async def capability(self, target: Target, *, timeout: float | None = None) -> Capability:
        """Le `/slots` e responde se o engine expoe `prefix_hash` (patch exp24)."""
        try:
            reply = await self.request(target, "GET", SLOTS, parse="maybe",
                                       timeout=self._budget(timeout, "slots"))
        except EngineFail as exc:
            return Capability(known=False, failure=exc.failure)
        if reply.status != 200:
            return Capability(ok=False, known=True)
        data = reply.data
        if not isinstance(data, list):
            data = data.get("slots", []) if isinstance(data, dict) else []
        return Capability(ok=True, known=True, slots=data,
                          has_exp24=any(isinstance(s, dict) and "prefix_hash" in s for s in data))

    async def pd_get(self, target: Target, *, timeout: float | None = None,
                     model: str | None = None, routed: bool = True) -> Reply:
        """Le `GET /pd` (contrato `/pd` do fork/Strata); o chamador decide status/corpo."""
        return await self.request(target, "GET", PD, timeout=self._budget(timeout, "pd"),
                                  model=model, routed=routed, parse="maybe")

    async def pd_post(self, target: Target, body: Mapping[str, Any], *,
                      timeout: float | None = None, model: str | None = None,
                      routed: bool = True) -> Reply:
        """Aplica `POST /pd` (`mode=static`, `share=0`, so' `max_prompt_tok`)."""
        return await self.request(target, "POST", PD, json_body=dict(body),
                                  timeout=self._budget(timeout, "pd"), model=model,
                                  routed=routed, parse="maybe")

    async def health(self, target: Target, *, timeout: float | None = None,
                     path: str = HEALTH, loaded_field: str = "") -> Health:
        """Amostra de saude: `ok`+`status`, ou `reason` (`timeout`/nome da excecao/`http_N`).

        t2869: o corpo do nao-200 passa a ser lido (ate' `HEALTH_BODY_MAX`, nunca logado)
        para separar a engine **carregando** (`503` + `Loading model`) de uma falha de
        verdade. `reason` continua o vocabulario de sempre (`http_503` inclusive no caso de
        carga) — o que muda e' `state`, que passa a ter `loading`.

        `path`/`loaded_field` sao o opt-in Strata por backend: um 200 so' e' `ok` quando o
        corpo prova readiness; default (`/health`, sem campo) mantem o caminho de sempre.
        """
        try:
            reply = await self.request(target, "GET", path, parse="none",
                                       max_body=HEALTH_BODY_MAX,
                                       timeout=self._budget(timeout, "health"))
        except EngineFail as exc:
            return Health(False, 0, exc.failure.as_reason())
        loading = health_loading(reply.status, text=reply.text)
        if reply.ok and (path != HEALTH or loaded_field):
            try:
                data = json.loads(reply.text) if reply.text else None
            except ValueError:
                data = None
            verdict = health_readiness(data, loaded_field=loaded_field)
            if verdict == "ok":
                return Health(True, reply.status, "ok")
            if verdict in ("loading", "unloaded"):
                return Health(False, reply.status, f"http_{reply.status}", loading=True,
                              idle_unloaded=verdict == "unloaded")
            return Health(False, reply.status, "readiness_fail")
        return Health(reply.ok, reply.status, "ok" if reply.ok else f"http_{reply.status}", loading)

    # -- endpoints de escrita -----------------------------------------------------------
    async def completion(self, target: Target, body: Mapping[str, Any], *,
                         timeout: float | None = None, model: str | None = None,
                         routed: bool = True, path: str = COMPLETION) -> dict:
        reply = await self.request(target, "POST", path, json_body=dict(body),
                                   timeout=self._budget(timeout, "handoff"), model=model,
                                   routed=routed)
        _require_ok(reply)
        return reply.data if isinstance(reply.data, dict) else {}

    def open_sse_chat(self, target: Target, body: Mapping[str, Any]):
        """Open one SSE probe response; caller owns the deadline and consumes the stream."""
        return self._session().post(
            target.url.rstrip("/") + CHAT, allow_redirects=False,
            headers={**target.headers, "Accept": "text/event-stream"}, json=dict(body),
        )

    async def chat(self, target: Target, raw: bytes, headers: Mapping[str, str], *,
                   path: str = CHAT, timeout: float | None = None):
        """POST cru do repasse: devolve a **resposta viva** (streaming/erro de quem chama).

        Nao le o corpo: o repasse trata SSE e o `finally: up.close()` e' dele. E' o mesmo
        `await session.post(...)` de antes — so' a URL, os cabecalhos e a traducao de falha
        passam a ter dono.
        """
        hdrs = {**target.headers, **headers}
        extra = {}
        if timeout is not None:
            extra["timeout"] = aiohttp.ClientTimeout(total=timeout)
        try:
            return await self._session().post(target.url.rstrip("/") + path, data=raw,
                                              headers=hdrs, **extra)
        except asyncio.CancelledError:
            raise
        except Exception as exc:                       # noqa: BLE001 - o tradutor e' aqui
            raise EngineFail(classify(exc)) from exc


# ---- helpers ---------------------------------------------------------------------------
def _body_text(raw: Any, r) -> str:
    """Texto do corpo com o charset do cabecalho (o mesmo que o `aiohttp` usaria)."""
    try:
        return raw.decode(r.charset or "utf-8", "replace") if isinstance(raw, bytes) else str(raw)
    except LookupError:                                # charset desconhecido no cabecalho
        return raw.decode("utf-8", "replace")


def _require_ok(reply: Reply) -> None:
    if not reply.ok:
        raise EngineFail(Failure("status", f"http_{reply.status}", reply.status))


def loading_message(data: Any = None, text: str = "") -> str | None:
    """Mensagem de erro do corpo de uma resposta (dict ja' decodificado ou texto cru).

    Aceita o formato do llama-server (`{"error":{"message":"..."}}`), o `error` como
    string e o `message` de topo. Corpo que nao e' JSON/objeto nao tem mensagem: `None`.
    """
    payload = data
    if payload is None and text:
        try:
            payload = json.loads(text)
        except ValueError:
            return None
    if not isinstance(payload, dict):
        return None
    err = payload.get("error")
    if isinstance(err, dict):
        msg = err.get("message")
        if isinstance(msg, str):
            return msg
    elif isinstance(err, str):
        return err
    msg = payload.get("message")
    return msg if isinstance(msg, str) else None


def health_loading(status: int, *, data: Any = None, text: str = "") -> bool:
    """`True` quando a amostra de `/health` e' a engine CARREGANDO (t2869).

    Condicao minima e fechada: **status 503** e mensagem de erro que COMECA com
    `Loading model` (sem caixa). Qualquer outro corpo/status continua sendo falha — o
    classificador nunca promove um 5xx desconhecido a "carga legitima".
    """
    if status != 503:
        return False
    msg = loading_message(data, text)
    return bool(msg) and msg.strip().lower().startswith(LOADING_MESSAGE)


def health_readiness(data: Any, *, loaded_field: str = "") -> str:
    """`ok`/`unloaded`/`loading`/`fail` do corpo JSON de readiness de um 200 (fail-closed).

    Com `loaded_field` o booleano manda; sem ele vale `loaded` e o `stage` de
    `/pool/readiness`: `unloaded` (ocioso, roteavel; proxima requisicao recarrega), `loading`
    (carga ativa) ou `ok`. Campo ausente, tipo errado ou contradicao nunca viram `ok`.
    """
    if not isinstance(data, dict):
        return "fail"
    if data.get("status") in ("error", "failed") or data.get("stage") == "failed":
        return "fail"
    if loaded_field:
        value = data.get(loaded_field)
        return "ok" if value is True else "unloaded" if value is False else "fail"
    stage = data.get("stage")
    loaded = data.get("loaded")
    if type(loaded) is bool:
        if not loaded:
            if stage in ("loading", "unloading"):
                return "loading"
            return "unloaded" if stage in (None, "unloaded") else "fail"
        return "ok" if stage in (None, "ready", "serving", "draining") else "fail"
    if stage in ("ready", "serving", "draining"):
        return "ok"
    if stage == "unloaded":
        return "unloaded"
    if stage in ("loading", "unloading"):
        return "loading"
    return "fail"


async def _read_reply(r, parse: str, max_body: int | None = None) -> Reply:
    """Le o corpo uma vez e decodifica conforme `parse` (aplicando a regra do aiohttp)."""
    status = r.status
    if parse == "none":
        if max_body is None or status == 204:
            await r.read()
            return Reply(status)
        # t2869: leitura LIMITADA — o `/health` precisa da mensagem de erro, nao do corpo
        # inteiro. O que sobra e' descartado com a conexao (o aiohttp nao reaproveita um
        # corpo lido pela metade), o que e' aceitavel para uma amostra de 64 KiB.
        return Reply(status, None, _body_text(await r.content.read(max_body), r))
    if status == 204:                       # 204 nao tem corpo (o aiohttp nao tenta JSON)
        await r.read()
        return Reply(status)
    raw = await r.read()
    text = _body_text(raw, r)
    if parse == "maybe":
        if not text:
            return Reply(status, None, text)
        try:
            return Reply(status, json.loads(text), text)
        except ValueError:
            return Reply(status, None, text)
    ctype = r.headers.get("Content-Type", "")
    if not 200 <= status < 300:
        # O status ja' e' o erro: quem chama olha o `Reply.status` antes do corpo (era a
        # ordem de TODOS os chamadores antes da S19). Corpo nao-JSON/ilegivel nao pode
        # mascarar o 503 com um erro de protocolo.
        try:
            return Reply(status, json.loads(text) if text else None, text)
        except ValueError:
            return Reply(status, None, text)
    if not _JSON_CT.match(ctype or ""):
        raise EngineFail(Failure("protocol", "ContentTypeError", status))
    try:
        return Reply(status, json.loads(text), text)
    except ValueError as exc:
        raise EngineFail(Failure("protocol", type(exc).__name__, status)) from exc
