"""Best-effort, content-free request telemetry. Never blocks the event loop on I/O."""
import datetime
import json
import logging
import logging.handlers
import math
import os
import queue
import re
import sys
import threading
import time

from aiohttp import web

from .paths import state_path

REQLOG_KEY = web.RequestKey('_reqlog', dict)
# HTTP status already committed to the client, independent of handler cleanup.
RESPONSE_STATUS_KEY = web.RequestKey('pool_response_status', int)
_log = logging.getLogger('pool_proxy.request_log')
# Aviso de descarte: no maximo um log a cada intervalo; o contador de descartes segue exato.
DROP_LOG_INTERVAL_S = 60.0
_drop_lock = threading.Lock()
_drops = {'queue_full': 0, 'write_error': 0}
_drops_unlogged = 0
_last_drop_log = None

_FIELDS = ('top_k', 'top_p', 'temperature', 'min_p', 'typical_p', 'tfs_z',
           'repeat_penalty', 'repeat_last_n', 'presence_penalty', 'frequency_penalty',
           'mirostat', 'mirostat_tau', 'mirostat_eta', 'dynatemp_range',
           'dynatemp_exponent', 'xtc_probability', 'xtc_threshold', 'n_probs',
           'seed', 'n', 'max_tokens', 'max_completion_tokens', 'n_predict')
_PRESENT = ('grammar', 'json_schema', 'logit_bias', 'response_format', 'samplers')
# t1524: knobs de raciocinio. Sao registrados como valor curto/bool, NUNCA com prompt/mensagem:
# a pergunta operacional e' "o que o cliente mandou chegou ao pool?" (propagacao, nao politica).
_THINK_TOP = ('reasoning_effort', 'enable_thinking', 'reasoning_budget', 'thinking_budget',
              'thinking_token_budget', 'preserve_thinking')
_THINK_CTK = ('enable_thinking', 'reasoning_effort', 'reasoning_budget', 'thinking_budget',
              'thinking_token_budget', 'preserve_thinking')
_TIMINGS = ('prompt_n', 'prompt_ms', 'prompt_per_token_ms', 'prompt_per_second',
            'predicted_n', 'predicted_ms', 'predicted_per_token_ms',
            'predicted_per_second', 'cache_n',
            # t2426/F-099: contadores do spec-dec. `draft_n` = tokens PROPOSTOS pelo drafter,
            # `draft_n_accepted` = aceitos na verificacao. Sao do corpo da resposta (o
            # `timings` do llama-server/ik_llama), NAO do log do servidor: a metrica nao
            # depende de `-lv 5` nem de parsear journal.
            'draft_n', 'draft_n_accepted')
# F-999/t3209: campos de tracing agentico. Todos sao rotulos/contadores opacos; nenhum
# texto de prompt, token bruto, chave, hash de conteudo ou mensagem entra no registro.
# `None` e' explicito: fonte ausente ou nao medida. `0` so' e' escrito quando a fonte
# mediu zero. Nenhum campo publicado pode ser chave de conteudo.
_AGENTIC_KEYS = frozenset((
    'request_id', 'attempt', 'prefix_share_tokens', 'cache_reuse_tokens',
    'reserve_tokens_requested', 'slot_epoch', 'board_epoch', 'slot', 'failed_reason',
))
# t2369: origem do pedido (rotulos, NUNCA conteudo). `model_group` = alias que o cliente pediu no
# LiteLLM (o hook `reasoning_router` repassa em `x-pool-model-group`); `campaign` = id da campanha
# do harness (`X-Park-Campaign`). Sao gravados so se parecerem rotulo (regex abaixo) — o log
# continua content-free: nada de texto livre, nada de hash do prompt.
HEADER_MODEL_GROUP = 'x-pool-model-group'
HEADER_CAMPAIGN = 'x-park-campaign'
_LABEL = re.compile(r'[A-Za-z0-9][A-Za-z0-9._/:+-]{0,63}\Z')
# F-999: identificadores opacos (request_id/epoch) podem comecar com `+`/`-`, como o
# `started_at` do coletor de saude, mas NAO podem conter espaco, parietes ou virgula.
_LABEL_CHARS = re.compile(r'[A-Za-z0-9._/:+-]{1,64}\Z')
# F-999: formato de classificacao de falha. Aceita rotulos de rota (`window:gpu_run`) e
# o motivo real do scheduler com parentese (`absent (engine_not_on_gpu)`), mas NAO texto
# livre, JSON, chaves estruturais ou frases com espacos separando palavras.
_FAILED_REASON_SHAPE = re.compile(
    r'\A[A-Za-z0-9][A-Za-z0-9._/:+-]{0,63}'
    r'(?: \([A-Za-z0-9][A-Za-z0-9._/:+-]{0,63}\))?\Z')
# Prefixo tipico de credencial: nunca entra no log, mesmo parecendo um rotulo opaco.
_SECRET_PREFIX = re.compile(r'(?i)\A(?:sk|pk|rk)-')
_queue = queue.Queue(maxsize=2048)
#: estado do escritor do log de request (handler aberto e caminho congelado; ver `reset()`)
_STATE = {'handler': None}
#: o laco escritor ja' foi iniciado (`start()`)? Sem ele, `reset()` nao tem o que esperar.
_STARTED = threading.Event()
# t1762: observador opcional de timings (TTFT->escalonador de testes). Recebe (backend, segundos).
_timings_observer = None
# t2426/F-099: observador opcional do registro FINAL (uma chamada por request, no `finish()`),
# usado pelo expositor (`Metrics.draft_observe`: profundidade efetiva do draft por modelo).
_response_observer = None


def set_timings_observer(fn) -> None:
    """Instala/limpa o observador de timings (best-effort; nunca derruba o request)."""
    global _timings_observer
    _timings_observer = fn


def set_response_observer(fn) -> None:
    """t2426/F-099: observador do registro final (dict), best-effort, uma vez por request.

    Fica no `finish()` de proposito: os `timings` de um stream chegam em varios eventos SSE e
    so o ultimo e' completo; observar ali contaria os tokens de draft mais de uma vez.
    """
    global _response_observer
    _response_observer = fn


def _knob(v):
    """Valor de knob de raciocinio, so se for escalar curto (bool/numero/string curta)."""
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)) and _number(v):
        return v
    if isinstance(v, str) and len(v) <= 24:
        return v
    return None


def _thinking(data):
    think = {}
    for k in _THINK_TOP:
        if k in data:
            v = _knob(data[k])
            if v is not None:
                think[k] = v
    ctk = data.get('chat_template_kwargs')
    if isinstance(ctk, dict):
        for k in _THINK_CTK:
            if k in ctk:
                v = _knob(ctk[k])
                if v is not None:
                    think['ctk.' + k] = v
    th = data.get('thinking')
    if isinstance(th, dict):
        t, b = _knob(th.get('type')), _knob(th.get('budget_tokens'))
        if t is not None:
            think['thinking.type'] = t
        if b is not None:
            think['thinking.budget_tokens'] = b
    return think


def _number(v):
    return type(v) in (int, float) and (type(v) is int or math.isfinite(v)) and abs(v) < 1e100


def _label(v):
    """Rotulo curto e opaco (alias/campanha) ou None. Qualquer outra coisa e' descartada."""
    if not isinstance(v, str):
        return None
    v = v.strip()
    return v if _LABEL.match(v) else None


def draft_depth(timings) -> dict | None:
    """t2426/F-099: `draft/rodada` = profundidade EFETIVA do draft, do `timings` da resposta.

    Formula oficial (t2423 §3): `draft_n / (predicted_n - draft_n_accepted)`. O denominador e'
    o numero de RODADAS de verificacao: em cada rodada o drafter prope `1 + aceitos_da_rodada`
    tokens, entao `predicted_n - draft_n_accepted` conta exatamente as rodadas — sem `-lv 5`,
    sem inferir nada do log do servidor, so com o corpo JSON que a engine ja devolve.

    Devolve `None` quando a engine nao especula (`draft_n <= 0`), quando o `timings` nao tem os
    tres campos (llama.cpp mainline nao publica `draft_n_accepted`) ou quando os numeros sao
    incoerentes (`predicted_n <= draft_n_accepted`): metrica ausente e' honesta; 0 nao e'.
    `per_round` sai com 4 casas (o t/s e o `draft_n` cru ficam em `timings`, sem arredondar).
    """
    if not isinstance(timings, dict):
        return None
    n, accepted, predicted = (timings.get('draft_n'), timings.get('draft_n_accepted'),
                             timings.get('predicted_n'))
    if not (_number(n) and _number(accepted) and _number(predicted)):
        return None
    n, accepted, predicted = int(n), int(accepted), int(predicted)
    rounds = predicted - accepted
    if n <= 0 or accepted < 0 or rounds <= 0:
        return None
    return {'n': n, 'accepted': accepted, 'rounds': rounds,
            'per_round': round(n / rounds, 4)}


def request_log_path():
    """POOL_REQUEST_LOG, senao <estado>/request-log.jsonl (ver `paths.state_dir()`)."""
    return os.environ.get('POOL_REQUEST_LOG', '').strip() or state_path('request-log.jsonl')


def drops():
    """Contadores de descarte desde o inicio do processo: fila cheia e falha de escrita."""
    with _drop_lock:
        return dict(_drops)


def _record_drop(reason, exc=None):
    global _drops_unlogged, _last_drop_log
    now = time.monotonic()
    with _drop_lock:
        _drops[reason] += 1
        _drops_unlogged += 1
        if _last_drop_log is not None and now - _last_drop_log < DROP_LOG_INTERVAL_S:
            return
        unlogged, _drops_unlogged = _drops_unlogged, 0
        _last_drop_log = now
        total = dict(_drops)
    _log.error('request-log: %d registro(s) descartado(s) desde o ultimo aviso (total: fila_cheia=%d, '
               'falha_escrita=%d); arquivo=%s; ultimo erro=%s: %s. Defina POOL_REQUEST_LOG ou '
               'POOL_PROXY_STATE_DIR para um diretorio gravavel.',
               unlogged, total['queue_full'], total['write_error'], request_log_path(),
               type(exc).__name__ if exc is not None else reason, exc if exc is not None else '')


class _CountingHandler(logging.handlers.RotatingFileHandler):
    """logging engole erro de escrita em handleError; aqui ele vira descarte contado e logado."""

    def handleError(self, record):
        _record_drop('write_error', sys.exc_info()[1])


def _emit(state, record):
    """Escreve um registro. Erro de abertura propaga para o chamador, que conta o descarte."""
    try:
        if state['handler'] is None:
            state['handler'] = _CountingHandler(request_log_path(), maxBytes=10*1024*1024,
                                                backupCount=5, encoding='utf-8', delay=True)
        state['handler'].emit(logging.makeLogRecord({'msg': json.dumps(record, separators=(',', ':'), allow_nan=False),
                                                     'levelno': logging.INFO, 'levelname': 'INFO'}))
    except Exception as exc:
        _close(state)
        _record_drop('write_error', exc)


def _close(state):
    handler = state['handler']
    state['handler'] = None
    if handler is not None:
        try:
            handler.close()
        except Exception:
            pass


def _run():
    state = _STATE
    while True:
        record = _queue.get()
        try:
            _emit(state, record)
        finally:
            _queue.task_done()


def reset():
    """Fecha o handler do log de request (o proximo registro reabre no `request_log_path()`).

    O escritor e' um singleton de PROCESSO: o caminho e' resolvido na primeira gravação e fica
    congelado no handler aberto (uma vez por vida do processo, em produção). Em teste isso
    vaza entre arquivos: o `POOL_REQUEST_LOG` de um teste posterior era ignorado e o arquivo
    dele nunca aparecia (t2493 — `test_t2369_request_log_origin` intermitente). Tambem serve
    para operador: depois de mudar `POOL_REQUEST_LOG`/`POOL_PROXY_STATE_DIR`, `reset()` faz a
    próxima linha ir para o caminho novo.
    """
    try:
        if _STARTED.is_set():
            _queue.join()      # não fecha com registro em voo (o `_emit` reabriria o antigo)
    except Exception:
        pass
    _close(_STATE)


def start():
    try:
        if not _STARTED.is_set():
            threading.Thread(target=_run, name='request-log', daemon=True).start()
            _STARTED.set()
    except Exception:
        pass


def begin(request):
    try:
        request[REQLOG_KEY] = {'timestamp': datetime.datetime.now(datetime.timezone.utc).isoformat(),
                              '_start': time.monotonic(), 'model': None, 'backend': None,
                              'prompt_tokens': None, 'generation_tokens': None,
                              # t2401: sessao e residencia virtual na admissao (ver `session`/
                              # `slot_state`); `None`/`absent` quando o pool nao sabe.
                              'sid': None, 'slot_state': None,
                              # t2409: residencia virtual pos-despacho (`slot_state_after`).
                              'slot_state_after': None,
                              'slot': None, 'timings': {}, 'sampling': {},
                              # F-999: toda linha Declara os campos de tracing. `None` =
                              # nao medido; `0` so' entra quando a fonte mediu zero.
                              'request_id': None, 'attempt': None,
                              'prefix_share_tokens': None, 'cache_reuse_tokens': None,
                              'reserve_tokens_requested': None,
                              'slot_epoch': None, 'board_epoch': None,
                              'failed_reason': None}
    except Exception:
        pass


def body(request, data, models):
    try:
        rec = request[REQLOG_KEY]
        model = data.get('model')
        if isinstance(model, str) and model in models:
            rec['model'] = model
        rec['sampling'] = {k: data[k] for k in _FIELDS if k in data and _number(data[k])}
        rec['sampling'].update({k + '_present': bool(data[k]) for k in _PRESENT if k in data})
        if isinstance(data.get('stream'), bool):
            rec['stream'] = data['stream']
        think = _thinking(data)
        if think:
            rec['thinking'] = think
    except Exception:
        pass


def origin(request, headers):
    """t2369: origem do pedido — `origin.model_group` e `origin.campaign`.

    `headers` e' o cabecalho do pedido que chegou ao pool (aiohttp `CIMultiDictProxy`, portanto
    case-insensitive). Sem os dois cabecalhos o registro nao ganha o campo (trafico antigo).
    """
    try:
        rec = request[REQLOG_KEY]
        group = _label(headers.get(HEADER_MODEL_GROUP))
        campaign = _label(headers.get(HEADER_CAMPAIGN))
        if group or campaign:
            rec['origin'] = {k: v for k, v in (('model_group', group), ('campaign', campaign))
                             if v is not None}
    except Exception:
        pass


def get_origin(request) -> dict:
    """t2377 item 6: `origin` gravado por `origin()` (dict vazio quando nao declarado)."""
    try:
        origin = request[REQLOG_KEY].get('origin')
        return origin if isinstance(origin, dict) else {}
    except Exception:
        return {}


#: Residencias possiveis de uma sessao na tabela do G4b (t2299).
SLOT_STATES = ('vram', 'host', 'absent')


def session(request, sid):
    """t2401 item 1: sessao do turno no request-log.

    `sid` = `x-session-id` do cliente ou o hash em cadeia do `LowSessions` (mesma chave que
    o pool usa para possuir slot/cofre/sessao virtual). E' um **rotulo opaco** (mesma
    regex do `origin`): nao e' conteudo de prompt e nao e' hash de prompt principal.
    """
    try:
        request[REQLOG_KEY]['sid'] = _label(sid)
    except Exception:
        pass


def slot_state_after(request, state):
    """t2409 (t2401 sug. 4): residencia virtual DEPOIS do despacho (`_finalize_dispatch`).

    `slot_state` (admissao) e `slot_state_after` (pos-despacho) na mesma linha provam no
    proprio request-log o efeito da politica: `host` -> `vram` significa que o turno pagou
    restore e a sessao voltou a VRAM; `host` -> `host` significa que o turno rodou frio (a
    restore nao aconteceu). `None` = nao medido (linha que saiu antes de haver lease, ex. os
    503 de decisao); com a flag do G4b desligada o valor e' `absent`.
    """
    try:
        if state is None:
            return
        value = str(state).strip().lower()
        request[REQLOG_KEY]['slot_state_after'] = value if value in SLOT_STATES else None
    except Exception:
        pass


def slot_state(request, state):
    """t2401 item 1: residencia virtual da sessao NA HORA DA ADMISSAO (`vram|host|absent`).

    `host` = o KV da sessao esta no cofre (o turno vai pagar restore); `vram` = residente
    (o turno aproveita o prefixo no slot); `absent` = sem KV em lugar nenhum (prefill
    frio) — e tambem o valor com a flag do G4b desligada, quando nao existe residencia
    virtual a registrar. Valor fora do vocabulario nunca entra no arquivo.
    """
    try:
        value = str(state or '').strip().lower()
        request[REQLOG_KEY]['slot_state'] = value if value in SLOT_STATES else 'absent'
    except Exception:
        pass


def prefix(request, *, backend=None, best_other=None, product=None, prompt_tokens=None):
    """t2369: prefixo reaproveitavel medido pelo probe exp24, por request.

    `backend`    tokens do prompt que casam com o prefixo residente no backend escolhido;
    `best_other` o mesmo numero no melhor OUTRO slot do mesmo produto (teto do parque);
    `prompt_tokens` denominador exato do probe (quando houve tokenizacao);
    `product`    rotulo do produto (27b/35b/flashnext/...), quando o parque declara.

    So contagens: nenhum texto, nenhum hash do prompt. `None` = nao medido (backend sem exp24,
    ex. router ou engine antiga) — distinto de 0, que e' "medido e sem prefixo".
    """
    try:
        entry = {}
        if _number(backend) and backend >= 0:
            entry['backend'] = int(backend)
        if _number(best_other) and best_other >= 0:
            entry['best_other'] = int(best_other)
        if not entry:
            return
        label = _label(product)
        if label:
            entry['product'] = label
        if _number(prompt_tokens) and prompt_tokens > 0:
            entry['prompt_tokens'] = int(prompt_tokens)
        request[REQLOG_KEY]['prefix_reusable_tokens'] = entry
    except Exception:
        pass


def cold(request, reason, backend=None, product=None):
    """t2616/C12: marca o request como o turno que PAGOU o prefill frio de uma sessao.

    O pool perdeu o KV da sessao (migracao `cold_fallback`) e este turno reprefila do zero. A
    marca vai no registro final; o observador do expositor converte `timings.prompt_ms` em
    `pool_scheduler_cold_s_paid_seconds_total{backend,product,reason}`. So' rotulos — nenhum
    texto de prompt. Chamar uma vez por request (a primeira marca vence).
    """
    try:
        rec = request[REQLOG_KEY]
        if rec.get("cold_kv") is not None:
            return
        entry = {"reason": _label(reason) or "cold"}
        label_b, label_p = _label(backend), _label(product)
        if label_b:
            entry["backend"] = label_b
        if label_p:
            entry["product"] = label_p
        rec["cold_kv"] = entry
    except Exception:
        pass


def migration_econ(request, entry) -> None:
    """MIGRACAO-KV: decisao migrar/recomputar/esperar (modo sombra ou aplicado). So' rotulos
    e numeros (custos estimados em s, tokens, backends); nenhum texto de prompt."""
    if not isinstance(entry, dict):
        return
    try:
        request[REQLOG_KEY]["migration_econ"] = dict(entry)
    except Exception:
        pass


def get_cold(request) -> dict | None:
    """Marca de prefill frio gravada por `cold()` (`None` = o turno nao pagou prefill frio)."""
    try:
        entry = request[REQLOG_KEY].get("cold_kv")
        return entry if isinstance(entry, dict) else None
    except Exception:
        return None


def backend(request, name, reason=None, handoff=None):
    try:
        rec = request[REQLOG_KEY]
        rec['backend'] = name
        if reason is not None:
            rec['reason'] = reason
        if handoff is not None:
            rec['handoff'] = handoff
    except Exception:
        pass


def handoff_outcome(request, outcome: str):
    try:
        rec = request[REQLOG_KEY]
        rec['handoff'] = outcome
    except Exception:
        pass


def get_handoff(request) -> str | None:
    try:
        return request[REQLOG_KEY].get('handoff')
    except Exception:
        return None


# t2405/F-055: motivo declarado do cold prefill (a restore foi recusada ANTES de tentar).
# Fica no mesmo registro do request-log e vira `X-Pool-Reason: <rota>+<motivo>` na resposta
# servida, para o cliente/operador ver que o turno gastou prefill de proposito.
def cold_prefill_reason(request, reason: str | None) -> None:
    if not reason:
        return
    try:
        rec = request[REQLOG_KEY]
        cold = rec.setdefault('cold_prefill', {})
        cold[str(reason)] = int(cold.get(str(reason), 0)) + 1
    except Exception:
        pass


def get_cold_prefill(request) -> str:
    try:
        cold = request[REQLOG_KEY].get('cold_prefill') or {}
        return ','.join(sorted(str(k) for k in cold))
    except Exception:
        return ''


# t2827: o motivo REAL da recusa vive no cabecalho `X-Pool-Reason` desde a t2395/t2523, mas
# nunca entrava no request-log: classificar 503 (55% dos pedidos de 03-07/12) exigia cruzar
# journal x codigo a mao. Aqui ele vira campo do registro, com o MESMO alfabeto de `_label`
# (sem espaco/parentese) e truncado em 64: e rotulo de politica, nunca conteudo de prompt.
_REASON_SUB = re.compile(r'[^A-Za-z0-9._/:+-]+')


# ---------------------------------------------------------------------------
# F-999/t3209: setters content-free para tracing agentico.
#
# Nao ha' prompt, mensagem, token bruto, chave de API nem hash de conteudo aqui: os valores
# aceitos sao rotulo curto (`_label`), inteiro nao negativo ou contador limitado. Todo setter
# e' best-effort (nunca levanta para o pedido), idempotente na primeira medicao e grava `None`
# explicitamente quando a fonte nao tem o dado (distinto de `0`, que e' medicao real zero).
# ---------------------------------------------------------------------------
def _opaque(value, *, max_len: int = 64) -> str | None:
    """Identificador opaco, NAO texto livre: letras/digitos e `._/:+-` somente.

    Diferente de `_label`, nao exige que o primeiro caractere seja alfanumerico: epochs
    reais do coletor de saude tem forma `pid:started_at`, onde `started_at` pode comecar
    com `+` ou `-`. Qualquer caractere FORA desse alfabeto (espaco, parietes, virgula,
    abertura de JSON) faz o valor ser recusado por inteiro — substituir por `_` deixaria
    `SEGREDO do prompt` entrar como rotulo e violaria o contrato content-free.
    """
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text or len(text) > max_len or not _LABEL_CHARS.match(text):
        return None
    if _SECRET_PREFIX.match(text):
        return None
    return text


def _set_count(request, key, value) -> None:
    """Contador inteiro nao negativo ou None. `False`/texto nao viram zero inventado."""
    try:
        rec = request[REQLOG_KEY]
        if type(value) is int and 0 <= value <= 2**31 - 1:
            rec[key] = value
        elif value is None:
            rec[key] = None
    except Exception:
        pass


def request_id(request, value) -> None:
    """`x-request-id` do cliente ou id interno do scheduler: rotulo opaco, nunca conteudo.

    O id gerado pelo scheduler e' UUID hex; tambem aceita a forma `pid:started_at`. Espacos,
    parietes e tamanho acima de 64 sao descartados em vez de virar texto livre no arquivo.
    """
    try:
        request[REQLOG_KEY]['request_id'] = _opaque(value)
    except Exception:
        pass


def attempt(request, value) -> None:
    """Tentativa de despacho (1-based): contador inteiro ou None quando nao ha tentativa."""
    _set_count(request, 'attempt', value)


def prefix_share_tokens(request, value) -> None:
    """`n_prefix_shared` do probe `/slots` da engine; `None` se a engine nao mede.

    O fork com `--prefix-share` publica o contador por slot; este setter NAO infere o valor
    de `cache_n`, `prefix_reusable_tokens` ou do tamanho da mensagem: reuso medido em outro
    lugar nao e' prefixo compartilhado com slot doador.
    """
    _set_count(request, 'prefix_share_tokens', value)


def cache_reuse_tokens(request, value) -> None:
    """Tokens de prefixo reaproveitados no slot escolhido (probe exp24 ou `cache_n`)."""
    _set_count(request, 'cache_reuse_tokens', value)


def reserve_tokens(request, value) -> None:
    """Reserva de saida pedida pelo cliente/scheduler (`max_tokens` declarado)."""
    _set_count(request, 'reserve_tokens_requested', value)


def slot_epoch(request, slot, epoch) -> None:
    """Slot e epoch observados no despacho. Ambos opacos; um sem o outro nao e' publicado.

    `slot` e' inteiro nao negativo e `epoch` e' identificador opaco (pode incluir `:`).
    Ao desconhecer um dos dois, os campos ficam `None` — nunca se inventa epoch a partir
    do nome da engine ou do prompt.
    """
    try:
        rec = request[REQLOG_KEY]
        epoch_label = _opaque(epoch)
        if type(slot) is int and 0 <= slot <= 2**31 - 1 and epoch_label:
            rec['slot'] = slot
            rec['slot_epoch'] = epoch_label
    except Exception:
        pass


def board_epoch(request, epoch) -> None:
    """Epoch do board/engine no instante do despacho (identificador opaco ou None)."""
    try:
        request[REQLOG_KEY]['board_epoch'] = _opaque(epoch)
    except Exception:
        pass


def failed_reason(request, reason) -> None:
    """Classificacao CURTA de falha/evitabilidade, nunca mensagem livre.

    Aceita o vocabulary de `X-Pool-Reason` (`window:gpu_run`) e a forma real do
    scheduler `absent (engine_not_on_gpu)`; o parentese e' normalizado para `_`
    (`absent_engine_not_on_gpu`), o mesmo resultado de `refusal()`. Texto livre,
    JSON, mais de um grupo entre parietes e prefixo de credencial (`sk-...`) sao
    recusados por inteiro — nunca truncados para virar rotulo plausivel.
    """
    try:
        if not isinstance(reason, str):
            return
        text = reason.strip()
        if not text or len(text) > 64 or not _FAILED_REASON_SHAPE.match(text):
            return
        if _SECRET_PREFIX.match(text):
            return
        slug = _REASON_SUB.sub('_', text).strip('_')
        if slug and _LABEL.match(slug):
            request[REQLOG_KEY]['failed_reason'] = slug
    except Exception:
        pass


def agentic_fields(request) -> dict:
    """Retrato somente-leitura dos campos F-999 (copia; nunca devolve o dict do request)."""
    try:
        return {k: request[REQLOG_KEY][k] for k in _AGENTIC_KEYS}
    except Exception:
        return {k: None for k in _AGENTIC_KEYS}


def refusal(request, reason):
    """Motivo da recusa (`X-Pool-Reason`, ex. `window`, `setup_unavailable`, `host_cap`).

    Chamado pela borda HTTP quando a resposta sai com status >= 400 e o cabecalho existe;
    cobre todos os sitios de recusa (admissao, janela, setup, fila) sem repetir a chamada em
    cada um. Valor invalido/ausente nao cria o campo.
    """
    try:
        if not isinstance(reason, str):
            return
        slug = _REASON_SUB.sub('_', reason.strip()).strip('_')[:64]
        if slug and _LABEL.match(slug):
            request[REQLOG_KEY]['refusal'] = slug
    except Exception:
        pass


def schema(request, events):
    """t1526: contagens do reparo de JSON Schema antes do forward. Nunca o texto do pattern."""
    try:
        ev = {f'{action}:{reason}': n for action, reason, n in events}
        if ev:
            request[REQLOG_KEY]['schema'] = ev
    except Exception:
        pass


def generation_tokens(request):
    """Actual completion count from usage/terminal timings; None if upstream omitted it."""
    value = request.get(REQLOG_KEY, {}).get('generation_tokens')
    return int(value) if _number(value) and 0 <= value <= 2**31 - 1 else None


def response(request, raw):
    try:
        obj = json.loads(raw)
        if not isinstance(obj, dict):
            return
        rec = request[REQLOG_KEY]
        usage = obj.get('usage')
        if isinstance(usage, dict):
            for source, dest in (('prompt_tokens', 'prompt_tokens'), ('completion_tokens', 'generation_tokens')):
                v = usage.get(source)
                if _number(v) and v >= 0:
                    rec[dest] = v
        timings = obj.get('timings')
        if isinstance(timings, dict):
            for k in _TIMINGS:
                if _number(timings.get(k)):
                    rec['timings'][k] = timings[k]
            # t2426/F-099: metrica derivada do spec-dec, publicada junto do registro.
            draft = draft_depth(rec['timings'])
            if draft is not None:
                rec['draft'] = draft
            # prompt_n is only newly evaluated tokens; cache_n is the reused prefix.
            if (rec['prompt_tokens'] is None and _number(timings.get('prompt_n'))
                    and _number(timings.get('cache_n'))):
                rec['prompt_tokens'] = timings['prompt_n'] + timings['cache_n']
            if rec['generation_tokens'] is None and _number(timings.get('predicted_n')):
                rec['generation_tokens'] = timings['predicted_n']
        for k in ('id_slot', 'slot_id'):
            if _number(obj.get(k)):
                rec['slot'] = obj[k]
        obs = _timings_observer
        prompt_ms = rec['timings'].get('prompt_ms')
        if obs is not None and _number(prompt_ms) and prompt_ms >= 0 and rec.get('backend'):
            try:
                obs(rec['backend'], float(prompt_ms) / 1000.0)
            except Exception:
                pass
    except Exception:
        pass


class SSE:
    def __init__(self, request):
        self.request = request
        self.buffer = b''
        self.discard = False

    def feed(self, chunk):
        try:
            # Only keep a bounded partial line. Oversized lines are discarded until newline.
            for part in chunk.splitlines(keepends=True):
                end = part.endswith(b'\n')
                if not self.discard:
                    if len(self.buffer) + len(part) > 65536:
                        self.buffer = b''
                        self.discard = True
                    else:
                        self.buffer += part
                if end:
                    if not self.discard and self.buffer.startswith(b'data:'):
                        response(self.request, self.buffer[5:].strip())
                    self.buffer = b''
                    self.discard = False
        except Exception:
            self.buffer = b''
            self.discard = True


def finish(request, status):
    try:
        rec = request[REQLOG_KEY]
        rec['duration_ms'] = round((time.monotonic() - rec.pop('_start')) * 1000, 2)
        rec['status'] = int(status)
    except Exception:
        return
    # t2426/F-099: o expositor ve o registro FINAL do request (uma vez so, com `draft` ja
    # derivado). Best-effort e antes da fila: metrica nao depende de o disco estar escrevendo.
    obs = _response_observer
    if obs is not None:
        try:
            obs(rec)
        except Exception:
            pass
    try:
        _queue.put_nowait(rec)
    except queue.Full:
        _record_drop('queue_full')
