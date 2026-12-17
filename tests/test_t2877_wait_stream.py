"""t2877/L1 — ESPERA IN-BAND: `200` + SSE de posicao enquanto o pedido nao e' admitido.

O que este arquivo prova (os portoes do brief, cada um com o seu caso):

1. **formato do chunk** — todo frame de espera e' `chat.completion.chunk` com
   `choices[0].index` e `finish_reason` presentes: e' o defeito do `changelog/v280.md` do
   llama-swap, que travou o stream do LiteLLM quando o chunk de loading ia sem `index`;
2. **emenda** — N chunks de espera + M chunks do engine + `[DONE]`, lidos por um parser SSE
   ESTRITO (frame vazio, frame sem `data: ` e ausencia de `[DONE]` reprovam);
3. **recusa tardia** — a admissao falha DEPOIS do 200: frame de erro + `[DONE]` no mesmo
   stream, e o status HTTP nao e' reescrito (ja' estava no fio);
4. **flag desligada** — bytes de resposta iguais ao de hoje (golden), sem cabecalho, sem
   frame e sem serie de metrica nova;
5. **`stream: false`** — identico mesmo com a flag ligada;
6. **posicao na fila** — `scheduler.queue_position` e' leitura pura (nao reordena, nao
   expira, nao toca no relogio) e o texto do chunk sai dela;
7. **caminho do `GlobalScheduler`** — `_chat_scheduled` -> `_dispatch_scheduled` com um
   scheduler MINIMO (os dois pontos em que a espera acontece de verdade em producao).

A medicao com o LiteLLM real na frente (portao 1 do brief) e' `work/t2877/harness/`: ela
precisa de processo, porta e venv proprios, entao nao cabe no pytest.
"""
from __future__ import annotations

import asyncio
import json
import time
from types import SimpleNamespace

import pytest

from conftest import Fake

U = [{"role": "user", "content": "oi"}]

#: Tempos de relogio REAL (o writer usa `asyncio.wait_for`): pequenos para o caso ser rapido,
#: com folga suficiente para nao ficar instavel numa maquina carregada.
AJUSTES = {"wait_stream_s": 30.0, "wait_stream_after_s": 0.15, "wait_stream_every_s": 0.05}

#: Resposta do engine falso (`conftest.Fake`, 3 chunks) com a flag desligada — o golden.
GOLDEN = (b'data: {"b":"a","i":0}\n\n'
          b'data: {"b":"a","i":1}\n\n'
          b'data: {"b":"a","i":2}\n\n'
          b'data: [DONE]\n\n')


# ----------------------------------------------------------------------------- helpers
def parse_sse(corpo: bytes) -> list[bytes]:
    """Parser SSE ESTRITO: nenhum frame vazio, todo frame comeca com `data: `."""
    frames = []
    for bloco in corpo.split(b"\n\n"):
        if not bloco:
            continue
        assert bloco.strip(), "frame SSE vazio no meio do stream"
        assert bloco.startswith(b"data: "), f"frame fora do formato SSE: {bloco!r}"
        frames.append(bloco[len(b"data: "):])
    return frames


def chunks_de_espera(frames: list[bytes]) -> list[dict]:
    """Os frames de espera (`chat.completion.chunk`) que abriram o stream."""
    out = []
    for frame in frames:
        if frame == b"[DONE]":
            break
        try:
            dados = json.loads(frame)
        except ValueError:
            break
        if dados.get("object") != "chat.completion.chunk":
            break
        out.append(dados)
    return out


def chunks_do_engine(frames: list[bytes], nome: str = "a") -> list[dict]:
    out = []
    for frame in frames:
        if not frame.startswith(b"{"):
            continue
        dados = json.loads(frame)
        if dados.get("b") == nome:
            out.append(dados)
    return out


async def pedido(p, *, stream=True, extra=None):
    """(status, headers, corpo) de um POST ao pool — lido em UMA peca."""
    body = {"model": "pool", "messages": U, "stream": stream, **(extra or {})}
    async with p.http.post(p.url + "/v1/chat/completions", json=body) as r:
        return r.status, dict(r.headers), await r.read()


async def pedido_com_tempo(p, *, extra=None):
    """Igual, mas cronometra o PRIMEIRO byte (TTFT do 200 antecipado)."""
    body = {"model": "pool", "messages": U, "stream": True, **(extra or {})}
    inicio = time.monotonic()
    primeiro = None
    pedacos = []
    async with p.http.post(p.url + "/v1/chat/completions", json=body) as r:
        async for pedaco in r.content.iter_any():
            if primeiro is None:
                primeiro = time.monotonic() - inicio
            pedacos.append(pedaco)
        return r.status, dict(r.headers), b"".join(pedacos), primeiro


async def metricas(p) -> str:
    async with p.http.get(p.url + "/metrics") as r:
        return await r.text()


# --------------------------------------------------------------------- 1. o chunk (v280)
def test_chunk_de_espera_e_chat_completion_chunk_valido():
    from pool_proxy.http.wait_stream import chunk_payload, frame

    payload = chunk_payload("local/27b", "fila #3", 1_800_000_000.7)
    assert payload["object"] == "chat.completion.chunk"
    assert payload["created"] == 1_800_000_000
    assert payload["model"] == "local/27b"
    (escolha,) = payload["choices"]
    # os tres campos do v280: sem `index` o LiteLLM calcula `index + 1` e mata o stream
    assert escolha["index"] == 0
    assert escolha["finish_reason"] is None
    assert escolha["delta"] == {"reasoning_content": "fila #3"}

    dados = frame(payload)
    assert dados.startswith(b"data: ") and dados.endswith(b"\n\n")
    assert json.loads(dados[len(b"data: "):]) == payload
    # o fio nao depende de charset: `ensure_ascii` (o texto pode ter "→") sai ASCII
    dados.decode("ascii")


def test_frame_de_erro_tem_envelope_do_pool_e_motivo():
    from pool_proxy.http.wait_stream import error_payload, frame

    erro = error_payload("fila de a esgotada", status=503, reason="queue_timeout")
    assert erro["error"]["type"] == "pool_error_after_200"
    assert erro["error"]["code"] == 503
    assert erro["error"]["reason"] == "queue_timeout"
    assert json.loads(frame(erro)[len(b"data: "):]) == erro


def test_corpo_mensagem_nao_ecoa_corpo_arbitrario():
    """O frame de erro so' pode sair do envelope do pool — nunca de um corpo do engine."""
    from aiohttp import web
    from pool_proxy.http.wait_stream import corpo_mensagem

    ok = web.json_response({"error": {"message": "pool indisponivel: fila de a esgotada"}},
                           status=503, headers={"X-Pool-Reason": "queue_timeout"})
    assert corpo_mensagem(ok) == ("pool indisponivel: fila de a esgotada", "queue_timeout")
    lixo = web.Response(status=502, body=b"<html>prompt do usuario</html>")
    assert corpo_mensagem(lixo)[0].startswith("pool indisponivel")


# ------------------------------------------------------------------ 2/4/5. contrato HTTP
async def test_flag_desligada_bytes_identicos_ao_de_hoje(env):
    """Golden: sem a flag o stream e' EXATAMENTE o de hoje (nenhum byte, nenhum cabecalho)."""
    a = Fake("a")
    p = await env([a], [{}])
    status, headers, corpo = await pedido(p)
    assert status == 200
    assert corpo == GOLDEN
    assert "X-Pool-Wait-Stream" not in headers
    assert "pool_wait_stream" not in await metricas(p)


async def test_flag_ligada_com_admissao_imediata_nao_escreve_nada(env):
    """Flag ligada + admissao dentro de `wait_stream_after_s` = golden de hoje, byte a byte."""
    a = Fake("a")
    p = await env([a], [{}], **AJUSTES)
    status, headers, corpo = await pedido(p)
    assert status == 200
    assert corpo == GOLDEN
    assert "X-Pool-Wait-Stream" not in headers


async def test_stream_false_continua_json_mesmo_com_a_flag_ligada(env):
    a = Fake("a", delay=0.4)
    p = await env([a], [{}], **AJUSTES)
    status, headers, corpo = await pedido(p, stream=False)
    assert status == 200
    assert "text/event-stream" not in headers.get("Content-Type", "")
    assert "X-Pool-Wait-Stream" not in headers
    assert json.loads(corpo) == {"backend": "a", "choices": []}


# ---------------------------------------------------------------- 2. emenda + 3. recusa
async def test_emenda_de_N_chunks_de_espera_com_M_do_engine(env):
    """A espera abre o 200, o engine escreve no MESMO writer e o stream nao morre."""
    from conftest import Fake

    a = Fake("a")
    p = await env([a], [{}], **AJUSTES)
    st = p.app.pool.states["a"]
    await st.sem.acquire()                       # o unico slot esta' ocupado
    try:
        task = asyncio.ensure_future(pedido_com_tempo(p))
        await asyncio.sleep(0.45)                # > after_s: a espera in-band abre
        st.sem.release()                         # admissao
        status, headers, corpo, ttft = await asyncio.wait_for(task, 15)
    finally:
        st.sem.release()

    assert status == 200
    assert headers.get("X-Pool-Wait-Stream") == "1"
    assert ttft is not None and ttft <= AJUSTES["wait_stream_after_s"] + 0.4

    frames = parse_sse(corpo)
    assert frames and frames[-1] == b"[DONE]"
    assert frames.count(b"[DONE]") == 1, "um unico [DONE] fecha o stream"
    espera = chunks_de_espera(frames)
    engine = chunks_do_engine(frames)
    assert len(espera) >= 1, corpo
    assert len(engine) == 3, corpo
    # ordem: TODO chunk de espera vem antes do primeiro chunk do engine
    primeiro_engine = next(i for i, f in enumerate(frames) if f.startswith(b'{"b"'))
    ultima_espera = max(i for i, f in enumerate(frames)
                        if f.startswith(b'{') and json.loads(f).get("object")
                        == "chat.completion.chunk")
    assert ultima_espera < primeiro_engine
    for chunk in espera:
        texto = chunk["choices"][0]["delta"]["reasoning_content"]
        # o texto e' ROTULO de estado: posicao/troca/espera — nunca conteudo de prompt
        assert texto == "aguardando" or texto.startswith(("fila #", "setup ", "on_demand "))
    assert "pool_wait_stream_total{resultado=\"servido\"} 1" in await metricas(p)


async def test_recusa_tardia_vira_frame_de_erro_sem_reescrever_status(env):
    """O 200 ja' saiu e a admissao falha: frame de erro + `[DONE]`, status intacto."""
    a = Fake("a")
    p = await env([a], [{}], **{**AJUSTES, "queue_timeout_s": 0.7,
                                "wait_stream_after_s": 0.1})
    st = p.app.pool.states["a"]
    await st.sem.acquire()                       # nunca libera: o acquire estoura o prazo
    try:
        status, headers, corpo = await asyncio.wait_for(pedido(p), 15)
    finally:
        st.sem.release()

    assert status == 200, "o status nao pode ser reescrito depois do 200"
    assert headers.get("X-Pool-Wait-Stream") == "1"
    assert not a.requests, "a recusa aconteceu antes de qualquer pedido ao engine"
    frames = parse_sse(corpo)
    assert frames[-1] == b"[DONE]" and frames.count(b"[DONE]") == 1
    erro = json.loads(frames[-2])                # o erro vem imediatamente antes do [DONE]
    assert erro["error"]["type"] == "pool_error_after_200"
    assert erro["error"]["code"] == 503
    # o motivo e' o que o pool de hoje usa no 503 de fila estourada sem backend de spill
    assert erro["error"]["reason"] == "upstream_error"
    assert "fila de a esgotada" in erro["error"]["message"]
    assert all(f.startswith(b'{"object": "chat.completion.chunk"') for f in frames[:-2]), corpo
    expositor = await metricas(p)
    assert 'pool_wait_stream_total{resultado="erro_apos_200"} 1' in expositor
    assert "pool_wait_stream_seconds_count" in expositor


# ------------------------------------------------------------- 6. posicao na fila (pura)
def _queued(seq: int, rid: str, product: str = "27b", **kw):
    from pool_proxy.scheduler import Priority
    from pool_proxy.scheduler.queue import QueuedRequest

    loop = asyncio.get_running_loop()
    return QueuedRequest(
        request_id=rid, session_id=f"s-{rid}", product=product, prompt_tokens=10,
        max_tokens=10, priority=Priority.INTERACTIVE, enqueued_at=float(seq),
        deadline=10_000.0, allow_cold_fallback=None,
        future=loop.create_future(), enq_seq=seq, **kw)


async def test_queue_position_e_leitura_pura():
    from pool_proxy.scheduler import GlobalScheduler

    class _S(GlobalScheduler):          # o metodo so' le `self.queue`: sem `__init__`
        def __init__(self):
            self.queue = []

    s = _S()
    a, b, c = _queued(1, "a"), _queued(2, "b"), _queued(3, "c")
    s.queue = [a, b, c]
    antes = [q.request_id for q in s.queue]

    assert s.queue_position("a") == {"position": 1, "queued": 3, "product": "27b"}
    assert s.queue_position("c") == {"position": 3, "queued": 3, "product": "27b"}
    assert [q.request_id for q in s.queue] == antes, "leitura pura: a fila nao muda"
    assert a.enq_seq == 1 and a.deadline == 10_000.0

    b.dispatched = True                            # admitido: nao esta' mais na fila
    assert s.queue_position("b") == {}
    assert s.queue_position("c") == {"position": 2, "queued": 3, "product": "27b"}
    c.cancelled = True
    assert s.queue_position("c") == {}
    assert s.queue_position("") == {}
    assert s.queue_position(None) == {}
    assert s.queue_position("nao-existe") == {}


async def test_texto_da_fase_sai_da_posicao_da_troca_e_do_on_demand():
    from pool_proxy.app import App

    app = App.__new__(App)
    app.scheduler = SimpleNamespace(
        setup="S-MIX", switching=None,
        queue_position=lambda rid: {"position": 3, "queued": 5, "product": "27b"},
        serves_product=lambda produto: False,
        on_demand=SimpleNamespace(enabled=False))
    ws = SimpleNamespace(request_id="r1", product="27b")

    assert app._wait_stream_text(ws) == "fila #3"
    app.scheduler.switching = "S-INK"
    assert app._wait_stream_text(ws) == "setup S-MIX→S-INK"
    app.scheduler.switching = None
    app.scheduler.on_demand = SimpleNamespace(enabled=True, accepts=lambda produto: True)
    assert app._wait_stream_text(ws) == "on_demand 27b"
    app.scheduler.on_demand = SimpleNamespace(enabled=False)
    app.scheduler.queue_position = lambda rid: {}
    assert app._wait_stream_text(ws) == "aguardando"
    # nenhum rotulo carrega sessao, prompt, cofre ou chave
    assert "s-" not in app._wait_stream_text(ws)


# --------------------------------------------------- 7. o caminho do GlobalScheduler
class _Lease:
    """O que `_dispatch_scheduled` le' de um `AdmissionLease` (e nada mais)."""

    def __init__(self, board: str, slot: int) -> None:
        self.board, self.slot = board, slot
        self.migrated = False
        self.cache_reuse_tokens = 0
        self.model = None
        self.request_id = "r"
        self.deadline = 0.0
        self.released = False

    def release(self) -> None:
        self.released = True

    def remaining(self):
        return None


class _StubScheduler:
    """Scheduler MINIMO para exercitar `_chat_scheduled` -> `_dispatch_scheduled` de verdade.

    A espera real de producao acontece em `submit` (fila global) e em `pool.acquire`
    (permit da placa); aqui `submit` demora `atraso` e a posicao vem da mesma leitura pura
    que o scheduler real publica (`queue_position`).
    """

    def __init__(self, *, atraso: float = 0.0, board: str = "a") -> None:
        self.atraso, self.board = atraso, board
        self.switching = None
        self.setup = "S-AG"
        self.gpu_windows = None
        self.on_demand = None
        self.boards = {}
        self.submits = 0
        self.completou = 0

    def serves_product(self, produto) -> bool:
        return True

    def virtual_residency(self, sid):
        return "absent"

    def queue_position(self, rid):
        return {"position": 2, "queued": 2, "product": "27b"}

    def least_busy_loaded(self, *a):
        return None

    def setup_modes(self) -> list[str]:
        return []

    def note_absent_demand(self, produto) -> None:
        pass

    def publish_shadow_metrics(self) -> None:
        pass

    async def submit(self, *a, **kw):
        self.submits += 1
        await asyncio.sleep(self.atraso)
        return _Lease(self.board, 0)

    def confirm_migration(self, *a, **kw) -> None:
        pass

    def take_cold_lost(self, sid):
        return None

    async def complete_turn(self, *a, **kw):
        self.completou += 1

    async def stop(self) -> None:                # `shutdown.stop` para o scheduler
        pass


async def test_caminho_do_scheduler_publica_a_posicao_e_serve_depois(env):
    """`_chat_scheduled`: a fila global demora, o cliente ve' `fila #N` e depois o engine."""
    a = Fake("a")
    p = await env([a], [{}], **AJUSTES)
    p.app.scheduler = _StubScheduler(atraso=0.35)

    status, headers, corpo, ttft = await asyncio.wait_for(pedido_com_tempo(p), 15)
    assert status == 200
    assert headers.get("X-Pool-Wait-Stream") == "1"
    assert ttft is not None and ttft <= AJUSTES["wait_stream_after_s"] + 0.4
    assert p.app.scheduler.submits == 1

    frames = parse_sse(corpo)
    espera = chunks_de_espera(frames)
    assert espera, corpo
    assert espera[0]["choices"][0]["delta"]["reasoning_content"] == "fila #2"
    assert len(chunks_do_engine(frames)) == 3
    assert frames[-1] == b"[DONE]"

    expositor = await metricas(p)
    assert 'pool_wait_stream_total{resultado="servido"} 1' in expositor
    assert 'pool_wait_stream_seconds_bucket{resultado="servido",le="2"} 1' in expositor


async def test_nao_reemite_texto_repetido_nem_viola_every_s():
    """Deduplica texto repetido ate o heartbeat e respeita o intervalo minimo `every_s`."""
    from pool_proxy.http.wait_stream import WaitStream

    class _FakeClock:
        def __init__(self) -> None:
            self.t = 100.0

        def now(self) -> float:
            return self.t

    class _FakeResp:
        def __init__(self) -> None:
            self.writes: list[bytes] = []

        async def write(self, data: bytes) -> None:
            self.writes.append(data)

    clock = _FakeClock()
    estado = {"txt": "fila #1"}
    ws = WaitStream(
        {"headers": {}},
        model="qwen4-35b",
        product="qwen4",
        after_s=2.0,
        every_s=10.0,
        budget_s=900.0,
        clock=clock,
        text_fn=lambda _ws: estado["txt"],
        metrics=None,
    )
    ws.response = _FakeResp()
    ws.started = True

    # 1a emissao: sempre envia
    await ws._emitir_se_necessario()
    assert ws.chunks == 1

    # Mesmo texto antes de every_s e antes do heartbeat (30s): nao envia
    clock.t = 101.0
    estado["txt"] = "fila #2"
    await ws._emitir_se_necessario()
    assert ws.chunks == 1

    # Mudou o texto apos every_s (10s): envia imediatamente
    clock.t = 110.5
    await ws._emitir_se_necessario()
    assert ws.chunks == 2

    # Mesmo texto apos every_s mas antes do heartbeat (30s): nao envia
    clock.t = 125.0
    await ws._emitir_se_necessario()
    assert ws.chunks == 2

    # Mesmo texto apos heartbeat (30s): envia keepalive
    clock.t = 141.0
    await ws._emitir_se_necessario()
    assert ws.chunks == 3

