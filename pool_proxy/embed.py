"""Embedder sob demanda (BGE-M3 na 3090) — t2654, decisão do dono de 04/12.

O OpenViking precisa de `/v1/embeddings` (BGE-M3, 1024 dimensões) para a Fase 1, e o
parque não tem embedder no ar: as duas units existentes (`bge-m3-embed-nvidia` no rtx3090-host e
`bge-m3-embed` no mi50-host) estão `inactive` + `disabled` e não têm placa fixa desde
2026-09-15 (skill `alocacao-gpu`). Subir uma unit fixa custaria 0,9 GiB de VRAM o dia
inteiro para servir um cliente que faz embedding por commit de sessão — o dono decidiu
(04/12) que o embedder sobe **sob demanda pelo pool-proxy**, como o STT/TTS (D3 em
`ai_docs/decisions/log.md`).

Este módulo é a POLÍTICA e a execução local do produto:

* **dono da unit** — o pool sobe (`engine-ctl unit start`) e derruba (`unit stop`) o
  `bge-m3-embed-nvidia` no rtx3090-host pelo mesmo `EngineActuator` da troca de setup (t2160) e do
  sidecar de STT (t2437). A unit é PRÓPRIA (`_embed_profile` recusa unit de engine): o
  atuador nunca para o 27B ao soltar o embedder.
* **fila curta** — `wait_s` é o orçamento de espera enquanto a unit CARREGA (~10-20 s do
  GGUF, muito mais que os 4 s do whisper) e `wait_busy_s` cobre o turno do 27B em voo.
  Quem chega enquanto carrega entra no MESMO start (single-flight) e espera o próprio
  prazo; acima de `max_queue` é 429.
* **janela `gpu-run`** — `wait_window_s: 0` (default) responde `503 + Retry-After` na
  hora: a janela é de duração arbitrária e 0,9 GiB de embedder não justifica segurar o
  cliente de índice. `> 0` espera esse tanto (a ETA do ticket só ENCURTA a soneca).
* **descarga por ociosidade** — `idle_s` (política `idle`) ou a janela pedindo a unidade
  (política `window`, teto `idle_max_s`), mais o `fence` da troca de setup e o portão da
  placa em voo (VRAM/junção), como no sidecar de STT (t2471/D-02, t2474).
* **dimensão** — `embed.dimension` (1024) é conferida em cada resposta: a dimensão do
  índice do OpenViking é create-only, então um embedder trocado tem de falhar ALTO aqui
  (502 + `dimension_mismatch`) em vez de gravar vetor de outra dimensão.
* **placa ou CPU** (t2831) — `on_demand.device: gpu` (default) empresta a placa do
  companheiro; `cpu` é a unit que não toca placa nenhuma: nenhuma trava de placa
  (`window`/`busy`/VRAM) se aplica, nenhuma ponte é lida e `setups: []` atende QUALQUER
  setup. É o que faz `/v1/embeddings` aceitar 8 192 tokens também com o 35B na 3090
  (`S-35N`, 22,8 GB, ~0,7 GiB livres) — ali o embedder de GPU com `-ub 8192` precisa de
  5,2 GiB e não sobe (t2828 mediu o `cudaMalloc` falhando).

Inerte sem `settings.embed.on_demand.enabled`: nenhuma task, nenhuma leitura de placa,
nenhuma rota desviada (o `/v1/embeddings` continua no repasse `nontext`).
"""
from __future__ import annotations

import asyncio
import json
import logging
from collections import Counter
from dataclasses import replace

import aiohttp
from aiohttp import web

from .config.schema import ActuatorEngineCfg
from .obs.histogram import WaitHistogram
from .units import EngineActuator

log = logging.getLogger(__name__)

#: Rota OpenAI do produto (mesma do repasse `nontext`; quem decide é o `model` do corpo).
OPENAI = "/v1/embeddings"
#: Formatos de saída aceitos. `base64` fica de fora de propósito: a conferência de dimensão
#: (create-only no índice do OpenViking) não teria como ser feita sem decodificar o vetor.
FORMATS = (None, "float")
#: Recusas TRANSITÓRIAS que valem espera (`wait_s`/`wait_busy_s`). Ficam de fora os estados
#: que não voltam sozinhos: `setup`/`disabled`/`stop_failed`/`start_failed`/`backoff`.
WAITABLE = ("window", "busy", "loading")
#: Recusas de PORTÃO da placa (VRAM/junção). Não voltam sozinhas dentro do orçamento.
GATED = ("vram", "thermal", "gate_unknown")


def error(status, message, retry_after=None):
    """Erro no formato da OpenAI (o cliente do OpenViking lê `error.message`)."""
    headers = None
    if retry_after is not None:
        headers = {"Retry-After": str(max(1, int(retry_after)))}
    return web.json_response({"error": {"message": message, "type": "pool_embed"}},
                             status=status, headers=headers)


#: Estimativa de tokens por caractere (sem tokenizer no pool). ~4 caracteres por token e'
#: o que o corpus do OpenViking deu (26 802 caracteres -> 6 002 tokens, t2828 §2.1).
CHARS_PER_TOKEN = 4


def estimate_tokens(body) -> int:
    """Estimativa grosseira do MAIOR item de `input` (t2831), sem tokenizer.

    Serve so' para ROTEAR entre a unit primaria (placa, com teto de `-ub`) e a perna de
    CPU: subestimar nao perde o pedido (o backend responde 500 e o `handle` cai na perna),
    superestimar so' manda um pedido curto para a perna mais lenta.
    """
    if not isinstance(body, dict):
        return 0
    entrada = body.get('input')
    itens = [entrada] if isinstance(entrada, str) else (
        [i for i in entrada if isinstance(i, str)] if isinstance(entrada, list) else [])
    if not itens:
        return 0
    return (max(len(t) for t in itens) + CHARS_PER_TOKEN - 1) // CHARS_PER_TOKEN


def _num(value):
    """Número finito ou `None` (o JSON da ponte pode faltar/mentir; fail-closed)."""
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if out == out and out not in (float('inf'), float('-inf')) else None


def gate_values(payload):
    """Extrai `(free_mib, junction_c, watchdog_bad)` do JSON de uma ponte (t2474/t2654).

    Contrato aceito (qualquer um, na ordem): um bloco `nvidia`/`device`/`gpu` no topo, ou o
    próprio topo. Chaves: `vram_free_mib` (MiB), `junction_c` (graus) e, opcionalmente,
    `watchdog` (`alert`/`stopped_at`). Ausente vira `None` — quem decide o fail-closed é o
    portão, nunca este extrator. (A ponte do rtx3090-host publica o bloco `nvidia`; o mesmo
    extrator aceita o `mi50` do rx-host para reúso.)
    """
    blocks: list[dict] = []
    if isinstance(payload, dict):
        for key in ('nvidia', 'mi50', 'device', 'gpu'):
            bloco = payload.get(key)
            if isinstance(bloco, dict):
                blocks.append(bloco)
        blocks.append(payload)
    for bloco in list(blocks):
        wd = bloco.get('watchdog')
        if isinstance(wd, dict) and wd not in blocks:
            blocks.append(wd)
    free = junction = None
    watchdog_bad = False
    for bloco in blocks:
        if free is None:
            free = _num(bloco.get('vram_free_mib'))
            if free is None:
                livre_b = _num(bloco.get('vram_free_bytes'))
                free = None if livre_b is None else livre_b / 1048576.0
            if free is None and ('vram_total_gib' in bloco or 'vram_used_gib' in bloco):
                # t2831: a ponte VIVA do rtx3090-host (`nvidia-health-bridge`, :8011) publica o par
                # `vram_total_gib`/`vram_used_gib` (GiB, como o `warm_guard` do 27B ja' lia
                # do board) e NAO o `vram_free_mib`: sem esta derivacao o portao da 3090
                # ficava `gate_unknown` para sempre (fail-closed) — e era por isso que a
                # config viva deixava `probe_url` vazio e subia o embedder às cegas
                # (incidente da t2828 em `S-35N`).
                total, usada = _num(bloco.get('vram_total_gib')), _num(bloco.get('vram_used_gib'))
                if total is not None and usada is not None:
                    free = max(0.0, total - usada) * 1024.0
        if junction is None:
            junction = _num(bloco.get('junction_c'))
        if bloco.get('alert') is True or bloco.get('stopped_at'):
            watchdog_bad = True
    return free, junction, watchdog_bad


class Embed:
    """`POST /v1/embeddings` com o embedder carregado na placa sob demanda."""

    #: Passo da fila enquanto espera a placa/carga (a carga em si acorda na task).
    QUEUE_POLL_S = 0.1
    #: Passo da checagem do portão da placa com o embedder quente (VRAM/junção).
    GATE_POLL_S = 10.0
    #: Prazo da leitura da ponte do portão (nunca segura o pedido por mais que isso).
    PROBE_TIMEOUT_S = 2.0
    #: Passo da amostra da VRAM livre do COMPANHEIRO com o embedder quente (s).
    WARM_GUARD_POLL_S = 10.0
    #: Amostras SEGUIDAS abaixo do piso para acender o alerta (histerese).
    WARM_ALERT_SAMPLES = 3
    #: Espera mínima depois de um `start` que falhou/estourou o `ready_s`.
    START_BACKOFF_S = 30.0

    def __init__(self, app, profile=None, *, nested: bool = False):
        self.app = app
        self.cfg = app.cfg.settings.embed
        self.profile = self.cfg.on_demand if profile is None else profile
        self.lock = asyncio.Lock()        # start/stop e o fence da troca de setup
        self.load_task: asyncio.Task | None = None
        self.warm = False
        self.need_stop = bool(self.profile.enabled)   # reconcilia unit deixada por crash
        self.epoch = 0
        self.ttl: asyncio.Task | None = None
        self.retry_at = 0.0
        self.inflight = 0
        self.queued = 0
        self.requests = 0
        self.counts = Counter()
        self.last_load_s: float | None = None
        self.wait_hist = WaitHistogram()
        #: Portão da placa: última leitura e o motivo vigente.
        self.free_mib: float | None = None
        self.junction_c: float | None = None
        self.gate: str | None = None
        self.probe_error: str | None = None
        #: VRAM livre do COMPANHEIRO com o embedder quente + alerta com histerese.
        self.warm_free_mib: float | None = None
        self.warm_low_samples = 0
        self.warm_alert = False
        self.actuator = None
        if self.profile.enabled:
            self.actuator = EngineActuator(replace(
                app.cfg.settings.units.actuator, action_timeout_s=5,
                engines={self.profile.service: ActuatorEngineCfg(
                    host=self.profile.host, unit=self.profile.service)}))
        # t2831: PERNA ALTERNATIVA (CPU). A primaria roteia por TAMANHO do pedido e por
        # recusa; a perna e' outro `Embed` completo (unit propria, warm/TTL proprios,
        # metricas com prefixo `pool_embed_cpu_`) porque a unit dela tambem sobe e desce
        # sob demanda — mas sem NENHUMA trava de placa (`device: cpu`). Nao ha
        # fallback-de-fallback: a config recusa.
        sub = None if nested else getattr(self.profile, 'fallback', None)
        self.fallback = (Embed(app, sub, nested=True)
                         if sub is not None and getattr(sub, 'enabled', False) else None)

    # ---- configuração derivada -------------------------------------------
    @property
    def enabled(self) -> bool:
        return bool(self.profile.enabled and self.actuator is not None)

    @property
    def name(self) -> str:
        return self.profile.name or self.profile.service or "bge-m3"

    @property
    def device(self) -> str:
        """Placa da unit: `gpu` (emprestada do companheiro) ou `cpu` (t2831, sem placa)."""
        return 'cpu' if str(getattr(self.profile, 'device', 'gpu') or 'gpu') == 'cpu' else 'gpu'

    @property
    def on_gpu(self) -> bool:
        """A unit toma placa emprestada? Sem isso, nenhuma trava de placa vale (t2831)."""
        return self.device != 'cpu'

    @property
    def adopt_warm(self) -> bool:
        """Adota um embedder de TERCEIRO já quente (staging/medição; default false)."""
        return bool(getattr(self.profile, 'adopt_warm', False))

    @property
    def probe_url(self) -> str:
        return str(getattr(self.profile, 'probe_url', '') or '')

    @property
    def min_free_mib(self) -> int:
        return max(0, int(getattr(self.profile, 'min_free_mib', 0) or 0))

    @property
    def min_free_inflight_mib(self) -> int:
        return max(0, int(getattr(self.profile, 'min_free_inflight_mib', 0) or 0))

    @property
    def max_junction_c(self) -> float:
        try:
            return max(0.0, float(getattr(self.profile, 'max_junction_c', 0.0) or 0.0))
        except (TypeError, ValueError):
            return 0.0

    @property
    def max_input_tokens(self) -> int:
        """Teto de tokens por item que a UNIT declara (o `-ub` dela; 0 = nao declara)."""
        try:
            return max(0, int(getattr(self.profile, 'max_input_tokens', 0) or 0))
        except (TypeError, ValueError):
            return 0

    @property
    def companion(self) -> str:
        return str(getattr(self.profile, 'companion', '') or '')

    @property
    def warm_min_free_mib(self) -> int:
        return max(0, int(getattr(self.profile, 'warm_min_free_mib', 0) or 0))

    @property
    def gate_enabled(self) -> bool:
        return bool(self.on_gpu and (self.probe_url or self.min_free_mib or self.max_junction_c
                                     or self.min_free_inflight_mib))

    @property
    def idle_policy(self) -> str:
        valor = str(getattr(self.profile, 'idle_policy', 'idle') or 'idle')
        return valor if valor in ('idle', 'window') else 'idle'

    @property
    def idle_max_s(self) -> float:
        try:
            return max(0.0, float(getattr(self.profile, 'idle_max_s', 0.0)))
        except (TypeError, ValueError):
            return 0.0

    @property
    def wait_s(self) -> float:
        """Orçamento da fila curta enquanto a unit CARREGA (0 = não espera)."""
        try:
            return max(0.0, float(self.profile.wait_s))
        except (TypeError, ValueError):
            return 0.0

    def budget_for(self, reason: str | None) -> float:
        """Orçamento de espera pelo MOTIVO da recusa (0 = não espera por ele).

        `window` usa `wait_window_s` (default 0: a janela é de duração arbitrária e o
        cliente de embedding repete); `busy` usa `wait_busy_s` e `loading` usa `wait_s`.
        Motivo de portão (`vram`/`thermal`/`gate_unknown`) não espera: a placa não volta
        sozinha dentro do orçamento.
        """
        if reason in GATED:
            return 0.0
        if reason == 'window':
            valor = getattr(self.profile, 'wait_window_s', 0.0)
            return self.wait_s if valor is None else max(0.0, _num(valor) or 0.0)
        if reason == 'busy':
            valor = getattr(self.profile, 'wait_busy_s', None)
            return self.wait_s if valor is None else max(0.0, _num(valor) or 0.0)
        return self.wait_s

    # ---- portão da placa (VRAM/junção) ------------------------------------
    async def _probe(self):
        if not self.probe_url:
            return None
        try:
            async with self.app.session.get(
                    self.probe_url,
                    timeout=aiohttp.ClientTimeout(total=self.PROBE_TIMEOUT_S),
                    allow_redirects=False) as r:
                if r.status != 200:
                    self.probe_error = f'http_{r.status}'
                    return None
                payload = await r.json(content_type=None)
        except (aiohttp.ClientError, asyncio.TimeoutError, ValueError) as exc:
            self.probe_error = type(exc).__name__
            return None
        self.probe_error = None
        return payload

    async def gate_reason(self, *, inflight: bool = False):
        """Motivo (`vram`/`thermal`/`gate_unknown`) ou `None` com o portão aberto.

        `inflight=False` (SUBIDA): compara a VRAM livre ANTES de carregar com
        `min_free_mib`. `inflight=True` (EM VOO): o piso é o que tem de sobrar para o
        vizinho (`min_free_inflight_mib`) — o modelo já está carregado.
        """
        if not self.gate_enabled:
            self.gate = None
            return None
        free, junction, watchdog_bad = gate_values(await self._probe())
        self.free_mib, self.junction_c = free, junction
        piso = self.min_free_inflight_mib if inflight else self.min_free_mib
        why = None
        if piso:
            why = 'gate_unknown' if free is None else ('vram' if free < piso else None)
        if why is None and watchdog_bad:
            why = 'thermal'
        if why is None and self.max_junction_c:
            why = 'gate_unknown' if junction is None else (
                'thermal' if junction >= self.max_junction_c else None)
        self.gate = why
        return why

    # ---- recusa e ciclo de vida -------------------------------------------
    def _refusal(self):
        """Motivo pelo qual o produto recusaria um pedido AGORA (`None` = aceita)."""
        s = self.app.scheduler
        if not self.enabled:
            return 'disabled'
        if (not self.app._started or s is None
                or (self.on_gpu and s.switching)
                or (self.profile.setups and s.setup not in self.profile.setups)):
            return 'setup'
        w = s.gpu_windows
        if self.on_gpu:
            # Sem a fila do `gpu-run` legível não há como respeitar a janela: recusa (o
            # comportamento anterior à t2654 seria subir a unit por fora da fila). Unit de
            # CPU (t2831) não disputa placa: janela em QUALQUER CT não é motivo de recusa.
            if not w.enabled or w.fine_active or w.blocked((self.profile.unit,)):
                return 'window'
            if self.companion:
                b = s.boards.get(self.companion)
                st = self.app.pool.states.get(self.companion)
                if (not b or not st or not st.healthy or st.paused or st.operation_blocked
                        or b.draining or b.switching):
                    return 'unavailable'
                if b.inflight or st.inflight or st.queued or st.handoff_busy:
                    # o turno do 27B está na placa: a carga esperaria a VRAM e atrapalharia
                    return 'busy'
        if self.app.clock.now() < self.retry_at:
            return 'backoff'
        if self.warm and self.gate:          # portão fechado em voo
            return self.gate
        return None

    def _window_blocking(self) -> bool:
        """A janela `gpu-run` está pedindo a NOSSA unidade agora? (política `window`)."""
        if not self.on_gpu:
            return False
        try:
            s = self.app.scheduler
            w = getattr(s, 'gpu_windows', None) if s is not None else None
            if w is None or not w.enabled:
                return False
            if w.fine_active:
                return True
            return bool(w.blocked((self.profile.unit,)))
        except Exception:          # noqa: BLE001 - o TTL nunca pode derrubar o pool
            return False

    def retry_after_now(self) -> int:
        """`Retry-After` que diz a VERDADE do bloqueio atual (janela/junção/portão).

        A ETA do ticket (`GpuWindows.remaining_s`) é um teto: quando existe, é melhor
        número que o `retry_after_s` da config; nunca é menor que 1 s.
        """
        base = int(getattr(self.profile, 'retry_after_s', 10) or 0)
        eta = self.window_eta()
        if self._window_blocking() and eta is not None:
            return max(base, int(eta) + 1)
        return max(1, base)

    def window_eta(self):
        """ETA (s) declarada pela fila para a nossa unidade, ou `None`."""
        try:
            eta = self.app.scheduler.gpu_windows.remaining_s((self.profile.unit,))
        except (AttributeError, TypeError, ValueError):
            return None
        return eta if isinstance(eta, (int, float)) and eta >= 0 else None

    async def _stop_locked(self):
        self.epoch += 1
        self.warm = False
        if not self.need_stop:
            return True
        ok = await self.actuator.run('stop', self.profile.service)
        self.need_stop = not ok
        self.counts['stop', 'ok' if ok else 'failed'] += 1
        if not ok:
            log.error("embed: stop da unit %s nao confirmado", self.profile.service)
        return ok

    async def stop(self):
        """Derruba o embedder (idempotente)."""
        async with self.lock:
            return await self._stop_locked()

    async def fence(self, unit=None):
        """Derruba o embedder antes de uma troca de setup (`before_setup_switch`)."""
        # t2831: a perna de CPU tambem e' solta na troca de setup — ela nao disputa placa,
        # mas segura ~6 GiB de RAM (o buffer de computo do `-ub 8192`), e as trocas que
        # mais precisam de RAM sao as que offloadam experts (S-35N).
        if self.fallback is not None:
            await self.fallback.fence()
        if not self.actuator or (unit is not None and unit != self.profile.service):
            return True
        async with self.lock:
            return await self._stop_locked()

    async def close(self):
        task = self.load_task
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        if self.ttl:
            self.ttl.cancel()
            await asyncio.gather(self.ttl, return_exceptions=True)
        await self.fence()

    async def _alive(self) -> bool:
        try:
            async with self.app.session.get(
                    self.profile.url.rstrip('/') + '/health',
                    timeout=aiohttp.ClientTimeout(total=2),
                    allow_redirects=False) as r:
                return r.status == 200
        except (aiohttp.ClientError, asyncio.TimeoutError):
            return False

    async def _ready(self, epoch) -> bool:
        """Espera a unit responder `/health` até `ready_s` (llama.cpp = 503 carregando)."""
        try:
            async with asyncio.timeout(float(self.profile.ready_s)):
                while epoch == self.epoch:
                    if await self._alive():
                        return True
                    await asyncio.sleep(0.15)
        except asyncio.TimeoutError:
            pass
        return False

    def _mark_warm(self) -> None:
        self.warm = True
        epoch = self.epoch
        self._touch(epoch)
        self._sample_warm_guard()

    # ---- carga (single-flight) --------------------------------------------
    def _ensure_load_task(self) -> asyncio.Task:
        task = self.load_task
        if task is None or task.done():
            task = asyncio.create_task(self._load())
            self.load_task = task
        return task

    async def _load(self):
        """Sobe o embedder (uma vez só: a chamada é single-flight).

        Devolve `None` com o embedder quente, ou o motivo da falha. Roda FORA da fila do
        pedido que a disparou: quem espera é cada pedido, com o seu próprio prazo.
        """
        async with self.lock:
            if self.warm:
                return None
            try:
                if self.on_gpu:
                    await self.app.scheduler.gpu_windows.refresh(force=True)
                if (why := self._refusal()):
                    return why
                if self.adopt_warm and await self._alive():
                    # Adoção de terceiro: sem start/stop, mas com o veto EM VOO.
                    if self.gate_enabled and (why := await self.gate_reason(inflight=True)):
                        self.counts['gate', why] += 1
                        return why
                    log.info("embed: embedder de terceiro ja' quente — adotado sem start")
                    self._mark_warm()
                    return None
                if not await self._stop_locked():
                    return 'stop_failed'
                if (why := self._refusal()):
                    return why
                if self.gate_enabled and (why := await self.gate_reason()):
                    # Portão da placa ANTES de carregar o modelo (fail-closed).
                    self.counts['gate', why] += 1
                    log.warning("embed: recusado pelo portao da placa (%s; livre=%s MiB, "
                                "juncao=%s C)", why, self.free_mib, self.junction_c)
                    return why
                self.need_stop = True       # mesmo se o SSH falhar depois do despacho
                epoch = self.epoch
                t0 = self.app.clock.now()
                if not await self.actuator.run('start', self.profile.service):
                    self.counts['start', 'failed'] += 1
                    self.retry_at = self.app.clock.now() + self.START_BACKOFF_S
                    return 'start_failed'
                if not await self._ready(epoch):
                    self.counts['start', 'not_ready'] += 1
                    self.retry_at = self.app.clock.now() + self.START_BACKOFF_S
                    log.warning("embed: %s nao respondeu /health em %.0fs",
                                self.profile.service, float(self.profile.ready_s))
                    await self._stop_locked()
                    return 'not_ready'
                self.last_load_s = max(0.0, self.app.clock.now() - t0)
                self.counts['start', 'ok'] += 1
                log.info("embed: %s quente em %.1fs (dispositivo %s, politica %s, folga do "
                         "companheiro %s: %d MiB)", self.profile.service, self.last_load_s,
                         self.device, self.idle_policy,
                         self.companion or '-', self.warm_min_free_mib)
                self._mark_warm()
                return None
            except Exception as exc:      # noqa: BLE001 - a carga nunca pode virar 500
                log.warning("embed: falha ao subir o embedder (%s)", type(exc).__name__)
                return 'start_failed'

    async def _wait_load(self, started: float):
        """Espera a carga corrente (ou dispara uma) dentro do orçamento do motivo."""
        task = self._ensure_load_task()
        left = started + self.budget_for('loading') - self.app.clock.now()
        if left <= 0:
            return 'loading'
        done, _ = await asyncio.wait({task}, timeout=left)
        if not done:
            return 'loading'
        try:
            return task.result()
        except asyncio.CancelledError:
            return 'loading'
        except Exception as exc:          # noqa: BLE001
            log.warning("embed: carga terminou com %s", type(exc).__name__)
            return 'start_failed'

    async def _admit(self, started: float):
        """Garante o embedder quente dentro do orçamento. `(motivo, resultado_espera)`.

        `motivo` `None` = pode enviar o pedido. A espera é curta e por MOTIVO: `window`
        (default 0 = 503 na hora), `busy` (turno do 27B) e `loading` (a unit carregando).
        """
        clock = self.app.clock
        deadline = started
        waited = False
        opening = None
        while True:
            why = self._refusal()
            if why is None:
                if self.warm:
                    if waited:
                        self.wait_hist.observe(opening, 'embedder',
                                               clock.now() - started)
                    return None, None
                res = await self._wait_load(started)
                if res is None:
                    if waited:
                        self.wait_hist.observe(opening, 'embedder',
                                               clock.now() - started)
                    return None, None
                why = res
            if why in GATED:
                self.counts['gate', why] += 1
            budget = self.budget_for(why)
            opening = opening or (why if why in WAITABLE else None)
            limite = max(deadline, started + budget)
            if why not in WAITABLE or budget <= 0 or clock.now() >= limite:
                if waited or opening:
                    self.wait_hist.observe(opening or why, 'timeout',
                                           clock.now() - started)
                return why, None
            deadline = limite
            waited = True
            await clock.sleep(min(self.QUEUE_POLL_S, max(0.0, deadline - clock.now())))

    # ---- TTL / portão em voo ----------------------------------------------
    async def _expire(self, epoch):
        """Descarga por ociosidade e veto EM VOO do portão da placa.

        `idle` = derruba depois de `idle_s` sem pedido (default). `window` = mantém quente
        até a janela `gpu-run` pedir a unidade, com `idle_max_s` de teto absoluto. Em ambas
        o `fence` (troca de setup) e o portão fechando derrubam na hora.
        """
        policy = self.idle_policy
        passo = max(0.05, float(self.profile.idle_s))
        acorda = min(passo, self.GATE_POLL_S) if self.gate_enabled else passo
        if self.warm_min_free_mib and self.companion:
            acorda = min(acorda, self.WARM_GUARD_POLL_S)
        inicio = self.app.clock.now()
        while True:
            await asyncio.sleep(acorda)
            async with self.lock:
                if epoch != self.epoch or not self.warm:
                    return
                if self.warm_min_free_mib and self.companion:
                    self._sample_warm_guard()
                if self.inflight:
                    inicio = self.app.clock.now()
                    continue
                if self.gate_enabled and (why := await self.gate_reason(inflight=True)):
                    self.counts['gate', f'{why}_inflight'] += 1
                    log.warning("embed: portao da placa fechou em voo (%s; livre=%s MiB, "
                                "juncao=%s C); derrubando o embedder",
                                why, self.free_mib, self.junction_c)
                    await self._stop_locked()
                    return
                if policy == 'window':
                    if not (self._window_blocking()
                            or (self.app.clock.now() - inicio) >= self.idle_max_s):
                        continue
                elif (self.app.clock.now() - inicio) < passo:
                    continue
                log.info("embed: soltando a placa (politica %s, %.0fs sem pedido)",
                         policy, self.app.clock.now() - inicio)
                await self._stop_locked()
                return

    def _touch(self, epoch) -> None:
        if self.ttl and not self.ttl.done():
            self.ttl.cancel()
        self.ttl = asyncio.create_task(self._expire(epoch))

    # ---- alerta de folga do companheiro (mesma regra do STT/F-219) --------
    def _companion_board(self):
        try:
            boards = getattr(getattr(self.app, 'scheduler', None), 'boards', None)
            return boards.get(self.companion) if boards else None
        except Exception:          # noqa: BLE001 - o alerta nunca pode derrubar o pool
            return None

    def _sample_warm_guard(self) -> None:
        piso = self.warm_min_free_mib
        if not self.warm or not piso or not self.companion:
            self.warm_free_mib, self.warm_low_samples, self.warm_alert = None, 0, False
            return
        board = self._companion_board()
        livre = None
        if board is not None:
            try:
                total = float(getattr(board, 'vram_total_gib', 0.0) or 0.0)
                usada = float(getattr(board, 'vram_used_gib', 0.0) or 0.0)
            except (TypeError, ValueError):
                total = usada = 0.0
            if total > 0:
                livre = max(0.0, total - usada) * 1024.0
        self.warm_free_mib = livre
        if livre is None:
            self.warm_low_samples = 0
            self.warm_alert = False
            return
        self.warm_low_samples = self.warm_low_samples + 1 if livre < piso else 0
        alerta = self.warm_low_samples >= self.WARM_ALERT_SAMPLES
        if alerta and not self.warm_alert:
            log.warning("embed: embedder quente com o companheiro %s em %.0f MiB livres "
                        "(piso %d MiB, %d amostras seguidas); revisar `idle_s`/`idle_max_s`",
                        self.companion, livre, piso, self.warm_low_samples)
        self.warm_alert = alerta

    # ---- entrada HTTP -----------------------------------------------------
    def _too_long(self, body) -> bool:
        """O pedido passa do teto declarado da unit PRIMÁRIA? (t2831)

        `-ub` é flag de start: uma unit de 512 tokens devolve 500 (`input is too large`)
        para qualquer chunk maior, e o chunk do OpenViking chega a ~6 000. Com a perna de
        CPU disponível o pedido longo vai direto para ela — sem gastar a recusa e sem
        esperar a janela `gpu-run` por um pedido que a placa não aceitaria de qualquer forma.
        """
        if self.fallback is None:
            return False
        teto = self.max_input_tokens
        return bool(teto) and estimate_tokens(body) > teto

    async def owns(self, request) -> bool:
        """Este pedido é do produto sob demanda? (fora da lista, cai no `nontext`)."""
        if not self.enabled:
            return False
        try:
            body = await request.json()
        except (ValueError, UnicodeError):
            return False
        return isinstance(body, dict) and body.get("model") in self.cfg.models

    async def _parse(self, request):
        """Valida o corpo no vocabulário do cliente: `(body, problema)`.

        `problema` é a mensagem do 400 no formato da OpenAI (`error.message`) — o cliente
        do OpenViking lê esse campo, e texto puro só apareceria como "400: Bad Request".
        """
        try:
            body = await request.json()
        except (ValueError, UnicodeError):
            return None, "invalid JSON"
        if not isinstance(body, dict):
            return None, "JSON object required"
        model = body.get("model")
        if not isinstance(model, str) or model not in self.cfg.models:
            return None, f"model must be one of {', '.join(self.cfg.models)}"
        entrada = body.get("input")
        if isinstance(entrada, str):
            if not entrada.strip():
                return None, "input must not be empty"
        elif isinstance(entrada, list):
            if not entrada:
                return None, "input must not be empty"
            if any(not isinstance(item, (str, list)) for item in entrada):
                return None, "input must be a string or a list of strings"
        else:
            return None, "input required (string or list of strings)"
        if body.get("encoding_format") not in FORMATS:
            return None, "encoding_format float only"
        return body, None

    async def _post(self, payload):
        """POST no backend; `(status, corpo_bytes, ctype)` ou `None` (falha transitória)."""
        url = self.profile.url.rstrip('/') + OPENAI
        try:
            async with self.app.session.post(
                    url, data=json.dumps(payload, ensure_ascii=False).encode(),
                    headers={'Content-Type': 'application/json'},
                    timeout=aiohttp.ClientTimeout(total=float(self.profile.inference_s),
                                                  connect=3),
                    allow_redirects=False) as r:
                return r.status, await r.read(), r.content_type
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            self.counts['upstream', type(exc).__name__] += 1
            return None

    def _check_dimension(self, payload: dict):
        """Confere a dimensão do vetor contra `embed.dimension` (0 = não confere).

        Devolve `None` (ok), `'shape'` (JSON fora do contrato OpenAI) ou `'mismatch'`.
        """
        alvo = int(self.cfg.dimension or 0)
        data = payload.get("data")
        if not isinstance(data, list) or not data:
            return 'shape'
        for item in data:
            if not isinstance(item, dict) or not isinstance(item.get("embedding"), list):
                return 'shape'
            if alvo and len(item["embedding"]) != alvo:
                return 'mismatch'
        return None

    async def handle(self, request):
        if not self.enabled:
            raise web.HTTPNotFound(text='embed on-demand disabled')
        if not self.app._started:
            return error(503, 'pool starting')
        body, problema = await self._parse(request)
        if problema is not None:
            self.counts['request', 'invalid'] += 1
            return error(400, problema)
        # t2831: roteamento por TAMANHO — o chunk que nao cabe no `-ub` da unit primaria
        # nao passa pela placa (500 garantido); quem atende e' a perna de CPU.
        if self._too_long(body):
            self.counts['fallback', 'input'] += 1
            return await self.fallback.handle(request)
        if self.requests >= self.cfg.max_requests:
            self.counts['busy', 'requests'] += 1
            return error(429, 'embedder busy', retry_after=2)
        self.requests += 1
        started = self.app.clock.now()
        queued = False
        try:
            if not self.warm:
                if self.queued >= int(self.profile.max_queue):
                    self.counts['queue', 'full'] += 1
                    return error(503, 'embed queue full', retry_after=self.retry_after_now())
                self.queued += 1
                queued = True
            was_warm = self.warm
            motivo, _ = await self._admit(started)
            if motivo is not None:
                self.counts['refusal', motivo] += 1
                if self.fallback is not None and self.fallback.enabled:
                    # t2831: recusa da PERNA DE PLACA (janela/`busy`/VRAM/setup/start) nao e'
                    # recusa do PRODUTO: a perna de CPU atende. O motivo fica na serie
                    # `pool_embed_total{type="fallback"}`.
                    self.counts['fallback', motivo] += 1
                    return await self.fallback.handle(request)
                return error(503, f'embed {motivo}', retry_after=self.retry_after_now())
            if queued:
                self.queued -= 1
                queued = False
            epoch = self.epoch
            self.inflight += 1
            try:
                out = await self._post(body)
            finally:
                self.inflight -= 1
            if out is None:
                self.counts['backend', 'upstream'] += 1
                return error(503, 'embedder unavailable', retry_after=5)
            status, raw, ctype = out
            if status != 200:
                # O corpo do backend não vai para o cliente (pode trazer caminho de modelo).
                self.counts['backend', f'http_{status}'] += 1
                log.warning("embed: backend respondeu %s", status)
                if status >= 500 and self.fallback is not None and self.fallback.enabled:
                    # t2831: 500 do llama.cpp = `input is too large` (o defeito da t2827) ou
                    # backend quebrado; a perna de CPU tem o `-ub` dela e e' a segunda
                    # tentativa honesta (a estimativa de tamanho pode ter errado para baixo).
                    self.counts['fallback', f'backend_{status}'] += 1
                    return await self.fallback.handle(request)
                return error(502 if status >= 500 else 422, 'embedding rejected by backend')
            try:
                payload = json.loads(raw)
            except ValueError:
                self.counts['backend', 'shape'] += 1
                return error(502, 'invalid embedding response')
            ruim = self._check_dimension(payload)
            if ruim == 'shape':
                self.counts['backend', 'shape'] += 1
                return error(502, 'invalid embedding response')
            if ruim == 'mismatch':
                # Dimensão é create-only no índice do OpenViking: falhar ALTO aqui é o que
                # evita gravar vetor de outra dimensão no índice (t2648 §4.1).
                self.counts['backend', 'dimension_mismatch'] += 1
                log.error("embed: dimensao do vetor != %s (embed.dimension); resposta "
                          "recusada", self.cfg.dimension)
                return error(502, f'embedding dimension mismatch (expected {self.cfg.dimension})')
            self.counts['backend', 'ok'] += 1
            self.counts['request', 'warm' if was_warm else 'loaded'] += 1
            if epoch == self.epoch and self.warm:
                self._touch(epoch)      # o pedido conta como uso (reinicia o TTL)
            response = web.Response(body=raw, status=200,
                                    content_type=ctype or 'application/json')
            response.headers['X-Pool-Embed-Backend'] = self.name
            return response
        finally:
            if queued:
                self.queued -= 1
            self.requests -= 1

    # ---- observabilidade ---------------------------------------------------
    def metrics(self, prefix: str = "pool_embed") -> str:
        """Famílias do produto no `/metrics` (prefixo próprio para a perna alternativa).

        `pool_embed_up` é o sinal do ALERTA (sugestão 1 da t2648): `0` = o produto não
        aceitaria um pedido agora (janela aberta, setup errado, unit parada por falha ou
        portão fechado). `up: 1` com `warm: 0` é o estado normal de repouso (sobe no
        primeiro pedido). Com a perna de CPU (t2831) o `up` do produto é `1` se QUALQUER
        perna aceita (o cliente é atendido); a saúde de cada perna vive em
        `pool_embed_primary_up` (placa) e no prefixo `pool_embed_cpu_*` (CPU).
        """
        motivo = None
        try:
            motivo = self._refusal()
        except Exception:          # noqa: BLE001 - metrica nunca derruba o pool
            motivo = 'unknown'
        primaria = int(self.enabled and motivo is None)
        up = primaria
        if not up and self.fallback is not None:
            try:
                up = int(bool(self.fallback.enabled and self.fallback._refusal() is None))
            except Exception:      # noqa: BLE001
                up = 0
        pl = prefix
        linhas = [
            f'# TYPE {pl}_enabled gauge', f'{pl}_enabled {int(self.enabled)}',
            f'# TYPE {pl}_device_info gauge',
            f'{pl}_device_info{{device="{self.device}"}} 1',
            f'# TYPE {pl}_up gauge', f'{pl}_up {up}',
            f'# TYPE {pl}_primary_up gauge', f'{pl}_primary_up {primaria}',
            f'# TYPE {pl}_warm gauge', f'{pl}_warm {int(self.warm)}',
            f'# TYPE {pl}_loading gauge',
            f'{pl}_loading {int(self.load_task is not None and not self.load_task.done())}',
            f'# TYPE {pl}_inflight gauge', f'{pl}_inflight {int(self.inflight)}',
            f'# TYPE {pl}_queue gauge', f'{pl}_queue {int(self.queued)}',
            f'# TYPE {pl}_wait_budget_s gauge', f'{pl}_wait_budget_s {self.wait_s}',
            f'# TYPE {pl}_wait_budget_window_s gauge',
            f'{pl}_wait_budget_window_s {self.budget_for("window")}',
            f'# TYPE {pl}_wait_budget_busy_s gauge',
            f'{pl}_wait_budget_busy_s {self.budget_for("busy")}',
            f'# TYPE {pl}_retry_after_s gauge',
            f'{pl}_retry_after_s {self.retry_after_now()}',
        ]
        if self.max_input_tokens:
            linhas += [f'# TYPE {pl}_max_input_tokens gauge',
                       f'{pl}_max_input_tokens {self.max_input_tokens}']
        if self.last_load_s is not None:
            linhas += [f'# TYPE {pl}_load_seconds gauge',
                       f'{pl}_load_seconds {self.last_load_s:.3f}']
        if self.free_mib is not None:
            linhas += [f'# TYPE {pl}_free_mib gauge', f'{pl}_free_mib {self.free_mib:.0f}']
        if self.junction_c is not None:
            linhas += [f'# TYPE {pl}_junction_c gauge',
                       f'{pl}_junction_c {self.junction_c:.0f}']
        if self.warm_min_free_mib and self.companion and self.warm_free_mib is not None:
            linhas += [
                f'# TYPE {pl}_warm_free_mib gauge',
                f'{pl}_warm_free_mib{{companion="{self.companion}"}} '
                f'{self.warm_free_mib:.0f}',
                f'# TYPE {pl}_warm_vram_floor_mib gauge',
                f'{pl}_warm_vram_floor_mib{{companion="{self.companion}"}} '
                f'{self.warm_min_free_mib}',
                f'# TYPE {pl}_warm_vram_low gauge',
                f'{pl}_warm_vram_low{{companion="{self.companion}"}} {int(self.warm_alert)}',
                f'# TYPE {pl}_warm_vram_low_samples gauge',
                f'{pl}_warm_vram_low_samples{{companion="{self.companion}"}} '
                f'{self.warm_low_samples}',
            ]
        linhas.extend(self.wait_hist.lines(f'{pl}_wait_seconds'))
        linhas += [f'# TYPE {pl}_total counter']
        for (tipo, resultado), valor in sorted(self.counts.items()):
            linhas.append(f'{pl}_total{{type="{tipo}",result="{resultado}"}} {valor}')
        if self.fallback is not None:
            # A perna de CPU tem as MESMAS familias com prefixo proprio: e' o que permite
            # alertar "a placa nao serve" sem confundir com "o produto nao serve".
            linhas.extend(self.fallback.metrics('pool_embed_cpu').rstrip().splitlines())
        return chr(10).join(linhas) + chr(10)

    def snapshot(self) -> dict:
        """Bloco `embed` do `/stats` (config em vigor + estado + contadores)."""
        p = self.profile
        try:
            motivo = self._refusal()
        except Exception:          # noqa: BLE001 - /stats nunca derruba o pool
            motivo = None
        counters: dict[str, dict[str, int]] = {}
        for (tipo, resultado), valor in sorted(self.counts.items()):
            counters.setdefault(str(tipo), {})[str(resultado)] = int(valor)
        return {
            'models': list(self.cfg.models),
            'dimension': int(self.cfg.dimension or 0),
            'on_demand': {
                'enabled': bool(p.enabled),
                'name': self.name,
                'device': self.device,
                'url': p.url,
                'unit': p.unit,
                'host': p.host,
                'service': p.service,
                'companion': p.companion,
                'setups': list(p.setups),
                'wait_s': self.wait_s,
                'wait_window_s': self.budget_for('window'),
                'wait_busy_s': self.budget_for('busy'),
                'max_queue': int(p.max_queue),
                'retry_after_s': int(p.retry_after_s),
                'ready_s': float(p.ready_s),
                'inference_s': float(p.inference_s),
                'idle_s': float(p.idle_s),
                'idle_policy': self.idle_policy,
                'idle_max_s': self.idle_max_s,
                'adopt_warm': self.adopt_warm,
                'max_input_tokens': self.max_input_tokens,
            },
            'warm': bool(self.warm),
            'loading': bool(self.load_task is not None and not self.load_task.done()),
            'inflight': int(self.inflight),
            'queued': int(self.queued),
            'requests': int(self.requests),
            'need_stop': bool(self.need_stop),
            'refusal': motivo,
            'retry_after_s': self.retry_after_now(),
            'last_load_s': None if self.last_load_s is None else round(self.last_load_s, 3),
            'gate': {
                'enabled': self.gate_enabled,
                'reason': self.gate,
                'probe_url': self.probe_url,
                'free_mib': None if self.free_mib is None else round(self.free_mib),
                'junction_c': None if self.junction_c is None else round(self.junction_c),
                'min_free_mib': self.min_free_mib,
                'min_free_inflight_mib': self.min_free_inflight_mib,
                'max_junction_c': self.max_junction_c,
                'probe_error': self.probe_error,
            },
            'warm_guard': {
                'companion': self.companion,
                'min_free_mib': self.warm_min_free_mib,
                'free_mib': None if self.warm_free_mib is None else round(self.warm_free_mib),
                'low_samples': int(self.warm_low_samples),
                'alert': bool(self.warm_alert),
            },
            'wait': {
                'budget_s': self.wait_s,
                'window_s': self.budget_for('window'),
                'busy_s': self.budget_for('busy'),
                'series': self.wait_hist.series_payload(),
            },
            'counters': counters,
            # t2831: a perna alternativa (CPU) com o retrato proprio — o `/stats` mostra as
            # duas pernas e `counters.fallback` diz POR QUE a primaria nao atendeu.
            'fallback': None if self.fallback is None else self.fallback.snapshot(),
        }
