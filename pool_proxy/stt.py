"""Multipart STT product, isolated from LLM placement, KV and queues.

t2474 (decisao do dono, 29/11): o produto e' uma CADEIA de pernas de GPU com **uma engine
whisper por vez**:

* `stt.on_demand` = 1a perna (producao: `whisper-turbo` na 3090/rtx3090-host). A rota normal e'
  `3090 -> CPU`, exatamente o comportamento da t2441..t2471;
* `stt.backup[]` = pernas seguintes, tentadas SO' quando a anterior recusa/esta'
  indisponivel (producao: `whisper-turbo-mi50` na MI50/mi50-host);
* `cpu_url` = piso do produto: a CPU entra quando TODAS as pernas de GPU recusam.

Regra do dono: **nunca 3090 e MI50 com whisper ligados ao mesmo tempo**. Por isso
`Stt.claim()` derruba (stop) as outras pernas antes de subir uma (`stt.one_engine: true`,
default) e, se a outra perna estiver com pedido em voo, a perna nova RECUSA (`exclusive`)
em vez de matar a transcricao de quem esta' respondendo — a cadeia cai para o CPU.

A perna da MI50 divide a placa com o 35B do rx-host, entao a perna pode declarar portoes
proprios (`probe_url`, `min_free_mib`, `max_junction_c`): o pool le' a ponte read-only do
parque, recusa por `vram`/`thermal`/`gate_unknown` ANTES de subir e, em voo, derruba o
sidecar quando o portao fecha. `pool_stt_leg_free_mib`/`pool_stt_leg_junction_c` publicam
a leitura (a `pool_stt_leg_warm` ja' dizia so' se o sidecar estava quente).

A rota de UMA perna (config viva sem `backup`) continua identica: `stt.legs` tem 1
elemento, o header segue `whisper-turbo` e o `/stats` nao ganha o bloco `chain`.
"""
from __future__ import annotations

import asyncio
import json
import logging
from contextlib import suppress
from pathlib import Path
from tempfile import TemporaryDirectory
from collections import Counter, deque
from dataclasses import replace
from typing import NamedTuple

import aiohttp
from aiohttp import web

from .config.schema import ActuatorEngineCfg
from .units import EngineActuator

log = logging.getLogger(__name__)
OPENAI = "/v1/audio/transcriptions"
LEGACY = "/inference"
TURBO = "stt/whisper-turbo"
SMALL = "whisper-small"
FIELDS = {"model", "language", "prompt", "temperature", "response_format"}
FORMATS = {"json", "text", "verbose_json", "srt", "vtt"}
# t2441: recusas TRANSITORIAS de ocupacao que valem espera (`on_demand.wait_s`).
# `window` = janela `gpu-run`/fila na unidade ou medida fina em outro CT; `busy` = o
# companheiro (27B) tem pedido em voo. Nao entram aqui os estados que nao voltam
# sozinhos: `setup`/`disabled`/`stop_failed`/`start_failed`/`backoff`/`upstream`.
WAITABLE = ("window", "busy")
# t2474: recusas de PORTAO da placa (VRAM livre/juncao/link da ponte). Nao voltam sozinhas
# dentro do orcamento de espera: a cadeia passa para a proxima perna / CPU.
GATED = ("vram", "thermal", "gate_unknown")


class Outcome(NamedTuple):
    """Desfecho da rota do `stt/whisper-turbo` (t2447: a CPU pode ter corrido em paralelo).

    `backend` diz de QUEM veio a resposta (`gpu`/`cpu`); `cpu_tried` diz que a perna da CPU
    ja' foi tentada, para o `handle()` nao repetir o mesmo pedido no caminho classico;
    `leg` (t2474) e' o NOME da perna de GPU que entregou (`X-Pool-STT-Backend`).
    """

    response: web.Response | None
    reason: str | None = None
    backend: str | None = None
    cpu_tried: bool = False
    leg: str | None = None


def error(status, message):
    return web.json_response({"error": {"message": message}}, status=status,
                             headers={"Retry-After": "5"} if status == 429 else None)


async def post_form(app, url, fields, audio, seconds):
    """POST multipart no backend (`/inference`). `None` = falha transitoria."""
    form = aiohttp.FormData()
    for key, value in fields.items():
        form.add_field(key, value)
    # Do not send client filenames or credentials to the backend.
    form.add_field('file', audio, filename='audio', content_type='application/octet-stream')
    try:
        async with app.session.post(url.rstrip('/') + LEGACY, data=form,
                timeout=aiohttp.ClientTimeout(total=seconds, connect=3),
                allow_redirects=False) as r:
            chunks = bytearray()
            async for chunk in r.content.iter_chunked(65536):
                chunks += chunk
                if len(chunks) > 1024**2:
                    return None
            body = bytes(chunks)
            if r.status >= 500 or r.status in (408, 429) or 300 <= r.status < 400:
                return None
            if r.status >= 400:
                return error(400 if r.status == 400 else 422, 'audio rejected by STT backend')
            ct = r.content_type
            if ct == 'application/json':
                try:
                    decoded = json.loads(body)
                except ValueError:
                    return None
                # whisper.cpp has returned HTTP 200 with an error object.
                if isinstance(decoded, dict) and 'error' in decoded:
                    return error(422, 'audio rejected by STT backend')
                if not isinstance(decoded, dict) or not isinstance(decoded.get('text'), str):
                    return None
            elif fields.get('response_format', 'json') in ('json', 'verbose_json'):
                return None
            else:
                ct = 'text/plain'
            return web.Response(body=body, content_type=ct)
    except (aiohttp.ClientError, asyncio.TimeoutError):
        return None


def _num(value):
    """Numero finito ou `None` (o JSON da ponte pode faltar/mentir; fail-closed)."""
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if out == out and out not in (float('inf'), float('-inf')) else None


def gate_values(payload):
    """Extrai `(free_mib, junction_c, watchdog_bad)` do JSON de uma ponte (t2474).

    Contrato aceito (qualquer um, na ordem): um bloco `mi50`/`device`/`gpu` no topo, ou o
    proprio topo. Chaves: `vram_free_mib` (MiB), `junction_c` (graus) e, opcionalmente,
    `watchdog` (`alert`/`stopped_at`/`actions` do `u-mi50-thermal-watchdog`). Ausente vira
    `None` — quem decide o fail-closed e' a perna, nunca este extrator.
    """
    blocks: list[dict] = []
    if isinstance(payload, dict):
        for key in ('mi50', 'device', 'gpu'):
            bloco = payload.get(key)
            if isinstance(bloco, dict):
                blocks.append(bloco)
        blocks.append(payload)
    # o estado do vigia pode vir aninhado (`mi50.watchdog`) ou no topo (`watchdog`)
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
        if junction is None:
            junction = _num(bloco.get('junction_c'))
        # estado do vigia de juncao (`u-mi50-thermal-watchdog`): alerta ou parada = veto
        if bloco.get('alert') is True or bloco.get('stopped_at'):
            watchdog_bad = True
    return free, junction, watchdog_bad


class WaitHistogram:
    """Histograma da espera pela GPU do STT por MOTIVO e por RESULTADO (t2480/F-217).

    Fecha a ressalva declarada na t2471 (§1.1/§10) e a sugestao 1 dela: `wait/gpu` era um
    contador **sem duracao** — dava para ver que a espera comprou GPU, nunca QUANTO se
    esperou. E' exatamente esse numero que decide se o `wait_s` (3 s na D-01) esta' no ponto.

    Series `(reason, result)`:

    * `reason` = o motivo que ABRIU a espera (`window` = janela `gpu-run`/fila; `busy` = um
      turno do 27B em voo; `unknown` = nenhum motivo esperavel, so' observacao);
    * `result` = quem fechou a espera, exclusivo: `gpu` (uma placa liberou dentro do prazo),
      `cpu` (a CPU entregou sem o prazo esgotar: recusa que nao volta sozinha, freio de ETA
      ou CPU pronta) ou `timeout` (o orcamento do motivo acabou).

    Baldes fixos (segundos), grosseiros de proposito: a decisao do `wait_s` compara
    0,5 x 1 x 3 x 10 s, e baldes fixos sao o que o `/metrics` expoe sem custo por pedido.
    `+Inf` fecha a contagem, entao `pool_stt_wait_seconds_count{...}` = pedidos que passaram
    pela espera (a soma dos tres resultados nao conta o mesmo pedido duas vezes).

    O retrato e' do PROCESSO (como `pool_stt_total` e os contadores de recusa): o
    `counters.json` da t2401 leva so' o bloco do hedge (`discarded_cpu_s`/`hedges_total`).
    """

    #: Limites superiores dos baldes (s). `le` sai igual ao numero do balde.
    BUCKETS = (0.1, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 30.0)

    def __init__(self):
        #: (reason, result) -> {'buckets': [int] (nao cumulativo), 'count': int, 'sum': float}
        self.series: dict[tuple[str, str], dict] = {}

    def observe(self, reason, result, seconds) -> None:
        """Uma espera: motivo que a abriu, quem a fechou e quanto durou (nunca levanta)."""
        try:
            valor = max(0.0, float(seconds))
        except (TypeError, ValueError):
            return
        serie = self.series.setdefault(
            (str(reason or 'unknown'), str(result or 'unknown')),
            {'buckets': [0] * len(self.BUCKETS), 'count': 0, 'sum': 0.0})
        for pos, limite in enumerate(self.BUCKETS):
            if valor <= limite:
                serie['buckets'][pos] += 1
                break
        serie['count'] += 1
        serie['sum'] += valor

    def lines(self, prefix: str = 'pool_stt_wait_seconds') -> list[str]:
        """Linhas no formato do Prometheus (vazio = nenhum pedido passou pela espera)."""
        if not self.series:
            return []
        out = [f'# TYPE {prefix} histogram']
        for (reason, result), serie in sorted(self.series.items()):
            labels = f'reason="{reason}",result="{result}"'
            acumulado = 0
            for limite, contagem in zip(self.BUCKETS, serie['buckets']):
                acumulado += contagem
                out.append(f'{prefix}_bucket{{{labels},le="{limite:g}"}} {acumulado}')
            out.append(f'{prefix}_bucket{{{labels},le="+Inf"}} {serie["count"]}')
            out.append(f'{prefix}_sum{{{labels}}} {serie["sum"]:.3f}')
            out.append(f'{prefix}_count{{{labels}}} {serie["count"]}')
        return out

    def series_payload(self) -> list[dict]:
        """Visao por serie para o `/stats` (contagem e media; o `/metrics` tem os baldes)."""
        out = []
        for (reason, result), serie in sorted(self.series.items()):
            contagem = int(serie['count'])
            total = float(serie['sum'])
            out.append({'reason': reason, 'result': result, 'count': contagem,
                        'sum_s': round(total, 3),
                        'mean_s': round(total / contagem, 3) if contagem else 0.0})
        return out


class GpuLeg:
    """UMA perna de GPU do STT (t2474): sidecar `whisper.cpp` sob demanda numa placa.

    O comportamento da perna e' o da `Stt` de 1 perna da t2437..t2471 (start pelo atuador
    SSH, espera de `ready_s`, fence por janela/setup/companheiro, TTL por `idle_policy`).
    O que e' da CADEIA — ordem, exclusao mutua, hedge e orcamento por motivo — fica na
    `Stt`; a perna so' sabe subir, servir e descer a si mesma.
    """

    #: t2474: passo da checagem do portao (VRAM/juncao) da perna quente, em voo. E' o
    #: atraso maximo entre a placa fechar e o sidecar soltar a VRAM.
    GATE_POLL_S = 10.0
    #: t2474: prazo da leitura da ponte do portao (nunca segura o pedido por mais que isso).
    PROBE_TIMEOUT_S = 2.0
    #: t2480/F-219: passo da amostra da VRAM livre do COMPANHEIRO com o sidecar quente (s).
    WARM_GUARD_POLL_S = 10.0
    #: t2480/F-219: amostras SEGUIDAS abaixo do piso para acender o alerta (histerese).
    WARM_ALERT_SAMPLES = 3

    def __init__(self, app, owner, profile):
        self.app = app
        self.owner = owner
        self.cfg = app.cfg.settings.stt
        self.profile = profile
        self.name = profile.name or profile.service or TURBO
        self.lock = asyncio.Lock()  # start/stop only; the fence may stop in-flight inference
        self.gpu_busy = False
        self.warm = False
        self.need_stop = profile.enabled  # reconcile a unit left behind by a crash
        self.epoch = 0
        self.ttl = None
        self.retry_at = 0
        self.actuator = None
        #: t2474: ultima leitura do portao da placa (VRAM livre/juncao) e o motivo vigente.
        self.free_mib: float | None = None
        self.junction_c: float | None = None
        self.gate: str | None = None
        self.probe_error: str | None = None
        #: t2480/F-219: ultima leitura da VRAM livre do COMPANHEIRO com o sidecar quente
        #: (o 27B na 3090), quantas amostras seguidas ficaram abaixo do piso e se o alerta
        #: esta' aceso. Sem leitura = `None`/0/false ("nao sei" nao acende alerta).
        self.warm_free_mib: float | None = None
        self.warm_low_samples = 0
        self.warm_alert = False
        if profile.enabled:
            self.actuator = EngineActuator(replace(
                app.cfg.settings.units.actuator, action_timeout_s=5,
                engines={TURBO: ActuatorEngineCfg(host=profile.host, unit=profile.service)}))

    # -- portao da placa (t2474) --------------------------------------------

    @property
    def min_free_mib(self) -> int:
        try:
            return max(0, int(getattr(self.profile, 'min_free_mib', 0) or 0))
        except (TypeError, ValueError):
            return 0

    @property
    def max_junction_c(self) -> float:
        try:
            return max(0.0, float(getattr(self.profile, 'max_junction_c', 0.0) or 0.0))
        except (TypeError, ValueError):
            return 0.0

    @property
    def min_free_inflight_mib(self) -> int:
        """Piso de VRAM livre EM VOO (t2474; 0 = sem piso em voo).

        E' outro numero que o `min_free_mib`: o piso de SUBIDA compara a VRAM livre ANTES de
        carregar o modelo; com o sidecar quente a VRAM livre ja' caiu ~2 GiB (medido na
        t2467/t2474), entao reusar o mesmo numero derrubaria o sidecar a cada poll. Este e'
        a reserva que precisa sobrar para o VIZINHO (o 35B) nao morrer.
        """
        try:
            return max(0, int(getattr(self.profile, 'min_free_inflight_mib', 0) or 0))
        except (TypeError, ValueError):
            return 0

    @property
    def companion(self) -> str:
        """Placa que divide a GPU com este sidecar (o 27B na 3090, o 35B na MI50)."""
        return str(getattr(self.profile, 'companion', '') or '')

    @property
    def warm_min_free_mib(self) -> int:
        """t2480/F-219: piso de VRAM livre do COMPANHEIRO com o sidecar quente (MiB; 0 = off).

        E' o mesmo numero da unit do sidecar (`WHISPER_MIN_FREE_MIB=4096` no rtx3090-host): com o
        sidecar quente ja' consumindo ~2 GiB, abaixo disso o proximo `start` falharia. A
        perna da MI50 nao usa este piso — ela tem o veto EM VOO (`min_free_inflight_mib`),
        que derruba o sidecar de verdade; aqui o efeito e' so' ALERTA (nada e' derrubado).
        """
        try:
            return max(0, int(getattr(self.profile, 'warm_min_free_mib', 0) or 0))
        except (TypeError, ValueError):
            return 0

    def _companion_board(self):
        """Estado do pool da placa companheira, ou `None` se nao ha leitura (nunca levanta)."""
        try:
            boards = getattr(getattr(self.app, 'scheduler', None), 'boards', None)
            return boards.get(self.companion) if boards else None
        except Exception:          # noqa: BLE001 - o alerta nunca pode derrubar o pool
            return None

    def _sample_warm_guard(self) -> None:
        """Amostra a VRAM livre do COMPANHEIRO enquanto ESTE sidecar esta' quente (F-219).

        Leitura pura do estado do pool: a placa do companheiro ja' e' amostrada pelo laco de
        saude do scheduler (nenhum I/O daqui). O alerta acende depois de
        `WARM_ALERT_SAMPLES` amostras SEGUIDAS abaixo do piso e apaga quando a folga volta;
        leitura ausente (`vram_total_gib == 0` = ponte sem VRAM) nao acende nem mantem
        alerta aceso — "nao sei" nunca vira alarme permanente.
        """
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
                # `BoardState.vram_free_gib` e' `total - used`; aqui a conta e' a mesma e
                # funciona tambem com o estado de teste (sem a propriedade).
                livre = max(0.0, total - usada) * 1024.0
        self.warm_free_mib = livre
        if livre is None:
            self.warm_low_samples = 0
            if self.warm_alert:
                self.warm_alert = False
                log.info("STT %s: alerta de VRAM do companheiro %s apagado (sem leitura)",
                         self.name, self.companion)
            return
        self.warm_low_samples = self.warm_low_samples + 1 if livre < piso else 0
        alerta = self.warm_low_samples >= self.WARM_ALERT_SAMPLES
        if alerta and not self.warm_alert:
            log.warning("STT %s: sidecar quente com o companheiro %s em %.0f MiB livres "
                        "(piso %d MiB, %d amostras seguidas); revisar `idle_policy`/"
                        "`idle_max_s` ou drenar a nota para a CPU",
                        self.name, self.companion, livre, piso, self.warm_low_samples)
        elif self.warm_alert and not alerta:
            log.info("STT %s: VRAM do companheiro %s de volta acima do piso (%.0f >= %d MiB)",
                     self.name, self.companion, livre, piso)
        self.warm_alert = alerta

    @property
    def adopt_warm(self) -> bool:
        """Adota um sidecar de TERCEIRO que ja' responde `/health` (t2474; default false).

        Serve para staging/medicao e para sidecar gerenciado fora do pool: a perna nao
        derruba nem sobe a unit, so' passa a usa-la (com o veto de juncao e o piso EM VOO).
        Sem isso o caminho frio pararia a unit antes de subir (reconciliacao da t2441), que
        e' o comportamento certo quando o pool E' o dono do sidecar.
        """
        return bool(getattr(self.profile, 'adopt_warm', False))

    @property
    def probe_url(self) -> str:
        return str(getattr(self.profile, 'probe_url', '') or '')

    @property
    def gate_enabled(self) -> bool:
        return bool(self.probe_url or self.min_free_mib or self.max_junction_c
                    or self.min_free_inflight_mib)

    async def _probe(self):
        """Le' o JSON da ponte do portao; `None` = ponte ausente/muda (fail-closed)."""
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
        """Motivo (`vram`/`thermal`/`gate_unknown`) ou `None` com o portao aberto.

        `inflight=False` (SUBIDA): compara a VRAM livre ANTES de carregar com `min_free_mib`.
        `inflight=True` (EM VOO): compara a VRAM livre com o que tem de sobrar para o vizinho
        (`min_free_inflight_mib`) — o piso de subida nao vale aqui, o modelo ja' esta' carregado.

        Fail-closed declarado: com portao configurado e leitura ausente/ilegivel a perna
        NAO sobe (a cadeia responde pela proxima perna / CPU). Sem portao configurado
        (`min_free_mib`/`min_free_inflight_mib`/`max_junction_c`/`probe_url` zerados) a perna
        e' a da t2437..t2471.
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

    # -- ciclo de vida da perna ---------------------------------------------

    async def _stop_locked(self):
        self.epoch += 1
        self.warm = False
        if not self.need_stop:
            return True
        ok = await self.actuator.run("stop", TURBO)
        self.need_stop = not ok
        self.owner.counts['gpu', 'stop_ok' if ok else 'stop_failed'] += 1
        if not ok:
            log.error("STT %s stop could not be confirmed", self.name)
        return ok

    async def stop(self):
        """Derruba a perna (idempotente). Nao mata pedido: quem chama checa `gpu_busy`."""
        async with self.lock:
            return await self._stop_locked()

    async def fence(self, unit=None):
        if not self.actuator or (unit is not None and unit != self.profile.unit):
            return True
        async with self.lock:
            return await self._stop_locked()

    async def close(self):
        if self.ttl:
            self.ttl.cancel()
            await asyncio.gather(self.ttl, return_exceptions=True)
        await self.fence()

    async def _expire(self, epoch):
        # t2471/D-02: politica do sidecar quente. `idle` = t2441 (derruba depois de `idle_s`
        # sem pedido). `window` = mantem quente ate' a janela `gpu-run` pedir a unidade — o que
        # precisa da VRAM e' a janela, nao a ociosidade — com `idle_max_s` como teto absoluto
        # de seguranca e o `fence` (troca de setup/stop) derrubando na hora em ambas.
        # t2474: com portao configurado o laco tambem acorda em `GATE_POLL_S` e derruba o
        # sidecar se a placa fechar (VRAM/juncao) — o veto EM VOO, nao so' na subida.
        policy = self.idle_policy
        passo = self.profile.idle_s
        if policy == 'window':
            passo = min(max(self.owner.IDLE_POLL_S, 0.05), max(float(self.profile.idle_s), 0.05))
        acorda = min(passo, self.GATE_POLL_S) if self.gate_enabled else passo
        if self.warm_min_free_mib and self.companion:
            # t2480/F-219: o alerta de VRAM do companheiro amostra no passo do portao, mesmo
            # na politica `idle` (onde o TTL so' acorda em `idle_s`, tipicamente 120 s).
            acorda = min(acorda, self.WARM_GUARD_POLL_S)
        inicio = self.app.clock.now()
        while True:
            await asyncio.sleep(acorda)
            async with self.lock:
                if epoch != self.epoch or not self.warm:
                    return
                if self.warm_min_free_mib and self.companion:
                    self._sample_warm_guard()
                if self.gpu_busy:
                    inicio = self.app.clock.now()
                    continue
                if self.gate_enabled and (why := await self.gate_reason(inflight=True)):
                    self.owner.counts['gate', f'{why}_inflight'] += 1
                    log.warning("STT %s: portao da placa fechou em voo (%s; livre=%s MiB, "
                                "juncao=%s C); derrubando o sidecar",
                                self.name, why, self.free_mib, self.junction_c)
                    await self._stop_locked()
                    return
                if policy == 'window':
                    # so' a janela (ou o teto) justifica soltar a placa
                    if not (self._window_blocking()
                            or (self.app.clock.now() - inicio) >= self.idle_max_s):
                        continue
                elif (self.app.clock.now() - inicio) < passo:
                    continue
                await self._stop_locked()
                return

    @property
    def idle_policy(self) -> str:
        """t2471/D-02: `idle` (t2441) ou `window` (quente ate' a janela pedir a unidade)."""
        valor = str(getattr(self.profile, 'idle_policy', 'idle') or 'idle')
        return valor if valor in ('idle', 'window') else 'idle'

    @property
    def idle_max_s(self) -> float:
        """Teto absoluto do sidecar quente na politica `window`."""
        try:
            return max(0.0, float(getattr(self.profile, 'idle_max_s', 0.0)))
        except (TypeError, ValueError):
            return 0.0

    def _window_blocking(self) -> bool:
        """A janela `gpu-run` esta' pedindo a NOSSA unidade agora? (t2471/D-02)

        Leitura pura do estado do pool (sem I/O e sem `refresh`): a janela e' quem precisa
        da VRAM do companheiro, entao e' ela — e nao a ociosidade — que derruba o sidecar
        na politica `idle_policy: window`.
        """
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

    def _touch(self, epoch):
        if self.ttl and not self.ttl.done():
            self.ttl.cancel()
        self.ttl = asyncio.create_task(self._expire(epoch))
        # t2480/F-219: primeira amostra do companheiro JA' na subida (a prox. seria so'
        # depois de `WARM_GUARD_POLL_S`); leitura de estado, sem I/O.
        self._sample_warm_guard()

    def _refusal(self):
        """Motivo pelo qual ESTA perna recusaria o pedido agora (`None` = aceita)."""
        s = self.app.scheduler
        if not self.profile.enabled or not self.actuator:
            return 'disabled'
        if (not self.app._started or s is None or s.switching
                or (self.profile.setups and s.setup not in self.profile.setups)):
            return 'setup'
        w = s.gpu_windows
        if not w.enabled or w.fine_active or w.blocked((self.profile.unit,)):
            return 'window'
        companion = self.profile.companion
        if companion:
            b = s.boards.get(companion)
            st = self.app.pool.states.get(companion)
            if (not b or not st or not st.healthy or st.paused or st.operation_blocked
                    or b.draining or b.switching):
                return 'unavailable'
            if b.inflight or st.inflight or st.queued or st.handoff_busy:
                return 'busy'
        if self.app.clock.now() < self.retry_at:
            return 'backoff'
        return None

    async def _ready(self, epoch):
        try:
            async with asyncio.timeout(self.profile.ready_s):
                while epoch == self.epoch:
                    try:
                        async with self.app.session.get(self.profile.url.rstrip('/') + '/health',
                                timeout=aiohttp.ClientTimeout(total=1), allow_redirects=False) as r:
                            if r.status == 200:
                                return True
                    except (aiohttp.ClientError, asyncio.TimeoutError):
                        pass
                    await asyncio.sleep(0.15)
        except asyncio.TimeoutError:
            pass
        return False

    async def _alive(self) -> bool:
        """O sidecar desta perna ja' responde `/health`? (t2474: adocao de terceiro)."""
        try:
            async with self.app.session.get(
                    self.profile.url.rstrip('/') + '/health',
                    timeout=aiohttp.ClientTimeout(total=2),
                    allow_redirects=False) as r:
                return r.status == 200
        except (aiohttp.ClientError, asyncio.TimeoutError):
            return False

    async def _adopt(self):
        """Adota o sidecar ja' quente de um dono externo: sem start/stop, com os vetos.

        Devolve `(motivo, epoch)`; `motivo` `None` = esta perna pode servir agora.
        """
        async with self.owner.exclusive_lock:
            async with self.lock:
                await self.app.scheduler.gpu_windows.refresh(force=True)
                if (why := self._refusal()):
                    return why, None
                if (why := await self.owner.claim(self)):
                    self.owner.counts['exclusive', why] += 1
                    log.info("STT %s: recusada (%s) — uma engine whisper por vez",
                             self.name, why)
                    return why, None
                if self.gate_enabled and (why := await self.gate_reason(inflight=True)):
                    self.owner.counts['gate', f'{why}_inflight'] += 1
                    log.warning("STT %s: sidecar externo recusado pelo portao (%s; "
                                "livre=%s MiB, juncao=%s C)", self.name, why,
                                self.free_mib, self.junction_c)
                    return why, None
                self.warm = True
                epoch = self.epoch
        self._touch(epoch)
        log.info("STT %s: sidecar de terceiro ja' quente — adotado sem start", self.name)
        return None, epoch

    async def gpu(self, fields, audio):
        """Uma tentativa NESTA perna (sem espera nem hedge; quem orquestra e' a cadeia)."""
        why = self._refusal()
        if why or self.gpu_busy:
            return None, why or 'busy'
        self.gpu_busy = True
        epoch = None
        touched = False
        try:
            if not self.warm and self.adopt_warm and await self._alive():
                why, epoch = await self._adopt()
                if why:
                    return None, why
            elif not self.warm:
                # t2474: subida com a CADEIA serializada (exclusao mutua entre pernas).
                async with self.owner.exclusive_lock:
                    async with self.lock:
                        await self.app.scheduler.gpu_windows.refresh(force=True)
                        if (why := self._refusal()):
                            return None, why
                        if not await self._stop_locked():
                            return None, 'stop_failed'
                        if (why := self._refusal()):
                            return None, why
                        if self.gate_enabled and (why := await self.gate_reason()):
                            # t2474: portao da placa (VRAM/juncao) ANTES de carregar o modelo.
                            self.owner.counts['gate', why] += 1
                            log.warning("STT %s: recusada pelo portao da placa (%s; "
                                        "livre=%s MiB, juncao=%s C)", self.name, why,
                                        self.free_mib, self.junction_c)
                            return None, why
                        if (why := await self.owner.claim(self)):
                            self.owner.counts['exclusive', why] += 1
                            log.info("STT %s: recusada (%s) — uma engine whisper por vez",
                                     self.name, why)
                            return None, why
                        self.need_stop = True  # even if SSH fails after dispatch
                        epoch = self.epoch
                        touched = True
                        if not await self.actuator.run('start', TURBO):
                            return None, 'start_failed'
                if not await self._ready(epoch):
                    return None, 'not_ready'
            else:
                async with self.lock:
                    await self.app.scheduler.gpu_windows.refresh(force=True)
                    epoch = self.epoch
            if epoch != self.epoch or (why := self._refusal()):
                return None, why or 'fenced'
            self.warm = True
            touched = True
            r = await post_form(self.app, self.profile.url, fields, audio,
                               self.profile.inference_s)
            if r is None:
                return None, 'upstream'
            self.owner.counts['gpu', str(r.status)] += 1
            self.owner.counts[f'leg:{self.name}', str(r.status)] += 1
            self._touch(epoch)
            touched = False
            return r, None
        finally:
            try:
                if touched and epoch == self.epoch:
                    self.retry_at = self.app.clock.now() + 15
                    async with self.lock:
                        if epoch == self.epoch:
                            await self._stop_locked()
            finally:
                self.gpu_busy = False


class Stt:
    """Rota do `stt/whisper-turbo`: CADEIA de pernas de GPU + CPU (hedge mantido).

    t2474: a cadeia e' `stt.on_demand` (1a perna — a producao de hoje: 3090 do rtx3090-host)
    seguida de `stt.backup[]` (MI50 do mi50-host), e o piso e' o `ggml-small` da CPU. A proxima
    perna so' e' tentada quando a anterior recusa/esta' indisponivel, e o CPU so' entra
    quando TODAS as pernas de GPU recusam — com o hedge da t2447 intacto (a CPU parte em
    paralelo com a espera e a GPU vence se liberar dentro do orcamento).
    """

    # t2441: passo da espera pela GPU antes do fallback. A ETA da janela so' pode
    # ENCURTAR a soneca (nunca alongar alem do passo nem do orcamento `wait_s`).
    WAIT_POLL_S = 1.0
    WAIT_MIN_POLL_S = 0.1
    #: t2460/F-163: janela deslizante de `hedges_1h` no `/stats.stt.hedge`.
    HEDGE_WINDOW_S = 3600.0
    #: t2471/D-02: passo de amostragem da politica `idle_policy: window` (leitura de estado
    #: do pool, sem I/O): e' o atraso maximo entre a janela abrir e o sidecar soltar a VRAM.
    IDLE_POLL_S = 5.0

    def __init__(self, app):
        self.app = app
        self.cfg = app.cfg.settings.stt
        self.profile = self.cfg.on_demand
        self.legs = [GpuLeg(app, self, p) for p in self._profiles()]
        #: t2474: serializa a subida/derrubada entre pernas (uma engine whisper por vez).
        #: Ordem unica de aquisicao: `exclusive_lock` ANTES do lock da perna.
        self.exclusive_lock = asyncio.Lock()
        self.cpu_busy = False
        self.requests = 0
        self.counts = Counter()
        self.hedge_last = None  # ultimo desfecho do hedge (t2447), para o `/stats`
        # t2460/F-163: custo acumulado da perna de CPU DESCARTADA (o hedge que a GPU
        # venceu) e os fins de hedge da ultima hora (janela deslizante).
        self.discarded_cpu_s = 0.0
        self.hedge_ends: deque[float] = deque()
        #: t2471/F-198: total de hedges desde o primeiro retrato (sobrevive ao restart no
        #: `counters.json`); `hedge_ends` continua sendo a janela movel de 1 h.
        self.hedges_total = 0
        #: t2480/F-217: histograma da espera pela GPU por motivo e resultado (o instrumento
        #: que a F-146/t2471 pediu para revisar o `wait_s` com distribuicao, nao so' contador).
        self.wait_hist = WaitHistogram()

    def _profiles(self):
        """Pernas de GPU na ordem: `on_demand` e depois `backup[]` (t2474)."""
        out = [self.profile]
        seen = {self.profile.unit}
        for p in getattr(self.cfg, 'backup', None) or []:
            # perna DESLIGADA tambem entra na lista: aparece no `/stats.stt.chain` com
            # `refusal: disabled` e e' ignorada na rota — declarada, nunca silenciosa.
            if p.unit in seen:
                continue
            seen.add(p.unit)
            out.append(p)
        return out

    # -- compatibilidade com a rota de 1 perna (t2437..t2471) -----------------

    @property
    def primary(self):
        return self.legs[0]

    @property
    def actuator(self):
        return self.primary.actuator

    @actuator.setter
    def actuator(self, value):
        self.primary.actuator = value

    @property
    def warm(self):
        return self.primary.warm

    @warm.setter
    def warm(self, value):
        self.primary.warm = value

    @property
    def gpu_busy(self):
        return any(leg.gpu_busy for leg in self.legs)

    @gpu_busy.setter
    def gpu_busy(self, value):
        self.primary.gpu_busy = value

    @property
    def need_stop(self):
        return any(leg.need_stop for leg in self.legs)

    @need_stop.setter
    def need_stop(self, value):
        for leg in self.legs:
            leg.need_stop = value

    @property
    def ttl(self):
        return self.primary.ttl

    @ttl.setter
    def ttl(self, value):
        self.primary.ttl = value

    @property
    def epoch(self):
        return self.primary.epoch

    def metrics(self):
        lines = ['# TYPE pool_stt_gpu_warm gauge', f'pool_stt_gpu_warm {int(self.warm)}',
                 # t2441: o orçamento de espera em vigor (0 = desligado); verifica no
                 # `/metrics` qual `wait_s` está de fato rodando, sem ler a config.
                 '# TYPE pool_stt_wait_budget_s gauge',
                 f'pool_stt_wait_budget_s {self.wait_s}',
                 # t2471/D-01 (F-184): o orçamento EFETIVO por motivo (`window` x `busy`) —
                 # sem isso o `/metrics` não diz se o `wait_busy_s: 10` entrou em vigor ou se
                 # `busy` herdou o `wait_s` curto.
                 '# TYPE pool_stt_wait_budget_window_s gauge',
                 f'pool_stt_wait_budget_window_s {self.budget_for("window")}',
                 '# TYPE pool_stt_wait_budget_busy_s gauge',
                 f'pool_stt_wait_budget_busy_s {self.budget_for("busy")}',
                 # t2447: a perna dupla (CPU em paralelo) esta' em vigor agora?
                 '# TYPE pool_stt_hedge_enabled gauge',
                 f'pool_stt_hedge_enabled {int(self.hedged)}',
                 '# TYPE pool_stt_hedge_eta_limit_s gauge',
                 f'pool_stt_hedge_eta_limit_s {self.hedge_gpu_eta_s}',
                 # t2460/F-163: custo da perna de CPU descartada e hedge/hora (o que
                 # diz se o hedge esta' comprando GPU ou so' gastando CPU).
                 '# TYPE pool_stt_discarded_cpu_seconds_total counter',
                 f'pool_stt_discarded_cpu_seconds_total {self.discarded_cpu_s:.3f}',
                 '# TYPE pool_stt_hedges_1h gauge',
                 f'pool_stt_hedges_1h {self.hedges_1h()}',
                 # t2471/F-198: o total acumulado (o de 1 h é janela móvel; este é o que
                 # sobrevive ao restart via `counters.json`).
                 '# TYPE pool_stt_hedges_total counter',
                 f'pool_stt_hedges_total {int(self.hedges_total)}',
                 # t2474: quantas pernas a cadeia tem, quais estao quentes e a leitura do
                 # portao da placa de cada uma (a MI50 divide os 16 GiB com o 35B).
                 '# TYPE pool_stt_legs gauge', f'pool_stt_legs {len(self.legs)}',
                 '# TYPE pool_stt_leg_warm gauge']
        for leg in self.legs:
            lines.append(f'pool_stt_leg_warm{{leg="{leg.name}"}} {int(leg.warm)}')
        leituras = [leg for leg in self.legs if leg.free_mib is not None]
        if leituras:
            lines.append('# TYPE pool_stt_leg_free_mib gauge')
            for leg in leituras:
                lines.append(f'pool_stt_leg_free_mib{{leg="{leg.name}"}} {leg.free_mib:.0f}')
        quentes = [leg for leg in self.legs if leg.junction_c is not None]
        if quentes:
            lines.append('# TYPE pool_stt_leg_junction_c gauge')
            for leg in quentes:
                lines.append(f'pool_stt_leg_junction_c{{leg="{leg.name}"}} '
                             f'{leg.junction_c:.0f}')
        # t2480/F-219: VRAM livre do COMPANHEIRO com o sidecar quente e o alerta com
        # histerese — o `pool_stt_gpu_warm` sozinho dizia "tem sidecar na placa", nunca
        # "a placa ficou sem folga para o 27B". Publica so' quem tem o guarda ligado.
        guarda = [leg for leg in self.legs if leg.warm_min_free_mib and leg.warm_free_mib is not None]
        if guarda:
            lines.append('# TYPE pool_stt_leg_warm_free_mib gauge')
            for leg in guarda:
                lines.append(f'pool_stt_leg_warm_free_mib{{leg="{leg.name}",'
                             f'companion="{leg.companion}"}} {leg.warm_free_mib:.0f}')
            lines.append('# TYPE pool_stt_leg_warm_vram_floor_mib gauge')
            for leg in guarda:
                lines.append(f'pool_stt_leg_warm_vram_floor_mib{{leg="{leg.name}",'
                             f'companion="{leg.companion}"}} {leg.warm_min_free_mib}')
            lines.append('# TYPE pool_stt_leg_warm_vram_low gauge')
            for leg in guarda:
                lines.append(f'pool_stt_leg_warm_vram_low{{leg="{leg.name}",'
                             f'companion="{leg.companion}"}} {int(leg.warm_alert)}')
            lines.append('# TYPE pool_stt_leg_warm_vram_low_samples gauge')
            for leg in guarda:
                lines.append(f'pool_stt_leg_warm_vram_low_samples{{leg="{leg.name}",'
                             f'companion="{leg.companion}"}} {leg.warm_low_samples}')
        # t2480/F-217: a duracao da espera por motivo e resultado (o numero que faltava
        # para revisar o `wait_s` da D-01: `wait/gpu` era so' um contador).
        lines.extend(self.wait_hist.lines())
        lines.append('# TYPE pool_stt_total counter')
        for (backend, result), value in sorted(self.counts.items()):
            lines.append(f'pool_stt_total{{backend="{backend}",result="{result}"}} {value}')
        return '\n'.join(lines) + '\n'

    @property
    def wait_s(self):
        """Orcamento de espera pela GPU antes do fallback (t2441; 0 = sem espera)."""
        return max(0.0, float(self.profile.wait_s))

    # -- t2480/F-217: histograma da espera ----------------------------------

    def _wait_reason(self, reasons):
        """Motivo que ABRIU a espera: o primeiro da cadeia com orcamento > 0 (F-217).

        A ordem e' a da cadeia (a perna primaria primeiro), entao com `window` na 3090 e
        `unavailable` na MI50 a serie e' `window`. Sem nenhum motivo esperavel, a primeira
        recusa nomeada (observacao; esses casos normalmente nem passam pela espera).
        """
        for why in reasons or ():
            if why in WAITABLE and self.budget_for(why) > 0:
                return why
        return next((why for why in reasons or () if why), None)

    def _can_wait(self, reasons) -> bool:
        """Ha' orcamento para esperar por algum motivo desta lista? (F-217: o filtro)"""
        return any(why in WAITABLE and self.budget_for(why) > 0 for why in reasons or ())

    def _observe_wait(self, reason, result, seconds) -> None:
        """Registra UMA espera fechada no histograma do `/metrics` (F-217)."""
        self.wait_hist.observe(reason, result, seconds)

    # -- t2471/D-01 (F-184): orcamento de espera POR MOTIVO -------------------

    def _motivo_budget(self, valor) -> float | None:
        """Orcamento declarado para UM motivo (`None` = herda o `wait_s`)."""
        if valor is None:
            return None
        try:
            return max(0.0, float(valor))
        except (TypeError, ValueError):
            return None

    def budget_for(self, reason: str | None) -> float:
        """Orcamento de espera para o MOTIVO da recusa (t2471/D-01).

        `busy` = um turno do 27B em voo (segundos, vale esperar os 10 s da t2441);
        `window` = janela `gpu-run`/fila, de duracao arbitraria (vale o `wait_s` base, hoje
        3 s: com o hedge o prazo e' so' espera, o CPU entrega no instante do prazo).
        `wait_s: 0` desliga a espera de TODOS os motivos (comportamento da t2437) e um
        motivo com orcamento 0 (ex.: `wait_busy_s: 0`) cai na hora, como antes da t2441.
        Motivo de portao (`vram`/`thermal`/`gate_unknown`) nao espera: orcamento 0.
        """
        base = self.wait_s
        if base <= 0:
            return 0.0
        if reason == 'window':
            especifico = self._motivo_budget(getattr(self.profile, 'wait_window_s', None))
        elif reason == 'busy':
            especifico = self._motivo_budget(getattr(self.profile, 'wait_busy_s', None))
        elif reason in GATED:
            # t2474: portao da placa nao volta sozinho dentro do orcamento — nao espera.
            return 0.0
        else:
            especifico = None
        return base if especifico is None else especifico

    @property
    def one_engine(self) -> bool:
        """t2474: uma engine whisper por vez (regra do dono, 29/11). Default ligado."""
        return bool(getattr(self.cfg, 'one_engine', True))

    @property
    def exclusive(self) -> bool:
        """A exclusao mutua tem efeito pratico? (so' com mais de uma perna de GPU)."""
        return self.one_engine and sum(1 for leg in self.legs if leg.profile.enabled) > 1

    @property
    def hedge(self):
        """t2447: CPU em paralelo com a espera pela GPU (`false` = comportamento da t2441)."""
        return bool(getattr(self.profile, 'hedge', True))

    @property
    def hedge_gpu_eta_s(self):
        """t2447: teto da ETA da janela para manter a GPU no hedge (0 = sem limite)."""
        try:
            return max(0.0, float(getattr(self.profile, 'hedge_gpu_eta_s', 0.0)))
        except (TypeError, ValueError):
            return 0.0

    @property
    def hedged(self):
        """O hedge em vigor: alguma perna ligada, hedge ligado e com orcamento de espera."""
        return (any(leg.profile.enabled for leg in self.legs) and self.hedge
                and self.wait_s > 0)

    # -- t2471/F-198: o custo do hedge no retrato de counters da t2401 --------

    def counters_payload(self) -> dict:
        """Contadores do hedge que sobrevivem ao restart (`counters.json`, t2401).

        `discarded_cpu_s` (float acumulado) e `hedges_total` (execucoes desde o primeiro
        retrato); a janela de 1 h (`hedge_ends`) e' do processo e recomeca vazia — e' uma
        janela movel, nao um total. Sem isso, "quanto de CPU o hedge queimou no mes"
        morria a cada restart do pool (t2464 §7).
        """
        return {'discarded_cpu_s': round(float(self.discarded_cpu_s), 3),
                'hedges_total': int(self.hedges_total)}

    def restore_counters(self, data) -> int:
        """Soma o retrato anterior nos contadores do hedge (nunca levanta)."""
        if not isinstance(data, dict):
            return 0
        restaurados = 0
        try:
            cpu_s = float(data.get('discarded_cpu_s') or 0.0)
        except (TypeError, ValueError):
            cpu_s = 0.0
        if cpu_s > 0:
            self.discarded_cpu_s += cpu_s
            restaurados += 1
        try:
            total = int(data.get('hedges_total') or 0)
        except (TypeError, ValueError):
            total = 0
        if total > 0:
            self.hedges_total += total
            restaurados += 1
        return restaurados

    def snapshot(self):
        """Estado do produto STT para o `/stats` (t2446/F-147; cadeia na t2474).

        Uma leitura so responde o que hoje exige abrir o `/metrics` e a config: o bloco
        `on_demand` em vigor (`url`/`unit`/`wait_s`/`ready_s`/`idle_s`/`setups`), se o sidecar
        CUDA esta quente, os contadores por backend/desfecho e o motivo que o **proximo**
        pedido ouviria agora (`gpu_refusal`; `None` = a GPU aceitaria). Nada de conteudo de
        audio nem de caminho de arquivo: so' estado. Com mais de uma perna, o bloco `chain`
        diz — por perna — `warm`, `refusal` e a ultima leitura do portao da placa.
        """
        p = self.profile
        refused = []
        for leg in self.legs:
            try:
                why = leg._refusal()
            except Exception:          # noqa: BLE001 - o /stats nunca pode derrubar o pool
                why = None
            refused.append(why)
        counters: dict[str, dict[str, int]] = {}
        for (backend, result), value in sorted(self.counts.items()):
            counters.setdefault(str(backend), {})[str(result)] = int(value)
        out = {
            'cpu_url': self.cfg.cpu_url,
            'on_demand': {
                'enabled': bool(p.enabled),
                'url': p.url,
                'unit': p.unit,
                'companion': p.companion,
                'service': p.service,
                'setups': list(p.setups),
                'wait_s': self.wait_s,
                # t2471/D-01: o orcamento EFETIVO por motivo (o que o proximo pedido vai
                # ouvir) — `None`/ausente na config ja' resolvido aqui.
                'wait_window_s': self.budget_for('window'),
                'wait_busy_s': self.budget_for('busy'),
                'ready_s': float(p.ready_s),
                'idle_s': float(p.idle_s),
                # t2471/D-02: a politica do sidecar quente e o teto absoluto dela.
                'idle_policy': self.primary.idle_policy,
                'idle_max_s': self.primary.idle_max_s,
                'inference_s': float(p.inference_s),
            },
            'warm': bool(self.warm),
            'requests': int(self.requests),
            'gpu_busy': bool(self.gpu_busy),
            'cpu_busy': bool(self.cpu_busy),
            'need_stop': bool(self.need_stop),
            'gpu_refusal': refused[0] if refused else 'disabled',
            # t2480/F-217: a espera pela GPU em numeros — orcamento por motivo e as series
            # do histograma (contagem/media por motivo x resultado). O `/metrics` tem os
            # baldes; aqui e' a leitura de uma linha que a revisao do `wait_s` precisa.
            'wait': {
                'budget_s': self.wait_s,
                'window_s': self.budget_for('window'),
                'busy_s': self.budget_for('busy'),
                'series': self.wait_hist.series_payload(),
            },
            # t2480/F-219: VRAM livre do COMPANHEIRO com o sidecar quente e o alerta
            # (histerese de `WARM_ALERT_SAMPLES` amostras). Uma entrada por perna com o
            # guarda ligado no config (`warm_min_free_mib`), inclusive a primaria.
            'warm_guard': [{
                'leg': leg.name,
                'companion': leg.companion,
                'min_free_mib': leg.warm_min_free_mib,
                'free_mib': None if leg.warm_free_mib is None else round(leg.warm_free_mib),
                'low_samples': int(leg.warm_low_samples),
                'alert': bool(leg.warm_alert),
            } for leg in self.legs if leg.warm_min_free_mib],
            # t2447: o hedge (CPU em paralelo) em vigor e o ultimo desfecho dele —
            # `backend` diz quem entregou (`gpu`/`cpu`/`eta_skip`) e `cpu_s` quanto custou
            # a perna descartada.
            'hedge': {
                'enabled': bool(self.hedged),
                'eta_limit_s': self.hedge_gpu_eta_s,
                'last': dict(self.hedge_last) if self.hedge_last else None,
                # t2460/F-163: o custo do hedge ao longo do tempo, nao so' o do ultimo
                # pedido: CPU descartada (acumulada, s) e quantos hedges por hora.
                'discarded_cpu_s': round(self.discarded_cpu_s, 3),
                'hedges_1h': self.hedges_1h(),
                # t2471/F-198: o total acumulado (o de 1 h e' janela movel) — este e' o
                # numero que sobrevive ao restart pelo `counters.json`.
                'hedges_total': int(self.hedges_total),
            },
            'counters': counters,
        }
        if len(self.legs) > 1:
            # t2474: a cadeia, na ordem em que e' tentada (a CPU e' o piso e nao aparece).
            out['chain'] = [{
                'name': leg.name,
                'url': leg.profile.url,
                'unit': leg.profile.unit,
                'host': leg.profile.host,
                'service': leg.profile.service,
                'enabled': bool(leg.profile.enabled),
                'warm': bool(leg.warm),
                'gpu_busy': bool(leg.gpu_busy),
                'refusal': refused[i] if i < len(refused) else None,
                'gate': leg.gate,
                'probe_url': leg.probe_url,
                'min_free_mib': leg.min_free_mib,
                'min_free_inflight_mib': leg.min_free_inflight_mib,
                'adopt_warm': leg.adopt_warm,
                'max_junction_c': leg.max_junction_c,
                'free_mib': None if leg.free_mib is None else round(leg.free_mib),
                'junction_c': None if leg.junction_c is None else round(leg.junction_c),
                'warm_min_free_mib': leg.warm_min_free_mib,
                'warm_free_mib': None if leg.warm_free_mib is None else round(leg.warm_free_mib),
                'warm_vram_low': bool(leg.warm_alert),
                'warm_vram_low_samples': int(leg.warm_low_samples),
            } for i, leg in enumerate(self.legs)]
        return out

    # -- fence/close de TODAS as pernas --------------------------------------

    async def fence(self, unit=None):
        ok = True
        for leg in self.legs:
            if unit is None or leg.profile.unit == unit:
                ok = await leg.fence(unit) and ok
        return ok

    async def close(self):
        for leg in self.legs:
            await leg.close()

    # -- t2474: exclusao mutua (uma engine whisper por vez) ------------------

    async def claim(self, leg):
        """Uma engine whisper por vez: derruba as outras pernas antes desta subir.

        Chamado pela perna que vai subir, com o `exclusive_lock` da cadeia na mao. Pernas
        DESLIGADAS nao entram (nao tem sidecar). Se outra perna estiver com pedido em voo
        a perna nova RECUSA (`exclusive`) em vez de matar a transcricao de quem esta'
        respondendo — a cadeia cai para a CPU, que e' o piso do produto.
        """
        if not self.exclusive:
            return None
        for other in self.legs:
            if other is leg or not other.profile.enabled:
                continue
            if other.gpu_busy:
                return 'exclusive'
            if other.warm or other.need_stop:
                if not await other.stop():
                    return 'exclusive'
        return None

    # -- t2441: espera curta pela placa antes de cair para a CPU ---------------

    def _reasons(self):
        """Motivo de recusa de CADA perna, na ordem da cadeia."""
        return [leg._refusal() for leg in self.legs]

    async def _try_legs(self, fields, audio):
        """Tenta as pernas NA ORDEM da cadeia (a proxima so' se a anterior recusou)."""
        reasons: list[str] = []
        for leg in self.legs:
            response, why = await leg.gpu(fields, audio)
            if response is not None:
                return response, reasons, leg
            reasons.append(why or 'unknown')
        return None, reasons, None

    def _deadline_for(self, started, reasons, deadline):
        """Instante limite da espera dados os MOTIVOS das pernas (t2471/D-01; t2474).

        Regra: o orcamento do motivo so' ALONGA o prazo ja' acumulado (um `busy` no meio de
        uma janela vale os 10 s dele); motivo com orcamento 0 (portao/`disabled`) devolve
        `started` — ou seja, "nao espere por ESTE motivo".
        """
        limite = started
        for why in reasons:
            budget = self.budget_for(why)
            if why in WAITABLE and budget > 0:
                limite = max(limite, started + budget)
        return max(deadline, limite)

    async def _gpu_wait(self, fields, audio):
        """Cadeia com espera curta pela placa antes de cair para a CPU (t2441).

        `on_demand.wait_s` (t2471/D-01: base 3 s; `wait_window_s`/`wait_busy_s` por motivo)
        e' o orcamento de espera, contado a partir da PRIMEIRA recusa; 0 desliga
        (comportamento da t2437). So' se espera por recusa transitoria de ocupacao
        (`WAITABLE`): o `ggml-small` da CPU custa ~5x de WER e 20-40x de latencia (t2432),
        entao esperar a janela fina fechar ou o turno do 27B terminar e' melhor que
        responder errado. A janela pode durar mais que o orcamento — e' o preco declarado:
        no maximo `wait_s` de espera e o fallback de sempre, nunca um 503.
        """
        budget = self.wait_s
        clock = self.app.clock
        started = clock.now()
        response, reasons, leg = await self._try_legs(fields, audio)
        if response is None:
            # t2471/D-01: distribuicao das recusas por MOTIVO (uma por perna e por pedido).
            for why in reasons:
                self.counts['refusal', why or 'unknown'] += 1
        # t2480/F-217: o motivo que ABRE a espera (antes de qualquer nova tentativa) e se ha'
        # orcamento para esperar por ele — sem orcamento o pedido nao passa pela espera.
        abertura = self._wait_reason(reasons) if response is None else None
        pode_esperar = response is None and budget > 0 and self._can_wait(reasons)
        if response is not None or budget <= 0:
            if response is None:
                self._log_fallback(reasons, 0.0)
            return response, reasons, leg
        waited = False
        esgotou = False
        seen = list(reasons)
        deadline = self._deadline_for(started, reasons, started)
        while response is None and any(why in WAITABLE for why in reasons):
            deadline = self._deadline_for(started, reasons, deadline)
            left = deadline - clock.now()
            if left <= 0:
                esgotou = True
                break
            pause = self.WAIT_POLL_S
            if 'window' in reasons:
                # A ETA (`max_s - age_s`) e' um TETO, nao a duracao esperada: ela so'
                # encurta a soneca quando ja' e' menor que o passo de poll (acordar
                # quando o ticket declara sair). Ela nunca alonga a espera.
                eta = self._window_eta()
                if eta is not None and eta < pause:
                    pause = max(eta, self.WAIT_MIN_POLL_S)
            pause = min(pause, left)
            await clock.sleep(pause)
            waited = True
            response, reasons, leg = await self._try_legs(fields, audio)
            if response is None:
                seen.extend(reasons)
            else:
                self.counts['wait', 'gpu'] += 1
        if pode_esperar:
            # t2480/F-217: uma amostra por pedido que entrou na espera; `esgotou` separa
            # "o prazo acabou" de "a CPU entregou antes" (resultados exclusivos).
            self._observe_wait(abertura, 'gpu' if response is not None else
                               ('timeout' if esgotou else 'cpu'), clock.now() - started)
        if response is None:
            # t2471/D-01: qual motivo esgotou o orcamento (o dado que a F-146 pedia para
            # decidir `wait_s` por motivo, agora separado no `/metrics`). Motivo com
            # orcamento 0 nao "esgotou" nada: ele nunca espera.
            for why in dict.fromkeys(reasons):
                if why in WAITABLE and self.budget_for(why) > 0:
                    self.counts['wait_timeout', why] += 1
            if waited:
                self.counts['wait', 'cpu'] += 1
            self._log_fallback(seen, clock.now() - started)
        return response, reasons, leg

    def _log_fallback(self, seen, waited_s):
        """Operacional: nota de voz entregue pelo CPU (WER ~5x) e por que.

        A SEQUENCIA de motivos importa (`window` fechando -> `busy` do 27B em voo), por
        isso vai deduplicada e em ordem.
        """
        log.info("STT: GPU indisponivel (%s)%s; respondendo pelo CPU",
                 ','.join(dict.fromkeys([s for s in seen if s])) or '-',
                 f" depois de esperar {waited_s:.1f}s" if waited_s >= 1 else '')

    def _window_eta(self):
        """ETA (s) do bloqueio das unidades da cadeia, ou None se nao ha estimativa."""
        worst = None
        for leg in self.legs:
            try:
                eta = self.app.scheduler.gpu_windows.remaining_s((leg.profile.unit,))
            except (AttributeError, TypeError, ValueError):
                continue
            if isinstance(eta, (int, float)) and eta >= 0:
                worst = eta if worst is None else min(worst, eta)
        return worst

    # -- t2447: hedge (CPU em paralelo com a espera pela GPU) -----------------

    def _hedge_worth_it(self):
        """Vale disparar a CPU JA'? So' na recusa transitoria, com orcamento e CPU livre.

        Recusa operacional (`setup`/`disabled`/portao)`/...) nao volta sozinha: ali o
        caminho e' a CPU direto, como na t2441. CPU ocupada (outro pedido em voo) impede a
        perna dupla — nesse caso vale o caminho da t2441 (espera e, se nao voltar, o 429).

        t2474: exige que TODAS as pernas recusem e que ao menos uma recusa seja esperavel
        com orcamento > 0 — se qualquer perna aceitaria o pedido agora, a CPU e' desperdicio
        (regra do dono: GPU dentro do prazo ganha).
        """
        if not self.hedged or self.cpu_busy:
            return False
        reasons = self._reasons()
        if not reasons or any(r is None for r in reasons):
            return False
        return any(r in WAITABLE and self.budget_for(r) > 0 for r in reasons)

    def _hedge_eta_fits(self):
        """Limite opcional (`hedge_gpu_eta_s`): a janela declara fechar dentro do teto?

        0 = sem limite (o hedge vale sempre). ETA desconhecida (`None` = o ticket nao declara
        `max_s`) conta como "cabe": o limite e' economia de latencia, nao uma cerca — sem
        estimativa, a regra do dono (GPU dentro do prazo ganha) continua valendo.
        """
        limit = self.hedge_gpu_eta_s
        if limit <= 0:
            return True
        eta = self._window_eta()
        return eta is None or eta <= limit

    def _hedge_note(self, backend, reason, info, waited_s):
        """Registra o ultimo desfecho do hedge para o `/stats.stt.hedge.last`.

        `backend` e' `gpu`/`cpu` (quem entregou) ou `eta_skip` (o freio de ETA pulou o hedge).
        """
        cpu_s = info.get('cpu_s')
        self.hedge_last = {
            'backend': backend,
            'reason': reason,
            'cpu_s': None if cpu_s is None else round(float(cpu_s), 3),
            'waited_s': round(max(0.0, float(waited_s)), 3),
        }

    async def _gpu_route(self, fields, audio):
        """Rota do `stt/whisper-turbo`: hedge (t2447) ou a espera simples da t2441."""
        if not self._hedge_worth_it():
            response, reasons, leg = await self._gpu_wait(fields, audio)
            return Outcome(response, reasons[0] if reasons else None,
                           'gpu' if response is not None else None,
                           leg=leg.name if leg else None)
        if not self._hedge_eta_fits():
            # A janela declara fechar FORA do teto: nao ha o que hedgear — CPU direto,
            # pelo caminho classico do `handle()` (mesma resposta, um request so').
            self.counts['hedge', 'eta_skip'] += 1
            why = next((r for r in self._reasons() if r), 'window')
            self.counts['refusal', why] += 1
            self._hedge_note('eta_skip', why, {}, 0.0)
            log.info("STT: hedge pulado (ETA da fila acima de %.1fs); respondendo pelo CPU",
                     self.hedge_gpu_eta_s)
            return Outcome(None, why)
        return await self._hedge(fields, audio)

    def hedges_1h(self) -> int:
        """Quantos hedges terminaram na ultima hora (janela deslizante; t2460/F-163).

        Conta **execucoes** do hedge (`hedge/gpu` + `hedge/cpu`), nao o `eta_skip` (ali o
        hedge nao correu). Serve de denominador para `discarded_cpu_s`: "quantos hedges
        por hora e quanto de CPU cada um queimou".
        """
        self._prune_hedges()
        return len(self.hedge_ends)

    def _prune_hedges(self, now: float | None = None) -> None:
        cut = (self.app.clock.now() if now is None else now) - self.HEDGE_WINDOW_S
        while self.hedge_ends and self.hedge_ends[0] <= cut:
            self.hedge_ends.popleft()

    def _hedge_account(self, info) -> None:
        """Fecha a conta de um hedge: janela de 1 h e CPU descartada (t2460/F-163).

        Chamado no `finally` do `_hedge`, quando `info['cpu_s']` ja' foi medido (inclusive
        no caso em que a perna da CPU e' cancelada porque a GPU venceu). `used` marca a
        perna cuja resposta foi **entregue**; nas outras o trabalho foi descartado — e'
        esse custo que `discarded_cpu_s` acumula.
        """
        now = self.app.clock.now()
        self.hedge_ends.append(now)
        self.hedges_total += 1          # t2471/F-198: total acumulado (vai ao counters.json)
        self._prune_hedges(now)
        cpu_s = info.get('cpu_s')
        if not info.get('used') and cpu_s:
            self.discarded_cpu_s += float(cpu_s)
        # a nota do desfecho pode ter sido criada antes de a perna ser cancelada
        if self.hedge_last is not None and cpu_s is not None:
            if self.hedge_last.get('cpu_s') is None:
                self.hedge_last['cpu_s'] = round(float(cpu_s), 3)

    async def _hedge(self, fields, audio):
        """Transcreve na CPU **ja'** e tenta a CADEIA em paralelo ate' o orcamento (t2447).

        Regra do dono: se a GPU liberar dentro do orcamento, a resposta entregue e' a DA GPU
        — mesmo que a CPU ja' tenha terminado, porque o `ggml-small` erra ~5x mais (t2432).
        Se nao liberar, a resposta da CPU e' entregue **assim que ela termina**: o prazo e'
        teto da espera pela GPU, nunca um atraso artificial na entrega do CPU.

        t2471/D-01: o prazo inicial e' o orcamento do MOTIVO que recusou (o maior entre as
        pernas esperaveis); a troca de motivo dentro do laco reusa `_deadline_for`.

        A perna da CPU ocupa o slot (`cpu_busy`) e pode ser cancelada: o backend `:8098`
        termina a transcricao descartada por conta dele (custo declarado, medido na t2447).
        """
        clock = self.app.clock
        started = clock.now()
        reasons = self._reasons()
        # t2480/F-217: o motivo que abre o hedge (o mesmo que da' o orcamento ao prazo).
        abertura = self._wait_reason(reasons)
        deadline = self._deadline_for(started, reasons, started)
        for why in reasons:
            if why:
                # t2471/D-01: a recusa que abriu o hedge (uma por perna e por pedido)
                self.counts['refusal', why] += 1
        info = {'cpu_s': None, 'reason': abertura}
        self.cpu_busy = True            # reserva o slot ANTES de disparar a perna
        cpu = asyncio.create_task(self._cpu_leg(fields, audio, info))
        try:
            return await self._hedge_loop(cpu, fields, audio, info, started, deadline)
        finally:
            self.cpu_busy = False
            if not cpu.done():
                cpu.cancel()
                await asyncio.gather(cpu, return_exceptions=True)
            self._hedge_account(info)

    async def _cpu_leg(self, fields, audio, info):
        """Perna da CPU do hedge: mede a duracao mesmo quando a resposta e' descartada."""
        t0 = self.app.clock.now()
        try:
            return await post_form(self.app, self.cfg.cpu_url, fields, audio,
                                   self.cfg.cpu_timeout_s)
        finally:
            info['cpu_s'] = max(0.0, self.app.clock.now() - t0)

    async def _hedge_loop(self, cpu, fields, audio, info, started, deadline):
        clock = self.app.clock
        seen: list[str] = []
        while True:
            response, reasons, leg = await self._try_legs(fields, audio)
            if response is not None:
                return self._hedge_win_gpu(response, cpu, info, started, leg)
            seen.extend(reasons or ['unknown'])
            if not any(why in WAITABLE for why in reasons):
                # Nenhuma placa volta sozinha: a CPU ja' esta' em curso, entrega ela.
                return await self._hedge_win_cpu(cpu, info, reasons, seen, started, 'cpu')
            deadline = self._deadline_for(started, reasons, deadline)
            left = deadline - clock.now()
            if left <= 0:
                for why in dict.fromkeys(reasons):
                    if why in WAITABLE and self.budget_for(why) > 0:
                        self.counts['wait_timeout', why] += 1
                return await self._hedge_win_cpu(cpu, info, reasons, seen, started, 'timeout')
            if cpu.done() and not self._hedge_eta_fits():
                # CPU pronta e a janela declara fechar FORA do teto: nao seguramos o
                # usuario ate' o prazo (o custo do caso "GPU libera perto do fim").
                return await self._hedge_win_cpu(cpu, info, reasons, seen, started, 'cpu')
            pause = min(self.WAIT_POLL_S, left)
            if 'window' in reasons:
                # A ETA e' teto, nao duracao: so' encurta a soneca (t2441 §4).
                eta = self._window_eta()
                if eta is not None and eta < pause:
                    pause = max(eta, self.WAIT_MIN_POLL_S)
            if cpu.done():
                await clock.sleep(pause)     # sem tarefa para acordar: dorme o passo
            else:
                # Acorda no passo do poll OU quando a perna da CPU terminar — e' o que
                # permite entregar o CPU sem esperar o fim do prazo.
                await asyncio.wait({cpu}, timeout=pause)

    def _hedge_win_gpu(self, response, cpu, info, started, leg):
        """Uma placa da cadeia liberou dentro do prazo: ela ganha, mesmo com a CPU pronta."""
        self.counts['hedge', 'gpu'] += 1
        waited = self.app.clock.now() - started
        self._observe_wait(info.get('reason'), 'gpu', waited)     # t2480/F-217
        self._hedge_note('gpu', None, info, waited)
        discarded = '' if not cpu.done() else f" (CPU ja' pronta em {info['cpu_s']:.1f}s)"
        log.info("STT: GPU (%s) liberou em %.1fs dentro do hedge; entregando a GPU%s",
                 leg.name, waited, discarded)
        return Outcome(response, None, 'gpu', cpu_tried=True, leg=leg.name)

    async def _hedge_win_cpu(self, cpu, info, why, seen, started, result='cpu'):
        """Entrega a resposta da CPU: espera so' o que falta dela, nunca o prazo inteiro.

        `result` (t2480/F-217) e' o desfecho da ESPERA para o histograma: `cpu` (a espera
        fechou sem gastar o orcamento: recusa que nao volta sozinha, freio de ETA ou CPU
        pronta) ou `timeout` (o orcamento do motivo acabou).
        """
        if not cpu.done():
            elapsed = self.app.clock.now() - started
            log.info("STT: GPU indisponivel (%s) apos %.1fs de hedge; aguardando a CPU ja' "
                     "em curso", ','.join(dict.fromkeys([s for s in seen if s])) or '-', elapsed)
        try:
            response = await cpu
        except Exception as exc:       # noqa: BLE001 - a perna da CPU nao pode virar 500
            log.warning("STT: perna de CPU do hedge falhou (%s)", type(exc).__name__)
            response = None
        waited = self.app.clock.now() - started
        self._observe_wait(info.get('reason'), result, waited)    # t2480/F-217
        motivo = next((r for r in why if r in WAITABLE), None) or (
            why[0] if why else None)
        if response is None:
            self.counts['cpu', 'upstream'] += 1
            info['used'] = False
            log.info("STT: GPU indisponivel (%s) em %.1fs e a perna de CPU do hedge falhou",
                     ','.join(dict.fromkeys([s for s in seen if s])) or '-', waited)
            return Outcome(None, motivo, None, cpu_tried=True)
        info['used'] = True
        self.counts['hedge', 'cpu'] += 1
        self.counts['fallback', motivo] += 1   # a nota foi respondida pelo CPU por recusa da GPU
        self.counts['cpu', str(response.status)] += 1
        response.headers['X-Pool-STT-Backend'] = SMALL
        self._hedge_note('cpu', motivo, info, waited)
        log.info("STT: GPU indisponivel (%s) em %.1fs; respondendo pelo CPU (hedge, %.1fs)",
                 ','.join(dict.fromkeys([s for s in seen if s])) or '-', waited, info['cpu_s'] or 0.0)
        return Outcome(response, motivo, 'cpu', cpu_tried=True)

    async def _parse(self, request):
        if request.content_type != 'multipart/form-data':
            raise web.HTTPUnsupportedMediaType(text='multipart/form-data required')
        if request.content_length is not None and request.content_length > self.cfg.max_file_bytes + 65536:
            raise web.HTTPRequestEntityTooLarge(max_size=self.cfg.max_file_bytes + 65536,
                                                actual_size=request.content_length)
        fields, audio = {}, bytearray()
        try:
            async with asyncio.timeout(self.cfg.upload_timeout_s):
                reader = await request.multipart()
                async for part in reader:
                    if (not isinstance(part, aiohttp.BodyPartReader)
                            or part.name not in FIELDS | {'file'}
                            or part.name in fields or part.name == 'file' and audio):
                        raise web.HTTPBadRequest(text='invalid or duplicate form field')
                    if part.headers.get('Content-Transfer-Encoding') or part.headers.get('Content-Encoding'):
                        raise web.HTTPBadRequest(text='encoded form fields are not accepted')
                    is_file = part.name == 'file'
                    size = self.cfg.max_file_bytes if is_file else 4096
                    data = audio if is_file else bytearray()
                    while chunk := await part.read_chunk():
                        data.extend(chunk)
                        if len(data) > size:
                            raise web.HTTPRequestEntityTooLarge(max_size=size, actual_size=len(data))
                    if is_file and not data:
                        raise web.HTTPBadRequest(text='empty audio file')
                    if not is_file:
                        fields[part.name] = data.decode('utf-8')
        except asyncio.TimeoutError:
            raise web.HTTPRequestTimeout(text='upload timeout') from None
        except (ValueError, AssertionError, aiohttp.ClientPayloadError):
            raise web.HTTPBadRequest(text='invalid multipart') from None
        if not audio:
            raise web.HTTPBadRequest(text='file required')
        return fields, bytes(audio)

    async def _normalize_audio(self, audio):
        if not self.cfg.ffmpeg_path or audio[:4] == b'RIFF' and audio[8:12] == b'WAVE':
            return audio
        # :8098 rejects Ogg/Opus; normalize once so either backend can take over
        # without a second decode. Bound file growth and converter runtime.
        with TemporaryDirectory(prefix='pool-stt-') as tmp:
            dest = Path(tmp) / 'audio.wav'
            cmd = [self.cfg.ffmpeg_path, '-nostdin', '-loglevel', 'error', '-threads', '1',
                   '-protocol_whitelist', 'pipe', '-i', 'pipe:0', '-map', '0:a:0',
                   '-filter_threads', '1', '-t', str(self.cfg.max_file_bytes // 32000 + 1),
                   '-ar', '16000', '-ac', '1',
                   '-c:a', 'pcm_s16le', '-f', 'wav', str(dest)]
            try:
                proc = await asyncio.create_subprocess_exec(*cmd, stdin=asyncio.subprocess.PIPE,
                        stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL)
            except OSError:
                raise web.HTTPServiceUnavailable(text='audio converter unavailable') from None
            try:
                await asyncio.wait_for(proc.communicate(audio), 12)
            except (asyncio.CancelledError, asyncio.TimeoutError) as exc:
                with suppress(ProcessLookupError):
                    proc.kill()
                await proc.wait()
                if isinstance(exc, asyncio.CancelledError):
                    raise
                raise web.HTTPUnprocessableEntity(text='audio conversion timeout') from None
            if proc.returncode or not dest.is_file():
                raise web.HTTPUnprocessableEntity(text='invalid audio')
            size = dest.stat().st_size
            if size > self.cfg.max_file_bytes:
                raise web.HTTPRequestEntityTooLarge(max_size=self.cfg.max_file_bytes, actual_size=size)
            return dest.read_bytes()

    async def handle(self, request):
        if not self.cfg.cpu_url:
            return error(404, 'STT disabled')
        if not self.app._started:
            return error(503, 'STT not ready')
        if self.requests >= self.cfg.max_requests:
            return error(429, 'STT busy')
        self.requests += 1
        try:
            fields, audio = await self._parse(request)
            model = fields.pop('model', TURBO if request.path == LEGACY else '')
            if model not in (TURBO, SMALL):
                return error(400, 'unknown or missing STT model')
            if fields.get('response_format', 'json') not in FORMATS:
                return error(400, 'unsupported response_format')
            audio = await self._normalize_audio(audio)
            if model == TURBO:
                out = await self._gpu_route(fields, audio)
                if out.response is not None:
                    out.response.headers['X-Pool-STT-Backend'] = \
                        (out.leg or TURBO) if out.backend == 'gpu' else SMALL
                    return out.response
                self.counts['fallback', out.reason] += 1
                if out.cpu_tried:
                    # a perna do hedge ja' tentou o CPU e o backend falhou
                    return error(503, 'CPU STT unavailable')
            if self.cpu_busy:
                self.counts['cpu', 'busy'] += 1
                return error(429, 'CPU STT busy')
            self.cpu_busy = True
            try:
                response = await post_form(self.app, self.cfg.cpu_url, fields, audio,
                                           self.cfg.cpu_timeout_s)
            finally:
                self.cpu_busy = False
            if response is None:
                self.counts['cpu', 'upstream'] += 1
                return error(503, 'CPU STT unavailable')
            self.counts['cpu', str(response.status)] += 1
            response.headers['X-Pool-STT-Backend'] = 'whisper-small'
            return response
        finally:
            self.requests -= 1
