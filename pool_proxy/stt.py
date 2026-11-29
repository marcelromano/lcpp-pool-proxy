"""Multipart STT product, isolated from LLM placement, KV and queues."""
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


class Outcome(NamedTuple):
    """Desfecho da rota do `stt/whisper-turbo` (t2447: a CPU pode ter corrido em paralelo).

    `backend` diz de QUEM veio a resposta (`gpu`/`cpu`); `cpu_tried` diz que a perna da CPU
    ja' foi tentada, para o `handle()` nao repetir o mesmo pedido no caminho classico.
    """

    response: web.Response | None
    reason: str | None = None
    backend: str | None = None
    cpu_tried: bool = False


def error(status, message):
    return web.json_response({"error": {"message": message}}, status=status,
                             headers={"Retry-After": "5"} if status == 429 else None)


class Stt:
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
        self.lock = asyncio.Lock()  # start/stop only; the fence may stop in-flight inference
        self.gpu_busy = False
        self.cpu_busy = False
        self.requests = 0
        self.warm = False
        self.need_stop = self.profile.enabled  # reconcile a unit left behind by a crash
        self.epoch = 0
        self.ttl = None
        self.retry_at = 0
        self.counts = Counter()
        self.hedge_last = None  # ultimo desfecho do hedge (t2447), para o `/stats`
        # t2460/F-163: custo acumulado da perna de CPU DESCARTADA (o hedge que a GPU
        # venceu) e os fins de hedge da ultima hora (janela deslizante). Antes o custo
        # do hedge por hora so' saia de somar o journal `hedge_last.cpu_s`.
        self.discarded_cpu_s = 0.0
        self.hedge_ends: deque[float] = deque()
        #: t2471/F-198: total de hedges desde o primeiro retrato (sobrevive ao restart no
        #: `counters.json`); `hedge_ends` continua sendo a janela movel de 1 h.
        self.hedges_total = 0
        self.actuator = None
        if self.profile.enabled:
            self.actuator = EngineActuator(replace(
                app.cfg.settings.units.actuator, action_timeout_s=5,
                engines={TURBO: ActuatorEngineCfg(host=self.profile.host, unit=self.profile.service)}))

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
                 '# TYPE pool_stt_total counter']
        for (backend, result), value in sorted(self.counts.items()):
            lines.append(f'pool_stt_total{{backend="{backend}",result="{result}"}} {value}')
        return '\n'.join(lines) + '\n'

    @property
    def wait_s(self):
        """Orcamento de espera pela GPU antes do fallback (t2441; 0 = sem espera)."""
        return max(0.0, float(self.profile.wait_s))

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
        """
        base = self.wait_s
        if base <= 0:
            return 0.0
        if reason == 'window':
            especifico = self._motivo_budget(getattr(self.profile, 'wait_window_s', None))
        elif reason == 'busy':
            especifico = self._motivo_budget(getattr(self.profile, 'wait_busy_s', None))
        else:
            especifico = None
        return base if especifico is None else especifico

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
        """O hedge em vigor: sidecar ligado, hedge ligado e com orcamento de espera."""
        return bool(self.profile.enabled) and self.hedge and self.wait_s > 0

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
        """Estado do produto STT para o `/stats` (t2446/F-147).

        Uma leitura so responde o que hoje exige abrir o `/metrics` e a config: o bloco
        `on_demand` em vigor (`url`/`unit`/`wait_s`/`ready_s`/`idle_s`/`setups`), se o sidecar
        CUDA esta quente, os contadores por backend/desfecho e o motivo que o **proximo**
        pedido ouviria agora (`gpu_refusal`; `None` = a GPU aceitaria). Nada de conteudo de
        audio nem de caminho de arquivo: so' estado.
        """
        p = self.profile
        try:
            refused = self._refusal()
        except Exception:          # noqa: BLE001 - o /stats nunca pode derrubar o pool
            refused = None
        counters: dict[str, dict[str, int]] = {}
        for (backend, result), value in sorted(self.counts.items()):
            counters.setdefault(str(backend), {})[str(result)] = int(value)
        return {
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
                'idle_policy': self.idle_policy,
                'idle_max_s': self.idle_max_s,
                'inference_s': float(p.inference_s),
            },
            'warm': bool(self.warm),
            'requests': int(self.requests),
            'gpu_busy': bool(self.gpu_busy),
            'cpu_busy': bool(self.cpu_busy),
            'need_stop': bool(self.need_stop),
            'gpu_refusal': refused,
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

    async def _stop_locked(self):
        self.epoch += 1
        self.warm = False
        if not self.need_stop:
            return True
        ok = await self.actuator.run("stop", TURBO)
        self.need_stop = not ok
        self.counts['gpu', 'stop_ok' if ok else 'stop_failed'] += 1
        if not ok:
            log.error("STT CUDA stop could not be confirmed")
        return ok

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
        # t2471/D-02: politica do sidecar quente. `idle` = t2441 (derriba depois de `idle_s`
        # sem pedido). `window` = mantem quente ate' a janela `gpu-run` pedir a unidade — o que
        # precisa da VRAM e' a janela, nao a ociosidade — com `idle_max_s` como teto absoluto
        # de seguranca e o `fence` (troca de setup/stop) derrubando na hora em ambas.
        policy = self.idle_policy
        passo = self.profile.idle_s
        if policy == 'window':
            passo = min(max(self.IDLE_POLL_S, 0.05), max(float(self.profile.idle_s), 0.05))
        inicio = self.app.clock.now()
        while True:
            await asyncio.sleep(passo)
            async with self.lock:
                if epoch != self.epoch or not self.warm:
                    return
                if self.gpu_busy:
                    inicio = self.app.clock.now()
                    continue
                if policy == 'window':
                    # so' a janela (ou o teto) justifica soltar a placa
                    if not (self._window_blocking()
                            or (self.app.clock.now() - inicio) >= self.idle_max_s):
                        continue
                await self._stop_locked()
                return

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

    def _refusal(self):
        s = self.app.scheduler
        if not self.actuator:
            return 'disabled'
        if not self.app._started or s is None or s.setup not in self.profile.setups or s.switching:
            return 'setup'
        w = s.gpu_windows
        if not w.enabled or w.fine_active or w.blocked((self.profile.unit,)):
            return 'window'
        b = s.boards.get(self.profile.companion)
        st = self.app.pool.states.get(self.profile.companion)
        if (not b or not st or not st.healthy or st.paused or st.operation_blocked
                or b.draining or b.switching):
            return 'unavailable'
        if b.inflight or st.inflight or st.queued or st.handoff_busy:
            return 'busy'
        if self.app.clock.now() < self.retry_at:
            return 'backoff'
        return None

    async def _gpu_wait(self, fields, audio):
        """GPU com espera curta pela placa antes de cair para a CPU (t2441).

        `on_demand.wait_s` (t2471/D-01: base 3 s; `wait_window_s`/`wait_busy_s` por motivo)
        e' o orcamento de espera, contado a partir da PRIMEIRA recusa; 0 desliga
        (comportamento da t2437). So' se espera
        por recusa transitoria de ocupacao (`WAITABLE`): o `ggml-small` da CPU custa
        ~5x de WER e 20-40x de latencia (t2432), entao esperar a janela fina fechar ou
        o turno do 27B terminar e' melhor que responder errado. A janela pode durar
        mais que o orcamento — e' o preco declarado: no maximo `wait_s` de espera e o
        fallback de sempre, nunca um 503.
        """
        budget = self.wait_s
        clock = self.app.clock
        started = clock.now()
        if budget <= 0:
            response, why = await self._gpu(fields, audio)
            if response is None:
                self.counts['refusal', why or 'unknown'] += 1
                self._log_fallback([why], 0.0)
            return response, why
        response, why = await self._gpu(fields, audio)
        if response is None:
            # t2471/D-01: distribuicao das recusas por MOTIVO (uma por pedido) — o dado que
            # a F-146 pedia para decidir o orcamento por motivo; o `wait_timeout` separa
            # quem esgotou o prazo.
            self.counts['refusal', why or 'unknown'] += 1
        waited = False
        seen = [why] if response is None else []
        # t2471/D-01: o orcamento e' do MOTIVO vigente (`window` 3 s x `busy` 10 s). Cada
        # motivo novo so' pode ALONGAR o prazo (nunca encurtar) e um motivo com orcamento 0
        # cai na hora.
        deadline = self._deadline_for(started, why, started)
        while response is None and why in WAITABLE:
            deadline = self._deadline_for(started, why, deadline)
            left = deadline - clock.now()
            if left <= 0:
                break
            pause = self.WAIT_POLL_S
            if why == 'window':
                # A ETA (`max_s - age_s`) e' um TETO, nao a duracao esperada: ela so'
                # encurta a soneca quando ja' e' menor que o passo de poll (acordar
                # quando o ticket declara sair). Ela nunca alonga a espera — foi o
                # erro medido no primeiro braco: com `max_s=600` a soneca virava os
                # 10 s inteiros mesmo com a janela fechando em 4 s.
                eta = self._window_eta()
                if eta is not None and eta < pause:
                    pause = max(eta, self.WAIT_MIN_POLL_S)
            pause = min(pause, left)
            await clock.sleep(pause)
            waited = True
            response, why = await self._gpu(fields, audio)
            if response is None:
                seen.append(why)
            else:
                self.counts['wait', 'gpu'] += 1
        if response is None:
            # t2471/D-01: qual motivo esgotou o orcamento (o dado que a F-146 pedia para
            # decidir `wait_s` por motivo, agora separado no `/metrics`). Motivo com
            # orcamento 0 nao "esgotou" nada: ele nunca espera.
            if self.budget_for(why) > 0:
                self.counts['wait_timeout', why or 'unknown'] += 1
            if waited:
                self.counts['wait', 'cpu'] += 1
        if response is None:
            self._log_fallback(seen, clock.now() - started)
        return response, why

    def _deadline_for(self, started, why, deadline):
        """Instante limite da espera para o motivo `why` (t2471/D-01).

        Regra: o orcamento do motivo so' ALONGA o prazo ja' acumulado (um `busy` no meio de
        uma janela vale os 10 s dele) e o motivo com orcamento 0 devolve `started` — ou
        seja, "nao espere por ESTE motivo" (fallback imediato).
        """
        budget = self.budget_for(why)
        if budget <= 0:
            return started
        return max(deadline, started + budget)

    def _log_fallback(self, seen, waited_s):
        """Operacional: nota de voz entregue pelo CPU (WER ~5x) e por que.

        A SEQUENCIA de motivos importa (`window` fechando -> `busy` do 27B em voo),
        por isso vai deduplicada e em ordem.
        """
        log.info("STT: GPU indisponivel (%s)%s; respondendo pelo CPU",
                 ','.join(dict.fromkeys(seen)) or '-',
                 f" depois de esperar {waited_s:.1f}s" if waited_s >= 1 else '')

    def _window_eta(self):
        """ETA (s) do bloqueio da nossa unidade, ou None se nao ha estimativa."""
        try:
            eta = self.app.scheduler.gpu_windows.remaining_s((self.profile.unit,))
        except (AttributeError, TypeError, ValueError):
            return None
        return eta if isinstance(eta, (int, float)) and eta >= 0 else None

    # -- t2447: hedge (CPU em paralelo com a espera pela GPU) -----------------

    def _hedge_worth_it(self):
        """Vale disparar a CPU JA'? So' na recusa transitoria, com orcamento e CPU livre.

        Recusa operacional (`setup`/`disabled`/...) nao volta sozinha: ali o caminho e' a
        CPU direto, como na t2441. CPU ocupada (outro pedido em voo) impede a perna dupla —
        nesse caso vale o caminho da t2441 (espera e, se nao voltar, o 429 de sempre).

        t2471/D-01: devolve o MOTIVO quando vale (ou `None`). Um motivo com orcamento 0
        (`wait_busy_s: 0`) nao hedgeia: nao ha prazo para o CPU correr em paralelo.
        """
        if not self.hedged or self.cpu_busy:
            return None
        why = self._refusal()
        if why not in WAITABLE or self.budget_for(why) <= 0:
            return None
        return why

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
        motivo = self._hedge_worth_it()
        if not motivo:
            response, why = await self._gpu_wait(fields, audio)
            return Outcome(response, why, 'gpu' if response is not None else None)
        if not self._hedge_eta_fits():
            # A janela declara fechar FORA do teto: nao ha o que hedgear — CPU direto,
            # pelo caminho classico do `handle()` (mesma resposta, um request so').
            self.counts['hedge', 'eta_skip'] += 1
            why = self._refusal() or 'window'
            self.counts['refusal', why] += 1
            self._hedge_note('eta_skip', why, {}, 0.0)
            log.info("STT: hedge pulado (ETA da fila acima de %.1fs); respondendo pelo CPU",
                     self.hedge_gpu_eta_s)
            return Outcome(None, why)
        return await self._hedge(fields, audio, motivo)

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

    async def _hedge(self, fields, audio, motivo=None):
        """Transcreve na CPU **ja'** e espera a GPU em paralelo ate' `wait_s` (t2447).

        Regra do dono: se a GPU liberar dentro do orcamento, a resposta entregue e' a DA GPU
        — mesmo que a CPU ja' tenha terminado, porque o `ggml-small` erra ~5x mais (t2432).
        Se nao liberar, a resposta da CPU e' entregue **assim que ela termina**: o prazo e'
        teto da espera pela GPU, nunca um atraso artificial na entrega do CPU.

        t2471/D-01: o prazo inicial e' o orcamento do MOTIVO que recusou (`motivo`); a troca
        de motivo dentro do laco reusa `_deadline_for` (so' alonga, nunca encurta).

        A perna da CPU ocupa o slot (`cpu_busy`) e pode ser cancelada: o backend `:8098`
        termina a transcricao descartada por conta dele (custo declarado, medido na t2447).
        """
        clock = self.app.clock
        started = clock.now()
        deadline = self._deadline_for(started, motivo, started)
        if motivo:
            # t2471/D-01: a recusa que abriu o hedge (uma por pedido)
            self.counts['refusal', motivo] += 1
        info = {'cpu_s': None}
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
            return await self._request(self.cfg.cpu_url, fields, audio, self.cfg.cpu_timeout_s)
        finally:
            info['cpu_s'] = max(0.0, self.app.clock.now() - t0)

    async def _hedge_loop(self, cpu, fields, audio, info, started, deadline):
        clock = self.app.clock
        seen: list[str] = []
        while True:
            response, why = await self._gpu(fields, audio)
            if response is not None:
                return self._hedge_win_gpu(response, cpu, info, started)
            seen.append(why or 'unknown')
            if why not in WAITABLE:
                # A placa nao volta sozinha: a CPU ja' esta' em curso, entrega ela.
                return await self._hedge_win_cpu(cpu, info, why, seen, started)
            deadline = self._deadline_for(started, why, deadline)
            left = deadline - clock.now()
            if left <= 0:
                if self.budget_for(why) > 0:
                    self.counts['wait_timeout', why or 'unknown'] += 1
                return await self._hedge_win_cpu(cpu, info, why, seen, started)
            if cpu.done() and not self._hedge_eta_fits():
                # CPU pronta e a janela declara fechar FORA do teto: nao seguramos o
                # usuario ate' o prazo (o custo do caso "GPU libera perto do fim").
                return await self._hedge_win_cpu(cpu, info, why, seen, started)
            pause = min(self.WAIT_POLL_S, left)
            if why == 'window':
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

    def _hedge_win_gpu(self, response, cpu, info, started):
        """A GPU liberou dentro do prazo: ela ganha, mesmo com a CPU ja' pronta."""
        self.counts['hedge', 'gpu'] += 1
        waited = self.app.clock.now() - started
        self._hedge_note('gpu', None, info, waited)
        discarded = '' if not cpu.done() else f" (CPU ja' pronta em {info['cpu_s']:.1f}s)"
        log.info("STT: GPU liberou em %.1fs dentro do hedge; entregando a GPU%s", waited, discarded)
        return Outcome(response, None, 'gpu', cpu_tried=True)

    async def _hedge_win_cpu(self, cpu, info, why, seen, started):
        """Entrega a resposta da CPU: espera so' o que falta dela, nunca o prazo inteiro."""
        if not cpu.done():
            elapsed = self.app.clock.now() - started
            log.info("STT: GPU indisponivel (%s) apos %.1fs de hedge; aguardando a CPU ja' "
                     "em curso", ','.join(dict.fromkeys(seen)) or '-', elapsed)
        try:
            response = await cpu
        except Exception as exc:       # noqa: BLE001 - a perna da CPU nao pode virar 500
            log.warning("STT: perna de CPU do hedge falhou (%s)", type(exc).__name__)
            response = None
        waited = self.app.clock.now() - started
        if response is None:
            self.counts['cpu', 'upstream'] += 1
            info['used'] = False
            log.info("STT: GPU indisponivel (%s) em %.1fs e a perna de CPU do hedge falhou",
                     ','.join(dict.fromkeys(seen)) or '-', waited)
            return Outcome(None, why, None, cpu_tried=True)
        info['used'] = True
        self.counts['hedge', 'cpu'] += 1
        self.counts['fallback', why] += 1   # a nota foi respondida pelo CPU por recusa da GPU
        self.counts['cpu', str(response.status)] += 1
        response.headers['X-Pool-STT-Backend'] = SMALL
        self._hedge_note('cpu', why, info, waited)
        log.info("STT: GPU indisponivel (%s) em %.1fs; respondendo pelo CPU (hedge, %.1fs)",
                 ','.join(dict.fromkeys(seen)) or '-', waited, info['cpu_s'] or 0.0)
        return Outcome(response, why, 'cpu', cpu_tried=True)

    async def _request(self, url, fields, audio, seconds):
        form = aiohttp.FormData()
        for key, value in fields.items():
            form.add_field(key, value)
        # Do not send client filenames or credentials to the backend.
        form.add_field('file', audio, filename='audio', content_type='application/octet-stream')
        try:
            async with self.app.session.post(url.rstrip('/') + LEGACY, data=form,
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

    async def _gpu(self, fields, audio):
        why = self._refusal()
        if why or self.gpu_busy:
            return None, why or 'busy'
        self.gpu_busy = True
        epoch = None
        touched = False
        try:
            async with self.lock:
                await self.app.scheduler.gpu_windows.refresh(force=True)
                why = self._refusal()
                if why:
                    return None, why
                if not self.warm:
                    if not await self._stop_locked():
                        return None, 'stop_failed'
                    if (why := self._refusal()):
                        return None, why
                    self.need_stop = True  # even if SSH fails after dispatch
                    epoch = self.epoch
                    touched = True
                    if not await self.actuator.run('start', TURBO):
                        return None, 'start_failed'
                else:
                    epoch = self.epoch
            if not self.warm and not await self._ready(epoch):
                return None, 'not_ready'
            if epoch != self.epoch or (why := self._refusal()):
                return None, why or 'fenced'
            self.warm = True
            touched = True
            r = await self._request(self.profile.url, fields, audio, self.profile.inference_s)
            if r is None:
                return None, 'upstream'
            self.counts['gpu', str(r.status)] += 1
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
                        'whisper-turbo' if out.backend == 'gpu' else SMALL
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
                response = await self._request(self.cfg.cpu_url, fields, audio, self.cfg.cpu_timeout_s)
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
