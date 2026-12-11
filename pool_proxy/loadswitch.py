"""Troca de setup dirigida por CARGA — `S-MIX` -> `S-AG` e volta (F-416/t2578).

O `units.on_demand` (`ondemand.py`) troca o setup quando chega um pedido de um produto que o
setup ativo **nao tem** (`flashnext` -> `S-FN`, `inkling` -> `S-INK`). Aqui o problema e' o
oposto e nao tem pedido nenhum para "chegar": o produto ja' esta' servido e o que falta e'
**capacidade**. O 27B enche a fila, os dois slots da 3090 ficam ocupados, o KV dos vizinhos
comeca a ser despejado — enquanto o 35B do par AMD esta' ocioso. Nesse estado o parque gasta
duas placas para servir um modelo so'; a ideia do dono (01/12, F-416) e' alternar para o
`S-AG` (27B na 3090 **+** 27B na RX solo) enquanto a sobrecarga durar e voltar ao `S-MIX`
quando o 27B acalmar ou quando o 35B voltar a ter demanda.

Este modulo e' a **politica**: mede, decide e registra. Quem executa a troca e' o
`GlobalScheduler.switch_setup` (dreno -> save do KV -> para a engine -> sobe a outra ->
restore), exatamente como no `/pool/setup` e no `on_demand`; aqui nao ha' caminho paralelo.

O que a F-416 pediu, e onde esta' cada peca:

===================  ==========================================================
janela de fila/despejos  `sample()`/`_window()`: `queue_depth`, `queue_wait_s`,
                     `busy_ratio` (ocupacao media dos slots do produto) e
                     `evictions` (despejos LRU do KV do produto na janela).
histerese            `confirm_s` (condicao continua), `min_samples` (janela
                     recem-aberta nao decide), `min_dwell_s`/`return_calm_s`/
                     `return_queue_idle_s` (a volta).
cooldown             `cooldown_s` entre duas trocas deste bloco, nas duas
                     direcoes, contado do FIM da anterior.
35B ocioso           `lost_products()` + `_lost_ready()`: nenhum turno em voo,
                     nenhum pedido na fila e sem uso ha' `lost_idle_s`.
drenagem             a troca e' a do `switch_setup` (`units.drain_timeout_s`);
                     aqui se recusa decidir com troca em curso.
janela gpu-run       `_window_blocks()`: placa cercada no setup de destino.
piso do 35B          `_floor_ok()`: `floor_ctx`/`floor_np` recusam setup que
                     deixa o produto perdido abaixo do piso autorizado.
fila do outro modelo `_foreign()`: pedido na fila/em voo de produto que o
                     setup de destino nao serve **adia** a troca (nunca
                     derrubar quem esta' sendo servido).
metrica e log        `obs/metrics.py` (`pool_load_switch_*`) e `log.info`.
shadow               `mode: shadow` (default) decide, registra e NAO troca.
===================  ==========================================================

Dois detalhes de desenho que valem registro:

1. **Por que nao reusar o `on_demand`.** O `OnDemandSetup` exige que o produto exista num
   setup e NAO no outro (`members()` = diferenca simetrica), porque o gatilho dele e'
   disponibilidade. No S-MIX/S-AG o 27B existe nos dois — o que muda e' a quantidade de
   placas. Encaixar isso no `on_demand` faria um perfil "sem membros" que nunca decide.
2. **A demanda do produto perdido.** Em `S-AG` o 35B nao tem placa: o pedido dele leva
   `503 + Retry-After` (`X-Pool-Reason: setup_unavailable`) na admissao e **nao entra na
   fila** — logo "pedido de 35B na fila" nao existe para servir de gatilho. O gancho e'
   `note_demand()`, chamado nesse 503: `return_demand_hits` recusas dentro da janela com a
   primeira mais velha que `return_demand_s` pedem a volta. E' a mesma logica do perfil
   `hold: false` do Inkling (t2317/t2487), adaptada a um produto que nao pode ficar na fila.
"""
from __future__ import annotations

import logging
import time
from collections import deque
from typing import Any, Callable

from .config import LoadSwitchCfg


def _modal(hist: dict) -> str:
    """Motivo mais frequente do histograma (empate: maior contagem, depois o nome)."""
    if not hist:
        return ""
    return min(hist.items(), key=lambda kv: (-int(kv[1]), str(kv[0])))[0]

log = logging.getLogger("pool_proxy.loadswitch")

#: Teto de amostras guardadas (o `window_s`/`sample_s` da config manda; isto e' a rede de
#: seguranca contra uma config absurda, ex.: janela de 1 h com amostra de 1 s).
MAX_SAMPLES = 4096


class LoadSwitch:
    """Politica da troca de setup por carga (opt-in `units.load_switch`)."""

    def __init__(self, cfg: LoadSwitchCfg, scheduler: Any,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.cfg = cfg
        self.scheduler = scheduler
        self.clock = clock
        #: Amostras da janela (mais antiga primeiro). Cada uma e' o dict de `_measure()`.
        self._samples: deque[dict[str, Any]] = deque(maxlen=MAX_SAMPLES)
        #: setup observado no ultimo ciclo (deteccao de troca feita por fora: `/pool/setup`).
        self._mode_seen: str | None = None
        self._in_setup_since = 0.0
        #: Desde quando a condicao de sobrecarga vale ininterrupta / esta' falsa.
        self._over_since: float | None = None
        self._calm_since: float | None = None
        #: Ultimo uso de cada produto que o setup de destino PERDE (o 35B). `note_use`.
        self._lost_use: dict[str, float] = {}
        #: Recusas (`503 setup_unavailable`) por produto perdido, dentro da janela.
        self._demand: dict[str, deque[float]] = {}
        #: Fim da ultima troca automatica DESTE bloco (cooldown nas duas direcoes).
        self._last_switch_at: float | None = None
        self._switches = 0
        self._shadow_hits = 0
        self._fails = 0
        #: t2638: prova de vida para o alerta "shadow vivo e cego". `ticks` conta ciclos
        #: AVALIADOS (uma amostra nova na janela); as decisoes em shadow continuam em
        #: `_shadow_hits` — 0 decisao e' sinal de calibragem, nao de cegueira.
        self.ticks = 0
        self.last_tick_at = 0.0
        self.last_error = ""
        #: Ultima decisao tomada (lida pelo `/stats` e pelo log): setup, motivo, instante e
        #: desfecho (`pending`/`ok`/`failed`/`shadow`).
        self._last_decision: dict[str, Any] | None = None
        #: Por que o ultimo ciclo NAO decidiu (o que falta para a troca acontecer). E' o
        #: numero que se olha no shadow para calibrar os limiares.
        self._blocked_by = ""
        #: t2824: histograma por CICLO bloqueado (`blocked_by` do ultimo ciclo vira contagem).
        #: E' o "por que nunca decidiu" que a revisao da t2823 precisou reconstruir do journal.
        self._blocked_counts: dict[str, int] = {}

    # ---- consulta --------------------------------------------------------
    @property
    def enabled(self) -> bool:
        return bool(self.cfg.enabled and self.cfg.product and self.cfg.setup)

    @property
    def shadow(self) -> bool:
        """`True` = so' decide e registra (default); `False` = `mode: active`."""
        return str(self.cfg.mode or "shadow") != "active"

    @property
    def back(self) -> str:
        """Setup de volta (vazio na config = `units.default_mode`)."""
        return self.cfg.back_setup or self.scheduler.units_cfg.default_mode

    def serves(self, setup: str | None, product: str | None) -> bool:
        """O setup tem placa para o produto? (le o MESMO YAML que o `switch_setup`)."""
        if not setup or not product:
            return False
        mode = self.scheduler.units_cfg.modes.get(setup)
        return bool(mode) and any(p.product == product for p in mode.placements)

    def lost_products(self) -> set[str]:
        """Produtos que o setup de sobrecarga PERDE em relacao ao de volta (ex.: o 35B)."""
        if not self.enabled:
            return set()
        novo = self.scheduler.units_cfg.modes.get(self.cfg.setup)
        velho = self.scheduler.units_cfg.modes.get(self.back)
        return ({p.product for p in (velho.placements if velho else ())}
                - {p.product for p in (novo.placements if novo else ())})

    # ---- medicao ---------------------------------------------------------
    def _boards(self, product: str | None = None, setup: str | None = None) -> list:
        out = []
        for b in self.scheduler.boards.values():
            if setup is not None and b.setup != setup:
                continue
            if product is not None and b.product != product:
                continue
            out.append(b)
        return out

    def _measure(self, now: float) -> dict[str, Any]:
        """Uma amostra do estado AGORA: fila e slots do produto + despejos acumulados."""
        sch = self.scheduler
        boards = self._boards(self.cfg.product, sch.setup)
        total = sum(int(getattr(b, "slots_total", 0) or 0) for b in boards)
        busy = sum(min(int(getattr(b, "inflight", 0) or 0),
                       int(getattr(b, "slots_total", 0) or 0)) for b in boards)
        # Despejos LRU do KV do produto: contador MONOTONO por placa (`BoardState`), para a
        # janela medir o delta sem guardar cada evento.
        evict = sum(int(getattr(b, "evicted_lru", 0) or 0) for b in boards)
        fila = [q for q in sch.queue
                if not q.dispatched and not q.cancelled and q.product == self.cfg.product]
        idade = max((now - float(q.enqueued_at) for q in fila), default=0.0)
        return {
            "at": float(now),
            "boards": len(boards),
            "slots_total": total,
            "slots_busy": busy,
            "busy_ratio": (busy / total) if total else 0.0,
            "queue_depth": len(fila),
            "queue_wait_s": max(0.0, idade),
            "evictions": evict,
        }

    def sample(self, now: float | None = None) -> dict[str, Any]:
        """Amostra o estado (no maximo a cada `sample_s`) e publica as gauges.

        Devolve a amostra mais recente — inclusive a que acabou de entrar na janela. E'
        idempotente por `sample_s`: o ciclo do scheduler e' 0,25 s e a janela e' medida em
        segundos, entao amostrar a cada ciclo encheria a fila de pontos correlacionados.
        """
        now = self.clock() if now is None else float(now)
        if self._samples and now - float(self._samples[-1]["at"]) < float(self.cfg.sample_s):
            return self._samples[-1]
        amostra = self._measure(now)
        self._samples.append(amostra)
        # t2638: avaliacao do ciclo (prova de vida; ver `scheduler/shadowobs.py`).
        self.ticks += 1
        self.last_tick_at = float(now)
        self._prune(now)
        self._publish(now)
        return amostra

    def _prune(self, now: float) -> None:
        horizon = now - float(self.cfg.window_s)
        while len(self._samples) > 1 and float(self._samples[0]["at"]) < horizon:
            self._samples.popleft()

    def _window(self, now: float) -> dict[str, Any]:
        """Agregados da janela: ocupacao media, pior fila e despejos do periodo."""
        self._prune(now)
        amostras = list(self._samples)
        if not amostras:
            return {"samples": 0, "busy_ratio": 0.0, "queue_depth": 0, "queue_wait_s": 0.0,
                    "evictions": 0, "evictions_total": 0}
        base = int(amostras[0]["evictions"])
        ultima = int(amostras[-1]["evictions"])
        return {
            "samples": len(amostras),
            "busy_ratio": sum(float(a["busy_ratio"]) for a in amostras) / len(amostras),
            "queue_depth": max(int(a["queue_depth"]) for a in amostras),
            "queue_wait_s": max(float(a["queue_wait_s"]) for a in amostras),
            # Contador monotono: a janela ve' o que aconteceu entre a amostra mais antiga e
            # a mais nova (um despejo entre duas amostras nunca se perde).
            "evictions": max(0, ultima - base),
            "evictions_total": ultima,
        }

    def _readout(self, now: float) -> dict[str, Any]:
        """Sinais crus + agregados da janela (sem amostrar: le o que ja' esta' guardado)."""
        atual = self._samples[-1] if self._samples else self._measure(now)
        janela = self._window(now)
        return {
            "samples": janela["samples"],
            "window_s": float(self.cfg.window_s),
            "busy_ratio": round(janela["busy_ratio"], 4),
            "busy_ratio_now": round(float(atual["busy_ratio"]), 4),
            "queue_depth": int(janela["queue_depth"]),
            "queue_depth_now": int(atual["queue_depth"]),
            "queue_wait_s": round(janela["queue_wait_s"], 1),
            "evictions": int(janela["evictions"]),
            "slots_total": int(atual["slots_total"]),
            "boards": int(atual["boards"]),
        }

    def signals(self, now: float | None = None) -> dict[str, Any]:
        """Leitura crua + agregada, para `/stats` e `/metrics` (sem decidir nada)."""
        now = self.clock() if now is None else float(now)
        self.sample(now)
        return self._readout(now)

    def _overloaded(self, now: float | None = None) -> bool:
        """A janela esta' em sobrecarga? (qualquer um dos tres gatilhos)"""
        janela = self._window(self.clock() if now is None else float(now))
        if janela["samples"] < int(self.cfg.min_samples):
            return False
        if (int(janela["queue_depth"]) >= int(self.cfg.queue_depth)
                and float(janela["queue_wait_s"]) >= float(self.cfg.queue_wait_s)):
            return True
        if float(janela["busy_ratio"]) >= float(self.cfg.busy_ratio):
            return True
        return int(janela["evictions"]) >= int(self.cfg.evictions)

    # ---- o lado que perde -----------------------------------------------
    def _lost_ready(self, now: float) -> str:
        """O produto perdido esta' ocioso o bastante? Devolve o motivo do bloqueio ou "".

        Tres condicoes, na ordem em que o operador as le no `/stats`: nada em voo nas placas
        que saem, nada na fila, e nenhum uso recente (`lost_idle_s`). A primeira e' a que
        protege um turno em andamento; a ultima e' a que impede derrubar a sessao de quem
        acabou de usar o 35B.
        """
        for produto in sorted(self.lost_products()):
            em_voo = sum(int(getattr(b, "inflight", 0) or 0)
                         for b in self._boards(produto, self.scheduler.setup))
            if em_voo:
                return f"lost_inflight:{produto}"
            if any(not q.dispatched and not q.cancelled and q.product == produto
                   for q in self.scheduler.queue):
                return f"lost_queue:{produto}"
            idade = now - float(self._lost_use.get(produto, 0.0))
            if idade < float(self.cfg.lost_idle_s):
                return f"lost_in_use:{produto}"
        return ""

    def _foreign(self) -> str:
        """Pedido/ turno de produto que o setup de destino NAO serve (nao cortar quem roda).

        Produto que o setup de destino PERDE (o 35B) e' coberto pelo `_lost_ready`, que
        da' o motivo especifico (`lost_inflight`/`lost_queue`/`lost_in_use`) — aqui so'
        entram os produtos de FORA do par (ex.: `flashnext` na fila esperando a troca do
        `on_demand`), que nao podem ser cortados por uma troca de carga.
        """
        alvo = self.cfg.setup
        servidos = {p.product for p in (self.scheduler.units_cfg.modes.get(alvo).placements
                                       if self.scheduler.units_cfg.modes.get(alvo) else ())}
        perdidos = self.lost_products()
        for q in self.scheduler.queue:
            if (not q.dispatched and not q.cancelled and q.product not in servidos
                    and q.product not in perdidos):
                return f"foreign_queue:{q.product}"
        for b in self.scheduler.boards.values():
            if (b.product not in servidos and b.product not in perdidos
                    and int(getattr(b, "inflight", 0) or 0) > 0):
                return f"foreign_inflight:{b.product}"
        return ""

    def _floor_ok(self, setup: str) -> str:
        """O setup respeita o piso (`floor_ctx`/`floor_np`) do produto perdido? `` = ok.

        Decisao do dono em 01/12: o piso do wrapper (np 2 / ctx 380k) vale SO no modo de
        sobrecarga; no S-MIX o 35B volta cheio. Aqui o piso e' checado nos DOIS setups do
        par — nenhuma troca pode deixar o produto perdido abaixo do autorizado em nenhuma
        das pontas. `0` em `floor_ctx`/`floor_np` desliga a checagem (default: o piso do
        35B ainda nao foi medido, F-417).
        """
        if not self.cfg.floor_ctx and not self.cfg.floor_np:
            return ""
        modo = self.scheduler.units_cfg.modes.get(setup)
        if modo is None:
            return f"floor_unknown_setup:{setup}"
        for produto in sorted(self.lost_products()):
            for place in modo.placements:
                if place.product != produto:
                    continue
                if self.cfg.floor_ctx and int(place.ctx) < int(self.cfg.floor_ctx):
                    return f"floor_ctx:{produto}:{place.backend}:{place.ctx}"
                if self.cfg.floor_np:
                    np = int(getattr(self.scheduler.backends_cfg.get(place.backend),
                                     "np", 0) or 0)
                    if np < int(self.cfg.floor_np):
                        return f"floor_np:{produto}:{place.backend}:{np}"
        return ""

    def _window_blocks(self, setup: str) -> bool:
        """Alguma placa do setup de destino esta' cercada por uma janela `gpu-run` ativa?"""
        gw = getattr(self.scheduler, "gpu_windows", None)
        if gw is None or not getattr(gw, "enabled", False) or not getattr(gw, "active", False):
            return False
        modo = self.scheduler.units_cfg.modes.get(setup)
        if modo is None:
            return True
        return any(gw.blocked(p.units) for p in modo.placements)

    # ---- uso / demanda / troca ------------------------------------------
    def note_use(self, product: str | None) -> None:
        """Marca uso de um produto que o setup de sobrecarga PERDE (o 35B)."""
        if not self.enabled or not product:
            return
        if product in self.lost_products():
            self._lost_use[product] = self.clock()

    def note_demand(self, product: str | None) -> bool:
        """Registra uma recusa por produto ausente do setup ativo (503 `setup_unavailable`).

        So' conta para um produto que o setup de sobrecarga PERDEU: e' a unica demanda que a
        volta resolve. Vale `window_s` (recusa velha nao pede troca).
        """
        if not self.enabled or not product or product not in self.lost_products():
            return False
        if self.scheduler.setup != self.cfg.setup:
            return False
        now = self.clock()
        hist = self._demand.setdefault(product, deque(maxlen=64))
        hist.append(now)
        horizon = now - float(self.cfg.window_s)
        while hist and hist[0] < horizon:
            hist.popleft()
        return True

    def note_switch(self, setup: str) -> None:
        """Registra o FIM de uma troca que envolve este par (manual ou automatica)."""
        if setup not in (self.cfg.setup, self.back):
            return
        now = self.clock()
        self._mode_seen = setup
        self._in_setup_since = now
        self._last_switch_at = now
        self._over_since = None
        self._calm_since = None
        self._demand.clear()
        # A troca e' atividade real nas placas que saem: a ociosidade do produto perdido
        # (`lost_idle_s`) conta daqui, nao do ultimo turno dele.
        for produto in self.lost_products():
            self._lost_use[produto] = now
        # A troca abre uma janela de medicao nova: amostras do setup anterior nao descrevem
        # o estado atual (a sobrecarga de antes da troca nao pode decidir a volta na hora).
        self._samples.clear()

    def note_success(self) -> None:
        self._fails = 0
        self.last_error = ""
        self._switches += 1
        if self._last_decision is not None:
            self._last_decision["outcome"] = "ok"

    def note_failure(self, reason: str = "") -> None:
        self._fails += 1
        self.last_error = f"{reason}: troca por carga falhou"
        if self._last_decision is not None:
            self._last_decision["outcome"] = "failed"
        log.warning("load_switch: troca automatica (%s) falhou (%dx): %s",
                    self.cfg.setup, self._fails, reason)

    def note_shadow(self, target: str, reason: str) -> None:
        """Decisao tomada em `mode: shadow`: registra e nao executa nada."""
        self._shadow_hits += 1
        if self._last_decision is not None:
            self._last_decision["outcome"] = "shadow"
        metrics = getattr(self.scheduler, "metrics", None)
        if metrics is not None and hasattr(metrics, "load_switch_decision"):
            metrics._safe(metrics.load_switch_decision, self.cfg.product, target, reason,
                          "shadow")
        log.info("load_switch(shadow): trocaria %s -> %s (%s); nada executado "
                 "(mode: shadow; %d decisoes registradas)",
                 self.scheduler.setup, target, reason, self._shadow_hits)

    def _refuse(self, motivo: str) -> None:
        if motivo != self._blocked_by:
            log.debug("load_switch: sem troca (%s)", motivo)
        self._blocked_by = motivo
        self._blocked_counts[motivo] = self._blocked_counts.get(motivo, 0) + 1
        return None

    def exposure(self) -> dict:
        """t2824: `ticks` x `decisions` x `blocked_by` modal para o alerta "sinal sem exposicao".

        `decisions` = decisoes que mudariam o setup (shadow registradas + trocas aplicadas);
        `ticks` = ciclos avaliados (prova de vida). Com 0 decisoes em 98,7 h de S-MIX o sinal
        estava morto por construcao (t2823 §4.2) e nada avisava.
        """
        return {
            "ticks": int(self.ticks),
            "decisions": int(self._shadow_hits) + int(self._switches),
            "blocked_by": {str(k): int(v) for k, v in sorted(self._blocked_counts.items())},
            "blocked_by_modal": _modal(self._blocked_counts),
        }

    # ---- decisao ---------------------------------------------------------
    def decide(self) -> tuple[str, str] | None:
        """(setup, motivo) para trocar AGORA, ou `None` (chamado no ciclo do scheduler)."""
        if not self.enabled or self.scheduler is None:
            return None
        now = self.clock()
        cur = self.scheduler.setup
        if cur != self._mode_seen:
            # Troca feita por fora deste bloco (`/pool/setup`, `on_demand`, failover): o
            # relogio e a janela comecam do zero; nao ha' o que herdar.
            self._mode_seen = cur
            self._in_setup_since = now
            self._samples.clear()
            self._over_since = None
            self._calm_since = None
            for produto in self.lost_products():
                self._lost_use[produto] = now
        self.sample(now)
        if self.scheduler.switching is not None:
            return self._refuse("switching")
        if cur == self.cfg.setup:
            decisao = self._decide_back(now)
        elif cur == self.back:
            decisao = self._decide_in(now)
        else:
            return self._refuse(f"setup_fora_do_par:{cur}")
        if decisao is not None:
            self._blocked_by = ""
            self._last_decision = {"setup": decisao[0], "reason": decisao[1],
                                   "at": float(now), "outcome": "pending",
                                   "shadow": self.shadow}
            log.info("load_switch: decisao %s -> %s (%s; %s)",
                     cur, decisao[0], decisao[1],
                     "shadow: nao executa" if self.shadow else "ativo")
            metrics = getattr(self.scheduler, "metrics", None)
            if metrics is not None and hasattr(metrics, "load_switch_decision"):
                metrics._safe(metrics.load_switch_decision, self.cfg.product, decisao[0],
                              decisao[1], "decided")
        return decisao

    def _decide_in(self, now: float) -> tuple[str, str] | None:
        """No setup de volta: vale a pena entrar no modo de sobrecarga?"""
        sch = self.scheduler
        # O relogio da sobrecarga e' do SINAL, nao da troca: ele anda mesmo enquanto um
        # guarda segura a decisao (senao, ao liberar o guarda, um estado velho de
        # `_over_since` faria a troca "confirmada" no primeiro ciclo — o oposto da histerese).
        if self._overloaded(now):
            if self._over_since is None:
                self._over_since = now
        else:
            self._over_since = None
        if bool(getattr(getattr(sch, "unit_router", None), "pinned", False)):
            return self._refuse("pinned")
        if self._last_switch_at is not None and \
                now - self._last_switch_at < float(self.cfg.cooldown_s):
            return self._refuse("cooldown")
        if self._window_blocks(self.cfg.setup):
            return self._refuse("gpu_window")
        motivo = self._foreign()
        if motivo:
            return self._refuse(motivo)
        motivo = self._lost_ready(now)
        if motivo:
            return self._refuse(motivo)
        motivo = self._floor_ok(self.cfg.setup) or self._floor_ok(self.back)
        if motivo:
            return self._refuse(motivo)
        if self._over_since is None:
            return self._refuse("sem_sobrecarga")
        if now - self._over_since < float(self.cfg.confirm_s):
            return self._refuse("confirmando")
        return self.cfg.setup, "load"

    def _decide_back(self, now: float) -> tuple[str, str] | None:
        """No modo de sobrecarga: voltar por demanda do produto perdido, por calma ou por teto."""
        sch = self.scheduler
        # Mesma regra do lado da ida: a janela de calma conta do SINAL (pode comecar antes de
        # `min_dwell_s`/`cooldown_s` vencerem), mas so' libera a volta quando os dois passaram.
        janela = self._window(now)
        if (int(janela["samples"]) >= int(self.cfg.min_samples)
                and not self._overloaded(now)):
            if self._calm_since is None:
                self._calm_since = now
        else:
            self._calm_since = None
        if bool(getattr(getattr(sch, "unit_router", None), "pinned", False)):
            return self._refuse("pinned")
        if now - self._in_setup_since < float(self.cfg.min_dwell_s):
            return self._refuse("min_dwell")
        if self._last_switch_at is not None and \
                now - self._last_switch_at < float(self.cfg.cooldown_s):
            return self._refuse("cooldown")
        if self._window_blocks(self.back):
            return self._refuse("gpu_window")
        # 1) demanda do produto perdido (503 repetido): o parque volta para servi-lo.
        for produto in sorted(self.lost_products()):
            hist = self._demand.get(produto)
            if not hist:
                continue
            horizon = now - float(self.cfg.window_s)
            while hist and hist[0] < horizon:
                hist.popleft()
            if len(hist) >= int(self.cfg.return_demand_hits) and \
                    now - float(hist[0]) >= float(self.cfg.return_demand_s):
                return self.back, "load-back-demand"
        # 2) teto de permanencia: o 35B nao fica fora do parque indefinidamente.
        if float(self.cfg.max_hold_s) > 0 and \
                now - self._in_setup_since >= float(self.cfg.max_hold_s):
            return self.back, "load-back-maxhold"
        # 3) o 27B acalmou: condicao falsa por `return_calm_s` e fila vazia por
        #    `return_queue_idle_s` (as duas medidas no MESMO produto que pediu a entrada).
        if self._calm_since is None:
            if int(janela["samples"]) < int(self.cfg.min_samples):
                return self._refuse("amostrando")   # janela recem-aberta nao e' "calmo"
            return self._refuse("ainda_sobrecarregado")
        if now - self._calm_since < float(self.cfg.return_calm_s):
            return self._refuse("acalmando")
        amostra = self._samples[-1] if self._samples else self._measure(now)
        if int(amostra["queue_depth"]) > 0 and \
                float(amostra["queue_wait_s"]) >= float(self.cfg.queue_wait_s):
            return self._refuse("fila_do_produto")
        # `return_queue_idle_s`: a fila precisa estar vazia ha' esse tanto — a amostra mais
        # antiga da janela que couber nesse prazo resume o periodo.
        prazo = max(1.0, min(float(self.cfg.return_queue_idle_s), float(self.cfg.window_s)))
        limite = now - prazo
        recentes = [a for a in self._samples if float(a["at"]) >= limite]
        if any(int(a["queue_depth"]) > 0 for a in recentes):
            return self._refuse("fila_recente")
        return self.back, "load-back-idle"

    def _prime_lost_use(self, now: float) -> None:
        """Garante um instante de referencia para `lost_idle_s` (parque recem-subido).

        Sem isto, um parque que nunca trocou de setup teria `_lost_use` vazio e a idade
        calculada contra 0,0 ("idle desde sempre") — o que e' aceitavel, mas deixa o
        `/stats` com um numero sem sentido. Aqui a referencia nasce na primeira leitura.
        """
        for produto in self.lost_products():
            self._lost_use.setdefault(produto, now)

    # ---- observabilidade -------------------------------------------------
    def _publish(self, now: float) -> None:
        metrics = getattr(self.scheduler, "metrics", None)
        if metrics is None or not hasattr(metrics, "set_load_switch"):
            return
        metrics._safe(metrics.set_load_switch, self.cfg.product, self.cfg.mode,
                      self.scheduler.setup == self.cfg.setup, self.shadow,
                      self._readout(now))

    def snapshot(self) -> dict[str, Any]:
        now = self.clock()
        if self.scheduler.setup == self.cfg.setup:
            self._prime_lost_use(now)
        sinais = self.signals(now)
        janela = self._window(now)
        self._prune_demand(now)
        return {
            "enabled": self.enabled,
            "mode": str(self.cfg.mode),
            "shadow": self.shadow,
            "product": self.cfg.product,
            "setup": self.cfg.setup,
            "back_setup": self.back,
            "in_overload": self.scheduler.setup == self.cfg.setup,
            "lost_products": sorted(self.lost_products()),
            "signals": sinais,
            "overloaded": self._overloaded(now),
            "overload_age_s": (None if self._over_since is None
                               else round(max(0.0, now - self._over_since), 1)),
            "calm_age_s": (None if self._calm_since is None
                           else round(max(0.0, now - self._calm_since), 1)),
            "in_setup_age_s": round(max(0.0, now - self._in_setup_since), 1),
            "cooldown_left_s": (0.0 if self._last_switch_at is None else
                                round(max(0.0, float(self.cfg.cooldown_s)
                                          - (now - self._last_switch_at)), 1)),
            "window": {k: janela[k] for k in ("samples", "busy_ratio", "queue_depth",
                                              "queue_wait_s", "evictions")},
            "limits": {
                "samples": int(self.cfg.min_samples),
                "busy_ratio": float(self.cfg.busy_ratio),
                "queue_depth": int(self.cfg.queue_depth),
                "queue_wait_s": float(self.cfg.queue_wait_s),
                "evictions": int(self.cfg.evictions),
                "confirm_s": float(self.cfg.confirm_s),
                "lost_idle_s": float(self.cfg.lost_idle_s),
                "cooldown_s": float(self.cfg.cooldown_s),
                "min_dwell_s": float(self.cfg.min_dwell_s),
                "return_calm_s": float(self.cfg.return_calm_s),
                "return_queue_idle_s": float(self.cfg.return_queue_idle_s),
                "return_demand_s": float(self.cfg.return_demand_s),
                "return_demand_hits": int(self.cfg.return_demand_hits),
                "max_hold_s": float(self.cfg.max_hold_s),
                "floor_ctx": int(self.cfg.floor_ctx),
                "floor_np": int(self.cfg.floor_np),
            },
            "lost_last_use_s": {p: round(max(0.0, now - t), 1)
                                for p, t in sorted(self._lost_use.items())},
            "demand": {p: {"hits": len(h),
                           "age_s": (round(max(0.0, now - float(h[0])), 1) if h else None)}
                       for p, h in sorted(self._demand.items())},
            "blocked_by": self._blocked_by,
            # t2824: histograma do motivo por ciclo (o modal e o "por que nunca decide").
            "blocked_by_counts": {k: int(v) for k, v in sorted(self._blocked_counts.items())},
            "decisions_since_boot": int(self._shadow_hits) + int(self._switches),
            "switches": self._switches,
            "shadow_decisions": self._shadow_hits,
            # t2638: quantos ciclos a politica avaliou e ha' quanto tempo (prova de vida do
            # shadow — sem ela, "0 decisoes" e "nao roda" eram a mesma leitura no `/stats`).
            "ticks": int(self.ticks),
            "last_tick_age_s": (None if self.last_tick_at <= 0
                                else round(max(0.0, now - self.last_tick_at), 1)),
            "fails": self._fails,
            "last_error": self.last_error,
            "last_decision": (None if self._last_decision is None else {
                **self._last_decision,
                "age_s": round(max(0.0, now - float(self._last_decision.get("at") or 0.0)), 1),
            }),
        }

    def _prune_demand(self, now: float) -> None:
        horizon = now - float(self.cfg.window_s)
        for hist in self._demand.values():
            while hist and hist[0] < horizon:
                hist.popleft()
