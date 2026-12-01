"""Troca automatica de setup por demanda — `S-MIX` <-> `S-FN`/`S-INK` (t2198/P1, t2317).

O `POST /pool/setup` da t2160 ja troca o parque inteiro sem perder sessao (drena ->
migra/estaciona no cofre v4 -> para a engine antiga -> sobe a nova -> readmite), mas quem
decide a hora e o operador. O que faltava para o Flash-Next era **chegar um pedido** ao
modelo `qwen3.8-flashnext` (produto `flashnext`, que so o setup `S-FN` tem) e o parque
seguir sozinho:

1. o pedido NAO leva 503: entra na fila global com prazo de `wait_s` (cobre a troca medida
   de ~300 s, t2191 §4). A fila fica exatamente como esta — nenhum turno de 27B/35B em voo
   e cancelado, e as sessoes do 35B vao para o cofre no dreno da troca;
2. a troca para `setup` e a mesma do `/pool/setup` (`GlobalScheduler.switch_setup`), com
   `pin=False` — automatica nao fixa setup como a manual;
3. a volta e por **ociosidade configurada** (`idle_s` sem uso do produto do setup novo) ou
   por demanda de um produto que o setup novo nao tem e o de volta tem (ex.: um turno de
   35B chegando em `S-FN`); a volta e o `restore` que devolve o KV do 35B do cofre.

Este modulo e a **politica**; quem executa e o `GlobalScheduler` (fila, dreno, atuador,
migracao). Todo o estado e derivado do scheduler (fila + placas), entao decidir e barato e
nao precisa de bookkeeping paralelo. Inerte sem `units.on_demand.enabled`.

t2317 — o bloco passou a ser uma LISTA de perfis (`units.on_demand.profiles`), um por
produto sob demanda, e ganhou um segundo modo de borda (`hold: false`): o pedido que
precisa da troca recebe `503 + Retry-After` na hora e a troca corre em segundo plano,
registrada como **demanda** (nao como pedido na fila). `OnDemandSet` e' o adaptador que o
scheduler usa: a API publica (`accepts`/`wait_s_for`/`note_use`/`note_switch`/`decide`/...)
continua a mesma de quando havia um perfil so'.

t2487 — **histerese da volta** (incidente de 29/11, 4 trocas medidas em 9 min): a volta
`on-demand-back` disparava no primeiro ciclo depois de `min_dwell_s` porque QUALQUER pedido
na fila do produto do setup de volta (o 35B que o `hold` segura por `wait_s`) era lido como
demanda atual — `idle_s: 900` nunca chegava a valer, a sessao viva do Inkling era derrubada
60 s depois de nascer e o pedido de 35B era servido 74-118 s depois, ate o cliente do
Inkling repetir e pagar a troca de volta. Tres cobrancas novas, todas opt-in (0 = t2317):
`back_demand_persist_s` (a demanda do produto de volta tem de estar na fila ha' tanto),
`back_min_idle_s` (o produto do setup atual tem de estar sem uso ha' tanto) e
`min_switch_interval_s` (piso entre duas trocas). Acima de `flap_max_switches` trocas em
`flap_window_s` o perfil declara-se em flapping e a ENTRADA no setup sob demanda fica
bloqueada `flap_cooldown_s` — a producao (`back_setup`) ganha, o cliente sob demanda leva o
`503 + Retry-After` que ele ja' espera.
"""
from __future__ import annotations

import logging
import time
from typing import Any, Callable

from .config import OnDemandSetupCfg

log = logging.getLogger("pool_proxy.ondemand")


class OnDemandSetup:
    """Politica da troca automatica de setup por demanda (opt-in `units.on_demand`)."""

    def __init__(self, cfg: OnDemandSetupCfg, scheduler: Any,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.cfg = cfg
        self.scheduler = scheduler
        self.clock = clock
        self._mode_seen: str | None = None
        self._entered_at = 0.0
        # t2317: demanda SEM pedido na fila (perfil `hold: false`). Vale `demand_ttl_s`.
        self._demand_at: float | None = None
        # ultimo uso do produto que SO o setup novo serve (e o que define "ociosidade");
        # trafego de 27B (que os dois setups servem) nao mantem o S-FN de pe.
        self._last_use = 0.0
        self._fails = 0
        # t2487: anti-flap. `_switch_at` = FIM (relogio) de cada troca automatica deste
        # perfil ainda dentro de `flap_window_s`; `_flap_until` = fim do cooldown de ENTRADA
        # armado quando a janela passa de `flap_max_switches`.
        self._switch_at: list[float] = []
        self._flap_until = 0.0
        self.last_error = ""

    # ---- consulta --------------------------------------------------------
    @property
    def enabled(self) -> bool:
        return bool(self.cfg.enabled and self.cfg.product and self.cfg.setup)

    @property
    def back(self) -> str:
        """Setup de volta (vazio na config = `units.default_mode`)."""
        return self.cfg.back_setup or self.scheduler.units_cfg.default_mode

    @property
    def holds(self) -> bool:
        """Segura o pedido na fila global (`True`, o do `flashnext`) ou responde 503 (`False`)."""
        return bool(self.cfg.hold)

    @property
    def retry_after_s(self) -> int:
        """`Retry-After` do 503 do perfil que nao segura o pedido (t2317)."""
        return int(self.cfg.retry_after_s)

    def retry_after_now(self) -> int:
        """`Retry-After` que diz a VERDADE do bloqueio atual (t2487).

        Durante o cooldown de flapping o cliente nao pode repetir antes do fim dele (levaria
        outro 503 sem a troca comecar): o numero e' o que falta do cooldown, se maior que o
        `retry_after_s` do perfil.
        """
        left = int(round(max(0.0, self._flap_until - self.clock())))
        return max(self.retry_after_s, left)

    def serves(self, setup: str | None, product: str | None) -> bool:
        """O setup tem placa para o produto? (le o MESMO YAML que o `switch_setup`)."""
        if not setup or not product:
            return False
        mode = self.scheduler.units_cfg.modes.get(setup)
        return bool(mode) and any(p.product == product for p in mode.placements)

    def members(self) -> set[str]:
        """Produtos que o par de setups NAO tem em comum (os que trocam de lado)."""
        if not self.enabled:
            return set()
        new, back = set(), set()
        for setup, acc in ((self.cfg.setup, new), (self.back, back)):
            mode = self.scheduler.units_cfg.modes.get(setup)
            for p in (mode.placements if mode else ()):
                acc.add(p.product)
        return new ^ back

    def accepts(self, product: str | None) -> bool:
        """O pedido e de um produto do par que troca? (entao espera a troca, nunca 503).

        Vale com o parque num dos DOIS setups do par; num setup de fora (ex.: `S-AG` posto a
        mao) o comportamento e o de sempre — produto ausente leva 503 na hora, e quem manda
        no setup e o `/pool/setup`.
        """
        if not product or product not in self.members():
            return False
        return self.scheduler.setup in (self.cfg.setup, self.back)

    def wait_s_for(self, product: str | None) -> float | None:
        """Prazo estendido de fila para quem depende de uma troca — `None` = prazo normal.

        So pedido de produto do par que **precisa** da troca ganha o prazo longo: produto
        fora do setup ativo (ex.: `flashnext` em S-MIX, `35b` em S-FN) ou produto que o
        setup em curso de troca nao vai servir. Um `35b` pedido em S-MIX, com o S-MIX no ar,
        segue com o `interactive_timeout_s` de sempre — o prazo longo nao e um novo default.
        """
        if not self.accepts(product):
            return None
        if not self.serves(self.scheduler.setup, product):
            return float(self.cfg.wait_s)
        target = self.scheduler.switching
        if target is not None and not self.serves(target, product):
            return float(self.cfg.wait_s)
        return None

    def waiting(self, product: str | None = None) -> list:
        """Pedidos ainda na fila global (nao despachados nem cancelados)."""
        now = self.clock()
        return [q for q in self.scheduler.queue
                if not q.dispatched and not q.cancelled and q.deadline > now
                and (product is None or q.product == product)]

    # ---- uso / falha -----------------------------------------------------
    def note_use(self, product: str | None) -> None:
        """Marca uso do produto que so o setup novo serve (renova a ociosidade)."""
        if not self.enabled or not product:
            return
        if self.serves(self.cfg.setup, product) and not self.serves(self.back, product):
            self._last_use = self.clock()

    def note_demand(self, product: str | None) -> bool:
        """Registra demanda SEM pedido na fila (perfil `hold: false`, t2317) — acorda a troca.

        A demanda nao e' uso do produto: nao renova a ociosidade da volta (so' turno real,
        via `note_use`). Vale por `demand_ttl_s`, que e' o tempo maximo para a troca
        terminar e o cliente voltar com o pedido.
        """
        if not self.enabled or not product or product != self.cfg.product:
            return False
        if not self.accepts(product):
            return False
        now = self.clock()
        if not self._demand_live(now):
            self._demand_at = now
        return True

    def note_switch(self, setup: str) -> None:
        """Registra a troca concluida (quem entra/sai define `min_dwell_s`/`idle_s`)."""
        now = self.clock()
        self._mode_seen = setup
        self._entered_at = now
        self._last_use = now
        self._demand_at = None          # t2317: a troca que a demanda pediu aconteceu
        self._note_flap_window(now)

    def _note_flap_window(self, now: float) -> None:
        """Conta a troca na janela de flapping e arma o cooldown de entrada (t2487).

        A janela conta trocas CONCLUIDAS (nao tentativas): duas trocas em 15 min e' um par de
        ida e volta, aceitavel; a TERCEIRA na janela e' flapping e a entrada no setup sob
        demanda para' de acontecer por `flap_cooldown_s`. A producao (`back_setup`) continua
        dona do parque — e' a regra do dono: nao pagar trocas caras repetidas.
        """
        self._switch_at.append(now)
        self._prune_switches(now)
        if self.cfg.flap_cooldown_s <= 0:
            return
        if len(self._switch_at) <= self.cfg.flap_max_switches:
            return
        self._flap_until = max(self._flap_until, now + self.cfg.flap_cooldown_s)
        log.warning("on_demand(%s): FLAPPING — %d trocas em %.0fs (limite %d); entrada em %s "
                    "bloqueada ate' %.0fs (producao %s fica no ar)",
                    self.cfg.product, len(self._switch_at), self.cfg.flap_window_s,
                    self.cfg.flap_max_switches, self.cfg.setup,
                    self._flap_until - now, self.back)
        metrics = getattr(self.scheduler, "metrics", None)
        if metrics is not None and hasattr(metrics, "setup_flap"):
            metrics._safe(metrics.setup_flap, self.cfg.product)

    def _prune_switches(self, now: float) -> None:
        horizon = now - self.cfg.flap_window_s
        while self._switch_at and self._switch_at[0] < horizon:
            self._switch_at.pop(0)

    def _switch_floor_ok(self, now: float) -> bool:
        """Piso entre trocas automaticas deste perfil (`min_switch_interval_s`, t2487)."""
        if self.cfg.min_switch_interval_s <= 0 or not self._switch_at:
            return True
        return now - self._switch_at[-1] >= self.cfg.min_switch_interval_s

    def note_success(self) -> None:
        """Troca concluida: zera o contador de falhas consecutivas."""
        self._fails = 0
        self.last_error = ""

    def note_failure(self, reason: str = "") -> None:
        """Registra falha da troca; na 2a seguida solta os pedidos que esperavam.

        A primeira falha so liga o backoff do `switch_setup` (a troca e tentada de novo);
        da segunda em diante o pedido nao fica preso `wait_s` inteiro: ele leva 503 com o
        motivo (`blocked_reason`) e o cliente decide (novo turno = nova tentativa).
        """
        self._fails += 1
        self.last_error = f"{reason}: troca automatica falhou"
        log.warning("on_demand: troca automatica (%s) falhou (%dx): %s",
                    self.cfg.setup, self._fails, reason)
        if self._fails < 2:
            return
        now = self.clock()
        released = 0
        for q in self.waiting():
            if self.accepts(q.product):
                q.deadline = min(q.deadline, now)
                q.blocked_reason = self.last_error
                released += 1
        if released:
            self.scheduler._notify_waiters()

    # ---- decisao ---------------------------------------------------------
    def decide(self) -> tuple[str, str] | None:
        """(setup, motivo) para trocar agora, ou None. Chamado no ciclo do scheduler."""
        sch = self.scheduler
        if not self.enabled or sch is None or sch.switching is not None:
            return None
        now, cur = self.clock(), sch.setup
        if cur != self._mode_seen:
            self._mode_seen, self._entered_at = cur, now
            self._last_use = max(self._last_use, now)
        pinned = bool(getattr(getattr(sch, "unit_router", None), "pinned", False))
        back = self.back
        self._prune_switches(now)
        if cur == self.cfg.setup:
            if now - self._entered_at < self.cfg.min_dwell_s:
                return None
            if pinned:
                return None
            # demanda de um produto que este setup perdeu e o de volta tem (ex.: 35B em S-FN).
            # t2487: com `back_demand_persist_s`/`back_min_idle_s` a demanda precisa ser
            # PERSISTENTE e o produto do setup atual precisa estar parado — um turno isolado
            # do outro produto nao derruba a sessao que o dono esta' usando.
            age = self._back_demand_age(now)
            if age is not None and age >= self.cfg.back_demand_persist_s \
                    and now - self._last_use >= self.cfg.back_min_idle_s \
                    and self._switch_floor_ok(now):
                return back, "on-demand-back"
            if self._inflight(cur) > 0:
                self._last_use = now          # em uso: a ociosidade nao corre
                return None
            if now - max(self._last_use, self._entered_at) >= self.cfg.idle_s \
                    and self._switch_floor_ok(now):
                return back, "on-demand-idle"
            return None
        if cur != back:
            return None                        # setup fora do par: nao e dono da decisao
        if pinned:
            return None
        # t2487: cooldown de flapping — a producao fica, o cliente do produto sob demanda
        # recebe o 503 (`warmup_retry_after` leva o tempo que falta do cooldown).
        if now < self._flap_until:
            return None
        # t2317: a janela gpu-run manda nas placas que ela cerca — trocar para um setup cujo
        # placement esta' cercado brigaria com o failover (o `GpuWindows.tick` e' quem
        # decide nessas placas). Sem isso a demanda de um produto podia derrubar o 35B de
        # failover na 3090 durante a janela da RX.
        if self._window_blocks(self.cfg.setup):
            return None
        want = [q for q in self.waiting(self.cfg.product)
                if not self.serves(cur, q.product) and self.serves(self.cfg.setup, q.product)]
        demand = self._demand_at if self._demand_live(now) else None
        if not want and demand is None:
            return None
        if not self._switch_floor_ok(now):
            return None
        first = min([q.enqueued_at for q in want] + ([demand] if demand is not None else []))
        if now - first < self.cfg.dwell_s:
            return None
        # nao corta trabalho do setup atual nos produtos que ele perde (ex.: prefill de 35B
        # em voo) — mas so ate `defer_max_s`, senao o pedido de Flash-Next morre de fome.
        if now - first < self.cfg.defer_max_s and self._losing_busy(cur):
            return None
        return self.cfg.setup, "on-demand"

    # ---- auxiliares ------------------------------------------------------
    def _demand_live(self, now: float) -> bool:
        return self._demand_at is not None and now - self._demand_at <= self.cfg.demand_ttl_s

    def _back_demand_age(self, now: float) -> float | None:
        """Ha' quanto tempo o pedido mais antigo do produto do setup de volta espera (t2487).

        A idade e' do PEDIDO (`enqueued_at`), nao do ciclo que olhou: o `hold` segura esse
        pedido na fila por `wait_s`, entao a idade cresce de verdade e `back_demand_persist_s`
        separa um turno isolado (que o cliente repete/desiste) de demanda continua. `None` =
        nenhum produto que o setup atual perdeu esta' na fila.
        """
        ages = [now - q.enqueued_at for q in self.waiting()
                if not self.serves(self.scheduler.setup, q.product)
                and self.serves(self.back, q.product)]
        return min(ages) if ages else None

    def _window_blocks(self, setup: str) -> bool:
        """Alguma placa do setup de destino esta' cercada por uma janela gpu-run ativa?"""
        gw = getattr(self.scheduler, "gpu_windows", None)
        if gw is None or not getattr(gw, "enabled", False) or not getattr(gw, "active", False):
            return False
        mode = self.scheduler.units_cfg.modes.get(setup)
        if mode is None:
            return True
        return any(gw.blocked(p.units) for p in mode.placements)

    def _boards(self, setup: str) -> list:
        return [b for b in self.scheduler.boards.values() if b.setup == setup]

    def _inflight(self, setup: str) -> int:
        return sum(int(getattr(b, "inflight", 0)) for b in self._boards(setup))

    def _losing_busy(self, cur: str) -> bool:
        """Ha trabalho em voo/fila num produto que o setup atual perde na troca?"""
        lost = {p.product for p in (self.scheduler.units_cfg.modes.get(cur).placements
                                    if self.scheduler.units_cfg.modes.get(cur) else ())}
        lost -= {p.product for p in (self.scheduler.units_cfg.modes[self.cfg.setup].placements)}
        if not lost:
            return False
        if any(b.product in lost and int(getattr(b, "inflight", 0)) > 0
               for b in self._boards(cur)):
            return True
        return any(q.product in lost for q in self.waiting())

    def snapshot(self) -> dict:
        now = self.clock()
        self._prune_switches(now)
        return {
            "enabled": self.enabled,
            "product": self.cfg.product,
            "setup": self.cfg.setup,
            "back_setup": self.back,
            "hold": self.holds,
            "retry_after_s": self.retry_after_now(),
            "demand_age_s": (None if self._demand_at is None
                             else round(max(0.0, now - self._demand_at), 1)),
            "wait_s": float(self.cfg.wait_s),
            "idle_s": float(self.cfg.idle_s),
            "min_dwell_s": float(self.cfg.min_dwell_s),
            "defer_max_s": float(self.cfg.defer_max_s),
            "back_demand_persist_s": float(self.cfg.back_demand_persist_s),
            "back_min_idle_s": float(self.cfg.back_min_idle_s),
            "min_switch_interval_s": float(self.cfg.min_switch_interval_s),
            # t2487: saude do anti-flap — quantas trocas na janela, se esta' em cooldown e
            # quanto falta. `/stats.scheduler.on_demand` mostra isto (sem chave nova).
            "flap_window_s": float(self.cfg.flap_window_s),
            "flap_max_switches": int(self.cfg.flap_max_switches),
            "flap_cooldown_s": float(self.cfg.flap_cooldown_s),
            "switches_in_window": len(self._switch_at),
            "back_demand_age_s": (None if self._back_demand_age(now) is None
                                  else round(self._back_demand_age(now), 1)),
            "flapping": now < self._flap_until,
            "flap_cooldown_left_s": round(max(0.0, self._flap_until - now), 1),
            "members": sorted(self.members()),
            "waiting": len([q for q in self.waiting() if self.accepts(q.product)]),
            "fails": self._fails,
            "last_error": self.last_error,
            "last_use_age_s": round(max(0.0, now - self._last_use), 1),
        }


class OnDemandSet:
    """Todos os perfis de `units.on_demand` atras da MESMA API de quando havia um (t2317).

    O `GlobalScheduler` guarda UM objeto em `self.on_demand` e chama `accepts`/`wait_s_for`/
    `note_use`/`note_switch`/`note_success`/`note_failure`/`decide`. Aqui esses verbos sao
    roteados para o perfil do produto certo; `decide()` varre os perfis na ordem da config
    e o primeiro que quiser trocar manda (dois perfis nunca disputam o mesmo setup — a
    validacao recusa).

    Ordem importa num caso real: um pedido de `flashnext` na fila e uma demanda de
    `inkling` ao mesmo tempo. O primeiro perfil da lista ganha a troca; o outro continua
    com a sua demanda/pedido valido para o proximo ciclo (o setup de volta e' o mesmo,
    `S-MIX`, entao nao ha' ganho em alternar sem parar).
    """

    def __init__(self, cfgs, scheduler: Any, clock: Callable[[], float] = time.monotonic) -> None:
        self.profiles = [OnDemandSetup(c, scheduler, clock=clock) for c in cfgs if c.enabled]
        self.scheduler = scheduler
        self.clock = clock
        self._owner: OnDemandSetup | None = None

    # ---- consulta --------------------------------------------------------
    @property
    def enabled(self) -> bool:
        return bool(self.profiles)

    def for_product(self, product: str | None) -> OnDemandSetup | None:
        if not product:
            return None
        for prof in self.profiles:
            if prof.cfg.product == product:
                return prof
        return None

    def _pair_owners(self, product: str | None) -> list[OnDemandSetup]:
        """Perfis cujo par de setups troca esse produto de lado (entra OU sai)."""
        if not product:
            return []
        return [prof for prof in self.profiles if product in prof.members()]

    def accepts(self, product: str | None) -> bool:
        """O produto pertence a algum par que troca (entao espera, nunca 503 seco)."""
        return any(prof.accepts(product) for prof in self._pair_owners(product))

    def holds(self, product: str | None) -> bool:
        """O pedido desse produto ESPERA a troca na fila (em vez de 503 + Retry-After)?

        O produto do PROPRIO perfil segue o `hold` dele. O produto do setup de volta (o
        `35b` em `S-FN`/`S-INK`) sempre espera: e' a demanda dele que pede a volta ao
        `back_setup`, e' o caminho da t2198 (`on-demand-back`).
        """
        owner = self.for_product(product)
        if owner is not None:
            return owner.holds
        return True

    def retry_after_for(self, product: str | None) -> int:
        prof = self.for_product(product)
        # t2487: durante o cooldown de flapping o numero e' o que falta dele (senao o cliente
        # repete dentro do bloqueio e leva outro 503 sem a troca nem comecar).
        return prof.retry_after_now() if prof is not None else 30

    def wait_s_for(self, product: str | None) -> float | None:
        """Prazo de fila de quem espera a troca; `None` = prazo normal (ou 503 do perfil)."""
        if not self.holds(product):
            return None
        vals = [prof.wait_s_for(product) for prof in self.profiles]
        vals = [v for v in vals if v is not None]
        return max(vals) if vals else None

    def warmup_retry_after(self, product: str | None) -> int | None:
        """`Retry-After` para responder 503 e trocar em segundo plano — `None` = nao e' o caso.

        So' para perfil `hold: false` cujo produto o setup ATIVO nao serve agora. Registra a
        demanda (e' ela que acorda a troca, ja' que o pedido nao fica na fila).
        """
        prof = self.for_product(product)
        if prof is None or prof.holds or not prof.accepts(product):
            return None
        if self.scheduler is None or self.scheduler.serves_product(product):
            return None
        prof.note_demand(product)
        return prof.retry_after_now()

    def members(self) -> set[str]:
        out: set[str] = set()
        for prof in self.profiles:
            out |= prof.members()
        return out

    def waiting(self, product: str | None = None) -> list:
        """Pedidos na fila global dos perfis (uniao, sem repetir)."""
        seen, out = set(), []
        for prof in self.profiles:
            for q in prof.waiting(product):
                if id(q) not in seen:
                    seen.add(id(q))
                    out.append(q)
        return out

    # ---- uso / troca -----------------------------------------------------
    def note_use(self, product: str | None) -> None:
        for prof in self.profiles:
            prof.note_use(product)

    def note_demand(self, product: str | None) -> bool:
        prof = self.for_product(product)
        return bool(prof and prof.note_demand(product))

    def note_switch(self, setup: str) -> None:
        # so' os perfis cujo par envolve o setup que acabou de entrar (os outros nao tem
        # nada a zerar; tocar `_last_use` deles falsearia a ociosidade da volta).
        for prof in self.profiles:
            if setup in (prof.cfg.setup, prof.back):
                prof.note_switch(setup)

    def note_success(self) -> None:
        if self._owner is not None:
            self._owner.note_success()
        else:
            for prof in self.profiles:
                prof.note_success()
        self._owner = None

    def note_failure(self, reason: str = "") -> None:
        if self._owner is not None:
            self._owner.note_failure(reason)
        else:
            for prof in self.profiles:
                prof.note_failure(reason)
        self._owner = None

    # ---- decisao ---------------------------------------------------------
    def decide(self) -> tuple[str, str] | None:
        for prof in self.profiles:
            decision = prof.decide()
            if decision is not None:
                self._owner = prof
                return decision
        self._owner = None
        return None

    @property
    def _fails(self) -> int:
        """Falhas consecutivas (compatibilidade: o `snapshot`/testes leem `_fails`)."""
        if len(self.profiles) == 1:
            return self.profiles[0]._fails
        return sum(prof._fails for prof in self.profiles)

    def snapshot(self) -> dict:
        # Um perfil so': a MESMA forma plana da t2198 (`/stats` e testes que ja' existem).
        if len(self.profiles) == 1:
            return self.profiles[0].snapshot()
        return {
            "enabled": self.enabled,
            "profiles": [prof.snapshot() for prof in self.profiles],
            "members": sorted(self.members()),
            "waiting": len(self.waiting()),
            "fails": sum(prof._fails for prof in self.profiles),
        }
