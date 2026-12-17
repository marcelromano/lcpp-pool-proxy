"""Read-only gpu-run ownership and conservative, contract-preserving failover.

A waiting ticket reserves capacity before the command can stop production. Ticket
removal is the restore-complete event (gpu-run retains it through command cleanup).
Unknown telemetry is fenced, never interpreted as an empty queue. No TTL releases
ownership: --max does not bound a stuck restore/TERM grace period.

Two caches keep this off the hot path (t2275):

* `refresh()` is coalesced by `gpu_window_poll_s` unless the caller asks for a
  forced read. The scheduler worker ticked every 250 ms and each HTTP request also
  refreshes, so without it every executor answered ~4 GET/s per unit. The gates
  that can start/stop an engine (`switch_setup`, `/pool/gpu-window`) always force.
* `_board()` memoizes `scheduler._build_board` per placement (it only reads static
  config) and `_elig` memoizes eligibility for one queue generation, so `plan()`
  and `_dispatch_pending` do not rebuild every BoardState per queued request.

Owner decision of 26/11 (t2318 addendum, replaces the t2293 automatic displacement):
during a gpu-run window on the RX the pool **fences the RX board only**. A 35B request that
arrives while the window is open is what displaces the 27B and brings the 35B up on the
3090 (`allow_displace` + strictly higher `priority`), and that first request **waits in the
queue** for the switch instead of taking an immediate 503. The way back is also on demand:
after `gpu_window_idle_return_s` without a 35B request **and** a 27B request, the 27B
returns to the 3090 — while nobody asks for the 27B, the 35B may stay. With the RX ticket
finished the normal S-MIX flow is resumed by the existing restore hysteresis. The displacement is scoped: the loss has to be caused by an
OBSERVED window ticket (`_window_only_loss`), never by an engine/ctx/np/unknown-queue
failure, and a board holding a ticket is never started on.

Fine measurement tickets (t2318, `gpu-run --measure fine`) are the exception that makes
the failover stop being free: the displacement loads the 35B on the 3090 and the host
churn invalidated the t2313 control (a byte-identical R6 fell from ~630/39.5 to
202.5/28.3 t/s). So while ANY unit publishes a `kind=fine` ticket:

* `plan()` does not displace anything — the requiring product stays 503 + `Retry-After`
  (the same conservative answer as a rule that forbids displacement), and
* `tick()` does not switch setup in EITHER direction — a restore in the middle of a fine
  window is exactly the second setup swap that contaminated the t2313 smoke.

The rule is unconditional on purpose: it is isolation of measurement, not a preference.
An unknown `kind` value is fail-closed (`rows=None`), like every other malformed queue
field, so an old executor cannot silently look "broad".
"""
from __future__ import annotations

import asyncio
import logging
import math
from typing import Any

log = logging.getLogger("pool_proxy.gpu_windows")


class GpuWindows:
    def __init__(self, scheduler, fetch=None):
        self.sch = scheduler
        self.cfg = scheduler.cfg
        self.fetch = fetch
        self.rows: dict[str, list[dict] | None] = {
            u: None for u in self.cfg.gpu_queue_sources}
        self.clear_since: float | None = None
        self.return_setup: str | None = None
        self.lock = asyncio.Lock()
        self.restore_events = 0
        # True once a real ticket was observed: a pool that starts with empty queues
        # must not report a restore cycle it never performed.
        self.observed_active = False
        self.next_switch_at = 0.0
        self._last_refresh: float | None = None
        self._boards: dict[int, Any] = {}
        self._elig: dict[int, bool] = {}
        self._why: dict[int, str] = {}
        self._refusals: set[tuple[str, tuple[str, ...]]] = set()
        # t2293: produto -> produtos sacrificados pelo deslocamento AUTORIZADO (so'
        # enquanto a janela que o justifica estiver ativa; visivel em `/stats`).
        self.displaced: dict[str, tuple[str, ...]] = {}
        # t2318: recusa por janela fina registrada uma vez no journal.
        self._fine_refusal_logged = False
        # t2318 (adendo do dono): failover e volta SOB DEMANDA.
        # `demand[produto] = instante-limite da espera` (o pedido fica em fila ate' la');
        # `last_use[produto]` = ultimo pedido observado, a regua do `idle_s` da volta.
        self.demand: dict[str, float] = {}
        self.last_use: dict[str, float] = {}

    @property
    def enabled(self):
        return bool(self.rows)

    # -- t2318: isolamento de medida fina ---------------------------------
    FINE_KINDS = ('fine', 'broad')
    FINE_STATES = ('waiting', 'reserved', 'running', 'hold')

    def fine_tickets(self) -> list[dict]:
        """Tickets `kind=fine` vivos, achatados com a unidade de origem."""
        out: list[dict] = []
        for unit, rows in self.rows.items():
            for row in rows or ():
                if row.get('kind') != 'fine':
                    continue
                if row.get('state') not in self.FINE_STATES:
                    continue
                out.append({**row, 'unit': unit})
        return out

    @property
    def fine_active(self) -> bool:
        """True com ticket de medida fina em QUALQUER CT (nao so' na placa da janela)."""
        return bool(self.fine_tickets())

    # -- t2318: demanda (adendo do dono) ----------------------------------
    def note_demand(self, product, *, hold_s: float | None = None) -> float:
        """Registra um pedido do produto e devolve o instante-limite da espera."""
        now = self.sch.clock()
        self.last_use[str(product)] = now
        hold = (self.cfg.gpu_window_demand_hold_s if hold_s is None else float(hold_s))
        until = now + max(0.0, hold)
        self.demand[str(product)] = until
        return until

    def demand_pending(self, product) -> bool:
        """True enquanto o pedido aceita esperar a troca (janela de `demand_hold_s`)."""
        until = self.demand.get(str(product))
        return until is not None and self.sch.clock() < until

    def hold_ok(self, product) -> bool:
        """Um pedido deste produto pode ficar em fila em vez de 503 agora?

        Exige (a) o pool estar no modo sob demanda (teto > 0), (b) demanda viva e (c) um
        plano de setup possivel — sem plano, 503 na hora e' a resposta honesta. Troca em
        andamento tambem segura: o pedido acorda no fim dela e e' despachado.
        """
        if self.cfg.gpu_window_demand_hold_s <= 0 or not self.enabled:
            return False
        if not self.demand_pending(product):
            return False            # pedido sem demanda viva: 503 na hora, como sempre
        if self.sch.switching:
            return True             # a troca ja' esta' correndo: o pedido acorda no fim
        return self.plan(product) is not None

    def demand_snapshot(self) -> dict:
        return {prod: round(max(0.0, until - self.sch.clock()), 1)
                for prod, until in sorted(self.demand.items())}

    def _idle_s(self, product) -> float | None:
        last = self.last_use.get(str(product))
        return None if last is None else max(0.0, self.sch.clock() - last)

    @property
    def active(self):
        return any(rows is None or rows for rows in self.rows.values())

    def blocked(self, units):
        return self.enabled and any(u not in self.rows or self.rows[u] is None
                                    or self.rows[u] for u in units)

    def ticket_held(self, units):
        """True so' com ticket OBSERVADO. Fila ilegivel tambem cerca a placa, mas nao e'
        uma janela: nao autoriza sacrificar outro produto (fail-closed)."""
        return self.enabled and any(self.rows.get(u) for u in units)

    async def refresh(self, *, force: bool = False):
        """Re-read every executor queue. Coalesced unless `force` (safety paths)."""
        if not self.enabled:
            return False
        now = self.sch.clock()
        if (not force and self._last_refresh is not None
                and now - self._last_refresh < self.cfg.gpu_window_poll_s):
            return False
        self._last_refresh = now

        async def one(unit):
            try:
                body = await self.fetch(unit) if self.fetch else None
                rows = body.get('tickets') if isinstance(body, dict) else None
                if not isinstance(rows, list) or any(
                    not isinstance(r, dict) or r.get('state') not in
                    ('waiting', 'reserved', 'running', 'hold') for r in rows
                ):
                    rows = None
                # A retained fence is not a running ticket and cannot justify
                # demand failover by itself. Keep legacy executors compatible;
                # a new executor with an unbacked/malformed fence is unknown.
                retention = body.get('retention') if isinstance(body, dict) else None
                if retention is not None and (
                    not isinstance(retention, dict) or retention.get('state') != 'retained'
                    or not isinstance(retention.get('id'), str) or not retention['id']
                    or not any(r.get('id') == retention['id'] and r['state'] == 'running'
                               for r in (rows or ()))
                ):
                    rows = None
                # t2318: `kind` ausente = ticket antigo (broad); presente e' contrato.
                if rows is not None and any(
                    'kind' in r and r.get('kind') not in self.FINE_KINDS for r in rows
                ):
                    rows = None
                if rows is not None:
                    for row in rows:
                        age = float(row.get('age_s', 0))
                        limit = float(row.get('max_s') or self.cfg.gpu_window_unknown_retry_s)
                        if (not math.isfinite(age) or not math.isfinite(limit)
                                or age < 0 or limit <= 0):
                            rows = None
                            break
            except Exception:
                rows = None
            self.rows[unit] = rows
        was_active = self.active
        await asyncio.gather(*(one(u) for u in self.rows))
        self._elig.clear()
        if not self.active:
            self.displaced.clear()
        if self.active:
            self.observed_active = True
            self.clear_since = None
        elif was_active or self.clear_since is None:
            self.clear_since = self.sch.clock()
            if was_active and self.observed_active:
                self.restore_events += 1
        self.mark_boards()
        return True

    def mark_boards(self):
        for b in self.sch.boards.values():
            b.gpu_window = self.blocked(b.units)

    def retry_after(self):
        # Conservative completion ETA in executor admission order. Unknown old
        # tickets have no max: report the configured retry interval, not infinity.
        estimates = []
        for rows in self.rows.values():
            if rows is None:
                estimates.append(self.cfg.gpu_window_unknown_retry_s)
                continue
            total = 0
            for r in rows:
                limit = r.get('max_s') or self.cfg.gpu_window_unknown_retry_s
                age = r.get('age_s', 0) if r.get('state') == 'running' else 0
                total += max(1, float(limit) - float(age))
            estimates.append(total)
        return max(1, math.ceil(max(estimates, default=1)))

    def remaining_s(self, units):
        """ETA (s) conservadora do que bloqueia estas unidades AGORA (t2441).

        Diferente do `retry_after` (todas as unidades, para o 503 + `Retry-After` do
        cliente), aqui interessa so' quem bloqueia o produto: os tickets da(s)
        unidade(s) pedidas mais os tickets `kind=fine` de QUALQUER unidade (um ticket
        fino ativo bloqueia pelo `fine_active`, sem estar na fila da unidade).

        `None` quando nao ha estimativa confiavel — fila ausente/ilegivel, ou ticket
        sem idade/teto utilizavel; quem chama **nao espera** (fail-closed, o mesmo
        criterio do `blocked()`). A conta e' a mesma do `retry_after`: teto restante
        (`max_s - age_s`), com a idade so' contando para ticket ja' `running`.
        """
        rows = []
        for unit in dict.fromkeys(units):
            unit_rows = self.rows.get(unit)
            if unit_rows is None:
                return None
            rows.extend(unit_rows)
        rows.extend(t for t in self.fine_tickets() if t['unit'] not in units)
        if not rows:
            return None
        total = 0.0
        for row in rows:
            limit = row.get('max_s') or self.cfg.gpu_window_unknown_retry_s
            age = row.get('age_s', 0) if row.get('state') == 'running' else 0
            try:
                total += max(1.0, float(limit) - float(age))
            except (TypeError, ValueError):
                return None
        return total if math.isfinite(total) else None

    def rule(self, product):
        return self.cfg.gpu_window_products.get(product, {})

    # -- F-719: alvo da volta pos-janela ----------------------------------
    def return_target(self, previous: str | None = None) -> str | None:
        """Setup para onde o parque volta quando a janela gpu-run fecha.

        F-719 (incidente de 08/12): a volta usava o setup EFETIVO de antes do failover
        (`previous`). Quando uma troca anterior tinha falhado, o efetivo era o setup PRESO
        (`S-Q4`) e o restore devolvia o parque a ele (`S-35N -> S-Q4`), com o DECLARADO
        (`S-MIX`) esquecido e o 35B de producao parado. Agora a volta e' sempre para a
        INTENCAO declarada: o `back_setup` do perfil `on_demand` que montou o setup
        interrompido (quando existe) ou o `units.default_mode`.

        Sem declarado valido (config incompleta) mantem `previous`: a volta continua sendo
        para onde o parque estava — nunca para um setup que nao existe.
        """
        modes = self.sch.units_cfg.modes
        modular = getattr(self.sch, "modular", None)
        if modular and modular.active and modular.cfg.modular_slots and modular.cfg.base in modes:
            return modular.cfg.base
        declared = getattr(self.sch.units_cfg, "default_mode", "") or ""
        if previous:
            perfis = getattr(self.sch.units_cfg.on_demand, "profiles", None) or ()
            for prof in perfis:
                if getattr(prof, "setup", None) != previous:
                    continue
                back = getattr(prof, "back_setup", "") or declared
                if back and back in modes:
                    return back
        if declared and declared in modes:
            return declared
        return previous

    def _board(self, p):
        """BoardState of a placement (static config only) — memoized, no telemetry."""
        key = id(p)
        board = self._boards.get(key)
        if board is None:
            board = self.sch._build_board('', p)
            self._boards[key] = board
        return board

    def eligible(self, p):
        key = id(p)
        hit = self._elig.get(key)
        if hit is None:
            hit = self._eligible(p)
            self._elig[key] = hit
        return hit

    def refusal(self, p):
        """Por que o placement nao e' elegivel (para log/`/stats`, nao para decidir)."""
        if not self.eligible(p):
            return self._why.get(id(p), 'unknown')
        return None

    def _refuse(self, p, why):
        self._elig[id(p)] = False
        self._why[id(p)] = why
        return False

    def _eligible(self, p):
        if self.blocked(p.units):
            return self._refuse(p, 'gpu_window')
        if (not getattr(self.sch.ops, 'controls_engines', False)
                and (self.sch.ops is None or not self.sch.ops.backend_ready(p.backend))):
            return self._refuse(p, 'engine_down')
        rule = self.rule(p.product)
        p_product = p.product
        b = self._board(p)
        declared = self.sch.placements_for_setup(
            self.return_setup or self.sch.units_cfg.default_mode)
        contract = [self._board(dp) for dp in declared if dp.product == p_product]
        product_cfg = self.sch.units_cfg.products.get(p.product)
        # ctx e' contrato POR REQUEST: nunca abaixo do produto, da regra local nem do
        # setup declarado (reduzir = 400 na engine para prompts ja admitidos).
        ctx_floor = max(rule.get('min_ctx', 0), getattr(product_cfg, 'ctx_min', 0),
                        min((c.ctx_max for c in contract), default=0))
        if b.ctx_max < ctx_floor:
            return self._refuse(p, 'ctx')
        # np e' CAPACIDADE (slots). `np_floor: declared` (padrao) nunca reduz vs o setup
        # declarado; `np_floor: configured` autoriza explicitamente o piso `min_np` da
        # regra do produto (troca de capacidade consciente, p.ex. 35B 3 slots -> 2 na
        # 3090 durante a janela). O ctx/slot continua intacto nos dois modos.
        np_floor = max(rule.get('min_np', 1), 1)
        if rule.get('np_floor', 'declared') == 'declared':
            np_floor = max(np_floor, min((c.slots_total for c in contract), default=1))
        if b.slots_total < np_floor:
            return self._refuse(p, 'np')
        if not p.offload:
            return True
        # Offload needs an admission sample for the CURRENT setup; without the mode
        # (or with the router absent) it is not eligible, never an exception.
        router = self.sch.unit_router
        mode_cfg = self.sch.units_cfg.modes.get(self.sch.setup) or (
            getattr(router, "runtime_modes", {}).get(self.sch.setup) if router is not None else None
        )
        if router is None or mode_cfg is None:
            return self._refuse(p, 'offload')
        try:
            ok, _why = router.admission.check(router._placement('', mode_cfg, p))
        except Exception:          # noqa: BLE001 - sem amostra do host nao se admite
            return self._refuse(p, 'offload')
        if not ok:
            return self._refuse(p, 'offload')
        self._elig[id(p)] = True
        return True

    def available_products(self, ctx=0):
        return {b.product for b in self.sch.boards.values()
                if b.healthy and not b.draining and not b.switching
                and (not ctx or b.ctx_max >= ctx) and not self.blocked(b.units)}

    def reconciled(self) -> bool:
        """True only after the first full read of all queues and all boards' health/on_gpu."""
        if not self.enabled or self._last_refresh is None or not self.sch.boards:
            return False
        return all(b.health_reconciled for b in self.sch.boards.values())

    def _window_only_loss(self, mode, lost) -> bool:
        """A perda de `lost` e' CAUSADA por uma janela observada (nao por falha).

        t2293 (decisao do dono, 26/11): durante uma janela na RX o 35B desloca o 27B da
        3090 e o 27B fica indisponivel ate' a janela terminar. Para isso ser explicito, o
        deslocamento so' e' autorizado quando TODO placement do produto perdido no setup
        candidato esta' recusado por `gpu_window` **com ticket observado** na(s) unidade(s).
        Qualquer outra causa (engine fora, ctx/np, unidade ausente, fila ilegivel) mantem a
        recusa: nao se sacrifica produto por falha nao relacionada a janela.
        """
        for prod in lost:
            pls = [p for p in mode.placements if p.product == prod]
            if not pls:
                return False
            for p in pls:
                if self.refusal(p) != 'gpu_window' or not self.ticket_held(p.units):
                    return False
        return True

    def _keeps_available(self, p) -> bool:
        """Positive proof that placement `p` provides an AVAILABLE board in target mode."""
        if not self.eligible(p):
            return False
        cur = self.sch.boards.get(p.backend)
        if cur is not None:
            return (cur.health_reconciled and cur.healthy and not cur.draining
                    and not cur.switching and not self.blocked(cur.units))
        if self.sch.ops is not None:
            return all(bool(self.sch.ops.unit_available(u)) for u in p.units)
        return True

    # -- t2876/L3: a MESMA conta do `plan()` sem efeito nenhum --------------
    def _plan_candidates(self, product):
        """Alvo de troca para `product` — calculo PURO (t2876, alavanca L3 da t2866).

        Devolve `(target|None, sacrificed, why)`: o setup alternativo que serviria o
        produto, os produtos que ele sacrificaria (deslocamento autorizado pela janela) e
        os motivos das recusas. **Nao escreve nada**: quem loga e mantem
        `displaced`/`_refusals` e' o `plan()`, e o `GET /pool/plan` chama so' esta parte.

        A verdade continua sendo o `submit()`/`tick()`: se esta conta divergir do despacho,
        o bug e' daqui (o teste de equivalencia da t2876 fixa isso).
        """
        rule = self.rule(product)
        # Include every healthy, non-blocked board in the current setup so a product
        # cannot be silently dropped if temporarily draining.
        protected = self.available_products() | {
            b.product for b in self.sch.boards.values()
            if b.healthy and not self.blocked(b.units)
        }
        priority = rule.get('priority', 0)
        candidates = []
        sacrificed: dict[str, tuple[str, ...]] = {}
        why: set[str] = set()
        for name, mode in self.sch.units_cfg.modes.items():
            if name == self.sch.setup:
                continue
            usable = [p for p in mode.placements if self.eligible(p)]
            served = {p.product for p in usable}
            if product not in served:
                why.update(self.refusal(p) or 'product_absent'
                           for p in mode.placements if p.product == product)
                continue
            kept = {p.product for p in usable if self._keeps_available(p)}
            lost = protected - kept
            # Displacement requires explicit permission AND strictly higher preferred priority;
            # otherwise the displaced product must be positively proven to keep an AVAILABLE board.
            if lost:
                named = 'displace_' + ','.join(sorted(lost))
                if not rule.get('allow_displace', False) or any(
                        priority <= self.rule(p).get('priority', 0) for p in lost):
                    why.add(named)
                    continue
                # t2293: o deslocamento autorizado vale para a perda CAUSADA pela janela
                # ('RX em janela'); qualquer outra causa mantem a recusa.
                if not self._window_only_loss(mode, lost):
                    why.add(named + '_nao_janela')
                    continue
                sacrificed[name] = tuple(sorted(lost))
            candidates.append((len(lost), -len(served), name))
        target = min(candidates)[2] if candidates else None
        return target, sacrificed, why

    def plan_pure(self, product) -> dict[str, Any]:
        """Previsao do `plan()` sem NENHUM efeito — insumo do `GET /pool/plan` (t2876).

        Mesmos predicados do `plan()` (reconciliado, regra ligada, produto disponivel,
        janela fina, `_plan_candidates`), mas sem logar, sem `_fine_refusal_logged`, sem
        `_refusals` e sem tocar em `displaced`. `why` sai ordenado para o JSON.
        """
        rule = self.rule(product)
        out: dict[str, Any] = {
            'enabled': self.enabled, 'reconciled': self.reconciled(),
            'rule_enabled': bool(rule.get('enabled', True)),
            'fine_active': self.fine_active, 'available': False,
            'target': None, 'sacrificed': {}, 'why': [],
        }
        if not (out['enabled'] and out['reconciled'] and out['rule_enabled']):
            return out
        out['available'] = product in self.available_products()
        if out['available'] or out['fine_active']:
            return out
        target, sacrificed, why = self._plan_candidates(product)
        out['target'] = target
        out['sacrificed'] = {name: list(lost) for name, lost in sorted(sacrificed.items())}
        out['why'] = sorted(why)
        return out

    def hold_pure(self, product) -> bool:
        """`hold_ok` para um pedido que AINDA NAO chegou (t2876: `GET /pool/plan`).

        O `hold_ok` real exige demanda JA' registrada (`note_demand`, chamado do `tick`
        que todo `submit` dispara). Para o plano — "o que aconteceria se eu pedisse X
        agora" — a resposta honesta e': ha' modo sob demanda (`hold_s` > 0), a troca ja'
        corre (`switching`) ou existe plano de setup? Nao escreve `demand`/`last_use`.
        """
        if self.cfg.gpu_window_demand_hold_s <= 0 or not self.enabled:
            return False
        if self.sch.switching:
            return True
        return self.plan_pure(product)['target'] is not None

    def restore_due(self) -> str | None:
        """Setup para onde a volta pos-janela iria AGORA (`gpu-window-restore`), ou None.

        Mesmos predicados da perna `else` do `tick()` (t2318/F-719), so' lidos: janela
        fechada ha' `gpu_window_restore_s`, sem troca em andamento/backoff, sem ticket
        fino e `return_setup` diferente do setup efetivo.
        """
        if not self.enabled or self.active or not self.return_setup:
            return None
        if self.sch.switching or self.sch.clock() < self.next_switch_at:
            return None
        if self.fine_active or self.clear_since is None:
            return None
        if self.sch.clock() - self.clear_since < self.cfg.gpu_window_restore_s:
            return None
        if self.return_setup == self.sch.setup:
            return None
        return self.return_setup

    def plan(self, product):
        if not self.reconciled():
            return None
        rule = self.rule(product)
        if not rule.get('enabled', True):
            return None
        available = self.available_products()
        if product in available:
            return None
        # t2318: janela fina em qualquer CT nao autoriza deslocamento. O produto que
        # precisa da placa continua recebendo 503 + Retry-After (comportamento do 27B).
        if self.fine_active:
            if not self._fine_refusal_logged:
                self._fine_refusal_logged = True
                log.info('gpu_windows: %s sem deslocamento: ticket fine em %s',
                         product, ','.join(sorted({t['unit'] for t in self.fine_tickets()})))
            return None
        candidates_target, sacrificed, why = self._plan_candidates(product)
        if candidates_target is None and why:
            # Silence here meant "35B simply 503s forever" with no clue in the journal.
            key = (product, tuple(sorted(why)))
            if key not in self._refusals:
                self._refusals.add(key)
                log.warning("gpu_windows: produto %s sem placement alternativo (%s)",
                            product, ','.join(sorted(why)))
        if candidates_target is None:
            self.displaced.pop(product, None)
            return None
        target = candidates_target
        if sacrificed.get(target):
            self.displaced[product] = sacrificed[target]
            log.warning("gpu_windows: %s assume o setup %s deslocando %s (janela)",
                        product, target, ','.join(sacrificed[target]))
        else:
            self.displaced.pop(product, None)
        return target

    async def tick(self, product=None):
        if not self.enabled:
            return
        if product:
            # Todo pedido observado conta como atividade do produto (`idle_s` da volta)
            # e, se o produto nao estiver disponivel, como demanda da troca.
            product = str(product)
            self.last_use[product] = self.sch.clock()
        async with self.lock:
            await self.refresh()
            if not self.reconciled():
                self.mark_boards()
                return
            if self.sch.switching or self.sch.clock() < self.next_switch_at:
                return
            # t2318: nenhuma troca de setup — nem failover, nem volta — enquanto houver
            # ticket de medida fina. A segunda troca foi o que contaminou o smoke t2313.
            if self.fine_active:
                self.mark_boards()
                return
            if self.active:
                # t2318 (adendo do dono): NADA sobe por causa do ticket em si. So' um
                # pedido observado (`demand`) desloca; sem pedido, o 35B leva 503 com o
                # Retry-After da janela e a producao da 3090 fica como esta'.
                if product and product not in self.available_products():
                    self.note_demand(product)
                if await self._failover_on_demand(product):
                    self.mark_boards()
                    return
                await self._idle_return_on_demand()
            elif (self.return_setup and self.clear_since is not None
                  and self.sch.clock() - self.clear_since >= self.cfg.gpu_window_restore_s):
                target = self.return_setup
                if target == self.sch.setup:      # ja' voltou (volta sob demanda)
                    self.return_setup = None
                elif await self.sch.switch_setup(target, 'gpu-window-restore'):
                    self.return_setup = None
                else:
                    self.next_switch_at = self.sch.clock() + self.sch.units_cfg.mode_fail_backoff_s
            self.mark_boards()

    async def _failover_on_demand(self, product=None) -> bool:
        """Desloca apenas para um produto COM pedido vivo. True = houve troca.

        Ordem: prioridade declarada da regra (maior primeiro) e, no empate, o pedido mais
        antigo (`demand` com o menor instante-limite), para dois produtos demandados nao
        ficarem trocando de lugar.
        """
        now = self.sch.clock()
        available = self.available_products()
        candidates = [product] if product else sorted(
            {b.product for b in self.sch.boards.values()}, key=lambda p: (
                -self.rule(p).get('priority', 0), self.demand.get(str(p), now)))
        for p in candidates:
            p = str(p)
            if p in available:
                self.demand.pop(p, None)
                continue
            if not self.demand_pending(p):
                continue
            target = self.plan(p)
            if not target:
                continue
            previous = self.sch.setup
            if await self.sch.switch_setup(target, 'gpu-window-failover-on-demand'):
                # F-719: a volta e' para o DECLARADO (ou o `back_setup` do perfil), nunca
                # para o efetivo de antes da janela — que pode ser um setup preso.
                self.return_setup = self.return_setup or self.return_target(previous)
                self.demand.pop(p, None)
                log.info('gpu_windows: %s sob demanda assume %s (janela)', p, target)
                return True
            self.next_switch_at = now + self.sch.units_cfg.mode_fail_backoff_s
            return False
        return False

    def _idle_return_scan(self, hypothetical=None):
        """`(target_setup, deslocador, vitimas)` da volta por ociosidade, ou `None`.

        PURO (t2876/L3): le `return_setup`/`displaced`/`demand`/`last_use` e nao troca
        setup nem limpa `displaced` — quem executa e' o `_idle_return_on_demand`.

        Condicoes (adendo do dono): `gpu_window_idle_return_s` sem pedido do produto que
        deslocou E demanda viva de um dos produtos deslocados. Sem pedido do 27B, o 35B
        pode ficar na 3090 — nao se desfaz um deslocamento pago sem alguem precisando.

        `hypothetical` e' o produto de um pedido que AINDA NAO chegou (o `/pool/plan`):
        o `submit` real registraria a demanda (`note_demand`) antes de perguntar.
        """
        if not self.return_setup or not self.displaced:
            return None
        target_setup = self.return_setup
        for displacer, victims in sorted(self.displaced.items()):
            demandado = any(self.demand_pending(v) for v in victims) or (
                hypothetical is not None and self.cfg.gpu_window_demand_hold_s > 0
                and str(hypothetical) in victims)
            if not demandado:
                continue
            idle = self._idle_s(displacer)
            if idle is None or idle < self.cfg.gpu_window_idle_return_s:
                continue
            if target_setup == self.sch.setup:
                return None
            return target_setup, displacer, victims
        return None

    async def _idle_return_on_demand(self) -> bool:
        """Volta ao setup declarado quando o deslocador esta' ocioso e o vitima pediu."""
        cand = self._idle_return_scan()
        if cand is None:
            return False
        target_setup, displacer, victims = cand
        if await self.sch.switch_setup(target_setup, 'gpu-window-idle-return'):
            self.displaced.pop(displacer, None)
            log.info('gpu_windows: %s ocioso %.0fs e %s pediu: volta a %s',
                     displacer, self._idle_s(displacer) or 0.0, ','.join(victims),
                     target_setup)
            return True
        self.next_switch_at = self.sch.clock() + self.sch.units_cfg.mode_fail_backoff_s
        return False

    def snapshot(self) -> dict[str, Any]:
        available = self.available_products()
        units = {}
        for unit, rows in self.rows.items():
            if rows is None:
                units[unit] = None
                continue
            eta = 0.0
            tickets = []
            for row in rows:
                limit = float(row.get('max_s') or self.cfg.gpu_window_unknown_retry_s)
                age = float(row.get('age_s', 0)) if row.get('state') == 'running' else 0
                finish = eta + max(1.0, limit - age)
                tickets.append({**row, 'eta_start_s': math.ceil(eta),
                                'eta_finish_s': math.ceil(finish)})
                eta = finish
            units[unit] = tickets
        fine = self.fine_tickets()
        return {'enabled': self.enabled, 'reconciled': self.reconciled(),
                'units': units, 'active': self.active,
                'demand_s': self.demand_snapshot(),
                'idle_s': {p: round(i, 1) for p, i in
                           ((p, self._idle_s(p)) for p in self.last_use) if i is not None},
                'fine': {'active': bool(fine),
                         'units': sorted({t['unit'] for t in fine}),
                         'tickets': [{k: t.get(k) for k in
                                      ('id', 'unit', 'state', 'kind', 'age_s', 'max_s')}
                                     for t in fine]},
                'displaced': {prod: list(lost) for prod, lost in sorted(self.displaced.items())
                              if not set(lost) & available},
                'retry_after_s': self.retry_after(), 'return_setup': self.return_setup,
                'restore_events': self.restore_events, 'clear_since': self.clear_since,
                'observed_active': self.observed_active,
                'refusals': sorted('|'.join((prod, *why))
                                   for prod, why in self._refusals),
                'last_refresh_s': (None if self._last_refresh is None
                                   else round(self._last_refresh, 3))}
