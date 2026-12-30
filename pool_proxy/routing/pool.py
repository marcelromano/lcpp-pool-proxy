"""Estado de placa e decisao de rota (RESTRUCTURE §4 S2).

`BackendState`, `QueueTimeout`, `mark_dirty`/`forget_dirty` e `Pool` extraidos verbatim de
`pool_proxy/router.py`. E' a camada de **decisao**: recebe `RequestInfo` + config e devolve
backend/fila; nao abre socket, nao conhece `App` nem `aiohttp.web` (a regra esta em
`tests/test_import_boundaries.py`).
"""
from __future__ import annotations

import asyncio
import logging
import time
from collections import OrderedDict

from ..config import BackendCfg, Config

from .request_info import RequestInfo

#: Nome do logger preservado do modulo de origem (`pool_proxy/router.py`): runbooks e
#: `caplog` filtram por ele, e um movimento puro nao muda linha de log.
log = logging.getLogger("pool_proxy.router")


class QueueTimeout(Exception):
    pass


class Permit:
    """Token de um permit: carrega a classe (ou None) ate o ponto de baixa."""
    __slots__ = ("st", "classe")

    def __init__(self, st, classe=None) -> None:
        self.st = st
        self.classe = classe if classe in ("interativo", "lote") else None


def permit_state(item):
    """Estado do backend dono do permit (aceita Permit ou BackendState)."""
    return item.st if isinstance(item, Permit) else item


class BackendState:
    def __init__(self, cfg: BackendCfg, default_service_s: float) -> None:
        self.cfg = cfg
        self.sem = asyncio.Semaphore(max(1, cfg.np))
        self.inflight = 0
        self.queued = 0
        self.healthy = True
        self.fails = 0
        self.avg_s = default_service_s
        self.modes = None                # ModeManager, so em backend router
        self.handoff_busy = False
        self.drain_until = 0.0  # monotonic lease; independent of health/writer fences
        self.operation_blocked = False  # unresolved asynchronous slot writer
        self.dirty_fenced = False  # resident dirty identity lost; explicit recovery only
        self.slotops_fenced = False  # F-944: unresolved same-epoch 404 slotop; explicit recovery only
        self.slotops_fence_reason: str | None = None
        self.snapshot_done = None  # post-response writer; all new admissions wait at most this job
        self.idle_since = 0.0             # monotonic do fim do ultimo pedido de primeiro plano (faixa low)
        self.low_inflight = 0             # pedidos low em curso ou aguardando slot (contidos em inflight ao rodar)
        # sessao (hash ate a 2a mensagem) cujo KV ocupa cada slot, conhecida pelo proxy (faixa low fixa o slot)
        self.slot_sid: dict[int, str] = {}
        self.slot_used: dict[int, int] = {}      # ordem de uso (contador) para o LRU
        self.slot_seq = 0
        self.slot_epoch = 0                  # epoca do router quando slot_sid foi escrito
        self.slot_tokens: dict[int, int] = {}   # tokens estimados residentes por slot (faixa low)
        self.slot_dirty: dict[int, object] = {}  # slot -> RequestInfo do ultimo turno ainda nao salvo
        self.dirty_epoch: dict[int, str | None] = {}  # t1856: slot sujo -> epoch da engine vista ao sujar
        self.engine_epoch: str | None = None      # t1856: ultima epoch autenticada observada da engine
        self.slot_busy: set[int] = set()     # slots reservados por pedidos low em curso
        # t2869: amostra classificada como CARGA (`503 Loading model`). `loading_since` e' o
        # monotonic da primeira amostra de carga; `loading_noted` guarda a transicao ja'
        # logada (uma vez por episodio) e `loading_expired` marca que passou de
        # `settings.loading_max_s` — dali em diante volta a contar como falha.
        self.loading_since: float | None = None
        self.loading_noted = False
        self.loading_expired = False
        # t2869: progresso de carga quando a fonte existe (router mode: `GET /models` ->
        # `data[].status.progress`). `None` = sem fonte (llama-server simples).
        self.health_progress: float | None = None
        # S3 /pd: pedidos ativos (na fila do permit ou em voo) por classe de politica.
        self.pd_active: dict[str, int] = {"interativo": 0, "lote": 0}

    @property
    def paused(self) -> bool:
        return self.drain_until > time.monotonic()

    def sync_operation_blocked(self) -> bool:
        """Recompute operation_blocked from all active fencing/busy owners."""
        self.operation_blocked = bool(
            self.handoff_busy or self.dirty_fenced or self.slotops_fenced
        )
        return self.operation_blocked

    def wait_est(self) -> float:
        ahead = max(0, self.inflight + self.queued - self.cfg.np + 1)
        return ahead * self.avg_s / max(1, self.cfg.np)

    def cost(self, info: RequestInfo, reuse: int = 0) -> float:
        """fila + (tokens_prompt - prefixo_reaproveitado)/prefill_tps + max_tokens/decode_tps."""
        c = self.cfg
        fresh = max(0, info.est_prompt_tokens - reuse)
        own = fresh / c.prefill_tps + info.max_tokens / c.decode_tps
        swap = self.modes.penalty(info.model) if self.modes is not None else 0.0
        return (self.wait_est() + own + swap) / max(c.weight, 1e-6)


def mark_dirty(st, slot: int, info) -> None:
    """t1856: registra o slot sujo junto da epoch da engine vista no momento (prova de reinicio).
    Tolera estados sem `dirty_epoch` (fakes de teste)."""
    st.slot_dirty[slot] = info
    epochs = getattr(st, "dirty_epoch", None)
    if epochs is not None:
        epochs[slot] = getattr(st, "engine_epoch", None)


def forget_dirty(st, slot: int) -> None:
    """Remove a obrigacao de persistir o slot (snapshot publicado ou KV comprovadamente perdido)."""
    st.slot_dirty.pop(slot, None)
    epochs = getattr(st, "dirty_epoch", None)
    if epochs is not None:
        epochs.pop(slot, None)


class Pool:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.s = cfg.settings
        self.states: dict[str, BackendState] = {
            b.name: BackendState(b, self.s.default_service_s) for b in cfg.backends
        }
        self.overflow = next((st for st in self.states.values() if st.cfg.overflow), None)
        self.affinity: OrderedDict[str, str] = OrderedDict()
        # t2098/R7: filtro opcional do router de unidade (None = sem router de unidade).
        # Callable(nome do backend) -> bool: False tira o backend da elegibilidade (unidade
        # com outro dono). O `App` liga isto so com `settings.units.enabled`.
        self.unit_filter = None
        # t2416/F-088: histerese do caminho DIRETO de saude (`mark_failure`/`check_all`, sem
        # ponte) — mesma maquina de estados do coletor da ponte (t2413/F-086).
        self.clock = time.monotonic          # injetavel nos testes
        self.last_ok_at: dict[str, float] = {}      # backend -> quando a ultima amostra boa foi vista
        self.health_transition: dict[str, dict] = {}  # backend -> retrato da ultima transicao

    # ---- afinidade -------------------------------------------------------
    def _affinity_lookup(self, info: RequestInfo) -> str | None:
        r = self._affinity_hit(info)
        return r[0] if r else None

    def _affinity_hit(self, info: RequestInfo) -> tuple[str, int] | None:
        # prefixo = mensagens exceto a ultima; tenta o mais longo primeiro
        for k in range(len(info.chain) - 1, 0, -1):
            name = self.affinity.get(info.chain[k - 1])
            if name:
                return name, k
        return None

    def record_affinity(self, info: RequestInfo, name: str) -> None:
        for k in (len(info.chain) - 1, len(info.chain)):
            if k >= 1:
                key = info.chain[k - 1]
                self.affinity[key] = name
                self.affinity.move_to_end(key)
        while len(self.affinity) > self.s.affinity_capacity:
            self.affinity.popitem(last=False)

    # ---- roteamento ------------------------------------------------------
    def _eligible(self, info: RequestInfo, exclude: set[str], overflow: bool = False,
                  blocked_ok: bool = False) -> list[BackendState]:
        out = []
        for st in self.states.values():
            c = st.cfg
            if c.overflow != overflow or not st.healthy or st.paused or getattr(st, "slotops_fenced", False) \
                    or (st.operation_blocked and not blocked_ok) or c.name in exclude:
                continue
            if self.unit_filter is not None and not self.unit_filter(c.name):
                continue
            if c.router and (st.modes is None or st.modes.resolve(info.model) is None):
                continue
            if not c.router and c.models and info.model not in c.models:
                continue
            if info.has_image and not c.vision:
                continue
            if c.ctx_max and info.est_prompt_tokens + info.max_tokens > c.ctx_max:
                continue
            out.append(st)
        return out

    def route(self, info: RequestInfo, exclude=frozenset(), hint: str | None = None):
        if hint:
            info.hint = hint
        """Escolhe backend e incrementa `queued` (sem await entre decisao e reserva)."""
        cands = self._eligible(info, set(exclude))
        decision = self._decide(info, cands, hint)
        if decision is None or (decision[0].wait_est() > self.s.spill_after_s and self.overflow):
            ov = self._eligible(info, set(exclude), overflow=True)
            if ov:
                decision = (ov[0], "spill" if cands else "no_backend")
        if decision is None:
            return None
        decision[0].queued += 1
        return decision

    def _decide(self, info, cands, hint):
        if not cands:
            return None
        byname = {st.cfg.name: st for st in cands}
        if info.reuse:
            return self._decide_probed(info, cands)
        # 2. afinidade (espelho local, depois sonda de /slots)
        for name in (self._affinity_lookup(info), info.hint):
            st = byname.get(name) if name else None
            if st and st.wait_est() <= self.s.affinity_max_wait_s:
                return st, "affinity"
        # 3. imagem: candidatos ja filtrados por vision
        tag = "vision" if info.has_image else "cost"
        # 4. prompt longo e frio -> maior prefill_tps
        if info.est_prompt_tokens >= self.s.long_prompt_tokens:
            ok = [st for st in cands if st.wait_est() <= self.s.spill_after_s] or cands
            best = max(ok, key=lambda st: (st.cfg.prefill_tps, -st.cost(info)))
            return best, "long_cold"
        # 5. menor custo estimado
        return min(cands, key=lambda st: st.cost(info)), tag

    def _decide_probed(self, info, cands):
        """Com dados exp24: menor custo com prefixo reaproveitado por backend. Backend sem exp24
        (ex.: ik) usa o espelho local como estimativa (tokens estimados do prefixo conhecido)."""
        mirror = self._affinity_hit(info)
        eff: dict[str, int] = {}
        for st in cands:
            n = st.cfg.name
            if n in info.reuse:
                eff[n] = info.reuse[n]
            elif mirror and mirror[0] == n:
                eff[n] = info.chain_est[mirror[1] - 1]
            else:
                eff[n] = 0
        best = min(cands, key=lambda st: st.cost(info, eff[st.cfg.name]))
        if eff[best.cfg.name] > 0:
            tag = "affinity"
        else:
            tag = "vision" if info.has_image else "cost"
        return best, tag

    def spill_target(self, info: RequestInfo, exclude=frozenset()):
        ov = self._eligible(info, set(exclude), overflow=True)
        if not ov:
            return None
        ov[0].queued += 1
        return ov[0], "spill_timeout"

    def dirty_blocked(self, info: RequestInfo, exclude=frozenset()) -> list[BackendState]:
        """t1856: backends que so estao fora do roteamento pelo fence de KV sujo (writer/epoch).
        Um backend fora do ar nao entra aqui: nao ha o que esperar dele."""
        return [st for st in self._eligible(info, set(exclude), blocked_ok=True) if st.operation_blocked]

    # ---- concorrencia / fila ---------------------------------------------
    def new_permit(self, st: BackendState, classe: str | None = None) -> Permit:
        """Token para um permit adquirido fora de `acquire` (classe opcional)."""
        return Permit(st, classe)

    def take_permits(self, held: list, st: BackendState) -> list[Permit]:
        """Retira de `held` todos os permits do estado e devolve tokens (preserva classe)."""
        found = [p for p in held if permit_state(p) is st]
        for p in found:
            held.remove(p)
        return [p if isinstance(p, Permit) else Permit(st) for p in found]

    def pop_permit(self, held: list, st: BackendState) -> Permit:
        """Retira UM permit do estado; estado nu vira token sem classe (sem heuristica)."""
        for idx, p in enumerate(held):
            if permit_state(p) is st:
                held.pop(idx)
                return p if isinstance(p, Permit) else Permit(st)
        raise ValueError(f"permit ausente para {getattr(st.cfg, 'name', st)!r}")

    async def acquire(self, st: BackendState, priority=None, timeout_s: float | None = None,
                      classe: str | None = None) -> Permit:
        """Consome a reserva `queued` e espera um slot (limite np), com timeout.

        `timeout_s` (t2196) sobrepoe `queue_timeout_s`: o chamador passa o prazo *restante* do
        pedido na fila global quando o backend declara `permit_wait: deadline`.
        """
        limit = self.s.queue_timeout_s if timeout_s is None else max(0.001, float(timeout_s))
        marcado = classe in ("interativo", "lote")
        if marcado:
            st.pd_active[classe] += 1

        async def admit():
            current = st.snapshot_done
            if current is not None:
                await asyncio.shield(current)  # cancellation must not cancel the engine writer
            await st.sem.acquire()
        try:
            try:
                await asyncio.wait_for(admit(), limit)
                if st.operation_blocked or st.paused:
                    st.sem.release()
                    raise QueueTimeout(st.cfg.name)
            except asyncio.TimeoutError:
                raise QueueTimeout(st.cfg.name) from None
            finally:
                st.queued -= 1
        except BaseException:
            if marcado:
                st.pd_active[classe] = max(0, st.pd_active[classe] - 1)
            raise
        st.inflight += 1
        if priority is not None:
            priority.release()
        return Permit(st, classe if marcado else None)

    def release_permit(self, item, classe: str | None = None,
                       low: bool = False) -> None:
        """Unico ponto de baixa de permit: classe do token, inflight e semaforo."""
        st = permit_state(item)
        if isinstance(item, Permit) and item.classe is not None:
            classe = item.classe
        active = getattr(st, "pd_active", None)
        if active is not None and classe in active:
            active[classe] = max(0, active[classe] - 1)
        st.inflight -= 1
        st.sem.release()
        if low:
            st.low_inflight -= 1

    def release(self, item, seconds: float | None, low: bool = False,
                classe: str | None = None) -> None:
        st = permit_state(item)
        self.release_permit(item, classe=classe, low=low)
        if not low and st.inflight - st.low_inflight <= 0:
            st.idle_since = time.monotonic()
        if seconds is not None:
            a = self.s.ema_alpha
            st.avg_s = (1 - a) * st.avg_s + a * seconds

    def low_reuse(self, info: RequestInfo) -> dict[str, int]:
        """Prefixo reaproveitavel estimado por backend elegivel: probe exp24 quando houver, senao o espelho local."""
        mirror = self._affinity_hit(info)
        eff: dict[str, int] = {}
        for st in self._eligible(info, set()):
            n = st.cfg.name
            if n in info.reuse:
                eff[n] = info.reuse[n]
            elif mirror and mirror[0] == n:
                eff[n] = info.chain_est[mirror[1] - 1]
            else:
                eff[n] = 0
        return eff

    def low_eligible(self, info: RequestInfo, exclude=frozenset()) -> list[BackendState]:
        return self._eligible(info, set(exclude))

    def low_candidate(self, info: RequestInfo, now: float, since: float | None = None,
                      exclude=frozenset()) -> BackendState | None:
        """Faixa de baixa prioridade: backend saudavel, sem pedido de primeiro plano em curso nem fila, sem primeiro
        plano ha >= low_idle_s, sem handoff, e com vaga low (low_max_inflight, limitado a np); o de menor custo.
        Low seguido de low nao espera o vao: so o primeiro plano protege. Modo (router) e conferido pelo chamador."""
        elig = self._eligible(info, set(exclude))
        free = [st for st in elig
                if st.inflight - st.low_inflight <= 0 and st.queued == 0 and not st.handoff_busy
                and st.low_inflight < min(self.s.low_max_inflight, st.cfg.np)
                and now - st.idle_since >= self.s.low_idle_s]
        if not free:
            return None
        # Afinidade (2026-10-10): o worker de agente reenvia o contexto inteiro a cada turno; trocar de backend refaz o
        # prefill (nas backend-e ~200 t/s contra ~800 na 3090). Prefere quem ja tem o prefixo e espera o dono ocupado.
        eff = self.low_reuse(info)
        owner = max(elig, key=lambda st: eff.get(st.cfg.name, 0))
        if (since is not None and owner not in free and eff.get(owner.cfg.name, 0) >= self.s.low_sticky_tokens
                and now - since < self.s.low_sticky_wait_s):
            return None
        return max(free, key=lambda st: (eff.get(st.cfg.name, 0), -st.cost(info, eff.get(st.cfg.name, 0))))

    # ---- saude -----------------------------------------------------------
    def _health_transition(self, st: BackendState, state: str, reason: str, streak: int) -> str:
        """t2416/F-088: registra (e loga, uma vez por mudanca) a transicao de saude.

        `ok` = amostra boa; `held` = sem saude, mas dentro do streak e da janela da ultima
        amostra boa (a placa continua elegivel); `absent` = fail-closed. O mesmo vocabulario do
        coletor da ponte (t2413/F-086) para o journal e o `/stats` falarem a mesma lingua.
        """
        name = st.cfg.name
        prev_tr = self.health_transition.get(name) or {}
        prev = prev_tr.get("state")
        prev_streak = int(prev_tr.get("streak") or 0)
        now = self.clock()
        hold = float(getattr(self.s, "health_absent_hold_s", 0.0) or 0.0)
        last_ok = self.last_ok_at.get(name)
        self.health_transition[name] = {
            "state": state,
            "reason": reason,
            "streak": int(streak),
            "absent_after": int(self.s.health_failures),
            "absent_hold_s": hold,
            "last_ok_s": (None if last_ok is None else round(max(0.0, now - last_ok), 1)),
            "at": round(now, 3),
        }
        if prev == state:
            return state
        if state == "held":
            log.warning(
                "backend %s sem saude (%s; %d/%d amostra(s) ruim(ns) seguida(s)); mantendo a "
                "ultima amostra boa de %.1fs atras (teto %.0fs)",
                name, reason, streak, int(self.s.health_failures),
                0.0 if last_ok is None else max(0.0, now - last_ok), hold)
        elif state == "absent":
            log.warning(
                "backend %s removido (%s; %d amostra(s) sem saude seguida(s), limiar %d, "
                "ultima amostra boa ha %s)",
                name, reason, streak, int(self.s.health_failures),
                "nunca" if last_ok is None else f"{max(0.0, now - last_ok):.1f}s")
        elif prev is not None:      # `ok` so loga a VOLTA (o App ja loga a primeira amostra boa)
            log.info("backend %s de volta (%s) depois de %d amostra(s) sem saude",
                     name, reason, prev_streak)
        return state

    def mark_failure(self, st: BackendState, hard: bool = False, reason: str = "health") -> str:
        """Marca uma amostra de saude ruim. Devolve `held` ou `absent` (t2416/F-088).

        Histerese (a mesma do `HttpHealthCollector` da t2413): a placa so cai quando
        `fails >= health_failures` **ou** a ultima amostra boa saiu da janela
        `health_absent_hold_s` (ou nao existe). Antes disso ela fica `held`: continua
        elegivel, com a prova de 1 amostra atras — cobre o restart/deploy de 1-3 s da engine.

        `hard=True` e' **evidencia** (engine recusou/invalido no caminho do pedido, modem
        quebrado, `/pool/drain`), nunca duvida: derruba na hora e **invalida** a ultima amostra
        boa, senao a proxima falha de leitura ressuscitaria uma prova que ja caiu.
        """
        name = st.cfg.name
        st.fails += 1
        hold = float(getattr(self.s, "health_absent_hold_s", 0.0) or 0.0)
        last_ok = self.last_ok_at.get(name)
        fresh = hold > 0 and last_ok is not None and (self.clock() - last_ok) <= hold
        if not hard and st.fails < max(1, int(self.s.health_failures)) and fresh:
            return self._health_transition(st, "held", reason, st.fails)
        st.healthy = False
        st.slot_sid.clear()          # engine caiu/reiniciou: o conteudo dos slots nao e mais conhecido
        if st.slot_dirty:
            # A health timeout is not a persisted snapshot or epoch proof.
            st.dirty_fenced = True
            st.sync_operation_blocked()
        st.slot_tokens.clear()
        if hard:
            self.last_ok_at.pop(name, None)   # evidencia invalida a prova antiga
        return self._health_transition(st, "absent", reason, st.fails)

    def mark_ok(self, st: BackendState, reason: str = "ok") -> None:
        if getattr(st, "slotops_fenced", False):
            return
        name = st.cfg.name
        was_down = not st.healthy
        st.fails = 0
        st.healthy = True
        # t2869: uma amostra boa fecha o episodio de carga (o `App` loga a transicao antes).
        st.loading_since = None
        st.loading_noted = False
        st.loading_expired = False
        self.last_ok_at[name] = self.clock()
        if was_down or name in self.health_transition:
            self._health_transition(st, "ok", reason, 0)

    def health_snapshot(self) -> dict[str, dict]:
        """Leitura por backend do estado de saude do caminho direto (t2416/F-088).

        Aditivo e sem chave de conteudo: `state`/`reason`/`streak`/`absent_after`/
        `absent_hold_s`/`last_ok_s`, exatamente como o `/stats` publica o `last_transition`
        do coletor da ponte. t2869 acrescenta `loading_s` (idade do episodio de carga, ou
        `None`): carga legitima nao muda o `state` — ela nao e' falha — mas fica visivel.
        """
        now = self.clock()
        out: dict[str, dict] = {}
        for name, st in self.states.items():
            tr = dict(self.health_transition.get(name) or {})
            last_ok = self.last_ok_at.get(name)
            tr.setdefault("state", "ok" if st.healthy else "absent")
            tr["healthy"] = bool(st.healthy)
            tr["streak"] = int(st.fails)
            tr["absent_after"] = int(self.s.health_failures)
            tr["absent_hold_s"] = float(getattr(self.s, "health_absent_hold_s", 0.0) or 0.0)
            tr["last_ok_s"] = None if last_ok is None else round(max(0.0, now - last_ok), 1)
            # t2869: idade do episodio de carga (`None` = nao esta' carregando). A placa
            # continua `held`/`ok` — carga nao e' falha —, mas o guard precisa ver o tempo.
            since = getattr(st, "loading_since", None)
            tr["loading_s"] = None if since is None else round(max(0.0, now - since), 1)
            tr["slotops_fenced"] = bool(getattr(st, "slotops_fenced", False))
            if getattr(st, "slotops_fence_reason", None):
                tr["slotops_fence_reason"] = st.slotops_fence_reason
            out[name] = tr
        return out
