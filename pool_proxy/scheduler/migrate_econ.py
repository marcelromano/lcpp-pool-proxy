"""Decisao economica migrar x recomputar x esperar a placa quente (MIGRACAO-KV, lacuna 1).

`plan_migration` escolhe `warm_v4` sempre que o contrato v4 aceita; aqui o pool compara,
com medidas OBSERVADAS em runtime (nunca constantes), o custo de tres saidas para um pedido
cuja placa de afinidade (quente) esta' saturada:

* ``migrate``  : save + copia + restore do KV, em s/token medido nas migracoes `warm_v4`
  anteriores DO MESMO PAR (origem->destino);
* ``recompute``: prefill frio no destino, `tokens / prefill_tps` medido do `timings` do
  request-log final daquele backend;
* ``wait``     : esperar a placa quente, estimado pela duracao media observada de um turno
  nela (teto `wait_max_s`).

Fail-closed: par nao declarado em `pairs`, `state_contract` ausente/divergente, pedido ou
sessao privada (`no_kv_persist`), limite de concorrencia ou medida insuficiente => a
migracao nao e' opcao (ou a decisao abstem-se e vale o comportamento legado). Qualquer falha
da migracao escolhida cai no recompute pelo caminho existente (`execute_migration`).

`mode`: ``off`` (padrao; nada muda), ``shadow`` (decide e so' registra no request-log, o
despacho segue o legado), ``on`` (aplica). Config: `units.scheduler.migration_econ` (dict).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any

MODES = ("off", "shadow", "on")
ACTIONS = ("migrate", "recompute", "wait")


@dataclass(frozen=True)
class EconCfg:
    mode: str = "off"
    #: pares DIRECIONAIS declarados compativeis, "origem->destino" (nomes de backend).
    pairs: frozenset[str] = frozenset()
    margin_frac: float = 0.2
    hysteresis_frac: float = 0.1
    max_concurrent: int = 1
    min_samples: int = 3
    ewma_alpha: float = 0.3
    wait_max_s: float = 30.0
    #: prompt_n minimo para uma amostra de prefill valer (turno curto mede latencia, nao taxa).
    min_prefill_tokens: int = 256

    @property
    def active(self) -> bool:
        return self.mode in ("shadow", "on")


def parse_econ(raw: Any) -> EconCfg:
    """Valida o dict da config; erro = ValueError (o boot falha, nunca liga parcial)."""
    if raw in (None, {}):
        return EconCfg()
    if not isinstance(raw, dict):
        raise ValueError("units.scheduler.migration_econ deve ser um mapa")
    known = {"mode", "pairs", "margin_frac", "hysteresis_frac", "max_concurrent",
             "min_samples", "ewma_alpha", "wait_max_s", "min_prefill_tokens"}
    extra = set(raw) - known
    if extra:
        raise ValueError(f"units.scheduler.migration_econ: chaves desconhecidas {sorted(extra)}")
    mode = str(raw.get("mode", "off"))
    if mode not in MODES:
        raise ValueError(f"units.scheduler.migration_econ.mode deve ser um de {MODES}")
    pairs_raw = raw.get("pairs", []) or []
    if not isinstance(pairs_raw, list):
        raise ValueError("units.scheduler.migration_econ.pairs deve ser lista 'origem->destino'")
    pairs = set()
    for p in pairs_raw:
        s = str(p)
        a, sep, b = s.partition("->")
        if not sep or not a.strip() or not b.strip() or a.strip() == b.strip():
            raise ValueError(f"units.scheduler.migration_econ.pairs: par invalido {s!r}")
        pairs.add(f"{a.strip()}->{b.strip()}")

    def num(name, default, lo, hi=math.inf):
        v = raw.get(name, default)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
            raise ValueError(f"units.scheduler.migration_econ.{name} deve ser numero finito")
        if not (lo <= float(v) <= hi):
            raise ValueError(f"units.scheduler.migration_econ.{name} fora de [{lo}, {hi}]")
        return v

    return EconCfg(
        mode=mode, pairs=frozenset(pairs),
        margin_frac=float(num("margin_frac", 0.2, 0.0, 10.0)),
        hysteresis_frac=float(num("hysteresis_frac", 0.1, 0.0, 10.0)),
        max_concurrent=int(num("max_concurrent", 1, 1, 64)),
        min_samples=int(num("min_samples", 3, 1, 1000)),
        ewma_alpha=float(num("ewma_alpha", 0.3, 0.01, 1.0)),
        wait_max_s=float(num("wait_max_s", 30.0, 0.0, 3600.0)),
        min_prefill_tokens=int(num("min_prefill_tokens", 256, 1, 10_000_000)),
    )


@dataclass
class _Ewma:
    value: float = 0.0
    n: int = 0

    def add(self, x: float, alpha: float) -> None:
        self.value = x if self.n == 0 else (alpha * x + (1.0 - alpha) * self.value)
        self.n += 1


@dataclass
class EconDecision:
    action: str            # migrate | recompute | wait
    legacy: str            # o que o despacho atual faria
    reason: str
    tokens: int
    src: str
    dst: str
    costs: dict = field(default_factory=dict)   # s estimados; None = desconhecido; ausente = vedado

    def to_log(self, mode: str) -> dict:
        return {"mode": mode, "action": self.action, "legacy": self.legacy,
                "reason": self.reason, "tokens": int(self.tokens), "src": self.src, "dst": self.dst,
                "costs_s": {k: (None if v is None else round(float(v), 4))
                            for k, v in sorted(self.costs.items())}}


class MigrationEcon:
    """Observador + decisor. So' rotulos e numeros: nenhum texto de prompt entra aqui."""

    def __init__(self, cfg: EconCfg | None = None) -> None:
        self.cfg = cfg or EconCfg()
        self.prefill: dict[str, _Ewma] = {}
        self.turn_s: dict[str, _Ewma] = {}
        self.mig_s_per_tok: dict[str, _Ewma] = {}
        self.contracts: dict[str, dict] = {}
        self.inflight = 0
        self.last: dict[str, str] = {}
        self.counts: dict[str, int] = {}

    # ---- observacao (runtime) ----
    def note_contract(self, backend: str, facts: Any) -> None:
        sc = getattr(facts, "state_contract", None)
        if backend and isinstance(sc, dict) and sc:
            self.contracts[str(backend)] = dict(sc)

    def observe_record(self, record: Any) -> None:
        """Registro final do request-log -> taxa de prefill e duracao do turno do backend."""
        if not self.cfg.active or not isinstance(record, dict):
            return
        backend = record.get("backend")
        t = record.get("timings")
        if not backend or not isinstance(t, dict):
            return
        a = self.cfg.ewma_alpha
        pn, pms = t.get("prompt_n"), t.get("prompt_ms")
        if _num(pn) and _num(pms) and pms > 0 and pn >= self.cfg.min_prefill_tokens:
            self.prefill.setdefault(str(backend), _Ewma()).add(float(pn) / (float(pms) / 1000.0), a)
        tot = (float(pms) if _num(pms) else 0.0) + (float(t["predicted_ms"]) if _num(t.get("predicted_ms")) else 0.0)
        if tot > 0:
            self.turn_s.setdefault(str(backend), _Ewma()).add(tot / 1000.0, a)

    def observe_migration(self, res: Any) -> None:
        """So' `warm_v4` completo vira amostra do par (falha nao mede taxa)."""
        if not self.cfg.active:
            return
        try:
            outcome = getattr(res.outcome, "value", res.outcome)
            plan = res.plan
            toks = int(res.tokens_migrated or 0)
            if outcome != "warm_v4" or toks <= 0 or not plan.source_board or not plan.target_board:
                return
            if plan.source_board == plan.target_board:
                return
            s = float(res.save_s) + float(res.transfer_s) + float(res.restore_s)
            if not math.isfinite(s) or s <= 0:
                return
            key = f"{plan.source_board}->{plan.target_board}"
            self.mig_s_per_tok.setdefault(key, _Ewma()).add(s / toks, self.cfg.ewma_alpha)
        except Exception:
            return

    # ---- decisao ----
    def _measured(self, table: dict, key: str) -> float | None:
        e = table.get(key)
        if e is None or e.n < self.cfg.min_samples:
            return None
        return e.value

    def decide(self, *, session_id: str, tokens: int, src: str, dst: str, waited_s: float,
               legacy: str, private: bool, allow_cold: bool) -> EconDecision:
        cfg = self.cfg
        tokens = max(0, int(tokens or 0))
        costs: dict[str, float | None] = {}
        pair = f"{src}->{dst}"
        why_no_mig = ""
        if private:
            why_no_mig = "private"
        elif pair not in cfg.pairs:
            why_no_mig = "pair_not_declared"
        elif not self.contracts.get(src) or self.contracts.get(src) != self.contracts.get(dst):
            why_no_mig = "state_contract_mismatch"
        elif self.inflight >= cfg.max_concurrent:
            why_no_mig = "concurrency"
        if not why_no_mig:
            spt = self._measured(self.mig_s_per_tok, pair)
            costs["migrate"] = None if spt is None else spt * tokens
        if allow_cold:
            tps = self._measured(self.prefill, dst)
            costs["recompute"] = None if not tps else tokens / tps
        if waited_s < cfg.wait_max_s:
            ts = self._measured(self.turn_s, src)
            costs["wait"] = None if ts is None else ts

        def out(action: str, reason: str) -> EconDecision:
            d = EconDecision(action, legacy, reason, tokens, src, dst, costs)
            self.counts[f"{action}:{reason}"] = self.counts.get(f"{action}:{reason}", 0) + 1
            return d

        # privacidade: o legado `migrate` ja' cai em cold_fallback (no_kv_persist); nunca migra.
        if private and legacy == "migrate":
            return out("recompute" if allow_cold else "wait", "private")
        if legacy not in costs and legacy == "migrate":
            # migracao vetada pelo contrato economico: recomputa (fail-closed) se pode.
            if allow_cold:
                return out("recompute", why_no_mig)
            return out("wait", why_no_mig)
        known = {k: v for k, v in costs.items() if v is not None}
        if any(v is None for v in costs.values()) or legacy not in known:
            return out(legacy, "insufficient_data" + (f":{why_no_mig}" if why_no_mig else ""))
        best = min(known, key=lambda k: (known[k], k != legacy))
        incumbent = self.last.get(session_id, legacy)
        if incumbent not in known:
            incumbent = legacy
        thr = 1.0 + cfg.margin_frac + (cfg.hysteresis_frac if incumbent != legacy else 0.0)
        if best != incumbent and known[best] * thr < known[incumbent]:
            choice, reason = best, "cheaper"
        elif incumbent != legacy and known[incumbent] * (1.0 + cfg.margin_frac) < known[legacy]:
            choice, reason = incumbent, "hysteresis"
        else:
            choice, reason = legacy, "within_margin" if best != legacy else "legacy_cheapest"
        if why_no_mig:
            reason = f"{reason}:{why_no_mig}"
        return out(choice, reason)

    def commit(self, session_id: str, action: str) -> None:
        """Fixa a escolha DESPACHADA da sessao (base da histerese no proximo turno).

        So' o despacho chama: reavaliar o mesmo pedido a cada passada da fila nao pode
        virar histerese de si mesmo."""
        if action not in ACTIONS or not session_id:
            return
        self.last.pop(session_id, None)
        self.last[session_id] = action
        if len(self.last) > 4096:
            self.last.pop(next(iter(self.last)))

    def snapshot(self) -> dict:
        return {
            "mode": self.cfg.mode, "pairs": sorted(self.cfg.pairs), "inflight": self.inflight,
            "prefill_tps": {k: [round(v.value, 2), v.n] for k, v in self.prefill.items()},
            "turn_s": {k: [round(v.value, 4), v.n] for k, v in self.turn_s.items()},
            "migrate_s_per_token": {k: [v.value, v.n] for k, v in self.mig_s_per_tok.items()},
            "decisions": dict(self.counts),
        }


def _num(v: Any) -> bool:
    return type(v) in (int, float) and math.isfinite(float(v)) and float(v) >= 0


def econ_note_contract(sched: Any, backend: str, facts: Any) -> None:
    """Nota o `state_contract` da placa no observador, se o scheduler tiver econ."""
    econ = getattr(sched, "econ", None)
    if econ is not None:
        econ.note_contract(backend, facts)


def econ_observe_migration(sched: Any, res: Any) -> None:
    """Alimenta a taxa observada do par (so' `warm_v4` completo)."""
    econ = getattr(sched, "econ", None)
    if econ is not None:
        econ.observe_migration(res)


async def econ_execute_migration(sched: Any, req: Any, plan: Any, *, record_now: bool,
                                 no_kv_persist: bool) -> tuple[Any, Any]:
    """Aplica a decisao economica no despacho, sem alterar o caminho legado.

    O `inflight` e' contado somente para `warm_v4` escolhida por `on`; qualquer falha
    de `execute_migration` cai no recompute pelo proprio `MigrationMixin`.
    """
    econ_act = (req.econ_decision or {}).get("applied")
    if econ_act == "recompute" and plan.mode == "warm_v4":
        plan = replace(plan, mode="cold_fallback", cold_fallback_reason="econ_recompute")
    econ_slot = econ_act == "migrate" and plan.mode == "warm_v4"
    if econ_slot:
        sched.econ.inflight += 1
    try:
        mig_res = await sched.execute_migration(plan, record_now=record_now,
                                                no_kv_persist=no_kv_persist)
    finally:
        if econ_slot:
            sched.econ.inflight -= 1
    if req.econ_decision is not None:
        req.econ_decision["outcome"] = mig_res.outcome.value
        sched.econ.commit(req.session_id, req.econ_decision.get("action", ""))
    return plan, mig_res


def econ_saturated(sched: Any, q: Any, rec: Any, ab: Any, cands: list, now: float) -> str:
    """Ponto de integracao na fila: placa de afinidade `ab` saturada, `cands` livres.

    Devolve ``legacy`` (off/shadow/erro/sem decisao), ``wait`` ou ``dispatch``.
    Nunca levanta: a decisao economica nao pode custar um turno.
    """
    econ = sched.econ
    if not econ.cfg.active:
        return "legacy"
    try:
        dst = min(cands, key=lambda b: sched._rank_board(b, q.product, q.prompt_tokens, q.max_tokens))
        waited = max(0.0, now - q.enqueued_at)
        legacy = "migrate" if waited >= sched.cfg.migration_saturation_wait_s else "wait"
        private = bool(q.no_kv_persist or getattr(rec, "no_kv_persist", False))
        allow = q.allow_cold_fallback
        if allow is None:
            allow = sched.contract_for(q.product).allow_cold_fallback
        tokens = min(int(q.prompt_tokens or 0), int(getattr(rec, "tokens", 0) or 0))
        d = econ.decide(session_id=q.session_id, tokens=tokens, src=ab.backend, dst=dst.backend,
                        waited_s=waited, legacy=legacy, private=private, allow_cold=bool(allow))
    except Exception:
        return "legacy"
    entry = d.to_log(econ.cfg.mode)
    if econ.cfg.mode != "on":
        q.econ_decision = entry
        return "legacy"
    entry["applied"] = d.action
    q.econ_decision = entry
    return "wait" if d.action == "wait" else "dispatch"
