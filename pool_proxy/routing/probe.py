"""SlotProbe real: afinidade de prefixo via telemetria exp24 do llama-server.

Fluxo por requisicao:
  1. /slots de cada backend (cache curto, timeout baixo; falha/timeout => backend ignorado no probe).
  2. Tokenizacao do prompt renderizado em UM backend com exp24, via
     POST /v1/chat/completions/input_tokens {return_ids:true} (1 chamada) ou, se o endpoint nao
     devolver prefix_hash, POST /apply-template + POST /tokenize {return_ids:true} (2 chamadas).
     O hash vem do servidor (FNV-1a 64 cumulativo por bloco de 256), igual ao do /slots.
     Resultado em LRU por hash do corpo (messages/tools/kwargs).
  3. Para cada slot: prefixo reaproveitavel (ver `usable_prefix`). Backend = melhor slot.

Regra de prefixo utilizavel (modelo hibrido, doc 21 sec. 10.2):
  k      = blocos iniciais iguais entre prefix_hash do pedido e do slot; base = k * block.
  - Se o pedido ESTENDE todo o cache do slot (todos os blocos completos do slot iguais, o slot tem
    >= 1 bloco e n_prompt >= n_cached_tokens): usa n_cached_tokens (estado vivo; a cauda parcial
    apos o ultimo bloco nao e verificavel por hash e e assumida igual).
  - Senao: usable = base; se n_checkpoints > 0, usable = min(base, ckpt_pos_max + 1)
    (so ha estado restauravel ate o ultimo checkpoint; sem checkpoint valido => 0).
  - Sempre limitado a n_prompt - 1 (o servidor reprocessa ao menos 1 token).
  Com has_media o hash cobre so o texto: a estimativa e do trecho de texto.

Modo (t2761): tudo acima e' o **modo exato**, e ele so' roda com `probe_prefix_hash_exact: true`
no Settings. Default `false`: mesmo com o engine publicando `prefix_hash` (patch exp24 +
`LLAMA_EXP24_PREFIX_HASH=1`), a placa entra no probe como "sem exp24" — a contagem exata de tokens
continua (t1393), a afinidade por hash nao. Publicar o hash no engine nunca troca o modo do pool
sozinho; a troca e' uma decisao explicita (t2718 §5, t2761).

F-1015: quando o engine exp24 tambem roda com `--prefix-share`, cada linha do `/slots` traz
`n_prefix_shared` — os tokens do ULTIMO pedido daquele slot obtidos por compartilhamento (t2774),
nao uma medida do pedido que o pool esta admitindo agora. O probe guarda esse contador APENAS
do slot que `pick_prefix_slot` escolheu e o request-log o publica como `prefix_share_tokens`
com a mesma origem: e' um snapshot do `/slots` (inclusive do cache de TTL), nao um efeito do
turno corrente. Sem modo exato, sem campo ou sem slot escolhido o valor fica `None`; `0` so'
entra quando a engine publicou zero. O contador NAO participa da escolha de rota/slot nem e'
derivado de `kv_capacity`, `cache_n`, `prefix_reusable_tokens` ou tamanho do prompt.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Sequence

from ..engine import INPUT_TOKENS, EngineClient, EngineFail
from ..strata import token_count
from .slotselect import pick_prefix_slot

log = logging.getLogger("pool_proxy.probe")

TEMPLATE_KEYS = ("messages", "tools", "tool_choice", "chat_template_kwargs")


@dataclass
class Affinity:
    reuse: int = 0
    slot: int | None = None
    # t2774: livro-caixa de celulas do slot escolhido (`/slots` -> `kv_capacity`). `exclusive` sao as
    # celulas que so' este slot segura (custo de VRAM do prefixo dele); `shared` sao as que ele divide
    # com outro slot (prefixo compartilhado no KV unificado, custo zero). 0/0 = engine sem o campo.
    exclusive_cells: int = 0
    shared_cells: int = 0
    # F-1015: `n_prefix_shared` do MESMO slot escolhido, lido do `/slots` (t2774: tokens do ULTIMO
    # pedido obtidos por compartilhamento). Nao e' o pedido atual nem e' inferido das celulas
    # compartilhadas: e' o contador publicado, com o mesmo rigor de `_set_count` do request-log.
    # None = campo ausente/invalido ou nenhum slot escolhido; 0 = zero medido naquele slot.
    prefix_share_tokens: int | None = None


@dataclass
class ProbeResult:
    prompt_tokens: int | None = None
    backends: dict[str, Affinity] = field(default_factory=dict)   # so backends que responderam (exp24)


def usable_prefix(slot: dict, req_hash: list[str], n_prompt: int, block: int = 256) -> int:
    sh = slot.get("prefix_hash") or []
    k = 0
    for a, b in zip(sh, req_hash):
        if a != b:
            break
        k += 1
    base = k * block
    n_cached = int(slot.get("n_cached_tokens") or 0)
    if sh and k == len(sh) and n_prompt >= n_cached:
        usable = n_cached
    else:
        usable = base
        if int(slot.get("n_checkpoints") or 0) > 0:
            usable = min(base, max(0, int(slot.get("ckpt_pos_max", -1)) + 1))
    return max(0, min(usable, n_prompt - 1))


def prefix_share_count(value) -> int | None:
    """Contador `n_prefix_shared` de UMA linha do `/slots`, sem inferencia.

    O fork exp24 com `--prefix-share` publica por slot os tokens do ULTIMO pedido obtidos
    por compartilhamento (t2774). Aqui so' o inteiro nao negativo publicado e' aceito:
    bool, texto (mesmo numerico), float, negativo, valor acima do teto do request-log e
    campo ausente viram `None` — nunca um zero inventado. O pool nao transforma
    `kv_capacity`, `cache_n`, `prefix_reusable_tokens` ou tamanho do prompt neste numero.
    """
    if type(value) is int and 0 <= value <= 2**31 - 1:
        return value
    return None


def slot_cells(slot: dict, strata_compat: bool = False) -> tuple[int, int]:
    """(exclusive_cells, shared_cells) de um slot do `/slots`; (0, 0) quando o engine nao publica.

    O engine publica `kv_capacity.seq_cells` (todas as celulas do prefixo do slot) e
    `seq_exclusive_cells` (as que so' ele segura, `llama-kv-cells.h::get_seq_capacity`). A diferenca e'
    o que o slot divide com outro — no KV unificado com `--prefix-share` e' prefixo compartilhado de
    fato (mesmas celulas, dois donos), e por isso nao custa VRAM nova. Com `strata_compat` (flag
    `slotops_strata_compat`), `known:false` zera as celulas; OFF mantem o comportamento base.
    """
    cap = slot.get("kv_capacity") or {}
    if not isinstance(cap, dict):
        return 0, 0
    if strata_compat and cap.get("known") is False:
        return 0, 0
    try:
        seq = int(cap.get("seq_cells") or 0)
        exc = int(cap.get("seq_exclusive_cells") or 0)
    except (TypeError, ValueError):
        return 0, 0
    if seq <= 0:
        return 0, 0
    exc = max(0, min(exc, seq))
    return exc, seq - exc


class ServerSlotProbe:
    """Sonda de prefixo. O socket e' do `EngineClient` (S19) — aqui so' a decisao."""

    def __init__(self, settings) -> None:
        self.s = settings
        self.engine: EngineClient | None = None
        self.metrics = None
        self.caps: dict[str, bool] = {}            # nome -> modo exato ATIVO (exp24 E flag ligada)
        self._cap_checked: dict[str, float] = {}
        self._slots_cache: dict[str, tuple[float, list]] = {}
        self._slots_tasks: dict[str, asyncio.Task] = {}
        self._tok_cache: OrderedDict[str, dict] = OrderedDict()
        self._tok_mode: dict[str, str] = {}        # nome -> "input_tokens" | "apply_tokenize"

    def attach(self, engine: EngineClient, metrics) -> None:
        self.engine, self.metrics = engine, metrics

    def _target(self, st):
        return self.engine.target(st)

    # ---- util ------------------------------------------------------------
    def _obs(self, stage: str, t0: float, backend: str = "", err: bool = False) -> None:
        if self.metrics:
            self.metrics.probe(stage, time.monotonic() - t0, backend, err)

    # ---- /slots ----------------------------------------------------------
    def exact_enabled(self) -> bool:
        """t2761: o modo exato por `prefix_hash` esta liberado nesta configuracao?

        `False` (default) = o pool nao usa `prefix_hash` nem quando o engine o publica; a placa e'
        tratada como "sem exp24". A leitura de `/slots` continua acontecendo (a capability e'
        re-testada a cada `probe_recheck_s`), entao ligar a flag numa recarga basta.
        """
        return bool(getattr(self.s, "probe_prefix_hash_exact", False))

    def _exact_cap(self, has_exp24: bool) -> bool:
        """Capability efetiva: o engine publica o hash **e** o operador liberou o modo exato."""
        return bool(has_exp24) and self.exact_enabled()

    async def _fetch_slots(self, st) -> list | None:
        name, t0 = st.cfg.name, time.monotonic()
        cap = await self.engine.capability(self._target(st), timeout=self.s.probe_slots_timeout_s)
        if not cap.known:                 # timeout/erro: ignora no probe, nao altera a capability conhecida
            self._obs("slots", t0, name, err=True)
            return None
        self._obs("slots", t0, name)
        if not cap.ok:                    # HTTP != 200: a placa nao expoe exp24 agora
            self.caps[name], self._cap_checked[name] = False, time.monotonic()
            return None
        exact = self._exact_cap(cap.has_exp24)
        self.caps[name], self._cap_checked[name] = exact, time.monotonic()
        if not exact:
            # duas causas, mesma consequencia: sem patch no engine, ou patch publicado mas o
            # modo exato desligado no pool (t2761). O hash nao e' guardado de proposito.
            return None
        self._slots_cache[name] = (time.monotonic(), cap.slots)
        return cap.slots

    async def slots(self, st) -> list | None:
        name = st.cfg.name
        if self.caps.get(name) is False and \
                time.monotonic() - self._cap_checked.get(name, 0) < self.s.probe_recheck_s:
            return None
        hit = self._slots_cache.get(name)
        if hit and time.monotonic() - hit[0] < self.s.probe_slots_ttl_s:
            return hit[1]
        task = self._slots_tasks.get(name)
        if task is None or task.done():
            task = asyncio.create_task(self._fetch_slots(st))
            self._slots_tasks[name] = task
        return await asyncio.shield(task)

    async def detect(self, backends: Sequence[Any]) -> None:
        await asyncio.gather(*(self.slots(st) for st in backends if not st.cfg.overflow),
                             return_exceptions=True)

    # ---- tokenizacao -----------------------------------------------------
    async def _tokenize(self, st, body: dict) -> dict | None:
        """Contagem (e, se o engine expuser exp24, hash) do prompt renderizado.

        `n` volta sempre que o engine responde a contagem, MESMO SEM prefix_hash: e o numero exato de tokens
        do prompt e substitui a estimativa chars/chars_per_token na admissao (t1393).
        `hash` so' volta no modo exato (`probe_prefix_hash_exact`, t2761); sem ele o reuso de prefixo
        por hash fica indisponivel e a rota cai no espelho local, como numa placa sem o patch.
        `hash` None => sem dado de reuso de prefixo; so a contagem e utilizavel.
        """
        tb = {k: body[k] for k in TEMPLATE_KEYS if k in body}
        key = hashlib.sha256(json.dumps(tb, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        if key in self._tok_cache:
            self._tok_cache.move_to_end(key)
            return self._tok_cache[key]
        name, t0, res = st.cfg.name, time.monotonic(), None
        to = self.s.probe_tokenize_timeout_s
        target = self._target(st)
        exact = self.exact_enabled()      # t2761: sem a flag o hash nao entra (contagem sim)
        strata = bool(getattr(st.cfg, "strata_dialect", False))
        try:
            if strata and self._tok_mode.get(name) == "strata_tokenize":
                d = await self.engine.tokenize(target, tb, timeout=to)
                n = token_count(d)
                if n > 0:
                    res = {"n": n, "hash": d.get("prefix_hash") if exact else None,
                           "block": int(d.get("prefix_hash_block", 256) or 256)}
            elif self._tok_mode.get(name) != "apply_tokenize":
                reply = await self.engine.request(target, "POST", INPUT_TOKENS,
                                                  json_body={**tb, "return_ids": True},
                                                  timeout=to, parse="maybe")
                d = reply.data if reply.status == 200 else None
                n = int(d.get("input_tokens") or len(d.get("ids") or [])) if isinstance(d, dict) else 0
                if n > 0:
                    self._tok_mode[name] = "input_tokens"
                    res = {"n": n, "hash": d.get("prefix_hash") if exact else None,
                           "block": int(d.get("prefix_hash_block", 256) or 256)}
                else:
                    self._tok_mode[name] = "apply_tokenize"
            if res is None and not (strata and self._tok_mode.get(name) == "strata_tokenize"):
                try:
                    a = await self.engine.apply_template(target, tb, timeout=to)
                except EngineFail as exc:
                    if not (strata and exc.status == 404):
                        raise
                    d = await self.engine.tokenize(target, tb, timeout=to)
                    n = token_count(d)
                    if n > 0:
                        self._tok_mode[name] = "strata_tokenize"
                        res = {"n": n, "hash": d.get("prefix_hash") if exact else None,
                               "block": int(d.get("prefix_hash_block", 256) or 256)}
                else:
                    if isinstance(a.get("prompt"), str):
                        # mesma tokenizacao do chat: add_special=true, parse_special=true
                        d = await self.engine.tokenize(target, {
                            "content": a["prompt"], "add_special": True,
                            "parse_special": True, "return_ids": True}, timeout=to)
                        if isinstance(d, dict):
                            ids = d.get("ids") or d.get("tokens") or []
                            n = int(d.get("n_tokens") or len(ids) or 0)
                            if n > 0:
                                res = {"n": n, "hash": d.get("prefix_hash") if exact else None,
                                       "block": int(d.get("prefix_hash_block", 256) or 256)}
        except EngineFail:
            self._obs("tokenize", t0, name, err=True)
            return None
        self._obs("tokenize", t0, name, err=res is None)
        if res is not None:
            self._tok_cache[key] = res
            while len(self._tok_cache) > self.s.probe_cache_size:
                self._tok_cache.popitem(last=False)
        return res

    # ---- API -------------------------------------------------------------
    async def analyze(self, backends: Sequence[Any], body: dict) -> ProbeResult:
        out = ProbeResult()
        cands = [st for st in backends if not st.cfg.overflow and st.healthy]
        if not cands or self.engine is None:
            return out
        got = await asyncio.gather(*(self.slots(st) for st in cands), return_exceptions=True)
        live = [(st, s) for st, s in zip(cands, got) if isinstance(s, list) and self.caps.get(st.cfg.name)]
        # A contagem exata de tokens NAO depende de exp24: sem backend "live" (nenhum expoe prefix_hash,
        # ou o modo exato esta desligado — t2761) ainda tokenizamos um candidato, senao a admissao fica
        # presa na estimativa chars/chars_per_token (t1393).
        tok = None
        for st in ([st for st, _ in live] or cands):   # um backend basta (mesmo modelo/tokenizador)
            tok = await self._tokenize(st, body)
            if tok:
                break
        if not tok:
            return out
        out.prompt_tokens = tok["n"]
        for st, slots in live:
            rows = []
            for sl in slots:
                if not isinstance(sl, dict):
                    continue
                exc, shared = slot_cells(sl, strata_compat=bool(
                    getattr(st.cfg, "slotops_strata_compat", False)))
                rows.append({
                    "slot": sl.get("id"),
                    "reuse": usable_prefix(sl, tok.get("hash") or [], tok["n"], int(tok["block"])),
                    "busy": bool(sl.get("is_processing")),
                    "exclusive_cells": exc,
                    "shared_cells": shared,
                    # F-1015: so' o contador da linha; a escolha de slot continua sendo a de
                    # `pick_prefix_slot`, que NAO le este campo (nenhuma rota e' alterada).
                    "prefix_share_tokens": prefix_share_count(sl.get("n_prefix_shared")),
                })
            pick = pick_prefix_slot(rows)
            out.backends[st.cfg.name] = (Affinity(pick["reuse"], pick["slot"],
                                                  pick["exclusive_cells"], pick["shared_cells"],
                                                  pick["prefix_share_tokens"])
                                         if pick else Affinity())
        return out

    async def find_owner(self, backends, messages):
        r = await self.analyze(backends, {"messages": messages})
        best = max(r.backends.items(), key=lambda kv: kv[1].reuse, default=None)
        return best[0] if best and best[1].reuse > 0 else None
