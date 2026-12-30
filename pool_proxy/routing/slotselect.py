"""Dono unico da escolha de slot por conversa (RESTRUCTURE §4 S17; era `slot_affinity`).

Antes desta unificacao a heuristica existia duas vezes — `ContentionHandoff.slot_hint`
(`contention.py`, corrigida na t1843) e `App._low_session_slot` (`app.py`) — com respostas
diferentes para a mesma evidencia: o primeiro caminho aceitava qualquer `reuse > 0` do probe,
o segundo exigia `reuse >= low_session_min_tokens` (8192) e, quando o probe lia os slots e o
prefixo era menor que isso, descartava o probe E o registro interno (`slot_sid`) e caia no
LRU: `id_slot 0,1,0,1,0` e prefill completo do contexto a cada turno (o `prompt_n` de ~10,7k
tokens/turno medido nas backend-e, t1843).

O modulo e' puro (sem I/O, sem config, sem relogio): recebe o que o chamador ja' leu e devolve
a decisao com a evidencia que a sustentou. Contrato:

    escolha = choose_slot(free, name=..., info=..., sid=..., slot_sid=..., slot_used=...,
                          snapshot_slot=..., allow_lru=True)
    escolha.slot, escolha.source   # "probe" | "tracking" | "snapshot" | "lru" | "none"

Ordem da prova (a mesma para os dois caminhos):

1. `probe` — `/slots` do motor e' a verdade quando leu os slots deste backend e viu prefixo
   reaproveitavel ali (`info.reuse[name] > 0`, `info.slot[name]`). Qualquer prefixo serve: o
   limiar de `low_session_min_tokens` vale para salvar/restaurar snapshot, nao para o KV
   residente.
2. `tracking` — `slot_sid` do proxy: quais slots ESTE processo fixou e para qual sessao. Vale
   menos que o probe: se o probe leu os slots deste backend e NAO viu o prefixo, o registro
   esta velho.
3. `snapshot` — indice de sessoes: ultimo snapshot publicado no formato desta conversa, salvo
   por este backend (sobrevive a restart). `choose_for` resolve `snapshot_slot` (o
   `origin_slot` do indice); aqui so' se valida que o slot esta livre e que o `slot_sid` deste
   processo nao diz que ele ja' e' de outra sessao.
4. `lru` — sem prova: o slot menos recente, com preferencia opcional por slots sem registro
   (`prefer_untracked`) para nao sobrescrever KV de conversa conhecida.

Quem chama: `ContentionHandoff.slot_hint` (primeiro plano, via `choose_for`) e
`LowBandMixin._low_session_slot` (faixa low, via `choose_for`). Os dois **nao** chamam
`choose_slot` direto: a coleta da evidencia (slots livres, `sid`, `slot_sid`, ultimo snapshot)
e' a parte que divergiu na t1843, entao ela tambem mora aqui. O teste de contrato
(`tests/test_t2509_slotselect.py`) fixa a ordem e exige que os dois chamadores concordem para a
mesma evidencia.
"""
from __future__ import annotations

from dataclasses import dataclass

PROBE = "probe"
TRACKING = "tracking"
SNAPSHOT = "snapshot"
LRU = "lru"
NONE = "none"


@dataclass(frozen=True, slots=True)
class SlotChoice:
    slot: int | None
    source: str


def lru_slot(free, slot_used=None, *, tracked=(), prefer_untracked: bool = False) -> int:
    """Slot menos recente. `prefer_untracked` desempata por slots sem `slot_sid`."""
    used = slot_used or {}
    if prefer_untracked:
        return min(free, key=lambda k: (k in tracked, used.get(k, 0), k))
    return min(free, key=lambda k: (used.get(k, 0), k))


def choose_slot(free, *, name: str, info, sid: str | None, slot_sid=None, slot_used=None,
                snapshot_slot: int | None = None, sticky: bool = True,
                allow_lru: bool = False, prefer_untracked: bool = False) -> SlotChoice:
    """Slot que esta conversa deve ocupar neste backend (ver a ordem no docstring do modulo)."""
    free = list(free)
    if not free:
        return SlotChoice(None, NONE)
    slot_sid = slot_sid if slot_sid is not None else {}
    if not sticky:
        if allow_lru:
            return SlotChoice(lru_slot(free, slot_used, tracked=slot_sid,
                                       prefer_untracked=prefer_untracked), LRU)
        return SlotChoice(None, NONE)
    probed = name in info.reuse
    reuse = info.reuse.get(name, 0) or 0
    seen = info.slot.get(name)
    if seen is not None and seen in free and reuse > 0:
        return SlotChoice(seen, PROBE)
    if sid is not None:
        mine = [k for k in free if slot_sid.get(k) == sid]
        if mine and not (probed and reuse <= 0):
            return SlotChoice(min(mine), TRACKING)
        if snapshot_slot is not None and snapshot_slot in free and snapshot_slot not in slot_sid:
            return SlotChoice(snapshot_slot, SNAPSHOT)
    if allow_lru:
        return SlotChoice(lru_slot(free, slot_used, tracked=slot_sid,
                                   prefer_untracked=prefer_untracked), LRU)
    return SlotChoice(None, NONE)


def pick_prefix_slot(rows) -> dict | None:
    """Slot com o MAIOR prefixo util de um backend (t2774: "a celula com maior prefixo util").

    Entrada: uma linha por slot lida do `/slots` (dicts com `slot`, `reuse`, `busy`,
    `exclusive_cells`, `shared_cells` — ver `probe.slot_cells`). Saida: a linha escolhida, ou `None`
    quando nenhum slot tem prefixo reaproveitavel (`reuse == 0`).

    A ordem da prova (pura, sem I/O):

    1. **maior `reuse`** — prefixo util em tokens (a regra do `usable_prefix`, t2761/t1393). Nao e'
       "o primeiro slot que tem alguma coisa": um slot com 8 192 tokens uteis vence um com 256, mesmo
       que o segundo venha antes na lista.
    2. **slot livre** — empate em `reuse` e' desempatado pelo slot nao estar processando (o pool
       injeta `id_slot`; mandar para um slot ocupado transforma o hit em espera).
    3. **prefixo ja' compartilhado** — empate em (1, 2) e' desempatado por `exclusive_cells / reuse`
       crescente: o prefixo que o slot divide com outro (`shared_cells > 0`, KV unificado com
       `--prefix-share`) nao aloca VRAM nova, entao e' a celula mais barata para o mesmo prefixo.
       Sem `kv_capacity` no `/slots` (engine antigo) as duas colunas sao 0 e o desempate nao age.
    4. **id** — deterministico.
    """
    best = None
    for row in rows or ():
        if not isinstance(row, dict):
            continue
        reuse = int(row.get("reuse") or 0)
        if reuse <= 0:
            continue
        key = (-reuse,
               1 if row.get("busy") else 0,
               _cell_cost(row, reuse),
               int(row.get("slot") if row.get("slot") is not None else 1 << 30))
        if best is None or key < best[0]:
            best = (key, row)
    return best[1] if best else None


def _cell_cost(row, reuse: int) -> float:
    """Celulas exclusivas por token de prefixo util: menor = prefixo mais barato em VRAM."""
    exc = int(row.get("exclusive_cells") or 0)
    if reuse <= 0 or exc < 0:
        return 0.0
    return exc / float(reuse)


def available_slots(st) -> list[int]:
    """Slots fisicos sem posse neste instante (`slot_busy` do board)."""
    return [k for k in range(st.cfg.np) if k not in st.slot_busy]


def snapshot_slot_of(sessions, info, backend: str) -> int | None:
    """Slot de origem do ultimo snapshot desta conversa **nesta** placa (ou None).

    O indice de sessoes (`LowSessions.lookup`) guarda `origin_slot = (backend, slot)`; o slot
    so' vale para a placa que gravou o snapshot (restaurar num slot livre de OUTRA placa e'
    outra pergunta, e o `restore_into` cuida dela).
    """
    if sessions is None:
        return None
    entry = sessions.lookup(info)
    if entry and entry.get("origin") == backend:
        return (entry.get("origin_slot") or (None, None))[1]
    return None


def choose_for(app, st, info, *, sid=None, free=None, allow_lru: bool = False,
               prefer_untracked: bool = False, sticky: bool = True) -> SlotChoice:
    """Decisao de slot com a evidencia ja' resolvida — a entrada dos dois caminhos.

    `app` e' duck-typed (so' `app.sessions` e' lido); `sid` explicito evita tokenizar duas
    vezes no chamador low, que ja' tem o `sid` da sessao em maos. `free` explicito devolve a
    escolha sobre o conjunto que o chamador reservou (o low ja' esperou por ele).
    """
    free = available_slots(st) if free is None else list(free)
    sessions = getattr(app, "sessions", None)
    if sid is None and sessions is not None:
        sid = sessions.sid(info)
    snapshot_slot = snapshot_slot_of(sessions, info, st.cfg.name) if sid is not None else None
    return choose_slot(free, name=st.cfg.name, info=info, sid=sid, slot_sid=st.slot_sid,
                       slot_used=st.slot_used, snapshot_slot=snapshot_slot, sticky=sticky,
                       allow_lru=allow_lru, prefer_untracked=prefer_untracked)
