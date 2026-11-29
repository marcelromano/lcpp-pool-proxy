"""Regra unica de escolha de slot por conversa (P-05/D-02).

Antes desta unificacao a heuristica existia duas vezes — `ContentionHandoff.slot_hint`
(`contention.py`, corrigida na t1843) e `App._low_session_slot` (`app.py`) — com respostas
diferentes para a mesma evidencia: o primeiro caminho aceitava qualquer `reuse > 0` do probe,
o segundo exigia `reuse >= low_session_min_tokens` (8192) e, quando o probe lia os slots e o
prefixo era menor que isso, descartava o probe E o registro interno (`slot_sid`) e caia no
LRU: `id_slot 0,1,0,1,0` e prefill completo do contexto a cada turno (o `prompt_n` de ~10,7k
tokens/turno medido nas MI50, t1843).

O modulo e' puro (sem I/O, sem config): recebe o que o chamador ja' leu e devolve a decisao
com a evidencia que a sustentou. Contrato:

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
   por este backend (sobrevive a restart). O chamador resolve `snapshot_slot` (o
   `origin_slot` do indice); aqui so' se valida que o slot esta livre e que o `slot_sid` deste
   processo nao diz que ele ja' e' de outra sessao.
4. `lru` — sem prova: o slot menos recente, com preferencia opcional por slots sem registro
   (`prefer_untracked`) para nao sobrescrever KV de conversa conhecida.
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
