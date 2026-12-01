"""S17 (RESTRUCTURE §4 onda 4) — um dono so' para a escolha de slot por conversa.

O que este teste fixa (o defeito que a onda 4 existe para impedir):

1. **a ordem da prova** do dono unico (`routing/slotselect.py`): `probe` > `tracking` >
   `snapshot` > `lru`, com `sticky`/`allow_lru`/`prefer_untracked` valendo exatamente como
   antes da unificacao (comportamento identico, t1843/t1890);
2. **a coleta da evidencia tambem tem dono**: `choose_for` produz a MESMA decisao que
   `choose_slot` com a mesma evidencia — se alguem acrescentar uma regra no wrapper, isto
   falha;
3. **os dois chamadores concordam**: `ContentionHandoff.slot_hint` (primeiro plano) e o
   caminho low chegam a mesma decisao para a mesma evidencia. Antes da t1890 as duas copias
   divergiam (`reuse >= low_session_min_tokens`) e o LRU alternava `0,1,0,1,0` (t1843);
   aqui a propriedade e' exaustiva sobre um espaco pequeno de evidencia;
4. **um dono so'**: `choose_slot`/`lru_slot`/`choose_for` sao definidos apenas em
   `routing/slotselect.py`, e `contention.py`/`routing/lowband.py` chamam `choose_for` (nao
   reimplementam a regra). Um segundo dono volta a falhar aqui.
"""
from __future__ import annotations

import ast
import itertools
from pathlib import Path
from types import SimpleNamespace

import pytest

from pool_proxy.contention import ContentionHandoff
from pool_proxy.routing import slotselect
from pool_proxy.routing.request_info import RequestInfo

PKG = Path(__file__).resolve().parent.parent / "pool_proxy"


def _info(reuse=None, slot=None) -> RequestInfo:
    info = RequestInfo.from_body(
        {"model": "pool", "messages": [{"role": "user", "content": "oi"}]},
        SimpleNamespace(chars_per_token=3.5, image_tokens=1000, default_max_tokens=512),
    )
    info.reuse = dict(reuse or {})
    info.slot = dict(slot or {})
    return info


def _st(*, np=3, busy=(), slot_sid=None, slot_used=None):
    return SimpleNamespace(cfg=SimpleNamespace(np=np, name="b"),
                           slot_busy=set(busy), slot_sid=dict(slot_sid or {}),
                           slot_used=dict(slot_used or {}))


class _Sessions:
    """Indice de sessoes minimo: so' o `lookup` que o dono le'."""

    def __init__(self, entry=None, sid="s1"):
        self.entry = entry
        self._sid = sid

    def sid(self, _info):
        return self._sid

    def lookup(self, _info):
        return self.entry


def _app(entry=None):
    settings = SimpleNamespace(contention_handoff=False, contention_disable_file="",
                              contention_slot_sticky=True)
    return SimpleNamespace(cfg=SimpleNamespace(settings=settings),
                           sessions=_Sessions(entry))


# ---------------------------------------------------------------------------
# 1. a ordem da prova (contrato do dono)
# ---------------------------------------------------------------------------


def test_probe_vence_qualquer_prefixo_reaproveitavel():
    info = _info(reuse={"b": 1}, slot={"b": 2})
    choice = slotselect.choose_slot([0, 1, 2], name="b", info=info, sid="s1",
                                    slot_sid={0: "s1"}, slot_used={0: 9},
                                    snapshot_slot=1, allow_lru=True)
    assert choice == slotselect.SlotChoice(2, slotselect.PROBE)


def test_sem_leitura_do_probe_o_registro_interno_decide():
    info = _info()                       # probe nao leu esta placa: sem chave em `reuse`
    choice = slotselect.choose_slot([0, 1, 2], name="b", info=info, sid="s1",
                                    slot_sid={1: "s1"}, slot_used={1: 5}, allow_lru=True)
    assert choice == slotselect.SlotChoice(1, slotselect.TRACKING)


def test_probe_lido_sem_prefixo_invalida_o_tracking_velho():
    """Probe leu os slots desta placa e nao viu prefixo: o registro local esta velho."""
    info = _info(reuse={"b": 0}, slot={"b": None})
    choice = slotselect.choose_slot([0, 1], name="b", info=info, sid="s1",
                                    slot_sid={1: "s1"}, slot_used={1: 5},
                                    snapshot_slot=0, allow_lru=True)
    assert choice == slotselect.SlotChoice(0, slotselect.SNAPSHOT)


def test_snapshot_nao_toma_slot_de_outra_sessao():
    choice = slotselect.choose_slot([0], name="b", info=_info(), sid="s1",
                                    slot_sid={0: "outra"}, snapshot_slot=0, allow_lru=True)
    assert choice.source == slotselect.LRU


def test_lru_usa_o_menos_recente_e_prefere_sem_registro():
    used = {0: 9, 1: 1}
    assert slotselect.lru_slot([0, 1], used) == 1
    # `prefer_untracked` (caminho low): slot 0 tem registro, 1 nao — 1 vence o LRU puro
    assert slotselect.lru_slot([0, 1], used, tracked={0: "s1"}, prefer_untracked=True) == 1
    assert slotselect.lru_slot([0, 1], {0: 1, 1: 9}, tracked={0: "x"},
                               prefer_untracked=True) == 1


def test_sem_slot_livre_ou_sem_lru_devolve_none():
    assert slotselect.choose_slot([], name="b", info=_info(), sid="s1").source == slotselect.NONE
    assert slotselect.choose_slot([0], name="b", info=_info(), sid="s1").source == slotselect.NONE
    assert slotselect.choose_slot([0], name="b", info=_info(), sid="s1",
                                  sticky=False, allow_lru=True).source == slotselect.LRU
    assert slotselect.choose_slot([0], name="b", info=_info(), sid="s1",
                                  sticky=False).source == slotselect.NONE


# ---------------------------------------------------------------------------
# 2. a coleta da evidencia (choose_for) nao acrescenta regra
# ---------------------------------------------------------------------------

_COMBOS = list(itertools.product(
    (0, 3),                      # reuse do probe
    (None, 0, 1),                # slot visto no probe
    (None, "s1", "outra"),       # slot_sid do slot 0
    (None, 1),                   # snapshot_slot
    (False, True),               # allow_lru
    (False, True),               # sticky
))


@pytest.mark.parametrize("reuse,seen,tracked,snapshot_slot,allow_lru,sticky", _COMBOS)
def test_choose_for_e_o_mesmo_contrato_de_choose_slot(reuse, seen, tracked,
                                                      snapshot_slot, allow_lru, sticky):
    entry = ({"origin": "b", "origin_slot": ["b", snapshot_slot]}
             if snapshot_slot is not None else None)
    info = _info(reuse={"b": reuse}, slot={"b": seen})
    st = _st(slot_sid={0: tracked} if tracked else {}, slot_used={0: 7})
    got = slotselect.choose_for(_app(entry), st, info, sid="s1", free=[0, 1],
                                allow_lru=allow_lru, sticky=sticky)
    want = slotselect.choose_slot([0, 1], name="b", info=info, sid="s1",
                                  slot_sid=st.slot_sid, slot_used=st.slot_used,
                                  snapshot_slot=snapshot_slot,
                                  sticky=sticky, allow_lru=allow_lru)
    assert got == want


def test_choose_for_resolve_o_snapshot_do_indice_so_da_placa_de_origem():
    entry = {"origin": "b", "origin_slot": ["b", 1]}
    assert slotselect.snapshot_slot_of(_Sessions(entry), _info(), "b") == 1
    assert slotselect.snapshot_slot_of(_Sessions(entry), _info(), "outra") is None
    assert slotselect.snapshot_slot_of(None, _info(), "b") is None


# ---------------------------------------------------------------------------
# 3. os dois chamadores concordam (a propriedade da onda 4)
# ---------------------------------------------------------------------------

_FG_LOW = list(itertools.product(
    (0, 1),                      # reuse do probe
    (None, 0, 1),                # slot visto no probe
    ({}, {0: "s1"}, {1: "s1"}),  # slot_sid
    (None, 0, 1),                # snapshot_slot em b
    (None, "outra"),             # slot_sid do slot 1 (conflito)
))


@pytest.mark.parametrize("reuse,seen,tracked,snapshot_slot,conflict", _FG_LOW)
def test_primeiro_plano_e_faixa_low_concordam(reuse, seen, tracked, snapshot_slot, conflict):
    entry = ({"origin": "b", "origin_slot": ["b", snapshot_slot]}
             if snapshot_slot is not None else None)
    app = _app(entry)
    info = _info(reuse={"b": reuse}, slot={"b": seen})
    slot_sid = dict(tracked)
    if conflict:
        slot_sid[1] = conflict
    st = _st(slot_sid=slot_sid, slot_used={0: 3, 1: 1})

    # primeiro plano: `ContentionHandoff.slot_hint` (o chamador real, sem HTTP)
    fg = ContentionHandoff(app).slot_hint(st, info)
    # faixa low: a mesma entrada, com os argumentos documentados do caminho low
    low = slotselect.choose_for(app, st, info, sid="s1", allow_lru=True,
                               prefer_untracked=True)
    # o dono (mesma evidencia, opcoes do primeiro plano)
    owner = slotselect.choose_for(app, st, info, sid="s1")
    assert fg == owner.slot
    assert low.slot is not None
    # a ORDEM nunca discorda: quando o primeiro plano tem prova, o low escolhe o mesmo slot
    if owner.source in (slotselect.PROBE, slotselect.TRACKING, slotselect.SNAPSHOT):
        assert low.slot == owner.slot
        assert low.source == owner.source
    else:
        assert low.source == slotselect.LRU


# ---------------------------------------------------------------------------
# 4. um dono so'
# ---------------------------------------------------------------------------


def _defs_and_calls(path: Path):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    defs, calls = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            defs.add(node.name)
        elif isinstance(node, ast.Call):
            fn = node.func
            name = fn.id if isinstance(fn, ast.Name) else (
                fn.attr if isinstance(fn, ast.Attribute) else None)
            if name:
                calls.add(name)
    return defs, calls


def test_so_o_dono_define_a_regra():
    donos = {"choose_slot", "lru_slot", "choose_for", "available_slots", "snapshot_slot_of"}
    definindo = {}
    for path in sorted(PKG.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        defs, _ = _defs_and_calls(path)
        for name in donos & defs:
            definindo.setdefault(name, []).append(path.relative_to(PKG).as_posix())
    assert definindo == {name: ["routing/slotselect.py"] for name in donos}, definindo


def test_os_dois_chamadores_usam_o_mesmo_dono():
    for rel in ("contention.py", "routing/lowband.py"):
        _defs, calls = _defs_and_calls(PKG / rel)
        assert "choose_for" in calls, f"{rel} nao usa o dono unico (routing/slotselect.py)"
