"""t2511 #2 — cache curto do `/slots` no piso de park (sugestao #2 da t2509).

O piso de park (`virtual_slots.min_park_tokens`) le' o `/slots` da placa da vitima para
comparar o KV **real** com o piso (t2509 #2). Num lote de admissions seguidas — o canario
G4b com rotatividade de one-shots — isso era **uma leitura por despejo** para decidir sobre
vitimas que a mesma leitura ja' descrevia: N RTTs contra a engine no caminho quente.

Aqui a leitura vale por `settings.probe_slots_ttl_s` (1,5 s, o mesmo numero que o
`ServerSlotProbe` usa no `/slots` do caminho quente) e **por placa**. O que este teste fixa:

1. dois despejos dentro do TTL = **uma** leitura;
2. passou o TTL = leitura nova (nunca decide por dado velho indefinidamente);
3. leitura ilegivel (`None`) **nao** e' cacheada: "nao sei" se tenta de novo;
4. qualquer escrita nossa no slot (`park`/`discard`) derruba o cache daquela placa;
5. `probe_slots_ttl_s: 0` desliga o cache (rollback sem trocar o binario);
6. placa diferente tem cache proprio;
7. com `min_park_tokens: 0` o `/slots` nem e' lido (comportamento do t2503 preservado).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, os.path.dirname(__file__))

from test_r0_scheduler import FakeClock, FakeParkAndTransport, FakeProbe, make_scheduler_cfg, set_v4_facts  # noqa: E402
from test_t2155_vault import _healthy  # noqa: E402

from pool_proxy.obs.metrics import Metrics  # noqa: E402
from pool_proxy.scheduler import GlobalScheduler  # noqa: E402
from pool_proxy.virtual_slots import ABSENT  # noqa: E402


class _Slots(FakeParkAndTransport):
    """`/slots` controlado; conta leituras e saves."""

    def __init__(self, clock, directory: Path, slots=None):
        super().__init__(clock)
        self.dir = Path(directory)
        self.slots = slots
        self.views = 0
        self.saves = 0

    async def save_v4(self, backend, slot, session_id, model=""):
        self.saves += 1
        fname = f"unit-{backend}-{slot}-{session_id}.bin"
        (self.dir / fname).write_bytes(b"s" * 4096)
        return ({"session_id": session_id, "filename": fname, "bytes": 4096,
                 "tokens": 560, "origin": backend, "slot": slot}, 4096, 0.01)


def _make(directory, *, slots=None, virt=None):
    clock = FakeClock()
    over = {"checkpoint_on_turn": True}
    if virt is not None:
        over["virtual_slots"] = virt
    cfg = make_scheduler_cfg(scheduler_over=over)
    park = _Slots(clock, Path(directory), slots=slots)
    set_v4_facts(park)

    async def slot_view(backend, model=""):
        park.views += 1
        return park.slots

    sched = GlobalScheduler(
        cfg.settings.units, {b.name: b for b in cfg.backends}, ops=park, transport=park,
        metrics=Metrics(), clock=clock.now, sleep=clock.sleep, host_probe=FakeProbe(),
        snapshot_dir=str(directory),
        low_session_max_bytes=cfg.settings.low_session_max_bytes,
        vault_index_dir=str(directory / "vault-index"),
        settings=cfg.settings,
    )
    _healthy(sched)
    sched.slot_view = slot_view
    return sched, park, clock


def _victim(sched, sid="vitima", *, tokens=9000, slot=0, board="rtx3090-27b"):
    b = sched.boards[board]
    b.mark_slot_used(slot, sid, tokens)
    sched.virt.mark_resident(sid, b.backend, slot, tokens)
    rec = sched.vault.ensure(sid, "27b", now=sched.clock())
    rec.tokens = tokens
    rec.board = board
    rec.slot = slot
    return b, rec


SMALL = [{"id": 0, "n_prompt_tokens": 560}, {"id": 1, "n_prompt_tokens": 600}]


async def test_dois_despejos_dentro_do_ttl_usam_uma_leitura(tmp_path):
    """O ganho do #2: N vitimas do mesmo lote = 1 RTT de `/slots`."""
    sched, park, clock = _make(tmp_path, slots=SMALL, virt={"enabled": True})

    for slot, sid in ((0, "a"), (1, "b")):
        board, _rec = _victim(sched, sid=sid, slot=slot)
        await sched._park_slot_for(board, slot, f"novo-{sid}")
        clock.t += 0.1                       # 100 ms entre os despejos (mesmo lote)

    assert park.views == 1
    assert sched.virt.stats.discarded_small == 2
    assert sched.virt.residency("a") == ABSENT and sched.virt.residency("b") == ABSENT


async def test_passado_o_ttl_a_leitura_e_nova(tmp_path):
    sched, park, clock = _make(tmp_path, slots=SMALL, virt={"enabled": True})

    board, _rec = _victim(sched, sid="a", slot=0)
    await sched._park_slot_for(board, 0, "novo-a")
    assert park.views == 1

    clock.t += 2.0                            # > probe_slots_ttl_s (1,5 s)
    board, _rec = _victim(sched, sid="b", slot=1)
    await sched._park_slot_for(board, 1, "novo-b")
    assert park.views == 2


async def test_leitura_ilegivel_nao_e_cacheada(tmp_path):
    """`None` = "nao sei": o proximo despejo tem que perguntar de novo."""
    sched, park, clock = _make(tmp_path, slots=None, virt={"enabled": True})

    for _ in range(2):
        board, _rec = _victim(sched, sid="a", slot=0)
        await sched._park_slot_for(board, 0, "novo-a")
    assert park.views == 2
    assert sched._park_slots_cache == {}


async def test_escrita_no_slot_derruba_o_cache_daquele_slot(tmp_path):
    """Park/descarte no slot 0: a leitura velha deixa de valer para ele — e so' para ele."""
    sched, park, clock = _make(tmp_path, slots=SMALL, virt={"enabled": True})

    board, _rec = _victim(sched, sid="a", slot=0)
    await sched._park_slot_for(board, 0, "novo-a")
    assert park.views == 1
    assert ("rtx3090-27b", 0) in sched._park_slots_stale

    # mesmo slot de novo: leitura nova (nao decide pelo dado que nos mesmos invalidamos)
    board, _rec = _victim(sched, sid="c", slot=0)
    await sched._park_slot_for(board, 0, "novo-c")
    assert park.views == 2
    # a segunda escrita marca o slot de novo — a marca e' sempre "escrevi aqui depois da
    # ultima leitura", nao uma marca de erro
    assert ("rtx3090-27b", 0) in sched._park_slots_stale

    # outro slot da mesma placa: a leitura recem-feita serve
    clock.t += 0.1
    board, _rec = _victim(sched, sid="b", slot=1)
    await sched._park_slot_for(board, 1, "novo-b")
    assert park.views == 2


async def test_invalidate_park_slots_por_placa_e_total(tmp_path):
    sched, _park, _clock = _make(tmp_path, slots=SMALL, virt={"enabled": True})
    sched._park_slots_cache[("rtx3090-27b", "")] = (sched.clock(), SMALL)
    sched._park_slots_cache[("rx-27b", "")] = (sched.clock(), SMALL)

    sched.invalidate_park_slots("rtx3090-27b", 0)          # so' o slot 0 daquela placa
    assert ("rtx3090-27b", 0) in sched._park_slots_stale
    assert len(sched._park_slots_cache) == 2

    sched.invalidate_park_slots("rtx3090-27b")             # a placa inteira
    assert list(sched._park_slots_cache) == [("rx-27b", "")]
    assert not [m for m in sched._park_slots_stale if m[0] == "rtx3090-27b"]

    sched.invalidate_park_slots()                          # tudo
    assert sched._park_slots_cache == {}


async def test_ttl_zero_desliga_o_cache(tmp_path):
    """Rollback sem trocar o binario: `probe_slots_ttl_s: 0` = leitura por despejo."""
    sched, park, clock = _make(tmp_path, slots=SMALL, virt={"enabled": True})
    sched.settings.probe_slots_ttl_s = 0      # o ScheduleCfg de teste nao expoe a chave
    for slot, sid in ((0, "a"), (1, "b")):
        board, _rec = _victim(sched, sid=sid, slot=slot)
        await sched._park_slot_for(board, slot, f"novo-{sid}")
    assert park.views == 2
    assert sched._park_slots_cache == {}


async def test_cache_e_por_placa(tmp_path):
    sched, park, clock = _make(tmp_path, slots=SMALL, virt={"enabled": True})
    board, _rec = _victim(sched, sid="a", slot=0)
    await sched._park_slot_for(board, 0, "novo-a")
    assert park.views == 1

    board, _rec = _victim(sched, sid="b", slot=0, board="amd-block-27b")
    await sched._park_slot_for(board, 0, "novo-b")
    assert park.views == 2


async def test_piso_desligado_nao_le_e_nao_cacheia(tmp_path):
    sched, park, _clock = _make(tmp_path, slots=SMALL,
                                virt={"enabled": True, "min_park_tokens": 0})
    board, _rec = _victim(sched, sid="a", slot=0)
    await sched._park_slot_for(board, 0, "novo-a")
    assert park.views == 0
    assert sched._park_slots_cache == {}
