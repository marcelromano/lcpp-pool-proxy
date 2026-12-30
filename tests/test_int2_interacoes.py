"""Integracao P-015/P-016/P-017 sobre a correcao do slot preso (698b6245f): interacoes.

1. Save adiado (P-016, `checkpoint_defer_busy`) pendente x despejo de vitima privada ou de
   slot com marca privada (t3023): o despejo descarta sem save; o pendente nao ressuscita
   o save no dreno; a publica em slot marcado preserva o snapshot anterior (marcado
   `v4_stale`, nunca preferido a KV vivo); a privada perde o snapshot.
2. Publica com pendente adiado despejada: o despejo salva uma vez e limpa `v4_stale`.
3. Strata `slotops_strata_compat` (P-017) com erase recusado x descarte privado: nada salvo,
   marca do slot mantida, `cache_prompt=false` para a outra sessao, slot segue admitindo,
   inclusive com o save adiado ligado.
"""
from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(__file__))

from test_checkpoint_idle import _cuts_for, _make_np1  # noqa: E402
from test_t3023_privada_vitima import A, PROFILE_35B, _chat, _prompt, _settings  # noqa: E402

from bench.harness import make_rig  # noqa: E402

R = "backend-au"


class _SlotMarks:
    """`kv_privacy` minimo: so marcas de slot (o scheduler isolado nao tem App)."""

    def __init__(self):
        self.slots: set[tuple[str, int]] = set()

    def slot(self, backend, slot):
        return (backend, int(slot)) in self.slots

    def session(self, _sid):
        return False


async def _turno_salvo_e_depois_adiado(sched, park, clock):
    """s1: 1o turno salvo (placa ociosa, atraso 0); 2o turno adiado (atraso ocioso 10 s)."""
    l1 = await sched.submit("s1", "27b", 4096, 64)
    await sched.complete_turn(l1, 4200)
    l1.release()
    assert len(_cuts_for(park, "s1")) == 1
    rec = sched.vault.get("s1")
    snap0 = dict(rec.v4_snapshot)
    sched.cfg.checkpoint_idle_delay_s = 10.0
    l1 = await sched.submit("s1", "27b", 4096, 64)
    await sched.complete_turn(l1, 4400)
    l1.release()
    assert len(_cuts_for(park, "s1")) == 1, "2o turno adiado"
    assert sched.snapshot()["checkpoint_idle"]["pending"] == 1
    assert rec.v4_stale is True, "copia mais velha que o KV vivo fica marcada"
    return rec, snap0


async def test_int2_pendente_adiado_x_despejo_de_slot_marcado_preserva_snapshot(tmp_path):
    sched, park, clock, _m = _make_np1(tmp_path, checkpoint_defer_busy=True)
    marks = _SlotMarks()
    sched.kv_privacy = marks
    rec, snap0 = await _turno_salvo_e_depois_adiado(sched, park, clock)

    marks.slots.add((R, 0))                      # marca privada nao confirmada no slot
    l2 = await sched.submit("s2", "27b", 4096, 64)
    assert l2.slot == 0
    assert len(_cuts_for(park, "s1")) == 1, "slot marcado: despejo descarta sem save"
    assert rec.no_kv_persist is False, "publica nao vira privada"
    assert rec.v4_snapshot == snap0, "publica preserva o snapshot anterior"
    assert rec.v4_stale is True, "snapshot velho continua marcado como velho"
    assert rec.board is None and rec.slot is None

    clock.t += 11.0
    await sched._checkpoint_deferred_tick(clock.now())
    assert len(_cuts_for(park, "s1")) == 1, "pendente nao ressuscita o save no dreno"
    snap = sched.snapshot()["checkpoint_idle"]
    assert snap["pending"] == 0
    assert snap["events"]["dropped"]["invalid"] >= 1
    l2.release()


async def test_int2_pendente_adiado_x_despejo_de_privada_sem_save_e_sem_snapshot(tmp_path):
    sched, park, clock, _m = _make_np1(tmp_path, checkpoint_defer_busy=True)
    rec, _snap0 = await _turno_salvo_e_depois_adiado(sched, park, clock)

    sched.mark_session_private("s1")
    l2 = await sched.submit("s2", "27b", 4096, 64)
    assert l2.slot == 0
    assert len(_cuts_for(park, "s1")) == 1, "privada: despejo descarta sem save"
    assert rec.no_kv_persist is True
    assert rec.v4_snapshot is None, "privada nao guarda copia"

    clock.t += 11.0
    await sched._checkpoint_deferred_tick(clock.now())
    assert len(_cuts_for(park, "s1")) == 1
    assert sched.snapshot()["checkpoint_idle"]["pending"] == 0
    l2.release()


async def test_int2_pendente_adiado_publica_despejada_salva_uma_vez_e_limpa_stale(tmp_path):
    sched, park, clock, _m = _make_np1(tmp_path, checkpoint_defer_busy=True)
    sched.kv_privacy = _SlotMarks()
    rec, _snap0 = await _turno_salvo_e_depois_adiado(sched, park, clock)

    l2 = await sched.submit("s2", "27b", 4096, 64)
    assert l2.slot == 0
    assert len(_cuts_for(park, "s1")) == 2, "despejo publico salva o KV vivo uma vez"
    assert rec.v4_stale is False
    assert rec.v4_snapshot is not None
    assert rec.v4_snapshot_tokens == 4400, "copia nova cobre o ultimo turno"

    clock.t += 11.0
    await sched._checkpoint_deferred_tick(clock.now())
    assert len(_cuts_for(park, "s1")) == 2, "sem save duplicado"
    assert sched.snapshot()["checkpoint_idle"]["pending"] == 0
    l2.release()


def _settings_defer(backends):
    s = _settings(backends)
    s["units"]["scheduler"].update({"checkpoint_on_turn": True, "checkpoint_defer_busy": True,
                                    "checkpoint_idle_delay_s": 10.0})
    return s


@pytest.mark.parametrize("defer", [False, True], ids=["defer_off", "defer_on"])
@pytest.mark.asyncio
async def test_int2_strata_erase_recusado_x_descarte_privado(tmp_path, defer):
    settings = _settings_defer([A]) if defer else _settings([A])
    rig = await make_rig(tmp_path, [{"name": A, "np": 1, "profile": PROFILE_35B,
                                     "slotops_strata_compat": True}], settings=settings)
    try:
        engine = rig.engines[A]
        engine.fail = "erase"                       # Strata: erase recusado
        prompt = _prompt(100, "priv")
        status, _h, text = await _chat(rig, prompt, sid="int2-priv", private=True)
        assert status == 200, text
        sched = rig.app.scheduler
        assert rig.app.kv_privacy.slot(A, 0) is True

        for n in range(3):
            status, hdrs, text = await _chat(rig, prompt, sid=f"int2-pub-{n}")
            assert status == 200, (n, status, text, hdrs)
            assert hdrs.get("X-Pool-Backend") == A
            body = engine.requests[-1]["body"]
            assert body["cache_prompt"] is False, "marca nao confirmada: sem reuso do KV"
            assert rig.app.kv_privacy.slot(A, 0) is True, "erase recusado nao tira a marca"
        assert engine.saves == {}, "nada de save: slot segue marcado"
        assert rig.app.metrics.erase_unsupported_total[A] >= 3, "erase tentado e tolerado"
        assert engine.restores == {}
        rec = sched.vault.get("int2-priv")
        assert rec is not None and rec.no_kv_persist is True and rec.v4_snapshot is None
        assert sched.boards[A].slots_total == 1, "erase recusado nao reduz capacidade"
        assert sched.snapshot()["checkpoint_idle"]["pending"] == 0 or defer
        await sched._checkpoint_deferred_tick(sched.clock() + 60.0)
        assert engine.saves == {}, "dreno do adiado nao salva slot marcado"
    finally:
        await rig.stop()
