"""Sondas do revisor (scratch apenas)."""
from __future__ import annotations

import asyncio
import logging
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(__file__))

from test_r0_scheduler import FakeClock, FakeParkAndTransport, FakeProbe, make_scheduler_cfg, set_v4_facts
from test_t2155_vault import _healthy
from pool_proxy.obs.metrics import Metrics
from pool_proxy.scheduler import BoardHealthSample, GlobalScheduler
from test_checkpoint_idle import _make, _make_np1, _saves_for


class _HoldTransport(FakeParkAndTransport):
    def __init__(self, clock: FakeClock) -> None:
        super().__init__(clock)
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    async def save_v4(self, backend, slot, session_id, model=""):
        self.events.append(("save_v4", backend, slot, session_id))
        self.started.set()
        await self.release.wait()
        return ({"session_id": session_id, "origin": backend, "slot": slot,
                 "filename": f"unit-{backend}-{slot}-rev.bin", "tokens": 4096}, 1024, 0.0)


def _single_board(tmp_path, *, np=2, transport_cls=None, **over):
    clock = FakeClock()
    sched_over = {"checkpoint_on_turn": True,
                  "virtual_slots": {"enabled": True, "min_park_tokens": 0}}
    sched_over.update(over)
    cfg = make_scheduler_cfg(scheduler_over=sched_over)
    modo = cfg.settings.units.modes["S-AG"]
    modo.placements = [p for p in modo.placements if p.backend == "backend-au"]
    for backend in cfg.backends:
        if backend.name == "backend-au":
            backend.np = np
    park = (transport_cls or FakeParkAndTransport)(clock)
    set_v4_facts(park)
    sched = GlobalScheduler(
        cfg.settings.units, {b.name: b for b in cfg.backends},
        ops=park, transport=park, metrics=Metrics(), clock=clock.now,
        sleep=clock.sleep, host_probe=FakeProbe(), snapshot_dir=str(tmp_path))
    _healthy(sched)
    assert list(sched.boards) == ["backend-au"]
    assert sched.boards["backend-au"].slots_total == np
    return sched, park, clock


async def test_probe_flag_off_bloqueia_vizinho_no_mesmo_board(tmp_path):
    sched, park, clock = _single_board(tmp_path, np=2, transport_cls=_HoldTransport)
    assert sched.snapshot()["checkpoint_idle"]["enabled"] is False
    l1 = await sched.submit("s1", "27b", 4096, 64)
    assert l1.slot == 0
    save = asyncio.create_task(sched.complete_turn(l1, 4200))
    await park.started.wait()
    t2 = asyncio.create_task(sched.submit("s2", "27b", 4096, 64))
    for _ in range(10):
        await asyncio.sleep(0)
    bloqueado = not t2.done()
    park.release.set()
    await save
    l2 = await asyncio.wait_for(t2, 1.0)
    print("FLAG_OFF_BLOQUEIA_VIZINHO=", bloqueado, "l1", l1.slot, l2.slot)
    assert not bloqueado, "flag OFF: s2 deveria despachar no slot livre (1) durante o save"


async def test_probe_pendente_ressuscita_apos_park_e_restore(tmp_path):
    sched, park, clock, metrics = _make_np1(
        tmp_path, checkpoint_defer_busy=True, checkpoint_idle_delay_s=10.0)
    l1 = await sched.submit("s1", "27b", 4096, 64)
    await sched.complete_turn(l1, 4200)
    l1.release()
    assert _saves_for(park, "s1") == []
    assert sched.snapshot()["checkpoint_idle"]["pending"] == 1

    l2 = await sched.submit("s2", "27b", 4096, 64)
    assert len(_saves_for(park, "s1")) == 1
    assert sched.snapshot()["checkpoint_idle"]["pending"] == 0, \
        "o despejo cancela o pendente da sessao que salvou"
    await sched.complete_turn(l2, 4200)
    l2.release()

    clock.t += 1.0
    l3 = await sched.submit("s1", "27b", 4096, 64)
    assert l3.slot == 0
    assert sched.vault.get("s1").v4_snapshot is not None
    # Sem completar o turno novo, o pendente antigo nao ressuscita nem com o prazo vencido.
    clock.t += 11.0
    await sched._checkpoint_deferred_tick(clock.now())
    assert len(_saves_for(park, "s1")) == 1
    # O turno novo (3o) e' outro KV: adia e salva uma vez depois do prazo, sem duplicar o velho.
    await sched.complete_turn(l3, 4200)
    l3.release()
    clock.t += 11.0
    await sched._checkpoint_deferred_tick(clock.now())
    n = len(_saves_for(park, "s1"))
    print("SAVES_S1_APOS_PARK_RESTORE=", n,
          sched.snapshot()["checkpoint_idle"])
    assert n == 2, "um save do despejo + um save do turno novo; nada duplicado"
    assert sched.snapshot()["checkpoint_idle"]["pending"] == 0


class _VersionedPark(FakeParkAndTransport):
    def __init__(self, clock):
        super().__init__(clock)
        self.saves: list[dict] = []
        self.restores: list[dict] = []
        self._v = 0

    async def save_v4(self, backend, slot, session_id, model=""):
        self._v += 1
        blob = {"session_id": session_id, "origin": backend, "slot": slot,
                "tokens": 1000 + self._v, "filename": f"unit-{backend}-{slot}-v{self._v}.bin",
                "v": self._v}
        self.events.append(("save_v4", backend, slot, session_id))
        self.saves.append(blob)
        self.vault_blobs[(backend, session_id)] = blob
        return blob, 1000, 0.1

    async def restore_v4(self, backend, slot, session_id, state, model=""):
        self.events.append(("restore_v4", backend, slot, session_id))
        self.restores.append({"backend": backend, "slot": slot, "state": state})
        return isinstance(state, dict) and state.get("session_id") == session_id, 0.1


async def test_probe_migracao_virt_off_restaura_copia_velha(tmp_path):
    # _make default: virtual_slots desligado, flag ON com idle_delay=10
    from test_checkpoint_idle import _make
    sched, park, clock, metrics = _make(
        tmp_path, checkpoint_defer_busy=True, checkpoint_idle_delay_s=10.0,
        transport_cls=_VersionedPark)
    l1 = await sched.submit("s1", "27b", 4096, 64)
    await sched.complete_turn(l1, 4200)
    l1.release()
    clock.t += 11.0
    await sched._checkpoint_deferred_tick(clock.now())
    assert len(park.saves) == 1, park.saves
    rec = sched.vault.get("s1")
    v1 = park.saves[0]
    assert rec.v4_snapshot["v"] == 1
    # turno 2: adiado pelo idle_delay (sem save do KV novo)
    clock.t += 1.0
    l2 = await sched.submit("s1", "27b", 4096, 64)
    await sched.complete_turn(l2, 8400)
    l2.release()
    assert len(park.saves) == 1
    assert sched.snapshot()["checkpoint_idle"]["pending"] == 1
    # turno 3: afinidade excluida -> migra AO VIVO da origem saudavel para backend-a
    clock.t += 1.0
    l3 = await sched.submit("s1", "27b", 4096, 64, exclude={"backend-au"})
    print("MIGR saves=", [(s["origin"], s["v"]) for s in park.saves],
          "restores=", [(r["backend"], r["state"]["v"]) for r in park.restores],
          "mig=", l3.migration_result.outcome, l3.migration_result.tokens_saved)
    assert l3.board == "backend-a"
    assert l3.migration_result.outcome.value == "warm_v4"
    assert len(park.saves) == 2, "migracao ao vivo deveria salvar o KV do turno 2 antes de mover"
    assert park.restores[-1]["state"]["v"] == 2, "restaurou copia velha (v1) em vez do KV atual"
    l3.release()


async def test_probe_checkpoint_limits_interval_cancela_pendente_permitido(tmp_path):
    from test_checkpoint_idle import _make, _saves_for
    sched, park, clock, metrics = _make(
        tmp_path, checkpoint_defer_busy=True, checkpoint_idle_delay_s=10.0,
        checkpoint_limits={"27b": {"min_interval_s": 900.0}})
    l1 = await sched.submit("s1", "27b", 4096, 64)
    await sched.complete_turn(l1, 4200)   # permitido pelo intervalo -> adiado (idle_delay)
    l1.release()
    assert _saves_for(park, "s1") == []
    assert sched.snapshot()["checkpoint_idle"]["pending"] == 1
    assert sched._ckpt_at.get("27b") is None, "decisao sem save nao consome o intervalo"
    clock.t += 1.0
    l2 = await sched.submit("s1", "27b", 4096, 64)
    await sched.complete_turn(l2, 8400)   # ainda sem save: o intervalo continua livre
    l2.release()
    assert sched.snapshot()["checkpoint_idle"]["pending"] == 1
    clock.t += 11.0
    await sched._checkpoint_deferred_tick(clock.now())
    ev = sched.snapshot()["checkpoint_idle"]
    print("LIMITS pending=", ev["pending"], "events=", ev["events"], "saves=", _saves_for(park, "s1"))
    assert len(_saves_for(park, "s1")) == 1, "o primeiro save permitido acontece"
    assert ev["events"]["saved"]["idle"] == 1
    assert sched._ckpt_at.get("27b") is not None
    # Agora sim, dentro do intervalo contado a partir do save: o turno seguinte pula e
    # invalida a copia antiga (nunca restaura snapshot mais velho que o ultimo turno).
    clock.t += 1.0
    l3 = await sched.submit("s1", "27b", 4096, 64)
    await sched.complete_turn(l3, 12600)
    l3.release()
    assert len(_saves_for(park, "s1")) == 1
    rec = sched.vault.get("s1")
    assert rec.v4_snapshot is not None and rec.v4_stale is True, \
        "dentro do intervalo: copia antiga fica marcada velha, nao apagada"
    assert sched.snapshot()["checkpoint_idle"]["pending"] == 0


class _FailSave(FakeParkAndTransport):
    fail_at = 1

    def __init__(self, clock):
        super().__init__(clock)
        self.attempts = 0

    async def save_v4(self, backend, slot, session_id, model="", **kw):
        self.attempts += 1
        self.events.append(("save_attempt", backend, slot, session_id))
        if self.attempts == self.fail_at:
            raise RuntimeError("falha simulada de save")
        return await super().save_v4(backend, slot, session_id, model, **kw)


class _FailSecondSave(_FailSave):
    fail_at = 2


# R2/1: gate unhealthy nao pode deixar a copia antiga preferivel ao KV vivo.
async def test_r2_gate_unhealthy_marca_copia_velha_e_migracao_usa_vivo(tmp_path):
    sched, park, clock, _metrics = _make(
        tmp_path, transport_cls=_VersionedPark, checkpoint_defer_busy=True)
    l1 = await sched.submit("s1", "27b", 4096, 64)
    await sched.complete_turn(l1, 4200)
    l1.release()
    assert len(park.saves) == 1
    rec = sched.vault.get("s1")
    assert rec.v4_snapshot is not None and not getattr(rec, "v4_stale", False)

    l2 = await sched.submit("s1", "27b", 4096, 64)
    sched.update_board_health("backend-au", BoardHealthSample(
        http_ok=False, engine_on_gpu=False))
    await sched.complete_turn(l2, 8400)
    l2.release()
    assert len(park.saves) == 1, "gate unhealthy pulou o save do turno 2"
    assert rec.v4_snapshot is not None and rec.v4_stale is True, \
        "a copia v1 continua guardada, mas marcada velha"

    _healthy(sched)
    clock.t += 1.0
    l3 = await sched.submit("s1", "27b", 4096, 64, exclude={"backend-au"})
    assert l3.board == "backend-a"
    assert l3.migration_result.outcome.value == "warm_v4"
    assert len(park.saves) == 2, "migracao virt-OFF salva o KV vivo antes de mover"
    assert park.restores[-1]["state"]["v"] == 2, "nunca restaura copia velha com KV vivo"
    l3.release()


# R2/2: o dreno precisa reconsultar min_interval_s e preservar o pendente.
async def test_r2_dreno_reconsulta_intervalo_e_mantem_pendente(tmp_path):
    sched, park, clock, _metrics = _make(
        tmp_path, checkpoint_defer_busy=True,
        checkpoint_limits={"27b": {"min_interval_s": 900.0}})
    l1 = await sched.submit("s1", "27b", 4096, 64)
    l2 = await sched.submit("s2", "27b", 4096, 64)
    assert l1.board == l2.board == "backend-au" and l1.slot != l2.slot
    await sched.complete_turn(l1, 4200)
    await sched.complete_turn(l2, 4200)
    l1.release()
    l2.release()
    assert sched.snapshot()["checkpoint_idle"]["pending"] == 2

    await sched._checkpoint_deferred_tick(clock.now())
    total = len([e for e in park.events if e and e[0] == "save_v4"])
    assert total == 1, f"duas sessoes salvaram juntas no dreno: {total}"
    assert sched.snapshot()["checkpoint_idle"]["pending"] == 1, \
        "o pendente barrado pelo intervalo fica para depois"

    clock.t += 901.0
    await sched._checkpoint_deferred_tick(clock.now())
    total = len([e for e in park.events if e and e[0] == "save_v4"])
    assert total == 2
    assert sched.snapshot()["checkpoint_idle"]["pending"] == 0


# R2/3: flag OFF identica a base c09 (skip por intervalo, sem checkpoint, falha).
async def test_r2_flag_off_intervalo_conta_decisao_mesmo_com_falha(tmp_path):
    sched, park, clock, _metrics = _make(
        tmp_path, checkpoint_defer_busy=False, transport_cls=_FailSave,
        checkpoint_limits={"27b": {"min_interval_s": 900.0}})
    l1 = await sched.submit("s1", "27b", 4096, 64)
    await sched.complete_turn(l1, 4200)
    l1.release()
    assert park.attempts == 1 and sched._ckpt_at.get("27b") is not None
    assert sched.vault.get("s1").v4_snapshot is None

    clock.t += 60.0
    l2 = await sched.submit("s1", "27b", 4096, 64)
    await sched.complete_turn(l2, 8400)
    l2.release()
    assert park.attempts == 1, "OFF: decisao permitida ja consome o intervalo (base)"

    clock.t += 901.0
    l3 = await sched.submit("s1", "27b", 4096, 64)
    await sched.complete_turn(l3, 12600)
    l3.release()
    assert park.attempts == 2 and sched.vault.get("s1").v4_snapshot is not None


async def test_r2_flag_off_sem_checkpoint_preserva_copia_da_base(tmp_path):
    sched, park, clock, _metrics = _make(
        tmp_path, checkpoint_defer_busy=False, transport_cls=_VersionedPark)
    l1 = await sched.submit("s1", "27b", 4096, 64)
    await sched.complete_turn(l1, 4200)
    l1.release()
    assert len(park.saves) == 1
    rec = sched.vault.get("s1")
    snap = rec.v4_snapshot
    assert snap["v"] == 1 and not rec.v4_stale

    sched.cfg.checkpoint_on_turn = False
    clock.t += 1.0
    l2 = await sched.submit("s1", "27b", 4096, 64)
    await sched.complete_turn(l2, 8400)
    l2.release()
    assert rec.v4_snapshot is snap and len(park.saves) == 1, \
        "OFF: checkpoint_on_turn=false nao toca a copia antiga (base)"


async def test_r2_flag_off_falha_save_preserva_copia_da_base(tmp_path):
    sched, park, clock, _metrics = _make(
        tmp_path, checkpoint_defer_busy=False, transport_cls=_FailSecondSave)
    l1 = await sched.submit("s1", "27b", 4096, 64)
    await sched.complete_turn(l1, 4200)
    l1.release()
    rec = sched.vault.get("s1")
    snap = rec.v4_snapshot
    assert snap is not None and park.attempts == 1

    clock.t += 1.0
    l2 = await sched.submit("s1", "27b", 4096, 64)
    await sched.complete_turn(l2, 8400)
    l2.release()
    assert park.attempts == 2 and rec.v4_snapshot is snap, \
        "OFF: falha de save nao invalida a copia antiga (base)"


# R2: flag ON mantem copia velha marcada e usa como prefixo quando nao ha KV vivo.
async def test_r2_flag_on_sem_checkpoint_mantem_copia_marcada_velha(tmp_path):
    sched, park, clock, _metrics = _make(
        tmp_path, checkpoint_defer_busy=True, transport_cls=_VersionedPark)
    l1 = await sched.submit("s1", "27b", 4096, 64)
    await sched.complete_turn(l1, 4200)
    l1.release()
    rec = sched.vault.get("s1")
    snap = rec.v4_snapshot
    assert snap is not None and not rec.v4_stale

    sched.cfg.checkpoint_on_turn = False
    clock.t += 1.0
    l2 = await sched.submit("s1", "27b", 4096, 64)
    await sched.complete_turn(l2, 8400)
    l2.release()
    assert len(park.saves) == 1
    assert rec.v4_snapshot is snap and rec.v4_stale is True, \
        "ON: copia antiga fica guardada, marcada velha"


async def test_r2_flag_on_copia_velha_serve_prefixo_sem_kv_vivo(tmp_path):
    sched, park, clock = _single_board(
        tmp_path, np=1, transport_cls=_VersionedPark, checkpoint_defer_busy=True,
        virtual_slots={"enabled": False})
    l1 = await sched.submit("s1", "27b", 4096, 64)
    await sched.complete_turn(l1, 4200)
    l1.release()
    assert len(park.saves) == 1
    rec = sched.vault.get("s1")
    snap = rec.v4_snapshot

    sched.cfg.checkpoint_on_turn = False
    clock.t += 1.0
    l2 = await sched.submit("s1", "27b", 4096, 64)
    await sched.complete_turn(l2, 8400)
    l2.release()
    assert rec.v4_snapshot is snap and rec.v4_stale is True
    sched.cfg.checkpoint_on_turn = True

    # slot foi sobrescrito por outra sessao: nao ha KV vivo de s1
    b = sched.boards["backend-au"]
    b.slot_sessions[0] = "outra"
    b.slot_tokens[0] = 1234
    clock.t += 1.0
    l3 = await sched.submit("s1", "27b", 4096, 64)
    assert l3.slot == 0
    assert park.restores and park.restores[-1]["state"]["v"] == 1, \
        "restore frio sem KV vivo pode usar a copia velha como prefixo"
    assert len(park.saves) == 1, "nao promove a velha a copia nova"
    assert l3.cache_reuse_tokens == 4096
    l3.release()


# Reproducao do defeito da base sob flag OFF (NAO corrigido por decisao do dono).
async def test_repro_base_off_migracao_restaura_copia_velha_e_perde_vivo(tmp_path):
    sched, park, clock, _metrics = _make(
        tmp_path, checkpoint_defer_busy=False, transport_cls=_VersionedPark)
    l1 = await sched.submit("s1", "27b", 4096, 64)
    await sched.complete_turn(l1, 4200)
    l1.release()
    sched.cfg.checkpoint_on_turn = False
    clock.t += 1.0
    l2 = await sched.submit("s1", "27b", 4096, 64)
    await sched.complete_turn(l2, 8400)
    l2.release()
    assert len(park.saves) == 1
    clock.t += 1.0
    l3 = await sched.submit("s1", "27b", 4096, 64, exclude={"backend-au"})
    assert len(park.saves) == 1, "base nao salva o KV vivo antes de migrar"
    assert park.restores[-1]["state"]["v"] == 1
    assert l3.migration_result.tokens_saved == 8400, "base atribui o tamanho vivo a copia v1"
    l3.release()


async def test_interval_blocked_pending_metric_leak(tmp_path, caplog):
    sched, park, clock, metrics = _make(
        tmp_path, checkpoint_defer_busy=True,
        checkpoint_limits={"27b": {"min_interval_s": 900.0}})
    l1 = await sched.submit("s1", "27b", 4096, 64)
    l2 = await sched.submit("s2", "27b", 4096, 64)
    await sched.complete_turn(l1, 4200)          # l2 em voo: s1 fica pendente
    await sched.complete_turn(l2, 4200, save_checkpoint=True)  # renova _ckpt_at
    l1.release()
    l2.release()
    assert sched.snapshot()["checkpoint_idle"]["pending"] == 1
    assert sched._ckpt_at["27b"] == pytest.approx(clock.now())
    base = metrics.scheduler_vault_saves[("refused", "precheck")]

    with caplog.at_level(logging.INFO, logger="pool_proxy.scheduler"):
        for _ in range(40):
            clock.t += 0.25
            await sched._checkpoint_deferred_tick(clock.now())

    delta = metrics.scheduler_vault_saves[("refused", "precheck")] - base
    logs = [r for r in caplog.records if "checkpoint de s1 pulado" in r.getMessage()]
    assert delta == 1, f"40 ticks barrados contaram {delta} recusas precheck (leak)"
    assert len(logs) == 1, f"40 ticks barrados geraram {len(logs)} INFOs (leak)"
    assert sched.snapshot()["checkpoint_idle"]["pending"] == 1, \
        "barrado pelo intervalo ainda nao venceu o prazo: segue pendente"


async def test_pending_starved_by_new_explicit_saves(tmp_path):
    sched, park, clock, _metrics = _make(
        tmp_path, checkpoint_defer_busy=True,
        checkpoint_limits={"27b": {"min_interval_s": 900.0}})
    l1 = await sched.submit("s1", "27b", 4096, 64)
    l2 = await sched.submit("s2", "27b", 4096, 64)
    await sched.complete_turn(l1, 4200)
    await sched.complete_turn(l2, 4200, save_checkpoint=True)
    l1.release()
    clock.t += 0.25
    await sched._checkpoint_deferred_tick(clock.now())
    assert sched.snapshot()["checkpoint_idle"]["pending"] == 1

    # Cada janela de 900 s e' consumida por um save explicito do turno de s2.
    total = 4200
    for _ in range(3):
        clock.t += 901.0
        total += 4200
        await sched.complete_turn(l2, total, save_checkpoint=True)
        await sched._checkpoint_deferred_tick(clock.now())
        if sched.snapshot()["checkpoint_idle"]["pending"] == 0:
            break
    l2.release()

    snap = sched.snapshot()["checkpoint_idle"]
    assert snap["pending"] == 0, "pendente nao pode ficar eterno consumido por saves novos"
    assert snap["events"]["dropped"]["invalid"] == 1, \
        "o pendente barrado expira uma vez, contado no evento dropped/invalid"
    assert len(_saves_for(park, "s1")) == 0, "expirou sem salvar (janela roubada)"
    assert len(_saves_for(park, "s2")) >= 2
