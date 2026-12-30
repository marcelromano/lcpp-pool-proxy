"""Politica 1 (save sem bloqueio): config, adiamento, drenagem, privacidade e despejo.

Flag `units.scheduler.checkpoint_defer_busy` (default OFF): com outro turno em voo na
mesma placa o checkpoint do turno e' adiado; salva com a placa ociosa ou quando o KV
passa `checkpoint_defer_max_s` sem copia. Sessao privada nunca e' persistida. O despejo
continua salvando (a identidade do T6 nao e' provavel sem contador de geracao).
"""
from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, os.path.dirname(__file__))

from test_r0_scheduler import (  # noqa: E402
    FakeClock,
    FakeParkAndTransport,
    FakeProbe,
    make_scheduler_cfg,
    set_v4_facts,
)
from test_t2155_vault import _healthy  # noqa: E402

from pool_proxy.obs.metrics import Metrics  # noqa: E402
from pool_proxy.scheduler import GlobalScheduler, QueueTimeoutError  # noqa: E402
from pool_proxy.scheduler.ckpt import decide_save_ocioso  # noqa: E402


def _make(tmp_path, *, transport_cls=None, **over):
    clock = FakeClock()
    sched_over = {"checkpoint_on_turn": True}
    sched_over.update(over)
    cfg = make_scheduler_cfg(scheduler_over=sched_over)
    park = (transport_cls or FakeParkAndTransport)(clock)
    set_v4_facts(park)
    metrics = Metrics()
    sched = GlobalScheduler(
        cfg.settings.units,
        {b.name: b for b in cfg.backends},
        ops=park,
        transport=park,
        metrics=metrics,
        clock=clock.now,
        sleep=clock.sleep,
        host_probe=FakeProbe(),
        snapshot_dir=str(tmp_path),
    )
    _healthy(sched)
    return sched, park, clock, metrics


def _saves_for(park: FakeParkAndTransport, sid: str) -> list[tuple]:
    return [e for e in park.events
            if e and e[0] == "save_v4" and len(e) >= 4 and e[3] == sid]


_cuts_for = _saves_for


def _make_np1(tmp_path, *, transport_cls=None, **over):
    """Scheduler com UMA placa np=1 (backend-au) e virtual_slots ligado para o despejo."""
    clock = FakeClock()
    sched_over = {"checkpoint_on_turn": True,
                  "virtual_slots": {"enabled": True, "min_park_tokens": 0}}
    sched_over.update(over)
    cfg = make_scheduler_cfg(scheduler_over=sched_over)
    modo = cfg.settings.units.modes["S-AG"]
    modo.placements = [p for p in modo.placements if p.backend == "backend-au"]
    for backend in cfg.backends:
        if backend.name == "backend-au":
            backend.np = 1
    park = (transport_cls or FakeParkAndTransport)(clock)
    set_v4_facts(park)
    metrics = Metrics()
    sched = GlobalScheduler(
        cfg.settings.units,
        {b.name: b for b in cfg.backends},
        ops=park,
        transport=park,
        metrics=metrics,
        clock=clock.now,
        sleep=clock.sleep,
        host_probe=FakeProbe(),
        snapshot_dir=str(tmp_path),
    )
    _healthy(sched)
    assert list(sched.boards) == ["backend-au"]
    assert sched.boards["backend-au"].slots_total == 1
    return sched, park, clock, metrics


async def _espera_fila(sched, n: int = 1) -> None:
    for _ in range(60):
        if len(sched.queue) >= n:
            return
        await asyncio.sleep(0)
    raise AssertionError(f"fila nao encheu: {len(sched.queue)}")


class _HoldTransport(FakeParkAndTransport):
    """Save v4 que fica em voo ate `release` ser setado (para testar privacidade tardia)."""

    def __init__(self, clock: FakeClock) -> None:
        super().__init__(clock)
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    async def save_v4(self, backend, slot, session_id, model=""):
        self.events.append(("save_v4", backend, slot, session_id))
        self.started.set()
        await self.release.wait()
        return ({"session_id": session_id, "origin": backend, "slot": slot,
                 "filename": f"unit-{backend}-{slot}.bin", "tokens": 4096}, 1024, 0.0)


# ------------------------------------------------------------------ config/politica pura


def test_config_default_desligado_e_validacao():
    cfg = make_scheduler_cfg()
    sc = cfg.settings.units.scheduler
    assert sc.checkpoint_defer_busy is False
    assert sc.checkpoint_defer_max_s == pytest.approx(60.0)
    assert sc.checkpoint_idle_delay_s == pytest.approx(0.0)

    on = make_scheduler_cfg(scheduler_over={
        "checkpoint_defer_busy": True, "checkpoint_defer_max_s": 12.5,
        "checkpoint_idle_delay_s": 7.5})
    sc_on = on.settings.units.scheduler
    assert sc_on.checkpoint_defer_busy is True
    assert sc_on.checkpoint_defer_max_s == pytest.approx(12.5)
    assert sc_on.checkpoint_idle_delay_s == pytest.approx(7.5)

    with pytest.raises(ValueError, match="checkpoint_defer_max_s"):
        make_scheduler_cfg(scheduler_over={"checkpoint_defer_max_s": -0.1})
    with pytest.raises(ValueError, match="checkpoint_defer_max_s"):
        make_scheduler_cfg(scheduler_over={"checkpoint_defer_max_s": float("inf")})
    with pytest.raises(ValueError, match="checkpoint_idle_delay_s"):
        make_scheduler_cfg(scheduler_over={"checkpoint_idle_delay_s": -0.1})
    with pytest.raises(ValueError, match="checkpoint_idle_delay_s"):
        make_scheduler_cfg(scheduler_over={"checkpoint_idle_delay_s": float("nan")})
    with pytest.raises(ValueError, match="checkpoint_defer_busy"):
        make_scheduler_cfg(scheduler_over={"checkpoint_defer_busy": "true"})


def test_decide_save_ocioso_espelha_o_contrato():
    assert decide_save_ocioso(sujo=True, outros_em_voo=0, idade_s=0.0, teto_sujo_s=60.0)
    assert not decide_save_ocioso(sujo=True, outros_em_voo=2, idade_s=59.9,
                                  teto_sujo_s=60.0)
    assert decide_save_ocioso(sujo=True, outros_em_voo=2, idade_s=60.0, teto_sujo_s=60.0)
    assert not decide_save_ocioso(sujo=False, outros_em_voo=0, idade_s=1e9,
                                  teto_sujo_s=60.0)
    # (a) turno na fila que vai ocupar a placa: adia ate o teto, mesmo sem vizinho em voo.
    assert not decide_save_ocioso(sujo=True, outros_em_voo=0, idade_s=0.0,
                                  teto_sujo_s=60.0, na_fila=True)
    assert decide_save_ocioso(sujo=True, outros_em_voo=0, idade_s=60.0,
                              teto_sujo_s=60.0, na_fila=True)
    # (b) placa ociosa: espera `atraso_ocioso_s` sem novo uso; o teto max_s vence.
    assert not decide_save_ocioso(sujo=True, outros_em_voo=0, idade_s=9.0,
                                  teto_sujo_s=60.0, ocioso_s=9.0, atraso_ocioso_s=10.0)
    assert decide_save_ocioso(sujo=True, outros_em_voo=0, idade_s=10.0,
                              teto_sujo_s=60.0, ocioso_s=10.0, atraso_ocioso_s=10.0)
    assert decide_save_ocioso(sujo=True, outros_em_voo=0, idade_s=60.0, teto_sujo_s=60.0,
                              ocioso_s=1.0, atraso_ocioso_s=100.0)


# ------------------------------------------------------------------------- flag OFF


async def test_flag_off_mantem_save_no_turno_mesmo_com_vizinho(tmp_path):
    sched, park, _clock, _metrics = _make(tmp_path)
    assert sched.snapshot()["checkpoint_idle"]["enabled"] is False
    l1 = await sched.submit("s1", "27b", 4096, 64)
    l2 = await sched.submit("s2", "27b", 4096, 64)
    assert l1.board == l2.board == "backend-au" and l1.slot != l2.slot

    await sched.complete_turn(l1, 4200)
    assert sched.vault.get("s1").v4_snapshot is not None
    assert len(_saves_for(park, "s1")) == 1
    snap = sched.snapshot()["checkpoint_idle"]
    assert snap["pending"] == 0
    assert snap["events"]["deferred"]["busy"] == 0
    assert snap["events"]["saved"]["turn"] == 0, "OFF: sem eventos novos (base)"
    l1.release()
    l2.release()


async def test_flag_on_save_explicito_ignora_adiamento(tmp_path):
    sched, park, _clock, _metrics = _make(tmp_path, checkpoint_defer_busy=True)
    l1 = await sched.submit("s1", "27b", 4096, 64)
    l2 = await sched.submit("s2", "27b", 4096, 64)
    assert l1.board == l2.board == "backend-au"
    await sched.complete_turn(l1, 4200, save_checkpoint=True)
    assert sched.vault.get("s1").v4_snapshot is not None
    assert len(_saves_for(park, "s1")) == 1
    assert sched.snapshot()["checkpoint_idle"]["pending"] == 0
    l1.release()
    l2.release()


async def test_flag_on_nao_salva_se_checkpoint_on_turn_desligado(tmp_path):
    sched, park, clock, _metrics = _make(
        tmp_path, checkpoint_on_turn=False, checkpoint_defer_busy=True)
    l1 = await sched.submit("s1", "27b", 4096, 64)
    await sched.complete_turn(l1, 4200)
    l1.release()
    await sched._checkpoint_deferred_tick(clock.now())
    rec = sched.vault.get("s1")
    assert rec.v4_snapshot is None and _saves_for(park, "s1") == []
    assert sched.snapshot()["checkpoint_idle"]["pending"] == 0


# ------------------------------------------------------------- flag ON: adiar/drenar


async def test_flag_on_adia_com_vizinho_e_salva_no_ocioso(tmp_path):
    sched, park, clock, _metrics = _make(tmp_path, checkpoint_defer_busy=True)
    l1 = await sched.submit("s1", "27b", 4096, 64)
    l2 = await sched.submit("s2", "27b", 4096, 64)
    assert l1.board == l2.board == "backend-au" and l1.slot != l2.slot

    await sched.complete_turn(l1, 4200)
    assert sched.vault.get("s1").v4_snapshot is None
    assert _saves_for(park, "s1") == []
    snap = sched.snapshot()["checkpoint_idle"]
    assert snap["pending"] == 1
    assert snap["events"]["deferred"]["busy"] == 1
    assert snap["events"]["saved"]["turn"] == 0
    assert snap["pause_count"]["turn"] == 0

    l1.release()
    await sched._checkpoint_deferred_tick(clock.now())
    assert sched.vault.get("s1").v4_snapshot is None, "s2 ainda em voo; nada de save"

    await sched.complete_turn(l2, 4200)
    assert sched.vault.get("s2").v4_snapshot is not None
    snap = sched.snapshot()["checkpoint_idle"]
    assert snap["events"]["saved"]["turn"] == 1
    l2.release()

    await sched._checkpoint_deferred_tick(clock.now())
    assert sched.vault.get("s1").v4_snapshot is not None
    assert len(_saves_for(park, "s1")) == 1
    snap = sched.snapshot()["checkpoint_idle"]
    assert snap["pending"] == 0
    assert snap["events"]["deferred"]["busy"] == 1
    assert snap["events"]["saved"]["idle"] == 1
    assert snap["pause_seconds"]["turn"] > 0
    assert snap["pause_seconds"]["idle"] > 0
    assert snap["pause_count"] == {"turn": 1, "idle": 1, "max_age": 0}


async def test_flag_on_salva_no_teto_sem_copia_mesmo_com_vizinho(tmp_path):
    sched, park, clock, _metrics = _make(
        tmp_path, checkpoint_defer_busy=True, checkpoint_defer_max_s=5.0)
    l1 = await sched.submit("s1", "27b", 4096, 64)
    l2 = await sched.submit("s2", "27b", 4096, 64)
    assert l1.board == l2.board == "backend-au"
    await sched.complete_turn(l1, 4200)
    l1.release()

    clock.t += 4.0
    await sched._checkpoint_deferred_tick(clock.now())
    assert sched.vault.get("s1").v4_snapshot is None
    assert _saves_for(park, "s1") == []

    clock.t += 1.0
    await sched._checkpoint_deferred_tick(clock.now())
    assert sched.vault.get("s1").v4_snapshot is not None
    assert len(_saves_for(park, "s1")) == 1
    snap = sched.snapshot()["checkpoint_idle"]
    assert snap["events"]["saved"]["max_age"] == 1
    assert snap["events"]["saved"]["idle"] == 0
    assert snap["pause_count"]["max_age"] == 1
    assert snap["pending"] == 0
    l2.release()


# ------------------------------------------------------------------------ privacidade


async def test_flag_on_nunca_salva_sessao_privada_no_turno(tmp_path):
    sched, park, clock, _metrics = _make(tmp_path, checkpoint_defer_busy=True)
    l1 = await sched.submit("s-priv", "27b", 4096, 64, no_kv_persist=True)
    await sched.complete_turn(l1, 4200)
    l1.release()
    await sched._checkpoint_deferred_tick(clock.now())
    rec = sched.vault.get("s-priv")
    assert rec.no_kv_persist is True and rec.v4_snapshot is None
    assert _saves_for(park, "s-priv") == []
    assert sched.snapshot()["checkpoint_idle"]["pending"] == 0


async def test_flag_on_marca_privada_descarta_pendente_sem_salvar(tmp_path):
    sched, park, clock, _metrics = _make(tmp_path, checkpoint_defer_busy=True)
    l1 = await sched.submit("s1", "27b", 4096, 64)
    l2 = await sched.submit("s2", "27b", 4096, 64)
    assert l1.board == l2.board == "backend-au"
    await sched.complete_turn(l1, 4200)
    assert sched.snapshot()["checkpoint_idle"]["pending"] == 1

    sched.mark_session_private("s1")
    l1.release()
    l2.release()
    await sched._checkpoint_deferred_tick(clock.now())
    rec = sched.vault.get("s1")
    assert rec.no_kv_persist is True and rec.v4_snapshot is None
    assert _saves_for(park, "s1") == []
    snap = sched.snapshot()["checkpoint_idle"]
    assert snap["pending"] == 0
    assert snap["events"]["dropped"]["private"] >= 1


async def test_flag_on_privacidade_em_voo_durante_drenagem_descarta(tmp_path):
    sched, park, clock, _metrics = _make(
        tmp_path, transport_cls=_HoldTransport, checkpoint_defer_busy=True)
    l1 = await sched.submit("s1", "27b", 4096, 64)
    l2 = await sched.submit("s2", "27b", 4096, 64)
    assert l1.board == l2.board == "backend-au"
    await sched.complete_turn(l1, 4200)
    l1.release()
    l2.release()

    task = asyncio.create_task(sched._checkpoint_deferred_tick(clock.now()))
    await park.started.wait()
    sched.mark_session_private("s1")
    park.release.set()
    await task

    rec = sched.vault.get("s1")
    assert rec.no_kv_persist is True and rec.v4_snapshot is None
    snap = sched.snapshot()["checkpoint_idle"]
    assert snap["pending"] == 0
    assert snap["events"]["dropped"]["private"] >= 1


# ----------------------------------------------------------------------- despejo (T6)


async def test_despejo_continua_salvando_mesmo_com_copia_do_ultimo_turno(tmp_path):
    sched, park, _clock, _metrics = _make(tmp_path, checkpoint_defer_busy=True)
    l1 = await sched.submit("s1", "27b", 4096, 64)
    await sched.complete_turn(l1, 4200)
    l1.release()
    assert len(_saves_for(park, "s1")) == 1
    assert sched.vault.get("s1").v4_snapshot is not None

    ok = await sched._park_session("backend-au", l1.slot, "s1",
                                   sched.boards["backend-au"].model,
                                   reason="eviction")
    assert ok is True
    assert len(_saves_for(park, "s1")) == 2, "sem prova de identidade (T6): despejo salva"


# ------------------------------------------------------------------------ metricas


def test_metricas_checkpoint_idle_render_e_persistencia():
    from pool_proxy.obs.metrics import Metrics

    m = Metrics()
    m.scheduler_checkpoint_event("saved", "idle", 2)
    m.scheduler_checkpoint_event("deferred", "busy", 1)
    m.scheduler_checkpoint_event("failed", "error", 0)          # zero nao conta
    m.scheduler_checkpoint_pause("idle", 0.25)
    m.scheduler_checkpoint_pause("idle", 0.5)
    m.scheduler_checkpoint_pause("idle", -1.0)                  # invalido ignorado
    m.scheduler_checkpoint_pause("idle", float("nan"))
    texto = m.render([])
    assert 'pool_scheduler_checkpoint_idle_total{event="saved",reason="idle"} 2' in texto
    assert 'pool_scheduler_checkpoint_idle_total{event="deferred",reason="busy"} 1' in texto
    assert 'pool_scheduler_checkpoint_pause_seconds_count{reason="idle"} 2' in texto
    assert 'pool_scheduler_checkpoint_pause_seconds_sum{reason="idle"} 0.750000' in texto

    novo = Metrics()
    assert novo.restore_counters(m.counters_payload()) >= 2
    assert novo.scheduler_checkpoint_events[("saved", "idle")] == 2
    assert novo.scheduler_checkpoint_pause_seconds["idle"] == pytest.approx(0.75)
    assert novo.scheduler_checkpoint_pause_count["idle"] == 2
    assert novo.restore_counters({"checkpoint_idle": [["x"], "lixo"],
                                  "checkpoint_pause": [["x", "nao-numero", 1]]}) == 0


# ------------------------------------------- politica 1 no np=1 (fila + ocioso)


async def test_flag_on_idle_delay_adia_e_salva_apos_prazo_sem_uso(tmp_path):
    sched, park, clock, _metrics = _make_np1(
        tmp_path, checkpoint_defer_busy=True, checkpoint_idle_delay_s=10.0)
    l1 = await sched.submit("s1", "27b", 4096, 64)
    await sched.complete_turn(l1, 4200)
    rec = sched.vault.get("s1")
    assert rec.v4_snapshot is None
    assert _cuts_for(park, "s1") == []
    snap = sched.snapshot()["checkpoint_idle"]
    assert snap["pending"] == 1
    assert snap["idle_delay_s"] == pytest.approx(10.0)
    assert snap["events"]["deferred"]["idle"] == 1
    l1.release()

    clock.t += 9.0
    await sched._checkpoint_deferred_tick(clock.now())
    assert rec.v4_snapshot is None and _cuts_for(park, "s1") == []
    clock.t += 1.0
    await sched._checkpoint_deferred_tick(clock.now())
    assert rec.v4_snapshot is not None
    assert len(_cuts_for(park, "s1")) == 1
    snap = sched.snapshot()["checkpoint_idle"]
    assert snap["pending"] == 0
    assert snap["events"]["saved"]["idle"] == 1
    assert snap["pause_count"]["idle"] == 1


async def test_flag_on_idle_delay_mesmo_turno_volta_reseta_sem_save_duplicado(tmp_path):
    sched, park, clock, _metrics = _make_np1(
        tmp_path, checkpoint_defer_busy=True, checkpoint_idle_delay_s=10.0)
    l1 = await sched.submit("s1", "27b", 4096, 64)
    await sched.complete_turn(l1, 4200)
    l1.release()
    assert _cuts_for(park, "s1") == []

    clock.t += 4.0
    l2 = await sched.submit("s1", "27b", 4096, 64)
    assert l2.slot == l1.slot
    clock.t += 8.0
    await sched._checkpoint_deferred_tick(clock.now())
    assert _cuts_for(park, "s1") == [], "turno em voo na mesma sessao nao pode salvar"
    await sched.complete_turn(l2, 8400)
    assert sched.vault.get("s1").v4_snapshot is None
    assert sched.snapshot()["checkpoint_idle"]["pending"] == 1
    l2.release()

    clock.t += 9.0
    await sched._checkpoint_deferred_tick(clock.now())
    assert _cuts_for(park, "s1") == []
    clock.t += 1.0
    await sched._checkpoint_deferred_tick(clock.now())
    assert len(_cuts_for(park, "s1")) == 1, "um unico save para os dois turnos"
    assert sched.vault.get("s1").v4_snapshot is not None


async def test_flag_on_outra_sessao_despeja_antes_nao_salva_de_novo(tmp_path):
    sched, park, clock, _metrics = _make_np1(
        tmp_path, checkpoint_defer_busy=True, checkpoint_idle_delay_s=10.0)
    l1 = await sched.submit("s1", "27b", 4096, 64)
    await sched.complete_turn(l1, 4200)
    l1.release()
    assert _cuts_for(park, "s1") == []

    l2 = await sched.submit("s2", "27b", 4096, 64)
    assert l2.slot == 0
    assert len(_cuts_for(park, "s1")) == 1, "o despejo salva a sessao anterior uma vez"
    assert sched.vault.get("s1").v4_snapshot is not None

    clock.t += 11.0
    await sched._checkpoint_deferred_tick(clock.now())
    assert len(_cuts_for(park, "s1")) == 1, "pendente nao pode salvar de novo no slot de s2"
    snap = sched.snapshot()["checkpoint_idle"]
    assert snap["pending"] == 0
    assert snap["events"]["dropped"]["invalid"] >= 1
    l2.release()


async def test_flag_on_nao_salva_slot_que_ja_tem_outra_sessao(tmp_path):
    sched, park, clock, _metrics = _make_np1(
        tmp_path, checkpoint_defer_busy=True, checkpoint_idle_delay_s=10.0)
    l1 = await sched.submit("s1", "27b", 4096, 64)
    await sched.complete_turn(l1, 4200)
    l1.release()
    board = sched.boards["backend-au"]
    board.mark_slot_used(0, "s2", 4200)

    clock.t += 11.0
    await sched._checkpoint_deferred_tick(clock.now())
    assert _cuts_for(park, "s1") == []
    assert sched.vault.get("s1").v4_snapshot is None
    snap = sched.snapshot()["checkpoint_idle"]
    assert snap["pending"] == 0
    assert snap["events"]["dropped"]["invalid"] >= 1


async def test_flag_on_fila_expira_nao_deixa_pendente_para_sempre(tmp_path):
    sched, park, clock, _metrics = _make_np1(
        tmp_path, checkpoint_defer_busy=True, checkpoint_idle_delay_s=2.0)
    l1 = await sched.submit("s1", "27b", 4096, 64)
    t2 = asyncio.create_task(sched.submit("s2", "27b", 4096, 64, timeout_s=0.1))
    await _espera_fila(sched, 1)

    await sched.complete_turn(l1, 4200)
    assert sched.vault.get("s1").v4_snapshot is None
    assert sched.snapshot()["checkpoint_idle"]["events"]["deferred"]["queued"] == 1

    clock.t += 0.2
    with pytest.raises(QueueTimeoutError):
        await asyncio.wait_for(t2, 1.0)
    assert len(sched.queue) == 0
    l1.release()

    clock.t += 1.9
    await sched._checkpoint_deferred_tick(clock.now())
    assert sched.vault.get("s1").v4_snapshot is not None
    assert len(_cuts_for(park, "s1")) == 1
    assert sched.snapshot()["checkpoint_idle"]["pending"] == 0


async def test_flag_on_teto_max_s_vence_idle_delay(tmp_path):
    sched, park, clock, _metrics = _make_np1(
        tmp_path, checkpoint_defer_busy=True, checkpoint_idle_delay_s=100.0,
        checkpoint_defer_max_s=5.0)
    l1 = await sched.submit("s1", "27b", 4096, 64)
    await sched.complete_turn(l1, 4200)
    l1.release()
    clock.t += 4.0
    await sched._checkpoint_deferred_tick(clock.now())
    assert _cuts_for(park, "s1") == []
    clock.t += 1.0
    await sched._checkpoint_deferred_tick(clock.now())
    assert sched.vault.get("s1").v4_snapshot is not None
    assert len(_cuts_for(park, "s1")) == 1
    snap = sched.snapshot()["checkpoint_idle"]
    assert snap["events"]["saved"]["max_age"] == 1
    assert snap["pending"] == 0


async def test_flag_on_idle_delay_nunca_persiste_sessao_privada(tmp_path):
    sched, park, clock, _metrics = _make_np1(
        tmp_path, checkpoint_defer_busy=True, checkpoint_idle_delay_s=10.0)
    l1 = await sched.submit("s-priv", "27b", 4096, 64, no_kv_persist=True)
    await sched.complete_turn(l1, 4200)
    l1.release()
    clock.t += 11.0
    await sched._checkpoint_deferred_tick(clock.now())
    rec = sched.vault.get("s-priv")
    assert rec.no_kv_persist is True and rec.v4_snapshot is None
    assert _cuts_for(park, "s-priv") == []
    assert sched.snapshot()["checkpoint_idle"]["pending"] == 0


async def test_flag_on_np1_sessoes_alternando_um_save_por_despejo(tmp_path):
    sched, park, clock, _metrics = _make_np1(
        tmp_path, checkpoint_defer_busy=True, checkpoint_idle_delay_s=0.0)
    ordem = ["sA", "sB", "sA", "sB"]
    l = await sched.submit(ordem[0], "27b", 4096, 64)
    assert l.board == "backend-au" and l.slot == 0

    for proxima in ordem[1:]:
        tarefa = asyncio.create_task(sched.submit(proxima, "27b", 4096, 64))
        await _espera_fila(sched, 1)
        atual = l.session_id
        antes = len(_cuts_for(park, atual))
        await sched.complete_turn(l, 4200)
        assert len(_cuts_for(park, atual)) == antes, "fila vai ocupar a placa: adia"
        l.release()
        l = await asyncio.wait_for(tarefa, 1.0)
        assert l.session_id == proxima and l.board == "backend-au" and l.slot == 0
        assert len(_cuts_for(park, atual)) == antes + 1, "despejo salva a sessao anterior uma vez"
        await sched._checkpoint_deferred_tick(clock.now())
        assert len(_cuts_for(park, atual)) == antes + 1, "pendente invalido nao duplica save"

    final = l.session_id
    antes = len(_cuts_for(park, final))
    await sched.complete_turn(l, 4200)
    assert len(_cuts_for(park, final)) == antes + 1, "sem fila e idle_delay=0 salva o ultimo turno"
    l.release()
    total = len([e for e in park.events if e and e[0] == "save_v4"])
    assert total == 4, f"4 turnos np=1 = 4 saves (1 por KV); vieram {total}"
    snap = sched.snapshot()["checkpoint_idle"]
    assert snap["pending"] == 0
    assert snap["events"]["deferred"]["queued"] == 3
