"""t2413 item 2 — gauge `pool_virtual_reconcile_pending{backend}` + `/stats`.

Sugestao 1 da t2409: a pendencia de reconciliacao das sessoes virtuais (t2395 epoch,
t2409 boot com `/slots` ilegivel) so' existia no journal (`log.info`). O guard nao conseguia
distinguir "pool subiu e a engine nunca respondeu `/slots`" de "esta tudo reconciliado".

Agora a pendencia mora no `GlobalScheduler` (dono unico), e' publicada:

* em `scheduler.snapshot()["virtual_slots"]["reconcile_pending"]` (lista de backends, o que o
  `/stats` entrega); e
* na gauge `pool_virtual_reconcile_pending{backend}` (1/0 por placa conhecida), sempre que o
  G4b esta ligado — 0 e' valor legitimo e aparece no scrape.

As tres origens contam: pendencia de **epoch** (t2395), pendencia do **boot** (t2409, agora no
scheduler) e `/slots` **ilegivel** na ultima reconciliacao.
"""
from __future__ import annotations

import pytest

from bench.harness import make_rig
from pool_proxy.obs.metrics import Metrics

BACKEND = "amd"

UNITS_SETTINGS = {
    "units": {
        "enabled": True, "default_mode": "S-MIX",
        "units": {"u-hip-35b": {"arch": "hip", "vram_gib": 19.2}},
        "products": {"35b": {"ctx_min": 262144, "prefer": ["u-hip-35b"]}},
        "modes": {"S-MIX": {"placements": [{"product": "35b", "backend": BACKEND,
                                            "units": ["u-hip-35b"], "model": "pool",
                                            "ctx": 262144}]}},
        "scheduler": {
            "enabled": True, "rx_thermal_gate": False,
            "virtual_slots": {"enabled": True, "host_cap_bytes": 0,
                              "restore_mbps": 950.0, "save_mbps": 1030.0,
                              "profile": "amd_pair",
                              "backends": [BACKEND], "products": ["35b"]},
            "vault": {"max_bytes": 1024 ** 3},
        },
    },
}


def _gauge(sched) -> dict[str, int]:
    """Le a gauge do scrape do `/metrics` (o que o guard consome)."""
    texto = sched.metrics.render(())
    out: dict[str, int] = {}
    for linha in texto.splitlines():
        if linha.startswith("pool_virtual_reconcile_pending{"):
            corpo, valor = linha.rsplit(" ", 1)
            backend = corpo.split('backend="', 1)[1].rstrip('"}')
            out[backend] = int(float(valor))
    return out


async def test_boot_com_slots_mudo_publica_a_pendencia(tmp_path):
    """A pendencia do boot aparece no `/stats` e na gauge — antes so' no journal."""
    rig = await make_rig(tmp_path, [{"name": BACKEND, "np": 3, "fail": "slots"}],
                         settings=UNITS_SETTINGS)
    try:
        sched = rig.app.scheduler
        assert rig.app._virt_reconcile_pending == {BACKEND}
        assert sched.snapshot()["virtual_slots"]["reconcile_pending"] == [BACKEND]
        assert _gauge(sched) == {BACKEND: 1}
        assert "# TYPE pool_virtual_reconcile_pending gauge" in sched.metrics.render(())

        # o `/slots` volta: o hook da saude reconcilia e a pendencia zera nos dois lugares
        rig.engines[BACKEND].fail = ""
        await rig.app.check_all()
        await rig.app._reconcile_pending_virtual_on_health()
        assert rig.app._virt_reconcile_pending == set()
        assert sched.snapshot()["virtual_slots"]["reconcile_pending"] == []
        assert _gauge(sched) == {BACKEND: 0}
    finally:
        await rig.stop()


async def test_slots_ilegivel_mantem_a_gauge_em_1(tmp_path):
    """Engine de pe no `/health` mas muda no `/slots`: a pendencia continua publicada."""
    rig = await make_rig(tmp_path, [{"name": BACKEND, "np": 3, "fail": "slots"}],
                         settings=UNITS_SETTINGS)
    try:
        sched = rig.app.scheduler
        await rig.app.check_all()
        await rig.app._reconcile_pending_virtual_on_health()
        assert rig.app._virt_reconcile_pending == {BACKEND}
        assert sched.snapshot()["virtual_slots"]["reconcile_pending"] == [BACKEND]
        assert _gauge(sched)[BACKEND] == 1
    finally:
        await rig.stop()


async def test_pendencia_de_epoch_tambem_entra_no_snapshot_e_na_gauge(tmp_path):
    """A origem t2395 (epoch mudou) usa a mesma gauge — nao so' a do boot."""
    rig = await make_rig(tmp_path, [{"name": BACKEND, "np": 3}], settings=UNITS_SETTINGS)
    try:
        sched = rig.app.scheduler
        sched._virt_reconcile_pending.add(BACKEND)
        sched._publish_board_metrics()
        assert sched.snapshot()["virtual_slots"]["reconcile_pending"] == [BACKEND]
        assert _gauge(sched)[BACKEND] == 1
        # reconciliou no worker: a pendencia sai e a gauge acompanha
        await sched._reconcile_pending_virtual()
        assert sched.snapshot()["virtual_slots"]["reconcile_pending"] == []
        assert _gauge(sched)[BACKEND] == 0
    finally:
        await rig.stop()


async def test_flag_off_nao_publica_a_gauge(tmp_path):
    """G4b desligado (producao): nada de pendencia e nada de metrica."""
    rig = await make_rig(tmp_path, [{"name": BACKEND, "np": 3, "fail": "slots"}],
                         settings=UNITS_SETTINGS)
    try:
        sched = rig.app.scheduler
        sched.virt.cfg.enabled = False
        sched.set_virt_boot_pending({BACKEND})
        assert sched.snapshot()["virtual_slots"]["reconcile_pending"] == [BACKEND]
        assert "pool_virtual_reconcile_pending" not in sched.metrics.render(())
    finally:
        await rig.stop()


def test_metricas_renderiza_zero_para_placa_sem_pendencia():
    """0 e' valor legitimo: o scrape mostra a placa, senao o guard nao ve a metrica."""
    m = Metrics()
    m.set_virtual_reconcile_pending({"amd-block-35b": 0, "rtx3090-27b": 1})
    texto = m.render(())
    assert 'pool_virtual_reconcile_pending{backend="amd-block-35b"} 0' in texto
    assert 'pool_virtual_reconcile_pending{backend="rtx3090-27b"} 1' in texto
    m.set_virtual_reconcile_pending(None)
    assert "pool_virtual_reconcile_pending" not in m.render(())
