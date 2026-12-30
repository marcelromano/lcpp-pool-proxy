"""t2409 item 1 (t2401 sug. 6) — reconcile do boot pendente ate a saude voltar.

O reconcile do boot (t2401/t2395) e' "nao sei => nada": se o pool sobe junto com a engine, o
`/slots` ainda responde 500 e a tabela de sessoes virtuais fica **sem prova** — justamente a
janela em que a t2393 §5.2 fotografou sessao `vram` fantasma. Aqui a placa cujo `/slots` nao
pode ser lido no boot e' marcada em `App._virt_reconcile_pending` (e em
`GlobalScheduler._virt_reconcile_unread`) e a reconciliacao e' refeita no **primeiro sample de
saude bom**, sem restart e sem esperar troca de epoch.

Prova: (a) boot mudo => pendente e nada e' reconciliado por duvida; (b) sample de saude com o
`/slots` ainda mudo mantem a pendencia; (c) `/slots` volta => a fantasma vira `absent` e a
pendencia fecha; (d) boot legivel nao deixa pendencia (comportamento anterior intacto).
"""
from __future__ import annotations

import pytest

from bench.harness import make_rig

BACKEND = "amd"

#: Parque minimo com o G4b ligado no escopo `amd`/`35b` (o canario da t2314).
UNITS_SETTINGS = {
    "units": {
        "enabled": True, "default_mode": "S-MIX",
        "units": {"backend-ch": {"arch": "hip", "vram_gib": 19.2}},
        "products": {"35b": {"ctx_min": 262144, "prefer": ["backend-ch"]}},
        "modes": {"S-MIX": {"placements": [{"product": "35b", "backend": BACKEND,
                                            "units": ["backend-ch"], "model": "pool",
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


async def test_boot_com_slots_mudo_marca_pendente_e_reconcilia_na_saude(tmp_path):
    """Engine subindo junto com o pool: o boot nao reconcilia, a saude boa reconcilia."""
    rig = await make_rig(tmp_path, [{"name": BACKEND, "np": 3, "fail": "slots"}],
                         settings=UNITS_SETTINGS)
    try:
        sched = rig.app.scheduler
        assert sched.virt.enabled
        # (a) boot leu "nao sei": a placa ficou pendente e nada foi reconciliado por duvida
        assert rig.app._virt_reconcile_pending == {BACKEND}
        assert sched.virt_reconcile_unread() == {BACKEND}
        assert sched.virt.stats.reconciled == 0
        # fantasma da t2393 §5.2 (sessao `vram` num slot que o engine nao confirmaria)
        sched.virt.mark_resident("fantasma", BACKEND, 2, 4096)
        assert sched.virtual_residency("fantasma") == "vram"

        # (b) o engine esta de pe no /health mas o /slots segue mudo: continua pendente
        await rig.app.check_all()
        assert rig.app.pool.states[BACKEND].healthy
        await rig.app._reconcile_pending_virtual_on_health()
        assert sched.virtual_residency("fantasma") == "vram"    # nao age por duvida
        assert rig.app._virt_reconcile_pending == {BACKEND}

        # (c) a engine termina de subir: o primeiro sample bom reconcilia e fecha a pendencia
        rig.engines[BACKEND].fail = ""
        await rig.app.check_all()
        assert rig.app.pool.states[BACKEND].healthy
        await rig.app._reconcile_pending_virtual_on_health()
        assert sched.virtual_residency("fantasma") == "absent"
        assert sched.metrics.scheduler_virtual_reconciled[BACKEND] == 1
        assert rig.app._virt_reconcile_pending == set()
        assert sched.virt_reconcile_unread() == set()

        # idempotente: sem pendencia o hook da saude nao faz nada
        await rig.app._reconcile_pending_virtual_on_health()
        assert sched.metrics.scheduler_virtual_reconciled[BACKEND] == 1
    finally:
        await rig.stop()


async def test_boot_legivel_nao_deixa_pendencia(tmp_path):
    """Com o `/slots` respondendo no boot o comportamento e' o de antes (nada pendente)."""
    rig = await make_rig(tmp_path, [{"name": BACKEND, "np": 3}], settings=UNITS_SETTINGS)
    try:
        sched = rig.app.scheduler
        assert rig.app._virt_reconcile_pending == set()
        assert sched.virt_reconcile_unread() == set()
        # a fantasma injetada DEPOIS do boot so e' corrigida quando alguem reconcilia de novo
        sched.virt.mark_resident("fantasma", BACKEND, 2, 4096)
        await rig.app.check_all()
        await rig.app._reconcile_pending_virtual_on_health()
        assert sched.virtual_residency("fantasma") == "vram"
    finally:
        await rig.stop()


async def test_placa_sem_saude_nao_e_reconciliada_pelo_hook(tmp_path):
    """Backend down nao entra no sample bom: a pendencia espera o backend voltar."""
    rig = await make_rig(tmp_path, [{"name": BACKEND, "np": 3}], settings=UNITS_SETTINGS)
    try:
        sched = rig.app.scheduler
        st = rig.app.pool.states[BACKEND]
        sched.virt.mark_resident("fantasma", BACKEND, 2, 4096)
        # simula "o boot nao leu" com a placa fora (down): o hook nao pode agir
        rig.app._virt_reconcile_pending = {BACKEND}
        st.healthy = False
        await rig.app._reconcile_pending_virtual_on_health()
        assert rig.app._virt_reconcile_pending == {BACKEND}
        assert sched.virtual_residency("fantasma") == "vram"

        # backend voltou: agora sim
        st.healthy = True
        await rig.app._reconcile_pending_virtual_on_health()
        assert sched.virtual_residency("fantasma") == "absent"
        assert rig.app._virt_reconcile_pending == set()
    finally:
        await rig.stop()


async def test_reconcile_com_flag_off_nao_marca_pendencia(tmp_path):
    """Flag do G4b desligada (producao): reconciliar nao tem o que provar nem pendencia."""
    rig = await make_rig(tmp_path, [{"name": BACKEND, "np": 3, "fail": "slots"}],
                         settings=UNITS_SETTINGS)
    try:
        sched = rig.app.scheduler
        sched.virt.cfg.enabled = False
        assert await sched.reconcile_virtual_sessions() == 0
        assert sched.virt_reconcile_unread() == set()
    finally:
        await rig.stop()
