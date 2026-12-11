"""t2446 — F-148 (boot nao trava no `/slots` de placa ausente) e F-147 (bloco `stt` no `/stats`).

F-148: a reconciliacao de `virtual_slots`/`slot_view` roda **antes** de o pool ficar pronto e
nao tinha prazo. Backend que aceita a conexao e nunca responde (`fail="slots_hang"`, o caso do
LXC parado sem RST) segurava o `await` para sempre — foi o que a t2441 viu como instancia de
staging "sem bind por >40 s" (`work/t2441/evidence/control-host-boot-hang.log`). Dois prazos, os dois
em `units.scheduler.virtual_slots`:

* `reconcile_timeout_s` (default 5 s) — prazo de **uma** leitura de `/slots`; estourar vale o
  mesmo que "nao sei" (`None`) e a placa vai para `slots_view_timeouts` no `/stats`;
* `boot_timeout_s` (default 20 s) — prazo **total** da reconciliacao do boot; estourar encerra
  a reconciliacao e deixa as placas do escopo **pendentes** (`virt_reconcile_scope()`), que o
  laco de saude retoma no primeiro sample bom. Nada e' dado como conferido sem leitura.

F-147: `/stats` ganha o bloco `stt` (`on_demand` url/unit/wait_s/ready_s/idle_s, `warm`,
motivo da recusa vigente, ocupacao e contadores) — antes so o `/metrics` mostrava o
`wait_s` rodando e o coordenador tinha de cruzar com a config viva.
"""
from __future__ import annotations

import time
import types

import pytest

from bench.harness import make_rig
from conftest import assert_keys, assert_subset
from pool_proxy.config.schema import VirtSlotsCfg
from pool_proxy.scheduler import GlobalScheduler

BACKEND = "amd"

#: Parque minimo com o G4b ligado no escopo `amd`/`35b` (o canario da t2314), mais os prazos
#: curtos do teste: 0,3 s por leitura e 1 s para o boot inteiro (tempo de PAREDE, nao virtual).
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
                              "backends": [BACKEND], "products": ["35b"],
                              "reconcile_timeout_s": 0.3, "boot_timeout_s": 1.0},
            "vault": {"max_bytes": 1024 ** 3},
        },
    },
}


def _settings(**virt):
    """`UNITS_SETTINGS` com o bloco `virtual_slots` sobrescrito (kwargs)."""
    s = {k: (dict(v) if isinstance(v, dict) else v) for k, v in UNITS_SETTINGS.items()}
    s["units"] = {**UNITS_SETTINGS["units"]}
    s["units"]["scheduler"] = {**UNITS_SETTINGS["units"]["scheduler"]}
    s["units"]["scheduler"]["virtual_slots"] = {
        **UNITS_SETTINGS["units"]["scheduler"]["virtual_slots"], **virt}
    return s


# --------------------------------------------------------------- F-148: boot
async def test_boot_com_slots_que_nunca_responde_nao_segura_a_subida(tmp_path):
    """Engine que aceita a conexao e nao responde o `/slots`: boot sobe e placa fica pendente."""
    inicio = time.monotonic()
    rig = await make_rig(tmp_path, [{"name": BACKEND, "np": 3, "fail": "slots_hang"}],
                         settings=_settings())
    parede = time.monotonic() - inicio
    try:
        assert rig.app._started is True
        # reproduz o defeito: sem prazo este `await` nunca voltava (a subida nunca terminava).
        assert parede < 5.0, f"boot levou {parede:.1f}s com uma placa muda"
        assert rig.engines[BACKEND].slots_hung >= 1     # a leitura chegou a pendurar
        sched = rig.app.scheduler
        assert sched.virt.enabled
        # "nao sei" nao reconcilia nada e NAO vira "conferido": a placa fica pendente
        assert sched.snapshot()["virtual_slots"]["slots_view_timeouts"] == {BACKEND: 1}
        assert rig.app._virt_reconcile_pending == {BACKEND}
        assert sched.virt_reconcile_unread() == {BACKEND}
        # o `/stats` publica a causa junto com a pendencia
        async with rig.http.get(rig.url + "/stats") as r:
            assert r.status == 200
            body = await r.json()
        assert body["scheduler"]["virtual_slots"]["slots_view_timeouts"] == {BACKEND: 1}
        assert body["scheduler"]["virtual_slots"]["reconcile_pending"] == [BACKEND]
    finally:
        await rig.stop()


async def test_prazo_por_leitura_nao_e_o_prazo_do_boot(tmp_path):
    """`reconcile_timeout_s` alto + `boot_timeout_s` curto: o total manda e encerra o boot."""
    inicio = time.monotonic()
    rig = await make_rig(tmp_path, [{"name": BACKEND, "np": 3, "fail": "slots_hang"}],
                         settings=_settings(reconcile_timeout_s=30.0, boot_timeout_s=0.3))
    parede = time.monotonic() - inicio
    try:
        assert rig.app._started is True
        assert parede < 5.0, f"boot levou {parede:.1f}s com `boot_timeout_s=0.3`"
        sched = rig.app.scheduler
        # o estouro do TOTAL nao conta como leitura estourada (nao houve leitura concluida)
        assert sched.snapshot()["virtual_slots"]["slots_view_timeouts"] == {}
        # ... mas o escopo inteiro fica pendente: sem leitura nada e' dado como conferido
        assert rig.app._virt_reconcile_pending == {BACKEND}
        assert sched.virt_reconcile_scope() == {BACKEND}
    finally:
        await rig.stop()


async def test_saude_boa_retoma_a_pendencia_do_boot(tmp_path):
    """O laco de saude refaz a reconciliacao quando o `/slots` volta a responder."""
    rig = await make_rig(tmp_path, [{"name": BACKEND, "np": 3, "fail": "slots_hang"}],
                         settings=_settings())
    try:
        sched = rig.app.scheduler
        assert rig.app._virt_reconcile_pending == {BACKEND}
        sched.virt.mark_resident("fantasma", BACKEND, 2, 4096)
        assert sched.virtual_residency("fantasma") == "vram"

        rig.engines[BACKEND].fail = ""              # engine terminou de subir
        await rig.app.check_all()
        assert rig.app.pool.states[BACKEND].healthy
        await rig.app._reconcile_pending_virtual_on_health()
        assert sched.virtual_residency("fantasma") == "absent"
        assert rig.app._virt_reconcile_pending == set()
        assert sched.virt_reconcile_unread() == set()
        # o contador de estouro e' historico (nao some quando a leitura volta)
        assert sched.snapshot()["virtual_slots"]["slots_view_timeouts"] == {BACKEND: 1}
    finally:
        await rig.stop()


# --------------------------------------------------- F-148: unidade do `slot_view`
class _Store:
    def __init__(self, slots, delay=0.0):
        self.slots, self.delay, self.calls = slots, delay, 0

    async def slot_view(self, backend, model=""):
        import asyncio
        self.calls += 1
        await asyncio.sleep(self.delay)
        return self.slots


def _sched_stub(store, limite):
    """Só o que `GlobalScheduler.slot_view` usa (evita montar o parque inteiro)."""
    return types.SimpleNamespace(
        unit_router=types.SimpleNamespace(ops=types.SimpleNamespace(store=store)),
        virt=types.SimpleNamespace(cfg=types.SimpleNamespace(reconcile_timeout_s=limite)),
        _virt_view_timeouts={})


async def test_slot_view_estoura_o_prazo_e_devolve_none():
    """/slots que nao responde em `reconcile_timeout_s` = `None` + contador por placa."""
    store = _Store([{"id": 0}], delay=5.0)
    stub = _sched_stub(store, 0.2)
    inicio = time.monotonic()
    assert await GlobalScheduler.slot_view(stub, BACKEND) is None
    assert time.monotonic() - inicio < 2.0
    assert stub._virt_view_timeouts == {BACKEND: 1}
    assert store.calls == 1


async def test_slot_view_com_prazo_zero_mantem_o_comportamento_anterior():
    """`reconcile_timeout_s: 0` desliga o prazo (compatibilidade com a config antiga)."""
    store = _Store([{"id": 0}], delay=0.05)
    stub = _sched_stub(store, 0)
    assert await GlobalScheduler.slot_view(stub, BACKEND) == [{"id": 0}]
    assert stub._virt_view_timeouts == {}


def test_config_dos_prazos_da_reconciliacao():
    """Defaults do schema e validacao (0 desliga; negativo/nao finito/string recusa)."""
    assert VirtSlotsCfg().reconcile_timeout_s == 5.0
    assert VirtSlotsCfg().boot_timeout_s == 20.0

    from pool_proxy.config import from_dict

    def cfg(**virt):
        base = _settings(**virt)
        return from_dict({"backends": [{"name": BACKEND, "url": "http://127.0.0.1:1", "np": 1,
                                       "prefill_tps": 500, "decode_tps": 30}],
                          "settings": base, "models": ["pool"]})

    ok = cfg(reconcile_timeout_s=0, boot_timeout_s=0)
    assert ok.settings.units.scheduler.virtual_slots.reconcile_timeout_s == 0.0
    assert ok.settings.units.scheduler.virtual_slots.boot_timeout_s == 0.0
    for campo in ("reconcile_timeout_s", "boot_timeout_s"):
        with pytest.raises(ValueError):
            cfg(**{campo: -1})
        with pytest.raises(ValueError):
            cfg(**{campo: "10"})


# --------------------------------------------------------------- F-147: `/stats`
async def test_stats_traz_o_bloco_stt(tmp_path):
    """/stats resolve a verificacao do deploy do STT numa leitura (sem abrir o /metrics)."""
    rig = await make_rig(tmp_path, [{"name": BACKEND, "np": 1}], settings={
        "stt": {"cpu_url": "http://127.0.0.1:8098", "cpu_timeout_s": 260,
                "on_demand": {"enabled": False, "url": "http://127.0.0.1:8097",
                              "unit": "u-3090", "companion": "rtx3090-27b",
                              "service": "whisper-turbo", "wait_s": 7,
                              "ready_s": 4, "idle_s": 120}}})
    try:
        async with rig.http.get(rig.url + "/stats") as r:
            assert r.status == 200
            body = await r.json()
        stt = body["stt"]
        # t2480/F-220: contrato ADITIVO (as chaves a mais de um lote novo nao reprovam).
        assert_subset(stt["on_demand"], {
            "enabled": False, "url": "http://127.0.0.1:8097", "unit": "u-3090",
            "service": "whisper-turbo",
            "wait_s": 7.0,               # o valor EM VIGOR (nao o default do schema)
            # t2471/D-01: o orcamento efetivo por motivo (`None` na config = herda `wait_s`)
            "wait_window_s": 7.0, "wait_busy_s": 7.0,
            # t2471/D-02: a politica default do sidecar quente e' a da t2441
            "idle_policy": "idle", "idle_max_s": 1800.0,
            "ready_s": 4.0, "idle_s": 120.0,
        }, onde='stats.stt.on_demand')
        assert stt["warm"] is False
        assert stt["counters"] == {}
        # sem atuador (on_demand desligado) a recusa vigente e' `disabled`
        assert stt["gpu_refusal"] == "disabled"
    finally:
        await rig.stop()


async def test_stats_stt_reflete_sidecar_quente_e_contadores(tmp_path):
    """`warm`/`requests`/contadores do sidecar aparecem no bloco (mesma fonte do /metrics)."""
    rig = await make_rig(tmp_path, [{"name": BACKEND, "np": 1}], settings={
        "stt": {"cpu_url": "http://127.0.0.1:8098",
                "on_demand": {"enabled": False, "url": "http://127.0.0.1:8097"}}})
    try:
        stt = rig.app.stt
        stt.warm = True
        stt.counts["gpu", "200"] += 3
        stt.counts["fallback", "window"] += 2
        stt.counts["wait", "gpu"] += 1
        async with rig.http.get(rig.url + "/stats") as r:
            body = await r.json()
        bloco = body["stt"]
        # t2480/F-220: os valores que este teste verifica, sem proibir campo novo (aditivo).
        assert_subset(bloco, {
            "warm": True,
            "counters": {"fallback": {"window": 2}, "gpu": {"200": 3}, "wait": {"gpu": 1}},
            # t2447: o hedge em vigor e o ultimo desfecho dele (aqui ainda nao houve)
            # t2460/F-163: `discarded_cpu_s`/`hedges_1h` fecham a conta do hedge
            # t2471/F-198: `hedges_total` e' o acumulado (o de 1 h e' janela movel)
            "hedge": {"enabled": False, "eta_limit_s": 0.0, "last": None,
                      "discarded_cpu_s": 0.0, "hedges_1h": 0, "hedges_total": 0},
        }, onde='stats.stt')
        # o bloco nao vaza conteudo nem o caminho local de nada: TODAS as chaves declaradas
        # (o lote que acrescentar campo declara aqui, de proposito — `assert_keys`).
        assert_keys(bloco, {"cpu_url", "on_demand", "warm", "requests", "gpu_busy",
                            "cpu_busy", "need_stop", "gpu_refusal", "hedge", "counters",
                            # t2480: espera por motivo (F-217) e VRAM do companheiro (F-219)
                            "wait", "warm_guard"}, onde='stats.stt')
    finally:
        await rig.stop()
