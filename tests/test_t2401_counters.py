"""t2401 item 2 — contadores de `virtual_slots`/`unit_state_ops` sobrevivem ao restart.

O que se prova:

* o retrato e' **atomico**: `tmp` no mesmo diretorio + `os.replace`, nenhum `.tmp` sobrando
  e o arquivo lido e' sempre um JSON completo e versionado;
* leitor tolerante: arquivo ausente, corrompido ou de outra versao = `{}` (o pool sobe com
  contador zerado, nunca falha por causa do retrato);
* escrita que falha **nao levanta** e vira `errors` + `log.warning` (persistir e' observacao);
* `Metrics.restore_counters` soma (contador monotonico: o restart continua de onde parou);
* restart **simulado de verdade**: App com `persist_counters=True` grava o retrato, um
  App novo (mesma config, mesmo arquivo) restaura `pool_unit_state_ops_total` e o bloco
  `virtual_slots` do `/stats`/`/metrics` exatamente com os numeros do processo anterior.
"""
from __future__ import annotations

import json
import logging
import os
import time

import pytest

from bench.harness import make_rig
from pool_proxy.app import App
from pool_proxy.obs.counters import FILENAME, VERSION, CounterStore, counters_path
from pool_proxy.obs.metrics import Metrics
from pool_proxy.obs.paths import state_path

BACKEND = "amd"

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


# ---------------------------------------------------------------- CounterStore
def _payload() -> dict:
    return {"unit_state_ops": [[BACKEND, "save", "ok", 7], [BACKEND, "save", "empty", 1]],
            "virtual_slots": {"parks": 3, "restores": 2, "restore_bytes": 4096,
                              "restore_s": 0.75, "refused": {"host_cap": 1}}}


def test_retrato_roundtrip_com_versao_e_sem_tmp_sobrando(tmp_path):
    path = tmp_path / "state" / FILENAME
    store = CounterStore(str(path))
    assert store.save(_payload()) is True
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["version"] == VERSION and data["saved_at"]
    assert data["unit_state_ops"] == _payload()["unit_state_ops"]
    assert not list(path.parent.glob("*.tmp*"))          # escrita atomica: nada no meio
    outro = CounterStore(str(path))
    lido = outro.load()
    assert lido["virtual_slots"] == _payload()["virtual_slots"]
    assert outro.loads == 1


def test_default_do_arquivo_e_o_diretorio_de_estado(monkeypatch):
    monkeypatch.delenv("POOL_COUNTERS_FILE", raising=False)
    assert counters_path() == state_path(FILENAME)
    monkeypatch.setenv("POOL_COUNTERS_FILE", "/tmp/outro/counters.json")
    assert counters_path() == "/tmp/outro/counters.json"


def test_load_tolera_ausente_corrompido_e_versao_antiga(tmp_path, caplog):
    path = tmp_path / FILENAME
    store = CounterStore(str(path))
    assert store.load() == {}                        # ausente
    path.write_text("{isto nao e' json", encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger="pool_proxy.counters"):
        assert store.load() == {}
    assert store.errors == 1 and "ilegivel" in caplog.text
    path.write_text(json.dumps({"version": VERSION + 1, "parks": 9}), encoding="utf-8")
    assert store.load() == {}


def test_falha_de_escrita_nao_levanta_e_conta(tmp_path, caplog):
    bloqueio = tmp_path / "arquivo"
    bloqueio.write_text("x", encoding="utf-8")       # diretorio impossivel: e' um arquivo
    store = CounterStore(str(bloqueio / FILENAME))
    with caplog.at_level(logging.WARNING, logger="pool_proxy.counters"):
        assert store.save(_payload()) is False
    assert store.errors == 1
    assert "falha ao gravar" in caplog.text
    # coletor que estoura tambem e' observacao: False + erro contado, nunca excecao
    assert store.flush(lambda: 1 / 0) is False
    assert store.errors == 2


def test_start_faz_o_primeiro_retrato_e_stop_grava_o_final(tmp_path):
    path = tmp_path / FILENAME
    store = CounterStore(str(path))
    chamadas = {"n": 0}

    def collect():
        chamadas["n"] += 1
        return _payload()

    store.start(collect, interval_s=3600.0)           # so o retrato imediato
    try:
        for _ in range(200):
            if path.exists():
                break
            time.sleep(0.01)
        assert path.exists()
        antes = chamadas["n"]
        store.stop(collect)
        assert chamadas["n"] == antes + 1              # retrato final no shutdown
    finally:
        store.stop()


# ---------------------------------------------------------------- Metrics
def test_restore_counters_soma_e_ignora_lixo():
    metrics = Metrics()
    metrics.unit_state(BACKEND, "save", "ok")
    metrics.unit_save_result("derived_kv_capacity")
    metrics.scheduler_virtual_eviction(BACKEND, "eviction", "ok")
    metrics.scheduler_virtual_restore(BACKEND, "ok")
    metrics.set_scheduler_virtual(1, 2, 300, refused={"host_cap": 1})
    payload = metrics.counters_payload()

    novo = Metrics()
    assert novo.restore_counters(payload) == 6
    assert novo.unit_states[(BACKEND, "save", "ok")] == 1
    assert novo.unit_save["derived_kv_capacity"] == 1
    assert novo.scheduler_virtual_evictions[(BACKEND, "eviction", "ok")] == 1
    assert novo.scheduler_virtual_restores[(BACKEND, "ok")] == 1
    assert novo.scheduler_virtual_refused == {"host_cap": 1}
    # F-415/t2519#8: o KV perdido por motivo (vindo do delta das recusas) tambem volta
    assert novo.kv_lost == {"host_cap": 1}
    # soma (monotonico), nao substitui
    novo.restore_counters(payload)
    assert novo.unit_states[(BACKEND, "save", "ok")] == 2
    # lixo nunca quebra nem inventa contador
    assert novo.restore_counters({"unit_state_ops": [["a"], "xx", [None, None, None, -3]]}) == 0
    assert novo.restore_counters(None) == 0
    texto = novo.render([])
    assert f'pool_unit_state_ops_total{{backend="{BACKEND}",op="save",result="ok"}} 2' in texto
    assert 'pool_unit_save_total{result="derived_kv_capacity"} 2' in texto   # 1 + soma do retrato


async def test_restore_virt_counters_soma_o_bloco_do_stats(tmp_path):
    """`GlobalScheduler.restore_virt_counters` soma (nao substitui) e tolera lixo."""
    rig = await make_rig(tmp_path, [{"name": BACKEND, "np": 1}], settings=UNITS_SETTINGS)
    try:
        sched = rig.app.scheduler
        sched.virt.mark_parked("s0", 1024, 8192)       # parks = 1 neste processo
        n = sched.restore_virt_counters({
            "parks": 2, "restores": 3, "park_failures": 1, "evictions": 0,
            "restore_bytes": 4096, "restore_s": 0.5, "reconciled": 1,
            "refused": {"host_cap": 2, "lixo": -1}, "desconhecido": 9,
        })
        contadores = sched.virt_counters()
        assert contadores["parks"] == 3 and contadores["restores"] == 3
        assert contadores["park_failures"] == 1 and contadores["restore_bytes"] == 4096
        assert contadores["restore_s"] == pytest.approx(0.5)
        assert contadores["reconciled"] == 1 and contadores["refused"] == {"host_cap": 2}
        assert n == 7        # parks/restores/park_failures/bytes/s/reconciled/refused
        assert sched.virt.snapshot(int(sched.cfg.vault.max_bytes))["stats"]["parks"] == 3
        assert sched.restore_virt_counters(None) == 0
        assert sched.restore_virt_counters({}) == 0
    finally:
        await rig.stop()


# ---------------------------------------------------------------- restart simulado
def _contar(rig) -> None:
    app = rig.app
    app.metrics.unit_state(BACKEND, "save", "ok")
    app.metrics.unit_state(BACKEND, "save", "ok")
    app.metrics.unit_state(BACKEND, "save", "refused:sem_tokens")
    app.metrics.scheduler_virtual_eviction(BACKEND, "eviction", "ok")
    app.metrics.scheduler_virtual_restore(BACKEND, "ok")
    app.metrics.set_scheduler_virtual(1, 1, 2048, refused={"host_cap": 2})
    virt = app.scheduler.virt
    virt.stats.parks = 4
    virt.stats.restores = 3
    virt.stats.park_failures = 1
    virt.stats.restore_bytes = 8192
    virt.stats.restore_s = 1.25
    virt.stats.reconciled = 2
    virt.stats.refused = {"host_cap": 2}


async def test_restart_simulado_mantem_unit_state_ops_e_virtual_slots(tmp_path, monkeypatch):
    arquivo = tmp_path / "state" / FILENAME
    monkeypatch.setenv("POOL_COUNTERS_FILE", str(arquivo))
    rig = await make_rig(tmp_path, [{"name": BACKEND, "np": 3}], settings=UNITS_SETTINGS)
    try:
        _contar(rig)
        anterior = rig.app._collect_counters()
        anterior_virt = rig.app.scheduler.virt_counters()
        rig.app.counters = CounterStore(str(arquivo))
        assert rig.app.counters.flush(rig.app._collect_counters) is True

        # "restart do pool": processo novo, mesma config, mesmo arquivo de estado
        novo = App(rig.app.cfg, clock=rig.clock, persist_counters=True)
        novo._restore_counters()
        assert novo.metrics.unit_states[(BACKEND, "save", "ok")] == 2
        assert novo.metrics.unit_states[(BACKEND, "save", "refused:sem_tokens")] == 1
        assert novo.metrics.scheduler_virtual_evictions[(BACKEND, "eviction", "ok")] == 1
        assert novo.metrics.scheduler_virtual_restores[(BACKEND, "ok")] == 1
        assert novo.metrics.scheduler_virtual_refused == {"host_cap": 2}
        assert novo.scheduler.virt_counters() == anterior_virt

        # o numero aparece no expositor do processo novo (o gate do canario le daqui)
        texto = novo.metrics.render([])
        assert f'pool_unit_state_ops_total{{backend="{BACKEND}",op="save",result="ok"}} 2' in texto
        assert "pool_scheduler_virtual_restores_total" in texto
        assert novo.scheduler.snapshot()["virtual_slots"]["stats"]["parks"] == 4
        assert anterior["virtual_slots"]["parks"] == 4
    finally:
        await rig.stop()


async def test_processo_real_sem_restauracao_comeca_zerado(tmp_path, monkeypatch):
    """Sem arquivo (primeira subida) o contador comeca do zero — nada e' inventado."""
    monkeypatch.setenv("POOL_COUNTERS_FILE", str(tmp_path / "state" / FILENAME))
    rig = await make_rig(tmp_path, [{"name": BACKEND, "np": 1}], settings=UNITS_SETTINGS)
    try:
        novo = App(rig.app.cfg, clock=rig.clock, persist_counters=True)
        novo._restore_counters()
        assert novo.metrics.counters_payload()["unit_state_ops"] == []
        assert novo.scheduler.virt_counters()["parks"] == 0
        assert os.path.exists(os.environ["POOL_COUNTERS_FILE"]) is False
    finally:
        await rig.stop()
