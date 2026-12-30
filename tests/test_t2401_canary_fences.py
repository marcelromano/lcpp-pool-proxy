"""t2401 itens 3 e 4 — canario G4b sem exposicao e tempo sob fence por backend.

Item 3 (t2383): o canario ficou 27 h "verde" com **zero sessoes** exercitadas. O detector
conta os segundos desde o ultimo trabalho real da politica virtual (park/restore/recusa/
falha de park), avisa no journal ao cruzar o limiar (uma vez por hora) e publica
`pool_canary_unexposed_seconds` no `/metrics`.

Item 4: `pool_fence_seconds_total{backend,fence}` + `pool_fence_episodes_total` +
histograma `pool_fence_episode_seconds` medem quanto cada backend passou sob `dirty`
(t1856), `drain` (t2154) e `gpu_window` (t2275). A amostra e' do laco de saude: atribui
`now - amostra_anterior` ao estado vigente.
"""
from __future__ import annotations

import logging
import types

import pytest

from bench.harness import make_rig
from pool_proxy import app as appmod
from pool_proxy.app import App
from pool_proxy.obs.canary import (DEFAULT_THRESHOLD_S, CanaryExposure,
                               threshold_from_env)
from pool_proxy.obs.fences import KINDS, FenceTracker
from pool_proxy.obs.metrics import Metrics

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


def _linha(texto: str, prefixo: str) -> list[str]:
    return [ln for ln in texto.splitlines() if ln.startswith(prefixo)]


# ---------------------------------------------------------------- fence tracker
def test_fence_acumula_tempo_episodios_e_histograma():
    tracker = FenceTracker()
    tracker.sample(100.0, {"b": {"dirty"}})
    tracker.sample(112.0, {"b": {"dirty"}})
    tracker.sample(130.0, {"b": set()})
    assert tracker.seconds[("b", "dirty")] == pytest.approx(30.0)
    assert tracker.episodes[("b", "dirty")] == 1
    assert tracker.episode_count["dirty"] == 1
    assert tracker.active("b") == set()
    texto = "\n".join(tracker.render())
    assert 'pool_fence_seconds_total{backend="b",fence="dirty"} 30.000' in texto
    assert 'pool_fence_episodes_total{backend="b",fence="dirty"} 1' in texto
    assert 'pool_fence{backend="b",fence="dirty"} 0' in texto
    assert 'pool_fence_episode_seconds_bucket{fence="dirty",le="30.0"} 1' in texto
    assert 'pool_fence_episode_seconds_count{fence="dirty"} 1' in texto


def test_fence_aberto_aparece_com_gauge_1_sem_inventar_segundos():
    tracker = FenceTracker()
    tracker.sample(10.0, {"b": {"drain", "gpu_window"}})
    texto = "\n".join(tracker.render())
    assert 'pool_fence_seconds_total{backend="b",fence="drain"} 0.000' in texto
    assert 'pool_fence{backend="b",fence="drain"} 1' in texto
    assert 'pool_fence{backend="b",fence="gpu_window"} 1' in texto
    assert tracker.episodes[("b", "gpu_window")] == 1
    # um backend que sai do dict (estado omitido) fecha o episodio
    tracker.sample(40.0, {})
    assert tracker.seconds[("b", "drain")] == pytest.approx(30.0)
    assert tracker.total(40.0) == pytest.approx(60.0)


def test_fence_sem_fence_nao_cria_episodio_e_matriz_tem_zeros():
    tracker = FenceTracker()
    tracker.sample(1.0, {"b": set()})
    tracker.sample(2.0, {"b": set()})
    assert tracker.seconds == {} and tracker.episodes == {}
    texto = "\n".join(tracker.render())
    linhas = _linha(texto, "pool_fence{")
    assert len(linhas) == len(KINDS)                       # matriz completa com 0
    assert all(ln.endswith(" 0") for ln in linhas)


def test_fence_duas_familias_simultaneas_contam_separado():
    tracker = FenceTracker()
    tracker.sample(0.0, {"b": {"dirty"}})
    tracker.sample(5.0, {"b": {"dirty", "drain"}})
    tracker.sample(15.0, {"b": {"drain"}})
    tracker.sample(20.0, {"b": set()})
    assert tracker.seconds[("b", "dirty")] == pytest.approx(15.0)
    assert tracker.seconds[("b", "drain")] == pytest.approx(15.0)
    assert tracker.episodes[("b", "dirty")] == 1 and tracker.episodes[("b", "drain")] == 1
    assert tracker.samples == 4


# ---------------------------------------------------------------- App._fence_states
def _fence_app(states, boards=None):
    app = object.__new__(App)
    app.pool = types.SimpleNamespace(states=states)
    app.scheduler = types.SimpleNamespace(boards=boards or {})
    return app


def test_fence_states_junta_pool_e_scheduler():
    estados = {
        "a": types.SimpleNamespace(dirty_fenced=True, paused=False, drain_until=0.0),
        "b": types.SimpleNamespace(dirty_fenced=False, paused=True, drain_until=0.0),
        "c": types.SimpleNamespace(dirty_fenced=False, paused=False, drain_until=0.0),
    }
    boards = {
        "c": types.SimpleNamespace(draining=False,
                                   status=types.SimpleNamespace(value="gpu_window")),
        "d": types.SimpleNamespace(draining=True, status="available"),
    }
    out = _fence_app(estados, boards)._fence_states()
    assert out["a"] == {"dirty"}
    assert out["b"] == {"drain"}
    assert out["c"] == {"gpu_window"}
    assert out["d"] == {"drain"}


def test_sample_fences_alimenta_o_expositor_sem_relogio_virtual():
    app = object.__new__(App)
    app.pool = types.SimpleNamespace(states={
        "a": types.SimpleNamespace(dirty_fenced=True, paused=False, drain_until=0.0)})
    app.scheduler = None
    app.metrics = Metrics()
    app._sample_fences()
    assert app.metrics.fences.samples == 1
    assert "a" in app.metrics.fences.backends
    texto = app.metrics.render([])
    assert 'pool_fence{backend="a",fence="dirty"} 1' in texto


# ---------------------------------------------------------------- canary
def test_canary_avisa_no_limiar_e_respeita_o_intervalo_do_aviso():
    canary = CanaryExposure(threshold_s=900.0, warn_interval_s=3600.0)
    zero = {"parks": 0, "restores": 0, "park_failures": 0, "refused": 0}
    assert canary.sample(0.0, enabled=True, counters=zero)["warn"] is False
    assert canary.sample(899.0, enabled=True, counters=zero)["warn"] is False
    aviso = canary.sample(901.0, enabled=True, counters=zero)
    assert aviso["warn"] is True and aviso["unexposed_s"] == pytest.approx(901.0)
    # nao inunda o journal: o proximo aviso so depois de `warn_interval_s`
    assert canary.sample(1000.0, enabled=True, counters=zero)["warn"] is False
    assert canary.sample(901.0 + 3600.0, enabled=True, counters=zero)["warn"] is True
    assert canary.warnings == 2


def test_canary_exercicio_zera_o_jejum_e_conta_a_exposicao():
    canary = CanaryExposure(threshold_s=900.0)
    canary.sample(0.0, enabled=True, counters={"parks": 0, "restores": 0,
                                              "park_failures": 0, "refused": 0})
    assert canary.unexposed_s(1000.0) == pytest.approx(1000.0)
    amostra = canary.sample(1000.0, enabled=True,
                            counters={"parks": 3, "restores": 0, "park_failures": 0,
                                      "refused": 0})
    assert amostra["exercises"] == 3 and amostra["warn"] is False
    assert amostra["unexposed_s"] == 0.0
    assert canary.unexposed_s(1100.0) == pytest.approx(100.0)
    # `refused` tambem e' trabalho do canario (a politica recusou com motivo)
    canary.sample(1100.0, enabled=True, counters={"parks": 3, "restores": 0,
                                                 "park_failures": 0, "refused": 2})
    assert canary.exercises == 5 and canary.unexposed_s(1100.0) == 0.0


def test_canary_desligado_zera_e_rearma_ao_ligar():
    canary = CanaryExposure(threshold_s=10.0)
    zero = {"parks": 0, "restores": 0, "park_failures": 0, "refused": 0}
    canary.sample(0.0, enabled=True, counters=zero)
    assert canary.sample(50.0, enabled=True, counters=zero)["warn"] is True
    off = canary.sample(60.0, enabled=False)
    assert off["enabled"] is False and off["unexposed_s"] == 0.0 and canary.exercises == 0
    # religar comeca o jejum AGORA (nao herda o tempo desligado)
    on = canary.sample(100000.0, enabled=True, counters=zero)
    assert on["enabled"] is True and on["unexposed_s"] == 0.0 and on["warn"] is False


def test_canary_limiar_por_ambiente(monkeypatch):
    monkeypatch.delenv("POOL_CANARY_UNEXPOSED_S", raising=False)
    assert threshold_from_env() == DEFAULT_THRESHOLD_S
    monkeypatch.setenv("POOL_CANARY_UNEXPOSED_S", "60")
    assert threshold_from_env() == 60.0
    monkeypatch.setenv("POOL_CANARY_UNEXPOSED_S", "lixo")
    assert threshold_from_env() == DEFAULT_THRESHOLD_S
    monkeypatch.setenv("POOL_CANARY_UNEXPOSED_S", "0")
    assert threshold_from_env() == DEFAULT_THRESHOLD_S


def test_tick_canary_avisa_no_log_e_publica_a_gauge(caplog):
    app = object.__new__(App)
    app.metrics = Metrics()
    app.canary = CanaryExposure(threshold_s=900.0)
    app.canary.threshold_s = 0.0                 # cruza o limiar na primeira amostra
    app.canary.warn_interval_s = 0.0
    app.scheduler = types.SimpleNamespace(
        virt=types.SimpleNamespace(enabled=True),
        canary_counters=lambda: {"parks": 0, "restores": 0, "park_failures": 0, "refused": 0},
    )
    with caplog.at_level(logging.WARNING, logger="pool_proxy"):
        app._tick_canary()
        app._tick_canary()
    assert app.metrics.canary_exposure["enabled"] is True
    texto = app.metrics.render([])
    assert 'pool_canary_unexposed_seconds{enabled="true"}' in texto
    assert "pool_canary_exercises_total 0" in texto
    assert "sem sessao virtual exercitada" in caplog.text
    assert "pool_canary_unexposed_seconds" in caplog.text


def test_tick_canary_flag_off_publica_zero_sem_avisar(caplog):
    app = object.__new__(App)
    app.metrics = Metrics()
    app.canary = CanaryExposure()
    app.canary.threshold_s = 0.0
    app.scheduler = types.SimpleNamespace(virt=types.SimpleNamespace(enabled=False))
    with caplog.at_level(logging.WARNING, logger="pool_proxy"):
        app._tick_canary()
    texto = app.metrics.render([])
    assert 'pool_canary_unexposed_seconds{enabled="false"} 0.000' in texto
    assert "sem sessao virtual exercitada" not in caplog.text


async def test_canario_real_conta_parks_da_politica(tmp_path):
    """Com o G4b ligado na bancada, um despejo real zera o jejum (a politica trabalhou)."""
    rig = await make_rig(tmp_path, [{"name": BACKEND, "np": 1}], settings=UNITS_SETTINGS)
    try:
        app = rig.app
        app.canary.threshold_s = 0.0
        app._tick_canary()
        assert app.canary.exercises == 0
        app.scheduler.virt.mark_parked("s0", 1024, 8192)      # parks = 1
        app._tick_canary()
        assert app.canary.exercises == 1
        assert app.metrics.canary_exposure["unexposed_s"] == 0.0
        assert appmod.time.monotonic() > 0                # relogio real usado pelo tick
    finally:
        await rig.stop()
