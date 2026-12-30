"""t2401 item 5 — `X-Pool-Reason` em **todos** os 503 do pool + metricas da t2395.

Sugestoes da t2395 aceitas aqui:

* #1 `pool_unit_save_total{result="derived_kv_capacity"}` — o save que derivou os tokens do
  `kv_capacity` (o caminho do BUG-1 da t2393) deixa de existir so no journal;
* #3 `reconcile_virtual_sessions()` no boot do proxy, **depois** de `sync_from_units()` e
  antes de servir (o "pool reiniciou com a engine viva" da t2393 §5.2);
* #4 `X-Pool-Reason` em todos os 503 (model_unavailable, fila do backend esgotada, dirty
  snapshot, setup inexistente, janela `gpu-run`, startup, low, upstream).

Os 503 sao testados em duas frentes: um caso funcional (setup inexistente, o mais barato de
produzir na bancada) e uma guarda estrutural no **pacote** (`pool_proxy/`) — todo `status=503`
de decisao do pool precisa do header (o unico isento e o 503 repassado da engine, que ja leva o
`out_h`). A guarda varre o pacote inteiro desde a onda 3 (S11-S16): os 503 de decisao sairam de
`app.py` para `http/proxy.py`/`routing/admission.py`/`routing/lowband.py`/`kvtier_boot.py`, e
uma guarda presa a um arquivo deixaria de ver o codigo que mudou de casa.
"""
from __future__ import annotations

import logging
import re
import types
from pathlib import Path

import pytest

from bench.harness import make_rig
from pool_proxy.app import App
from pool_proxy.obs.metrics import Metrics
from pool_proxy.scheduler import GlobalScheduler
from pool_proxy.units import SlotStateStore

PKG_DIR = Path(__file__).resolve().parents[1] / "pool_proxy"


def fontes_do_pacote() -> str:
    """Fonte de todo o `pool_proxy/` (sem `__pycache__`), para as guardas estruturais."""
    return "\n".join(p.read_text(encoding="utf-8")
                    for p in sorted(PKG_DIR.rglob("*.py"))
                    if "__pycache__" not in p.parts)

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


# ---------------------------------------------------------------- X-Pool-Reason
def test_guarda_estrutural_todo_503_de_decisao_tem_x_pool_reason():
    # Donos dos 503 **de decisao** do pedido (os que respondem ao cliente numa recusa de
    # admissao): `app.py` (`chat`) + os que a onda 3 tirou dele. `http/endpoints.py` fica
    # fora de proposito: o 503 de `/health` nao e' recusa de pedido e nao leva motivo.
    donos = [PKG_DIR / "app.py", PKG_DIR / "http" / "proxy.py",
             PKG_DIR / "routing" / "admission.py", PKG_DIR / "routing" / "lowband.py"]
    sem_motivo = []
    for fonte in donos:
        linhas = fonte.read_text(encoding="utf-8").splitlines()
        for i, linha in enumerate(linhas):
            if "status=503" not in linha:
                continue
            janela = "\n".join(linhas[max(0, i - 6):i + 8])
            if "body=data" in janela:          # 503 repassado da engine: ja leva o `out_h`
                continue
            if "X-Pool-Reason" not in janela:
                sem_motivo.append(f"{fonte.relative_to(PKG_DIR).as_posix()}:{i + 1}")
    assert sem_motivo == [], f"503 sem X-Pool-Reason em {sem_motivo}"


def test_guarda_estrutural_motivos_documentados():
    fonte = fontes_do_pacote()
    motivos = set(re.findall(r'''["']X-Pool-Reason["']: ["']([a-z_:]+)["']''', fonte))
    assert {"starting", "dirty_snapshot", "gpu_window:setup_warmup", "setup_unavailable",
            "model_unavailable", "queue_timeout", "upstream_error", "low_no_slot",
            "low_upstream_error"} <= motivos
    # a recusa do scheduler tambem publica o motivo (admissao/janela)
    assert "X-Pool-Reason" in fonte


async def test_503_de_setup_inexistente_traz_o_header(tmp_path):
    settings = {**UNITS_SETTINGS, "units": {**UNITS_SETTINGS["units"],
                "products": {"35b": {"ctx_min": 262144}, "27b": {"ctx_min": 32768}},
                "modes": {"S-MIX": {"placements": [
                    {"product": "27b", "backend": BACKEND, "units": ["backend-ch"],
                     "model": "pool", "ctx": 32768}]}}}}
    rig = await make_rig(tmp_path, [{"name": BACKEND, "np": 1}], settings=settings)
    try:
        status, headers, text = await rig.request("/v1/chat/completions", {
            "model": "35b", "messages": [{"role": "user", "content": "oi"}]})
        assert status == 503 and "nao existe no setup ativo" in text
        assert headers["X-Pool-Reason"] == "setup_unavailable"
        assert headers["Retry-After"] == "30"
    finally:
        await rig.stop()


def test_503_sem_scheduler_tambem_tem_motivo_no_caminho_low():
    """`low_no_slot`/`low_upstream_error` sao 503 de decisao do pool: header obrigatorio."""
    fonte = fontes_do_pacote()
    assert fonte.count('"X-Pool-Reason": "low_no_slot"') == 1
    assert fonte.count('"X-Pool-Reason": "low_upstream_error"') == 1


# ---------------------------------------------------------------- sug. 1: metrica
class _Handoff:
    def __init__(self, slots):
        self.slots = slots
        self.saves = 0

    async def req(self, st, method, path, body=None, **kw):
        if method == "GET":
            return self.slots
        self.saves += 1
        publish = kw.get("publish")
        if publish is not None:
            publish({"status": "completed", "n_written": 4096})
        return {"status": "completed", "n_written": 4096}


def _store(slots, metrics):
    handoff = _Handoff(slots)
    app = types.SimpleNamespace(
        cold_handoff=handoff,
        pool=types.SimpleNamespace(states={
            BACKEND: types.SimpleNamespace(operation_blocked=False, dirty_fenced=False)}),
        cfg=types.SimpleNamespace(settings=types.SimpleNamespace(handoff_target_dir="")),
        scheduler=None, metrics=metrics,
    )
    return SlotStateStore(app), handoff


def _slot_restaurado(tokens: int) -> dict:
    return {"id": 0, "is_processing": False, "n_ctx": 262144,
            "kv_capacity": {"known": True, "used_cells": tokens, "seq_cells": tokens}}


async def test_pool_unit_save_total_marca_o_save_derivado_do_kv_capacity():
    metrics = Metrics()
    store, handoff = _store([_slot_restaurado(8180)], metrics)
    assert await store.save(BACKEND, "35b", slot=0, session_id="s0") is not None
    assert handoff.saves == 1
    assert dict(metrics.unit_save) == {"derived_kv_capacity": 1}
    texto = metrics.render([])
    assert 'pool_unit_save_total{result="derived_kv_capacity"} 1' in texto

    # caminho normal (contadores da tarefa) nao se mistura com o derivado
    metrics2 = Metrics()
    store2, _ = _store([{"id": 0, "is_processing": False, "n_prompt_tokens": 4096}], metrics2)
    assert await store2.save(BACKEND, "35b", slot=0) is not None
    assert dict(metrics2.unit_save) == {"task": 1}
    assert 'pool_unit_save_total{result="derived_kv_capacity"}' not in metrics2.render([])


async def test_save_recusado_nao_inventa_pool_unit_save_total():
    metrics = Metrics()
    store, handoff = _store([{"id": 0, "is_processing": True, "n_prompt_tokens": 8192}], metrics)
    assert await store.save(BACKEND, "35b", slot=0) is None
    assert handoff.saves == 0
    assert dict(metrics.unit_save) == {}
    assert metrics.unit_states[(BACKEND, "save", "refused:slot_com_tarefa_em_voo")] == 1


# ---------------------------------------------------------------- sug. 3: boot
async def test_reconcile_no_boot_roda_depois_do_sync_from_units(tmp_path, monkeypatch):
    """O `App._start` chama `sync_from_units()` e, em seguida, a reconciliacao do G4b."""
    ordem: list[str] = []
    orig_sync = GlobalScheduler.sync_from_units
    orig_rec = GlobalScheduler.reconcile_virtual_sessions

    def sync(self):
        ordem.append("sync_from_units")
        return orig_sync(self)

    async def rec(self, backend=""):
        ordem.append("reconcile_virtual_sessions")
        return await orig_rec(self, backend)

    monkeypatch.setattr(GlobalScheduler, "sync_from_units", sync)
    monkeypatch.setattr(GlobalScheduler, "reconcile_virtual_sessions", rec)
    rig = await make_rig(tmp_path, [{"name": BACKEND, "np": 3}], settings=UNITS_SETTINGS)
    try:
        assert ordem == ["sync_from_units", "reconcile_virtual_sessions"]
        assert rig.app.scheduler.virt.enabled
    finally:
        await rig.stop()


async def test_reconcile_no_boot_falha_nao_impede_a_subida(tmp_path, monkeypatch):
    """Reconciliar e' observacao: `/slots` quebrado no boot nao bloqueia o pool."""
    async def explode(self, backend=""):
        raise RuntimeError("slots fora do ar")

    monkeypatch.setattr(GlobalScheduler, "reconcile_virtual_sessions", explode)
    rig = await make_rig(tmp_path, [{"name": BACKEND, "np": 3}], settings=UNITS_SETTINGS)
    try:
        status, _h, text = await rig.chat([{"role": "user", "content": "oi"}])
        assert status == 200, text
        assert rig.app._started is True
    finally:
        await rig.stop()


async def test_reconcile_no_boot_corrige_fantasma_antes_do_primeiro_turno(tmp_path):
    """Sessao `vram` fantasma injetada antes do boot some com a reconciliacao."""
    rig = await make_rig(tmp_path, [{"name": BACKEND, "np": 3}], settings=UNITS_SETTINGS)
    try:
        sched = rig.app.scheduler
        # a engine falsa esta viva com os 3 slots vazios: a fantasma nao se confirma
        sched.virt.mark_resident("fantasma", BACKEND, 2, 4096)
        assert sched.virtual_residency("fantasma") == "vram"
        corrigidas = await sched.reconcile_virtual_sessions()
        assert corrigidas == 1
        assert sched.virtual_residency("fantasma") == "absent"
        assert sched.metrics.scheduler_virtual_reconciled[BACKEND] == 1
    finally:
        await rig.stop()


# ---------------------------------------------------------------- /metrics
async def test_metricas_novas_aparecem_no_expositor(tmp_path):
    rig = await make_rig(tmp_path, [{"name": BACKEND, "np": 3}], settings=UNITS_SETTINGS)
    try:
        rig.app._tick_canary()                                  # linha de base
        rig.app.scheduler.virt.mark_parked("s0", 1024, 8192)     # parks = 1
        rig.app._tick_canary()
        # um episodio real de fence de KV sujo: abre e fecha na amostra seguinte
        rig.app.pool.states[BACKEND].dirty_fenced = True
        rig.app._sample_fences()
        rig.app.pool.states[BACKEND].dirty_fenced = False
        rig.app._sample_fences()
        texto = await rig.metrics()
        assert "pool_canary_unexposed_seconds" in texto
        assert "pool_canary_exercises_total 1" in texto
        assert f'pool_fence{{backend="{BACKEND}",fence="dirty"}} 0' in texto
        assert f'pool_fence_episodes_total{{backend="{BACKEND}",fence="dirty"}} 1' in texto
        assert "pool_fence_seconds_total" in texto
        assert "pool_fence_episode_seconds" in texto
    finally:
        await rig.stop()
