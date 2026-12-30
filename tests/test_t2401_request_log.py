"""t2401 item 1 — `sid` e `slot_state` (residencia virtual na admissao) no request-log.

O que se prova:

* `begin()` cria os dois campos (nulos ate alguem preencher), entao **toda** linha os tem;
* `slot_state` so aceita o vocabulario do G4b (`vram|host|absent`) — valor estranho vira
  `absent`, nunca texto livre (o log continua content-free);
* `sid` e' rotulo opaco: valor com espaco/hash gigante nao entra;
* `App` le a residencia **antes** de o scheduler despejar/restaurar (a decisao da admissao
  aparece na linha, nao o resultado dela);
* no caminho real, um turno com `x-session-id` grava `sid` e `slot_state` no arquivo, e
  `vram`/`host` saem da tabela de posse quando ela existe.
"""
from __future__ import annotations

import asyncio
import json
import os
import types
from pathlib import Path

import pytest

from bench.harness import make_rig
from pool_proxy.obs import request_log as rl
from pool_proxy.app import App
from pool_proxy.obs.metrics import Metrics

BACKEND = "amd"

#: Parque minimo com G4b ligado no escopo `amd`/`35b` (o canario da t2314).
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


# ---------------------------------------------------------------- request_log puro
def test_begin_cria_sid_e_slot_state_para_toda_linha():
    request = {}
    rl.begin(request)
    rec = request[rl.REQLOG_KEY]
    assert rec["sid"] is None and rec["slot_state"] is None


def test_slot_state_so_aceita_vram_host_absent():
    request = {}
    rl.begin(request)
    rl.slot_state(request, "vram")
    assert request[rl.REQLOG_KEY]["slot_state"] == "vram"
    rl.slot_state(request, "HOST")
    assert request[rl.REQLOG_KEY]["slot_state"] == "host"
    rl.slot_state(request, "absent")
    assert request[rl.REQLOG_KEY]["slot_state"] == "absent"
    # qualquer outra coisa (texto livre, None, numero) cai em `absent`
    rl.slot_state(request, "prompt do usuario")
    assert request[rl.REQLOG_KEY]["slot_state"] == "absent"
    rl.slot_state(request, None)
    assert request[rl.REQLOG_KEY]["slot_state"] == "absent"
    assert rl.SLOT_STATES == ("vram", "host", "absent")


def test_session_grava_rotulo_opaco_e_descarta_lixo():
    request = {}
    rl.begin(request)
    rl.session(request, "sessao-01:abc")
    assert request[rl.REQLOG_KEY]["sid"] == "sessao-01:abc"
    rl.session(request, "texto com espacos que nao e' rotulo")
    assert request[rl.REQLOG_KEY]["sid"] is None
    rl.session(request, "x" * 200)
    assert request[rl.REQLOG_KEY]["sid"] is None


def test_registro_nao_leva_conteudo_de_prompt():
    request = {}
    rl.begin(request)
    rl.slot_state(request, "host")
    rl.session(request, "s1")
    linha = json.dumps(request[rl.REQLOG_KEY])
    assert "SEGREDO" not in linha and "messages" not in linha


# ---------------------------------------------------------------- App._virtual_residency
def _fake_app(residencia):
    app = object.__new__(App)
    app.scheduler = types.SimpleNamespace(virtual_residency=residencia)
    return app


def test_app_le_a_residencia_do_scheduler():
    app = _fake_app(lambda sid: "host" if sid == "s1" else "absent")
    assert app._virtual_residency("s1") == "host"
    assert app._virtual_residency("s2") == "absent"


def test_app_sem_scheduler_e_absent():
    app = object.__new__(App)
    app.scheduler = None
    assert app._virtual_residency("s1") == "absent"


# ---------------------------------------------------------------- scheduler
async def test_residencia_virtual_vem_da_tabela_e_flag_off_zera(
        tmp_path, monkeypatch):
    rig = await make_rig(tmp_path, [{"name": BACKEND, "np": 3}], settings=UNITS_SETTINGS)
    try:
        sched = rig.app.scheduler
        assert sched.virt.enabled
        sched.virt.mark_resident("s-vram", BACKEND, 0, 8192)
        sched.virt.mark_parked("s-host", 1024, 8192)
        assert sched.virtual_residency("s-vram") == "vram"
        assert sched.virtual_residency("s-host") == "host"
        assert sched.virtual_residency("desconhecida") == "absent"
        assert sched.virtual_residency(None) == "absent"
        # flag desligada (producao): nenhuma sessao tem residencia virtual
        monkeypatch.setattr(sched.virt.cfg, "enabled", False)
        assert sched.virtual_residency("s-vram") == "absent"
    finally:
        await rig.stop()


# ---------------------------------------------------------------- caminho real
def _reqlog_path() -> Path:
    """Arquivo do `conftest` (o handler do request-log e' um so por processo)."""
    return Path(os.environ["POOL_REQUEST_LOG"])


async def _wait_sid(sid: str, timeout: float = 5.0) -> list[dict]:
    """Linhas do request-log da sessao `sid` (cada teste usa um sid proprio)."""
    path = _reqlog_path()
    loop = asyncio.get_running_loop()
    end = loop.time() + timeout
    while loop.time() < end:
        if path.exists():
            rows = [json.loads(line) for line in
                    path.read_text(encoding="utf-8").splitlines() if line]
            linha = [r for r in rows if r.get("sid") == sid]
            if linha:
                return linha
        await asyncio.sleep(0.02)
    raise AssertionError(f"request-log sem linha sid={sid} em {path}")


async def test_turno_real_grava_sid_e_slot_state(tmp_path):
    rig = await make_rig(tmp_path, [{"name": BACKEND, "np": 3}], settings=UNITS_SETTINGS)
    try:
        sched = rig.app.scheduler
        # sessao residente em VRAM e sessao no cofre: a linha diz o estado da admissao
        sched.virt.mark_resident("s-vram", BACKEND, 0, 8192)
        sched.virt.mark_parked("s-host", 1024, 8192)
        status, _h, text = await rig.request("/v1/chat/completions", {
            "model": "pool",
            "messages": [{"role": "user", "content": "primeiro turno " + "x" * 3000}]},
            headers={"x-session-id": "s-vram"})
        assert status == 200, text
        status2, _h2, text2 = await rig.request("/v1/chat/completions", {
            "model": "pool",
            "messages": [{"role": "user", "content": "turno da sessao no cofre " + "y" * 3000}]},
            headers={"x-session-id": "s-host"})
        assert status2 == 200, text2
        vram = await _wait_sid("s-vram")
        host = await _wait_sid("s-host")
        assert vram[-1]["slot_state"] == "vram"
        assert host[-1]["slot_state"] == "host"
        assert "messages" not in json.dumps(host[-1])
    finally:
        await rig.stop()


async def test_linha_de_503_tambem_leva_sid(tmp_path):
    """O 503 de setup inexistente sai antes da admissao e mesmo assim identifica a sessao."""
    # setup so com o produto `27b`: o pedido de `35b` leva 503 ANTES de qualquer admissao
    vazio = {**UNITS_SETTINGS, "units": {**UNITS_SETTINGS["units"],
                                          "products": {"35b": {"ctx_min": 262144,
                                                                 "prefer": ["backend-ch"]},
                                                         "27b": {"ctx_min": 32768}},
                                          "modes": {"S-MIX": {"placements": [
                                              {"product": "27b", "backend": BACKEND,
                                               "units": ["backend-ch"], "model": "pool",
                                               "ctx": 32768}]}}}}
    rig = await make_rig(tmp_path, [{"name": BACKEND, "np": 1}], settings=vazio)
    try:
        status, headers, text = await rig.request("/v1/chat/completions", {
            "model": "35b",
            "messages": [{"role": "user", "content": "oi"}]},
            headers={"x-session-id": "s-503"})
        assert status == 503, text
        assert "nao existe no setup ativo" in text
        assert headers.get("X-Pool-Reason") == "setup_unavailable"
        linha = await _wait_sid("s-503")
        assert linha[-1]["status"] == 503
        assert linha[-1]["slot_state"] == "absent"
    finally:
        await rig.stop()
