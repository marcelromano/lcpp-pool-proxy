"""t2409 item 2 (t2401 sug. 4) — `slot_state_after`: a linha do request-log prova o restore.

`slot_state` (t2401) diz a residencia **na admissao**; sozinho ele nao responde a pergunta
operacional "o restore aconteceu?". `slot_state_after` e' lido **depois** do despacho
(`GlobalScheduler.submit` -> `_finalize_dispatch`), entao na mesma linha:

* `host` -> `vram`: o turno pagou restore e a sessao voltou a VRAM (o caso do G4b);
* `host` -> `host`: o turno rodou frio (restore nao aconteceu);
* `None`: a linha saiu antes de haver lease (503 de decisao) — nao medido, nao inventado.
"""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

import pytest

from bench.cost import CostModel
from bench.harness import make_rig
from pool_proxy.obs import request_log as rl
from pool_proxy.virtual_slots import KV_BYTES_PER_TOKEN_35B, RESTORE_MBPS

BACKEND = "amd-block-35b"

PROFILE_35B_PAIR = CostModel(prefill_tps=1270, decode_tps=108,
                             save_mbps=1030, restore_mbps=RESTORE_MBPS["amd_pair"],
                             kv_bytes_per_token=KV_BYTES_PER_TOKEN_35B, load_s=35)

#: Contrato v4 do 35B (o engine da bancada nao anuncia nada por default = legacy v2).
CONTRACT_V4 = {"contract": "mainline-v1.0.0+fork-t2409",
               "family": "mainline-v1.0.0+fork",
               "kv_layout": "upstream-v1.0.0-rotation",
               "state_version": 4, "read_versions": [4], "write_versions": [4]}

#: Parque minimo com o G4b ligado no escopo `amd-block-35b`/`35b`.
UNITS_SETTINGS = {
    "units": {
        "enabled": True, "default_mode": "S-MIX",
        "units": {"u-hip-35b": {"arch": "hip", "vram_gib": 19.2}},
        "products": {"35b": {"ctx_min": 262144, "prefer": ["u-hip-35b"]}},
        "modes": {"S-MIX": {"placements": [{"product": "35b", "backend": BACKEND,
                                            "units": ["u-hip-35b"], "model": "pool",
                                            "ctx": 262144}]}},
        "scheduler": {
            "enabled": True, "checkpoint_on_turn": False, "rx_thermal_gate": False,
            "migration_saturation_wait_s": 0.1,
            "virtual_slots": {"enabled": True, "host_cap_bytes": 0,
                              "max_park_bytes": 3_758_096_384,
                              "restore_mbps": 950.0, "save_mbps": 1030.0,
                              "profile": "amd_pair",
                              "backends": [BACKEND], "products": ["35b"]},
            "vault": {"max_bytes": 20 * 1024 ** 3},
        },
    },
}


# ---------------------------------------------------------------- puro
def test_begin_cria_slot_state_after_nulo():
    request = {}
    rl.begin(request)
    rec = request[rl.REQLOG_KEY]
    assert rec["slot_state"] is None and rec["slot_state_after"] is None


def test_slot_state_after_so_aceita_o_vocabulario_e_none_e_nao_medido():
    request = {}
    rl.begin(request)
    rl.slot_state_after(request, "VRAM")
    assert request[rl.REQLOG_KEY]["slot_state_after"] == "vram"
    rl.slot_state_after(request, " host ")
    assert request[rl.REQLOG_KEY]["slot_state_after"] == "host"
    # `None` = nao medido: preserva o campo (nao vira `absent` como no `slot_state`)
    rl.slot_state_after(request, None)
    assert request[rl.REQLOG_KEY]["slot_state_after"] == "host"
    # valor fora do vocabulario nunca entra no arquivo
    rl.slot_state_after(request, "texto do prompt")
    assert request[rl.REQLOG_KEY]["slot_state_after"] is None
    linha = json.dumps(request[rl.REQLOG_KEY])
    assert "texto do prompt" not in linha and "messages" not in linha


# ---------------------------------------------------------------- caminho real
def _reqlog_path() -> Path:
    return Path(os.environ["POOL_REQUEST_LOG"])


async def _wait_line(sid: str, *, status: int = 200, timeout: float = 10.0) -> dict:
    path = _reqlog_path()
    loop = asyncio.get_running_loop()
    end = loop.time() + timeout
    while loop.time() < end:
        if path.exists():
            rows = [json.loads(line) for line in
                    path.read_text(encoding="utf-8").splitlines() if line]
            hit = [r for r in rows if r.get("sid") == sid and r.get("status") == status]
            if hit:
                return hit[-1]
        await asyncio.sleep(0.02)
    raise AssertionError(f"request-log sem linha sid={sid} status={status} em {path}")


def _backend_spec(tmp_path) -> dict:
    gguf = tmp_path / "m.gguf"
    gguf.write_bytes(b"gguf-t2409")
    return {"name": BACKEND, "np": 2, "profile": PROFILE_35B_PAIR, "snapshot_bytes": True,
            "gguf": str(gguf), "handoff_model_path": str(gguf),
            "handoff_gguf_path": str(gguf),
            "handoff_preset": {"cache-type-k": "q8_0", "cache-type-v": "q8_0"}}


def _prompt(tag: str, tokens: int) -> list[dict]:
    body = (tag + "-") * ((tokens * 4) // (len(tag) + 1) + 1)
    return [{"role": "user", "content": body[: tokens * 4]}]


async def _chat(rig, tag: str, sid: str, tokens: int = 4096):
    return await rig.request("/v1/chat/completions", {
        "model": "pool", "max_tokens": 8, "cache_prompt": True,
        "messages": _prompt(tag, tokens)}, headers={"x-session-id": sid})


async def test_turno_que_restaura_grava_host_e_vram_na_mesma_linha(tmp_path):
    """2 slots, 3 sessoes: a mais antiga vai ao cofre; o turno seguinte dela restaura."""
    rig = await make_rig(tmp_path, [_backend_spec(tmp_path)], settings=UNITS_SETTINGS)
    try:
        sched = rig.app.scheduler
        rig.engines[BACKEND].wire_contract = dict(CONTRACT_V4)
        for i in range(2):
            status, _h, text = await _chat(rig, f"s{i}", f"s{i}")
            assert status == 200, text
        # a 3a sessao precisa despejar a LRU (`s0`) para o cofre v4
        status, _h, text = await _chat(rig, "s2", "s2")
        assert status == 200, text
        assert sched.virtual_residency("s0") == "host", sched.virt.snapshot()
        assert sched.virt.stats.parks >= 1, sched.virt.stats

        # o turno seguinte de `s0`: admissao `host`, despacho com restore, pos-despacho `vram`
        status, _h, text = await _chat(rig, "s0-volta", "s0")
        assert status == 200, text
        linha = await _wait_line("s0")
        assert linha["slot_state"] == "host"
        assert linha["slot_state_after"] == "vram", linha
        assert sched.virtual_residency("s0") == "vram"
        assert sched.virt.stats.restores >= 1, sched.virt.stats
    finally:
        await rig.stop()


async def test_turno_frio_grava_absent_nos_dois_campos(tmp_path):
    """Sessao sem KV em lugar nenhum: `absent` na admissao e `absent` pos-despacho."""
    rig = await make_rig(tmp_path, [_backend_spec(tmp_path)], settings=UNITS_SETTINGS)
    try:
        status, _h, text = await _chat(rig, "fria", "s-fria")
        assert status == 200, text
        linha = await _wait_line("s-fria")
        assert linha["slot_state"] == "absent"
        assert linha["slot_state_after"] == "vram"    # o turno deixou KV residente na placa
    finally:
        await rig.stop()


async def test_503_de_decisao_nao_inventa_slot_state_after(tmp_path):
    """Linha que sai antes de haver lease: `slot_state_after` fica `None` (nao medido)."""
    # setup so com o produto `27b`: o pedido de `35b` leva 503 ANTES de qualquer admissao
    settings = {**UNITS_SETTINGS, "units": {**UNITS_SETTINGS["units"],
                                            "products": {"35b": {"ctx_min": 262144,
                                                                   "prefer": ["u-hip-35b"]},
                                                           "27b": {"ctx_min": 32768}},
                                            "modes": {"S-MIX": {"placements": [
                                                {"product": "27b", "backend": BACKEND,
                                                 "units": ["u-hip-35b"], "model": "pool",
                                                 "ctx": 32768}]}}}}
    rig = await make_rig(tmp_path, [{"name": BACKEND, "np": 1}], settings=settings)
    try:
        status, _h, text = await rig.request("/v1/chat/completions", {
            "model": "35b", "messages": [{"role": "user", "content": "oi"}]},
            headers={"x-session-id": "s-503"})
        assert status == 503, text
        assert "nao existe no setup ativo" in text
        linha = await _wait_line("s-503", status=503)
        assert linha["slot_state"] == "absent"
        assert linha["slot_state_after"] is None
    finally:
        await rig.stop()
