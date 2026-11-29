"""t2299 — G4b P2: sessoes virtuais acima de `np`, **CPU puro e flag OFF**.

O que este arquivo prova (sem GPU, sem engine real, sem producao):

1. **Politica** (`pool_proxy/virtual_slots.py`): CLOCK de segunda chance, invariantes
   (nunca despeja sessao em voo/na fila, nunca despeja `no_kv_persist`), recusa limpa
   (`host_cap` / `too_large`) e o modelo de latencia batendo nas ancoras medidas.
2. **Config**: `units.scheduler.virtual_slots` existe, nasce `enabled: false` e reprova
   valores negativos/perfil invalido.
3. **Integracao com o App real** (engine falsa + relogio virtual, `bench/`): 6 sessoes
   sobre `np=3` — despejo para o cofre v4 no reaproveitamento de slot, restore na
   readmissao, latencia cobrada pelo `CostModel` do engine e visivel no relogio virtual.
4. **Default OFF = comportamento de antes**: nenhum save/restore v4 extra, nenhuma
   metrica de sessoes virtuais.
5. **Travas do parque**: `np`/`ctx` do `u-hip-35b` intocados e a flag desligada no config
   preparado do S-MIX.
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

import aiohttp
import pytest
from aiohttp import web

from bench import FakeEngine
from bench.cost import CostModel
from pool_proxy import config as cfgmod
from pool_proxy.app import App
from pool_proxy.config.schema import VirtSlotsCfg
from pool_proxy.virtual_slots import (KV_BASE_BYTES_35B, KV_BYTES_PER_TOKEN_35B,
                                      RESTORE_MBPS, VirtualSlotPolicy, VirtualSlotRefused)

ROOT = Path(__file__).resolve().parents[1]
HIP35B = ROOT.parents[0] / "amd" / "hip-35b"

V4 = {
    "contract": "mainline-v1.0.0+fork-t2299",
    "family": "mainline-v1.0.0+fork",
    "kv_layout": "upstream-v1.0.0-rotation",
    "state_version": 4,
    "read_versions": [4],
    "write_versions": [4],
}

#: Perfil "35B M-HIP" para a bancada: KV q8_0 de 10 880 B/token e restore na taxa
#: MEDIDA da MI50 (25 MB/s, `pool-proxy-fluxos.md`). E o pior caso do parque.
PROFILE_35B_MHIP = CostModel(prefill_tps=1350, decode_tps=150, save_mbps=400,
                             restore_mbps=RESTORE_MBPS["mi50"],
                             kv_bytes_per_token=KV_BYTES_PER_TOKEN_35B, load_s=10)


def policy(**kw) -> VirtualSlotPolicy:
    cfg = VirtSlotsCfg(enabled=True, **kw)
    return VirtualSlotPolicy(cfg)


# ---------------------------------------------------------------------------
# 1. politica
# ---------------------------------------------------------------------------

def test_clock_second_chance_skips_referenced_then_evicts():
    p = policy()
    p.mark_resident("s0", "b", 0, 1000)
    p.mark_resident("s1", "b", 1, 1000)
    p.note_request("s0")          # s0 segura uma volta
    p.note_request("s1")
    p.mark_resident("s1", "b", 1, 1000)
    first = p.choose_victim("b")
    # primeiro CLOCK: as duas com bit ligado -> cede a menos usada (segunda chance paga)
    assert first is not None and first.session_id in {"s0", "s1"}
    p2 = policy()
    p2.mark_resident("s0", "b", 0, 1000)
    p2.mark_resident("s1", "b", 1, 1000)
    p2.note_request("s0")          # so s0 referenciada
    victim = p2.choose_victim("b")
    assert victim.session_id == "s1"          # a de bit 0 sai primeiro
    assert p2.get("s0").ref is False           # a mao gastou a referencia de s0 antes
    assert p2.choose_victim("b").session_id == "s0"


def test_never_evicts_busy_or_inflight_or_immovable():
    p = policy()
    p.mark_resident("s0", "b", 0, 1000)
    p.mark_resident("s1", "b", 1, 1000)
    p.mark_resident("s2", "b", 2, 1000, movable=False)
    assert p.choose_victim("b", busy={"s0"}, inflight={"s1"}) is None
    assert p.choose_victim("b", inflight={"s0", "s1", "s2"}) is None
    v = p.choose_victim("b")
    assert v.session_id == "s0"                # s2 e imovel, s1 esta em voo? nao aqui: s0
    assert p.choose_victim("b").session_id == "s1"


def test_plan_admission_restores_parked_session_in_free_slot():
    p = policy(restore_mbps=25.0)
    tokens = 32768
    p.mark_resident("s0", "b", 0, tokens)
    p.mark_parked("s0", p.kv_bytes(tokens, "35b"), tokens)
    d = p.plan_admission("s0", "b", product="35b", free_slots=1, tokens=tokens)
    assert d.action == "restore" and not d.refused
    # modelo medido do snapshot v4 do 35B: 188,5 MiB fixos + 12 980 B/token
    nbytes = KV_BASE_BYTES_35B + tokens * KV_BYTES_PER_TOKEN_35B
    assert d.restore_bytes == nbytes
    assert d.restore_s == pytest.approx(nbytes / 1e6 / 25.0)


def test_plan_admission_refuses_on_host_cap_and_too_large():
    p = policy()
    p.mark_resident("s0", "b", 0, 20000)
    cap = 10 * 1024 * 1024          # 10 MiB de cofre: nao cabe o snapshot de s0
    d = p.plan_admission("s9", "b", product="35b", free_slots=0, host_bytes=0,
                         vault_cap=cap)
    assert d.refused and d.reason == "host_cap" and d.victim.session_id == "s0"
    assert p.stats.refused == {"host_cap": 1}
    # teto por sessao: despejar 20000 tokens (217 MB) nao cabe em 100 MiB
    q = policy(max_park_bytes=100 * 1024 * 1024)
    q.mark_resident("s0", "b", 0, 20000)
    d2 = q.plan_admission("s9", "b", free_slots=0)
    assert d2.refused and d2.reason == "too_large"


def test_latency_anchors_match_the_measured_numbers():
    p = policy()
    # ancora medida do 27B: 19,8k tokens na 3090 restauram em 0,8 s (34,8 KiB/token
    # => 689 MB => ~860 MB/s, o restore local de turno quente do pool)
    n27 = p.kv_bytes(19800, "27b")
    assert n27 / 1e6 == pytest.approx(689, abs=2)
    assert p.restore_s(n27, "3090") == pytest.approx(0.8, abs=0.1)
    # ancora medida do 35B no PAR AMD (J1/t2311): 188,5 MiB + 12 980 B/token =>
    # 262 144 tokens = 3,35 GiB (nao os 2,65 GiB do modelo antigo de 10 880 B/token)
    full = p.kv_bytes(262144, "35b")
    assert full == KV_BASE_BYTES_35B + 262144 * KV_BYTES_PER_TOKEN_35B
    assert full / 1024 ** 3 == pytest.approx(3.35, abs=0.01)
    # e o par mede ~950 MB/s: o teto do slot volta em ~3,8 s (nao os ~105 s a 27 MB/s)
    assert p.restore_s(full, "amd_pair") == pytest.approx(full / 1e6 / 950.0)
    assert 3.5 < p.restore_s(full, "amd_pair") < 4.0
    # o pior caso antigo (27B na MI50, 27 MB/s) continua disponivel como perfil
    assert p.restore_s(p.kv_bytes(24500, "27b"), "mi50") == pytest.approx(
        24500 * 34_816 / 1e6 / 27.0)


def test_snapshot_is_pure_data_and_drops_engine_epoch():
    p = policy()
    p.mark_resident("s0", "b", 0, 1000)
    p.note_request("s0")
    p.drop_backend("b")            # restart da engine: KV residente morreu
    snap = p.snapshot()
    assert snap["resident"] == 0
    assert snap["sessions_state"]["s0"]["state"] == "absent"
    json.dumps(snap)               # serializavel (vai no /pool)


#: Tabela de save/restore esperado (s) do 35B no par AMD, por tamanho de KV da sessao.
#: `bytes = 188,5 MiB + 12 980 B/token` (medido, residuo zero nos 5 pontos do J1/t2311);
#: taxas medidas: save ~1 030 MB/s e restore ~950 MB/s (`SAVE_MBPS`/`RESTORE_MBPS`).
SNAPSHOT_TABLE = {
    # tokens: (bytes, save_s @1 030 MB/s, restore_s @950 MB/s)
    8153:   (303_482_516, 0.295, 0.319),
    32681:  (621_855_956, 0.604, 0.655),
    65480:  (1_047_586_976, 1.017, 1.103),
    131218: (1_900_866_216, 1.846, 2.001),
    250018: (3_442_890_216, 3.343, 3.624),
}


def test_tabela_de_restore_por_tamanho_de_kv():
    """O modelo de tamanho/latencia do 35B no par AMD e o MEDIDO no J1 da t2311.

    As ancoras antigas (27 MB/s e 10 880 B/token) erravam a latencia por ~35x e o arquivo
    em 27%; aqui o modelo bate com os 5 arquivos reais do J1 (289,4 / 593,0 / 999,0 /
    1 812,8 / 3 283,4 MiB) e com a mediana de save/restore de cada ponto.
    """
    p = policy()
    for tokens, (nbytes, save_s, restore_s) in SNAPSHOT_TABLE.items():
        got = p.kv_bytes(tokens, "35b")
        assert got == nbytes, (tokens, got, nbytes)
        assert got / 1024 ** 2 == pytest.approx(
            (KV_BASE_BYTES_35B + tokens * KV_BYTES_PER_TOKEN_35B) / 1024 ** 2)
        assert p.park_s(got, "amd_pair") == pytest.approx(save_s, rel=0.02)
        assert p.restore_s(got, "amd_pair") == pytest.approx(restore_s, rel=0.02)
    # no par medido o save deixou de ser ~15x mais barato que o restore: as duas taxas
    # sao da mesma ordem (~1 GB/s), e o restore do teto custa ~3,8 s, nao ~105 s
    full = p.kv_bytes(262144, "35b")
    assert p.park_s(full, "amd_pair") < 4.0
    assert p.restore_s(full, "amd_pair") < 4.0


# ---------------------------------------------------------------------------
# 2. config
# ---------------------------------------------------------------------------

def test_virtual_slots_config_defaults_off_and_validates():
    cfg = cfgmod.from_dict({"backends": [{"name": "a", "url": "http://127.0.0.1:1"}],
                            "settings": {}})
    virt = cfg.settings.units.scheduler.virtual_slots
    assert virt.enabled is False and virt.host_cap_bytes == 0
    on = cfgmod.from_dict({
        "backends": [{"name": "a", "url": "http://127.0.0.1:1"}],
        "settings": {"units": {"scheduler": {"virtual_slots": {
            "enabled": True, "host_cap_bytes": 0, "profile": "mi50",
        }}}},
    }).settings.units.scheduler.virtual_slots
    assert on.enabled is True and on.profile == "mi50"
    with pytest.raises(ValueError):
        cfgmod.from_dict({
            "backends": [{"name": "a", "url": "http://127.0.0.1:1"}],
            "settings": {"units": {"scheduler": {"virtual_slots": {"host_cap_bytes": -1}}}},
        })
    with pytest.raises(ValueError):
        cfgmod.from_dict({
            "backends": [{"name": "a", "url": "http://127.0.0.1:1"}],
            "settings": {"units": {"scheduler": {"virtual_slots": {"profile": "h100"}}}},
        })


def test_travas_do_parque_intocadas_no_35b():
    """`np`/`ctx` do u-hip-35b nao mudam com a flag: a capacidade que cresce e a de sessao."""
    env = (HIP35B / "35b.env").read_text(encoding="utf-8")
    assert "U_HIP_CTX=786432" in env
    assert "U_HIP_NP=3" in env
    preset = (HIP35B / "35b.preset.ini").read_text(encoding="utf-8")
    assert "ctx-size   = 786432" in preset and "parallel     = 3" in preset
    deploy = (ROOT / "deploy" / "config-units-hip35b.yaml").read_text(encoding="utf-8")
    assert "virtual_slots:" in deploy and "enabled: false" in deploy


# ---------------------------------------------------------------------------
# 3./4. integracao com o App real (engine falsa, relogio virtual)
# ---------------------------------------------------------------------------

class _V4Engine(FakeEngine):
    async def capability(self, request):
        return web.json_response({
            "capability": "op_id-terminal-v1",
            "engine_epoch": self.engine_epoch,
            "engine_id": self.engine_id,
            "owner": "pool-proxy",
            "next_seq": self.last_acked + 1,
            "state_contract": dict(V4),
        })


def _config(tmp_path: Path, url: str, engine, *, virtual: dict | None, np: int = 3):
    shared = tmp_path / "slots"
    shared.mkdir(exist_ok=True)
    gguf = tmp_path / "m.gguf"
    gguf.write_bytes(b"gguf-t2299")
    sched = {"enabled": True, "checkpoint_on_turn": False, "rx_thermal_gate": False,
             "migration_saturation_wait_s": 0.1}
    if virtual is not None:
        sched["virtual_slots"] = virtual
    return cfgmod.from_dict({
        "models": ["pool", "35b"],
        "backends": [{
            "name": "amd-block-35b", "url": url, "np": np, "ctx_max": 262144,
            "models": ["pool", "qwen3.6-35b-mhip"], "engine_id": engine.engine_id,
            "engine_owner": "pool-proxy",
            "handoff_model_path": str(gguf), "handoff_gguf_path": str(gguf),
            # o 35B de producao e q8_0/q8_0 (contrato em `contract_for("35b")`)
            "handoff_preset": {"cache-type-k": "q8_0", "cache-type-v": "q8_0"},
            "slotops_ledger_dir": str(tmp_path / "ledger"),
            "prefill_tps": 1350, "decode_tps": 150,
        }],
        "settings": {
            "health_interval_s": 3600.0,
            "handoff_source_dir": str(shared),
            "handoff_target_dir": str(shared),
            "units": {
                "enabled": True, "default_mode": "S-MIX",
                "units": {"u-hip-35b": {"arch": "hip", "vram_gib": 19.2}},
                "products": {"35b": {"ctx_min": 262144, "prefer": ["u-hip-35b"]}},
                "modes": {"S-MIX": {"placements": [{
                    "product": "35b", "backend": "amd-block-35b",
                    "units": ["u-hip-35b"], "model": "qwen3.6-35b-mhip",
                    "ctx": 262144,
                }]}},
                "scheduler": sched,
            },
        },
    })


async def _start(tmp_path: Path, *, virtual: dict | None, np: int = 3, tokens: int = 8192):
    """Engine falsa (snapshot por MB) + App real do pool no loopback."""
    from bench.clock import VirtualClock
    clock = VirtualClock()
    slot_dir = tmp_path / "amd"
    slot_dir.mkdir(exist_ok=True)
    engine = _V4Engine("amd-block-35b", slot_dir, PROFILE_35B_MHIP, clock=clock, np=np)
    engine.snapshot_bytes = True
    await engine.start()
    cfg = _config(tmp_path, engine.url, engine, virtual=virtual, np=np)
    app = App(cfg, clock=clock)
    runner = web.AppRunner(app.build(), handler_cancellation=True)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    url = f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"
    return app, runner, url, engine, clock, tokens


def _prompt(tag: str, tokens: int) -> list[dict]:
    # 4 chars = 1 token no tokenizador da bancada
    body = (tag + "-") * ((tokens * 4) // (len(tag) + 1) + 1)
    return [{"role": "user", "content": body[: tokens * 4]}]


async def _chat(client, url, tag, tokens, max_tokens=8):
    payload = {"model": "35b", "messages": _prompt(tag, tokens), "max_tokens": max_tokens,
               "cache_prompt": True}
    async with client.post(url + "/v1/chat/completions", json=payload) as resp:
        return resp.status, await resp.text()


@pytest.mark.asyncio
async def test_seis_sessoes_sobre_np3_com_flag_ligada(tmp_path):
    """N=6 sessoes, np=3: a 4a..6a despejam a vitima ociosa e a volta custa um restore."""
    app, runner, url, engine, clock, tokens = await _start(
        tmp_path, virtual={"enabled": True, "restore_mbps": 27.0, "profile": "mi50"})
    try:
        async with aiohttp.ClientSession() as client:
            for i in range(6):
                status, text = await _chat(client, url, f"s{i}", tokens)
                assert status == 200, text
            snap = app.scheduler.snapshot()["virtual_slots"]
            board = app.scheduler.snapshot()["boards"]["amd-block-35b"]
            # 3 residentes (np) e as 3 despejadas no cofre
            assert snap["resident"] == 3
            assert snap["host"] == 3
            assert snap["host_bytes"] > 0
            assert {v["resident"] for v in board["resident_sessions"].values()} == {"vram"}
            # despejo = save v4 de verdade, um por sessao que saiu do slot
            assert len(engine.saves) == 3
            # o save foi cobrado pelo tamanho do KV (10 880 B/token), nao por 1 KiB
            for entry in engine.saves.values():
                assert entry["bytes"] == pytest.approx(tokens * KV_BYTES_PER_TOKEN_35B,
                                                       rel=0.01)
            metrics = await _metrics(client, url)
            assert "pool_scheduler_virtual_evictions_total" in metrics
            assert 'pool_scheduler_virtual_sessions{where="host"} 3' in metrics
            # readmissao de s0: restore do snapshot no slot liberado, medido no relogio
            t0 = clock.now()
            status, text = await _chat(client, url, "s0", tokens)
            assert status == 200, text
            assert engine.restores, "a readmissao tinha de restaurar o snapshot v4"
            last = engine.restores[sorted(engine.restores)[-1]]
            expect_s = last["bytes"] / 1e6 / 27.0
            assert last["ms"] / 1000 == pytest.approx(expect_s, rel=0.02)
            assert clock.now() - t0 >= expect_s
            snap2 = app.scheduler.snapshot()["virtual_slots"]
            assert snap2["stats"]["restores"] >= 1
            assert "pool_scheduler_virtual_restores_total" in await _metrics(client, url)
    finally:
        await runner.cleanup()
        await engine.stop()


@pytest.mark.asyncio
async def test_flag_desligada_mantem_o_comportamento_anterior(tmp_path):
    """Sem `virtual_slots` o pool nao chama save/restore v4 por reaproveitamento."""
    app, runner, url, engine, clock, tokens = await _start(tmp_path, virtual=None)
    try:
        async with aiohttp.ClientSession() as client:
            for i in range(6):
                status, text = await _chat(client, url, f"s{i}", tokens)
                assert status == 200, text
            snap = app.scheduler.snapshot()["virtual_slots"]
            assert snap["enabled"] is False and snap["sessions"] == 0
            assert engine.saves == {} and engine.restores == {}
            metrics = await _metrics(client, url)
            assert "pool_scheduler_virtual_" not in metrics
    finally:
        await runner.cleanup()
        await engine.stop()


@pytest.mark.asyncio
async def test_recusa_limpa_quando_o_cofre_nao_cabe(tmp_path):
    """Sem espaco no cofre a admissao recusa (503 com motivo), nao descarta a sessao."""
    app, runner, url, engine, clock, tokens = await _start(
        tmp_path, virtual={"enabled": True, "host_cap_bytes": 1024, "restore_mbps": 25.0})
    try:
        async with aiohttp.ClientSession() as client:
            for i in range(3):
                status, text = await _chat(client, url, f"s{i}", tokens)
                assert status == 200, text
            status, text = await _chat(client, url, "s9", tokens)
            assert status == 503, text
            assert "host_cap" in text
            assert app.scheduler.snapshot()["virtual_slots"]["stats"]["refused"]["host_cap"] >= 1
    finally:
        await runner.cleanup()
        await engine.stop()


@pytest.mark.asyncio
async def test_sessao_em_voo_nao_e_despejada(tmp_path):
    """Invariante: o despejo nunca cai sobre sessao em voo (recusa `victim_busy`)."""
    app, runner, url, engine, clock, tokens = await _start(
        tmp_path, virtual={"enabled": True, "restore_mbps": 27.0})
    try:
        sched = app.scheduler
        board = sched.boards["amd-block-35b"]
        board.mark_slot_used(0, "s0", 1000)
        board.slot_busy.add(0)                      # s0 gerando agora
        sched._inflight_sessions["s0"] = 1
        sched.virt.mark_resident("s0", board.backend, 0, 1000)
        with pytest.raises(VirtualSlotRefused) as exc:
            await sched._park_slot_for(board, 0, "s9")
        assert exc.value.reason == "victim_busy"
        assert engine.saves == {}
    finally:
        await runner.cleanup()
        await engine.stop()


async def _metrics(client, url) -> str:
    async with client.get(url + "/metrics") as resp:
        return await resp.text()
