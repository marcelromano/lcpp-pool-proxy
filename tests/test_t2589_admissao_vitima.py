"""t2589 — admissao de sessoes virtuais: escolher a vitima ociosa entre TODOS os slots.

O defeito medido em producao (producao, 03/12 01:00-02:12): 198 recusas
`sessoes virtuais: victim_busy` (pico de 50 em 10 min), com os 3 slots do
`backend-b` (np=3) ocupados por sessoes **residentes e ociosas** e o Hermes
desistindo depois de 3 tentativas. `victim_busy` era recusa **imediata** (4-20 ms,
sem fila), ou seja a admissao nem tentava outra vitima nem esperava.

O que estes testes fixam:

1. **Um slot em uso, dois ociosos** (o caso comum): o pedido novo despeja a vitima
   ociosa mais barata e entra — nunca `victim_busy`.
2. **Posse divergente** (`BoardState` diz quem esta no slot, o cofre nao tem a sessao
   como `vram` — reconciliacao/`slot_de_outra_sessao`, migracao, troca de setup): a
   admissao **adota** a posse do board e libera o slot. Antes, todo pedido novo tomava
   503 para sempre (o slot ficava nao-despejavel por ninguem).
3. **Nenhuma vitima despejavel**: o pedido **espera na fila** (`queue_timeout_s`) e so'
   entao recebe 503 com `Retry-After`; se um slot liberar antes, ele e' atendido. Antes
   a recusa era imediata (`victim_busy`), sem backpressure nenhum.
4. Politica pura: `victim_block` separa `absent` (desconhecimento) de `busy`/`inflight`/
   `immovable` (impedimento real) e `eviction_rank(blocked=True)` vai para o fim da fila.
"""
from __future__ import annotations

import asyncio
from pathlib import Path

import aiohttp
import pytest
from aiohttp import web

from bench import FakeEngine
from bench.cost import CostModel
from pool_proxy import config as cfgmod
from pool_proxy.app import App
from pool_proxy.virtual_slots import (KV_BYTES_PER_TOKEN_35B, RESTORE_MBPS, Resident,
                                      VirtualSlotPolicy, eviction_rank, victim_block)
from pool_proxy.config.schema import VirtSlotsCfg
from bench.fakes import V4Engine

ROOT = Path(__file__).resolve().parents[1]

PROFILE_35B_MHIP = CostModel(prefill_tps=1350, decode_tps=150, save_mbps=400,
                             restore_mbps=RESTORE_MBPS["mi50"],
                             kv_bytes_per_token=KV_BYTES_PER_TOKEN_35B, load_s=10)

BACKEND = "backend-b"


# ---------------------------------------------------------------------------
# 1. politica pura
# ---------------------------------------------------------------------------

def _rec(session_id: str, *, state: str = "vram", slot: int | None = 0,
         movable: bool = True) -> Resident:
    return Resident(session_id=session_id, state=state, backend=BACKEND, slot=slot,
                    tokens=1000, movable=movable)


def test_victim_block_separa_desconhecimento_de_impedimento():
    # sem registro / reconciliado como absent: nao e' "em uso", e' desconhecimento
    assert victim_block(None, set(), set()) == "absent"
    assert victim_block(_rec("s", state="absent", slot=None), set(), set()) == "absent"
    # `no_kv_persist` so' proibe SALVAR: ociosa pode ser descartada; em voo/busy nao
    assert victim_block(_rec("s", movable=False), set(), set()) == ""
    assert victim_block(_rec("s", movable=False), {"s"}, set()) == "busy"
    assert victim_block(_rec("s", movable=False), set(), {"s"}) == "inflight"
    assert victim_block(_rec("s"), {"s"}, set()) == "busy"
    assert victim_block(_rec("s"), set(), {"s"}) == "inflight"
    # ociosa e movel: pode sair
    assert victim_block(_rec("s"), set(), set()) == ""


def test_eviction_rank_bloqueada_vai_para_o_fim_da_fila():
    assert eviction_rank(50_000, blocked=True) == (9, 0)
    # ... e nao vence no desempate nem contra a vitima mais cara
    assert eviction_rank(50_000, blocked=True) > eviction_rank(250_000)
    # privada e' ultimo recurso, depois de qualquer vitima normal (inclusive grande)
    assert eviction_rank(50_000, private=True) == (8, 0)
    assert eviction_rank(50_000, private=True) > eviction_rank(250_000)
    assert eviction_rank(50_000, private=True) < eviction_rank(50_000, blocked=True)


def test_policy_is_evictable_usa_o_mesmo_criterio():
    p = VirtualSlotPolicy(VirtSlotsCfg(enabled=True))
    p.mark_resident("s0", BACKEND, 0, 1000)
    assert p.is_evictable(p.get("s0"), set(), set()) is True
    assert p.is_evictable(p.get("s0"), {"s0"}, set()) is False
    assert p.is_evictable(p.get("s0"), set(), {"s0"}) is False
    p.forget("s0")
    assert p.is_evictable(p.ensure("s0"), set(), set()) is False


# ---------------------------------------------------------------------------
# 2. bancada (engine falsa + App real)
# ---------------------------------------------------------------------------

def _config(tmp_path: Path, url: str, engine, *, virtual: dict | None, np: int = 3,
            interactive_timeout_s: float = 120.0, min_park: int = 0):
    shared = tmp_path / "slots"
    shared.mkdir(exist_ok=True)
    gguf = tmp_path / "m.gguf"
    gguf.write_bytes(b"gguf-t2589")
    sched = {"enabled": True, "checkpoint_on_turn": False, "rx_thermal_gate": False,
             "migration_saturation_wait_s": 0.1,
             "interactive_timeout_s": interactive_timeout_s}
    if virtual is not None:
        sched["virtual_slots"] = {**virtual, "min_park_tokens": min_park}
    return cfgmod.from_dict({
        "models": ["pool", "35b"],
        "backends": [{
            "name": BACKEND, "url": url, "np": np, "ctx_max": 262144,
            "models": ["pool", "qwen3.6-35b-mhip"], "engine_id": engine.engine_id,
            "engine_owner": "pool-proxy",
            "handoff_model_path": str(gguf), "handoff_gguf_path": str(gguf),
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
                "units": {"backend-ch": {"arch": "hip", "vram_gib": 19.2}},
                "products": {"35b": {"ctx_min": 262144, "prefer": ["backend-ch"]}},
                "modes": {"S-MIX": {"placements": [{
                    "product": "35b", "backend": BACKEND,
                    "units": ["backend-ch"], "model": "qwen3.6-35b-mhip",
                    "ctx": 262144,
                }]}},
                "scheduler": sched,
            },
        },
    })


async def _start(tmp_path: Path, *, virtual: dict | None, np: int = 3,
                 interactive_timeout_s: float = 120.0, min_park: int = 0):
    from bench.clock import VirtualClock
    clock = VirtualClock()
    slot_dir = tmp_path / "amd"
    slot_dir.mkdir(exist_ok=True)
    engine = V4Engine(BACKEND, slot_dir, PROFILE_35B_MHIP, clock=clock, np=np,
                      contract="mainline-v1.0.0+fork-t2299")
    engine.snapshot_bytes = True
    await engine.start()
    cfg = _config(tmp_path, engine.url, engine, virtual=virtual, np=np,
                  interactive_timeout_s=interactive_timeout_s, min_park=min_park)
    app = App(cfg, clock=clock)
    runner = web.AppRunner(app.build(), handler_cancellation=True)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    url = f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"
    return app, runner, url, engine, clock


def _prompt(tag: str, tokens: int) -> list[dict]:
    body = (tag + "-") * ((tokens * 4) // (len(tag) + 1) + 1)
    return [{"role": "user", "content": body[: tokens * 4]}]


async def _chat(client, url, tag, tokens=8192, max_tokens=8):
    payload = {"model": "35b", "messages": _prompt(tag, tokens), "max_tokens": max_tokens,
               "cache_prompt": True}
    async with client.post(url + "/v1/chat/completions", json=payload) as resp:
        return resp.status, await resp.text(), dict(resp.headers)


def _resident(sched, engine, slot: int, sid: str, tokens: int, *, virt: bool = True,
              movable: bool = True, busy: bool = False, inflight: bool = False):
    """Sessao residente: board + (opcional) cofre + engine (para o save ter KV)."""
    board = sched.boards[BACKEND]
    board.mark_slot_used(slot, sid, tokens)
    engine.slot_tokens[slot] = list(range(tokens))
    if virt:
        sched.virt.mark_resident(sid, BACKEND, slot, tokens, movable=movable)
    if busy:
        board.slot_busy.add(slot)
    if inflight:
        sched._inflight_sessions[sid] = 1


# ---------------------------------------------------------------------------
# 3. cenarios de admissao
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_um_slot_em_uso_dois_ociosos_admite_a_sessao_nova(tmp_path):
    """3 slots: um gerando, dois residentes ociosos -> despeja o ocioso mais barato."""
    app, runner, url, engine, clock = await _start(
        tmp_path, virtual={"enabled": True, "restore_mbps": 27.0})
    try:
        sched = app.scheduler
        _resident(sched, engine, 0, "s0", 52_000, busy=True, inflight=True)
        _resident(sched, engine, 1, "s1", 16_000)
        _resident(sched, engine, 2, "s2", 14_000)
        async with aiohttp.ClientSession() as client:
            status, text, headers = await _chat(client, url, "novo")
        assert status == 200, (text, headers)
        # a vitima e' a ociosa mais barata (s2, slot 2), nao a que esta em voo
        assert len(engine.saves) == 1
        assert next(iter(engine.saves.values()))["slot"] == 2
        assert sched.snapshot()["virtual_slots"]["stats"]["refused"] == {}
        # o slot em voo continua intocado
        assert sched.boards[BACKEND].slot_sessions[0] == "s0"
    finally:
        await runner.cleanup()
        await engine.stop()


@pytest.mark.asyncio
async def test_posse_divergente_no_board_nao_trava_a_admissao(tmp_path):
    """O caso da t2589: board com dono em TODOS os slots, cofre sem residencia.

    Depois da reconciliacao (`slot_de_outra_sessao`), da migracao ou da troca de setup, o
    `BoardState` diz quem esta no slot e o cofre tem a sessao como `absent`. Antes: todo
    pedido novo tomava 503 `victim_busy` (o slot nao era despejavel por ninguem). Agora:
    a posse e' adotada e o slot liberado.
    """
    app, runner, url, engine, clock = await _start(
        tmp_path, virtual={"enabled": True, "restore_mbps": 27.0})
    try:
        sched = app.scheduler
        _resident(sched, engine, 0, "s0", 52_000, virt=False)
        _resident(sched, engine, 1, "s1", 16_000, virt=False)
        _resident(sched, engine, 2, "s2", 14_000, virt=False)
        async with aiohttp.ClientSession() as client:
            status, text, headers = await _chat(client, url, "novo")
        assert status == 200, (text, headers)
        stats = sched.snapshot()["virtual_slots"]["stats"]
        assert stats["adopted"] == 1
        assert stats["refused"] == {}
        assert next(iter(engine.saves.values()))["slot"] == 2      # a mais barata
    finally:
        await runner.cleanup()
        await engine.stop()


@pytest.mark.asyncio
async def test_sem_vitima_despejavel_espera_na_fila_e_depois_e_atendida(tmp_path):
    """Nenhuma vitima despejavel: o pedido ESPERA (backpressure) em vez de 503 imediato."""
    app, runner, url, engine, clock = await _start(
        tmp_path, virtual={"enabled": True, "restore_mbps": 27.0},
        interactive_timeout_s=60.0)
    try:
        sched = app.scheduler
        board = sched.boards[BACKEND]
        # dois slots gerando e um privado EM VOO (intocavel) -> nenhum despejavel
        _resident(sched, engine, 0, "s0", 52_000, busy=True, inflight=True)
        _resident(sched, engine, 1, "s1", 16_000, busy=True, inflight=True)
        _resident(sched, engine, 2, "s2", 14_000, movable=False, inflight=True)
        async with aiohttp.ClientSession() as client:
            tarefa = asyncio.create_task(_chat(client, url, "novo", max_tokens=8))

            async def _espera_entrar_na_fila():
                while not sched.queue and not tarefa.done():
                    await asyncio.sleep(0.01)

            # espera do estado real da fila (sem sleep fixo de parede sob carga)
            await asyncio.wait_for(_espera_entrar_na_fila(), timeout=60)
            assert not tarefa.done(), "o pedido tinha de esperar na fila, nao receber 503"
            assert sched.virt.stats.refused == {}
            # libera o slot 1 como se o turno tivesse terminado
            board.slot_busy.discard(1)
            sched._inflight_sessions.pop("s1", None)
            status, text, headers = await asyncio.wait_for(tarefa, timeout=60)
        assert status == 200, (text, headers)
        assert next(iter(engine.saves.values()))["slot"] == 1
    finally:
        await runner.cleanup()
        await engine.stop()


@pytest.mark.asyncio
async def test_sem_vitima_despejavel_recusa_com_retry_after_no_timeout(tmp_path):
    """Estourou a fila: 503 + `Retry-After` e motivo no `X-Pool-Reason` (nao 500, nao mudo)."""
    app, runner, url, engine, clock = await _start(
        tmp_path, virtual={"enabled": True, "restore_mbps": 27.0},
        interactive_timeout_s=0.4)
    try:
        sched = app.scheduler
        _resident(sched, engine, 0, "s0", 52_000, busy=True, inflight=True)
        _resident(sched, engine, 1, "s1", 16_000, busy=True, inflight=True)
        _resident(sched, engine, 2, "s2", 14_000, movable=False, inflight=True)
        async with aiohttp.ClientSession() as client:
            status, text, headers = await _chat(client, url, "novo")
        assert status == 503, text
        assert headers.get("Retry-After")
        assert headers.get("X-Pool-Reason") == "queue_timeout"
        assert "sessoes virtuais" in text        # o motivo real, nao so "pool indisponivel"
        assert sched.virt.stats.refused == {}    # nao houve recusa de politica: houve espera
    finally:
        await runner.cleanup()
        await engine.stop()


@pytest.mark.asyncio
async def test_posse_divergente_com_engine_sem_kv_libera_sem_save(tmp_path):
    """O descarte de `kv_vazio` (t2520 #1) volta a ser alcancavel na posse divergente.

    O `is_evictable` rodava ANTES do piso de park/kv_vazio: com o registro `absent` a
    vitima era recusada (`victim_busy`) sem nem consultar o `/slots`. Adotada a posse, o
    `/slots` afirma `kv_vazio` e o slot sai sem save (nem 188,5 MiB de snapshot de nada).
    """
    app, runner, url, engine, clock = await _start(
        tmp_path, virtual={"enabled": True, "restore_mbps": 27.0}, min_park=4096)
    try:
        sched = app.scheduler
        board = sched.boards[BACKEND]
        engine.kv_capacity = True          # engine publica kv_capacity (t2395/F-051)
        # slot 0: dono no board, sem registro no cofre, e o engine LARGOU o KV
        board.mark_slot_used(0, "s0", 40_960)
        _resident(sched, engine, 1, "s1", 16_000)
        _resident(sched, engine, 2, "s2", 14_000)
        await sched._park_slot_for(board, 0, "novo")
        assert engine.saves == {}                      # nada a salvar: nao chamou save
        assert board.slot_sessions.get(0) is None     # slot liberado
        assert sched.virt.stats.discarded_empty == 1
        assert sched.virt.stats.refused == {}
    finally:
        await runner.cleanup()
        await engine.stop()


@pytest.mark.asyncio
async def test_refusao_distingue_em_voo_e_privada_ociosa_descarta(tmp_path):
    """`busy`/`inflight` protegem (vítima ocupada); privada OCIOSA e' descartada sem save."""
    app, runner, url, engine, clock = await _start(
        tmp_path, virtual={"enabled": True, "restore_mbps": 27.0})
    try:
        sched = app.scheduler
        board = sched.boards[BACKEND]
        _resident(sched, engine, 0, "s0", 52_000, busy=True, inflight=True)
        _resident(sched, engine, 1, "s1", 16_000, inflight=True, movable=False)
        _resident(sched, engine, 2, "s2", 14_000, movable=False)
        diag = sched._slots_diag(board)
        assert "slot2=privada" in diag and "slot1=em_voo" in diag
        with pytest.raises(Exception) as exc:
            await sched._park_slot_for(board, 1, "novo")
        assert getattr(exc.value, "reason", "") == "victim_busy"
        await sched._park_slot_for(board, 2, "novo")
        assert board.slot_sessions.get(2) is None
        with pytest.raises(Exception) as exc3:
            await sched._park_slot_for(board, 0, "novo")
        assert getattr(exc3.value, "reason", "") == "victim_busy"
        assert sched.virt.stats.refused.get("victim_busy") == 2
        assert "victim_immovable" not in sched.virt.stats.refused
        assert engine.saves == {}
        assert sched.virt.residency("s2") == "absent"
    finally:
        await runner.cleanup()
        await engine.stop()
