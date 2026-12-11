"""t2520 — contencao em 2 slots (27B): slot vazio nao derruba o pedido, 500 nunca, vitima barata.

Journal de 01/12 (~05:03-05:35Z, control-host): 2 slots no 27B (`rtx3090-27b/0,1`) com 3-5 sessoes
do Hermes. `scheduler: idle LRU eviction` a cada 10-20 s, 14 `scheduler_migrated` + 80
`scheduler_affinity` em 90 min, save de ~280 MB por troca e a linha

    units: save de rtx3090-27b slot 1 recusado: sem_tokens (kv_vazio: slot restaurado sem
    tarefa e sem kv_capacity) (sessao=...)

nos DOIS instantes de um `POST /v1/chat/completions` que terminou 500 (3,5 min). O que este
arquivo fixa (CPU pura, `bench.fakes`/`VirtualClock`, sem GPU):

1. **Slot sem KV nenhum nao derruba o pedido** (`kv_vazio`): a engine largou o KV daquele
   slot depois do ultimo turno (eviccao do `--cache-ram`) e o pool ainda registrava a posse.
   O despejo tentava salvar vazio -> `sem_tokens (kv_vazio)` -> `park_failed` -> o pedido que
   estava ENTRANDO tomava 503 (e no caminho de migracao, 500). Agora: slot liberado sem save,
   contador `discarded_empty`, pedido segue frio e responde 200.
2. **Falha de contencao no despacho nunca vira 500**: com `allow_cold_fallback: false` a
   migracao cujo save de origem e' recusado termina `MigrationOutcome.FAILED` e o
   `_finalize_dispatch` levantava `RuntimeError` -> 500 para o cliente. Agora e' 503 com
   `Retry-After` e `X-Pool-Reason: dispatch_failed` (o mesmo contrato do resto do pool).
3. **A vitima e' a mais BARATA, nao so' a LRU** (`virtual_slots.eviction_rank`): um one-shot
   curto que chega nao despeja a sessao longa quente se houver na placa uma vitima
   descartavel (`< min_park_tokens`) — antes: 1 save da sessao longa; agora: 0 saves.
4. **Restaurar no slot de ORIGEM do snapshot** quando ele esta' livre (`prefer_slot`): nao
   mover sessao de slot sem ganho.
"""
from __future__ import annotations

import aiohttp
import pytest
from aiohttp import web

from bench import PROFILE_3090_27B, VirtualClock, make_rig
from bench.engine import FakeEngine
from pool_proxy import config as cfgmod
from pool_proxy.app import App
from pool_proxy.scheduler import (BoardHealthSample, BoardStatus, GlobalScheduler,
                                  MigrationOutcome, MigrationTrigger)
from pool_proxy.virtual_slots import eviction_rank

V4 = {
    "contract": "mainline-v1.0.0+fork-t2520",
    "family": "mainline-v1.0.0+fork",
    "kv_layout": "upstream-v1.0.0-rotation",
    "state_version": 4,
    "read_versions": [4],
    "write_versions": [4],
}

BACKEND = "rtx3090-27b"


# ---------------------------------------------------------------------------
# Bancada: 27B com 2 slots, `/slots` fiel ao fork (kv_capacity + restaurado sem tarefa)
# ---------------------------------------------------------------------------

def _config(tmp_path, url: str, engine, *, np: int = 2, allow_cold_fallback: bool = True):
    shared = tmp_path / "slots"
    shared.mkdir(exist_ok=True)
    gguf = tmp_path / "m.gguf"
    gguf.write_bytes(b"gguf-t2520")
    return cfgmod.from_dict({
        "models": ["pool", "27b"],
        "backends": [{
            "name": BACKEND, "url": url, "np": np, "ctx_max": 131072,
            "models": ["pool", "qwen3.8-27b"], "engine_id": engine.engine_id,
            "engine_owner": "pool-proxy",
            "handoff_model_path": str(gguf), "handoff_gguf_path": str(gguf),
            "handoff_preset": {"cache-type-k": "q8_0", "cache-type-v": "q4_0"},
            "slotops_ledger_dir": str(tmp_path / "ledger"),
            "prefill_tps": 630, "decode_tps": 65,
        }],
        "settings": {
            "health_interval_s": 3600.0,
            "handoff_source_dir": str(shared),
            "handoff_target_dir": str(shared),
            "units": {
                "enabled": True, "default_mode": "S-AG",
                "units": {"u-3090": {"arch": "cuda", "vram_gib": 23.5}},
                "products": {"27b": {"ctx_min": 131072, "prefer": ["u-3090"]}},
                "modes": {"S-AG": {"placements": [{
                    "product": "27b", "backend": BACKEND, "units": ["u-3090"],
                    "model": "qwen3.8-27b", "ctx": 131072,
                }]}},
                "scheduler": {
                    "enabled": True, "checkpoint_on_turn": False,
                    "rx_thermal_gate": False, "migration_saturation_wait_s": 0.1,
                    "interactive_timeout_s": 30.0,
                    "allow_cold_fallback": allow_cold_fallback,
                    # O cenario do journal: a politica de sessoes virtuais vale para o 27B
                    # (2 slots, 3-5 sessoes) e o piso de park e' o default de producao.
                    "virtual_slots": {
                        "enabled": True, "min_park_tokens": 4096,
                        "max_park_bytes": 3_758_096_384,
                        "restore_mbps": 860.0, "save_mbps": 400.0, "profile": "3090",
                        "backends": [BACKEND], "products": ["27b"],
                    },
                    "vault": {"max_bytes": 20 * 1024 ** 3},
                },
            },
        },
    })


async def _start(tmp_path, *, np: int = 2):
    clock = VirtualClock()
    slot_dir = tmp_path / "gpu"
    slot_dir.mkdir(exist_ok=True)
    engine = FakeEngine(BACKEND, slot_dir, PROFILE_3090_27B, clock=clock, np=np)
    engine.snapshot_bytes = True
    engine.kv_capacity = True          # /slots com a ocupacao real do KV (como o fork)
    engine.restored_taskless = True    # restaurado e sem turno: sem contadores de tarefa
    engine.wire_contract = dict(V4)
    # contrato exp24 (`/v1/chat/completions/input_tokens`): o pool passa a estimar o prompt
    # com o numero REAL de tokens (sem isso o `FakeEngine` responde 16 no `/tokenize` e todo
    # registro nasce com ~24 tokens, mascarando o custo de despejo que este teste mede).
    engine.exp24 = True
    await engine.start()
    app = App(_config(tmp_path, engine.url, engine, np=np), clock=clock)
    runner = web.AppRunner(app.build(), handler_cancellation=True)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    url = f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"
    return app, runner, url, engine, clock


def _prompt(tag: str, tokens: int) -> list[dict]:
    body = (tag + "-") * ((tokens * 4) // (len(tag) + 1) + 1)
    return [{"role": "user", "content": body[: tokens * 4]}]


async def _chat(client, url, tag, tokens, *, sid=None, max_tokens=8):
    headers = {"x-session-id": sid} if sid else {}
    payload = {"model": "27b", "messages": _prompt(tag, tokens),
               "max_tokens": max_tokens, "cache_prompt": True}
    async with client.post(url + "/v1/chat/completions", json=payload, headers=headers) as resp:
        return resp.status, dict(resp.headers), await resp.text()


# ---------------------------------------------------------------------------
# 1. `kv_vazio`: o slot que a engine largou nao derruba o pedido que entra
# ---------------------------------------------------------------------------

async def test_slot_sem_kv_nao_derruba_o_pedido(tmp_path, caplog):
    """Reproducao do journal de 01/12: vitima restaurada/sem KV -> antes 503, agora 200.

    A engine larga o KV do slot 0 sem avisar o pool (eviccao do `--cache-ram`): o `/slots`
    passa a dizer `kv_vazio` e o pool continua registrando a posse (sessao com 16k tokens).
    A 3a sessao cai no slot 0 e o despejo da vitima tentava salvar vazio. Antes: `save`
    recusado (`sem_tokens (kv_vazio)`) -> `VirtualSlotRefused(park_failed)` -> 503 no
    pedido que estava entrando. Agora: slot liberado sem save e o pedido segue frio.
    """
    import logging
    app, runner, url, engine, clock = await _start(tmp_path)
    sched = app.scheduler
    try:
        async with aiohttp.ClientSession() as client:
            assert (await _chat(client, url, "longa-a", 16384, sid="longa-a"))[0] == 200
            assert (await _chat(client, url, "longa-b", 16384, sid="longa-b"))[0] == 200
            board = sched.boards[BACKEND]
            sid0 = board.slot_sessions[0]
            assert sid0 and board.slot_tokens[0] > 0

            # a engine larga o KV do slot 0 (o pool nao sabe) — vira `kv_vazio` no /slots
            engine.slot_tokens[0] = []
            engine.taskless.add(0)

            with caplog.at_level(logging.INFO, logger="pool_proxy.scheduler"):
                status, headers, text = await _chat(client, url, "curta", 560, sid="curta")
            assert status == 200, text                    # antes: 503 virtual_slots:park_failed
            assert headers.get("X-Pool-Backend") == BACKEND

        stats = sched.snapshot()["virtual_slots"]["stats"]
        assert stats["discarded_empty"] == 1, stats
        assert stats["discarded_small"] == 0, stats
        assert stats["refused"] == {}, stats
        assert stats["park_failures"] == 0, stats
        # nenhum save foi pedido para o slot vazio (nada a gravar)
        assert engine.saves == {}, engine.saves
        assert "sem KV no slot" in caplog.text
        assert "recusado" not in caplog.text
        # o slot virou da sessao que entrou; a dona antiga ficou `absent` (fria)
        assert board.slot_sessions[0] != sid0
        assert sched.virt.residency(sid0) == "absent"
    finally:
        await runner.cleanup()
        await engine.stop()


# ---------------------------------------------------------------------------
# 2. Falha de contencao no despacho: 503 + Retry-After, nunca 500
# ---------------------------------------------------------------------------

async def test_falha_de_migracao_no_despacho_vira_503_com_retry_after(tmp_path):
    """`allow_cold_fallback: false`: save de origem recusado -> FAILED -> 503 (nao 500).

    Antes do fix o `RuntimeError("save_v4_returned_none")` da migracao subia pelo
    `future` do `submit` e o cliente recebia **500** depois de minutos na fila. O 500 de
    01/12 (3,5 min) nasceu desse caminho. Agora: 503 com `Retry-After` e
    `X-Pool-Reason: dispatch_failed`, o contrato do resto do pool.
    """
    rig = await make_rig(
        tmp_path,
        [
            {"name": "rtx3090-27b", "np": 2, "profile": PROFILE_3090_27B,
             "models": ["local/pool", "qwen3.8-27b"]},
            {"name": "amd-block-27b", "np": 2, "profile": PROFILE_3090_27B,
             "models": ["local/pool", "qwen3.8-27b"]},
        ],
        settings={
            "units": {
                "enabled": True,
                "default_mode": "S-AG",
                "units": {"u-3090": {"arch": "cuda", "vram_gib": 23.5},
                          "u-rx": {"arch": "hip", "vram_gib": 19.2}},
                "products": {"27b": {"ctx_min": 131072,
                                     "prefer": ["u-3090", "u-rx"]}},
                "modes": {"S-AG": {"block": True, "placements": [
                    {"product": "27b", "backend": "rtx3090-27b", "units": ["u-3090"],
                     "ctx": 131072},
                    {"product": "27b", "backend": "amd-block-27b", "units": ["u-rx"],
                     "ctx": 131072},
                ]}},
                "handoff": {"enabled": True, "min_tokens": 8192},
                "scheduler": {
                    "enabled": True, "checkpoint_on_turn": False,
                    "rx_thermal_gate": False,
                    "migration_saturation_wait_s": 0.01,
                    # o contrato da fabrica de 01/12: sem fallback frio, migracao que falha
                    # e' FAILED (e nao pode virar 500 para o cliente)
                    "allow_cold_fallback": False,
                },
            }
        },
        models=["local/pool", "qwen3.8-27b"],
    )
    try:
        sched = rig.app.scheduler
        msg = _prompt("sessao-migra", 16384)
        st, headers, _text = await rig.request(
            "/v1/chat/completions", {"model": "qwen3.8-27b", "messages": msg,
                                     "max_tokens": 8},
            headers={"x-session-id": "sessao-migra"},
        )
        assert st == 200
        assert headers["X-Pool-Backend"] == "rtx3090-27b"

        # a origem passa a recusar o save e a placa "sai da GPU" -> migracao BOARD_DOWN
        rig.engines["rtx3090-27b"].fail = "save"
        sched.update_board_health(
            "rtx3090-27b", BoardHealthSample(http_ok=True, engine_on_gpu=False))
        assert sched.boards["rtx3090-27b"].status == BoardStatus.ABSENT

        msg2 = msg + [{"role": "assistant", "content": "ok"}, {"role": "user", "content": "2"}]
        status, headers, text = await rig.request(
            "/v1/chat/completions", {"model": "qwen3.8-27b", "messages": msg2,
                                     "max_tokens": 8},
            headers={"x-session-id": "sessao-migra"},
        )
        assert status == 503, (status, text)
        assert headers.get("Retry-After")
        assert headers.get("X-Pool-Reason") == "dispatch_failed"
        assert "pool indisponivel" in text
    finally:
        await rig.stop()


# ---------------------------------------------------------------------------
# 3. A vitima e' a mais BARATA: one-shot nao despeja a sessao longa quente
# ---------------------------------------------------------------------------

async def test_one_shot_despeja_a_vitima_barata_nao_a_sessao_longa(tmp_path):
    """t2520 #2a: LRU puro matava a sessao longa; o custo de despejo decide primeiro.

    Slot 0 = sessao longa (16k tokens, usada ANTES) e slot 1 = one-shot de 560 tokens
    (usada DEPOIS). O one-shot que chega agora e' o terceiro: pelo LRU a vitima seria a
    sessao longa (um save de ~570 MB); pela ordem de custo a vitima e' a descartavel
    (0 bytes, `discarded_small`). A sessao longa continua residente.
    """
    app, runner, url, engine, clock = await _start(tmp_path)
    sched = app.scheduler
    try:
        async with aiohttp.ClientSession() as client:
            assert (await _chat(client, url, "longa", 16384, sid="longa"))[0] == 200
            assert (await _chat(client, url, "curta-a", 560, sid="curta-a"))[0] == 200
            board = sched.boards[BACKEND]
            longa_sid = board.slot_sessions[0]
            curta_sid = board.slot_sessions[1]
            assert longa_sid and curta_sid and longa_sid != curta_sid

            status, headers, text = await _chat(client, url, "curta-b", 560, sid="curta-b")
            assert status == 200, text

        stats = sched.snapshot()["virtual_slots"]["stats"]
        # o one-shot antigo foi descartado (nao a sessao longa estacionada)
        assert stats["discarded_small"] == 1, stats
        assert stats["parks"] == 0, stats
        assert engine.saves == {}, engine.saves
        # a sessao longa continua dona do slot 0
        assert board.slot_sessions[0] == longa_sid
        assert sched.virt.residency(longa_sid) == "vram"
        # e a curta que entrou ficou no slot 1 (o da vitima barata)
        assert board.slot_sessions[1] != curta_sid
    finally:
        await runner.cleanup()
        await engine.stop()


# ---------------------------------------------------------------------------
# 4. Slot de origem do snapshot (nao mover sessao de slot sem ganho)
# ---------------------------------------------------------------------------

def test_eviction_rank_ordena_por_custo():
    """Funcao pura: vazia < one-shot descartavel < snapshot medido < save a estimar."""
    assert eviction_rank(0) == (0, 0)
    assert eviction_rank(9000, empty=True) == (0, 0)
    assert eviction_rank(560, min_park=4096) < eviction_rank(16384, min_park=4096)
    assert eviction_rank(560, min_park=0) == (3, 560)          # piso desligado: tudo estaciona
    assert eviction_rank(16384, nbytes=570_000_000) == (2, 570_000_000)
    # menos bytes = mais barato entre sessoes com snapshot medido
    assert eviction_rank(16384, nbytes=1000) < eviction_rank(16384, nbytes=2000)


def _board(np: int = 2, *, seq: dict[int, int] | None = None):
    from pool_proxy.scheduler import BoardState
    board = BoardState(backend=BACKEND, units=("u-3090",), arch="cuda", setup="S-AG",
                       product="27b", model="qwen3.8-27b", slots_total=np)
    for slot, value in (seq or {}).items():
        board.slot_used_seq[slot] = value
    return board


def test_pick_slot_for_prefere_o_slot_de_origem_do_snapshot():
    """Dois slots vazios: sem `prefer_slot` o LRU escolhe o 0; com ele, o de origem (1)."""
    board = _board(seq={0: 1, 1: 2})     # slot 0 e' o mais antigo
    assert board.pick_slot_for("sessao") == 0
    assert board.pick_slot_for("sessao", prefer_slot=1) == 1
    assert board.pick_slot_for("sessao", prefer_slot=0) == 0
    # preferencia por um slot que NAO esta' vazio/vago nao vale nada (LRU de sempre)
    board.mark_slot_used(1, "dona", 9000)
    assert board.pick_slot_for("sessao", prefer_slot=1) == 0


def test_scheduler_entrega_o_slot_de_origem_do_snapshot():
    """`_snapshot_origin_slot` le' o snapshot do cofre (mesma placa) e ignora outra placa."""
    sched = GlobalScheduler.__new__(GlobalScheduler)         # so' o que os helpers usam
    from pool_proxy.scheduler.vault import SessionVault
    sched.vault = SessionVault()
    board = _board()
    rec = sched.vault.ensure("s1", "27b")
    rec.v4_snapshot = {"filename": "unit-x.bin", "origin": BACKEND, "slot": 1}
    assert sched._snapshot_origin_slot(board, "s1") == 1
    rec.v4_snapshot = {"filename": "unit-x.bin", "origin": "outra-placa", "slot": 1}
    assert sched._snapshot_origin_slot(board, "s1") is None
    rec.v4_snapshot = None
    assert sched._snapshot_origin_slot(board, "s1") is None
    assert sched._snapshot_origin_slot(board, "nao-existe") is None


# ---------------------------------------------------------------------------
# 5. Migracao que falha nao deixa a sessao "vram" fantasma
# ---------------------------------------------------------------------------

def test_migration_failed_nao_e_sucesso():
    """O enum que o despacho converte em 503 (guarda de vocabulario do item 2)."""
    assert MigrationOutcome.FAILED.value == "failed"
    assert MigrationTrigger.BOARD_DOWN.value == "board_down"
