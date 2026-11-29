"""t2314 — G4b **pronto para canario**: ancoras medidas, escopo e config do canario (CPU).

O que este arquivo prova (CPU puro, sem GPU, sem deploy):

1. **Ancoras do `virtual_slots` = as medidas do 35B no par AMD** (J1 da t2311):
   `restore_mbps 950`, `save_mbps 1 030` e `kv_bytes = 188,5 MiB + 12 980 B/token`
   (o coeficiente inclui os 2 048 B/token do KV do draft MTP) — nao os 27 MB/s e
   10 880 B/token do P1 da t2299, que erravam a latencia por ~35x e o arquivo em 27%.
2. **Escopo do canario** (`virtual_slots.backends`/`products`): a flag vale so para o
   produto `35b` no `amd-block-35b`; sessao de outra placa/produto nao e despejada nem
   entra na tabela de posse (fail-closed quando o escopo esta configurado e a placa e
   desconhecida).
3. **Config do canario** (`deploy/config-canario-g4b-35b.yaml`): `enabled: true` com
   `max_park_bytes 3 758 096 384`, `host_cap_bytes 0` (herda os 20 GiB do cofre), e a
   config de producao (`config-units-hip35b.yaml`) **continua com a flag OFF**.
4. **Aceitacao de 6 sessoes sobre `np=3`** (o mesmo gate do plano, na bancada): 3
   residentes + 3 no cofre, save com o tamanho medido, readmissao com restore cobrado a
   `bytes/950 MB/s` e **identidade pos-restore** (`n_restored == n_saved` e `cache_n`
   igual ao da sessao antes do despejo) — o analogo CPU do gate de token greedy.
"""
from __future__ import annotations

import dataclasses
import difflib
import hashlib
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
                                      RESTORE_MBPS, SAVE_MBPS, VirtualSlotPolicy)

ROOT = Path(__file__).resolve().parents[1]
CANARY = ROOT / "deploy" / "config-canario-g4b-35b.yaml"
#: Config **viva** do pool-proxy no control-host: e' a que o drop-in
#: `/etc/systemd/system/pool-proxy.service.d/t2275-config.conf` aponta
#: (`ExecStart=... -m pool_proxy -c /opt/pool-proxy/deploy/config-t2275-gpu-window.yaml`; os
#: drop-ins d2-cold/handoff/p0/r1/testjobs so mexem em ReadWritePaths/SupplementaryGroups/
#: StateDirectory/LoadCredential e o ultimo ExecStart vence). O sha256 do arquivo vivo
#: (26/11, so leitura) e' o mesmo desta copia.
LIVE_CONFIG = ROOT / "deploy" / "config-t2275-gpu-window.yaml"
LIVE_SHA256 = "126cf11b8f2367086cfec90b5a3bbf1fd6c865a9b80b1414dcca650f3b635814"

#: Medido no J1 da t2311 (tabela §3 do relatorio `t2311-g4b-j1j2.md`): arquivo real do
#: snapshot v4 e as medianas de save/restore por tamanho de KV, no par RX+MI50.
MEASURED_J1 = {
    # tokens: (MiB do arquivo, save_s, restore_s)
    8153:   (289.4, 0.396, 0.335),
    32681:  (593.0, 0.636, 0.640),
    65480:  (999.0, 0.940, 0.834),
    131218: (1812.8, 1.749, 1.473),
    250018: (3283.4, 3.357, 3.788),
}

#: Perfil da bancada com os numeros do PAR AMD (nao o pior caso da MI50 sozinha).
PROFILE_35B_PAIR = CostModel(prefill_tps=1270, decode_tps=108,
                             save_mbps=SAVE_MBPS["amd_pair"],
                             restore_mbps=RESTORE_MBPS["amd_pair"],
                             kv_bytes_per_token=KV_BYTES_PER_TOKEN_35B, load_s=35)

V4 = {
    "contract": "mainline-v1.0.0+fork-t2314",
    "family": "mainline-v1.0.0+fork",
    "kv_layout": "upstream-v1.0.0-rotation",
    "state_version": 4,
    "read_versions": [4],
    "write_versions": [4],
}


def policy(**kw) -> VirtualSlotPolicy:
    return VirtualSlotPolicy(VirtSlotsCfg(enabled=True, **kw))


# ---------------------------------------------------------------------------
# 1. ancoras medidas
# ---------------------------------------------------------------------------

def test_kv_bytes_e_o_modelo_medido_do_snapshot_v4():
    p = policy()
    assert KV_BASE_BYTES_35B == 197_656_576          # 188,5 MiB
    assert KV_BYTES_PER_TOKEN_35B == 12_980           # 10 880 (principal) + 2 048 (draft)
    for tokens, (mib, _save, _restore) in MEASURED_J1.items():
        got = p.kv_bytes(tokens, "35b")
        assert got == KV_BASE_BYTES_35B + tokens * KV_BYTES_PER_TOKEN_35B
        # o arquivo real do J1 (5 pontos, residuo zero) — tolerancia de arredondamento
        assert got / 1024 ** 2 == pytest.approx(mib, abs=0.6), tokens
    # o teto do slot tem 3,35 GiB; o modelo antigo (tokens x 10 880) dava 2,65 GiB
    full = p.kv_bytes(262144, "35b")
    assert full / 1024 ** 3 == pytest.approx(3.35, abs=0.01)
    assert 262144 * 10_880 / 1024 ** 3 == pytest.approx(2.656, abs=0.01)


def test_ancoras_de_latencia_sao_as_do_par_amd():
    p = policy()
    assert p.cfg.restore_mbps == 950.0 and p.cfg.save_mbps == 1_030.0
    assert RESTORE_MBPS["amd_pair"] == 950.0 and SAVE_MBPS["amd_pair"] == 1_030.0
    # o modelo linear (bytes / MB/s) tem de cair DENTRO da faixa medida por ponto:
    # restore 906-1 290 MB/s e save 766-1 114 MB/s (medianas do J1, tabela §3).
    for tokens, (_mib, save_s, restore_s) in MEASURED_J1.items():
        nbytes = p.kv_bytes(tokens, "35b")
        save_rate = nbytes / 1e6 / save_s
        restore_rate = nbytes / 1e6 / restore_s
        assert 760.0 <= save_rate <= 1_120.0, (tokens, save_rate)
        assert 900.0 <= restore_rate <= 1_300.0, (tokens, restore_rate)
        assert nbytes / 1e6 / 1_120.0 <= p.park_s(nbytes, "amd_pair") \
            <= nbytes / 1e6 / 760.0 + 0.01, tokens
        assert nbytes / 1e6 / 1_300.0 <= p.restore_s(nbytes, "amd_pair") \
            <= nbytes / 1e6 / 900.0 + 0.01, tokens
    # o teto do slot volta em <4 s (era ~105 s no modelo de 27 MB/s)
    full = p.kv_bytes(262144, "35b")
    assert p.restore_s(full, "amd_pair") < 4.0
    assert p.restore_s(full, "mi50") > 100.0        # o pior caso antigo segue disponivel
    # o teto do slot volta em <4 s (era ~105 s no modelo de 27 MB/s)
    full = p.kv_bytes(262144, "35b")
    assert p.restore_s(full, "amd_pair") < 4.0
    assert p.restore_s(full, "mi50") > 100.0        # o pior caso antigo segue disponivel


def test_defaults_do_schema_sao_os_medidos():
    cfg = cfgmod.from_dict({"backends": [{"name": "a", "url": "http://127.0.0.1:1"}],
                            "settings": {}})
    virt = cfg.settings.units.scheduler.virtual_slots
    assert virt.enabled is False                     # flag OFF em producao
    assert virt.host_cap_bytes == 0                  # herda o cofre (20 GiB)
    assert virt.max_park_bytes == 3_758_096_384      # 3,5 GiB
    assert virt.restore_mbps == 950.0 and virt.save_mbps == 1_030.0
    assert virt.backends == [] and virt.products == []
    # escopo com placa desconhecida reprova na validacao (nao vira no-op silencioso)
    with pytest.raises(ValueError):
        cfgmod.from_dict({
            "backends": [{"name": "a", "url": "http://127.0.0.1:1"}],
            "settings": {"units": {"scheduler": {"virtual_slots": {
                "backends": ["nao-existe"], "products": ["35b"]}}}},
        })
    with pytest.raises(ValueError):
        cfgmod.from_dict({
            "backends": [{"name": "a", "url": "http://127.0.0.1:1"}],
            "settings": {"units": {"scheduler": {"virtual_slots": {
                "backends": "amd-block-35b"}}}},
        })


# ---------------------------------------------------------------------------
# 2. escopo do canario
# ---------------------------------------------------------------------------

def test_escopo_so_despeja_o_35b_no_amd_block():
    p = policy(backends=["amd-block-35b"], products=["35b"])
    assert p.applies("amd-block-35b", "35b") is True
    assert p.applies("amd-block-35b", "27b") is False
    assert p.applies("rtx3090-27b", "27b") is False
    assert p.applies("rtx3090-27b", "35b") is False
    # sem placa/produto conhecido e com escopo configurado: fail-closed
    assert p.applies("", "35b") is False
    assert p.applies("amd-block-35b", "") is False
    # sem escopo (default) vale para tudo
    tudo = policy()
    assert tudo.applies("rtx3090-27b", "27b") and tudo.applies("amd-block-35b", "35b")
    # flag OFF nunca vale
    assert VirtualSlotPolicy(VirtSlotsCfg()).applies("amd-block-35b", "35b") is False


def test_snapshot_publica_o_escopo():
    snap = policy(backends=["amd-block-35b"], products=["35b"]).snapshot()
    json.dumps(snap)
    assert snap["scope"] == {"backends": ["amd-block-35b"], "products": ["35b"]}


# ---------------------------------------------------------------------------
# 3. config do canario (sem deploy)
# ---------------------------------------------------------------------------

def _semantica(cfg) -> dict:
    """Config inteira em dados puros, com `virtual_slots` mascarado (o unico diff esperado)."""
    data = dataclasses.asdict(cfg)
    data["settings"]["units"]["scheduler"]["virtual_slots"] = {"__masked__": True}
    return data


def test_canario_e_a_config_viva_mais_o_virtual_slots():
    """O canario e' a config VIVA (t2275) + `virtual_slots`: a UNICA diferenca semantica.

    Este e' o gate da correcao da t2314: a config de canario nao pode ser uma base paralela
    (`config-units-hip35b.yaml`) — ela tem de herdar `gpu_window*` (failover t2275/t2293, o
    35B desloca o 27B), `vault`, `health_bridges`, `testjobs`, `per_product`, backends e
    placements da config que o control-host **realmente** roda.
    """
    live = cfgmod.load(str(LIVE_CONFIG))
    canary = cfgmod.load(str(CANARY))
    # 0) proveniencia: o arquivo do repo e' byte a byte o do control-host (LF, sem CR)
    texto = LIVE_CONFIG.read_text(encoding="utf-8")
    assert chr(13) not in texto
    assert hashlib.sha256(texto.encode("utf-8")).hexdigest() == LIVE_SHA256
    # 1) o diff semantico e' exatamente `virtual_slots` (todo o resto identico)
    assert _semantica(live) == _semantica(canary)
    sched_live = live.settings.units.scheduler
    sched_can = canary.settings.units.scheduler
    assert dataclasses.asdict(sched_live.virtual_slots) != dataclasses.asdict(
        sched_can.virtual_slots)
    # 2) o gpu_window do failover (t2275/t2293) e' o da viva, intacto nos dois lados
    gw = sched_live.gpu_window_products
    assert gw["35b"]["priority"] == 200 and gw["35b"]["allow_displace"] is True
    assert gw["27b"]["allow_displace"] is False
    assert sched_can.gpu_window_products == gw
    assert sched_can.gpu_queue_sources == sched_live.gpu_queue_sources
    assert sched_can.gpu_window_restore_s == sched_live.gpu_window_restore_s == 30.0
    # 3) as travas do parque e a topologia sao as da viva
    assert sched_can.vault.max_bytes == sched_live.vault.max_bytes == 20 * 1024 ** 3
    assert [b.name for b in canary.backends] == [b.name for b in live.backends]
    backend = next(b for b in canary.backends if b.name == "amd-block-35b")
    assert backend.np == 3 and backend.ctx_max == 262144
    assert backend.models == ["qwen3.6-35b"]


def test_diff_textual_do_canario_e_so_insercao():
    """Textualmente: nenhuma linha da viva muda; o bloco `virtual_slots` e' inserido."""
    a = LIVE_CONFIG.read_text(encoding="utf-8").splitlines()
    b = CANARY.read_text(encoding="utf-8").splitlines()
    ops = [op for op in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes()
           if op[0] != "equal"]
    assert len(ops) == 1 and ops[0][0] == "insert", ops
    _tag, _i1, _i2, j1, j2 = ops[0]
    inseridas = b[j1:j2]
    assert any(ln.strip() == "virtual_slots:" for ln in inseridas)
    # o que foi inserido: comentario/branco ou chave dentro do bloco (>= 6 espacos)
    permitidas = {"enabled", "host_cap_bytes", "max_park_bytes", "restore_mbps",
                  "save_mbps", "profile", "backends", "products"}
    for ln in inseridas:
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        assert ln.startswith("      "), ln
        chave = s.split(":", 1)[0]
        assert chave in permitidas or chave == "virtual_slots", ln


def test_config_do_canario_liga_a_flag_so_no_35b_e_herda_o_cofre():
    cfg = cfgmod.load(str(CANARY))
    virt = cfg.settings.units.scheduler.virtual_slots
    vault = cfg.settings.units.scheduler.vault
    assert virt.enabled is True
    assert virt.backends == ["amd-block-35b"] and virt.products == ["35b"]
    assert virt.host_cap_bytes == 0 and vault.max_bytes == 20 * 1024 ** 3
    assert virt.max_park_bytes == 3_758_096_384
    assert virt.restore_mbps == 950.0 and virt.save_mbps == 1_030.0
    assert virt.profile == "amd_pair"


def test_config_viva_nao_tem_o_bloco_e_a_flag_nasce_desligada():
    """A config viva nao declara `virtual_slots`: o default do schema e' OFF."""
    texto = LIVE_CONFIG.read_text(encoding="utf-8")
    assert "virtual_slots" not in texto
    live = cfgmod.load(str(LIVE_CONFIG))
    virt = live.settings.units.scheduler.virtual_slots
    assert virt.enabled is False and virt.backends == [] and virt.products == []


# ---------------------------------------------------------------------------
# 4. aceitacao: 6 sessoes sobre np=3 com identidade pos-restore (bancada)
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


def _config(tmp_path: Path, url: str, engine, *, np: int = 3):
    shared = tmp_path / "slots"
    shared.mkdir(exist_ok=True)
    gguf = tmp_path / "m.gguf"
    gguf.write_bytes(b"gguf-t2314")
    return cfgmod.from_dict({
        "models": ["pool", "35b"],
        "backends": [{
            "name": "amd-block-35b", "url": url, "np": np, "ctx_max": 262144,
            "models": ["pool", "qwen3.6-35b-mhip"], "engine_id": engine.engine_id,
            "engine_owner": "pool-proxy",
            "handoff_model_path": str(gguf), "handoff_gguf_path": str(gguf),
            "handoff_preset": {"cache-type-k": "q8_0", "cache-type-v": "q8_0"},
            "slotops_ledger_dir": str(tmp_path / "ledger"),
            "prefill_tps": 1270, "decode_tps": 108,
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
                "scheduler": {
                    "enabled": True, "checkpoint_on_turn": False,
                    "rx_thermal_gate": False, "migration_saturation_wait_s": 0.1,
                    # o bloco do canario, com os numeros medidos:
                    "virtual_slots": {
                        "enabled": True, "host_cap_bytes": 0,
                        "max_park_bytes": 3_758_096_384,
                        "restore_mbps": 950.0, "save_mbps": 1_030.0,
                        "profile": "amd_pair",
                        "backends": ["amd-block-35b"], "products": ["35b"],
                    },
                    "vault": {"max_bytes": 20 * 1024 ** 3},
                },
            },
        },
    })


async def _start(tmp_path: Path, *, np: int = 3):
    from bench.clock import VirtualClock
    clock = VirtualClock()
    slot_dir = tmp_path / "amd"
    slot_dir.mkdir(exist_ok=True)
    engine = _V4Engine("amd-block-35b", slot_dir, PROFILE_35B_PAIR, clock=clock, np=np)
    engine.snapshot_bytes = True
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


async def _chat(client, url, tag, tokens, max_tokens=8):
    payload = {"model": "35b", "messages": _prompt(tag, tokens),
               "max_tokens": max_tokens, "cache_prompt": True}
    async with client.post(url + "/v1/chat/completions", json=payload) as resp:
        return resp.status, await resp.text()


async def _metrics(client, url) -> str:
    async with client.get(url + "/metrics") as resp:
        return await resp.text()


@pytest.mark.asyncio
async def test_seis_sessoes_sobre_np3_com_identidade_pos_restore(tmp_path):
    """O gate de aceitacao do canario, na bancada: 6 sessoes, np=3, identidade pos-restore.

    Identidade aqui = `n_restored == n_saved` no restore v4 e `cache_n` da sessao
    readmitida igual ao da sessao antes do despejo (o KV inteiro voltou). O gate de
    token greedy identico e o mesmo teste rodando na janela (`t2314-canario-g4b.md` §5).
    """
    app, runner, url, engine, clock = await _start(tmp_path)
    tokens = 8192
    try:
        async with aiohttp.ClientSession() as client:
            for i in range(6):
                status, text = await _chat(client, url, f"s{i}", tokens)
                assert status == 200, text
            snap = app.scheduler.snapshot()["virtual_slots"]
            assert snap["enabled"] is True
            assert snap["scope"] == {"backends": ["amd-block-35b"], "products": ["35b"]}
            assert snap["resident"] == 3 and snap["host"] == 3
            assert snap["host_bytes"] > 0
            # tamanho do arquivo cobrado pelo modelo medido do KV (12 980 B/token)
            assert len(engine.saves) == 3
            for entry in engine.saves.values():
                assert entry["tokens"] >= tokens
                assert entry["bytes"] == entry["tokens"] * KV_BYTES_PER_TOKEN_35B
            # readmissao de s0: restore no slot liberado, cobrado a bytes/950 MB/s
            seq = {k: v["slot"] for k, v in engine.saves.items()}
            slot0 = next(iter(seq.values()))
            t0 = clock.now()
            status, text = await _chat(client, url, "s0", tokens)
            assert status == 200, text
            assert engine.restores, "a readmissao tinha de restaurar o snapshot v4"
            key = sorted(engine.restores)[-1]
            last = engine.restores[key]
            expect_s = last["bytes"] / 1e6 / 950.0
            assert last["ms"] / 1000 == pytest.approx(expect_s, rel=0.02)
            assert clock.now() - t0 >= expect_s
            # identidade: o restore devolveu o KV inteiro (n_restored == n_saved)
            assert last["tokens"] == engine.saves[key]["tokens"]
            assert last["slot"] == engine.saves[key]["slot"] == slot0
            # e o proximo turno reaproveita o KV (cache_n = tokens), nao refaz prefill
            chat = engine.chats[-1]
            assert chat["cache_n"] == chat["prompt_n"]
            snap2 = app.scheduler.snapshot()["virtual_slots"]
            assert snap2["stats"]["restores"] >= 1
            assert snap2["stats"]["refused"] == {}
            metrics = await _metrics(client, url)
            assert "pool_scheduler_virtual_restores_total" in metrics
            assert 'pool_scheduler_virtual_sessions{where="host"} 3' in metrics
    finally:
        await runner.cleanup()
        await engine.stop()


@pytest.mark.asyncio
async def test_recusa_publica_metrica_por_motivo(tmp_path):
    """O alerta do canario precisa ver `host_cap`/`too_large`/`victim_busy`/`park_failed`.

    A tabela de recusas vive no snapshot da politica (`/pool`); aqui ela tambem vai ao
    `/metrics` como `pool_scheduler_virtual_refusals_total{reason=...}`.
    """
    from bench.clock import VirtualClock
    clock = VirtualClock()
    slot_dir = tmp_path / "amd"
    slot_dir.mkdir(exist_ok=True)
    engine = _V4Engine("amd-block-35b", slot_dir, PROFILE_35B_PAIR, clock=clock, np=3)
    engine.snapshot_bytes = True
    await engine.start()
    cfg = _config(tmp_path, engine.url, engine)
    cfg.settings.units.scheduler.virtual_slots.host_cap_bytes = 1024   # cofre minusculo
    app = App(cfg, clock=clock)
    runner = web.AppRunner(app.build(), handler_cancellation=True)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    url = f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"
    try:
        async with aiohttp.ClientSession() as client:
            for i in range(4):
                status, text = await _chat(client, url, f"s{i}", 8192)
                if i < 3:
                    assert status == 200, text
                else:
                    assert status == 503, text
                    assert "host_cap" in text
            metrics = await _metrics(client, url)
            assert 'pool_scheduler_virtual_refusals_total{reason="host_cap"}' in metrics
            snap = app.scheduler.snapshot()["virtual_slots"]
            assert snap["stats"]["refused"]["host_cap"] >= 1
    finally:
        await runner.cleanup()
        await engine.stop()


class _BoardStub:
    """Placa crua para o teste de escopo: so o que `_bind_slot_owner`/`_park_slot_for` leem."""

    def __init__(self, backend: str, product: str) -> None:
        self.backend = backend
        self.product = product
        self.model = ""
        self.slots_total = 1
        self.slot_sessions: dict[int, str | None] = {0: None}
        self.slot_tokens: dict[int, int] = {0: 0}
        self.slot_busy: set[int] = set()

    def mark_slot_used(self, slot: int, session_id: str, tokens: int) -> None:
        self.slot_sessions[slot] = session_id
        self.slot_tokens[slot] = tokens

    def clear_slot(self, slot: int) -> None:
        self.slot_sessions[slot] = None
        self.slot_tokens[slot] = 0


@pytest.mark.asyncio
async def test_escopo_nao_marca_nem_despeja_fora_do_35b(tmp_path):
    """Com escopo, placa/produto de fora nao entra na tabela nem e despejada."""
    app, runner, url, engine, clock = await _start(tmp_path)
    try:
        sched = app.scheduler
        outro = _BoardStub("rtx3090-27b", "27b")
        sched._bind_slot_owner(outro, 0, "s-fora", 4096)
        assert sched.virt.get("s-fora") is None, "placa fora do escopo nao entra na tabela"
        assert outro.slot_sessions[0] == "s-fora"     # o slot fisico funciona normalmente
        # `_park_slot_for` fora do escopo e no-op: sem 503, sem save
        await sched._park_slot_for(outro, 0, "s-nova")
        assert engine.saves == {}
        assert outro.slot_sessions[0] == "s-fora"
    finally:
        await runner.cleanup()
        await engine.stop()
