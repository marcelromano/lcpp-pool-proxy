"""t2597 — identidade SIMETRICA de layout de estado antes da restore (contrato da t2595).

A t2405 comparava `state_layout` com um furo: um blob **com** identificador contra um engine
que nao publica nenhum era dado como "nada a comparar" e a restore era pedida. A t2595 mediu o
custo: o endpoint lacrado limpa o slot ANTES de chamar o leitor nativo, entao o cruzamento
v4-replay x v4-legado nunca e' gratuito. A t2595 tambem mostrou que o blob replay carrega o
identificador no proprio cabecalho (`0x67677372`, hash FNV nas palavras 3/4) e o legado nao
(`0x67677371`).

O que este arquivo prova:

1. **Cabecalho** (`kv/state_header.py`): magic legado x replay, hash -> `ss-<16 hex>` (o mesmo
   id que o engine anuncia), v5 pelo `version`, arquivo curto/ausente/truncado = desconhecido.
2. **Comparacao simetrica** (`state_contract.compare_layout`/`blob_identity`): os QUATRO
   sentidos (tag x tag, tag x legado, legado x tag, tag x tag diferentes) mais o legado sem tag
   nos dois lados e a proveniencia desconhecida; o cabecalho vence o metadado e metadado x bytes
   discordando e' proveniencia desconhecida.
3. **Restore da sessao**: blob marcado x engine legado e blob replay gravado sem discriminante
   recusados ANTES do POST (motivo em `X-Pool-Reason`, contador, blob descartado da selecao).
4. **Cofre do scheduler**: `state_layout` persistido no save e no indice duravel, recuperado no
   boot, e o gate blob x destino recusando com `state_layout_mismatch` sem chamar `restore_v4`.
5. **Ponta a ponta (App + engine falsa, sessoes virtuais)**: com a mesma tag o restore acontece;
   depois da troca de build (tag diferente) o mesmo turno vai a prefill frio com ZERO POST de
   restore e o motivo no contador.
"""
from __future__ import annotations

import asyncio
import struct
from pathlib import Path
from types import SimpleNamespace

import aiohttp
import pytest
from aiohttp import web

from bench import FakeEngine
from bench.cost import CostModel
from bench.engine import make_contract
from bench.fakes import V4Engine as _V4Engine
from pool_proxy import config as cfgmod
from pool_proxy import state_contract as sc
from pool_proxy.app import App
from pool_proxy.kv import state_header as sh
from pool_proxy.obs.metrics import Metrics
from pool_proxy.scheduler import (EndpointFacts, GlobalScheduler, check_v4_compatibility,
                                  ProductContract)
from pool_proxy.scheduler.layout import blob_provenance, layout_of_facts
from pool_proxy.scheduler.layout import layout_gate as gate
from pool_proxy.scheduler.vault import SessionRecord
from pool_proxy.virtual_slots import KV_BYTES_PER_TOKEN_35B, RESTORE_MBPS
from pool_proxy.vaultindex import VaultIndex

from test_contention import MESSAGES, NEXT, prepared, release
from test_handoff import setup_pair
from test_state_contract import V4

L_A = "ss-aaaaaaaaaaaaaaaa"
L_B = "ss-bbbbbbbbbbbbbbbb"
#: o identificador que a celula lacrada da t2595 publicou (hash do cabecalho replay)
L_T2595 = "ss-a21bf685175acbd4"

BACKEND = "backend-b"
PROFILE_35B_MHIP = CostModel(prefill_tps=1350, decode_tps=150, save_mbps=400,
                             restore_mbps=RESTORE_MBPS["mi50"],
                             kv_bytes_per_token=KV_BYTES_PER_TOKEN_35B, load_s=10)


# ---------------------------------------------------------------------------
# 1. cabecalho do blob
# ---------------------------------------------------------------------------

def test_cabecalho_legado_nao_tem_discriminante():
    header = sh.parse(struct.pack("<II", sh.MAGIC_LEGACY, 4) + b"\0" * 8)
    assert (header.kind, header.layout) == (sh.LEGACY, "")
    assert header.as_dict()["magic"] == "0x67677371"


def test_cabecalho_replay_da_o_mesmo_id_que_o_engine_anuncia():
    """`[0x67677372, 4, hash_hi, hash_lo, ...]` -> `ss-<16 hex>` (a celula da t2595)."""
    head = struct.pack("<IIII", sh.MAGIC_REPLAY, 4, 0xA21BF685, 0x175ACBD4)
    header = sh.parse(head)
    assert (header.kind, header.layout) == (sh.TAG, L_T2595)
    assert header.as_dict()["magic"] == "0x67677372"


def test_cabecalho_v5_usa_a_versao_nao_a_variante():
    """v5 mantem o magic `ggsq` e poe o identificador nas palavras 3/4 (F-055)."""
    head = struct.pack("<IIII", sh.MAGIC_LEGACY, 5, 0xA21BF685, 0x175ACBD4)
    assert sh.parse(head).layout == L_T2595


def test_cabecalho_v2_v3_e_lixo_nao_sao_blob_v4():
    assert sh.parse(struct.pack("<II", sh.MAGIC_LEGACY, 3)).kind == sh.UNKNOWN
    # magic fora da familia 'ggsq'/'ggsr' nunca e' cabecalho (lixo `b"xxxx"` inclusive)
    assert sh.parse(b"xxxx" * 8).kind == sh.UNKNOWN


@pytest.mark.parametrize("head", [b"", b"\x01", struct.pack("<II", sh.MAGIC_REPLAY, 4),
                                  struct.pack("<IIII", sh.MAGIC_REPLAY, 4, 0, 0),
                                  b"corrupt"])
def test_cabecalho_ilegivel_e_proveniencia_desconhecida(head):
    assert sh.parse(head).kind == sh.UNKNOWN


def test_probe_nunca_levanta(tmp_path):
    assert sh.probe(tmp_path / "nao-existe.bin").kind == sh.UNKNOWN
    assert sh.probe(None).kind == sh.UNKNOWN
    path = tmp_path / "blob.bin"
    path.write_bytes(struct.pack("<II", sh.MAGIC_LEGACY, 4))
    assert sh.probe(path).kind == sh.LEGACY
    assert sh.probe(tmp_path).kind == sh.UNKNOWN       # diretorio: OSError -> unknown


# ---------------------------------------------------------------------------
# 2. comparacao simetrica
# ---------------------------------------------------------------------------

def contract(layout: str = "", *, base: str = "upstream-v1.0.0-rotation", version: int = 4):
    return make_contract(layout, version=version, base=base)


@pytest.mark.parametrize("blob,engine,allow_legacy,ok,reason", [
    # tag x tag (iguais e diferentes)
    (contract(L_A), contract(L_A), False, True, ""),
    (contract(L_A), contract(L_B), False, False, "state_layout_mismatch"),
    # tag x legado -- o sentido que a t2405 deixava passar
    (contract(L_A), contract(""), False, False, "state_layout_mismatch"),
    (contract(L_A), contract(""), True, False, "state_layout_mismatch"),
    # legado x tag (janela de rollout controlada pela config)
    (contract(""), contract(L_A), False, False, "state_layout_unknown"),
    (contract(""), contract(L_A), True, True, ""),
    # legado sem tag nos dois lados: comportamento pre-t2405
    (contract(""), contract(""), False, True, ""),
    (V4, contract(""), False, True, ""),
    (V4, contract(L_A), False, False, "state_layout_unknown"),
])
def test_quatro_sentidos(blob, engine, allow_legacy, ok, reason):
    assert sc.check_layout(blob, engine, allow_legacy=allow_legacy) == (ok, reason)


def test_proveniencia_desconhecida_e_cold_miss_contra_tag():
    assert sc.compare_layout((sc.UNKNOWN, ""), (sc.TAG, L_A)) == (False, "state_layout_unknown")
    # sem tag no destino nao ha' o que comparar (comportamento pre-t2405)
    assert sc.compare_layout((sc.UNKNOWN, ""), (sc.LEGACY_KIND, "")) == (True, "")
    # engine sem identidade legivel: nao e' prova de compatibilidade
    assert sc.compare_layout((sc.TAG, L_A), (sc.UNKNOWN, "")) == (False, "state_layout_unknown")


def test_identity_do_metadado_tem_tres_estados():
    assert sc.layout_identity(contract(L_A)) == (sc.TAG, L_A)
    assert sc.layout_identity(contract("")) == (sc.LEGACY_KIND, "")
    assert sc.layout_identity({"state_layout": L_B}) == (sc.TAG, L_B)
    assert sc.layout_identity({"kv_layout": "upstream-v1.0.0-rotation+" + L_B}) == (sc.TAG, L_B)
    assert sc.layout_identity(None) == (sc.UNKNOWN, "")
    assert sc.layout_identity({}) == (sc.UNKNOWN, "")
    assert sc.layout_identity({"sid": "s", "file": "x.bin"}) == (sc.UNKNOWN, "")
    # entrada de blob: o contrato aninhado do save e' a proveniencia
    assert sc.layout_identity({"state_contract": contract(L_A)}) == (sc.TAG, L_A)
    assert sc.layout_identity({"state_contract": contract("")}) == (sc.LEGACY_KIND, "")


def test_cabecalho_vence_metadado_que_omite_o_discriminante():
    """O caso perigoso: metadado "sem tag" de um blob cujos BYTES sao replay."""
    replay = sh.parse(struct.pack("<IIII", sh.MAGIC_REPLAY, 4, 0xA21BF685, 0x175ACBD4))
    legacy_bytes = sh.parse(struct.pack("<II", sh.MAGIC_LEGACY, 4))
    # metadado ausente: o cabecalho identifica (e permite restaurar onde a tag bate)
    assert sc.blob_identity({"sid": "s"}, replay) == (sc.TAG, L_T2595)
    assert sc.blob_identity({}, legacy_bytes) == (sc.LEGACY_KIND, "")
    # metadado "sem tag" x bytes replay: o cabecalho manda (identidade provada pelos bytes)
    assert sc.blob_identity({"state_contract": contract("")}, replay) == (sc.TAG, L_T2595)
    # metadado e bytes discordando nao provam nada
    assert sc.blob_identity({"state_layout": L_A}, replay) == (sc.UNKNOWN, "")
    assert sc.blob_identity({"state_layout": L_A}, legacy_bytes) == (sc.UNKNOWN, "")


def test_select_e_check_v4_compatibility_usam_a_identidade_do_blob():
    assert sc.select(contract(L_A), contract(L_B)) is None
    assert sc.select(contract(""), contract(L_A)) is None
    assert sc.select(contract(""), contract(L_A), allow_legacy_layout=True) == 4
    # identidade vinda do cabecalho: metadado legado, bytes marcados com a tag do destino
    assert sc.select(contract(""), contract(L_A), identity=(sc.TAG, L_A)) == 4
    assert sc.select(contract(""), contract(L_A), identity=(sc.TAG, L_B)) is None

    def facts(layout):
        return EndpointFacts(model_path="/models/35b.gguf", gguf_sha256="ab" * 32,
                             state_contract=contract(layout), ctx_slot=262144,
                             cache_type_k="q8_0", cache_type_v="q8_0", engine_epoch="e")

    pc = ProductContract(product="35b", cache_type_k="q8_0", cache_type_v="q8_0")
    verdict = check_v4_compatibility(pc, facts(L_A), facts(""), 1000)
    assert verdict.compatible is False and verdict.reason == "state_layout_mismatch"
    verdict = check_v4_compatibility(pc, facts(""), facts(L_A), 1000)
    assert verdict.compatible is False and verdict.reason == "state_layout_unknown"
    verdict = check_v4_compatibility(pc, facts(""), facts(L_A), 1000,
                                     identity=(sc.TAG, L_A))
    assert verdict.compatible is True, verdict.reason


# ---------------------------------------------------------------------------
# 3. restore da sessao: recusa ANTES do POST e descarte da selecao
# ---------------------------------------------------------------------------

async def _prepared_with_layouts(request, tmp_path, source, target):
    p, a, b, src = await prepared(request, tmp_path)
    p.app.cfg.settings.state_layout_legacy_refuse = True
    p.app.cfg.settings.contention_handoff = False
    a.wire_contract = source
    b.wire_contract = target
    return p, a, b, src


def _blob_file(engine, entry):
    return Path(engine.directory) / entry["file"]


def _write_replay(path: Path, hi: int, lo: int) -> None:
    path.write_bytes(struct.pack("<IIII", sh.MAGIC_REPLAY, 4, hi, lo) + b"\0" * 32)


async def test_blob_marcado_contra_engine_legado_recusa_sem_post(setup_pair, tmp_path):
    """O sentido da t2595: o endpoint lacrado limpa o slot antes de recusar -> nao pedir."""
    p, a, b, src = await _prepared_with_layouts(setup_pair, tmp_path, contract(L_A), contract(""))
    try:
        entry = next(iter(p.app.sessions.entries.values()))
        entry["state_contract"] = contract(L_A)
        entry["state_layout"] = L_A
        refusal = {}
        assert await p.app.sessions.restore_into(p.app.pool.states["backend-e"], entry, 0,
                                                refusal=refusal) is False
        assert refusal["restore_refused"] == "state_layout_mismatch"
        assert not [e for e in b.events if e[0] == "restore"]      # nada foi pedido
        assert p.app.metrics.state_layout_refusals[("backend-e", "state_layout_mismatch")] == 1
    finally:
        release(p, src)


async def test_blob_replay_sem_discriminante_no_metadado_e_descartado(setup_pair, tmp_path):
    """Blob do candidato gravado por build anterior ao discriminante: metadado sem tag, bytes
    replay. Nao da' para provar nada -> sai da selecao e o turno segue frio, sem POST."""
    p, a, b, src = await _prepared_with_layouts(setup_pair, tmp_path, contract(L_A), contract(""))
    try:
        entry = next(iter(p.app.sessions.entries.values()))
        entry["state_contract"] = contract("")       # metadado "legado"
        entry.pop("state_layout", None)
        _write_replay(_blob_file(a, entry), 0xA21BF685, 0x175ACBD4)
        sid = entry["sid"]
        refusal = {}
        assert await p.app.sessions.restore_into(p.app.pool.states["3090"], entry, 0,
                                                refusal=refusal) is False
        assert refusal["restore_refused"] == "state_layout_unproven"
        assert not [e for e in a.events if e[0] == "restore"]
        assert sid not in p.app.sessions.entries       # descartado da selecao
    finally:
        release(p, src)


async def test_blob_sem_metadado_contra_tag_diferente_recusa(setup_pair, tmp_path):
    p, a, b, src = await _prepared_with_layouts(setup_pair, tmp_path, contract(L_A), contract(L_A))
    try:
        entry = next(iter(p.app.sessions.entries.values()))
        entry.pop("state_contract", None)
        entry.pop("state_layout", None)
        _write_replay(_blob_file(a, entry), 0xA21BF685, 0x175ACBD4)
        refusal = {}
        assert await p.app.sessions.restore_into(p.app.pool.states["3090"], entry, 0,
                                                refusal=refusal) is False
        assert refusal["restore_refused"] == "state_layout_mismatch"
        assert not [e for e in a.events if e[0] == "restore"]
        assert p.app.metrics.state_layout_refusals[("3090", "state_layout_mismatch")] == 1
    finally:
        release(p, src)


async def test_proveniencia_desconhecida_contra_tag_nao_pede_post(setup_pair, tmp_path):
    p, a, b, src = await _prepared_with_layouts(setup_pair, tmp_path, contract(L_A), contract(L_A))
    try:
        entry = next(iter(p.app.sessions.entries.values()))
        entry.pop("state_contract", None)
        entry.pop("state_layout", None)
        _blob_file(a, entry).write_bytes(b"corrupt")     # cabecalho ilegivel
        sid = entry["sid"]
        refusal = {}
        assert await p.app.sessions.restore_into(p.app.pool.states["3090"], entry, 0,
                                                refusal=refusal) is False
        assert refusal["restore_refused"] == "state_layout_unknown"
        assert not [e for e in a.events if e[0] == "restore"]
        assert p.app.metrics.state_layout_refusals[("3090", "state_layout_unknown")] == 1
        assert sid not in p.app.sessions.entries         # nao fica na selecao para sempre
    finally:
        release(p, src)


# ---------------------------------------------------------------------------
# 4. cofre do scheduler: persistencia + gate antes do POST
# ---------------------------------------------------------------------------

def _scheduler(tmp_path) -> GlobalScheduler:
    shared = tmp_path / "vault"
    shared.mkdir(exist_ok=True)
    cfg = cfgmod.from_dict({
        "models": ["pool", "35b"],
        "backends": [{
            "name": BACKEND, "url": "http://127.0.0.1:1", "np": 1, "ctx_max": 262144,
            "models": ["qwen3.6-35b-mhip"], "engine_id": "e", "engine_owner": "pool-proxy",
            "slotops_ledger_dir": str(tmp_path / "ledger"),
            "prefill_tps": 1350, "decode_tps": 150,
        }],
        "settings": {
            "handoff_source_dir": str(shared),
            "handoff_target_dir": str(shared),
            "units": {
                "enabled": True, "default_mode": "S-MIX",
                "units": {"backend-ch": {"arch": "hip", "vram_gib": 19.2}},
                "products": {"35b": {"ctx_min": 262144, "prefer": ["backend-ch"]}},
                "modes": {"S-MIX": {"placements": [{
                    "product": "35b", "backend": BACKEND,
                    "units": ["backend-ch"], "model": "qwen3.6-35b-mhip", "ctx": 262144,
                }]}},
                "scheduler": {"enabled": True, "checkpoint_on_turn": False,
                              "virtual_slots": {"enabled": True, "min_park_tokens": 0}},
            },
        },
    })
    from bench.fakes import FakeProbe
    return GlobalScheduler(
        cfg.settings.units, {b.name: b for b in cfg.backends},
        metrics=Metrics(), clock=lambda: 100.0, sleep=None,
        host_probe=FakeProbe(), snapshot_dir=str(shared),
    )


def _facts(layout: str) -> EndpointFacts:
    return EndpointFacts(model_path="/models/35b.gguf", gguf_sha256="ab" * 32,
                         state_contract=contract(layout), ctx_slot=262144,
                         cache_type_k="q8_0", cache_type_v="q8_0", engine_epoch="e")


def _seed_blob(sched, tmp_path, sid: str, layout: str, *, filename: str, header: bytes = b""):
    path = Path(sched.snapshot_dir) / filename
    path.write_bytes(header + b"z" * 64 if header else b"x" * 4096)
    rec = sched.vault.ensure(sid, "35b", now=sched.clock())
    rec.tokens = 4096
    rec.v4_owner = sid
    rec.v4_bytes = path.stat().st_size
    rec.v4_snapshot = {"filename": filename, "session_id": sid, "slot": 0, "tokens": 4096}
    rec.v4_facts = _facts(layout)
    rec.v4_layout = layout
    return rec


def test_cofre_persiste_o_layout_no_indice_duravel(tmp_path):
    index = VaultIndex(tmp_path, enabled=True, history=False)
    rec = SessionRecord(session_id="s1", product="35b", v4_layout=L_A,
                        v4_snapshot={"filename": "unit-a.bin"})
    assert index.put(rec, now=1.0) is True
    row = index.rows()[0]
    assert row["state_layout"] == L_A
    # sessao legada: o campo vai vazio (o cabecalho do arquivo decide na restore)
    rec2 = SessionRecord(session_id="s2", product="35b",
                         v4_snapshot={"filename": "unit-b.bin"})
    index.put(rec2, now=2.0)
    assert {r["sid"]: r["state_layout"] for r in index.rows()} == {"s1": L_A, "s2": ""}


def test_gate_do_cofre_recusa_tag_contra_legado_sem_post(tmp_path):
    sched = _scheduler(tmp_path)
    rec = _seed_blob(sched, tmp_path, "s1", L_A, filename="unit-t2597-a.bin")
    ok, why = gate(sched.metrics, BACKEND, rec, contract(""),
                   provenance=blob_provenance(rec, sched.snapshot_dir))
    assert (ok, why) == (False, "state_layout_mismatch")
    assert sched.metrics.state_layout_refusals[(BACKEND, "state_layout_mismatch")] == 1
    # tag diferente = mesma recusa; tag igual = libera (o POST e' do chamador)
    assert gate(sched.metrics, BACKEND, rec, contract(L_B),
                provenance=blob_provenance(rec, sched.snapshot_dir))[0] is False
    assert gate(sched.metrics, BACKEND, rec, contract(L_A),
                provenance=blob_provenance(rec, sched.snapshot_dir)) == (True, "")


def test_gate_do_cofre_le_o_cabecalho_quando_o_metadado_cala(tmp_path):
    sched = _scheduler(tmp_path)
    header = struct.pack("<IIII", sh.MAGIC_REPLAY, 4, 0xA21BF685, 0x175ACBD4)
    rec = _seed_blob(sched, tmp_path, "s1", "", filename="unit-t2597-b.bin", header=header)
    # metadado "legado" + bytes replay: recusa (e o snapshot sai da selecao)
    ok, why = gate(sched.metrics, BACKEND, rec, contract(""),
                   provenance=blob_provenance(rec, sched.snapshot_dir),
                   evict=sched._evict_snapshot)
    assert (ok, why) == (False, "state_layout_mismatch")
    assert sched.metrics.state_layout_refusals[(BACKEND, "state_layout_mismatch")] == 1
    # mesma geometria dos bytes: restaura
    rec = _seed_blob(sched, tmp_path, "s2", "", filename="unit-t2597-c.bin", header=header)
    assert gate(sched.metrics, BACKEND, rec, make_contract(L_T2595),
                provenance=blob_provenance(rec, sched.snapshot_dir)) == (True, "")


def test_boot_recupera_o_layout_do_indice(tmp_path):
    sched = _scheduler(tmp_path)
    index = VaultIndex(Path(sched.snapshot_dir), enabled=True, history=False)
    sched.vault_index = index
    path = Path(sched.snapshot_dir) / "unit-t2597-d.bin"
    path.write_bytes(b"x" * 128)
    index.put(SessionRecord(session_id="s1", product="35b", tokens=4096, v4_layout=L_A,
                            v4_snapshot={"filename": path.name}), now=1.0)
    assert sched.recover_vault_index() == 1
    assert sched.vault.get("s1").v4_layout == L_A


def test_metrica_do_motivo_no_contador():
    m = Metrics()
    m.state_layout_refusal(BACKEND, "state_layout_mismatch")
    text = m.render({})
    assert f'pool_state_layout_refusals_total{{backend="{BACKEND}",' \
           'reason="state_layout_mismatch"} 1' in text


# ---------------------------------------------------------------------------
# 5. ponta a ponta: sessoes virtuais, troca de build
# ---------------------------------------------------------------------------

class _LayoutEngine(_V4Engine):
    """Engine falsa v4 que anuncia o MESMO `state_layout` em `/props` e `/capability`.

    `layout = ""` reproduz o build lacrado (v4 sem discriminante); um `ss-...` reproduz o
    fork replay da t2595. Trocar o atributo no meio do teste e' a troca de build do parque.
    """

    layout = ""

    def announced_contract(self):
        return make_contract(self.layout)

    async def capability(self, request):
        return web.json_response({
            "capability": "op_id-terminal-v1",
            "engine_epoch": self.engine_epoch,
            "engine_id": self.engine_id,
            "owner": "pool-proxy",
            "next_seq": self.last_acked + 1,
            "state_contract": make_contract(self.layout),
        })


def _config(tmp_path: Path, url: str, engine, *, np: int = 1):
    shared = tmp_path / "slots"
    shared.mkdir(exist_ok=True)
    gguf = tmp_path / "m.gguf"
    gguf.write_bytes(b"gguf-t2597")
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
                    "units": ["backend-ch"], "model": "qwen3.6-35b-mhip", "ctx": 262144,
                }]}},
                "scheduler": {
                    "enabled": True, "checkpoint_on_turn": False, "rx_thermal_gate": False,
                    "migration_saturation_wait_s": 0.1,
                    "virtual_slots": {"enabled": True, "min_park_tokens": 0,
                                      "restore_mbps": 27.0, "profile": "mi50"},
                },
            },
        },
    })


async def _start(tmp_path, *, layout: str, np: int = 1):
    from bench.clock import VirtualClock
    clock = VirtualClock()
    slot_dir = tmp_path / "amd"
    slot_dir.mkdir(exist_ok=True)
    engine = _LayoutEngine(BACKEND, slot_dir, PROFILE_35B_MHIP, clock=clock, np=np,
                           contract="mainline-v1.0.0+fork-t2597")
    engine.layout = layout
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
    return [{"role": "user", "content": (tag + "-") * (tokens * 2 + 1)}]


async def _chat(client, url, tag: str, tokens: int = 4096):
    payload = {"model": "35b", "messages": _prompt(tag, tokens), "max_tokens": 4,
               "cache_prompt": True}
    async with client.post(url + "/v1/chat/completions", json=payload) as resp:
        return resp.status, await resp.text()


@pytest.mark.asyncio
async def test_ponta_a_ponta_troca_de_build_vira_prefill_frio_sem_post(tmp_path):
    app, runner, url, engine, clock = await _start(tmp_path, layout=L_A)
    try:
        async with aiohttp.ClientSession() as client:
            assert (await _chat(client, url, "p0"))[0] == 200     # p0 residente
            assert (await _chat(client, url, "p1"))[0] == 200     # p0 despejada no cofre
            assert engine.restores == {}                          # ninguem restaurou ainda
            assert (await _chat(client, url, "p0"))[0] == 200     # restore com a MESMA tag
            assert len(engine.restores) == 1, engine.restores
            # troca de build: a engine passa a anunciar outro layout de estado
            engine.layout = L_B
            before = dict(engine.restores)
            status, text = await _chat(client, url, "p1")
            assert status == 200, text
            assert engine.restores == before, "restore pedida apesar do layout diferente"
            assert app.metrics.state_layout_refusals[(BACKEND, "state_layout_mismatch")] >= 1
            assert app.metrics.scheduler_admissions[(BACKEND, "interactive", "cold")] >= 1
    finally:
        await runner.cleanup()


# ---------------------------------------------------------------------------
# 6. handoff entre engines: mesmo veredito, motivo exato no `X-Pool-Reason`
# ---------------------------------------------------------------------------

def test_handoff_leva_o_motivo_exato_da_recusa():
    """`HandoffLayoutMismatch.reason` e' o que viaja em `X-Pool-Reason` e no contador."""
    from pool_proxy.handoff import ColdHandoff, HandoffLayoutMismatch
    for blob, engine, why in ((contract(L_A), contract(""), "state_layout_mismatch"),
                              (contract(""), contract(L_A), "state_layout_unknown"),
                              (contract(L_A), contract(L_B), "state_layout_mismatch")):
        with pytest.raises(HandoffLayoutMismatch) as exc:
            ColdHandoff._check_layout({"state_contract": blob}, {"state_contract": engine})
        assert exc.value.reason == why
        assert str(exc.value) == why
    # mesma tag: nenhum par e' recusado
    ColdHandoff._check_layout({"state_contract": contract(L_A)},
                              {"state_contract": contract(L_A)})
    ColdHandoff._check_layout({"state_contract": contract("")},
                              {"state_contract": contract("")})
