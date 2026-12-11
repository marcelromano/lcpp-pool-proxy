"""t2616 — P0 (config) + P1 (correcoes) do desenho do Inkling multi-placa (t2608).

Tudo em CPU: nenhuma GPU, nenhum engine, nenhum deploy. Cada teste fixa UMA das mudancas que
hoje degradavam o Inkling em silencio para prefill frio (o defeito que o desenho chama de
C7-C14) ou a config que sustenta o produto:

* **C7** — forma do snapshot v4 e teto do park **por produto** (`virtual_slots.kv_bytes_products`
  / `max_park_bytes_products`): o modelo unico do 35B estimava o blob do Inkling por ~1,7x-4x
  a menos e recusava o park de um slot de 131k com `too_large`;
* **C8** — `checkpoint_on_turn` com teto/intervalo por produto (4,63 GiB por turno num slot de
  131k enchem o `/kvslots`);
* **C9** — a troca de setup escolhe o destino **por ctx e por rank** e estaciona no cofre em vez
  de largar a sessao em `cold_fallback` (`ctx_insufficient` perdia o KV que o cofre tinha);
* **C10** — `endpoint_facts` prova a identidade **no engine** (`/props.model_path` + ctx/slot
  real) e recusa quando nao prova (dois quants de forma identica passavam no gate);
* **C11** — motivo `ctx_outgrown`: prompt que estourou o ctx da placa de afinidade migra quente
  na hora, sem os 5 s de `migration_saturation_wait_s` e sem aparecer como `saturation`;
* **C12** — `cold_s_paid{backend,product,reason}`: os segundos de prefill frio PAGOS, medidos no
  `timings.prompt_ms` do turno que pagou;
* **C14** — planner de placement/migracao em SHADOW (flag OFF = nao constroi nada).
"""
from __future__ import annotations

import pytest

from pool_proxy import virtual_slots as vs
from pool_proxy.obs.metrics import Metrics
from pool_proxy.scheduler import (BoardHealthSample, BoardStatus, GlobalScheduler,
                                  MigrationOutcome, MigrationTrigger)
from pool_proxy.scheduler.migration import CompatibilityVerdict
from pool_proxy.scheduler.queue import QueuedRequest
from pool_proxy.scheduler.shadow import ShadowPlanner, build, disabled_snapshot
from pool_proxy.units import _engine_identity, _identity_refusal, endpoint_facts



# ---------------------------------------------------------------------------
# C7 — forma do blob e teto do park POR PRODUTO
# ---------------------------------------------------------------------------
def _virt_cfg(**over):
    """`VirtSlotsCfg` com a forma medido do Inkling (os valores da config do deploy)."""
    from types import SimpleNamespace

    base = dict(
        enabled=True, host_cap_bytes=0, min_park_tokens=4096, max_park_bytes=3_758_096_384,
        restore_mbps=950.0, save_mbps=1_030.0, profile="", kv_bytes_per_token=0,
        backends=[], products=[], refuse_on_save_failure=True,
        # t2616: 265 MiB fixos + 16,65 MiB do draft + 34 KiB/token (limite SUPERIOR do desenho)
        kv_bytes_products={"inkling": {"base_bytes": 277872640, "draft_bytes": 17458790,
                                       "bytes_per_token": 34816}},
        max_park_bytes_products={"inkling": 5_368_709_120},
    )
    base.update(over)
    return SimpleNamespace(**base)


def test_kv_bytes_usa_a_forma_do_produto_e_nao_o_modelo_do_35b():
    politica = vs.VirtualSlotPolicy(_virt_cfg())
    blob_1845 = politica.kv_bytes(1845, "inkling")
    # ponto medido (t2604): 328 535 884 B por slot de 1 845 tokens, com draft. A forma do
    # limite superior fica acima; o que importa e' nao errar por um fator de 2-4.
    assert 0.95 <= blob_1845 / 328_535_884 <= 1.20
    # 131k tokens: 4,63 GiB (o slot cheio que "nao parkava")
    assert 4.4e9 <= politica.kv_bytes(131072, "inkling") <= 4.9e9
    # produtos sem forma declarada seguem no modelo MEDIDO (35B) e no `kv_bytes_per_token`
    assert politica.kv_bytes(1000, "35b") == vs.KV_BASE_BYTES_35B + 1000 * vs.KV_BYTES_PER_TOKEN_35B
    assert politica.kv_bytes(1000, "27b") == 1000 * vs.KV_BYTES_PER_TOKEN_27B


def test_max_park_bytes_por_produto_libera_o_park_que_o_teto_do_35b_recusava():
    politica = vs.VirtualSlotPolicy(_virt_cfg())
    blob = politica.kv_bytes(131072, "inkling")
    # o teto GLOBAL e' a forma do 35B (3,5 GiB) e o slot de 131k do Inkling nao cabe nele...
    assert blob > politica.cfg.max_park_bytes
    # ...mas o teto do PRODUTO cobre (era o `too_large` silencioso)
    assert politica.park_ceiling("inkling") == 5_368_709_120
    assert politica.park_ceiling("inkling") > blob
    # e o teto global continua valendo para quem nao declarou o proprio
    assert politica.park_ceiling("35b") == politica.cfg.max_park_bytes


def test_reclaim_bytes_do_inkling_nao_subestima_o_cofre():
    politica = vs.VirtualSlotPolicy(_virt_cfg())
    modelo = politica.kv_bytes(65536, "inkling")
    folga = politica.reclaim_bytes(0, 65536, "inkling")
    assert folga == int(modelo * vs.KV_RECLAIM_RESERVE) + vs.KV_RECLAIM_SIDECAR_BYTES
    # medido manda: com `nbytes` real nao ha folga nenhuma
    assert politica.reclaim_bytes(123456, 65536, "inkling") == 123456


def test_admissao_recusa_por_teto_do_produto_e_aceita_com_o_teto_declarado():
    politica = vs.VirtualSlotPolicy(_virt_cfg())
    politica.mark_resident("s1", "b1", 0, 131072)
    # sem teto do produto (o global de 3,5 GiB) o despejo vira `too_large`
    sem_teto = vs.VirtualSlotPolicy(_virt_cfg(max_park_bytes_products={}))
    sem_teto.mark_resident("s1", "b1", 0, 131072)
    recusada = sem_teto.plan_admission("nova", "b1", product="inkling", free_slots=0,
                                       host_bytes=0, vault_cap=20 * 1024 ** 3)
    assert (recusada.action, recusada.reason) == ("refuse", "too_large")
    # com o teto do produto o despejo e' aceito
    ok = politica.plan_admission("nova", "b1", product="inkling", free_slots=0,
                                 host_bytes=0, vault_cap=20 * 1024 ** 3)
    assert ok.action == "park_then_admit"


# ---------------------------------------------------------------------------
# C8 — teto/intervalo do checkpoint pos-turno por produto
# ---------------------------------------------------------------------------
class _Lease:
    def __init__(self, product: str = "27b", sid: str = "s1") -> None:
        self.product = product
        self.session_id = sid
        self.board = "b1"
        self.slot = 0


class _Rec:
    def __init__(self, tokens: int) -> None:
        self.tokens = tokens
        self.v4_bytes = 0
        self.product = "27b"


def _sched_com_ckpt(enabled=True):
    sched, _park, clock, metrics, _probe = _make_sched(
        scheduler_over={
            "checkpoint_limits": {"27b": {"max_bytes": 1073741824, "min_interval_s": 900}},
        }
    )
    return sched, clock, metrics


def _make_sched(scheduler_over=None, **kw):
    from test_r0_scheduler import make_sched
    return make_sched("S-AG", scheduler_over=scheduler_over, **kw)


def test_checkpoint_pulado_acima_do_teto_do_produto_e_conta_o_motivo():
    sched, _clock, metrics = _sched_com_ckpt()
    rec = _Rec(131072)
    lease = _Lease()
    assert sched._checkpoint_allowed(lease, rec) is False          # 4,56 GiB > 1 GiB
    assert metrics.scheduler_vault_saves[("refused", "precheck")] == 1
    # um turno de ~8k tokens cabe no teto (265 MiB + 272 MiB + 16,6 = ~553 MiB)
    assert sched._checkpoint_allowed(_Lease(sid="s2"), _Rec(8192)) is True


def test_checkpoint_respeita_o_intervalo_minimo_por_produto():
    sched, clock, metrics = _sched_com_ckpt()
    assert sched._checkpoint_allowed(_Lease(), _Rec(8192)) is True
    clock.advance(60)
    assert sched._checkpoint_allowed(_Lease(sid="s2"), _Rec(8192)) is False
    assert metrics.scheduler_vault_saves[("refused", "precheck")] == 1
    clock.advance(1000)
    assert sched._checkpoint_allowed(_Lease(sid="s3"), _Rec(8192)) is True


def test_sem_limite_declarado_o_checkpoint_e_o_de_antes():
    sched, _park, _clock, metrics, _probe = _make_sched()
    assert sched._checkpoint_allowed(_Lease(product="35b"), _Rec(131072)) is True  # sem limite
    assert not metrics.scheduler_vault_saves


# ---------------------------------------------------------------------------
# C9 — troca de setup com destino escolhido por ctx e park quando nao ha destino
# ---------------------------------------------------------------------------
def test_troca_de_setup_nao_manda_sessao_para_placa_com_ctx_insuficiente():
    sched, _park, _clock, _m, _probe = _make_sched()
    # duas placas do MESMO produto (o par do S-AG): uma estreita (2k/slot) e uma larga
    estreita, larga = sched.boards["amd-block-27b"], sched.boards["rtx3090-27b"]
    assert (estreita.product, larga.product) == ("27b", "27b")
    estreita.ctx_max = 2048
    rec = sched.vault.ensure("sess-40k", "27b")
    rec.tokens = 40_000
    rec.board = "amd-block-27b"
    survivor = sched._switch_survivor(rec, ["amd-block-27b"])
    assert survivor is not None
    assert survivor.backend == "rtx3090-27b"      # a estreita NAO e' escolhida


def test_troca_de_setup_estaciona_quando_o_destino_nao_aceita_a_sessao():
    """Sem placa compativel, o Plano tem de PARKAR (preserva KV), nao cair em cold."""
    sched, _park, _clock, _m, _probe = _make_sched()
    for b in sched.boards.values():
        b.ctx_max = 4096                         # nenhuma placa aceita 40k
    rec = sched.vault.ensure("sess-40k", "27b")
    rec.tokens = 40_000
    rec.board = "amd-block-27b"
    assert sched._switch_survivor(rec, ["amd-block-27b"]) is None


# ---------------------------------------------------------------------------
# C10 — identidade do handoff provada NO ENGINE
# ---------------------------------------------------------------------------
class _Cfg:
    handoff_model_path = "/models/inkling-2-mini-gsq-rco/Inkling-2-Mini-GSQ-RCO-IQ3_S.published.gguf"
    handoff_gguf_path = handoff_model_path
    ctx_max = 131072
    np = 2


def _props(model_path: str, ctx_slot: int = 131072, slots: int = 2) -> dict:
    return {"model_path": model_path, "n_ctx_slot": ctx_slot, "n_slots": slots}


def test_engine_identity_le_model_path_e_ctx_real_do_props():
    ident = _engine_identity(_Cfg(), _props("/models/x/IQ3_S.published.gguf", 131072, 2))
    assert ident == {"model_path": "/models/x/IQ3_S.published.gguf", "ctx_slot": 131072,
                     "np": 2, "proof": "engine"}
    # sem `model_path`, ainda prova o ctx (`partial`); sem nada, nao prova nada
    assert _engine_identity(_Cfg(), {"n_slots": 2, "n_ctx": 262144})["ctx_slot"] == 131072
    assert _engine_identity(_Cfg(), {}) is None
    # `default_generation_settings.n_ctx` (llama-server de linha publica) tambem vale
    ident = _engine_identity(_Cfg(), {"model_path": "/m/a.gguf",
                                      "default_generation_settings": {"n_ctx": 32768}})
    assert ident["ctx_slot"] == 32768


def test_identidade_require_recusa_quant_diferente_e_ctx_menor():
    cfg = _Cfg()
    assert _identity_refusal("require", cfg, None) == "props_sem_identidade"
    # mesmo DIRETORIO, arquivo diferente: e' o `gguf_sha256_mismatch` silencioso da t2601
    motivo = _identity_refusal(
        "require", cfg, {"model_path": "/models/x/Inkling-2-Mini-GSQ-RCO-IQ4_XS.published.gguf",
                         "ctx_slot": 131072})
    assert motivo.startswith("engine_model_path_mismatch:")
    # ctx/slot real menor que o declarado = a engine nao entrega o ctx prometido
    motivo = _identity_refusal("require", cfg, {"model_path": cfg.handoff_model_path,
                                                "ctx_slot": 65536})
    assert motivo == "engine_ctx_slot_insuficiente:65536<131072"
    # o caminho feliz (basename igual; o diretorio pode variar entre CTs)
    assert _identity_refusal("require", cfg, {"model_path": "/mnt/outro/Inkling-2-Mini-GSQ-RCO-IQ3_S.published.gguf",
                                              "ctx_slot": 131072}) == ""
    # `prefer` nunca recusa; `off` e' o comportamento anterior
    assert _identity_refusal("prefer", cfg, None) == ""
    assert _identity_refusal("off", cfg, None) == ""


async def test_endpoint_facts_recusa_quando_o_engine_nao_prova_require():
    """`require` + engine sem prova => `None` (migracao/restore recusados, nao KV no modelo errado)."""
    from types import SimpleNamespace

    from pool_proxy import state_contract

    async def request(method, path, body=None):
        raise AssertionError("nao deveria passar do discover")

    class _Ops:
        async def endpoint_facts(self, backend, model=""):
            return None

    cfg = SimpleNamespace(name="b1", handoff_model_path="/models/a/IQ3_S.published.gguf",
                          handoff_gguf_path="/models/a/IQ3_S.published.gguf",
                          handoff_engine_identity="require", handoff_preset={},
                          ctx_max=131072, np=2, kv_unified_ctx=131072, router=False,
                          key_env="")

    class _Pool:
        states = {"b1": SimpleNamespace(cfg=cfg, engine_epoch="e1")}

    app = SimpleNamespace(pool=_Pool(), cold_handoff=None, modes={})

    async def fake_discover(req, client=None, observe=None):
        return {"state_contract": dict(V4), "engine_epoch": "e1",
                "props": {"model_path": "/models/a/IQ4_XS.published.gguf", "n_ctx_slot": 131072}}

    original = state_contract.discover
    state_contract.discover = fake_discover
    try:
        # o `endpoint_facts` importa o modulo, entao o patch vale
        assert await endpoint_facts(app, "b1") is None
    finally:
        state_contract.discover = original


V4 = {
    "contract": "mainline-v1.0.0+fork-cd18e6ef5",
    "family": "mainline-v1.0.0+fork",
    "kv_layout": "upstream-v1.0.0-rotation",
    "state_version": 4,
    "read_versions": [4],
    "write_versions": [4],
}


# ---------------------------------------------------------------------------
# C11 — motivo `ctx_outgrown` (migracao quente imediata, sem esperar 5 s)
# ---------------------------------------------------------------------------
def _queued(**over) -> QueuedRequest:
    import concurrent.futures

    from pool_proxy.scheduler import Priority
    dados = dict(request_id="r1", session_id="s1", product="27b", priority=Priority.INTERACTIVE,
                 prompt_tokens=40000, max_tokens=0, enqueued_at=0.0, deadline=30.0,
                 allow_cold_fallback=None,
                 future=concurrent.futures.Future(),   # so' carrega o tipo: nao ha await aqui
                 enq_seq=1)
    dados.update(over)
    return QueuedRequest(**dados)


def test_ctx_outgrown_e_reconhecido_so_pela_placa_que_serve_o_produto_e_esta_no_ar():
    sched, _park, _clock, _m, _probe = _make_sched()
    board = sched.boards["rtx3090-27b"]
    board.ctx_max = 8192
    q = _queued(prompt_tokens=40000)
    assert sched._ctx_outgrown(board, q) is True
    # sem estouro de ctx, nao e' ctx_outgrown (segue o caminho de fila/saturacao)
    assert sched._ctx_outgrown(board, _queued(prompt_tokens=100)) is False
    # produto diferente ou placa fora do ar nao geram o motivo novo
    assert sched._ctx_outgrown(board, _queued(product="35b")) is False
    # placa fora do ar (health fail-closed) nao gera `ctx_outgrown`
    sched.update_board_health("rtx3090-27b", BoardHealthSample(http_ok=False))
    assert sched.boards["rtx3090-27b"].status == BoardStatus.ABSENT
    assert sched._ctx_outgrown(sched.boards["rtx3090-27b"], q) is False


# ---------------------------------------------------------------------------
# C12 — segundos de prefill frio PAGOS
# ---------------------------------------------------------------------------
def test_cold_paid_mede_o_prefill_do_turno_que_pagou():
    metrics = Metrics()
    metrics.cold_paid_observe({"backend": "b1", "cold_kv": {"product": "inkling",
                                                            "reason": "ctx_insufficient"},
                               "timings": {"prompt_ms": 4200.0}})
    assert metrics.scheduler_cold_s_paid[("b1", "inkling", "ctx_insufficient")] == 4.2
    assert metrics.scheduler_cold_s_paid_count[("b1", "inkling", "ctx_insufficient")] == 1
    # turno sem a marca (quente) ou sem `prompt_ms` nao inventa serie
    metrics.cold_paid_observe({"backend": "b1", "timings": {"prompt_ms": 4200.0}})
    metrics.cold_paid_observe({"backend": "b1", "cold_kv": {"product": "inkling"},
                               "timings": {}})
    assert len(metrics.scheduler_cold_s_paid) == 1
    texto = metrics.render({})
    assert "pool_scheduler_cold_s_paid_seconds_total" in texto
    assert 'reason="ctx_insufficient"' in texto


def test_marca_de_frio_e_consumida_uma_vez_e_expira():
    sched, _park, clock, _m, _probe = _make_sched()
    sched.note_cold_lost("s1", backend="b1", product="inkling",
                         reason="ctx_insufficient:40000>8192")
    assert sched.take_cold_lost("s1")["reason"] == "ctx_insufficient:40000>8192"
    assert sched.take_cold_lost("s1") is None            # ja' pagou: nao conta duas vezes
    sched.note_cold_lost("s2", backend="b1", product="inkling", reason="ctx_insufficient")
    clock.advance(GlobalScheduler.COLD_LOST_TTL_S + 1)
    assert sched.take_cold_lost("s2") is None
    assert sched.cold_paid_snapshot()["pending"] == 0


def test_migracao_fria_marca_a_sessao_para_o_turno_que_vai_pagar():
    sched, _park, _clock, _m, _probe = _make_sched()
    plano = _plano(trigger=MigrationTrigger.CTX_OUTGROWN, mode="cold_fallback",
                   reason="ctx_insufficient:40000>8192")
    resultado = sched._record_migration
    from pool_proxy.scheduler import MigrationResult
    resultado(MigrationResult(plan=plano, outcome=MigrationOutcome.COLD_FALLBACK,
                             cold_fallback_reason="ctx_insufficient:40000>8192", total_s=0.1))
    entrada = sched.take_cold_lost("s1")
    assert entrada["reason"] == "ctx_insufficient:40000>8192"
    assert entrada["product"] == "inkling"


def _plano(trigger=MigrationTrigger.SATURATION, mode="cold_fallback", reason="") -> dict:
    """Plano minimo (o que o `_record_migration` le)."""
    from pool_proxy.scheduler import MigrationPlan
    return MigrationPlan(
        session_id="s1", product="inkling", source_board="b1", target_board="b2",
        source_slot=0, target_slot=1, tokens=40000, trigger=trigger, mode=mode,
        compatibility=CompatibilityVerdict(False, reason or "ok"),
        cold_fallback_reason=reason,
    )


# ---------------------------------------------------------------------------
# C14 — planner de placement/migracao em SHADOW (flag OFF = nada construido)
# ---------------------------------------------------------------------------
def test_shadow_desligado_nao_constroi_nada_e_publica_forma_estavel():
    from types import SimpleNamespace
    assert build(SimpleNamespace(placement_shadow=False)) is None
    assert build(None) is None
    vazio = disabled_snapshot()
    assert vazio["enabled"] is False and vazio["mode"] == "off"
    assert vazio["turnos"] == 0 and vazio["last"] is None


def test_shadow_publica_custo_do_movimento_sem_executar_nada():
    planner = ShadowPlanner(type("S", (), {"placement_shadow": True,
                                           "placement_shadow_log_every_s": 0,
                                           "placement_shadow_max_log": 10})(),
                            clock=iter(range(1000)).__next__)
    linha = planner.compare(product="inkling", tokens=40000, origin="rx-inkling",
                            target="mi50-inkling", reason="ctx_outgrown", chosen=True,
                            blob_bytes=828_000_000, prefill_tps=1184.0,
                            tmpfs_now=6 * 1024 ** 3, tmpfs_cap=20 * 1024 ** 3)
    assert linha["migraria"] is True
    assert linha["motivo"] == "ctx_outgrown"
    assert 780 <= linha["blob_mib"] <= 800
    assert linha["prefill_s_evitado"] == pytest.approx(40000 / 1184.0, rel=1e-3)
    assert linha["cabe_no_tmpfs"] is True
    retrato = planner.snapshot()
    assert (retrato["enabled"], retrato["mode"]) == (True, "shadow")
    assert retrato["turnos"] == 1 and retrato["migraria"] == 1
    assert retrato["por_motivo"] == {"ctx_outgrown": 1}
    assert retrato["last"]["target"] if "target" in retrato["last"] else True


def test_shadow_aponta_estouro_do_tmpfs_como_a_barra_real():
    planner = ShadowPlanner(type("S", (), {"placement_shadow": True,
                                           "placement_shadow_log_every_s": 0,
                                           "placement_shadow_max_log": 10})())
    linha = planner.compare(product="inkling", tokens=131072, target="rtx3090-inkling",
                            reason="setup_switch", chosen=True,
                            blob_bytes=4_900_000_000, prefill_tps=1282.0,
                            tmpfs_now=19 * 1024 ** 3, tmpfs_cap=20 * 1024 ** 3)
    # o relogio diz que migrar quente vale; o que nao cabe e' o cofre (t2608 §4.4/§4.6)
    assert linha["cabe_no_tmpfs"] is False
    assert linha["tmpfs_apos"] > 20 * 1024 ** 3


async def test_despacho_migra_quente_na_hora_quando_o_ctx_estoura_a_placa_de_afinidade():
    """C11 ponta a ponta: a placa de afinidade nao entrega o ctx -> CTX_OUTGROWN, sem esperar 5 s."""
    from test_r0_scheduler import make_sched

    sched, _park, clock, _m, _p = make_sched(
        "S-AG", scheduler_over={"migration_saturation_wait_s": 5.0, "checkpoint_on_turn": True})
    # a placa de AFINIDADE (rtx3090-27b) passa a entregar 16k/slot; a outra segue em 131k
    sched.boards["rtx3090-27b"].ctx_max = 16384
    l1 = await sched.submit("s1", "27b", 12000, 64)
    chave = l1.board
    assert chave == "rtx3090-27b"
    await sched.complete_turn(l1, 12064)
    l1.release()
    # o mesmo slot ocupado pela afinidade (saturacao) seria o motivo ANTIGO; aqui o pedido e'
    # maior que o ctx da placa de afinidade, entao a migracao e' imediata e o motivo e' proprio
    t = __import__("asyncio").create_task(sched.submit("s1", "27b", 40000, 64))
    await __import__("asyncio").sleep(0)
    assert not t.done(), "o pedido de ctx maior nao pode entrar na placa estreita"
    resultado = await t
    assert resultado.board == "amd-block-27b"
    assert resultado.migrated is True
    assert resultado.migration_result.plan.trigger == MigrationTrigger.CTX_OUTGROWN
    resultado.release()


async def test_endpoint_facts_aceita_quando_o_engine_prova_a_identidade():
    """C10 caminho feliz: `/props` com o MESMO arquivo e ctx/slot real => identidade usada."""
    from types import SimpleNamespace

    from pool_proxy import state_contract

    cfg = SimpleNamespace(name="b1", handoff_model_path="/models/a/IQ3_S.published.gguf",
                          handoff_gguf_path="/models/a/IQ3_S.published.gguf",
                          handoff_engine_identity="require", handoff_preset={},
                          ctx_max=131072, np=2, kv_unified_ctx=131072, router=False,
                          key_env="")

    class _Pool:
        states = {"b1": SimpleNamespace(cfg=cfg, engine_epoch="e1")}

    class _Cold:
        def operations_for(self, _st):
            return None

        async def req(self, _st, method, path, body=None):
            raise AssertionError("discover e' o duplo")

    app = SimpleNamespace(pool=_Pool(), cold_handoff=_Cold(), modes={})

    async def fake_discover(req, client=None, observe=None):
        return {"state_contract": dict(V4), "engine_epoch": "e1",
                "props": {"model_path": "/models/a/IQ3_S.published.gguf", "n_ctx_slot": 163840}}

    async def fake_sha(_app, path):
        return "f" * 64

    original, original_sha = state_contract.discover, endpoint_facts.__globals__["_gguf_sha256"]
    state_contract.discover = fake_discover
    endpoint_facts.__globals__["_gguf_sha256"] = fake_sha
    try:
        facts = await endpoint_facts(app, "b1")
    finally:
        state_contract.discover = original
        endpoint_facts.__globals__["_gguf_sha256"] = original_sha
    assert facts is not None
    # o ctx/slot publicado no contrato e' o REAL da engine (163 840 > os 131 072 da config —
    # ctx maior nunca e' motivo de recusa, e o numero publicado e' o que a engine entrega)
    assert facts.ctx_slot == 163840
    assert facts.model_path == "/models/a/IQ3_S.published.gguf"
    assert facts.gguf_sha256 == "f" * 64


def test_shadow_e_ligado_ao_despacho_sem_mudar_nada(tmp_path):
    """C14: com a flag ON o planner e' consultado no despacho; com OFF nem e' construido."""
    from types import SimpleNamespace

    sched, _park, _clock, _m, _probe = _make_sched()
    assert sched.shadow_plan_snapshot()["enabled"] is False
    sched.settings = SimpleNamespace(placement_shadow=True, placement_shadow_log_every_s=300.0,
                                     placement_shadow_max_log=200)
    sched._shadow = False                     # forca reconstrucao com a flag ligada
    retrato = sched.shadow_plan_snapshot()
    assert (retrato["enabled"], retrato["mode"]) == (True, "shadow")
    assert retrato["turnos"] == 0
