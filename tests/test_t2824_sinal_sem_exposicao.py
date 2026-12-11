"""t2824 — "sinal sem exposição": shadow ligado que roda e NUNCA poderia decidir.

O que esta suíte prova (CPU puro: sem GPU, sem rede, sem engine):

1. **O terceiro estado existe**: entre "não roda" (`quiet_s`, t2638) e "roda e decide" há
   "roda e nunca decide" — o `load_switch` ficou 98,7 h de S-MIX com 1 070 ticks e 0 decisões
   (t2823 §4.2) e o `placement` 194 turnos com `migraria: 0` (§5). Cada shadow passa a
   publicar `ticks`, `decisions_since_boot` e o histograma de `blocked_by` (com o modal);
2. **A definição é honesta**: no `kv_value`, avaliação do teto SINTÉTICO (`vault_probe`) não
   conta como decisão — decisão é despejo REAL sob pressão de espaço;
3. **`/stats` e `/metrics`**: `scheduler.shadows` traz os três com a forma estável, e o
   `/metrics` publica `pool_shadow_ticks_total`, `pool_shadow_decisions_total`,
   `pool_shadow_blocked_by_total{shadow,reason}` e `pool_shadow_would_refuse_total`;
4. **`pool_board_kv_evictions_total{backend}`**: o despejo de KV acumulado por placa, que só
   existia como delta de janela (o zero estrutural que ficou 4 dias invisível);
5. **Compatibilidade**: pool anterior à t2824 (sem os campos) devolve zeros, não erro — o
   gate ignora `ticks == 0`.
"""
from __future__ import annotations

import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(__file__))

from test_t2155_vault import _make, _put_snapshot  # noqa: E402  (harness do cofre)

from pool_proxy import kvvalue  # noqa: E402
from pool_proxy.scheduler.shadow import ShadowPlanner  # noqa: E402

AGORA = 1_700_000_000.0


def _settings(**over):
    base = dict(kv_value_shadow=True, kv_value_horizon_s=21600, kv_value_admit_floor=0.25,
                kv_value_prefill_tps=0.0, kv_value_log_every_s=0.0,
                kv_value_max_candidates=64, kv_value_probe_bytes=0)
    base.update(over)
    return SimpleNamespace(**base)


def _cand(sid, *, tokens=40000, nbytes=512 * 1024 ** 2, turns=5, age_s=0.0):
    return SimpleNamespace(session_id=sid, product="27b", prefix_tokens=tokens,
                           v4_bytes=nbytes, dispatch_count=turns,
                           last_active_at=AGORA - age_s)


# ---------------------------------------------------------------------------
# 1. kv_value: ticks, decisions e o histograma de motivos
# ---------------------------------------------------------------------------


def test_kv_value_so_conta_decisao_de_despejo_real():
    shadow = kvvalue.RetainValueShadow(kvvalue.Config(_settings()))
    cands = [_cand("a", nbytes=2 * 1024 ** 3, age_s=900),
             _cand("b", nbytes=1 * 1024 ** 3, age_s=10)]
    # (a) varredura sem candidato: prova de vida sim, decisão não
    shadow.evaluate("vault_lru_bytes", [], AGORA, 1024 ** 3)
    # (b) sem pressão de espaço: avaliou, não decidiu
    shadow.evaluate("vault_lru_bytes", cands, AGORA, 64 * 1024 ** 3)
    # (c) o teto SINTÉTICO: a pressão existe, mas não é exposição real (roda a cada varredura)
    shadow.evaluate("vault_probe", cands, AGORA, 1024 ** 3)
    shadow.evaluate("vault_probe", cands, AGORA, 1024 ** 3)
    exp = shadow.exposure()
    assert exp["ticks"] == 4
    assert exp["decisions"] == 0
    assert exp["blocked_by"] == {"sem_candidato": 1, "sem_pressao": 1, "so_probe": 2}
    assert exp["blocked_by_modal"] == "so_probe"          # a pressão que ele viu era sintética
    # (d) despejo REAL sob pressão: agora sim
    rep = shadow.evaluate("vault_lru_bytes", cands, AGORA, 1024 ** 3)
    assert rep["need_bytes"] > 0
    exp = shadow.exposure()
    assert exp["ticks"] == 5 and exp["decisions"] == 1
    assert exp["blocked_by_modal"] == "so_probe"          # 2 probes x 1 de cada outro
    assert shadow.snapshot()["blocked_by_modal"] == "so_probe"
    assert shadow.snapshot()["decisions"] == 1


def test_kv_value_com_a_flag_desligada_nao_polui_o_bloco():
    off = kvvalue.disabled_snapshot(configured=True)
    assert off["decisions"] == 0 and off["blocked_by"] == {} and off["would_refuse_total"] == 0


# ---------------------------------------------------------------------------
# 2. load_switch: o histograma é por CICLO (o "por que nunca decidiu")
# ---------------------------------------------------------------------------


async def test_load_switch_conta_o_motivo_por_ciclo_e_o_modal():
    """`ticks > 0` e `decisions == 0` com histograma de motivo: o caso do F-508."""
    from test_t2578_load_switch import make_sched

    sched, _park, clock, _cfg = make_sched()
    ls = sched.load_switch
    ls.cfg.min_samples = 2
    for _ in range(4):                     # 4 ciclos sem sobrecarga: avalia e NÃO decide
        clock.t += 6
        await sched._load_switch_tick()
    exp = ls.exposure()
    assert exp["ticks"] >= 4
    assert exp["decisions"] == 0
    assert exp["blocked_by"], "sem histograma não há 'por que nunca decidiu'"
    assert sum(exp["blocked_by"].values()) >= 4
    snap = ls.snapshot()
    assert snap["blocked_by_counts"] == exp["blocked_by"]
    assert snap["decisions_since_boot"] == 0
    assert snap["ticks"] == exp["ticks"]
    # uma decisão em shadow move `decisions_since_boot`
    ls.note_shadow("S-AG", "evictions")
    assert ls.exposure()["decisions"] == 1
    assert ls.snapshot()["decisions_since_boot"] == 1


# ---------------------------------------------------------------------------
# 3. placement: turnos x migraria x motivo
# ---------------------------------------------------------------------------


def test_placement_expoe_turnos_decisoes_e_motivo_modal():
    planner = ShadowPlanner(_settings(placement_shadow=True, placement_shadow_log_every_s=0.0),
                            clock=lambda: AGORA)
    for _ in range(3):
        planner.compare(product="27b", tokens=40000, origin="a", target="b",
                        reason="affinity", chosen=False, blob_bytes=0, prefill_tps=654.0)
    exp = planner.exposure()
    assert exp["ticks"] == 3 and exp["decisions"] == 0
    assert exp["blocked_by"] == {"affinity": 3}
    assert exp["blocked_by_modal"] == "affinity"
    planner.compare(product="27b", tokens=40000, origin="a", target="b",
                    reason="setup_switch", chosen=True, blob_bytes=1024, prefill_tps=654.0)
    exp = planner.exposure()
    assert exp["decisions"] == 1
    assert exp["blocked_by_modal"] == "affinity"


# ---------------------------------------------------------------------------
# 4. /stats: um bloco estável com os três shadows
# ---------------------------------------------------------------------------


def test_stats_publica_shadows_com_ticks_decisions_e_modal(tmp_path):
    sched, _park, _clock, _cfg = _make(tmp_path, vault={"max_bytes": 4 * 1024, "ttl_s": 0})
    sched.settings = _settings(kv_value_probe_bytes=1024)
    for sid, age in (("s-antiga", 900.0), ("s-media", 500.0), ("s-nova", 10.0)):
        _put_snapshot(tmp_path, sched, sid, size=2048, age_s=age)
    sched.sweep_vault()                      # uma varredura real, com pressão de espaço
    bloco = sched.snapshot()["shadows"]
    assert set(bloco) == {"kv_value", "placement", "load_switch"}
    kv = bloco["kv_value"]
    for chave in ("configured", "evaluations", "quiet_s", "ticks", "decisions_since_boot",
                  "blocked_by", "blocked_by_modal", "would_refuse"):
        assert chave in kv, chave
    assert kv["configured"] is True
    assert kv["ticks"] >= 1 and kv["decisions_since_boot"] >= 1   # houve despejo real
    assert isinstance(kv["blocked_by"], dict) and kv["blocked_by_modal"]
    # os outros dois não existem no harness: zeros e nenhum motivo (o gate ignora ticks == 0)
    for nome in ("placement", "load_switch"):
        assert bloco[nome]["ticks"] == 0
        assert bloco[nome]["decisions_since_boot"] == 0
        assert bloco[nome]["blocked_by"] == {}


def test_stats_do_shadow_sem_objeto_nao_quebra(tmp_path):
    sched, _park, _clock, _cfg = _make(tmp_path, vault={"max_bytes": 64 * 1024 ** 2,
                                                       "ttl_s": 0})
    sched.settings = _settings(kv_value_shadow=True)
    bloco = sched.snapshot()["shadows"]["kv_value"]      # objeto ainda não construído
    assert bloco["configured"] is True
    assert bloco["ticks"] == 0 and bloco["decisions_since_boot"] == 0
    assert bloco["blocked_by"] == {} and bloco["blocked_by_modal"] == ""


# ---------------------------------------------------------------------------
# 5. /metrics: as séries novas (inclusive o despejo por placa)
# ---------------------------------------------------------------------------


def test_metrics_publicam_ticks_decisions_blocked_by_e_would_refuse(tmp_path):
    sched, _park, _clock, _cfg = _make(tmp_path, vault={"max_bytes": 4 * 1024, "ttl_s": 0})
    sched.settings = _settings()
    for sid, age in (("s-antiga", 900.0), ("s-media", 500.0), ("s-nova", 10.0)):
        _put_snapshot(tmp_path, sched, sid, size=2048, age_s=age)
    sched.sweep_vault()
    sched.publish_shadow_metrics()
    texto = sched.metrics.render([])
    for nome in ("kv_value", "placement", "load_switch"):
        assert f'pool_shadow_ticks_total{{shadow="{nome}"}}' in texto
        assert f'pool_shadow_decisions_total{{shadow="{nome}"}}' in texto
    assert 'pool_shadow_decisions_total{shadow="kv_value"} 1' in texto
    assert 'pool_shadow_would_refuse_total{shadow="kv_value"}' in texto
    assert "pool_shadow_blocked_by_total{" in texto
    assert 'reason="decidido"' in texto


def test_metrics_publicam_despejo_de_kv_acumulado_por_placa(tmp_path):
    """`pool_board_kv_evictions_total{backend}`: o contador que só existia como delta."""
    sched, _park, _clock, _cfg = _make(tmp_path, vault={"max_bytes": 4 * 1024, "ttl_s": 0})
    board = sched.boards["rtx3090-27b"]
    antes = int(board.evicted_lru)
    sched._publish_board_metrics()
    texto = sched.metrics.render([])
    assert "pool_board_kv_evictions_total{backend=\"rtx3090-27b\"} %d" % antes in texto
    # um despejo unificado (caminho da engine) move a série junto com o contador da placa
    board.evicted_lru = antes + 3
    sched._publish_board_metrics()
    texto = sched.metrics.render([])
    assert 'pool_board_kv_evictions_total{backend="rtx3090-27b"} %d' % (antes + 3) in texto
    assert "# TYPE pool_board_kv_evictions_total counter" in texto
