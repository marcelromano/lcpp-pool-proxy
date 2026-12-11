"""F-415/t2519#8 — `pool_kv_lost_total{reason}` e o alerta horario do `pp_alert`.

O item da fila pede DUAS coisas: uma serie unica para o KV que o pool PERDEU (por motivo) e
um alerta por hora quando `save_recusado`, `host_cap` ou `park_failed` aparecem.

Antes, a mesma perda estava espalhada em tres series (`scheduler_vault_saves_total
{result="refused",reason="engine"}`, `scheduler_virtual_refusals_total{reason="host_cap"}` e
`...{reason="park_failed"}`) e cada painel/alerta refazia a soma na mao; uma serie nova
mudava a conta de todo mundo. O `kv_lost_total{reason}` fecha a leitura num nome.

O que este arquivo fixa:

1. `save_recusado` = a recusa de save da ENGINE (`scheduler_vault_save("refused","engine")`),
   incluindo o caminho real do `SlotStateStore._refuse_save`;
2. `host_cap`/`park_failed`/... = DELTA das recusas de sessao virtual publicadas pelo
   scheduler (`set_scheduler_virtual`) — e uma recusa que nao cresceu nao conta de novo;
3. motivo fora da taxonomia cai em `other` (rotulo de Prometheus nao ganha cardinalidade
   aberta), e o motivo `ok` de save NAO conta como perda;
4. a serie e' publicada no expositor, entra no retrato do t2401 (sobrevive ao restart) e
   volta somada no `restore_counters`;
5. `pp_alert`: `series_por_rotulo` le por motivo, `delta_janela_kv` da' a janela de 1 h por
   motivo (com reset tratado), o veredito dispara com `> 0` e o item diz QUANTO de cada
   motivo; o historico poda como o das falhas de despacho e a serie ausente NAO alerta.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.dirname(__file__))

from test_r0_scheduler import FakeClock, FakeParkAndTransport, FakeProbe, make_scheduler_cfg  # noqa: E402
from test_t2155_vault import _healthy  # noqa: E402

from pool_proxy.obs.metrics import KV_LOST_REASONS, Metrics  # noqa: E402
from pool_proxy.scheduler import GlobalScheduler  # noqa: E402
from pool_proxy.units import SlotStateStore  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import pp_alert as alerta  # noqa: E402


# --------------------------------------------------------------------- 1. save_recusado
def _app_com_slots(metrics):
    st = SimpleNamespace(operation_blocked=False, dirty_fenced=False)
    return SimpleNamespace(pool=SimpleNamespace(states={"b": st}), metrics=metrics)


def test_save_recusado_conta_kv_perdido():
    """A recusa da engine e' `save_recusado`: UM ponto de incremento, no contador de saves."""
    metrics = Metrics()
    SlotStateStore(_app_com_slots(metrics))._refuse_save("b", 0, "save_recusado (HandoffError)",
                                                        "s1")
    assert metrics.scheduler_vault_saves == {("refused", "engine"): 1}
    assert metrics.kv_lost == {"save_recusado": 1}


@pytest.mark.parametrize("why", [
    "envelope_sem_terminal_completed",
    "sem_tokens (sem_contadores: slot restaurado sem tarefa)",
    "backend_sob_fence/operacao_bloqueada",
])
def test_recusa_que_nao_e_save_recusado_nao_inventa_kv_perdido(why):
    """`envelope`/`precheck` continuam na serie propria: nao sao "a engine recusou o save"."""
    metrics = Metrics()
    SlotStateStore(_app_com_slots(metrics))._refuse_save("b", 0, why, "s1")
    assert metrics.scheduler_vault_saves  # a recusa foi contada
    assert metrics.kv_lost == {}


def test_save_ok_nao_e_kv_perdido():
    metrics = Metrics()
    metrics.scheduler_vault_save("ok", "ok")
    metrics.scheduler_vault_save("refused", "precheck")
    metrics.scheduler_vault_save("refused", "no_space")
    assert metrics.kv_lost == {}


# ------------------------------------------------- 2. recusas de sessao virtual (delta)
def test_delta_das_recusas_vira_kv_lost_sem_contar_duas_vezes():
    metrics = Metrics()
    metrics.set_scheduler_virtual(0, 0, 0, {"host_cap": 2, "park_failed": 1})
    assert metrics.kv_lost == {"host_cap": 2, "park_failed": 1}
    # MESMO retrato publicado de novo (o scheduler publica a cada passe): nada a contar
    metrics.set_scheduler_virtual(0, 0, 0, {"host_cap": 2, "park_failed": 1})
    assert metrics.kv_lost == {"host_cap": 2, "park_failed": 1}
    # so' o que CRESCEU conta
    metrics.set_scheduler_virtual(0, 0, 0, {"host_cap": 5, "park_failed": 1})
    assert metrics.kv_lost == {"host_cap": 5, "park_failed": 1}


def test_recusa_que_diminuiu_e_processo_novo_e_nao_conta():
    """A `VirtualSlots` nao restaura `stats.refused`: depois de um restart o dict recomeca
    menor. Isso nao e' perda nova (o retrato do t2401 ja' guardou o `kv_lost`)."""
    metrics = Metrics()
    metrics.set_scheduler_virtual(0, 0, 0, {"host_cap": 4})
    metrics.set_scheduler_virtual(0, 0, 0, {"host_cap": 1})       # "restart"
    assert metrics.kv_lost == {"host_cap": 4}
    metrics.set_scheduler_virtual(0, 0, 0, {"host_cap": 2})       # cresce a partir do novo
    assert metrics.kv_lost == {"host_cap": 5}


def test_motivo_fora_da_taxonomia_cai_em_other():
    metrics = Metrics()
    metrics.set_scheduler_virtual(0, 0, 0, {"motivo_novo_qualquer": 3})
    metrics.note_kv_lost("save_recusado")
    metrics.note_kv_lost("lixo que nunca deveria ser rotulo")
    assert metrics.kv_lost == {"other": 4, "save_recusado": 1}
    assert set(metrics.kv_lost) <= set(KV_LOST_REASONS)


# ----------------------------------------------------------------- 3. expositor/retrato
def test_serie_publicada_no_expositor():
    metrics = Metrics()
    metrics.note_kv_lost("save_recusado")
    texto = metrics.render([])
    assert "# TYPE pool_kv_lost_total counter" in texto
    assert 'pool_kv_lost_total{reason="save_recusado"} 1' in texto
    # com o contador vazio a serie nao aparece (nao inventa zero que pareca cobertura)
    assert "pool_kv_lost_total" not in Metrics().render([])


def test_kv_lost_sobrevive_ao_restart():
    metrics = Metrics()
    metrics.note_kv_lost("host_cap", 2)
    metrics.scheduler_vault_save("refused", "engine")
    payload = metrics.counters_payload()
    assert payload["kv_lost"] == {"host_cap": 2, "save_recusado": 1}

    novo = Metrics()
    novo.restore_counters(payload)
    assert novo.kv_lost == {"host_cap": 2, "save_recusado": 1}
    # o processo novo continua contando de onde parou (monotonico)
    novo.note_kv_lost("host_cap")
    assert novo.kv_lost == {"host_cap": 3, "save_recusado": 1}
    # e o retrato restaurado ja' aparece no expositor antes da 1a recusa desta subida
    assert 'pool_kv_lost_total{reason="host_cap"} 3' in novo.render([])


# ------------------------------------------------ 4. caminho real do scheduler (park)
async def test_park_failed_conta_kv_perdido_no_scheduler(tmp_path):
    """`_park_session` que nao completa depois do POST: `park_failed` na serie unica."""
    metrics = Metrics()
    clock = FakeClock()
    cfg = make_scheduler_cfg(scheduler_over={"vault": {"min_free_bytes": 0},
                                            "virtual_slots": {"enabled": True}})

    class _SemSave(FakeParkAndTransport):
        async def save_v4(self, backend, slot, session_id, model=""):
            return None, 0, 0.0                     # engine nao devolveu snapshot

    park = _SemSave(clock)
    sched = GlobalScheduler(
        cfg.settings.units, {b.name: b for b in cfg.backends}, ops=park, transport=park,
        metrics=metrics, clock=clock.now, sleep=clock.sleep, host_probe=FakeProbe(),
        snapshot_dir=str(tmp_path),
    )
    _healthy(sched)
    sched.vault.ensure("s-park", "27b", now=sched.clock()).tokens = 1024
    with pytest.raises(Exception):
        await sched._park_session("rtx3090-27b", 0, "s-park", "", reason="eviction")
    # a recusa so' chega a serie no proximo passe que publica a tabela de sessoes
    sched._publish_board_metrics()
    assert metrics.kv_lost.get("park_failed") == 1


# ----------------------------------------------------------------- 5. pp_alert (1 h)
def _texto(**motivos) -> str:
    linhas = ["pool_setup_switches_15m 0"]
    for motivo, valor in motivos.items():
        linhas.append(f'pool_kv_lost_total{{reason="{motivo}"}} {valor}')
    return "\n".join(linhas) + "\n"


def test_series_por_rotulo_le_por_motivo():
    texto = _texto(save_recusado=3, host_cap=1, no_victim=7)
    assert alerta.series_por_rotulo(texto, alerta.KV_LOST_METRIC, "reason") == {
        "save_recusado": 3.0, "host_cap": 1.0, "no_victim": 7.0}
    # serie ausente (pool anterior ao t2623) = nem "0 perdido": o chamador decide
    assert alerta.series_por_rotulo("pool_outra 1\n", alerta.KV_LOST_METRIC, "reason") == {}


def test_delta_janela_kv_por_motivo_e_reset():
    agora = 10_000.0
    base = [agora - 3000, 5.0, 1.0, 0.0]
    assert alerta.delta_janela_kv([], [5.0, 1.0, 0.0], agora=agora) == ([0.0, 0.0, 0.0], 0.0)
    deltas, cobertura = alerta.delta_janela_kv([base], [7.0, 1.0, 2.0], agora=agora)
    assert deltas == [2.0, 0.0, 2.0] and cobertura == pytest.approx(3000.0)
    # um motivo que DIMINUIU (restart) conta desde zero nele; a janela continua a mesma
    assert alerta.delta_janela_kv([base], [1.0, 0.0, 0.0], agora=agora) == (
        [1.0, 0.0, 0.0], 3000.0)
    # TODOS abaixo da base: processo novo, nada de janela para tras
    assert alerta.delta_janela_kv([base], [1.0, 0.0, -1.0], agora=agora) == (
        [1.0, 0.0, -1.0], 0.0)


def test_veredito_dispara_com_qualquer_kv_perdido_na_janela():
    agora = 10_000.0
    texto = _texto(save_recusado=1)
    v = alerta.avaliar(alerta.parse_metrics(texto),
                       kv_series=alerta.series_por_rotulo(texto, alerta.KV_LOST_METRIC, "reason"),
                       historico_kv=[[agora - 60, 0.0, 0.0, 0.0]], agora=agora)
    assert v["kv_lost"] == [1.0, 0.0, 0.0]
    assert v["kv_lost_delta"] == [1.0, 0.0, 0.0]
    assert v["kv_lost_alert"] is True

    # sem base (1a execucao) o sample e' a linha de base: nao alerta
    v0 = alerta.avaliar(alerta.parse_metrics(texto),
                        kv_series=alerta.series_por_rotulo(texto, alerta.KV_LOST_METRIC, "reason"),
                        agora=agora)
    assert v0["kv_lost_delta"] == [0.0, 0.0, 0.0] and v0["kv_lost_alert"] is False

    # serie ausente (pool antigo) = regra desligada, nunca "0 perdido"
    velho = alerta.avaliar({"pool_setup_switches_15m": 0})
    assert velho["kv_lost"] is None and velho["kv_lost_alert"] is False

    # um motivo que NAO e' do gatilho (no_victim) nao acorda o dono
    outro = _texto(no_victim=9)
    v2 = alerta.avaliar(alerta.parse_metrics(outro),
                        kv_series=alerta.series_por_rotulo(outro, alerta.KV_LOST_METRIC, "reason"),
                        historico_kv=[[agora - 60, 0.0, 0.0, 0.0]], agora=agora)
    assert v2["kv_lost_alert"] is False


def test_item_do_alerta_diz_quanto_de_cada_motivo():
    veredito = {"kv_lost_delta": [3.0, 1.0, 0.0], "kv_lost_max": 0.0}
    item = alerta.montar_item_kv_lost(veredito)
    assert item["schema"] == "fila-ingest/1"
    assert item["chave"] == alerta.KV_LOST_CHAVE
    assert item["motivo"] == alerta.KV_LOST_METRIC
    assert "save_recusado=3" in item["titulo"] and "host_cap=1" in item["titulo"]
    assert "park_failed=0" in item["titulo"]
    assert "pool_kv_lost_total" in item["contexto"]


def test_historico_de_kv_poda_e_guarda_a_base(tmp_path, monkeypatch):
    monkeypatch.setenv("POOL_COUNTERS_FILE", str(tmp_path / "counters.json"))
    agora = 100_000.0
    alerta.gravar_historico_kv([[agora - 7200, 0.0, 0.0, 0.0],
                                [agora - 60, 1.0, 2.0, 3.0]], tmp_path, agora=agora)
    lido = alerta.ler_historico_kv(tmp_path)
    assert lido[0][0] == pytest.approx(agora - 7200)      # base preservada pelo corte
    assert lido[-1][1:] == [1.0, 2.0, 3.0]
    assert json.loads((Path(tmp_path) / alerta.KV_LOST_HISTORICO).read_text())["schema"] == \
        "pp-alert-kv-lost/1"
    assert alerta.ler_historico_kv(tmp_path / "nao-existe") == []


def test_main_publica_o_item_e_respeita_o_cooldown_da_hora(tmp_path):
    """Ponta a ponta do script: 1a rodada e' base; a 2a, com perda nova, publica 1 item."""
    estado = tmp_path / "estado"
    dropbox = tmp_path / "dropbox"
    metrica = tmp_path / "metrics.txt"
    metrica.write_text(_texto(save_recusado=1), encoding="utf-8")

    def rodar() -> int:
        return alerta.main(["--metrics-file", str(metrica), "--estado", str(estado),
                            "--dropbox", str(dropbox), "--self-metrics",
                            str(estado / alerta.SELF_PROM)])

    assert rodar() == 0                                   # base, nada a alertar
    metrica.write_text(_texto(save_recusado=2), encoding="utf-8")
    assert rodar() == 10                                  # 1 KV perdido novo na hora
    itens = list(Path(dropbox).glob("fila-*kv_lost*.json"))
    assert len(itens) == 1
    assert json.loads(itens[0].read_text())["chave"] == alerta.KV_LOST_CHAVE
    # cooldown = janela: a rodada seguinte nao repete o mesmo quadro
    metrica.write_text(_texto(save_recusado=3), encoding="utf-8")
    assert rodar() == 0
    assert len(list(Path(dropbox).glob("fila-*kv_lost*.json"))) == 1
    # a auto-monitoracao do F-428 ja' conhece a regra nova
    assert "kv_lost" in alerta.SELF_REGRAS
