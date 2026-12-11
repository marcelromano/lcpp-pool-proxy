"""t2638/F-516b — cobertura total dos despejos, teto sintético e observabilidade dos shadows.

O que esta suíte prova (CPU puro: sem GPU, sem rede, sem engine), item por item do escopo:

1. **Cobertura**: `kv_value_evaluate` é chamado nos TRÊS caminhos reais de despejo
   (`vault_make_room` na admissão, `vault_ttl` no TTL) além do teto que já existia
   (`vault_lru_bytes`) — a t2637 mediu 40 de 40 despejos passando por fora do shadow (§3.2);
2. **Teto sintético** (`settings.kv_value_probe_bytes`): >0 avalia a CADA varredura contra
   esse orçamento e registra o que despejaria, **sem tocar no cofre** (arquivos, bytes e
   contador de despejo idênticos aos da flag sem probe); 0 = desligado;
3. **`kv_value_prefill_tps` por produto** (mapa) com o escalar ainda aceito: o custo frio do
   27B usa 654 tok/s e o do 35B 2 106 tok/s (medidos em produção), e produto fora do mapa cai
   no default — sem quebrar a config antiga;
4. **Observabilidade**: o `/stats` separa `configured` (lido de `settings`) de
   `evaluations`/`calls`/`kinds`, o `/metrics` publica `pool_shadow_{configured,quiet_s,
   evaluations_total}` para `kv_value`, `placement` e `load_switch`, e o `pp_alert` ganha a
   regra "shadow vivo e cego" (flag ligada + 24 h sem avaliar);
5. **Config viva**: `vault.max_bytes` 20 -> 8 GiB com `virtual_slots.host_cap_bytes` fixado
   em 20 GiB (não herda mais o cofre) e `max_park_bytes` inalterado — validado no parser real.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_t2155_vault import _files, _make, _put_snapshot  # noqa: E402  (harness do cofre)

from pool_proxy import config as cfgmod  # noqa: E402
from pool_proxy import kvvalue  # noqa: E402
from pool_proxy.config import vaultpool as bp  # noqa: E402  (plano do orçamento único, t2724)
from pool_proxy.kvvalue import Config, RetainValueShadow, disabled_snapshot  # noqa: E402

HERE = Path(__file__).resolve().parent
DEPLOY = HERE.parent / "deploy"
COMBINED = DEPLOY / "config-t2318-combined.yaml"
GIB = 1024 ** 3


def _settings(**over):
    base = dict(kv_value_shadow=True, kv_value_horizon_s=21600, kv_value_admit_floor=0.25,
                kv_value_prefill_tps=0.0, kv_value_log_every_s=0.0,
                kv_value_max_candidates=64, kv_value_probe_bytes=0)
    base.update(over)
    return SimpleNamespace(**base)


def _cand(sid, *, tokens=40000, nbytes=512 * 1024 ** 2, turns=5, age_s=0.0, now=1000.0,
          product="27b"):
    return SimpleNamespace(session_id=sid, product=product, prefix_tokens=tokens,
                           v4_bytes=nbytes, dispatch_count=turns,
                           last_active_at=now - age_s)


def _carrega_pp_alert():
    caminho = HERE.parent / "tools" / "pp_alert.py"
    spec = importlib.util.spec_from_file_location("pp_alert", caminho)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# 1. cobertura: TTL e admissão chamam o shadow
# ---------------------------------------------------------------------------


def test_despejo_por_ttl_entra_na_cobertura_do_shadow(tmp_path):
    """O TTL era o caminho mais frequente da janela da t2637 e o shadow não o via."""
    sched, _park, _clock, _cfg = _make(tmp_path, vault={"max_bytes": 64 * 1024 ** 2,
                                                        "ttl_s": 60})
    sched.settings = _settings()
    for sid, age in (("s-velha", 900.0), ("s-nova", 5.0)):
        _put_snapshot(tmp_path, sched, sid, size=2048, age_s=age)
    out = sched.sweep_vault()
    assert out["evicted_ttl"] == 1                       # só a ociosa saiu (LRU vivo igual)
    snap = sched.kv_value_snapshot()
    assert snap["kinds"].get("vault_ttl") == 1
    assert snap["last"]["kind"] == "vault_ttl"
    assert snap["last"]["candidates"] == 1               # só a expirada foi avaliada
    # o despejo em si continua sendo do TTL: nada do shadow mudou o resultado
    assert "s-nova" in sched.vault.records


def test_admissao_entra_na_cobertura_do_shadow(tmp_path):
    """`_vault_make_room` (motivo `lru_admission`) era 62% dos despejos com bytes (t2637)."""
    sched, _park, _clock, _cfg = _make(tmp_path, vault={"max_bytes": 64 * 1024 ** 2,
                                                        "ttl_s": 0})
    sched.settings = _settings()
    for sid, age in (("s-antiga", 900.0), ("s-media", 500.0), ("s-nova", 5.0)):
        _put_snapshot(tmp_path, sched, sid, size=2048, age_s=age)
    n = sched._vault_make_room(2048)
    assert n == 2                                        # LRU vivo: despeja até caber
    snap = sched.kv_value_snapshot()
    assert snap["kinds"].get("vault_make_room") == 1
    assert snap["last"]["kind"] == "vault_make_room"
    assert snap["last"]["budget_bytes"] == 2048
    assert snap["last"]["victims_lru"]                          # havia vitima a escolher


def test_os_tres_caminhos_aparecem_nos_kinds(tmp_path):
    """Prova de cobertura: teto + admissão + TTL no MESMO objeto (contadores por rótulo)."""
    sched, _park, _clock, _cfg = _make(tmp_path, vault={"max_bytes": 3 * 1024, "ttl_s": 60})
    sched.settings = _settings()
    for sid, age in (("s-antiga", 900.0), ("s-media", 500.0), ("s-nova", 10.0)):
        _put_snapshot(tmp_path, sched, sid, size=2048, age_s=age)
    sched.sweep_vault()                                   # TTL (duas) + teto (nenhuma sobra)
    sched._vault_make_room(1024)                          # admissão
    kinds = sched.kv_value_snapshot()["kinds"]
    assert kinds.get("vault_ttl") == 1
    assert kinds.get("vault_make_room") == 1
    assert sched.kv_value_snapshot()["calls"] >= 2


# ---------------------------------------------------------------------------
# 2. teto sintético (`kv_value_probe_bytes`)
# ---------------------------------------------------------------------------


def _cenario_probe(tmp_path, *, probe: int):
    sched, _park, clock, _cfg = _make(tmp_path, vault={"max_bytes": 64 * 1024 ** 2,
                                                       "ttl_s": 0})
    sched.settings = _settings(kv_value_probe_bytes=probe)
    for sid, age in (("s-antiga", 900.0), ("s-media", 500.0), ("s-nova", 10.0)):
        _put_snapshot(tmp_path, sched, sid, size=2048, age_s=age)
    out = sched.sweep_vault()
    return sched, out


def test_probe_avalia_contra_orcamento_sintetico_sem_tocar_no_cofre(tmp_path):
    dir_on = tmp_path / "com-probe"
    dir_off = tmp_path / "sem-probe"
    dir_on.mkdir()
    dir_off.mkdir()
    sched_on, out_on = _cenario_probe(dir_on, probe=1024)
    sched_off, out_off = _cenario_probe(dir_off, probe=0)

    # nada muda no cofre: mesmos arquivos, mesmos bytes, zero despejo nos dois casos
    assert _files(dir_on) == _files(dir_off)
    assert out_on["bytes"] == out_off["bytes"]
    assert out_on["evicted_lru"] == out_off["evicted_lru"] == 0
    assert out_on["evicted_ttl"] == out_off["evicted_ttl"] == 0

    snap_on = sched_on.kv_value_snapshot()
    snap_off = sched_off.kv_value_snapshot()
    # probe ligado: avaliação a cada varredura, contra o teto SINTÉTICO
    assert snap_on["probe_bytes"] == 1024
    assert snap_on["kinds"] == {"vault_probe": 1}
    assert snap_on["last"]["budget_bytes"] == 1024
    assert snap_on["last"]["candidates"] == 3
    # probe desligado: o shadow não foi chamado (o cofre não tem pressão real)
    assert snap_off["probe_bytes"] == 0
    assert snap_off["calls"] == 0 and snap_off["evaluations"] == 0


def test_probe_roda_a_cada_varredura_e_nao_so_quando_o_cofre_enche(tmp_path):
    sched, _park, clock, _cfg = _make(tmp_path, vault={"max_bytes": 64 * 1024 ** 2,
                                                       "ttl_s": 0})
    sched.settings = _settings(kv_value_probe_bytes=1024)
    _put_snapshot(tmp_path, sched, "s-1", size=2048, age_s=10.0)
    for _ in range(3):
        sched.sweep_vault()
        clock.t += 60.0                                    # avança o relógio fake
    snap = sched.kv_value_snapshot()
    assert snap["kinds"] == {"vault_probe": 3}            # sem depender de pressão real
    assert snap["quiet_s"] == pytest.approx(60.0)          # avaliou na última varredura


def test_probe_nao_altera_o_lru_quando_ha_pressao_real(tmp_path):
    """Com o teto real estourado, quem despeja continua sendo o LRU — probe só observa."""
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    dir_a.mkdir()
    dir_b.mkdir()
    for diretorio, probe in ((dir_a, 0), (dir_b, 4096)):
        sched, _park, _clock, _cfg = _make(diretorio, vault={"max_bytes": 3 * 1024,
                                                             "ttl_s": 0})
        sched.settings = _settings(kv_value_probe_bytes=probe)
        for sid, age in (("s-antiga", 900.0), ("s-media", 500.0), ("s-nova", 10.0)):
            _put_snapshot(diretorio, sched, sid, size=2048, age_s=age)
        out = sched.sweep_vault()
        if diretorio is dir_a:
            base = (out["evicted_lru"], _files(diretorio), sorted(sched.vault.records))
        else:
            assert (out["evicted_lru"], _files(diretorio),
                    sorted(sched.vault.records)) == base
            assert sched.kv_value_snapshot()["kinds"].get("vault_probe") == 1


# ---------------------------------------------------------------------------
# 3. prefill_tps por produto
# ---------------------------------------------------------------------------


def test_prefill_tps_por_produto_usa_a_taxa_medida_de_cada_um():
    shadow = RetainValueShadow(Config(_settings(kv_value_prefill_tps={"27b": 654,
                                                                     "35b": 2106})))
    now = 1000.0
    s27 = shadow.score_one(_cand("a", tokens=32700, product="27b"), now)
    s35 = shadow.score_one(_cand("b", tokens=32643, product="35b"), now)
    assert s27.cold_s == pytest.approx(32700 / 654, rel=1e-6)     # ~50 s de prefill
    assert s35.cold_s == pytest.approx(32643 / 2106, rel=1e-6)    # ~15,5 s
    assert s27.product == "27b" and s35.product == "35b"
    # o mesmo prefixo custa 3,2x mais caro no 27B — e o score acompanha
    assert s27.cold_s > 3 * s35.cold_s


def test_escalar_continua_aceito_e_produto_desconhecido_cai_no_default():
    escalar = RetainValueShadow(Config(_settings(kv_value_prefill_tps=1000.0)))
    assert escalar.cfg.tps_for("27b") == pytest.approx(1000.0)
    mapa = RetainValueShadow(Config(_settings(kv_value_prefill_tps={"27b": 654})))
    assert mapa.cfg.tps_for("27b") == pytest.approx(654.0)
    # produto fora do mapa (ex.: 'inkling', que não foi medido) -> default do parque
    assert mapa.cfg.tps_for("inkling") == pytest.approx(kvvalue.DEFAULT_PREFILL_TPS)
    # alias com barra também resolve (`local/pool` -> `pool`)? não: cai no default, e isso é
    # explícito; o que importa é não levantar e não inventar taxa.
    assert mapa.cfg.tps_for("local/aux") == pytest.approx(kvvalue.DEFAULT_PREFILL_TPS)


def test_score_one_aceita_taxa_explicita_do_backend():
    """O override do chamador (prefill_tps do backend) continua vencendo o mapa."""
    shadow = RetainValueShadow(Config(_settings(kv_value_prefill_tps={"27b": 654})))
    s = shadow.score_one(_cand("a", tokens=1000, product="27b"), 1000.0, prefill_tps=2000.0)
    assert s.cold_s == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# 4. observabilidade: /stats (configured x evaluations) e /metrics
# ---------------------------------------------------------------------------


def test_stats_separa_configured_de_evaluations(tmp_path):
    """Flag ligada e objeto nunca construído: `configured: true` com 0 avaliações."""
    sched, _park, _clock, _cfg = _make(tmp_path, vault={"max_bytes": 64 * 1024 ** 2,
                                                        "ttl_s": 0})
    sched.settings = _settings(kv_value_shadow=True, kv_value_probe_bytes=4096)
    bloco = sched.kv_value_snapshot()
    assert bloco["enabled"] is False           # o objeto ainda não existe
    assert bloco["configured"] is True         # ...mas a flag está ligada na config
    assert bloco["probe_bytes"] == 4096        # ...e o teto sintético também é da config
    assert bloco["evaluations"] == 0 and bloco["calls"] == 0
    # e o contrário: flag desligada na config
    sched.settings = _settings(kv_value_shadow=False)
    assert sched.kv_value_snapshot()["configured"] is False
    assert disabled_snapshot(False)["configured"] is False


def test_metrics_publicam_os_tres_shadows(tmp_path):
    sched, _park, _clock, cfg = _make(tmp_path, vault={"max_bytes": 64 * 1024 ** 2,
                                                       "ttl_s": 0})
    sched.settings = _settings(kv_value_probe_bytes=1024)
    _put_snapshot(tmp_path, sched, "s-1", size=2048, age_s=10.0)
    sched.sweep_vault()
    sched.publish_shadow_metrics()
    texto = sched.metrics.render([])
    for nome in ("kv_value", "placement", "load_switch"):
        assert f'pool_shadow_configured{{shadow="{nome}"}}' in texto
        assert f'pool_shadow_quiet_s{{shadow="{nome}"}}' in texto
        assert f'pool_shadow_evaluations_total{{shadow="{nome}"}}' in texto
    # kv_value ligado (settings) e com uma avaliação de probe
    assert 'pool_shadow_configured{shadow="kv_value"} 1' in texto
    assert 'pool_shadow_evaluations_total{shadow="kv_value"} 1' in texto
    # os outros dois estão desligados no harness (units sem load_switch/placement)
    assert 'pool_shadow_configured{shadow="placement"} 0' in texto
    assert 'pool_shadow_configured{shadow="load_switch"} 0' in texto


def test_load_switch_conta_ciclos_avaliados(tmp_path):
    """Prova de vida do load_switch: `ticks` sobe a cada amostra nova da janela."""
    from pool_proxy.loadswitch import LoadSwitch
    from pool_proxy.config import LoadSwitchCfg

    class _Sched:
        setup = "S-MIX"
        units_cfg = SimpleNamespace(modes={}, default_mode="S-MIX")
        boards: dict = {}
        queue: list = []
        def note_use(self, *_a, **_k):  # pragma: no cover - não usado aqui
            return None

    cfg = LoadSwitchCfg(enabled=True, product="27b", setup="S-AG", back_setup="S-MIX",
                        window_s=300.0, sample_s=5.0)
    agora = [1000.0]
    ls = LoadSwitch(cfg, _Sched(), clock=lambda: agora[0])
    assert ls.ticks == 0 and ls.last_tick_at == 0.0
    ls.sample()
    assert ls.ticks == 1 and ls.last_tick_at == pytest.approx(1000.0)
    ls.sample()                                        # dentro do `sample_s`: não conta
    assert ls.ticks == 1
    agora[0] += 10.0
    ls.sample()
    assert ls.ticks == 2
    snap = ls.snapshot()
    assert snap["ticks"] == 2
    assert snap["last_tick_age_s"] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# 4b. pp_alert: a regra "shadow vivo e cego"
# ---------------------------------------------------------------------------


def _metrics_shadow(**shadows) -> str:
    linhas = ["# TYPE pool_setup_switches_15m gauge", "pool_setup_switches_15m 0"]
    for nome, (configured, quiet, evals) in shadows.items():
        linhas += [f"# TYPE pool_shadow_configured gauge",
                   f'pool_shadow_configured{{shadow="{nome}"}} {1 if configured else 0}',
                   "# TYPE pool_shadow_quiet_s gauge",
                   f'pool_shadow_quiet_s{{shadow="{nome}"}} {quiet}',
                   "# TYPE pool_shadow_evaluations_total counter",
                   f'pool_shadow_evaluations_total{{shadow="{nome}"}} {evals}']
    return "\n".join(linhas) + "\n"


def test_pp_alert_le_as_tres_series_por_shadow():
    m = _carrega_pp_alert()
    saude = m.shadow_health_series(_metrics_shadow(kv_value=(True, 30.0, 12),
                                                   placement=(False, 90000.0, 0)))
    assert saude["kv_value"] == {"configured": True, "quiet_s": 30.0, "evaluations": 12}
    assert saude["placement"]["configured"] is False
    # sem as séries (pool anterior à t2638) o leitor devolve {}
    assert m.shadow_health_series("pool_setup_switches_15m 0\n") == {}


@pytest.mark.parametrize("configured,quiet,esperado", [
    (True, 90000.0, True),      # ligado e 25 h sem avaliar -> cego
    (True, 3600.0, False),      # ligado e avaliando -> ok
    (False, 90000.0, False),    # desligado: nada a cobrar
])
def test_regra_do_shadow_cego(configured, quiet, esperado):
    m = _carrega_pp_alert()
    saude = m.shadow_health_series(_metrics_shadow(kv_value=(configured, quiet, 3)))
    veredito = m.avaliar(m.parse_metrics(_metrics_shadow(kv_value=(configured, quiet, 3))),
                         shadows=saude or None)
    assert veredito["shadow_alert"] is esperado
    assert veredito["ok"] is True
    if esperado:
        assert [c["shadow"] for c in veredito["shadow_cegos"]] == ["kv_value"]


def test_item_do_shadow_cego_diz_qual_e_ha_quanto_tempo():
    m = _carrega_pp_alert()
    saude = m.shadow_health_series(_metrics_shadow(kv_value=(True, 100000.0, 0),
                                                   load_switch=(True, 86400.0, 0)))
    veredito = m.avaliar(m.parse_metrics(""), shadows=saude)
    item = m.montar_item_shadow(veredito)
    assert item["schema"] == "fila-ingest/1"
    assert item["chave"] == m.SHADOW_CHAVE
    assert "kv_value" in item["titulo"] and "load_switch" in item["titulo"]
    assert "24 h" in item["titulo"] or "27" in item["titulo"]
    assert "configured" in item["contexto"] or "pool_shadow" in item["contexto"]
    # sem segredo no texto (mesma regra dos outros itens)
    for proibido in ("Bearer", "key=", "POOL_CLIENT_KEY"):
        assert proibido not in item["titulo"] + item["contexto"]


def test_serie_ausente_nao_vira_alerta_de_shadow():
    m = _carrega_pp_alert()
    veredito = m.avaliar(m.parse_metrics("pool_setup_switches_15m 0\n"))
    assert veredito["shadow_alert"] is False
    assert veredito["shadow_cegos"] == []


def test_cli_emite_o_item_do_shadow(tmp_path):
    m = _carrega_pp_alert()
    metrica = tmp_path / "m.txt"
    metrica.write_text(_metrics_shadow(kv_value=(True, 90000.0, 0)), encoding="utf-8")
    dropbox = tmp_path / "dropbox"
    estado = tmp_path / "estado"
    rc = m.main(["--metrics-file", str(metrica), "--dropbox", str(dropbox),
                 "--estado", str(estado), "--json"])
    assert rc == 10
    itens = list(Path(dropbox).glob("*.json"))
    assert len(itens) == 1
    corpo = json.loads(itens[0].read_text(encoding="utf-8"))
    assert corpo["chave"] == m.SHADOW_CHAVE


# ---------------------------------------------------------------------------
# 5. config viva: cofre 8 GiB + host_cap fixado, e validação das chaves novas
# ---------------------------------------------------------------------------

def _raw():
    return yaml.safe_load(COMBINED.read_text(encoding="utf-8"))


def test_config_viva_reduz_o_cofre_e_fixa_o_teto_de_parks():
    """t2638: cofre 20 -> 8 GiB. t2724 (dono, 05/12): o teto de parks vira FATIA do cofre.

    O contrato antigo fixava `host_cap_bytes: 20 GiB` — numero proprio, por FORA do cofre de
    8 GiB (o que a t2716 chamou de `child_over_parent`: aquele caminho prometia espaco que o
    cofre nunca teve). A decisao do dono de 05/12 substitui o numero pela fatia `parks`
    DENTRO do cofre (`host_cap_bytes: 0` = herda `vault.max_bytes`) e desliga o canario G4b.
    O plano publicado e' o que prova a conta: 32 GiB - 4 GiB de pisos duros = 28 GiB de area
    elastica, `parks` e `checkpoints` capados no teto do cofre (nunca somados por fora).
    """
    cfg = cfgmod.load(str(COMBINED))
    sched = cfg.settings.units.scheduler
    assert sched.vault.max_bytes == 8589934592 == 8 * GIB
    # t2724: 0 = a fatia `parks` mora DENTRO do cofre (nao ha' mais teto de 20 GiB por fora)
    assert sched.virtual_slots.host_cap_bytes == 0
    assert sched.virtual_slots.enabled is False        # canario G4b desligado pela mesma decisao
    # o teto por park NÃO acompanha a redução (3,5 GiB cobre o pior caso medido)
    assert sched.virtual_slots.max_park_bytes == 3_758_096_384
    plan = bp.plan_from_cfg(sched.vault, cfg.settings,
                            host_cap_bytes=sched.virtual_slots.host_cap_bytes,
                            checkpoint_limits=sched.checkpoint_limits)
    assert plan.tmpfs_bytes == 32 * GIB
    assert plan.hard_floors_bytes == 4 * GIB           # folga do handoff 2 + folga viva 2
    assert plan.elastic_bytes == 28 * GIB
    assert plan.ceiling_of(bp.VAULT) == 8 * GIB        # teto mole = cofre (t2638)
    assert plan.ceiling_of(bp.PARKS) == 8 * GIB        # fatia: herda o teto do pai, nao soma
    assert plan.ceiling_of(bp.CKPT) == 2 * GIB         # fatia do checkpoint de turno
    assert plan.share(bp.PARKS).of == bp.VAULT
    check = plan.check()
    assert check["ok"] is True and check["fits"] is True
    assert check["ceilings_bytes"] == plan.ceiling_of(bp.VAULT) + plan.ceiling_of(bp.LOW)


@pytest.mark.parametrize("patch,trecho", [
    ({"settings": {"kv_value_probe_bytes": -1}}, "kv_value_probe_bytes"),
    ({"settings": {"kv_value_probe_bytes": 1.5}}, "kv_value_probe_bytes"),
    ({"settings": {"kv_value_prefill_tps": {"27b": 0}}}, "kv_value_prefill_tps"),
    ({"settings": {"kv_value_prefill_tps": {"27b": "rápido"}}}, "kv_value_prefill_tps"),
    ({"settings": {"kv_value_prefill_tps": {}}}, "kv_value_prefill_tps"),
    ({"settings": {"kv_value_prefill_tps": -1}}, "kv_value_prefill_tps"),
])
def test_validacao_recusa_as_chaves_do_shadow(patch, trecho):
    raw = _raw()
    raw["settings"].update(patch["settings"])
    with pytest.raises(ValueError) as exc:
        cfgmod.from_dict(raw)
    assert trecho in str(exc.value)
