"""t2318 — a config COMBINADA do deploy: viva + S-INK (t2317) + G4b (t2314) + failover
sob demanda (adendo do dono, 26/11).

Três tarefas mexeram na MESMA config viva em 26/11 e o deploy é UM arquivo só. Este teste é
o contrato do arquivo: ele falha se o candidato mudar **qualquer** folha fora da lista
declarada — e a lista é a união exata de

* as 58 folhas da t2317 (`config-t2317-inkling.yaml`: produto `inkling`, setup `S-INK`,
  placa `rtx3090-inkling`, unit `nvidia-ik-inkling`, 2o perfil do `on_demand`, regra
  `gpu_window_products.inkling: {enabled: false}`);
* as 8 folhas do bloco `virtual_slots` do canário G4b da t2314;
* as 2 chaves novas do scheduler do failover sob demanda
  (`gpu_window_demand_hold_s`, `gpu_window_idle_return_s`).

Zero folhas existentes mudam de valor. Nenhuma engine, pool ou LiteLLM é tocada: o
coordenador faz o deploy.
"""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from pool_proxy import config as cfgmod

ROOT = Path(__file__).resolve().parents[3]
DEPLOY = ROOT / "containers" / "pool-proxy" / "deploy"
LIVE = DEPLOY / "config-t2275-gpu-window.yaml"
T2317 = DEPLOY / "config-t2317-inkling.yaml"
CANARY_G4B = DEPLOY / "config-canario-g4b-35b.yaml"
COMBINED = DEPLOY / "config-t2318-combined.yaml"

#: t2423/F-095 — folhas do alias `inkling-2-mini-doc` (documento longo, draft n_max=1).
#: Declaradas a parte porque tem contrato proprio em `test_t2423_doc_alias.py`.
ADDED_T2423 = [
    "backends.rtx3090-inkling.model_aliases.inkling-2-mini-doc",
    "backends.rtx3090-inkling.models.1",
    "models.5",
    "settings.model_body_defaults.inkling-2-mini-doc.speculative.n_max",
    "settings.units.products.inkling.models.1",
]

#: t2471/F-184 — orçamento de espera do STT por motivo (D-01) e política do sidecar quente
#: (D-02). Três folhas novas no bloco `settings.stt.on_demand`; nada mais na config muda.
ADDED_T2471 = [
    "settings.stt.on_demand.idle_policy",
    "settings.stt.on_demand.wait_busy_s",
    "settings.stt.on_demand.wait_s",
]

#: Folhas que a combinada ACRESCENTA (qualquer outra é extra e reprova).
ADDED = [
    "backends.rtx3090-inkling.ctx_max",
    "backends.rtx3090-inkling.decode_tps",
    "backends.rtx3090-inkling.engine_id",
    "backends.rtx3090-inkling.engine_owner",
    "backends.rtx3090-inkling.handoff_gguf_path",
    "backends.rtx3090-inkling.handoff_model_path",
    "backends.rtx3090-inkling.handoff_preset.cache-type-k",
    "backends.rtx3090-inkling.handoff_preset.cache-type-v",
    "backends.rtx3090-inkling.handoff_preset.kv-unified",
    "backends.rtx3090-inkling.key_env",
    "backends.rtx3090-inkling.model_aliases.inkling-2-mini",
    "backends.rtx3090-inkling.models.0",
    "backends.rtx3090-inkling.name",
    "backends.rtx3090-inkling.np",
    "backends.rtx3090-inkling.prefill_tps",
    "backends.rtx3090-inkling.slotops_ledger_dir",
    "backends.rtx3090-inkling.url",
    "backends.rtx3090-inkling.vision",
    "models.4",
    "settings.units.actuator.engines.rtx3090-inkling.host",
    "settings.units.actuator.engines.rtx3090-inkling.unit",
    "settings.units.handoff.state_versions_aceitos.0",
    "settings.units.handoff.state_versions_aceitos.1",
    "settings.units.modes.S-INK.block",
    "settings.units.modes.S-INK.description",
    "settings.units.modes.S-INK.placements.27b.backend",
    "settings.units.modes.S-INK.placements.27b.ctx",
    "settings.units.modes.S-INK.placements.27b.model",
    "settings.units.modes.S-INK.placements.27b.product",
    "settings.units.modes.S-INK.placements.27b.units.0",
    "settings.units.modes.S-INK.placements.inkling.backend",
    "settings.units.modes.S-INK.placements.inkling.ctx",
    "settings.units.modes.S-INK.placements.inkling.model",
    "settings.units.modes.S-INK.placements.inkling.product",
    "settings.units.modes.S-INK.placements.inkling.units.0",
    "settings.units.on_demand.profiles.flashnext.back_setup",
    "settings.units.on_demand.profiles.flashnext.defer_max_s",
    "settings.units.on_demand.profiles.flashnext.dwell_s",
    "settings.units.on_demand.profiles.flashnext.idle_s",
    "settings.units.on_demand.profiles.flashnext.min_dwell_s",
    "settings.units.on_demand.profiles.flashnext.product",
    "settings.units.on_demand.profiles.flashnext.setup",
    "settings.units.on_demand.profiles.flashnext.wait_s",
    "settings.units.on_demand.profiles.inkling.back_setup",
    "settings.units.on_demand.profiles.inkling.defer_max_s",
    "settings.units.on_demand.profiles.inkling.demand_ttl_s",
    "settings.units.on_demand.profiles.inkling.dwell_s",
    "settings.units.on_demand.profiles.inkling.hold",
    "settings.units.on_demand.profiles.inkling.idle_s",
    "settings.units.on_demand.profiles.inkling.min_dwell_s",
    "settings.units.on_demand.profiles.inkling.product",
    "settings.units.on_demand.profiles.inkling.retry_after_s",
    "settings.units.on_demand.profiles.inkling.setup",
    "settings.units.on_demand.profiles.inkling.wait_s",
    "settings.units.products.inkling.ctx_min",
    "settings.units.products.inkling.models.0",
    "settings.units.products.inkling.prefer.0",
    "settings.units.scheduler.gpu_log_paths.rtx3090-inkling",
    "settings.units.scheduler.gpu_window_demand_hold_s",
    "settings.units.scheduler.gpu_window_idle_return_s",
    "settings.units.scheduler.gpu_window_products.inkling.enabled",
    "settings.units.scheduler.health_bridges.http://rtx3090-host:8011/health.engines.rtx3090-inkling",
    "settings.units.scheduler.virtual_slots.backends.0",
    "settings.units.scheduler.virtual_slots.enabled",
    "settings.units.scheduler.virtual_slots.host_cap_bytes",
    "settings.units.scheduler.virtual_slots.max_park_bytes",
    "settings.units.scheduler.virtual_slots.products.0",
    "settings.units.scheduler.virtual_slots.profile",
    "settings.units.scheduler.virtual_slots.restore_mbps",
    "settings.units.scheduler.virtual_slots.save_mbps",
] + ADDED_T2423 + [
    "settings.stt.cpu_url", "settings.stt.ffmpeg_path", "settings.stt.on_demand.enabled",
    "settings.stt.on_demand.url", "settings.stt.on_demand.host",
] + ADDED_T2471

#: Folhas que a combinada REMOVE (o bloco escalar do `on_demand` virou lista de perfis).
REMOVED = [
    "settings.units.on_demand.back_setup",
    "settings.units.on_demand.defer_max_s",
    "settings.units.on_demand.dwell_s",
    "settings.units.on_demand.idle_s",
    "settings.units.on_demand.min_dwell_s",
    "settings.units.on_demand.product",
    "settings.units.on_demand.setup",
    "settings.units.on_demand.wait_s",
]


def _flat(obj, path=()) -> dict[tuple[str, ...], object]:
    """YAML -> {(caminho...): valor}. Listas de mapas são indexadas pela chave estável."""
    out: dict[tuple[str, ...], object] = {}
    if isinstance(obj, dict):
        for key, val in obj.items():
            out.update(_flat(val, path + (str(key),)))
    elif isinstance(obj, list):
        for pos, item in enumerate(obj):
            key = None
            if isinstance(item, dict):
                for cand in ("name", "product", "backend", "model_name", "url", "unit"):
                    if isinstance(item.get(cand), str):
                        key = item[cand]
                        break
            out.update(_flat(item, path + (key or str(pos),)))
    else:
        out[path] = obj
    return out


def _load(path: Path) -> dict:
    return _flat(yaml.safe_load(path.read_text(encoding="utf-8")))


def _diff(a: dict, b: dict) -> tuple[list[str], list[str], list[str]]:
    added = sorted(".".join(k) for k in b if k not in a)
    removed = sorted(".".join(k) for k in a if k not in b)
    changed = sorted(".".join(k) for k in a if k in b and a[k] != b[k])
    return added, removed, changed


def test_combinada_e_a_viva_mais_as_tres_entregas_e_mais_nada():
    live, cand = _load(LIVE), _load(COMBINED)
    added, removed, changed = _diff(live, cand)
    assert added == sorted(ADDED), ("chaves acrescentadas fora do contrato",
                            sorted(set(added) - set(ADDED)), sorted(set(ADDED) - set(added)))
    assert removed == REMOVED, ("chaves removidas fora do contrato",
                               sorted(set(removed) - set(REMOVED)))
    assert changed == []


def test_combinada_contem_exatamente_o_diff_da_t2317_mais_o_que_falta():
    """A união é verificável contra os dois candidatos já entregues (t2317 e t2314)."""
    live, t2317, canary = _load(LIVE), _load(T2317), _load(CANARY_G4B)
    a17, _, changed17 = _diff(live, t2317)
    a14, _, changed14 = _diff(live, canary)
    assert changed17 == [] and changed14 == []
    added, _, _ = _diff(live, _load(COMBINED))
    esperado = set(a17) | set(a14) | set(ADDED_T2423) | set(ADDED_T2471) | {
        "settings.stt.cpu_url", "settings.stt.ffmpeg_path", "settings.stt.on_demand.enabled",
        "settings.stt.on_demand.url", "settings.stt.on_demand.host",
        "settings.units.scheduler.gpu_window_demand_hold_s",
        "settings.units.scheduler.gpu_window_idle_return_s",
        "settings.units.handoff.state_versions_aceitos.0",  # t2415/F-082
        "settings.units.handoff.state_versions_aceitos.1",
    }
    assert set(added) == esperado
    # e o valor de CADA folha acrescentada por t2317/t2314 é idêntico ao original
    # (comparação por caminho, não por texto: a URL da ponte TEM pontos no nome)
    combined = _load(COMBINED)
    for fonte, other in (("t2317", t2317), ("t2314", canary)):
        for path, value in other.items():
            if path in live:
                continue                       # folha herdada da viva: já coberta acima
            assert combined.get(path) == value, (fonte, ".".join(path))


def test_combinada_carrega_com_o_parser_real_e_a_validacao_aceita():
    cfg = cfgmod.load(str(COMBINED))
    sched = cfg.settings.units.scheduler
    assert sched.gpu_window_demand_hold_s == 90.0
    assert sched.gpu_window_idle_return_s == 300.0
    assert sched.virtual_slots.enabled is True
    assert sched.virtual_slots.backends == ["amd-block-35b"]
    assert sched.virtual_slots.products == ["35b"]
    assert sched.gpu_window_products["35b"]["allow_displace"] is True
    assert sched.gpu_window_products["inkling"]["enabled"] is False
    assert sched.gpu_window_restore_s == 30
    modes = cfg.settings.units.modes
    assert {"S-MIX", "S-35N", "S-FN", "S-INK"} <= set(modes)
    profiles = {p.product: p for p in cfg.settings.units.on_demand.profiles}
    assert profiles["flashnext"].hold is True          # caminho da t2198, inalterado
    assert profiles["inkling"].hold is False           # 503 + Retry-After, troca em 2o plano


@pytest.mark.parametrize("patch, trecho", [
    ({"gpu_window_demand_hold_s": -1},
     "gpu_window_demand_hold_s"),
    ({"gpu_window_demand_hold_s": 601},
     "gpu_window_demand_hold_s"),
    ({"gpu_window_idle_return_s": -1},
     "gpu_window_idle_return_s"),
])
def test_validacao_recusa_os_tempos_do_failover_sob_demanda(patch, trecho):
    """A config não pode prometer uma espera que o cliente/timeout do LiteLLM não pagam."""
    from pool_proxy.config import validate
    raw = yaml.safe_load(COMBINED.read_text(encoding="utf-8"))
    raw["settings"]["units"]["scheduler"].update(patch)
    cfg = cfgmod.parse(raw) if hasattr(cfgmod, "parse") else None
    if cfg is None:                                     # parser só por arquivo
        import tempfile
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False,
                                         encoding="utf-8") as fh:
            yaml.safe_dump(raw, fh)
            name = fh.name
        with pytest.raises(ValueError, match=trecho):
            cfgmod.load(name)
    else:
        with pytest.raises(ValueError, match=trecho):
            validate.validate(cfg)


def test_hold_do_failover_cabe_no_timeout_do_cliente():
    """`demand_hold_s` < `interactive_timeout_s` < `request_timeout` do LiteLLM (1200 s)."""
    cfg = cfgmod.load(str(COMBINED))
    sched = cfg.settings.units.scheduler
    assert sched.gpu_window_demand_hold_s < sched.interactive_timeout_s
    assert sched.interactive_timeout_s < 1200
