"""t2317 — Inkling-2-Mini como produto SOB DEMANDA do pool (setup `S-INK`).

O que este modulo prova (tudo em CPU: sem GPU, sem ssh, sem deploy):

1. **config**: o candidato `deploy/config-t2317-inkling.yaml` carrega e a diferenca
   semantica em relacao a config VIVA (`config-t2275-gpu-window.yaml`) e' EXATAMENTE a
   lista declarada no teste — 58 folhas acrescentadas (produto `inkling`, setup `S-INK`,
   placa `rtx3090-inkling`, unit `nvidia-ik-inkling`, 2o perfil do `on_demand`, regra
   `gpu_window_products.inkling: {enabled: false}`) e 8 removidas (as chaves escalares do
   `on_demand`, que viraram o 1o perfil, valor por valor). Zero chaves alteradas: e' um
   diff minimo, e o teste falha se alguem mexer em qualquer outra coisa.
2. **contrato do produto**: `ctx_min` do produto == `ctx_max` do backend == 131 072 (o ctx
   POR SLOT da engine `-c 262144 -np 2 --no-kv-unified`), `np 2`, `vision: false`,
   `engine_id` == `--slot-operation-engine-id` da env, e a ponte do rtx3090-host publicando a
   unit nova (sem isso o board nasceria ABSENT).
3. **politica `hold`**: o perfil do `inkling` NAO segura o cliente na fila — pedido do
   produto com o S-MIX no ar leva 503 + `Retry-After: 300` e a troca e' pedida em segundo
   plano; o produto do setup de volta (`35b`) continua ESPERANDO (`wait_s`), que e' o
   caminho da volta por demanda da t2198.
4. **ciclo completo** com o `GlobalScheduler` real: 27B em voo na 3090 -> demanda do
   Inkling -> troca S-MIX -> S-INK (o 27B migra quente para a RX, o 35B para) -> volta ao
   S-MIX por ociosidade (o 35B volta do cofre).
5. **fora do failover de janela**: com uma janela gpu-run ativa na RX o pool NAO troca para
   o S-INK (`_window_blocks`) e `GpuWindows.plan("inkling")` e' None (regra desligada) —
   quem manda na 3090 durante a janela e' o failover do 27B/35B.
6. **arquivos da engine** (unit/env/variante 512k/wrapper/allowlist): o preset e' o medido
   na t2310, os modelos sao os `*.published.gguf` e o binario e' o de /opt versionado.
"""
from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
import yaml

from pool_proxy import config as cfgmod
from pool_proxy.scheduler import BoardHealthSample, GlobalScheduler, ThermalState
from pool_proxy.units import EndpointFacts

from test_t2160_setups import (FakeClock, FakeProbe, GGUF_27B, GGUF_35B_IQ3, Health, Park,
                               V4)
from test_t2198_on_demand import pump

ROOT = Path(__file__).resolve().parents[3]
DEPLOY = ROOT / "containers" / "pool-proxy" / "deploy"
LIVE = DEPLOY / "config-t2275-gpu-window.yaml"
CAND = DEPLOY / "config-t2317-inkling.yaml"
SCRIPTS = ROOT / "scripts"

GGUF_INK = ("/models/inkling-2-mini-gsq-rco/"
            "Inkling-2-Mini-GSQ-RCO-IQ4_XS.published.gguf")


def _od(**over) -> dict:
    base = {
        "enabled": True,
        "profiles": [
            {"product": "flashnext", "setup": "S-FN", "back_setup": "S-MIX",
             "wait_s": 900, "idle_s": 600, "defer_max_s": 120, "min_dwell_s": 60},
            {"product": "inkling", "setup": "S-INK", "back_setup": "S-MIX",
             "hold": False, "retry_after_s": 300, "demand_ttl_s": 900, "wait_s": 900,
             "idle_s": 900, "defer_max_s": 120, "min_dwell_s": 60},
        ],
    }
    base.update(over)
    return base


# ---------------------------------------------------------------------------
# 1. diff minimo da config viva
# ---------------------------------------------------------------------------

#: Folhas que o candidato ACRESCENTA (o contrato do diff — qualquer outra coisa e' extra).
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
    "settings.units.scheduler.gpu_window_products.inkling.enabled",
    "settings.units.scheduler.health_bridges.http://rtx3090-host:8011/health.engines.rtx3090-inkling",
]

#: Folhas que o candidato REMOVE (o bloco escalar do `on_demand`, virou perfil).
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
    """YAML -> {(caminho...): valor}. Listas de mapas sao indexadas pela chave estavel."""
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


def _diff(a: dict, b: dict) -> tuple[list[str], list[str], list[str]]:
    added = sorted(".".join(k) for k in b if k not in a)
    removed = sorted(".".join(k) for k in a if k not in b)
    changed = sorted(".".join(k) for k in a if k in b and a[k] != b[k])
    return added, removed, changed


def test_diff_minimo_da_config_viva():
    live = _flat(yaml.safe_load(LIVE.read_text(encoding="utf-8")))
    cand = _flat(yaml.safe_load(CAND.read_text(encoding="utf-8")))
    added, removed, changed = _diff(live, cand)
    assert added == ADDED, ("chaves acrescentadas fora do contrato",
                            sorted(set(added) - set(ADDED)), sorted(set(ADDED) - set(added)))
    assert removed == REMOVED, ("chaves removidas fora do contrato",
                               sorted(set(removed) - set(REMOVED)))
    # NENHUMA chave existente muda de valor: o diff e' so' aditivo (mais a promocao do
    # bloco escalar do `on_demand` a lista de perfis).
    assert changed == []
    # e o valor de cada chave removida esta' no 1o perfil, identico (promocao, nao mudanca)
    for key in REMOVED:
        leaf = key.rsplit(".", 1)[-1]
        assert cand[("settings", "units", "on_demand", "profiles", "flashnext", leaf)] \
            == live[tuple(key.split("."))]


def test_config_carrega_com_dois_perfis():
    cfg = cfgmod.load(str(CAND))
    od = cfg.settings.units.on_demand
    assert od.enabled is True
    assert [(p.product, p.setup, p.back_setup, p.hold) for p in od.profiles] == [
        ("flashnext", "S-FN", "S-MIX", True),
        ("inkling", "S-INK", "S-MIX", False),
    ]
    assert od.profiles[1].retry_after_s == 300
    assert od.profiles[1].idle_s == 900
    # a leitura escalar antiga continua devolvendo o perfil unico (o da viva, que tem 1)
    viva = cfgmod.load(str(LIVE))
    assert viva.settings.units.on_demand.product == "flashnext"
    assert viva.settings.units.on_demand.hold is True


def test_contrato_do_produto_inkling():
    cfg = cfgmod.load(str(CAND))
    units = cfg.settings.units
    backends = {b.name: b for b in cfg.backends}
    ink = backends["rtx3090-inkling"]
    prod = units.products["inkling"]
    # ctx POR SLOT: `-c 262144 -np 2 --no-kv-unified` = 131072/slot (t2310 §6)
    assert prod.ctx_min == 131072
    assert ink.ctx_max == 131072
    assert ink.np == 2
    # o preset NAO promete visao (mmproj existe, mas nao foi medido)
    assert ink.vision is False
    assert ink.engine_id == "rtx3090-inkling"
    assert ink.models == ["inkling-2-mini"]
    assert prod.models == ["inkling-2-mini"]
    # placement do S-INK: ctx == piso do produto e a placa e' a 3090
    placement = next(p for m in units.modes.values() for p in m.placements
                     if p.product == "inkling")
    assert (placement.backend, placement.ctx, placement.units) == (
        "rtx3090-inkling", 131072, ["u-3090"])
    # contrato v4 proprio (cofre de snapshots): caminho == o do modelo e preset == o medido
    assert ink.handoff_model_path.endswith("IQ4_XS.published.gguf")
    assert ink.handoff_gguf_path == ink.handoff_model_path
    assert ink.handoff_preset == {"cache-type-k": "q8_0", "cache-type-v": "q8_0",
                                  "kv-unified": "false"}
    # o 27B acompanha o S-INK na RX (mesma estrutura do S-35N)
    s_ink = units.modes["S-INK"]
    assert s_ink.block is True
    assert {p.product for p in s_ink.placements} == {"inkling", "27b"}
    # num de 131072 nao admite 262144 de prompt: o board recusa (o pool nao anuncia o que a
    # engine nao entrega)
    assert ink.ctx_max < units.products["35b"].ctx_min


def test_inkling_fora_do_failover_de_janela():
    cfg = cfgmod.load(str(CAND))
    rule = cfg.settings.units.scheduler.gpu_window_products["inkling"]
    assert rule["enabled"] is False
    # as outras regras seguem como na viva (o 35B continua podendo deslocar o 27B)
    assert cfg.settings.units.scheduler.gpu_window_products["35b"]["allow_displace"] is True
    assert cfg.settings.units.scheduler.gpu_window_products["27b"]["allow_displace"] is False


@pytest.mark.parametrize("molestia, trecho", [
    # mesmo produto em dois perfis (ambiguo qual setup atenderia)
    (_od(profiles=[{"product": "flashnext", "setup": "S-FN"},
                   {"product": "flashnext", "setup": "S-INK"}]), "dois perfis"),
    # dois perfis disputando o mesmo setup
    (_od(profiles=[{"product": "inkling", "setup": "S-INK"},
                   {"product": "flashnext", "setup": "S-INK"}]), "em dois perfis"),
    # retry_after_s do 503 tem de ser inteiro >= 1
    (_od(profiles=[{"product": "inkling", "setup": "S-INK", "retry_after_s": 0}]),
     "retry_after_s"),
    # `hold` e' booleano (string "nao" nao e' false)
    (_od(profiles=[{"product": "inkling", "setup": "S-INK", "hold": "nao"}]), "hold"),
    # com `profiles` o bloco nao mistura campos escalares
    ({"enabled": True, "product": "inkling", "profiles": []}, "so' declara `enabled`"),
])
def test_config_recusa_perfis_invalidos(molestia, trecho):
    with pytest.raises(ValueError, match=trecho):
        _make_cfg(on_demand=molestia)


# ---------------------------------------------------------------------------
# 2. politica e ciclo completo
# ---------------------------------------------------------------------------

class ParkINK(Park):
    """Parque duplo com a engine sob demanda (Inkling na 3090, `rtx3090-inkling`)."""

    def __init__(self, clock: FakeClock, **kw) -> None:
        super().__init__(clock, **kw)
        self.ready["rtx3090-inkling"] = False
        self.facts["rtx3090-inkling"] = EndpointFacts(
            model_path=GGUF_INK, gguf_sha256="e" * 64, state_contract=dict(V4),
            ctx_slot=131072, np=2, cache_type_k="q8_0", cache_type_v="q8_0")


def _make_cfg(*, on_demand: dict | None = None, sched_over: dict | None = None):
    modes = {
        "S-AG": {"block": True, "placements": [
            {"product": "27b", "backend": "rtx3090-27b", "units": ["u-3090"],
             "model": "mi50-27b", "ctx": 131072},
            {"product": "27b", "backend": "rx-27b", "units": ["u-rx"],
             "model": "qwen3.8-27b-rx", "ctx": 131072},
        ]},
        "S-MIX": {"block": True, "placements": [
            {"product": "27b", "backend": "rtx3090-27b", "units": ["u-3090"],
             "model": "mi50-27b", "ctx": 131072},
            {"product": "35b", "backend": "amd-block-35b", "units": ["u-rx", "u-mi50"],
             "model": "qwen3.6-35b-mhip", "ctx": 262144},
        ]},
        "S-FN": {"block": True, "placements": [
            {"product": "27b", "backend": "rtx3090-27b", "units": ["u-3090"],
             "model": "mi50-27b", "ctx": 131072},
            {"product": "flashnext", "backend": "rx-flashnext", "units": ["u-rx"],
             "model": "qwen3.8-flashnext", "ctx": 49152},
        ]},
        "S-INK": {"block": True, "placements": [
            {"product": "inkling", "backend": "rtx3090-inkling", "units": ["u-3090"],
             "model": "inkling-2-mini", "ctx": 131072},
            {"product": "27b", "backend": "rx-27b", "units": ["u-rx"],
             "model": "qwen3.8-27b-rx", "ctx": 131072},
        ]},
    }
    scheduler = {"enabled": True, "interactive_timeout_s": 5.0,
                 "migration_saturation_wait_s": 0.2,
                 "gpu_window_products": {"inkling": {"enabled": False},
                                         "35b": {"enabled": True, "priority": 200,
                                                 "allow_displace": True, "min_ctx": 262144,
                                                 "min_np": 2, "np_floor": "configured"},
                                         "27b": {"enabled": True, "priority": 100,
                                                 "min_ctx": 131072, "min_np": 2}}}
    if sched_over:
        scheduler.update(sched_over)
    raw = {
        "models": ["local/pool", "qwen3.8-27b", "qwen3.6-35b", "qwen3.8-flashnext",
                   "inkling-2-mini"],
        "backends": [
            {"name": "rtx3090-27b", "url": "http://127.0.0.1:8001", "np": 2,
             "ctx_max": 131072, "kv_unified_ctx": 131072, "prefill_tps": 630,
             "decode_tps": 65, "engine_id": "e-3090-27", "engine_owner": "pool-proxy",
             "handoff_model_path": GGUF_27B, "handoff_gguf_path": GGUF_27B},
            {"name": "rtx3090-35b", "url": "http://127.0.0.1:8001", "np": 2,
             "ctx_max": 262144, "prefill_tps": 3340, "decode_tps": 235,
             "engine_id": "e-3090-35", "engine_owner": "pool-proxy",
             "handoff_model_path": GGUF_35B_IQ3, "handoff_gguf_path": GGUF_35B_IQ3},
            {"name": "rtx3090-inkling", "url": "http://127.0.0.1:8001", "np": 2,
             "ctx_max": 131072, "prefill_tps": 1140, "decode_tps": 100,
             "engine_id": "e-3090-ink", "engine_owner": "pool-proxy"},
            {"name": "rx-27b", "url": "http://127.0.0.1:8002", "np": 2,
             "ctx_max": 131072, "kv_unified_ctx": 131072, "prefill_tps": 700,
             "decode_tps": 56, "engine_id": "e-rx-27", "engine_owner": "pool-proxy",
             "handoff_model_path": GGUF_27B, "handoff_gguf_path": GGUF_27B},
            {"name": "amd-block-35b", "url": "http://127.0.0.1:8005", "np": 2,
             "ctx_max": 262144, "prefill_tps": 1270, "decode_tps": 108,
             "engine_id": "e-amd-35", "engine_owner": "pool-proxy",
             "handoff_model_path": GGUF_35B_IQ3, "handoff_gguf_path": GGUF_35B_IQ3},
            {"name": "rx-flashnext", "url": "http://127.0.0.1:8003", "np": 2,
             "ctx_max": 49152, "prefill_tps": 220, "decode_tps": 15,
             "engine_id": "e-rx-fn", "engine_owner": "pool-proxy",
             "slot_pick": "engine", "permit_wait": "deadline"},
        ],
        "settings": {
            "units": {
                "enabled": True,
                "default_mode": "S-MIX",
                "units": {
                    "u-3090": {"arch": "cuda", "vram_gib": 23.5, "host": "rtx3090"},
                    "u-rx": {"arch": "hip", "vram_gib": 19.2, "host": "rx",
                             "thermal_gate": True},
                    "u-mi50": {"arch": "hip", "vram_gib": 15.4, "host": "mi50"},
                },
                "products": {
                    "27b": {"ctx_min": 131072, "prefer": ["u-3090", "u-rx", "u-mi50"],
                            "models": ["local/pool", "qwen3.8-27b"]},
                    "35b": {"ctx_min": 262144, "prefer": ["u-rx", "u-3090", "u-mi50"],
                            "models": ["qwen3.6-35b"]},
                    "flashnext": {"ctx_min": 32768, "prefer": ["u-rx"],
                                  "models": ["qwen3.8-flashnext"]},
                    "inkling": {"ctx_min": 131072, "prefer": ["u-3090"],
                                "models": ["inkling-2-mini"]},
                },
                "modes": modes,
                "actuator": {"enabled": True, "engines": {
                    "rtx3090-27b": {"host": "engine-221", "unit": "nvidia-ik"},
                    "rtx3090-35b": {"host": "engine-221", "unit": "nvidia-ik-35b"},
                    "rtx3090-inkling": {"host": "engine-221", "unit": "nvidia-ik-inkling"},
                    "rx-27b": {"host": "engine-229", "unit": "u-rx-27b"},
                    "amd-block-35b": {"host": "engine-229", "unit": "u-hip-35b"},
                    "rx-flashnext": {"host": "engine-229", "unit": "u-rx-flashnext"},
                }},
                "handoff": {"enabled": True, "min_tokens": 8192, "state_version": 4,
                            "cache_type_k": "q8_0", "cache_type_v": "q4_0",
                            "per_product": {"35b": {"cache_type_k": "q8_0",
                                                    "cache_type_v": "q8_0"}}},
                "scheduler": scheduler,
                "drain_timeout_s": 5.0,
                "eval_interval_s": 3600.0,
            }
        },
    }
    if on_demand is not None:
        raw["settings"]["units"]["on_demand"] = on_demand
    return cfgmod.from_dict(raw)


def _make_sched(on_demand=None, **kw):
    clock = FakeClock()
    park = ParkINK(clock, controls_engines=kw.pop("controls_engines", True))
    cfg = _make_cfg(on_demand=_od() if on_demand is None else on_demand, **kw)
    sched = GlobalScheduler(
        cfg.settings.units, {b.name: b for b in cfg.backends}, ops=park, transport=park,
        clock=clock.now, sleep=clock.sleep, host_probe=FakeProbe(),
        health_collector=Health(),
    )
    thermal = ThermalState(required=True, power_cap_w=238.0, sclk_mhz=2075,
                          sclk_level="2", perf_level="manual")
    for board in sched.boards.values():
        sched.update_board_health(board.backend, BoardHealthSample(
            http_ok=True, engine_on_gpu=True,
            thermal=thermal if board.thermal.required else None))
    return sched, park, cfg, clock


def test_politica_hold_por_perfil():
    sched, _park, _cfg, _clock = _make_sched()
    od = sched.on_demand
    assert od.members() == {"flashnext", "inkling", "35b"}
    # S-MIX no ar: o inkling NAO espera (503 + Retry-After) e o flashnext espera
    assert sched.setup == "S-MIX"
    assert od.holds("inkling") is False
    assert od.wait_s_for("inkling") is None
    assert od.retry_after_for("inkling") == 300
    assert od.holds("flashnext") is True and od.wait_s_for("flashnext") == 900.0
    # endpoint helper do app: o inkling devolve o Retry-After, o resto segue como antes
    from pool_proxy.app import App
    app = App.__new__(App)
    app.scheduler = sched
    assert app._on_demand_warmup("inkling") == 300
    assert app._on_demand_wait_s("inkling") is None
    assert app._on_demand_warmup("flashnext") is None
    assert app._on_demand_wait_s("flashnext") == 900.0
    # o pedido do produto do setup de volta (35b) continua ESPERANDO a volta
    assert od.holds("35b") is True and app._on_demand_warmup("35b") is None
    # … e o produto servido no setup ativo nao ganha prazo nenhum
    assert app._on_demand_wait_s("27b") is None


def test_demanda_do_inkling_acorda_a_troca_e_respeita_ttl():
    sched, _park, _cfg, clock = _make_sched()
    od = sched.on_demand
    assert sched.on_demand.decide() is None            # sem demanda, nada a fazer
    assert od.note_demand("inkling") is True
    assert sched.on_demand.decide() == ("S-INK", "on-demand")
    # a demanda expira (ttl) e a troca nao e' mais pedida
    clock.t += 1000
    assert sched.on_demand.decide() is None
    # demanda de produto que nao tem perfil nao acorda nada
    assert od.note_demand("27b") is False
    assert od.note_demand("35b") is False


@pytest.mark.asyncio
async def test_ciclo_smix_sink_smix_com_27b_migrando_e_35b_voltando():
    sched, park, _cfg, clock = _make_sched()
    park.ready["amd-block-35b"] = True
    # --- estado de entrada: um turno de 27B na 3090 e um de 35B no par AMD (o S-MIX)
    for sid, product, tokens, board in (("s27", "27b", 16000, "rtx3090-27b"),
                                        ("s35", "35b", 24000, "amd-block-35b")):
        lease = await sched.submit(sid, product, tokens, 32)
        assert lease.board == board
        await sched.complete_turn(lease, tokens + 32)
        lease.release()
    assert ("save_v4", "amd-block-35b", 0, "s35") in park.events   # KV do 35B ja no cofre

    # --- pedido do inkling em S-MIX: NAO espera. 503 + Retry-After e a troca em fundo.
    from pool_proxy.app import App
    app = App.__new__(App)
    app.scheduler = sched
    assert app._on_demand_wait_s("inkling") is None
    assert app._on_demand_warmup("inkling") == 300
    assert not sched.queue                       # nada foi segurado na fila global

    assert await pump(sched, clock,
                      lambda: sched.setup == "S-INK" and sched.switching is None) is True
    assert ("drain", "amd-block-35b") in park.events
    assert ("deactivate", "amd-block-35b") in park.events
    assert ("activate", "rtx3090-inkling") in park.events
    assert ("deactivate", "rtx3090-27b") in park.events
    # as duas sessoes de 27B/35B continuam no parque: o 27B migra quente para a RX, o 35B
    # fica estacionado no cofre (volta no restore da volta ao S-MIX)
    assert sched.serves_product("inkling") and not sched.serves_product("35b")
    assert sched.vault.get("s27").board == "rx-27b"
    assert any(ev[0] == "restore_v4" and ev[1] == "rx-27b" for ev in park.events)
    assert sched.vault.get("s35").board is None and sched.vault.get("s35").v4_snapshot

    # --- com o S-INK no ar o inkling e' servido; nada de 503
    assert app._on_demand_warmup("inkling") is None
    lease = await sched.submit("s-ink", "inkling", 4000, 32)
    assert lease.board == "rtx3090-inkling"
    await sched.complete_turn(lease, 4032)
    lease.release()

    # --- ociosidade (900 s sem uso) -> volta ao S-MIX sozinho, 35B do cofre de volta
    clock.t += 901
    assert await pump(sched, clock,
                      lambda: sched.setup == "S-MIX" and sched.switching is None) is True
    assert sched.last_switch["reason"] == "on-demand-idle"
    assert sched.last_switch["ok"] is True
    assert ("deactivate", "rtx3090-inkling") in park.events
    assert ("activate", "amd-block-35b") in park.events
    assert sched.vault.get("s35").board == "amd-block-35b"
    assert any(ev[0] == "restore_v4" and ev[3] == "s35" for ev in park.events)
    assert sched.serves_product("inkling") is False
    # o 27B voltou para a 3090 (o S-MIX e' o setup declarado)
    assert sched.vault.get("s27").board == "rtx3090-27b"


@pytest.mark.asyncio
async def test_janela_gpu_run_na_rx_impede_a_troca_para_o_sink():
    sched, park, _cfg, clock = _make_sched()

    def ticket():
        return {"id": "native", "state": "running", "max_s": 600, "age_s": 100,
                "lane": "slow"}

    queue = {"u-rx": [ticket()], "u-3090": [], "u-mi50": []}

    async def fetch(unit):
        return {"tickets": queue[unit]}

    from pool_proxy.gpu_windows import GpuWindows
    sched.cfg.gpu_queue_sources = {"u-rx": "rx", "u-3090": "rtx3090", "u-mi50": "mi50"}
    sched.gpu_windows = GpuWindows(sched, fetch)
    await sched.gpu_windows.refresh(force=True)
    assert sched.gpu_windows.active
    # o S-INK tem placement na RX (27B) e na 3090 (Inkling): a janela manda -> nao troca
    assert sched.on_demand.note_demand("inkling") is True
    assert sched.on_demand.decide() is None
    # e o failover por janela nao escolhe o S-INK para o inkling (regra `enabled: false`)
    assert sched.gpu_windows.plan("inkling") is None
    assert not park.events


# ---------------------------------------------------------------------------
# 3. arquivos da engine (unit, env, variante 512k, wrapper, allowlist)
# ---------------------------------------------------------------------------

def _env(path: Path) -> dict[str, str]:
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        key, _, val = line.partition("=")
        out[key.strip()] = val.strip().strip('"')
    return out


def test_unit_do_inkling_e_da_mesma_familia_da_35b():
    nl = chr(10)
    ink = SCRIPTS.joinpath("nvidia-ik-inkling.service").read_text(encoding="utf-8")
    ref = SCRIPTS.joinpath("nvidia-ik-35b.service").read_text(encoding="utf-8")
    for trecho in ("ExecStart=/usr/bin/numactl --membind=1 /usr/local/bin/nvidia-ik-exec",
                   "EnvironmentFile=/etc/nvidia-ik-inkling.env",
                   "EnvironmentFile=-/etc/nvidia-ik.env.secrets",
                   "Type=exec", "KillMode=mixed", "LimitMEMLOCK=infinity",
                   "StartLimitBurst=3"):
        assert trecho in ink, trecho
    # NUNCA Restart=always (crash-loop com a GPU ativa satura o driver)
    esperado = nl + "Restart=on-failure" + nl
    assert esperado in ink and esperado in ref
    assert nl + "Restart=always" + nl not in ink
    assert nl + "Restart=always" + nl not in ref
    # as tres units da :8001 se excluem
    assert "Conflicts=nvidia-ik.service nvidia-ik-35b.service" in ink
    # nasce DESABILITADA: quem sobe e' o atuador do pool
    assert "[Install]" in ink and "WantedBy=multi-user.target" in ink
    assert "enable" not in ink.split("[Install]")[0].replace("Enable", "")


def test_env_do_inkling_tem_o_preset_medido():
    env = _env(SCRIPTS / "nvidia-ik-inkling.env.example")
    assert env["NVIDIA_IK_MODE"] == "inkling2-mini"
    assert env["NVIDIA_IK_FLAVOR"] == "mainline"
    # binário versionado em /opt (não o resíduo /work/t2301)
    assert env["NVIDIA_IK_BIN"] == "/opt/inkling-t2310/bin/llama-server"
    assert env["LD_LIBRARY_PATH"] == "/opt/inkling-t2310/bin"
    # preset da t2310 §6: 262144 x np2, KV q8_0, b/ub 512, cache-ram 0, t 12
    assert env["NVIDIA_IK_CTX_SIZE"] == "262144"
    assert env["NVIDIA_IK_PARALLEL"] == "2"
    assert (env["NVIDIA_IK_K_TYPE"], env["NVIDIA_IK_V_TYPE"]) == ("q8_0", "q8_0")
    assert (env["NVIDIA_IK_BATCH_SIZE"], env["NVIDIA_IK_UBATCH_SIZE"]) == ("512", "512")
    assert env["NVIDIA_IK_CACHE_RAM"] == "0"
    assert env["NVIDIA_IK_THREADS"] == "12"
    # modelos PUBLICADOS (só eles têm os números da t2310)
    assert env["NVIDIA_IK_MODEL"].endswith("Inkling-2-Mini-GSQ-RCO-IQ4_XS.published.gguf")
    assert env["NVIDIA_IK_DRAFT_MODEL"].endswith("dspark-Inkling-2-Mini-Q8_0.published.gguf")
    # DSpark n3 com p_min 0 (obrigatório: sem confidence head)
    assert env["NVIDIA_IK_DRAFT_N_MAX"] == "3"
    assert env["NVIDIA_IK_DRAFT_P_MIN"] == "0"
    assert env["NVIDIA_IK_DRAFT_K_TYPE"] == env["NVIDIA_IK_DRAFT_V_TYPE"] == "q8_0"
    # contrato de slot v4 do pool: engine-id próprio e ESTÁVEL == backend do pool
    extra = env["NVIDIA_IK_EXTRA_ARGS"]
    assert "--no-kv-unified" in extra
    assert "--slot-operation-owner proxy" in extra
    assert "--slot-operation-engine-id rtx3090-inkling" in extra
    assert env["NVIDIA_IK_SLOT_SAVE_PATH"] == "/kvslots/handoff"
    cfg = cfgmod.load(str(CAND))
    back = next(b for b in cfg.backends if b.name == "rtx3090-inkling")
    assert back.engine_id == "rtx3090-inkling"
    # sem mmproj: visão não foi medida
    assert "MMPROJ" not in env


def test_variante_512k_sobrescreve_o_preset_sem_tocar_no_produto():
    env = _env(SCRIPTS / "nvidia-ik-inkling-512k.env.example")
    # 524288 num slot (o 1M de dois slots nao cabe: t2310 §4) e alvo IQ3_XS
    assert env["NVIDIA_IK_CTX_SIZE"] == "524288"
    assert env["NVIDIA_IK_PARALLEL"] == "1"
    assert env["NVIDIA_IK_MODEL"].endswith("IQ3_XS.published.gguf")
    assert (env["NVIDIA_IK_K_TYPE"], env["NVIDIA_IK_V_TYPE"]) == ("q4_0", "q4_0")
    assert (env["NVIDIA_IK_BATCH_SIZE"], env["NVIDIA_IK_UBATCH_SIZE"]) == ("512", "512")
    # a variante é OVERLAY: não redefine o binário/drafter (vêm da env principal)
    for chave in ("NVIDIA_IK_BIN", "NVIDIA_IK_DRAFT_MODEL", "NVIDIA_IK_MODE"):
        assert chave not in env
    dropin = (SCRIPTS / "nvidia-ik-inkling-512k.conf.example").read_text(encoding="utf-8")
    assert "EnvironmentFile=-/etc/nvidia-ik-inkling-512k.env" in dropin
    # … e o produto do pool continua anunciando 131072/slot (a variante NÃO é produto)
    cfg = cfgmod.load(str(CAND))
    assert next(b for b in cfg.backends if b.name == "rtx3090-inkling").ctx_max == 131072


def test_wrapper_conhece_o_modo_e_o_dspark():
    wrapper = SCRIPTS.joinpath("nvidia-ik-exec.sh").read_text(encoding="utf-8")
    assert "inkling2-mini)" in wrapper
    assert "--spec-type         draft-dspark" in wrapper
    assert "NVIDIA_IK_DRAFT_N_MAX" in wrapper and "NVIDIA_IK_DRAFT_P_MIN" in wrapper
    # o MTP nativo (cabeça do GGUF) não pode ser somado ao DSpark
    assert '&& [ "$INKLING" != 1 ]' in wrapper
    # --reasoning-format deepseek é do template Qwen; o Inkling fica fora
    assert 'if [ "$INKLING" != 1 ]; then' in wrapper


def test_allowlist_e_ponte_conhecem_a_unit_nova():
    ctl = SCRIPTS.joinpath("engine-ctl.sh").read_text(encoding="utf-8")
    linha = next(l for l in ctl.splitlines() if l.strip().startswith("UNIT_ALLOW=")
                 and "nvidia-ik-35b" in l)
    assert "nvidia-ik-inkling" in linha
    bridge = ROOT / "containers/nvidia/health-bridge/nvidia-health-bridge.service"
    svc = bridge.read_text(encoding="utf-8")
    assert "--engine nvidia-ik-inkling:8001:rtx3090-inkling" in svc
    src = (ROOT / "containers/nvidia/health-bridge/health_bridge.py").read_text(
        encoding="utf-8")
    assert '("nvidia-ik-inkling", 8001, ("rtx3090-inkling",))' in src


def test_install_script_protege_a_producao():
    inst = SCRIPTS.joinpath("nvidia-ik-inkling-install.sh").read_text(encoding="utf-8")
    # portão de sha do binário e dos modelos publicados
    assert "2d5538056bf4c94dff2e264d1d743ba3afcebd29a6d2ab630ae531898a896dbd" in inst
    assert "2e35d96e3be8ddfa98ef0a575652d9a5dfd817a7d84e2d1d412627fc4868f57c" in inst
    assert ".published.gguf" in inst
    # instala DESABILITADA e nunca mexe na produção (27B/35B)
    assert "systemctl disable nvidia-ik-inkling" in inst
    for proibido in ("systemctl stop nvidia-ik\n", "systemctl restart nvidia-ik",
                     "systemctl start nvidia-ik\n", "systemctl enable nvidia-ik-inkling"):
        assert proibido not in inst, proibido
    assert "--check" in inst
