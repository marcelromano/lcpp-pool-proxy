"""Validacao da configuracao do pool-proxy (DESENHO F3).

Chave desconhecida reprova; as regras por backend/placa continuam identicas as
de `config.py` (movidas verbatim).
"""
from __future__ import annotations

import ipaddress
import math
import re
from dataclasses import fields
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import yaml

from . import vaultpool as poolbudget
from .schema import (ActuatorCfg, ActuatorEngineCfg, AdmissionCfg, BackendCfg, Config,
                     EmbedCfg, EmbedOnDemandCfg,
                     Handoff35, HandoffV4Cfg, LoadSwitchCfg, ModePolicy, OnDemandCfg,
                     OnDemandSetupCfg,
                     ParkModeCfg, PlacementCfg, ProductCfg, ProductContractCfg, SchedulerCfg,
                     Settings, SttCfg, SttOnDemandCfg, TestJobsBoard, TestJobsCfg, TestJobsPolicy, UnitCfg,
                     UnitModePolicy, UnitsCfg, TrafficCfg, TrafficProfileCfg,
                     VaultCfg, VaultColdCfg, VaultColdTierCfg,
                     VaultIndexCfg,
                     VaultPoolCfg, VaultRetentionCfg, VaultValueCfg, VirtSlotsCfg,
                     HealthBridgeCfg)

#: Nome seguro para host/unit do atuador (forced-command do engine-ctl, sem shell).
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9@._-]{0,127}$")


def _build(cls, data: dict[str, Any]):
    allowed = {f.name for f in fields(cls)}
    unknown = set(data) - allowed
    if unknown:
        raise ValueError(f"{cls.__name__}: chaves desconhecidas {sorted(unknown)}")
    return cls(**data)


def _validate_versions(raw: Any, label: str) -> None:
    """t2415: `state_versions_aceitos` e lista de inteiros >= 1 (vazia = so a nativa).

    A lista vazia e o default e significa "vale `state_version`": a config antiga continua
    valida byte a byte; a lista so serve para a janela de transicao (ex.: `[4, 5]`).
    """
    if raw is None:
        return
    if not isinstance(raw, (list, tuple)):
        raise ValueError(f"{label}: deve ser lista de versoes")
    if any(type(v) is not int or v < 1 for v in raw):
        raise ValueError(f"{label}: versoes inteiras >= 1")


def _backend(d: dict[str, Any]) -> BackendCfg:
    d = dict(d)
    pol = d.pop("mode_policy", None) or {}
    b = _build(BackendCfg, d)
    if b.slot_pick not in ("proxy", "engine"):
        raise ValueError(f"backend {b.name}: slot_pick deve ser 'proxy' ou 'engine'")
    if b.permit_wait not in ("legacy", "deadline"):
        raise ValueError(f"backend {b.name}: permit_wait deve ser 'legacy' ou 'deadline'")
    if b.slot_pick == "engine" and b.router:
        raise ValueError(f"backend {b.name}: slot_pick='engine' exige backend direto (router depende do slot reservado)")
    # t2616/C10: a prova de identidade do handoff no ENGINE (`/props`) e' por placa. `off`
    # preserva o comportamento anterior; `require` so' vale para backend que declara os dois
    # caminhos do GGUF (sem eles nao haveria o que provar e toda migracao seria recusada em
    # silencio, que e' o defeito que a correcao fecha).
    if b.handoff_engine_identity not in ("off", "prefer", "require"):
        raise ValueError(f"backend {b.name}: handoff_engine_identity deve ser off|prefer|require")
    if b.handoff_engine_identity != "off" and not (b.handoff_gguf_path and b.handoff_model_path):
        raise ValueError(f"backend {b.name}: handoff_engine_identity={b.handoff_engine_identity} "
                         f"exige handoff_gguf_path e handoff_model_path")
    b.mode_policy = _build(ModePolicy, pol)
    if b.router:
        if not b.modes or any(not v for v in b.modes.values()):
            raise ValueError(f"backend {b.name}: router exige `modes` nao vazios")
        b.default_mode = b.default_mode or next(iter(b.modes))
        if b.default_mode not in b.modes:
            raise ValueError(f"backend {b.name}: default_mode desconhecido")
        known = {m for v in b.modes.values() for m in v}
        if b.default_model and b.default_model not in known:
            raise ValueError(f"backend {b.name}: default_model fora dos modos")
        if set(b.model_engine_ids) - known:
            raise ValueError(f"backend {b.name}: model_engine_ids contém modelo fora dos modos")
        for m in b.no_slot_save:
            if m not in known:
                raise ValueError(f"backend {b.name}: no_slot_save {m} fora dos modos")
        for a, m in b.model_aliases.items():
            if m not in known:
                raise ValueError(f"backend {b.name}: alias {a} aponta para modelo fora dos modos")
    if b.router:
        models = {m for group in b.modes.values() for m in group}
        if any(not b.model_engine_ids.get(m) or not b.model_engine_owners.get(m) for m in models):
            raise ValueError(f"backend {b.name}: cada modelo router exige model_engine_ids e model_engine_owners estáveis")
        configured_ids = [b.model_engine_ids[m] for m in models]
        if len(set(configured_ids)) != len(configured_ids):
            raise ValueError(f"backend {b.name}: model_engine_ids deve ser único por filho")
        if set(b.model_engine_owners) - known:
            raise ValueError(f"backend {b.name}: model_engine_owners contém modelo fora dos modos")
    return b


def _executor_url(url: str, board: str) -> None:
    """URL do executor so faz sentido dentro da rede interna, sem credencial embutida (t1767)."""
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https"):
        raise ValueError(f"testjobs: placa {board} executor_url deve ser http(s)")
    if parts.username or parts.password:
        raise ValueError(f"testjobs: placa {board} executor_url nao leva credencial na URL")
    if parts.query or parts.fragment or parts.path not in ("", "/"):
        raise ValueError(f"testjobs: placa {board} executor_url nao leva path/query")
    host = parts.hostname or ""
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        raise ValueError(f"testjobs: placa {board} executor_url deve usar IP interno"
                         f" (recebido {host!r})") from None
    if ip.is_global or ip.is_unspecified or ip.is_multicast:
        raise ValueError(f"testjobs: placa {board} executor_url fora da rede interna: {host}")
    if parts.port is None:
        raise ValueError(f"testjobs: placa {board} executor_url sem porta")


def _testjobs(raw: dict[str, Any], names: set[str]) -> TestJobsCfg:
    """Bloco testjobs: chaves desconhecidas reprovam (mesma regra do resto da config)."""
    raw = dict(raw)
    policy = raw.pop("policy", None) or {}
    boards = raw.pop("boards", None) or {}
    tj = _build(TestJobsCfg, raw)
    tj.policy = _build(TestJobsPolicy, policy)
    built: dict[str, TestJobsBoard] = {}
    for name, braw in boards.items():
        if not isinstance(braw, dict):
            raise ValueError(f"testjobs: placa {name} deve ser um mapa")
        board = _build(TestJobsBoard, dict(braw))
        if not board.backends:
            raise ValueError(f"testjobs: placa {name} sem backends")
        unknown = set(board.backends) - names
        if unknown:
            raise ValueError(f"testjobs: placa {name} aponta backend inexistente {sorted(unknown)}")
        if board.holds not in ("file", "ticket"):
            raise ValueError(f"testjobs: placa {name} holds deve ser file ou ticket")
        if board.max_daily_s < 0 or board.cpu_weight < 0:
            raise ValueError(f"testjobs: placa {name} com limite negativo")
        if board.cpu_max_inflight < 1:
            raise ValueError(f"testjobs: placa {name} cpu_max_inflight >= 1")
        if board.executor_timeout_s <= 0 or board.executor_probe_s < 0:
            raise ValueError(f"testjobs: placa {name} executor_timeout_s > 0 e probe_s >= 0")
        if board.executor_url:
            _executor_url(board.executor_url, name)
            if not board.executor_job_root:
                raise ValueError(f"testjobs: placa {name} com executor_url exige executor_job_root")
        # t1767: `allow_gpu_jobs` sem `executor_url` continua sendo o caminho local do protótipo
        # (pool co-localizado com a GPU). Em produção o job de GPU vai pelo executor do CT da
        # placa; sem um dos dois, admitir GPU seria abrir uma janela que não existe.
        built[name] = board
    tj.boards = built
    # O Scheduler usa UM ledger: placas com tipos/diretorios de lease diferentes nao cabem.
    if built:
        kinds = {(b.holds, b.holds_dir) for b in built.values()}
        if len(kinds) > 1:
            raise ValueError("testjobs: todas as placas devem usar o mesmo holds/holds_dir")
    p = tj.policy
    for f in ("min_idle_s", "ttft_p95_ceiling_s", "cpu_min_idle_s", "queue_short_s",
              "retry_after_s", "retry_after_max_s", "drain_s", "kill_grace_s", "settle_s",
              "tick_s"):
        if getattr(p, f) < 0:
            raise ValueError(f"testjobs.policy: {f} negativo")
    if p.tick_s <= 0:
        raise ValueError("testjobs.policy: tick_s deve ser positivo")
    if p.retry_after_s > p.retry_after_max_s:
        raise ValueError("testjobs.policy: retry_after_s > retry_after_max_s")
    if tj.enabled:
        # D7: endpoint que executa comando nao existe sem auth e sem kill switch
        if not tj.token_env and not tj.token_file and not tj.token_credential:
            raise ValueError("testjobs: enabled exige token_env, token_file ou token_credential")
        if not tj.header:
            raise ValueError("testjobs: enabled exige header")
        if not tj.disable_file:
            raise ValueError("testjobs: enabled exige disable_file")
        if not tj.job_root:
            raise ValueError("testjobs: enabled exige job_root")
    return tj


def _placement(raw: dict[str, Any], mode: str, units: dict[str, UnitCfg]) -> PlacementCfg:
    if not isinstance(raw, dict):
        raise ValueError(f"units.modes.{mode}: placement deve ser um mapa")
    p = _build(PlacementCfg, dict(raw))
    if not p.product or not p.backend:
        raise ValueError(f"units.modes.{mode}: placement exige product e backend")
    if not p.units:
        raise ValueError(f"units.modes.{mode}: placement de {p.product} sem unidades")
    unknown = set(p.units) - set(units)
    if unknown:
        raise ValueError(f"units.modes.{mode}: placement de {p.product} usa unidade desconhecida {sorted(unknown)}")
    if len(set(p.units)) != len(p.units):
        raise ValueError(f"units.modes.{mode}: placement de {p.product} repete unidade")
    if p.ctx < 0 or p.working_set_mib < 0:
        raise ValueError(f"units.modes.{mode}: placement de {p.product} com numero negativo")
    return p


def _health_bridges(raw: Any, backends: set[str]) -> list[HealthBridgeCfg]:
    """Parseia/valida `units.scheduler.health_bridges` (lista de pontes, R1c/t2156).

    Cada ponte cobre um conjunto de backends (uma maquina de GPU) e tem o UUID da placa
    dela. Regras: URL http(s), timeout > 0, `max_age_s` >= 0, `engines` nao vazio com
    backend existente na config e unit nao vazia, e **nenhum backend em duas pontes**
    (o pool nao saberia qual UUID/prova vale).
    """
    if raw is None or raw == []:
        return []
    if not isinstance(raw, list):
        raise ValueError("units.scheduler.health_bridges: deve ser uma lista")
    out: list[HealthBridgeCfg] = []
    owner: dict[str, str] = {}
    for idx, item in enumerate(raw):
        where = f"units.scheduler.health_bridges[{idx}]"
        if not isinstance(item, dict):
            raise ValueError(f"{where}: deve ser um mapa")
        cfg = _build(HealthBridgeCfg, dict(item))
        cfg.url = str(cfg.url or "").strip()
        if not cfg.url.startswith(("http://", "https://")):
            raise ValueError(f"{where}.url deve ser http(s)://")
        if cfg.timeout_s <= 0:
            raise ValueError(f"{where}.timeout_s deve ser positivo")
        if cfg.max_age_s < 0:
            raise ValueError(f"{where}.max_age_s negativo")
        if cfg.min_vram_gib < 0:
            raise ValueError(f"{where}.min_vram_gib negativo")
        # t2413/F-086: histerese do coletor (0/negativo nao faz sentido; 1 = fail-closed de
        # uma amostra, comportamento antigo).
        if type(cfg.absent_after) is not int or cfg.absent_after < 1:
            raise ValueError(f"{where}.absent_after deve ser inteiro >= 1")
        if cfg.absent_hold_s < 0:
            raise ValueError(f"{where}.absent_hold_s negativo")
        if not cfg.engines:
            raise ValueError(f"{where}.engines: ponte sem nenhum backend")
        unknown = set(cfg.engines) - backends
        if unknown:
            raise ValueError(f"{where}.engines: backend desconhecido {sorted(unknown)}")
        if any(not str(v).strip() for v in cfg.engines.values()):
            raise ValueError(f"{where}.engines: unit vazia")
        for backend in cfg.engines:
            if backend in owner:
                raise ValueError(
                    f"{where}.engines: backend {backend} ja pertence a {owner[backend]}")
            owner[backend] = where
        if any(prev.url == cfg.url for prev in out):
            raise ValueError(f"{where}.url duplicada: {cfg.url}")
        cfg.expected_uuid = str(cfg.expected_uuid or "").strip()
        cfg.engines = {str(k): str(v).strip() for k, v in cfg.engines.items()}
        out.append(cfg)
    return out


def _actuator(raw: dict[str, Any], backends: set[str]) -> ActuatorCfg:
    """Parseia/valida `units.actuator` (t2160): o pool sobe/desce a engine do backend.

    O comando e **argv** (nunca shell) e so aceita `{host}`/`{action}`/`{unit}`; `host`
    e `unit` precisam casar com um padrao estrito de nome (sem espaco, barra ou `;`) para
    que a config nao vire injecao de linha de comando no forced-command do `engine-ctl`.
    """
    if not isinstance(raw, dict):
        raise ValueError("units.actuator: deve ser um mapa")
    raw = dict(raw)
    raw_engines = raw.pop("engines", None) or {}
    if not isinstance(raw_engines, dict):
        raise ValueError("units.actuator.engines: deve ser um mapa")
    cfg = _build(ActuatorCfg, raw)
    cfg.engines = {}
    for name, eng in raw_engines.items():
        if name not in backends:
            raise ValueError(f"units.actuator.engines: backend inexistente {name}")
        if not isinstance(eng, dict):
            raise ValueError(f"units.actuator.engines.{name}: deve ser um mapa")
        item = _build(ActuatorEngineCfg, dict(eng))
        item.host = str(item.host or "").strip()
        item.unit = str(item.unit or "").strip()
        for label, value in (("host", item.host), ("unit", item.unit)):
            if not _NAME_RE.match(value):
                raise ValueError(f"units.actuator.engines.{name}.{label} invalido: {value!r}")
        cfg.engines[name] = item
    if cfg.start_timeout_s <= 0 or cfg.stop_timeout_s <= 0 or cfg.action_timeout_s <= 0:
        raise ValueError("units.actuator: timeouts devem ser > 0")
    if not isinstance(cfg.command, list) or not cfg.command \
            or any(not isinstance(tok, str) or not tok for tok in cfg.command):
        raise ValueError("units.actuator.command: lista de tokens nao vazios")
    joined = " ".join(cfg.command)
    for token in ("{host}", "{action}", "{unit}"):
        if token not in joined:
            raise ValueError(f"units.actuator.command: sem {token}")
    if cfg.enabled and not cfg.engines:
        raise ValueError("units.actuator: enabled sem engines")
    return cfg


def _units(raw: dict[str, Any], backends: set[str]) -> UnitsCfg:
    """Bloco `settings.units` (t2098/R7). Chave desconhecida reprova, como no resto da config.
    Inerte quando `enabled` e falso, mas continua validado: a config viva nao pode ganhar
    um bloco que so quebra quando alguem liga a flag.
    """
    if not isinstance(raw, dict):
        raise ValueError("units: deve ser um mapa")
    raw = dict(raw)
    raw_units = raw.pop("units", None) or {}
    raw_modes = raw.pop("modes", None) or {}
    raw_products = raw.pop("products", None) or {}
    raw_policy = raw.pop("policy", None) or {}
    admission = raw.pop("admission", None) or {}
    handoff = dict(raw.pop("handoff", None) or {})
    raw_per_product = handoff.pop("per_product", None) or {}
    raw_scheduler = dict(raw.pop("scheduler", None) or {})
    # t2160: `units.actuator` e bloco proprio (backend -> host/unit que o pool sobe/desce).
    raw_actuator = dict(raw.pop("actuator", None) or {})
    # t2198/P1: `units.on_demand` e bloco proprio (troca automatica de setup por demanda).
    raw_on_demand = dict(raw.pop("on_demand", None) or {})
    # F-416/t2578: `units.load_switch` e bloco proprio (troca dirigida por carga).
    raw_load_switch = dict(raw.pop("load_switch", None) or {})
    # t2941: `units.traffic` e bloco proprio (perfil escolhido pela mistura de demanda).
    raw_traffic = dict(raw.pop("traffic", None) or {})
    raw_traffic_profiles = raw_traffic.pop("profiles", None) or []
    # t2155/R1d: `units.scheduler.vault` e bloco proprio (max_bytes/ttl_s de TTL+LRU do
    # cofre de snapshots v4). `_build` reprova chave desconhecida, entao o pop vem antes.
    raw_vault = dict(raw_scheduler.pop("vault", None) or {})
    # t2503/F-298: `index` (indice duravel) e `cold` (plugin de rebaixamento) sao blocos
    # proprios dentro de `vault`; saem antes do `_build` pelo mesmo motivo.
    raw_vault_index = dict(raw_vault.pop("index", None) or {})
    raw_vault_cold = dict(raw_vault.pop("cold", None) or {})
    # t2716 #4: `retention` (retencao quente kvq-ready) tambem e' bloco proprio do `vault`.
    raw_vault_retention = dict(raw_vault.pop("retention", None) or {})
    # t2724 #1/#2: `pool` (orcamento unico por classes) e `value` (retencao por valor) sao
    # blocos proprios do `vault`, com validacao propria (como `retention`/`cold`).
    raw_vault_pool = dict(raw_vault.pop("pool", None) or {})
    raw_vault_value = dict(raw_vault.pop("value", None) or {})
    # G4b/t2299: `units.scheduler.virtual_slots` e bloco proprio (sessoes acima de np,
    # flag OFF). Mesmo motivo do vault: `_build` reprova chave desconhecida.
    raw_virt = dict(raw_scheduler.pop("virtual_slots", None) or {})
    # t2156/R1c: `units.scheduler.health_bridges` e lista de pontes (uma por maquina de
    # GPU). Tambem tem de sair antes do `_build` (que reprova chave desconhecida).
    raw_bridges = raw_scheduler.pop("health_bridges", None) or []
    cfg = _build(UnitsCfg, raw)
    cfg.policy = _build(UnitModePolicy, raw_policy)
    cfg.admission = _build(AdmissionCfg, admission)
    cfg.actuator = _actuator(raw_actuator, backends)
    cfg.on_demand = _on_demand_block(raw_on_demand)
    cfg.load_switch = _build(LoadSwitchCfg, raw_load_switch)
    cfg.traffic = _build(TrafficCfg, raw_traffic)
    cfg.traffic.profiles = [_build(TrafficProfileCfg, p) for p in raw_traffic_profiles]
    if not isinstance(cfg.modular, dict):
        raise ValueError("units.modular: deve ser um mapa")
    cfg.handoff = _build(HandoffV4Cfg, handoff)
    cfg.scheduler = _build(SchedulerCfg, raw_scheduler)
    cfg.scheduler.vault = _build(VaultCfg, raw_vault)
    cfg.scheduler.vault.index = _build(VaultIndexCfg, raw_vault_index)
    cfg.scheduler.vault.cold = _vault_cold(raw_vault_cold)
    cfg.scheduler.vault.retention = _vault_retention(raw_vault_retention)
    cfg.scheduler.vault.pool = _build(VaultPoolCfg, raw_vault_pool)
    cfg.scheduler.vault.value = _build(VaultValueCfg, raw_vault_value)
    cfg.scheduler.virtual_slots = _build(VirtSlotsCfg, raw_virt)
    cfg.scheduler.health_bridges = _health_bridges(raw_bridges, backends)
    if cfg.scheduler.vault.max_bytes < 0 or cfg.scheduler.vault.ttl_s < 0:
        raise ValueError("units.scheduler.vault: max_bytes/ttl_s nao podem ser negativos")
    if cfg.scheduler.vault.sweep_s <= 0:
        raise ValueError("units.scheduler.vault: sweep_s deve ser > 0")
    # t2503/F-298: o orcamento do tmpfs num lugar so' (sugestao #7 da t2501). `tmpfs_bytes`
    # > 0 = declarado: cofre + sessoes low + folga do handoff tem de caber no /kvslots.
    if (cfg.scheduler.vault.tmpfs_bytes < 0
            or cfg.scheduler.vault.handoff_slack_bytes < 0
            or cfg.scheduler.vault.min_free_bytes < 0):
        raise ValueError("units.scheduler.vault: tmpfs_bytes/handoff_slack_bytes/min_free_bytes "
                         "nao podem ser negativos")
    if cfg.scheduler.vault.index.max_rows <= 0:
        raise ValueError("units.scheduler.vault.index.max_rows deve ser > 0")
    # t2509 #4: carencia da poda de orfaos (0 = automatico: 300 s com o indice ligado).
    grace = cfg.scheduler.vault.index.orphan_grace_s
    if type(grace) not in (int, float) or not math.isfinite(grace) or grace < 0:
        raise ValueError("units.scheduler.vault.index.orphan_grace_s deve ser >= 0 e finito")
    # t2616/C8: teto/intervalo do checkpoint pos-turno por produto. Um produto com blob grande
    # (Inkling 131k = 2,4-4,6 GiB) sem teto enche o tmpfs compartilhado em poucos turnos.
    for produto, entry in dict(getattr(cfg.scheduler, "checkpoint_limits", None) or {}).items():
        if isinstance(raw_products, dict) and raw_products and produto not in raw_products:
            raise ValueError(f"units.scheduler.checkpoint_limits: produto desconhecido {produto!r}")
        if not isinstance(entry, dict):
            raise ValueError(f"units.scheduler.checkpoint_limits.{produto}: deve ser um mapa "
                             f"com max_bytes/min_interval_s")
        teto = entry.get("max_bytes", 0)
        intervalo = entry.get("min_interval_s", 0)
        if type(teto) is not int or teto < 0:
            raise ValueError(f"units.scheduler.checkpoint_limits.{produto}.max_bytes: "
                             f"inteiro >= 0")
        if type(intervalo) not in (int, float) or not math.isfinite(float(intervalo)) or intervalo < 0:
            raise ValueError(f"units.scheduler.checkpoint_limits.{produto}.min_interval_s: "
                             f">= 0 e finito")

    virt = cfg.scheduler.virtual_slots
    if virt.host_cap_bytes < 0 or virt.restore_mbps < 0 or virt.save_mbps < 0:
        raise ValueError("units.scheduler.virtual_slots: host_cap_bytes/MBps nao podem ser negativos")
    if virt.max_park_bytes < 0:
        raise ValueError("units.scheduler.virtual_slots: max_park_bytes nao pode ser negativo")
    # t2616/C7: forma do blob e teto do park **por produto**. Produto desconhecido e' erro de
    # config (um typo aqui devolveria em silencio o modelo do 35B — exatamente o defeito que a
    # correcao fecha); valores negativos idem.
    for produto, entry in dict(getattr(virt, "kv_bytes_products", None) or {}).items():
        if isinstance(raw_products, dict) and raw_products and produto not in raw_products:
            raise ValueError(f"units.scheduler.virtual_slots.kv_bytes_products: produto "
                             f"desconhecido {produto!r}")
        if not isinstance(entry, dict):
            raise ValueError(f"units.scheduler.virtual_slots.kv_bytes_products.{produto}: "
                             f"deve ser um mapa com base_bytes/bytes_per_token")
        for campo in ("base_bytes", "bytes_per_token", "draft_bytes"):
            valor = entry.get(campo, 0)
            if type(valor) is not int or valor < 0:
                raise ValueError(f"units.scheduler.virtual_slots.kv_bytes_products.{produto}."
                                 f"{campo}: deve ser inteiro >= 0")
        if not int(entry.get("base_bytes", 0) or 0) and not int(entry.get("bytes_per_token", 0) or 0):
            raise ValueError(f"units.scheduler.virtual_slots.kv_bytes_products.{produto}: "
                             f"base_bytes e bytes_per_token zerados nao descrevem nada")
    for produto, teto in dict(getattr(virt, "max_park_bytes_products", None) or {}).items():
        if isinstance(raw_products, dict) and raw_products and produto not in raw_products:
            raise ValueError(f"units.scheduler.virtual_slots.max_park_bytes_products: produto "
                             f"desconhecido {produto!r}")
        if type(teto) is not int or teto < 0:
            raise ValueError(f"units.scheduler.virtual_slots.max_park_bytes_products.{produto}: "
                             f"deve ser inteiro >= 0")
    if virt.kv_bytes_per_token < 0:
        raise ValueError("units.scheduler.virtual_slots: kv_bytes_per_token nao pode ser negativo")
    if virt.min_park_tokens < 0:
        raise ValueError("units.scheduler.virtual_slots: min_park_tokens nao pode ser negativo")
    # t2446/F-148: os prazos da reconciliacao do boot (0 = desligado).
    for campo in ("reconcile_timeout_s", "boot_timeout_s"):
        valor = getattr(virt, campo)
        if type(valor) not in (int, float) or not math.isfinite(valor) or valor < 0:
            raise ValueError(f"units.scheduler.virtual_slots.{campo} deve ser >= 0 e finito")
    # t2460/F-151: paralelismo da reconciliacao (rollback do lote: `false` = laco antigo).
    if type(virt.reconcile_parallel) is not bool:
        raise ValueError("units.scheduler.virtual_slots.reconcile_parallel deve ser booleano")
    # F-687/t2835: teto da espera por vitima ocupada e o intervalo entre tentativas.
    for campo in ("victim_wait_s", "victim_wait_retry_s"):
        valor = getattr(virt, campo)
        if type(valor) not in (int, float) or not math.isfinite(valor) or valor < 0:
            raise ValueError(f"units.scheduler.virtual_slots.{campo} deve ser >= 0 e finito")
    if virt.victim_wait_s > 3600:
        raise ValueError("units.scheduler.virtual_slots.victim_wait_s deve ser <= 3600")
    if virt.victim_wait_s > 0 and virt.victim_wait_retry_s <= 0:
        raise ValueError("units.scheduler.virtual_slots.victim_wait_retry_s deve ser > 0 "
                         "quando victim_wait_s > 0")
    if virt.profile and virt.profile not in ("amd_pair", "3090", "mi50", "cross"):
        raise ValueError("units.scheduler.virtual_slots: profile deve ser amd_pair|3090|mi50|cross")
    # t2314: escopo do canario (so estas placas/produtos). Lista vazia = todas.
    for campo in ("backends", "products"):
        valor = getattr(virt, campo, None)
        if not isinstance(valor, list) or any(not isinstance(v, str) or not v for v in valor):
            raise ValueError(f"units.scheduler.virtual_slots.{campo}: deve ser lista de nomes")
    fora = sorted(set(virt.backends) - set(backends)) if virt.backends else []
    if fora:
        raise ValueError(f"units.scheduler.virtual_slots.backends: placa desconhecida {fora}")
    if not isinstance(raw_per_product, dict):
        raise ValueError("units.handoff.per_product: deve ser um mapa")
    cfg.handoff.per_product = {
        prod: _build(ProductContractCfg, dict(pc or {}))
        for prod, pc in raw_per_product.items()
    }
    for prod, pc in cfg.handoff.per_product.items():
        cap = pc.handoff_max_tokens
        if type(cap) is not int or cap < 0 or (cap and cap < cfg.handoff.min_tokens):
            raise ValueError(f"units.handoff.per_product.{prod}.handoff_max_tokens: "
                             "deve ser 0 ou inteiro >= units.handoff.min_tokens")
    if not isinstance(raw_units, dict) or not isinstance(raw_modes, dict) \
            or not isinstance(raw_products, dict):
        raise ValueError("units: units/modes/products devem ser mapas")
    cfg.units = {name: _build(UnitCfg, dict(u or {})) for name, u in raw_units.items()}
    for name, u in cfg.units.items():
        if not name:
            raise ValueError("units: nome de unidade vazio")
        if u.arch not in ("cuda", "hip"):
            raise ValueError(f"units: unidade {name} com arch fora de cuda/hip")
        if u.vram_gib < 0:
            raise ValueError(f"units: unidade {name} com vram_gib negativo")
        if u.thermal_power_cap_w < 0 or u.thermal_sclk_mhz < 0:
            raise ValueError(f"units: unidade {name} com parametro termico negativo")
        if u.rpc not in ("", "server", "client"):
            raise ValueError(f"units: unidade {name} com rpc fora de server/client")
    cfg.products = {name: _build(ProductCfg, dict(p or {})) for name, p in raw_products.items()}
    for name, p in cfg.products.items():
        unknown = set(p.prefer) - set(cfg.units)
        if unknown:
            raise ValueError(f"units.products.{name}: unidade desconhecida {sorted(unknown)}")
        if p.ctx_min < 0:
            raise ValueError(f"units.products.{name}: ctx_min negativo")
        # t2616/C13: presets de ctx POR SLOT declarados pelo produto (lista de inteiros > 0).
        if any(type(v) is not int or v <= 0 for v in p.ctx_presets):
            raise ValueError(f"units.products.{name}.ctx_presets: lista de inteiros > 0")
        # F-421/t2523: o fallback de produto so' aponta para produto DECLARADO e diferente de
        # si (um alias do 35b caindo no 27b). Cadeia/laco ficaria implicito aqui: o fallback
        # vale UM passo, na admissao, e nao troca setup.
        invalidos = sorted(set(p.fallback_products) - set(cfg.products))
        if invalidos:
            raise ValueError(f"units.products.{name}.fallback_products: produto "
                             f"desconhecido {invalidos}")
        if name in p.fallback_products:
            raise ValueError(f"units.products.{name}.fallback_products: nao pode apontar "
                             f"para o proprio produto")
        # t2839: degrau de contexto do MESMO alias (`preset_overflow`). Um passo so', como o
        # fallback: o produto alvo nao pode ter degrau proprio (cadeia implicita) e tem de
        # comportar o pedido que dispara a escalada (`ctx_presets`/`ctx_min` do alvo).
        ov = p.preset_overflow
        if ov is not None:
            if not isinstance(ov, dict):
                raise ValueError(f"units.products.{name}.preset_overflow: mapa esperado")
            extra_keys = set(ov) - {"above_tokens", "product"}
            if extra_keys:
                raise ValueError(f"units.products.{name}.preset_overflow: chaves "
                                 f"desconhecidas {sorted(extra_keys)}")
            if type(ov.get("above_tokens")) is not int or ov["above_tokens"] <= 0:
                raise ValueError(f"units.products.{name}.preset_overflow.above_tokens: "
                                 f"inteiro > 0")
            target = str(ov.get("product") or "")
            if not target:
                raise ValueError(f"units.products.{name}.preset_overflow.product: vazio")
            if target == name:
                raise ValueError(f"units.products.{name}.preset_overflow.product: nao pode "
                                 f"apontar para o proprio produto")
            if target not in cfg.products:
                raise ValueError(f"units.products.{name}.preset_overflow.product: produto "
                                 f"nao declarado {target}")
            if cfg.products[target].preset_overflow is not None:
                raise ValueError(f"units.products.{name}.preset_overflow: o alvo {target} "
                                 f"tem degrau proprio (vale UM passo)")
            maior_preset = max(list(p.ctx_presets or []) + [p.ctx_min])
            if ov["above_tokens"] < maior_preset:
                raise ValueError(f"units.products.{name}.preset_overflow.above_tokens: "
                                 f"{ov['above_tokens']} abaixo do preset padrao declarado "
                                 f"{maior_preset}")
            alvo_maior = max(list(cfg.products[target].ctx_presets or [])
                             + [cfg.products[target].ctx_min])
            if alvo_maior < ov["above_tokens"]:
                raise ValueError(f"units.products.{name}.preset_overflow: o preset do alvo "
                                 f"{target} ({alvo_maior}) nao comporta o limiar "
                                 f"{ov['above_tokens']}")
    cfg.modes = {}
    for name, m in raw_modes.items():
        if not isinstance(m, dict):
            raise ValueError(f"units.modes.{name}: deve ser um mapa")
        m = dict(m)
        raw_placements = m.pop("placements", None) or []
        mode = _build(ParkModeCfg, m)
        if not str(name).strip():
            raise ValueError("units: nome de modo vazio")
        mode.placements = [_placement(p, name, cfg.units) for p in raw_placements]
        if not mode.placements:
            raise ValueError(f"units.modes.{name}: sem placements")
        cfg.modes[name] = mode
    if cfg.enabled and not cfg.units:
        raise ValueError("units: enabled sem unidades")
    if cfg.modes and cfg.default_mode not in cfg.modes:
        raise ValueError(f"units: default_mode {cfg.default_mode} desconhecido")
    for name, mode in cfg.modes.items():
        backends_in_mode: dict[str, tuple[str, str]] = {}
        for p in mode.placements:
            if p.backend not in backends:
                raise ValueError(f"units.modes.{name}: backend inexistente {p.backend}")
            if p.product not in cfg.products:
                raise ValueError(f"units.modes.{name}: produto {p.product} nao declarado em units.products")
            # O mesmo backend pode servir dois produtos no mesmo modo (o `mi50-router` de hoje:
            # m27/m35). A troca e por produto da UNIDADE; o que nao pode e dois produtos sem
            # `model` distinto (o pool nao teria como pedir o modelo certo ao router).
            prev = backends_in_mode.get(p.backend)
            if prev and prev[1] != p.product and (not prev[0] or not p.model or prev[0] == p.model):
                raise ValueError(f"units.modes.{name}: backend {p.backend} em dois produtos "
                                 f"({prev[1]}, {p.product}) sem `model` distinto")
            backends_in_mode[p.backend] = (p.model, p.product)
            if p.ctx and p.ctx < cfg.products[p.product].ctx_min:
                raise ValueError(f"units.modes.{name}: {p.backend} abaixo do ctx minimo de {p.product}")
            # t2616/C13: `ctx_min` baixo num produto com varios presets (Inkling 16k nas AMD e
            # 131k na 3090) deixa de garantir o piso no boot. Com `ctx_presets` declarado, o
            # ctx do placement tem de ser um DELES: preset que promete ctx que a engine nao
            # entrega (`board_accepts`/`endpoint_facts` usam este numero) reprova aqui.
            presets = list(getattr(cfg.products[p.product], "ctx_presets", ()) or ())
            if presets and int(p.ctx or 0) not in presets:
                raise ValueError(f"units.modes.{name}: {p.backend} com ctx {p.ctx} fora dos "
                                 f"presets de {p.product} {sorted(presets)}")
            if presets and not p.ctx:
                raise ValueError(f"units.modes.{name}: {p.backend} sem ctx declarado e "
                                 f"products.{p.product}.ctx_presets exige um de {sorted(presets)}")
        if mode.block:
            seen: dict[str, str] = {}
            for p in mode.placements:
                for unit in p.units:
                    if unit in seen and seen[unit] != p.backend:
                        raise ValueError(f"units.modes.{name}: bloco exclusivo com duas unidades "
                                         f"({seen[unit]}, {p.backend}) em {unit}")
                    seen[unit] = p.backend
        else:
            for unit in cfg.units:
                same = [p for p in mode.placements if unit in p.units]
                if len(same) > 1 and not cfg.units[unit].shared:
                    raise ValueError(f"units.modes.{name}: unidade {unit} com {len(same)} placements "
                                     f"e sem `shared: true`")
    # unidade compartilhada existe para trocar de produto: precisa de >= 2 placements num modo
    for unit, ucfg in cfg.units.items():
        if ucfg.shared and cfg.modes and not any(
                len([p for p in m.placements if unit in p.units]) > 1 for m in cfg.modes.values()):
            raise ValueError(f"units: unidade {unit} e `shared` mas nenhum modo tem mais de um produto nela")
    a = cfg.admission
    if a.mem_floor_mib < 0 or a.sample_ttl_s < 0:
        raise ValueError("units.admission: limites negativos")
    if not 0 < a.cpu_load_max <= 1:
        raise ValueError("units.admission: cpu_load_max deve estar em (0, 1]")
    # t2160: nivel de sclk e uma lista de rotulos nao vazios (ids de `pp_dpm_sclk`).
    lv = cfg.scheduler.rx_thermal_sclk_levels
    if not isinstance(lv, list) or not lv or any(not str(x).strip() or "," in str(x) for x in lv):
        raise ValueError("units.scheduler.rx_thermal_sclk_levels: lista de niveis nao vazios")
    unknown = set(a.offload_backends) - backends
    if unknown:
        raise ValueError(f"units.admission: backend desconhecido {sorted(unknown)}")
    if a.enabled and not (a.offload_backends or any(
            p.offload for m in cfg.modes.values() for p in m.placements)):
        raise ValueError("units.admission: enabled sem nenhum backend/placement de offload")
    h = cfg.handoff
    if h.min_tokens < 0 or h.timeout_s <= 0:
        raise ValueError("units.handoff: min_tokens>=0 e timeout_s>0")
    if h.enabled:
        for f in ("family", "kv_layout", "cache_type_k", "cache_type_v"):
            if not getattr(h, f):
                raise ValueError(f"units.handoff: {f} obrigatorio")
        if h.state_version < 1:
            raise ValueError("units.handoff: state_version >= 1")
        # t2415: lista de versoes aceitas (vazia = so `state_version`)
        _validate_versions(h.state_versions_aceitos, "units.handoff.state_versions_aceitos")
    for prod, pc in h.per_product.items():
        if cfg.products and prod not in cfg.products:
            raise ValueError(f"units.handoff.per_product: produto desconhecido {prod}")
        for f in ("family", "kv_layout", "cache_type_k", "cache_type_v"):
            if not getattr(pc, f):
                raise ValueError(f"units.handoff.per_product.{prod}: {f} obrigatorio")
        if pc.state_version < 1:
            raise ValueError(f"units.handoff.per_product.{prod}: state_version >= 1")
        _validate_versions(pc.state_versions_aceitos,
                           f"units.handoff.per_product.{prod}.state_versions_aceitos")
    sc = cfg.scheduler
    if (not isinstance(sc.gpu_queue_sources, dict)
            or any(u not in cfg.units or not isinstance(b, str) or not b
                   for u, b in sc.gpu_queue_sources.items())):
        raise ValueError("units.scheduler.gpu_queue_sources: unidade/placa invalida")
    if sc.gpu_window_restore_s < 0 or sc.gpu_window_unknown_retry_s < 1:
        raise ValueError("units.scheduler: tempos gpu_window invalidos")
    if not 0 <= sc.gpu_window_poll_s <= 5:
        raise ValueError("units.scheduler.gpu_window_poll_s deve estar em [0, 5] s")
    # t2318: failover/volta sob demanda (adendo do dono). 0 desliga a espera do pedido
    # (volta a responder 503 na hora) mas nunca o registro de demanda.
    if not 0 <= sc.gpu_window_demand_hold_s <= 600:
        raise ValueError("units.scheduler.gpu_window_demand_hold_s deve estar em [0, 600] s")
    if not 0 <= sc.gpu_window_idle_return_s <= 86400:
        raise ValueError("units.scheduler.gpu_window_idle_return_s deve estar em [0, 86400] s")
    if not isinstance(sc.gpu_window_products, dict):
        raise ValueError("units.scheduler.gpu_window_products: mapa esperado")
    for product, rule in sc.gpu_window_products.items():
        if product not in cfg.products or not isinstance(rule, dict) or set(rule) - {
            "enabled", "priority", "min_ctx", "min_np", "allow_displace", "np_floor"
        }:
            raise ValueError("units.scheduler.gpu_window_products: regra invalida")
        if rule.get("np_floor", "declared") not in ("declared", "configured"):
            raise ValueError(f"gpu_window_products.{product}.np_floor: declared|configured")
        for key in ("priority", "min_ctx", "min_np"):
            if key in rule and (type(rule[key]) is not int or rule[key] < 0):
                raise ValueError(f"gpu_window_products.{product}.{key}: inteiro >= 0")
        for key in ("enabled", "allow_displace"):
            if key in rule and type(rule[key]) is not bool:
                raise ValueError(f"gpu_window_products.{product}.{key}: booleano esperado")
    if sc.max_queue_depth < 1:
        raise ValueError("units.scheduler: max_queue_depth >= 1")
    if sc.interactive_timeout_s <= 0 or sc.batch_timeout_s <= 0:
        raise ValueError("units.scheduler: timeouts devem ser positivos")
    if sc.max_consecutive_interactive < 1:
        raise ValueError("units.scheduler: max_consecutive_interactive >= 1")
    if sc.request_id_ttl_s <= 0:
        raise ValueError("units.scheduler: request_id_ttl_s deve ser positivo")
    if sc.request_id_max_entries < 1:
        raise ValueError("units.scheduler: request_id_max_entries >= 1")
    if sc.gpu_vram_min_gib < 0:
        raise ValueError("units.scheduler: gpu_vram_min_gib negativo")
    if sc.health_bridge_url:
        if not sc.health_bridge_url.startswith(("http://", "https://")):
            raise ValueError("units.scheduler.health_bridge_url deve ser http(s)://")
        if sc.health_bridge_timeout_s <= 0:
            raise ValueError("units.scheduler.health_bridge_timeout_s deve ser positivo")
        if sc.health_bridge_max_age_s < 0:
            raise ValueError("units.scheduler.health_bridge_max_age_s negativo")
        # t2413/F-086: histerese do coletor na forma antiga (uma ponte).
        if type(sc.health_bridge_absent_after) is not int or sc.health_bridge_absent_after < 1:
            raise ValueError("units.scheduler.health_bridge_absent_after deve ser inteiro >= 1")
        if sc.health_bridge_absent_hold_s < 0:
            raise ValueError("units.scheduler.health_bridge_absent_hold_s negativo")
        unknown_bridge = set(sc.health_bridge_engines) - backends
        if unknown_bridge:
            raise ValueError(
                f"units.scheduler.health_bridge_engines: backend desconhecido {sorted(unknown_bridge)}")
        if any(not str(v).strip() for v in sc.health_bridge_engines.values()):
            raise ValueError("units.scheduler.health_bridge_engines: unit vazia")
    elif sc.health_bridge_engines:
        raise ValueError("units.scheduler.health_bridge_engines exige health_bridge_url")
    if sc.health_bridges and sc.health_bridge_url:
        raise ValueError("units.scheduler: use `health_bridges` OU `health_bridge_url` "
                         "(as duas formas juntas deixam ambiguo qual ponte vale)")
    if type(sc.qwen4_pressure_balance) is not bool:
        raise ValueError("units.scheduler.qwen4_pressure_balance deve ser booleano")
    if type(sc.qwen4_observed_decode) is not bool:
        raise ValueError("units.scheduler.qwen4_observed_decode deve ser booleano")
    for f in ("qwen4_spillover_wait_s", "qwen4_affinity_idle_s", "qwen4_affinity_hysteresis_s",
              "qwen4_agentic_queue_s"):
        v = getattr(sc, f)
        if type(v) not in (int, float) or not math.isfinite(v) or v < 0:
            raise ValueError(f"units.scheduler.{f} deve ser finito e nao negativo")
    if sc.qwen4_agentic_queue_s > 900:
        raise ValueError("units.scheduler.qwen4_agentic_queue_s deve ser <= 900")
    for f in ("batch_max_wait_boost_s", "migration_saturation_wait_s",
              "rx_thermal_power_cap_w", "rx_thermal_sclk_mhz"):
        if getattr(sc, f) < 0:
            raise ValueError(f"units.scheduler: {f} negativo")
    for f in ("mode_min_s", "mode_dwell_s", "mode_switch_timeout_s", "drain_timeout_s",
              "mode_fail_backoff_s", "eval_interval_s"):
        if getattr(cfg, f) < 0:
            raise ValueError(f"units: {f} negativo")
    if cfg.eval_interval_s <= 0:
        raise ValueError("units: eval_interval_s deve ser positivo")
    for f in ("drain_timeout_s", "switch_timeout_s", "fail_backoff_s", "eval_interval_s"):
        if getattr(cfg.policy, f) < 0:
            raise ValueError(f"units.policy: {f} negativo")
    _on_demand(cfg)
    _load_switch(cfg)
    _traffic(cfg)
    _modular(cfg)
    return cfg


def _vault_cold_tiers(raw: Any) -> list[VaultColdTierCfg]:
    """t2728: `units.scheduler.vault.cold.tiers` — a cascata do cofre frio.

    Cada nivel e' um filesystem (`dir`) com teto proprio (`cap_bytes`) e, opcionalmente, um
    **piso de espaco livre** (`min_free_bytes`): abaixo do piso o cofre recusa escrever ali
    e cai no proximo nivel (o `ssd2` divide o pool com `/data/models`). Validado mesmo com a
    flag OFF, como o resto do bloco.
    """
    if raw is None:
        return []
    if not isinstance(raw, (list, tuple)):
        raise ValueError("units.scheduler.vault.cold.tiers deve ser uma lista")
    out: list[VaultColdTierCfg] = []
    vistos: set[str] = set()
    for i, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ValueError(f"units.scheduler.vault.cold.tiers[{i}]: mapa esperado")
        tier = _build(VaultColdTierCfg, dict(item))
        tier.dir = str(tier.dir or "").strip()
        if not tier.dir:
            raise ValueError(f"units.scheduler.vault.cold.tiers[{i}]: `dir` obrigatorio")
        # POSIX absoluto: a config e' validada tambem numa estacao Windows (suite nos dois
        # sistemas) e o diretorio e' do control-host.
        if not (Path(tier.dir).is_absolute() or tier.dir.startswith("/")):
            raise ValueError(f"units.scheduler.vault.cold.tiers[{i}]: `dir` deve ser absoluto")
        if tier.dir in vistos:
            raise ValueError(f"units.scheduler.vault.cold.tiers[{i}]: `dir` repetido {tier.dir}")
        vistos.add(tier.dir)
        if not isinstance(tier.cap_bytes, int) or tier.cap_bytes < 0:
            raise ValueError(f"units.scheduler.vault.cold.tiers[{i}]: cap_bytes >= 0")
        if not isinstance(tier.min_free_bytes, int) or tier.min_free_bytes < 0:
            raise ValueError(f"units.scheduler.vault.cold.tiers[{i}]: min_free_bytes >= 0")
        out.append(tier)
    return out


def _vault_cold(raw: dict[str, Any]) -> VaultColdCfg:
    """t2503/F-298: bloco `units.scheduler.vault.cold` (plugin de rebaixamento).

    Validado mesmo com a flag OFF (a config viva nao pode ganhar um bloco que so' quebra
    quando alguem liga a flag — mesma regra do resto do arquivo).

    t2728: com `tiers` declarado o bloco vira **cascata** e `dir`/`cap_bytes` passam a ser
    derivados do nivel 0 (declarar os dois em conflito e' erro: a config nao pode ter duas
    verdades sobre onde o nivel primario mora). Sem `tiers`, nada muda (1 nivel).
    """
    raw = dict(raw or {})
    raw_tiers = raw.pop("tiers", None)
    declarou_dir = "dir" in raw
    declarou_cap = "cap_bytes" in raw
    cfg = _build(VaultColdCfg, raw)
    cfg.tiers = _vault_cold_tiers(raw_tiers)
    if cfg.tiers:
        primeiro = cfg.tiers[0]
        if declarou_dir and str(cfg.dir).strip() and str(cfg.dir).strip() != primeiro.dir:
            raise ValueError("units.scheduler.vault.cold: `dir` conflita com tiers[0].dir "
                             "(declare so' um dos dois)")
        if declarou_cap and int(cfg.cap_bytes) != int(primeiro.cap_bytes):
            raise ValueError("units.scheduler.vault.cold: `cap_bytes` conflita com "
                             "tiers[0].cap_bytes (declare so' um dos dois)")
        cfg.dir = primeiro.dir
        cfg.cap_bytes = int(primeiro.cap_bytes)
    if cfg.cap_bytes < 0 or cfg.ttl_s < 0:
        raise ValueError("units.scheduler.vault.cold: cap_bytes/ttl_s nao podem ser negativos")
    if cfg.enabled and not str(cfg.dir).strip():
        raise ValueError("units.scheduler.vault.cold: enabled exige `dir`")
    # t2716 (P1 da auditoria TRT-LLM): os botoes do tier frio operacional. Validados com a
    # flag OFF, como o resto do bloco.
    if type(cfg.io_threads) is not int or not 1 <= cfg.io_threads <= 32:
        raise ValueError("units.scheduler.vault.cold.io_threads deve ser inteiro de 1 a 32")
    fracao = cfg.protected_copy_fraction
    if type(fracao) not in (int, float) or not math.isfinite(float(fracao)) \
            or not 0.0 <= float(fracao) <= 1.0:
        raise ValueError("units.scheduler.vault.cold.protected_copy_fraction deve estar em 0..1")
    prioridade = cfg.offload_min_priority
    if type(prioridade) not in (int, float) or not math.isfinite(float(prioridade)) \
            or not 0.0 <= float(prioridade) <= 100.0:
        raise ValueError("units.scheduler.vault.cold.offload_min_priority deve estar em 0..100")
    prazo = cfg.promote_timeout_s
    if type(prazo) not in (int, float) or not math.isfinite(float(prazo)) or prazo < 0:
        raise ValueError("units.scheduler.vault.cold.promote_timeout_s deve ser >= 0 e finito")
    # t2749: o gate de fila. `max_inflight` = teto de reservas de escrita em voo (0 = sem
    # teto, comportamento da t2741) e o par `prefetch_on_wait`/`prefetch_wait_s` do disparo
    # por espera real. Validados com a flag OFF, como o resto do bloco.
    if type(cfg.max_inflight) is not int or not 0 <= cfg.max_inflight <= 1024:
        raise ValueError("units.scheduler.vault.cold.max_inflight deve ser inteiro de 0 a 1024 "
                         "(0 = sem teto)")
    espera = cfg.prefetch_wait_s
    if type(espera) not in (int, float) or not math.isfinite(float(espera)) or espera < 0:
        raise ValueError("units.scheduler.vault.cold.prefetch_wait_s deve ser >= 0 e finito")
    # t2720: a releitura independente precisa do digest da copia para ter contra o que
    # comparar; com `verify_async: false` ela seria um no-op silencioso.
    if cfg.verify_reread and not cfg.verify_async:
        raise ValueError("units.scheduler.vault.cold.verify_reread exige verify_async: true "
                         "(sem digest da copia nao ha o que reler)")
    # t2734/P2: o codec do frio. Validado com a flag OFF, como o resto do bloco: uma tag
    # errada nao pode aparecer so' quando alguem liga `enabled`.
    codec = str(cfg.codec or "none").strip().lower()
    if codec not in ("none", "tq2", "tq3", "tq4", "tq5"):
        raise ValueError("units.scheduler.vault.cold.codec deve ser none|tq2|tq3|tq4|tq5 "
                         "(recebido %r)" % (cfg.codec,))
    cfg.codec = codec
    if type(cfg.codec_dim) is not int or cfg.codec_dim not in (64, 128):
        raise ValueError("units.scheduler.vault.cold.codec_dim: 64 ou 128 (e' o head_dim "
                         "com codebook congelado)")
    if type(cfg.codec_seed) is not int or cfg.codec_seed < 0:
        raise ValueError("units.scheduler.vault.cold.codec_seed deve ser inteiro >= 0")
    for nome in ("codec_first_n", "codec_last_n"):
        valor = getattr(cfg, nome)
        if type(valor) is not int or valor < 0:
            raise ValueError("units.scheduler.vault.cold.%s deve ser inteiro >= 0" % nome)
    # t2735/P2b: blocos protegidos e codec do estado recorrente
    blocos = cfg.codec_verbatim_blocks
    if blocos is None:
        cfg.codec_verbatim_blocks = []
    elif not isinstance(blocos, (list, tuple)):
        raise ValueError("units.scheduler.vault.cold.codec_verbatim_blocks deve ser lista "
                         "de 'camada:which' ou 'stream:camada:which'")
    else:
        # `config` so' conhece a si mesmo (regra de fronteira do repo): o parser de verdade
        # vive no `coldcodec`, aqui so' a forma ("camada:k|v" ou "stream:camada:which").
        for item in blocos:
            partes = str(item).strip().lower().split(":")
            try:
                if len(partes) == 3:
                    int(partes[0]), int(partes[1])
                    if partes[2] not in ("k", "v"):
                        raise ValueError(partes[2])
                elif len(partes) == 2:
                    int(partes[0])
                    if partes[1] not in ("k", "v"):
                        raise ValueError(partes[1])
                elif len(partes) != 1:
                    raise ValueError(item)
                else:
                    int(partes[0])
            except (TypeError, ValueError):
                raise ValueError(
                    "units.scheduler.vault.cold.codec_verbatim_blocks: %r invalido "
                    "(use 'camada:k|v' ou 'stream:camada:which')" % (item,)) from None
        cfg.codec_verbatim_blocks = [str(x) for x in blocos]
    recorrente = str(cfg.codec_recurrent or "none").strip().lower()
    if recorrente not in ("none", "bf16"):
        raise ValueError("units.scheduler.vault.cold.codec_recurrent deve ser none|bf16 "
                         "(recebido %r)" % (cfg.codec_recurrent,))
    cfg.codec_recurrent = recorrente
    # t2759: `codec: none` + `codec_recurrent: bf16` e' **valido** — e' o envelope cru (codec
    # id 0) do `coldcodec`: as linhas q8_0 do store atravessam verbatim e o envelope existe
    # so' para levar o recorrente em bf16. A t2753 mediu 2,491x no blob do 35B (contra 1,664x
    # do corte puro) com `Δlp` -0,073 nat, KLD p1 0,012, top-1 8/8 e ponto fixo em 1/4/16
    # voltas. Antes da t2759 esta combinacao era recusada por falta do envelope cru.
    # Rollback = `codec_recurrent: none` (a mesma chave).
    checkpoints = str(getattr(cfg, "codec_checkpoints", "all") or "all").strip().lower()
    if checkpoints not in ("all", "last"):
        raise ValueError("units.scheduler.vault.cold.codec_checkpoints deve ser all|last "
                         "(recebido %r)" % (cfg.codec_checkpoints,))
    cfg.codec_checkpoints = checkpoints
    # t2741: `last` com `codec: none` e' VALIDO — o corte e' o apendice `SCKP` (bytes) e o
    # `trim_checkpoints` reescreve a copia crua sem tocar no estado (t2738 §2.2). E' a
    # combinacao que o dono escolheu: 30 % do blob **sem** codec lossy nas linhas, porque o
    # `tq3` compoe erro a partir da 4a volta (t2738 §3.2/§5).
    return cfg


def _vault_retention(raw: dict[str, Any]) -> VaultRetentionCfg:
    """t2716 #4: bloco `units.scheduler.vault.retention` (retencao quente kvq-ready).

    Validado com `enabled: false`: a config viva nao ganha bloco que so' quebra quando
    alguem liga a flag (mesma regra do `cold` e do `index`).
    """
    cfg = _build(VaultRetentionCfg, raw)
    if type(cfg.long_session_tokens) is not int or cfg.long_session_tokens < 0:
        raise ValueError("units.scheduler.vault.retention.long_session_tokens: inteiro >= 0")
    if type(cfg.max_long_sessions) is not int or cfg.max_long_sessions < 0:
        raise ValueError("units.scheduler.vault.retention.max_long_sessions: inteiro >= 0")
    if type(cfg.min_turns) is not int or cfg.min_turns < 0:
        raise ValueError("units.scheduler.vault.retention.min_turns: inteiro >= 0")
    for campo in ("hit_window_s",):
        valor = getattr(cfg, campo)
        if type(valor) not in (int, float) or not math.isfinite(float(valor)) or valor < 0:
            raise ValueError(f"units.scheduler.vault.retention.{campo}: >= 0 e finito")
    return cfg


def _kv_value_settings(settings: Settings) -> None:
    """t2638/F-516b: as duas chaves novas do shadow de valor, validadas no parser.

    `kv_value_probe_bytes` e' um teto SINTETICO: inteiro >= 0 (0 = desligado). Valores
    fracionarios ou negativos seriam lidos como "quase zero" ou como teto infinito — os
    dois silenciosos. `kv_value_prefill_tps` aceita escalar (compatibilidade) ou mapa
    `produto -> tok/s`: no mapa, chave nao vazia e valor finito > 0, senao o `custo_frio`
    do score vira 0/inf sem ninguem perceber (o shadow e' observacao, nao pode mentir).
    """
    probe = settings.kv_value_probe_bytes
    if type(probe) is not int or probe < 0:
        raise ValueError("settings.kv_value_probe_bytes deve ser inteiro >= 0 "
                         "(0 = teto sintetico desligado)")
    tps = settings.kv_value_prefill_tps
    if isinstance(tps, dict):
        if not tps:
            raise ValueError("settings.kv_value_prefill_tps: mapa vazio; use 0 para o default")
        for produto, valor in tps.items():
            if not isinstance(produto, str) or not produto.strip():
                raise ValueError(f"settings.kv_value_prefill_tps: produto invalido {produto!r}")
            if (type(valor) not in (int, float) or not math.isfinite(valor) or valor <= 0):
                raise ValueError(f"settings.kv_value_prefill_tps.{produto}: tok/s finito > 0")
        return
    if (type(tps) not in (int, float) or not math.isfinite(tps) or tps < 0):
        raise ValueError("settings.kv_value_prefill_tps deve ser numero >= 0 ou um mapa "
                         "produto -> tok/s > 0")


def _vault_budget(vault: VaultCfg, settings: Settings) -> None:
    """t2503/F-298: orcamento do tmpfs num lugar so' (sugestao #7 da t2501).

    Cofre + sessoes da faixa low + folga do handoff tem de caber no `/kvslots` — o 28 GiB
    de 32 GiB que a t2501 mediu, escrito em um lugar em vez de espalhado em tres
    comentarios. Cada valor continua no seu dono (`vault.max_bytes`,
    `low_session_max_bytes`, `handoff_slack_bytes`); este check so' soma.

    `tmpfs_bytes: 0` (default) = tamanho do mount nao declarado: a validacao fica inerte e
    o `App` confere contra o `statvfs` real na subida (avisa, nao derruba).

    t2716 #2: o orcamento e' **unico** tambem do lado das sessoes virtuais (G4b):
    `virtual_slots.host_cap_bytes` e' um teto DENTRO deste cofre (mesmo namespace de
    tmpfs), entao passar de `vault.max_bytes` promete espaco que nao existe. Acima disso a
    config **reprova quando o orcamento foi declarado** (`tmpfs_bytes > 0`); sem o tamanho
    do mount declarado o parser continua aceitando a config viva de hoje (regra de rollback
    do resto do arquivo) e quem avisa e' o `check_vault_budget` do boot, porque
    `budget_report()` publica o numero efetivo (`min`) e a violacao (`host_cap_ok`).
    """
    virt = settings.units.scheduler.virtual_slots
    if (vault.tmpfs_bytes > 0 and int(virt.host_cap_bytes or 0) > 0
            and int(virt.host_cap_bytes) > int(vault.max_bytes)):
        raise ValueError(
            "units.scheduler.virtual_slots.host_cap_bytes (%d) nao pode passar de "
            "units.scheduler.vault.max_bytes (%d): as sessoes virtuais moram no mesmo tmpfs "
            "do cofre; baixe o teto das virtuais ou suba o do cofre"
            % (virt.host_cap_bytes, vault.max_bytes))
    cold = vault.cold
    hot_dirs = {str(settings.handoff_target_dir or ''), str(settings.handoff_source_dir or '')}
    if cold.enabled:
        # t2728: a checagem vale para **todo nivel** da cascata (o nivel 0 continua sendo o
        # `dir` do bloco; com `tiers` ele e' derivado de `tiers[0].dir`).
        niveis = [str(t.dir).strip() for t in cold.tiers] or [str(cold.dir).strip()]
        for cold_dir in niveis:
            # POSIX absoluto (`/kvslots-cold/...`) vale tambem quando a config e' validada
            # numa estacao Windows (a suite roda nos dois sistemas e o diretorio e' do control-host).
            if not (Path(cold_dir).is_absolute() or cold_dir.startswith('/')):
                raise ValueError("units.scheduler.vault.cold.dir deve ser absoluto")
            if cold_dir in {d for d in hot_dirs if d}:
                raise ValueError("units.scheduler.vault.cold.dir nao pode ser o diretorio "
                                 "do cofre")
    if vault.tmpfs_bytes <= 0:
        return
    total = int(vault.max_bytes) + int(settings.low_session_max_bytes) + int(vault.handoff_slack_bytes)
    if total > int(vault.tmpfs_bytes):
        raise ValueError(
            "units.scheduler.vault: orcamento do tmpfs estourado (cofre %d + low_session %d + "
            "folga do handoff %d = %d > tmpfs_bytes %d); baixe um teto ou declare o tamanho "
            "real do /kvslots" % (vault.max_bytes, settings.low_session_max_bytes,
                                  vault.handoff_slack_bytes, total, vault.tmpfs_bytes))


def _vault_pool(vault: VaultCfg, settings: Settings) -> None:
    """t2724 #1: o orcamento **unico** por classes (`vault.pool`).

    Tres regras, na ordem em que o pool as cobra (`config/vaultpool.py::Plan.check`):

    1. forma — `classes` e' `{nome: {floor_bytes, ceiling_bytes, of}}` com nome conhecido
       (`vault`, `low_session`, `parks`, `checkpoints`), bytes >= 0 e `of` vazio ou `vault`;
    2. **teto de fatia acima do pai** — `parks`/`checkpoints` moram DENTRO do cofre (mesmo
       tmpfs): um teto de 20 GiB num cofre de 8 GiB promete espaco que nao existe (a doenca
       que a t2716 mediu como 159 recusas `host_cap`). E' recusado quando o mount foi
       declarado (`pool.tmpfs_bytes` ou `vault.tmpfs_bytes` > 0);
    3. **soma acima da area elastica** — `tmpfs - folga do handoff - folga viva`. A soma dos
       tetos de primeiro nivel nao pode passar disso: e' a regra da t2503 generalizada para
       o pool (com os valores vivos — 8 + 6 GiB contra 28 GiB — cabe).

    Com `pool.enabled: false` so' a **forma** e' validada: ligar/desligar a flag nao pode
    mudar se a config carrega (regra do resto do arquivo).
    """
    pool = vault.pool
    declaradas = dict(getattr(pool, "classes", None) or {})
    conhecidas = {poolbudget.VAULT, poolbudget.LOW, poolbudget.PARKS, poolbudget.CKPT}
    for nome, entry in declaradas.items():
        if nome not in conhecidas:
            raise ValueError("units.scheduler.vault.pool.classes: classe desconhecida %r "
                             "(use %s)" % (nome, ", ".join(sorted(conhecidas))))
        if not isinstance(entry, dict):
            raise ValueError(f"units.scheduler.vault.pool.classes.{nome}: mapa esperado")
        sobra = set(entry) - {"floor_bytes", "ceiling_bytes", "of"}
        if sobra:
            raise ValueError(f"units.scheduler.vault.pool.classes.{nome}: chaves "
                             f"desconhecidas {sorted(sobra)}")
        for chave in ("floor_bytes", "ceiling_bytes"):
            valor = entry.get(chave, 0)
            if type(valor) is not int or valor < 0:
                raise ValueError(f"units.scheduler.vault.pool.classes.{nome}.{chave}: "
                                 "inteiro >= 0 esperado")
        pai = entry.get("of", "")
        if pai not in ("", poolbudget.VAULT, None):
            raise ValueError(f"units.scheduler.vault.pool.classes.{nome}.of: so' "
                             f"{poolbudget.VAULT!r} (ou vazio) — as fatias moram no cofre")
        if pai and nome == poolbudget.VAULT:
            raise ValueError("units.scheduler.vault.pool.classes.vault.of: o cofre e' o pai")
    if pool.tmpfs_bytes < 0:
        raise ValueError("units.scheduler.vault.pool.tmpfs_bytes nao pode ser negativo")
    for nome in ("min_free_bytes", "handoff_slack_bytes"):
        if int(getattr(pool, nome, 0) or 0) < 0:
            raise ValueError(f"units.scheduler.vault.pool.{nome} nao pode ser negativo")
    if not pool.enabled:
        return
    tmpfs = int(pool.tmpfs_bytes or 0) or int(vault.tmpfs_bytes or 0)
    if tmpfs <= 0:
        return
    plano = poolbudget.plan_from_cfg(
        vault, settings,
        host_cap_bytes=int(settings.units.scheduler.virtual_slots.host_cap_bytes or 0),
        checkpoint_limits=getattr(settings.units.scheduler, "checkpoint_limits", None))
    check = plano.check()
    if check.get("ok") is False:
        regras = ", ".join(sorted({v.get("rule", "?") for v in check["violations"]}))
        raise ValueError(
            "units.scheduler.vault.pool: orcamento unico invalido (%s); tmpfs %d -> area "
            "elastica %d (folga do handoff %d + folga viva %d), classes %s"
            % (regras, plano.tmpfs_bytes, plano.elastic_bytes,
               plano.handoff_slack_bytes, plano.min_free_bytes,
               {nome: plano.ceiling_of(nome) for nome in
                (poolbudget.VAULT, poolbudget.LOW, poolbudget.PARKS, poolbudget.CKPT)},
               ))


def _vault_value(vault: VaultCfg, settings: Settings) -> None:
    """t2724 #2: forma da politica por valor (validada com a flag desligada tambem).

    `min_score` e `rhythm_factor` finitos >= 0, `half_slow_s` > 0, `restore_mbps` >= 0 e o
    mapa `prefill_tps` com produto nao vazio e tok/s finito > 0 (o mesmo criterio de
    `settings.kv_value_prefill_tps`, t2638).
    """
    value = vault.value
    for nome, permite_zero in (("min_score", True), ("rhythm_factor", False),
                               ("half_slow_s", False), ("restore_mbps", True)):
        valor = getattr(value, nome, 0)
        if (type(valor) not in (int, float) or not math.isfinite(float(valor))
                or float(valor) < 0 or (not permite_zero and float(valor) == 0)):
            faixa = ">= 0" if permite_zero else "> 0"
            raise ValueError(f"units.scheduler.vault.value.{nome} deve ser numero finito {faixa}")
    tps = value.prefill_tps or {}
    if not isinstance(tps, dict):
        raise ValueError("units.scheduler.vault.value.prefill_tps: mapa produto -> tok/s")
    for produto, valor in tps.items():
        if not isinstance(produto, str) or not produto.strip():
            raise ValueError(f"units.scheduler.vault.value.prefill_tps: produto invalido "
                             f"{produto!r}")
        if type(valor) not in (int, float) or not math.isfinite(float(valor)) or valor <= 0:
            raise ValueError(f"units.scheduler.vault.value.prefill_tps.{produto}: tok/s "
                             "finito > 0")


def _on_demand_block(raw: dict[str, Any]) -> OnDemandCfg:
    """Monta `units.on_demand` (t2198/P1 escalar; t2317 lista em `profiles`).

    Forma antiga: `on_demand: {enabled, product, setup, back_setup, ...}` = UM perfil.
    Forma nova:    `on_demand: {enabled, profiles: [{product, setup, ...}, ...]}`.
    Nas duas, o `enabled` do bloco e o MESTRE: perfil so' e' ligado com ele ligado. Em
    `profiles` o `enabled` de cada item e' opcional (default true) e serve para desligar
    UM perfil sem tirar o bloco do ar.
    """
    raw = dict(raw or {})
    raw_profiles = raw.pop("profiles", None)
    if raw_profiles is None:
        od = _build(OnDemandSetupCfg, raw)          # forma escalar (compatibilidade)
        return OnDemandCfg(enabled=od.enabled, profiles=[od])
    master = raw.pop("enabled", False)
    if type(master) is not bool:
        raise ValueError("units.on_demand.enabled: booleano esperado")
    if raw:
        raise ValueError("units.on_demand: com `profiles` o bloco so' declara `enabled` "
                         f"(sobrou {sorted(raw)})")
    if not isinstance(raw_profiles, list):
        raise ValueError("units.on_demand.profiles: lista esperada")
    profiles: list[OnDemandSetupCfg] = []
    for item in raw_profiles:
        if not isinstance(item, dict):
            raise ValueError("units.on_demand.profiles: cada perfil deve ser um mapa")
        item = dict(item)
        pedido = item.pop("enabled", True)
        if type(pedido) is not bool:
            raise ValueError("units.on_demand.profiles[].enabled: booleano esperado")
        prof = _build(OnDemandSetupCfg, item)
        prof.enabled = bool(master) and pedido
        profiles.append(prof)
    return OnDemandCfg(enabled=bool(master), profiles=profiles)


def _on_demand(cfg: UnitsCfg) -> None:
    """Valida `units.on_demand` (t2198/P1; lista de perfis na t2317).

    Inerte quando o bloco `enabled` e falso, mas continua validado (a config viva nao ganha
    bloco que so quebra quando alguem liga a flag). Para CADA perfil ligado, exige: setup de
    destino conhecido que sirva o produto, setup de volta (default `default_mode`) que
    **nao** sirva esse produto (senao a troca nao teria efeito), produto declarado nos dois
    modos e tempo positivo. Dois perfis para o MESMO produto sao recusados (ambiguo qual
    setup atenderia) e dois perfis nao podem disputar o mesmo setup.
    """
    od = cfg.on_demand
    seen: dict[str, str] = {}
    setups: dict[str, str] = {}
    for prof in od.profiles:
        if (prof.wait_s <= 0 or prof.idle_s < 0 or prof.dwell_s < 0
                or prof.defer_max_s < 0 or prof.min_dwell_s < 0):
            raise ValueError("units.on_demand: wait_s deve ser > 0 e os demais tempos >= 0")
        # t2487: histerese da volta (anti-flap). `flap_max_switches` conta TROCAS na janela,
        # entao 1 e' o menor limite util ("mais de 1 troca em 15 min" = par de ida e volta).
        if (prof.back_demand_persist_s < 0 or prof.back_min_idle_s < 0
                or prof.min_switch_interval_s < 0 or prof.flap_cooldown_s < 0
                or prof.flap_window_s < 0):
            raise ValueError("units.on_demand: back_demand_persist_s, back_min_idle_s, "
                             "min_switch_interval_s, flap_cooldown_s e flap_window_s >= 0")
        if type(prof.flap_max_switches) is not int or prof.flap_max_switches < 1:
            raise ValueError("units.on_demand: flap_max_switches deve ser inteiro >= 1")
        if type(prof.hold) is not bool:
            raise ValueError("units.on_demand: hold deve ser booleano (true|false)")
        if (prof.entry_min_switch_interval_s < 0 and prof.entry_min_switch_interval_s != -1)                 or prof.retry_after_min_s < 0 or prof.switch_estimate_s < 0:
            raise ValueError("units.on_demand: entry_min_switch_interval_s (>=0 ou -1), "
                             "retry_after_min_s e switch_estimate_s >= 0")
        if type(prof.retry_after_s) is not int or prof.retry_after_s < 1:
            raise ValueError("units.on_demand: retry_after_s deve ser inteiro >= 1")
        if prof.demand_ttl_s < 0:
            raise ValueError("units.on_demand: demand_ttl_s nao pode ser negativo")
        if not prof.enabled:
            # Perfil dormente: valida o que e' local (tempos acima) e nao exige modo/produto
            # — e' assim que se deixa um perfil pronto para ligar sem reescrever o bloco.
            continue
        if not (cfg.enabled and cfg.scheduler.enabled):
            raise ValueError("units.on_demand: enabled exige `units.enabled` e "
                             "`units.scheduler.enabled`")
        if not prof.product or not prof.setup:
            raise ValueError("units.on_demand: enabled exige `product` e `setup`")
        if prof.product in seen:
            raise ValueError(f"units.on_demand: produto {prof.product} em dois perfis")
        seen[prof.product] = prof.setup
        if prof.setup in setups:
            raise ValueError(f"units.on_demand: setup {prof.setup} em dois perfis "
                             f"({setups[prof.setup]}, {prof.product})")
        setups[prof.setup] = prof.product
        if prof.setup not in cfg.modes:
            raise ValueError(f"units.on_demand.setup: modo desconhecido {prof.setup}")
        back = prof.back_setup or cfg.default_mode
        if back not in cfg.modes:
            raise ValueError(f"units.on_demand.back_setup: modo desconhecido {back}")
        if back == prof.setup:
            raise ValueError("units.on_demand: back_setup igual ao setup de destino")
        if prof.product not in cfg.products:
            raise ValueError(f"units.on_demand.product: produto nao declarado {prof.product}")

        def _serves(mode: str) -> bool:
            return any(p.product == prof.product for p in cfg.modes[mode].placements)

        if not _serves(prof.setup):
            raise ValueError(f"units.on_demand: modo {prof.setup} nao serve o produto "
                             f"{prof.product}")
        if _serves(back):
            raise ValueError(f"units.on_demand: modo de volta {back} tambem serve "
                             f"{prof.product} (a troca nao teria efeito)")
        # t2839: `extra_setups` (degraus do MESMO produto) e `back_prev`. Cada setup extra tem
        # de existir, NAO servir o produto que dispara a troca e, com `back_prev`, poder
        # receber a volta (a volta cai nele).
        if type(prof.back_prev) is not bool:
            raise ValueError("units.on_demand: back_prev deve ser booleano (true|false)")
        for extra_setup in prof.extra_setups:
            if extra_setup not in cfg.modes:
                raise ValueError(f"units.on_demand.extra_setups: modo desconhecido "
                                 f"{extra_setup}")
            if extra_setup == prof.setup:
                raise ValueError("units.on_demand.extra_setups: nao repete o setup de destino")
            if _serves(extra_setup):
                raise ValueError(f"units.on_demand.extra_setups: {extra_setup} tambem serve "
                                 f"{prof.product} (a troca nao teria efeito)")
        # t2840 (F-522): destino ALTERNATIVO de entrada. Precisa existir, servir o MESMO
        # produto, ser outra placa/conjunto (senao nao e' alternativa) e nao pode ser o
        # `back_setup` (isso inverteria o par). Outro perfil nao pode ter o fallback como
        # `setup` seu: dois donos da mesma troca (a mesma regra do `setup`).
        fallback = str(getattr(prof, "fallback_setup", "") or "")
        if fallback:
            if fallback == prof.setup:
                raise ValueError("units.on_demand: fallback_setup igual ao setup de destino")
            if fallback == back:
                raise ValueError("units.on_demand: fallback_setup igual ao back_setup")
            if fallback not in cfg.modes:
                raise ValueError(f"units.on_demand.fallback_setup: modo desconhecido {fallback}")
            if not _serves(fallback):
                raise ValueError(f"units.on_demand: fallback {fallback} nao serve o produto "
                                 f"{prof.product}")
            if fallback in setups:
                raise ValueError(f"units.on_demand: fallback {fallback} ja' e' o setup do "
                                 f"perfil {setups[fallback]}")
            # t2841: o fallback e' entrada ALTERNATIVA (serve o produto), `extra_setups` sao
            # degraus (NAO servem): declarar o mesmo setup nos dois e' contradicao.
            if fallback in set(prof.extra_setups or ()):
                raise ValueError("units.on_demand: fallback_setup nao pode estar em "
                                 "extra_setups (entrada alternativa x degrau de produto)")


def _load_switch(cfg: UnitsCfg) -> None:
    """Valida `units.load_switch` (F-416/t2578) — troca de setup dirigida por CARGA.

    Inerte quando `enabled` e' falso, mas continua validado (mesma regra do resto do
    arquivo: a config viva nao ganha bloco que so' quebra quando alguem liga a flag).
    Ligado, exige: `product`/`setup` declarados, os DOIS setups servindo o produto
    sobrecarregado (senao a troca nao muda capacidade nenhuma), o setup de destino
    **perdendo** pelo menos um produto do de volta (senao nao ha ganho), `mode` conhecido e
    nenhum setup disputado com `units.on_demand` (dois donos da mesma troca = briga).
    O piso (`floor_ctx`/`floor_np`) e' conferido no `LoadSwitch` contra as placas reais:
    aqui so' se valida que e' inteiro >= 0.
    """
    ls = cfg.load_switch
    if ls.mode not in ("shadow", "active"):
        raise ValueError("units.load_switch.mode deve ser shadow|active")
    for campo in ("window_s", "sample_s"):
        valor = getattr(ls, campo)
        if type(valor) not in (int, float) or not math.isfinite(valor) or valor <= 0:
            raise ValueError(f"units.load_switch.{campo} deve ser > 0 e finito")
    for campo in ("confirm_s", "lost_idle_s", "cooldown_s", "min_dwell_s", "return_calm_s",
                  "return_queue_idle_s", "return_demand_s", "max_hold_s"):
        valor = getattr(ls, campo)
        if type(valor) not in (int, float) or not math.isfinite(valor) or valor < 0:
            raise ValueError(f"units.load_switch.{campo} deve ser >= 0 e finito")
    if type(ls.min_samples) is not int or ls.min_samples < 1:
        raise ValueError("units.load_switch.min_samples deve ser inteiro >= 1")
    if type(ls.queue_depth) is not int or ls.queue_depth < 0:
        raise ValueError("units.load_switch.queue_depth deve ser inteiro >= 0")
    if type(ls.evictions) is not int or ls.evictions < 0:
        raise ValueError("units.load_switch.evictions deve ser inteiro >= 0")
    if type(ls.return_demand_hits) is not int or ls.return_demand_hits < 1:
        raise ValueError("units.load_switch.return_demand_hits deve ser inteiro >= 1")
    if type(ls.floor_ctx) is not int or ls.floor_ctx < 0:
        raise ValueError("units.load_switch.floor_ctx deve ser inteiro >= 0")
    if type(ls.floor_np) is not int or ls.floor_np < 0:
        raise ValueError("units.load_switch.floor_np deve ser inteiro >= 0")
    if (type(ls.busy_ratio) not in (int, float) or not math.isfinite(ls.busy_ratio)
            or not 0 < ls.busy_ratio <= 1):
        raise ValueError("units.load_switch.busy_ratio deve estar em (0, 1]")
    if not ls.enabled:
        return
    if not (cfg.enabled and cfg.scheduler.enabled):
        raise ValueError("units.load_switch: enabled exige `units.enabled` e "
                         "`units.scheduler.enabled`")
    if not ls.product or not ls.setup:
        raise ValueError("units.load_switch: enabled exige `product` e `setup`")
    if ls.setup not in cfg.modes:
        raise ValueError(f"units.load_switch.setup: modo desconhecido {ls.setup}")
    back = ls.back_setup or cfg.default_mode
    if back not in cfg.modes:
        raise ValueError(f"units.load_switch.back_setup: modo desconhecido {back}")
    if back == ls.setup:
        raise ValueError("units.load_switch: back_setup igual ao setup de sobrecarga")
    if ls.product not in cfg.products:
        raise ValueError(f"units.load_switch.product: produto nao declarado {ls.product}")

    def _serves(mode: str) -> bool:
        return any(p.product == ls.product for p in cfg.modes[mode].placements)

    # Diferenca central em relacao ao `on_demand`: aqui o produto existe nos DOIS setups —
    # o que a troca muda e' CAPACIDADE (mais uma placa para ele), nao disponibilidade.
    if not _serves(ls.setup):
        raise ValueError(f"units.load_switch: modo {ls.setup} nao serve o produto "
                         f"{ls.product} (a carga nao teria para onde ir)")
    if not _serves(back):
        raise ValueError(f"units.load_switch: modo de volta {back} nao serve o produto "
                         f"{ls.product}")
    perdidos = ({p.product for p in cfg.modes[back].placements}
                - {p.product for p in cfg.modes[ls.setup].placements})
    if not perdidos:
        raise ValueError(f"units.load_switch: {ls.setup} nao perde nenhum produto de {back} "
                         "(a troca nao teria efeito)")
    # Dois donos da MESMA troca brigariam pelo setup: o `on_demand` e' o dono das trocas
    # por demanda de produto ausente; este bloco e' o dono das trocas por carga.
    for prof in cfg.on_demand.profiles:
        if prof.enabled and prof.setup == ls.setup:
            raise ValueError(f"units.load_switch.setup: {ls.setup} ja' e' o setup do perfil "
                             f"on_demand do produto {prof.product} (dois donos da mesma troca)")


def _modular(cfg: UnitsCfg) -> None:
    """F-870: `units.scheduler.modular` + bloco `units.modular` (validado mesmo em `off`
    quando o bloco existe; sem bloco e em `off`, nada roda — config viva intacta)."""
    flag = str(cfg.scheduler.modular or "off")
    if flag not in ("off", "shadow", "active"):
        raise ValueError("units.scheduler.modular deve ser off|shadow|active")
    if type(cfg.scheduler.modular_slots) is not bool:
        raise ValueError("units.scheduler.modular_slots deve ser booleano")
    if cfg.scheduler.modular_slots and not (cfg.enabled and cfg.scheduler.enabled
                                            and cfg.actuator.enabled and flag != "off"):
        raise ValueError("units.scheduler.modular_slots exige scheduler modular e atuador")
    if flag == "off" and not cfg.modular:
        return
    from .modular import build_cfg
    build_cfg(cfg)
    if flag != "active":
        return
    if not cfg.enabled or not cfg.scheduler.enabled:
        raise ValueError("units.scheduler.modular: active exige `units.enabled` e "
                         "`units.scheduler.enabled`")
    if cfg.on_demand.enabled or cfg.load_switch.enabled or (
            str(cfg.scheduler.policy) == "traffic" and str(cfg.traffic.mode) == "active"):
        raise ValueError("units.scheduler.modular: active e' dono unico da troca "
                         "(desligue on_demand/load_switch/traffic active)")


def _traffic(cfg: UnitsCfg) -> None:
    """Valida `units.traffic` + `units.scheduler.policy` (t2941/t2942) — perfil pelo TRAFEGO.

    A politica escolhe um PERFIL declarado (setup + produtos que ele se propoe a servir)
    pela mistura de demanda da janela. O que se cobra aqui:

    * `scheduler.policy` conhecido; com `traffic`, **dono unico da troca apenas em
      `traffic.mode: active`**: `on_demand`/`load_switch` ligados junto sao recusados (a
      mesma regra de "dois donos da mesma troca" que ja' vale entre os dois desde a t2578).
    * com `traffic.mode: shadow` (t2942) a convivencia e' o CASO DE USO: a politica nao tem
      autoridade nenhuma, entao roda como OBSERVADORA ao lado de quem troca de fato
      (`on_demand`/`load_switch`) e publica o que FARIA + se concordou com a troca real. A
      regra de dono unico nao se aplica porque nao ha' dois donos: ha' um dono e um espelho;
    * todo perfil aponta para um `mode` existente e para produtos DECLARADOS em
      `units.products`, com placement naquele modo — perfil que promete um produto que o
      setup nao serve nunca seria cumprido, e o erro tem de aparecer na config;
    * `rest_setup` (opcional) existe; sem ele "trafego zero" simplesmente nao troca;
    * os numeros de janela/histerese sao finitos e nao negativos (mesmo criterio do
      `load_switch`).

    Inerte quando `scheduler.policy != "traffic"`, mas **validado do mesmo jeito**: a config
    viva nao ganha um bloco que so' quebra quando alguem liga a flag (regra do arquivo).
    """
    policy = str(cfg.scheduler.policy or "mode")
    if policy not in ("mode", "traffic"):
        raise ValueError("units.scheduler.policy deve ser mode|traffic")
    tr = cfg.traffic
    if tr.mode not in ("shadow", "active"):
        raise ValueError("units.traffic.mode deve ser shadow|active")
    for campo in ("window_s", "sample_s"):
        valor = getattr(tr, campo)
        if type(valor) not in (int, float) or not math.isfinite(valor) or valor <= 0:
            raise ValueError(f"units.traffic.{campo} deve ser > 0 e finito")
    for campo in ("settle_s", "idle_s", "cooldown_s", "min_dwell_s", "max_hold_s",
                  "live_grace_s", "flap_window_s", "flap_cooldown_s",
                  "cooldown_cost_mult", "cooldown_min_s", "miss_wait_s",
                  "fallback_recover_s"):
        valor = getattr(tr, campo)
        if type(valor) not in (int, float) or not math.isfinite(valor) or valor < 0:
            raise ValueError(f"units.traffic.{campo} deve ser >= 0 e finito")
    for par, custo in (tr.switch_cost_s or {}).items():
        if ">" not in str(par) or type(custo) not in (int, float) or not math.isfinite(custo)                 or custo < 0:
            raise ValueError("units.traffic.switch_cost_s: chave `A>B` e valor >= 0 finito")
    if type(tr.fallback_misses) is not int or tr.fallback_misses < 1:
        raise ValueError("units.traffic.fallback_misses deve ser inteiro >= 1")
    if type(tr.min_samples) is not int or tr.min_samples < 1:
        raise ValueError("units.traffic.min_samples deve ser inteiro >= 1")
    if type(tr.solo_min_requests) is not int or tr.solo_min_requests < 0:
        raise ValueError("units.traffic.solo_min_requests deve ser inteiro >= 0")
    if type(tr.unserved_min) is not int or tr.unserved_min < 0:
        raise ValueError("units.traffic.unserved_min deve ser inteiro >= 0")
    if type(tr.flap_max_swaps) is not int or tr.flap_max_swaps < 0:
        raise ValueError("units.traffic.flap_max_swaps deve ser inteiro >= 0")
    if (type(tr.share_min) not in (int, float) or not math.isfinite(tr.share_min)
            or not 0 < tr.share_min <= 1):
        raise ValueError("units.traffic.share_min deve estar em (0, 1]")
    if (type(tr.active_min_share) not in (int, float)
            or not math.isfinite(tr.active_min_share)
            or not 0 <= tr.active_min_share <= 1):
        raise ValueError("units.traffic.active_min_share deve estar em [0, 1]")
    if float(tr.active_min_share) > float(tr.share_min):
        raise ValueError("units.traffic.active_min_share nao pode ser maior que share_min "
                         "(ativo e' mais frouxo que dominante)")

    vistos: set[tuple[str, tuple[str, ...]]] = set()
    for i, prof in enumerate(tr.profiles):
        onde = f"units.traffic.profiles[{i}]"
        if not prof.setup:
            raise ValueError(f"{onde}.setup vazio")
        if prof.setup not in cfg.modes:
            raise ValueError(f"{onde}.setup: modo desconhecido {prof.setup}")
        if not prof.products:
            raise ValueError(f"{onde}.products vazio (um perfil serve pelo menos um produto)")
        if len(set(prof.products)) != len(prof.products):
            raise ValueError(f"{onde}.products tem produto repetido")
        servidos = {p.product for p in cfg.modes[prof.setup].placements}
        for produto in prof.products:
            if produto not in cfg.products:
                raise ValueError(f"{onde}.products: produto nao declarado {produto}")
            if produto not in servidos:
                raise ValueError(f"{onde}.products: o setup {prof.setup} nao serve "
                                 f"{produto} (o perfil nunca seria cumprido)")
        if type(prof.priority) is not int:
            raise ValueError(f"{onde}.priority deve ser inteiro")
        chave = (prof.setup, tuple(sorted(prof.products)))
        if chave in vistos:
            raise ValueError(f"{onde}: perfil repetido ({prof.setup} x {sorted(prof.products)})")
        vistos.add(chave)

    if tr.rest_setup and tr.rest_setup not in cfg.modes:
        raise ValueError(f"units.traffic.rest_setup: modo desconhecido {tr.rest_setup}")

    if policy != "traffic":
        return                      # inerte: os donos continuam sendo on_demand/load_switch
    if not cfg.enabled or not cfg.scheduler.enabled:
        raise ValueError("units.scheduler.policy: traffic exige `units.enabled` e "
                         "`units.scheduler.enabled`")
    if not tr.profiles:
        raise ValueError("units.scheduler.policy: traffic exige `units.traffic.profiles`")
    if str(tr.mode) != "active":
        # t2942: em `shadow` a politica ORDENA nada — ela roda ao lado do dono atual e
        # registra o que faria. Recusar a convivencia aqui obrigaria a producao a desligar
        # as trocas automaticas (`on_demand`) so' para observar, que e' o oposto do que a
        # etapa 1 do desenho pede (medir contra a troca REAL do dono).
        return
    ligados = [p for p in cfg.on_demand.profiles if p.enabled]
    # fila-pool-switch C3: com `fallback_on_demand` o `on_demand` fica DORMENTE (o
    # scheduler so' roda o tick dele se a politica por trafego cair para sombra).
    if cfg.on_demand.enabled and ligados and not tr.fallback_on_demand:
        raise ValueError("units.scheduler.policy: traffic em `mode: active` e' dono unico da "
                         "troca automatica; `units.on_demand` ligado junto disputaria a "
                         "mesma troca (use `units.traffic.mode: shadow` para observar)")
    if cfg.load_switch.enabled:
        raise ValueError("units.scheduler.policy: traffic em `mode: active` e' dono unico da "
                         "troca automatica; `units.load_switch` ligado junto disputaria a "
                         "mesma troca (use `units.traffic.mode: shadow` para observar)")


def _stt_leg(profile: SttOnDemandCfg, settings: Settings, *, primary: bool,
             where: str = "stt.on_demand") -> None:
    """Valida UMA perna de GPU do STT (t2474: a primaria e as da cadeia `backup`).

    A perna primaria mantem as regras da t2437..t2471 (unit propria `whisper-turbo`,
    companheiro declarado nos setups). As pernas da cadeia podem ter nome de unit proprio
    (ex.: `whisper-turbo-mi50` na MI50 do mi50-host), `setups: []` (o companheiro vive em
    OUTRO CT — o 35B `amd-block-35b` nao entra nas placements desta unit) e portao de
    placa (`probe_url`/`min_free_mib`/`max_junction_c`).
    """
    if type(profile.enabled) is not bool:
        raise ValueError(f"{where}: enabled deve ser booleano")
    for value in (profile.ready_s, profile.inference_s, profile.idle_s):
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{where}: tempos devem ser positivos e finitos")
    # t2441: 0 desliga a espera (comportamento anterior); o teto existe para a espera
    # nunca ser a causa de um timeout do cliente (LiteLLM stt/whisper-turbo = 380 s).
    if (type(profile.wait_s) not in (int, float) or not math.isfinite(profile.wait_s)
            or not 0 <= profile.wait_s <= 120):
        raise ValueError(f"{where}: wait_s deve estar entre 0 e 120 s")
    # t2471/D-01 (F-184): orcamento por motivo. `None` = usa `wait_s`; 0 = nao espera por
    # aquele motivo. Mesmo teto do `wait_s` para nao virar timeout do cliente.
    for nome in ("wait_window_s", "wait_busy_s"):
        valor = getattr(profile, nome)
        if valor is None:
            continue
        if (type(valor) not in (int, float) or not math.isfinite(valor)
                or not 0 <= valor <= 120):
            raise ValueError(f"{where}.{nome} deve estar entre 0 e 120 s (ou nulo)")
    # t2471/D-02 (F-184): politica do sidecar quente. `idle_max_s` e' o teto absoluto da
    # politica `window` (sem ele a VRAM ficaria presa indefinidamente).
    if profile.idle_policy not in ("idle", "window"):
        raise ValueError(f"{where}: idle_policy deve ser 'idle' ou 'window'")
    if (type(profile.idle_max_s) not in (int, float) or not math.isfinite(profile.idle_max_s)
            or profile.idle_max_s <= 0):
        raise ValueError(f"{where}: idle_max_s deve ser positivo e finito")
    # t2447: hedge (CPU em paralelo). Booleano de verdade e um teto de ETA utilizavel.
    if type(profile.hedge) is not bool:
        raise ValueError(f"{where}: hedge deve ser booleano")
    if (type(profile.hedge_gpu_eta_s) not in (int, float)
            or not math.isfinite(profile.hedge_gpu_eta_s)
            or not 0 <= profile.hedge_gpu_eta_s <= 120):
        raise ValueError(f"{where}: hedge_gpu_eta_s deve estar entre 0 e 120 s")
    # t2474: porta da placa. `probe_url` vazio = perna sem portao; com portao, os limiares
    # tem de ser usaveis (0 = desligado). O piso de 2600 MiB medido na t2467 e' o default
    # do exemplo, nao do schema (a 3090 nao tem vizinho para dividir a placa).
    if profile.probe_url:
        # a ponte do portao e' HTTP read-only; o path (`/snapshot`) faz parte do contrato.
        parts = urlsplit(profile.probe_url)
        if parts.scheme not in ("http", "https") or parts.username or parts.password                 or parts.query or parts.fragment:
            raise ValueError(f"{where}: probe_url deve ser http(s), sem credencial/query")
    if type(profile.min_free_mib) is not int or not 0 <= profile.min_free_mib <= 64 * 1024:
        raise ValueError(f"{where}: min_free_mib deve ser inteiro entre 0 e 65536")
    if (type(profile.min_free_inflight_mib) is not int
            or not 0 <= profile.min_free_inflight_mib <= 64 * 1024):
        raise ValueError(f"{where}: min_free_inflight_mib deve ser inteiro entre 0 e 65536")
    if type(profile.adopt_warm) is not bool:
        raise ValueError(f"{where}: adopt_warm deve ser booleano")
    # t2480/F-219: piso de VRAM do COMPANHEIRO para o alerta (`pool_stt_gpu_warm` sem folga).
    if (type(profile.warm_min_free_mib) is not int
            or not 0 <= profile.warm_min_free_mib <= 64 * 1024):
        raise ValueError(f"{where}: warm_min_free_mib deve ser inteiro entre 0 e 65536")
    if (type(profile.max_junction_c) not in (int, float)
            or not math.isfinite(profile.max_junction_c)
            or not 0 <= profile.max_junction_c <= 150):
        raise ValueError(f"{where}: max_junction_c deve estar entre 0 e 150 C (0 = off)")
    if not profile.enabled:
        return
    _executor_url(profile.url, f"{where}.url")
    units = settings.units
    sc = units.scheduler
    if not (settings.client_key_env and units.enabled and sc.enabled and units.actuator.enabled
            and profile.unit in sc.gpu_queue_sources and settings.testjobs
            and (settings.testjobs.token_env or settings.testjobs.token_file
                 or settings.testjobs.token_credential)):
        raise ValueError(f"{where}: STT na GPU exige autenticação, scheduler, fila e atuador")
    if not all(isinstance(v, str) and _NAME_RE.fullmatch(v)
               for v in (profile.host, profile.service)):
        raise ValueError(f"{where}: host/unit SSH inválidos")
    # t2474: o servico do STT e' sempre unit PROPRIA — nunca a unit de uma engine (o
    # atuador a pararia). A primaria mantem `whisper-turbo` (contrato de header desde a
    # t2437); uma perna da cadeia pode usar nome proprio (`whisper-turbo-mi50`).
    if primary and profile.service != "whisper-turbo":
        raise ValueError("stt GPU requer unit própria: whisper-turbo")
    if any(e.unit.removesuffix('.service') == profile.service
           for e in units.actuator.engines.values()):
        raise ValueError(f"{where}: STT requer unit própria (fora das engines): "
                         f"{profile.service}")
    # `setups: []` = perna sem gate de setup: o companheiro pode estar em OUTRO CT/unit
    # (a MI50 e' parceira do 35B `amd-block-35b`, que nao entra nas placements desta unit).
    if profile.setups:
        if not isinstance(profile.setups, list) or any(
            not isinstance(mode, str) or mode not in units.modes or not any(
                p.backend == profile.companion and profile.unit in p.units
                for p in units.modes[mode].placements) for mode in profile.setups
        ):
            raise ValueError(f"{where}: setups devem conter o backend companheiro")


def _stt(raw: dict, settings: Settings) -> SttCfg:
    raw = dict(raw)
    legs = raw.pop("backup", None) or []
    profile = _build(SttOnDemandCfg, raw.pop("on_demand", None) or {})
    cfg = _build(SttCfg, raw)
    cfg.on_demand = profile
    if not cfg.cpu_url:
        raise ValueError("stt: cpu_url obrigatório")
    _executor_url(cfg.cpu_url, "stt.cpu_url")
    if not isinstance(cfg.ffmpeg_path, str) or (cfg.ffmpeg_path and not cfg.ffmpeg_path.startswith('/')):
        raise ValueError("stt: ffmpeg_path deve ser caminho absoluto")
    if type(cfg.one_engine) is not bool:
        raise ValueError("stt: one_engine deve ser booleano")
    for value in (cfg.cpu_timeout_s, cfg.upload_timeout_s):
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError("stt: tempos devem ser positivos e finitos")
    if (type(cfg.max_file_bytes) is not int or not 0 < cfg.max_file_bytes <= 25 * 1024**2
            or type(cfg.max_requests) is not int or not 0 < cfg.max_requests <= 8):
        raise ValueError("stt: limites de arquivo ou concorrência inválidos")
    _stt_leg(profile, settings, primary=True)
    # t2474: cadeia de pernas. Uma perna por unit e sem repetir a primaria, senao a cadeia
    # tentaria a MESMA placa duas vezes e o contador de leg mentiria. A chave e'
    # (host, service): a 3090 e a MI50 usam o MESMO nome de unit no seu proprio LXC.
    cfg.backup = []
    seen = {profile.unit}
    seen_hosts = {(profile.host, profile.service)}
    for i, item in enumerate(legs):
        if not isinstance(item, dict):
            raise ValueError(f"stt.backup[{i}]: mapa esperado")
        leg = _build(SttOnDemandCfg, item)
        where = f"stt.backup[{i}]"
        _stt_leg(leg, settings, primary=False, where=where)
        # perna desligada e' preparo: nao entra na cadeia e nao precisa de unit propria.
        if leg.enabled and (leg.unit in seen or (leg.host, leg.service) in seen_hosts):
            raise ValueError(f"{where}: unit/service repetido na cadeia")
        if leg.enabled:
            seen.add(leg.unit)
            seen_hosts.add((leg.host, leg.service))
        cfg.backup.append(leg)
    return cfg


def _embed_profile(profile: EmbedOnDemandCfg, settings: Settings,
                   where: str = "embed.on_demand") -> None:
    """Valida o embedder sob demanda (t2654) — mesmo rigor do sidecar de STT.

    A unit e' PROPRIA (`bge-m3-embed-nvidia`): nunca a unit de uma engine, senao o atuador
    do pool pararia o 27B ao soltar o embedder. O companheiro declarado em `setups` e' o
    vizinho da placa (o 27B na 3090) — e' ele que define `busy` e o gate de setup.
    """
    if type(profile.enabled) is not bool:
        raise ValueError(f"{where}: enabled deve ser booleano")
    for name in ("name", "unit", "service"):
        value = getattr(profile, name)
        if not isinstance(value, str) or not _NAME_RE.fullmatch(value):
            raise ValueError(f"{where}.{name}: nome invalido")
    for value in (profile.ready_s, profile.inference_s, profile.idle_s):
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{where}: tempos devem ser positivos e finitos")
    # Fila curta enquanto a unit CARREGA: 0 desliga a espera; o teto existe para a espera
    # nunca ser a causa de um timeout do cliente de embedding (LiteLLM `bge-m3` = 60 s).
    if (type(profile.wait_s) not in (int, float) or not math.isfinite(profile.wait_s)
            or not 0 <= profile.wait_s <= 120):
        raise ValueError(f"{where}: wait_s deve estar entre 0 e 120 s")
    for nome in ("wait_window_s", "wait_busy_s"):
        valor = getattr(profile, nome)
        if valor is None:
            continue
        if (type(valor) not in (int, float) or not math.isfinite(valor)
                or not 0 <= valor <= 120):
            raise ValueError(f"{where}.{nome} deve estar entre 0 e 120 s (ou nulo)")
    if (type(profile.max_queue) is not int or not 1 <= profile.max_queue <= 64):
        raise ValueError(f"{where}: max_queue deve ser inteiro entre 1 e 64")
    if (type(profile.retry_after_s) is not int or not 0 <= profile.retry_after_s <= 600):
        raise ValueError(f"{where}: retry_after_s deve ser inteiro entre 0 e 600")
    if profile.idle_policy not in ("idle", "window"):
        raise ValueError(f"{where}: idle_policy deve ser 'idle' ou 'window'")
    if (type(profile.idle_max_s) not in (int, float) or not math.isfinite(profile.idle_max_s)
            or profile.idle_max_s <= 0):
        raise ValueError(f"{where}: idle_max_s deve ser positivo e finito")
    if type(profile.adopt_warm) is not bool:
        raise ValueError(f"{where}: adopt_warm deve ser booleano")
    if profile.device not in ("gpu", "cpu"):
        raise ValueError(f"{where}.device deve ser 'gpu' ou 'cpu'")
    if profile.device == "cpu":
        # Unit de CPU (t2831): nao ha placa emprestada, entao as travas de placa nao fazem
        # sentido e, se declaradas, mentiriam no `/stats` (o portao de VRAM nunca abre com
        # `probe_url` vazio; o `companion` faria o pedido esperar por causa do 27B).
        if profile.companion:
            raise ValueError(f"{where}: device 'cpu' nao tem companheiro de placa "
                             "(companion vazio)")
        if (profile.probe_url or profile.min_free_mib or profile.min_free_inflight_mib
                or profile.max_junction_c or profile.warm_min_free_mib):
            raise ValueError(f"{where}: device 'cpu' nao usa portao/piso de placa "
                             "(probe_url e pisos zerados)")
        if profile.setups:
            raise ValueError(f"{where}: device 'cpu' atende QUALQUER setup "
                             "(setups vazio)")
        if profile.idle_policy == "window":
            raise ValueError(f"{where}: device 'cpu' nao usa a politica 'window' "
                             "(nao ha janela pedindo a placa)")
    for nome in ("min_free_mib", "min_free_inflight_mib", "warm_min_free_mib"):
        valor = getattr(profile, nome)
        if type(valor) is not int or not 0 <= valor <= 64 * 1024:
            raise ValueError(f"{where}.{nome} deve ser inteiro entre 0 e 65536")
    if profile.probe_url:
        parts = urlsplit(profile.probe_url)
        if (parts.scheme not in ("http", "https") or parts.username or parts.password
                or parts.query or parts.fragment):
            raise ValueError(f"{where}: probe_url deve ser http(s), sem credencial/query")
    elif profile.min_free_mib or profile.min_free_inflight_mib or profile.max_junction_c:
        # Fail-closed silencioso: sem `probe_url` a leitura e' ausente e o portao NUNCA abre,
        # entao o embedder nunca subiria — e o `/stats` diria `gate_unknown` para sempre.
        raise ValueError(f"{where}: piso de placa sem `probe_url` nunca abre o portao "
                         "(declare a ponte ou zere os pisos)")
    if (type(profile.max_junction_c) not in (int, float)
            or not math.isfinite(profile.max_junction_c)
            or not 0 <= profile.max_junction_c <= 150):
        raise ValueError(f"{where}: max_junction_c deve estar entre 0 e 150 C (0 = off)")
    if (type(profile.max_input_tokens) is not int
            or not 0 <= profile.max_input_tokens <= 1_048_576):
        raise ValueError(f"{where}.max_input_tokens deve ser inteiro entre 0 e 1048576 "
                         "(0 = nao declara; igual ao `-ub` da unit)")
    if profile.fallback is not None:
        # t2831: UMA perna alternativa — fallback de fallback esconderia a ordem de
        # atendimento (e um `device: cpu` ja' atende qualquer setup/sem placa).
        if not isinstance(profile.fallback, EmbedOnDemandCfg):
            raise ValueError(f"{where}.fallback deve ser um bloco de embedder")
        if profile.fallback.fallback is not None:
            raise ValueError(f"{where}.fallback: nao ha fallback-de-fallback")
        if profile.device == "cpu":
            raise ValueError(f"{where}.fallback: perna de CPU nao tem fallback "
                             "(device 'cpu' ja' atende qualquer setup)")
        _embed_profile(profile.fallback, settings, f"{where}.fallback")
    if not profile.enabled:
        return
    _executor_url(profile.url, f"{where}.url")
    units = settings.units
    sc = units.scheduler
    if not (settings.client_key_env and units.enabled and sc.enabled and units.actuator.enabled
            and settings.testjobs
            and (settings.testjobs.token_env or settings.testjobs.token_file
                 or settings.testjobs.token_credential)):
        raise ValueError(f"{where}: embedder sob demanda exige autenticacao, scheduler, "
                         "fila `gpu_queue_sources` e atuador")
    # A unidade de PLACA (u-3090) tem de estar entre as fontes da fila `gpu-run`: e' por ela
    # que o pool sabe quando a janela pede a placa. Unit de CPU (t2831) nao disputa placa.
    if profile.device == "gpu" and profile.unit not in sc.gpu_queue_sources:
        raise ValueError(f"{where}: unit de placa {profile.unit!r} nao esta' em "
                         "`gpu_queue_sources`")
    if not isinstance(profile.host, str) or not _NAME_RE.fullmatch(profile.host):
        raise ValueError(f"{where}: host SSH invalido")
    # O atuador so' pode mexer em unit PROPRIA: parar uma engine do parque ao soltar o
    # embedder seria o mesmo defeito que a t2474 fechou para o whisper.
    if any(e.unit.removesuffix('.service') == profile.service.removesuffix('.service')
           for e in units.actuator.engines.values()):
        raise ValueError(f"{where}: embedder requer unit propria (fora das engines): "
                         f"{profile.service}")
    if profile.setups:
        if not isinstance(profile.setups, list) or any(
                not isinstance(mode, str) or mode not in units.modes or not any(
                    p.backend == profile.companion and profile.unit in p.units
                    for p in units.modes[mode].placements) for mode in profile.setups
        ):
            raise ValueError(f"{where}: setups devem conter o backend companheiro")


def _embed(raw: dict, settings: Settings) -> EmbedCfg:
    """Bloco `settings.embed` (t2654): produto de embedding sob demanda."""
    raw = dict(raw)
    on_demand = dict(raw.pop("on_demand", None) or {})
    # t2831: a perna alternativa e' um bloco de embedder ANINHADO (mesma forma), entao ela
    # sai do dict antes do `_build` (que recusa chave desconhecida).
    sub = on_demand.pop("fallback", None)
    profile = _build(EmbedOnDemandCfg, on_demand)
    if sub is not None:
        profile.fallback = _build(EmbedOnDemandCfg, dict(sub))
    cfg = _build(EmbedCfg, raw)
    cfg.on_demand = profile
    models = cfg.models
    if (not isinstance(models, list) or not models
            or any(not isinstance(m, str) or not m.strip() for m in models)):
        raise ValueError("embed.models: lista nao vazia de nomes")
    if len(set(models)) != len(models):
        raise ValueError("embed.models: nome repetido")
    # A rota `/v1/embeddings` e' UM caminho: o produto sob demanda e o repasse `nontext`
    # disputariam o mesmo `model` (e o cliente receberia o de quem chegou primeiro).
    colisao = sorted(set(models) & set((settings.nontext_routes or {}).keys()))
    if colisao:
        raise ValueError(f"embed.models: {colisao} tambem esta' em nontext_routes "
                         "(mesma rota /v1/embeddings)")
    if (type(cfg.dimension) is not int or not 0 <= cfg.dimension <= 8192):
        raise ValueError("embed.dimension deve ser inteiro entre 0 e 8192 (0 = nao confere)")
    if (type(cfg.timeout_s) not in (int, float) or not math.isfinite(cfg.timeout_s)
            or cfg.timeout_s <= 0):
        raise ValueError("embed.timeout_s deve ser positivo e finito")
    if (type(cfg.max_requests) is not int or not 1 <= cfg.max_requests <= 16):
        raise ValueError("embed.max_requests deve ser inteiro entre 1 e 16")
    # O cliente do LiteLLM tem timeout proprio: a fila curta + a inferencia tem de caber
    # nele, senao o pool entrega 200 para um socket que o cliente ja' abandonou.
    if cfg.on_demand.enabled and cfg.on_demand.wait_s + cfg.on_demand.inference_s > cfg.timeout_s:
        raise ValueError("embed: wait_s + on_demand.inference_s deve caber em timeout_s "
                         "(prazo do cliente LiteLLM)")
    sub = cfg.on_demand.fallback
    if sub is not None and sub.enabled:
        if sub.wait_s + sub.inference_s > cfg.timeout_s:
            raise ValueError("embed: fallback.wait_s + fallback.inference_s deve caber em "
                             "timeout_s (prazo do cliente LiteLLM)")
        # Pior caminho do produto: a primaria ESPERA (janela/carga) e depois a perna de CPU
        # carrega e infere. Se nao couber no `timeout_s` do produto, o cliente desiste antes
        # e o pool entrega 200 para um socket morto (o mesmo defeito que a t2654 fechou).
        if cfg.on_demand.wait_s + sub.wait_s + sub.inference_s > cfg.timeout_s:
            raise ValueError("embed: wait da primaria + fallback (wait_s + inference_s) "
                             "deve caber em timeout_s")
    _embed_profile(profile, settings)
    return cfg


def from_dict(d: dict[str, Any]) -> Config:
    backends = [_backend(b) for b in d.get("backends", [])]
    if not backends:
        raise ValueError("config sem backends")
    names = [b.name for b in backends]
    if len(set(names)) != len(names):
        raise ValueError("nomes de backend duplicados")
    raw_settings = dict(d.get("settings") or {})
    raw_h35 = raw_settings.pop("handoff_35b", None) or {}
    raw_tj = raw_settings.pop("testjobs", None) or {}
    raw_units = raw_settings.pop("units", None) or {}
    raw_stt = raw_settings.pop("stt", None) or {}
    # t2654: o bloco do embedder sob demanda sai do `_build` (tem validacao propria, como o
    # `stt`, e precisa ver `units`/`testjobs`/`nontext_routes` ja' montados).
    raw_embed = raw_settings.pop("embed", None) or {}
    # F-106: bloco de midia tem validacao propria (precisa das unidades do pool).
    raw_media = raw_settings.pop("media", None) or {}
    settings = _build(Settings, raw_settings)
    # t2423/F-095: defaults de corpo por modelo da fachada. Fail-closed nas duas pontas:
    # um alias que a fachada nao conhece (nunca chegaria na engine) e um valor nao-escalar
    # (o corpo tem de continuar JSON plano e legivel pela engine) reprovam a config.
    known_models = set(d.get("models") or [])
    for b in backends:
        known_models.update(b.models or ())
        known_models.update((b.model_aliases or {}).keys())
    for model, defaults in settings.model_body_defaults.items():
        if model not in known_models:
            raise ValueError(f"settings.model_body_defaults: modelo {model!r} nao declarado "
                             "em `models` nem em nenhum backend/model_aliases")
        if not isinstance(defaults, dict) or not defaults:
            raise ValueError(f"settings.model_body_defaults.{model}: mapa nao vazio esperado")
        for key, value in defaults.items():
            if not isinstance(key, str) or not key:
                raise ValueError(f"settings.model_body_defaults.{model}: chave de corpo invalida {key!r}")
            if isinstance(value, (dict, list)) or value is None:
                raise ValueError(f"settings.model_body_defaults.{model}.{key}: valor escalar esperado")
    if raw_units:
        settings.units = _units(raw_units, {b.name for b in backends})
    # t2509 #7: a folga unica do tmpfs (0 = nao declarada; ver `kv/snapshot.py`).
    if settings.min_free_bytes < 0:
        raise ValueError("settings.min_free_bytes nao pode ser negativo (0 = nao declarada)")
    # t2503/F-298: orcamento do tmpfs (so' quando declarado; ver `_vault_budget`).
    _vault_budget(settings.units.scheduler.vault, settings)
    # t2724 #1/#2: orcamento unico por classes e retencao por valor (validados mesmo com as
    # flags desligadas — um bloco novo nao pode so' quebrar no dia em que alguem liga).
    _vault_pool(settings.units.scheduler.vault, settings)
    _vault_value(settings.units.scheduler.vault, settings)
    _kv_value_settings(settings)
    # t2720/F-591: admissao por assento (P3). Validado mesmo com a flag desligada — a config
    # viva nao pode ganhar um bloco que so' quebra quando alguem liga (regra do resto do
    # arquivo). Piso > teto ou retentativas negativas viram espera sem sentido.
    if (type(settings.admission_seat_min_s) not in (int, float)
            or not math.isfinite(float(settings.admission_seat_min_s))
            or settings.admission_seat_min_s < 0):
        raise ValueError('settings.admission_seat_min_s deve ser numero >= 0 e finito')
    if (type(settings.admission_seat_max_s) not in (int, float)
            or not math.isfinite(float(settings.admission_seat_max_s))
            or float(settings.admission_seat_max_s) < float(settings.admission_seat_min_s)):
        raise ValueError('settings.admission_seat_max_s deve ser finito e >= admission_seat_min_s')
    if (type(settings.admission_seat_switch_s) not in (int, float)
            or not math.isfinite(float(settings.admission_seat_switch_s))
            or settings.admission_seat_switch_s < 0):
        raise ValueError('settings.admission_seat_switch_s deve ser numero >= 0 (0 = so medido)')
    if type(settings.admission_seat_retries) is not int or settings.admission_seat_retries < 0:
        raise ValueError('settings.admission_seat_retries deve ser inteiro >= 0 (0 = sem retentativa)')
    # L1/t2877: espera in-band. Validado mesmo com `wait_stream_s = 0` (default): um bloco que
    # so' quebra no dia em que alguem liga a flag seria a pior forma de descobrir o erro.
    for name in ('wait_stream_s', 'wait_stream_after_s', 'wait_stream_every_s'):
        valor = getattr(settings, name)
        if type(valor) not in (int, float) or not math.isfinite(float(valor)) or valor < 0:
            raise ValueError(f'settings.{name} deve ser numero >= 0 e finito')
    if settings.wait_stream_s > 0 and float(settings.wait_stream_every_s) <= 0:
        raise ValueError('settings.wait_stream_every_s deve ser > 0 quando wait_stream_s > 0 '
                         '(sem intervalo nao ha chunk de espera)')
    if settings.kv_tiers_prefetch_mode not in ('pagecache', 'tmpfs'):
        raise ValueError('settings.kv_tiers_prefetch_mode deve ser pagecache ou tmpfs')
    for name in ('kv_tiers_prefetch_chunk_bytes', 'kv_tiers_prefetch_max_bytes',
                 'kv_tiers_prefetch_queue', 'kv_tiers_audit_queue'):
        if getattr(settings, name) <= 0:
            raise ValueError(f'settings.{name} deve ser positivo')
    for name in ('kv_tiers_prefetch_wait_s', 'kv_tiers_audit_retry_s', 'kv_tiers_audit_sweep_s'):
        if getattr(settings, name) < 0:
            raise ValueError(f'settings.{name} nao pode ser negativo')
    # t2416/F-088: histerese do caminho direto de saude (sem ponte), coerente com a t2413.
    if type(settings.health_failures) is not int or settings.health_failures < 1:
        raise ValueError('settings.health_failures deve ser inteiro >= 1 (1 = fail-closed na 1a amostra)')
    if settings.health_absent_hold_s < 0:
        raise ValueError('settings.health_absent_hold_s nao pode ser negativo (0 = sem histerese)')
    # t2471/F-199: prazo total do `App._start` (0 = desligado, comportamento antigo).
    if (type(settings.start_timeout_s) not in (int, float)
            or not math.isfinite(settings.start_timeout_s) or settings.start_timeout_s < 0):
        raise ValueError('settings.start_timeout_s deve ser numero >= 0 (0 = sem prazo)')
    # t2869: carga legitima (`503 Loading model`) e prazo que estica com progresso.
    if type(settings.engine_loading_hold) is not bool:
        raise ValueError('settings.engine_loading_hold deve ser booleano')
    if (type(settings.loading_max_s) not in (int, float)
            or not math.isfinite(settings.loading_max_s) or settings.loading_max_s < 0):
        raise ValueError('settings.loading_max_s deve ser numero >= 0 (0 = sem teto de carga)')
    if (type(settings.start_timeout_max_s) not in (int, float)
            or not math.isfinite(settings.start_timeout_max_s)
            or (settings.start_timeout_max_s < 0 and settings.start_timeout_max_s != -1)):
        raise ValueError('settings.start_timeout_max_s deve ser -1 (automatico), 0 (sem teto) '
                         'ou um numero positivo de segundos')
    if raw_h35:
        settings.handoff_35b = _build(Handoff35, raw_h35)
    if raw_tj:
        settings.testjobs = _testjobs(raw_tj, {b.name for b in backends})
    if raw_stt:
        settings.stt = _stt(raw_stt, settings)
    if raw_embed:
        settings.embed = _embed(raw_embed, settings)
    if raw_media:
        from .media import parse_media
        settings.media = parse_media(raw_media, known_units=set(settings.units.units) or None)
    sources = settings.units.scheduler.gpu_queue_sources
    if sources and not (settings.units.enabled and settings.units.scheduler.enabled):
        raise ValueError("gpu_queue_sources exige units/scheduler enabled")
    referenced_units = {u for mode in settings.units.modes.values()
                        for p in mode.placements for u in p.units}
    if sources and referenced_units - sources.keys():
        raise ValueError("gpu_queue_sources: todas as unidades de placements exigem fonte de fila")
    for unit, board in sources.items():
        source = settings.testjobs.boards.get(board)
        if source is None or not source.executor_url:
            raise ValueError(f"gpu_queue_sources.{unit}: executor nao configurado: {board}")
    h35 = settings.handoff_35b
    if h35.enabled:
        src = next((b for b in backends if b.name == h35.source), None)
        dst = next((b for b in backends if b.name == h35.target), None)
        if src is None or dst is None or src is dst:
            raise ValueError("handoff_35b: source/target devem ser backends distintos e existentes")
        if src.router or not dst.router or src.overflow or dst.overflow:
            raise ValueError("handoff_35b: origem direta (sem overflow), destino router")
        known = {m for v in dst.modes.values() for m in v}
        if h35.router_model not in known:
            raise ValueError("handoff_35b: router_model fora dos modos do destino")
        if not h35.models or h35.min_tokens <= 0:
            raise ValueError("handoff_35b: models e min_tokens obrigatorios")
        if not h35.ctl_url:
            raise ValueError("handoff_35b: ctl_url obrigatorio")
    if settings.handoff_enabled:
        pair = [next((b for b in backends if b.name == n), None)
                for n in (settings.handoff_source, settings.handoff_target)]
        if any(b is None for b in pair) or pair[0] is pair[1]:
            raise ValueError("handoff: source/target devem ser backends distintos")
        if any(b.overflow for b in pair) or pair[0].router:
            raise ValueError("handoff: origem direta; destino direto ou router (sem overflow)")
        if pair[1].router:
            known = {m for v in pair[1].modes.values() for m in v}
            if pair[1].handoff_model not in known:
                raise ValueError("handoff: destino router exige handoff_model entre os modelos dos modos")
            if pair[1].handoff_model in pair[1].no_slot_save:
                raise ValueError("handoff: handoff_model nao pode estar em no_slot_save")
        if any(b.np < 1 for b in pair):
            raise ValueError("handoff: np deve ser positivo")
        if not settings.handoff_models or settings.handoff_min_tokens <= 0 or settings.handoff_timeout_s <= 0:
            raise ValueError("handoff: modelos, limiar e timeout obrigatorios")
        if settings.handoff_transport not in ("shared", "copy"):
            raise ValueError("handoff: transporte deve ser shared ou copy")
        if not settings.handoff_source_dir or not settings.handoff_target_dir:
            raise ValueError("handoff: diretorios de slots obrigatorios")
        if any(not b.handoff_model_path or not b.handoff_gguf_path or not b.handoff_state_format for b in pair):
            raise ValueError("handoff: identidade GGUF e contrato de estado obrigatorios")
        if pair[0].handoff_state_format != pair[1].handoff_state_format:
            raise ValueError("handoff: contratos de estado diferentes")
    # t2916: os backends que EXIGEM o descritor (`handoff_require_descriptor`) formam pares pelo
    # `handoff_state_format`. Dois backends do mesmo contrato com `handoff_preset` diferente so'
    # poderiam falhar na primeira sessao, no gate de descritor (`rs_seq`/KV por camada) — o lugar
    # certo de recusar e' o `validate` do arquivo, nao a janela de producao.
    por_formato: dict[str, list[BackendCfg]] = {}
    for b in backends:
        if b.handoff_require_descriptor:
            if not b.handoff_state_format:
                raise ValueError(f"backend {b.name}: handoff_require_descriptor exige handoff_state_format")
            por_formato.setdefault(b.handoff_state_format, []).append(b)
    for fmt, grupo in por_formato.items():
        presets = {tuple(sorted(b.handoff_preset.items())) for b in grupo}
        if len(presets) > 1:
            raise ValueError(f"handoff: backends {[b.name for b in grupo]} declaram o mesmo contrato "
                             f"{fmt} com handoff_preset diferente")
    return Config(
        backends=backends,
        settings=settings,
        models=list(d.get("models", ["pool"])),
        host=d.get("host", "0.0.0.0"),
        port=int(d.get("port", 8100)),
    )


def load(path: str) -> Config:
    with open(path, encoding="utf-8") as f:
        return from_dict(yaml.safe_load(f) or {})
