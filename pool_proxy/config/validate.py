"""Validacao da configuracao do pool-proxy (DESENHO F3).

Chave desconhecida reprova; as regras por backend/placa continuam identicas as
de `config.py` (movidas verbatim).
"""
from __future__ import annotations

import ipaddress
from dataclasses import fields
from typing import Any
from urllib.parse import urlsplit

import yaml

from .schema import (AdmissionCfg, BackendCfg, Config, Handoff35, HandoffV4Cfg, ModePolicy,
                     ParkModeCfg, PlacementCfg, ProductCfg, Settings, TestJobsBoard,
                     TestJobsCfg, TestJobsPolicy, UnitCfg, UnitModePolicy, UnitsCfg)

def _build(cls, data: dict[str, Any]):
    allowed = {f.name for f in fields(cls)}
    unknown = set(data) - allowed
    if unknown:
        raise ValueError(f"{cls.__name__}: chaves desconhecidas {sorted(unknown)}")
    return cls(**data)


def _backend(d: dict[str, Any]) -> BackendCfg:
    d = dict(d)
    pol = d.pop("mode_policy", None) or {}
    b = _build(BackendCfg, d)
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
    """URL do executor so faz sentido dentro da rede interna, sem credencial embutida ()."""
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
        #: `allow_gpu_jobs` sem `executor_url` continua sendo o caminho local do protótipo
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


def _units(raw: dict[str, Any], backends: set[str]) -> UnitsCfg:
    """Bloco `settings.units` (/R7). Chave desconhecida reprova, como no resto da config.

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
    handoff = raw.pop("handoff", None) or {}
    cfg = _build(UnitsCfg, raw)
    cfg.policy = _build(UnitModePolicy, raw_policy)
    cfg.admission = _build(AdmissionCfg, admission)
    cfg.handoff = _build(HandoffV4Cfg, handoff)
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
        if u.rpc not in ("", "server", "client"):
            raise ValueError(f"units: unidade {name} com rpc fora de server/client")
    cfg.products = {name: _build(ProductCfg, dict(p or {})) for name, p in raw_products.items()}
    for name, p in cfg.products.items():
        unknown = set(p.prefer) - set(cfg.units)
        if unknown:
            raise ValueError(f"units.products.{name}: unidade desconhecida {sorted(unknown)}")
        if p.ctx_min < 0:
            raise ValueError(f"units.products.{name}: ctx_min negativo")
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
    for f in ("mode_min_s", "mode_dwell_s", "mode_switch_timeout_s", "drain_timeout_s",
              "mode_fail_backoff_s", "eval_interval_s"):
        if getattr(cfg, f) < 0:
            raise ValueError(f"units: {f} negativo")
    if cfg.eval_interval_s <= 0:
        raise ValueError("units: eval_interval_s deve ser positivo")
    for f in ("drain_timeout_s", "switch_timeout_s", "fail_backoff_s", "eval_interval_s"):
        if getattr(cfg.policy, f) < 0:
            raise ValueError(f"units.policy: {f} negativo")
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
    settings = _build(Settings, raw_settings)
    if raw_units:
        settings.units = _units(raw_units, {b.name for b in backends})
    if settings.kv_tiers_prefetch_mode not in ('pagecache', 'tmpfs'):
        raise ValueError('settings.kv_tiers_prefetch_mode deve ser pagecache ou tmpfs')
    for name in ('kv_tiers_prefetch_chunk_bytes', 'kv_tiers_prefetch_max_bytes',
                 'kv_tiers_prefetch_queue', 'kv_tiers_audit_queue'):
        if getattr(settings, name) <= 0:
            raise ValueError(f'settings.{name} deve ser positivo')
    for name in ('kv_tiers_prefetch_wait_s', 'kv_tiers_audit_retry_s', 'kv_tiers_audit_sweep_s'):
        if getattr(settings, name) < 0:
            raise ValueError(f'settings.{name} nao pode ser negativo')
    if raw_h35:
        settings.handoff_35b = _build(Handoff35, raw_h35)
    if raw_tj:
        settings.testjobs = _testjobs(raw_tj, {b.name for b in backends})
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
