"""Bloco `settings.media` — produtos de midia autogerenciados pelo pool (F-106).

Desenho: `ai_docs/design/midia-pool-20261210.md` (plano) e
`ai_docs/design/midia-pool-impl-20261210.md` (implementacao E0..E6).

Tres tipos de produto, mesmo ciclo de vida (sob demanda, `hold`, `Retry-After` honesto,
descarga por ociosidade, lease de placa):

* `tts`   — ladder de backends por alias (`/v1/audio/speech`);
* `stt`   — pernas extras de transcricao (ex.: `whisper-fw` com `words[]`), rota propria
            para nao virar um segundo dono da cadeia `settings.stt`;
* `comfy` — instancias ComfyUI por placa + workflows multi-etapas (fila de jobs, 202).

Validacao propria e fail-closed (chave desconhecida reprova, como no resto da config).
Default `enabled: false`: sem o bloco nada existe (nem rota, nem task, nem atuador).
"""
from __future__ import annotations

import re
from dataclasses import fields
from typing import Any

from .schema import (CPU, ComfyWorkflowCfg, MediaAliasCfg, MediaBackendCfg, MediaCfg,
                     MediaProductCfg)

KINDS = ("tts", "stt", "comfy")
__all__ = ["CPU", "KINDS", "ComfyWorkflowCfg", "MediaAliasCfg", "MediaBackendCfg", "MediaCfg",
           "MediaProductCfg", "parse_media"]
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._@:/-]{0,127}$")


def _build(cls, data: dict[str, Any], where: str):
    if not isinstance(data, dict):
        raise ValueError(f"{where}: mapa esperado")
    allowed = {f.name for f in fields(cls)}
    unknown = set(data) - allowed
    if unknown:
        raise ValueError(f"{where}: chaves desconhecidas {sorted(unknown)}")
    return cls(**data)


def _num(where: str, value: Any, *, minimum: float = 0.0) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < minimum:
        raise ValueError(f"{where}: numero >= {minimum} esperado")
    return float(value)


def parse_media(raw: dict[str, Any] | None, *, known_units: set[str] | None = None) -> MediaCfg:
    """Monta e valida `settings.media`. Bloco vazio = desligado (default)."""
    raw = dict(raw or {})
    raw_backends = raw.pop("backends", None) or {}
    raw_products = raw.pop("products", None) or {}
    cfg = _build(MediaCfg, raw, "settings.media")
    cfg.action_timeout_s = _num("media.action_timeout_s", cfg.action_timeout_s, minimum=1)
    if not isinstance(cfg.command, list) or not all(isinstance(t, str) for t in cfg.command):
        raise ValueError("media.command: lista de strings esperada")
    for card, vram in dict(cfg.cards).items():
        _num(f"media.cards.{card}", vram, minimum=1)
    if not isinstance(raw_backends, dict):
        raise ValueError("media.backends: mapa nome -> backend esperado")
    backends: dict[str, MediaBackendCfg] = {}
    for key, rb in raw_backends.items():
        rb = dict(rb or {})
        if rb.setdefault("name", key) != key:
            raise ValueError(f"media.backends.{key}: name diverge da chave")
        b = _build(MediaBackendCfg, rb, f"media.backends.{key}")
        where = f"media.backends.{key}"
        if not isinstance(key, str) or not _NAME_RE.match(key):
            raise ValueError(f"{where}: name invalido")
        if b.kind not in KINDS:
            raise ValueError(f"{where}: kind deve ser um de {KINDS}")
        if not b.url.startswith(("http://", "https://")):
            raise ValueError(f"{where}: url http(s) obrigatoria")
        if b.always_on:
            if b.unit:
                raise ValueError(f"{where}: always_on nao tem unit (o pool nao a moveria)")
        else:
            if not b.unit or not b.host or not _NAME_RE.match(b.unit) or not _NAME_RE.match(b.host):
                raise ValueError(f"{where}: host+unit obrigatorios (ou always_on: true)")
        if b.card != CPU:
            if known_units is not None and b.card not in known_units:
                raise ValueError(f"{where}: placa {b.card!r} nao e' unidade do pool")
            if int(b.vram_mib) <= 0:
                raise ValueError(f"{where}: backend de GPU exige vram_mib > 0")
        _num(f"{where}.ready_s", b.ready_s, minimum=1)
        if b.words and b.kind != "stt":
            raise ValueError(f"{where}: words so vale para stt")
        backends[b.name] = b
    cfg.backends = backends
    products: dict[str, MediaProductCfg] = {}
    if not isinstance(raw_products, dict):
        raise ValueError("media.products: mapa esperado")
    seen_alias: dict[str, str] = {}
    comfy_instances: set[str] = set()
    for name, rp in raw_products.items():
        rp = dict(rp or {})
        raw_aliases = rp.pop("aliases", None) or {}
        raw_wf = rp.pop("workflows", None) or {}
        p = _build(MediaProductCfg, rp, f"media.products.{name}")
        p.name = name
        where = f"media.products.{name}"
        if p.kind not in KINDS:
            raise ValueError(f"{where}: kind deve ser um de {KINDS}")
        for k in ("wait_s", "wait_busy_s", "wait_window_s", "idle_s", "request_timeout_s", "poll_s"):
            setattr(p, k, _num(f"{where}.{k}", getattr(p, k)))
        if int(p.max_queue) < 0 or int(p.retry_after_s) < 1:
            raise ValueError(f"{where}: max_queue >= 0 e retry_after_s >= 1")
        p.aliases = {}
        for alias, ra in dict(raw_aliases).items():
            a = _build(MediaAliasCfg, dict(ra or {}), f"{where}.aliases.{alias}")
            aw = f"{where}.aliases.{alias}"
            if alias in seen_alias:
                raise ValueError(f"{aw}: alias ja' declarado em {seen_alias[alias]}")
            seen_alias[alias] = name
            if not a.chain:
                raise ValueError(f"{aw}: chain vazia")
            for bn in a.chain:
                b = backends.get(bn)
                if b is None:
                    raise ValueError(f"{aw}: backend desconhecido {bn!r}")
                if b.kind != p.kind:
                    raise ValueError(f"{aw}: backend {bn} e' {b.kind}, produto e' {p.kind}")
                if a.words and not b.words:
                    raise ValueError(f"{aw}: promete words[] e {bn} nao entrega")
            if a.clone and (a.fallback or len(a.chain) > 1):
                raise ValueError(f"{aw}: clonagem nunca cai de degrau (S2)")
            if len(a.chain) > 1 and not a.fallback:
                raise ValueError(f"{aw}: cadeia > 1 exige fallback: true explicito (S1)")
            p.aliases[alias] = a
        if p.kind == "comfy":
            if not p.instances:
                raise ValueError(f"{where}: comfy exige instances")
            for inst in p.instances:
                b = backends.get(inst)
                if inst in comfy_instances:
                    raise ValueError(f"{where}: instancia comfy compartilhada: {inst}")
                comfy_instances.add(inst)
                if b is None or b.kind != "comfy" or b.always_on or b.card == CPU:
                    raise ValueError(f"{where}: instancia {inst!r} nao e' backend comfy")
            p.workflows = {}
            for wn, rw in dict(raw_wf).items():
                w = _build(ComfyWorkflowCfg, dict(rw or {}), f"{where}.workflows.{wn}")
                w.max_s = _num(f"{where}.workflows.{wn}.max_s", w.max_s, minimum=1)
                inst_cards = {backends[i].card for i in p.instances}
                fora = set(w.cards) - inst_cards
                if fora:
                    raise ValueError(f"{where}.workflows.{wn}: placas sem instancia {sorted(fora)}")
                p.workflows[wn] = w
            if not p.workflows:
                raise ValueError(f"{where}: comfy exige ao menos um workflow")
            if int(p.max_jobs) < 1:
                raise ValueError(f"{where}: max_jobs >= 1")
        elif not p.aliases:
            raise ValueError(f"{where}: {p.kind} exige aliases")
        products[name] = p
    cfg.products = products
    if cfg.enabled and not products:
        raise ValueError("media.enabled sem produtos")
    return cfg
