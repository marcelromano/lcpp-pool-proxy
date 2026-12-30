"""Validacao do bloco `settings.pd` (teto de prompt no lote misto via `/pd`).

Separado de `validate.py` para manter o parser estrito de `schema.py` e o teto
de tamanho dos modulos legados: o bloco `pd` tem regras proprias (allowlist de
backends, faixas de tempo e piso de `max_prompt_tok`) e default desligado.
"""
from __future__ import annotations

import math
from dataclasses import fields

from .schema import PdCfg, PdLimitsCfg

CLASSES_LOTE = ("interativo", "lote")


def _finito(valor, nome: str) -> float:
    if type(valor) not in (int, float) or not math.isfinite(float(valor)):
        raise ValueError(f"{nome} deve ser numero finito")
    return float(valor)


def _inteiro(valor, nome: str, minimo: int = 0) -> int:
    if type(valor) is not int or valor < minimo:
        raise ValueError(f"{nome} deve ser inteiro >= {minimo}")
    return valor


def _sem_desconhecidas(cls, data, rotulo: str) -> None:
    permitidas = {f.name for f in fields(cls)}
    desconhecidas = set(data) - permitidas
    if desconhecidas:
        raise ValueError(f"{rotulo}: chaves desconhecidas {sorted(desconhecidas)}")


def _limites(raw, backends: set[str], max_prompt_tok: int) -> dict[str, PdLimitsCfg]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError("settings.pd.limites deve ser mapa backend -> {n_batch, n_ubatch}")
    out: dict[str, PdLimitsCfg] = {}
    for nome, item in raw.items():
        if not isinstance(nome, str) or nome not in backends:
            raise ValueError(f"settings.pd.limites: backend {nome!r} fora da allowlist")
        if not isinstance(item, dict):
            raise ValueError(f"settings.pd.limites.{nome}: mapa n_batch/n_ubatch esperado")
        _sem_desconhecidas(PdLimitsCfg, item, f"settings.pd.limites.{nome}")
        cfg = PdLimitsCfg(**item)
        ficou = _inteiro(cfg.n_batch, f"settings.pd.limites.{nome}.n_batch")
        ubatch = _inteiro(cfg.n_ubatch, f"settings.pd.limites.{nome}.n_ubatch")
        if (ficou == 0) != (ubatch == 0):
            raise ValueError(
                f"settings.pd.limites.{nome}: n_batch e n_ubatch tem de vir juntos (0 = sem fonte)")
        if ficou and not (1 <= ubatch <= ficou):
            raise ValueError(
                f"settings.pd.limites.{nome}: exige 1 <= n_ubatch <= n_batch")
        if ficou and max_prompt_tok > 0:
            piso = max(1, ubatch // 4)
            if max_prompt_tok < piso:
                raise ValueError(
                    f"settings.pd.max_prompt_tok={max_prompt_tok} menor que o piso "
                    f"n_ubatch // 4 = {piso} de {nome}")
        out[nome] = PdLimitsCfg(n_batch=ficou, n_ubatch=ubatch)
    return out


def _lote_models(raw) -> dict[str, str]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError("settings.pd.lote_models deve ser mapa modelo -> classe")
    out: dict[str, str] = {}
    for modelo, classe in raw.items():
        if not isinstance(modelo, str) or not modelo.strip():
            raise ValueError("settings.pd.lote_models: nome de modelo invalido")
        if classe not in CLASSES_LOTE:
            raise ValueError(
                f"settings.pd.lote_models.{modelo}: classe deve ser interativo ou lote")
        out[modelo] = classe
    return out


def _share(raw) -> dict[str, int]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError("settings.pd.share deve ser mapa classe -> inteiro")
    out: dict[str, int] = {}
    for classe, valor in raw.items():
        if classe not in CLASSES_LOTE:
            raise ValueError(f"settings.pd.share: classe {classe!r} invalida")
        if type(valor) is not int or not 0 <= valor <= 95:
            raise ValueError(f"settings.pd.share.{classe} deve ser inteiro em 0..95")
        out[classe] = valor
    return out


def parse_pd(raw, backends) -> PdCfg:
    """Le e valida `settings.pd`; `backends` e' a allowlist de nomes configurados."""
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError("settings.pd deve ser mapa")
    _sem_desconhecidas(PdCfg, raw, "settings.pd")
    data = dict(raw)
    raw_limites = data.pop("limites", None)
    raw_lote = data.pop("lote_models", None)
    raw_share = data.pop("share", None)
    cfg = PdCfg(**data)
    if type(cfg.enabled) is not bool:
        raise ValueError("settings.pd.enabled deve ser booleano")
    if not isinstance(cfg.kill_file, str) or not cfg.kill_file.strip():
        raise ValueError("settings.pd.kill_file deve ser string nao vazia")
    if _finito(cfg.tick_s, "settings.pd.tick_s") <= 0:
        raise ValueError("settings.pd.tick_s deve ser > 0")
    if _finito(cfg.timeout_s, "settings.pd.timeout_s") <= 0:
        raise ValueError("settings.pd.timeout_s deve ser > 0")
    if _finito(cfg.recheck_s, "settings.pd.recheck_s") < 0:
        raise ValueError("settings.pd.recheck_s deve ser >= 0")
    max_prompt = _inteiro(cfg.max_prompt_tok, "settings.pd.max_prompt_tok")
    if cfg.mode not in ("off", "on", "auto"):
        raise ValueError("settings.pd.mode deve ser off, on ou auto")
    if type(cfg.share_on) is not int or not 0 <= cfg.share_on <= 95:
        raise ValueError("settings.pd.share_on deve ser inteiro em 0..95")
    min_prefill = _inteiro(cfg.min_prefill_tokens, "settings.pd.min_prefill_tokens")
    min_dwell = _finito(cfg.min_dwell_s, "settings.pd.min_dwell_s")
    if min_dwell < 0:
        raise ValueError("settings.pd.min_dwell_s deve ser >= 0")
    cooldown = _finito(cfg.cooldown_s, "settings.pd.cooldown_s")
    if cooldown < 0:
        raise ValueError("settings.pd.cooldown_s deve ser >= 0")
    http_timeout = cfg.http_timeout_s
    if http_timeout is not None:
        http_timeout = _finito(http_timeout, "settings.pd.http_timeout_s")
        if http_timeout <= 0:
            raise ValueError("settings.pd.http_timeout_s deve ser > 0")
    return PdCfg(
        enabled=cfg.enabled,
        kill_file=cfg.kill_file,
        tick_s=float(cfg.tick_s),
        timeout_s=float(cfg.timeout_s),
        recheck_s=float(cfg.recheck_s),
        max_prompt_tok=max_prompt,
        limites=_limites(raw_limites, set(backends), max_prompt),
        lote_models=_lote_models(raw_lote),
        share=_share(raw_share),
        mode=cfg.mode,
        share_on=cfg.share_on,
        min_prefill_tokens=min_prefill,
        min_dwell_s=min_dwell,
        cooldown_s=cooldown,
        http_timeout_s=http_timeout,
    )
