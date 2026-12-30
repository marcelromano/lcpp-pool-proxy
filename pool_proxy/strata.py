"""Ajustes opt-in para engine Strata (por backend, desligados por padrao).

O pool fala llama.cpp; um backend Strata convive com os demais atras de flags por
backend. Nada aqui muda o caminho default: cada funcao so entra quando o cfg do
backend pede, e recusa explicita nunca vira fallback silencioso.
"""
from __future__ import annotations

import json
import logging
from collections.abc import Mapping

_log = logging.getLogger("pool_proxy.handoff")

#: Formato publico do contrato STRSESS portavel (strata-hetero-dev#72).
STRSS_PORTABLE_FORMAT = "strata-strsess-v3-portable"
#: Versoes STRSESS que o pool reconhece: v3 portavel e leitura de v1/v2 na transicao.
STRSS_VERSIONS = (1, 2, 3)
STRSS_PORTABLE_VERSION = 3
_PORTABLE_FIELDS = ("handoff_state_format", "model_digest", "tokenizer_digest", "kv_type")
_STRSS_HINT_KEYS = ("handoff_state_format", "contract", "kv_layout", "family")


def is_strsess(contract) -> bool:
    """True para contrato/entrada STRSESS (v1/v2 legado ou v3 portavel)."""
    if not isinstance(contract, Mapping):
        return False
    text = " ".join(str(contract.get(key) or "") for key in _STRSS_HINT_KEYS).lower()
    if "strsess" in text or STRSS_PORTABLE_FORMAT in text:
        return True
    return (contract.get("state_version") in STRSS_VERSIONS
            and "portable_layout" in contract and "strata" in text)


def is_portable(contract) -> bool:
    """Contrato STRSESS v3 portavel: `state_version == 3` e `portable_layout: true`."""
    if not isinstance(contract, Mapping):
        return False
    version = contract.get("state_version")
    return (type(version) is int and version == STRSS_PORTABLE_VERSION
            and contract.get("portable_layout") is True)


def portable_pair(source, target) -> bool:
    """Par STRSESS v3 portavel dos dois lados (campos de identidade ainda a comparar)."""
    return (is_strsess(source) and is_strsess(target)
            and is_portable(source) and is_portable(target))


def _endpoint_identity(facts) -> tuple[str, str, str, str]:
    """Identidade completa da engine: `engine_id` autenticado, alias, model e filho."""
    return (
        str(getattr(facts, "engine_id", "") or ""),
        str(getattr(facts, "backend", "") or ""),
        str(getattr(facts, "model", "") or ""),
        str(getattr(facts, "child", "") or ""),
    )


def same_endpoint(source_facts, target_facts) -> bool:
    """Mesma engine: mesmo objeto de facts ou identidade completa igual.

    O alias do router (`backend`) sozinho nao basta: dois filhos distintos do mesmo
    router compartilham o alias, mas tem `engine_id`/model/child proprios.
    """
    if source_facts is target_facts:
        return True
    left, right = _endpoint_identity(source_facts), _endpoint_identity(target_facts)
    if not any(left) or not any(right):
        return False
    return left == right


def _portable_value(contract: Mapping, field: str) -> str:
    value = contract.get(field)
    if (value is None or value == "") and field == "handoff_state_format":
        for key in ("contract", "kv_layout"):
            if contract.get(key) == STRSS_PORTABLE_FORMAT:
                return STRSS_PORTABLE_FORMAT
        return ""
    return value if isinstance(value, str) else ""


def portable_field_mismatch(blob, engine) -> str:
    """Primeiro campo divergente entre dois contratos portaveis ("" = compativel)."""
    if not (is_portable(blob) and is_portable(engine)):
        return "not_portable"
    for field in _PORTABLE_FIELDS:
        left, right = _portable_value(blob, field), _portable_value(engine, field)
        if not left or not right or left != right:
            return field
    return ""


def strsess_cross_allowed(blob, engine):
    """Veredito cross-engine STRSESS: True aceita, False recusa, None nao e STRSESS.

    Portavel so' aceita com os quatro campos de identidade iguais (backend e layer_split
    ficam de fora); legado nao portavel nunca cruza para outra engine.
    """
    if not (is_strsess(blob) or is_strsess(engine)):
        return None
    return portable_field_mismatch(blob, engine) == ""


def _version_set(contract: Mapping, key: str, fallback) -> set[int]:
    raw = contract.get(key)
    values = {v for v in raw if type(v) is int and v >= 1} if isinstance(raw, (list, tuple)) else set()
    if not values and type(fallback) is int and fallback >= 1:
        values = {fallback}
    return values


def strsess_version_ok(blob, engine) -> bool:
    """Leitura STRSESS blob->engine pela versao EFETIVA do blob e pela lista do destino.

    O blob vale pela `state_version` que ele efetivamente tem (que precisa estar tambem no
    `write_versions` declarado por quem gravou) e o destino precisa anunciar essa versao em
    `read_versions`; ser v3 nao amplia a leitura anunciada pelo destino.
    """
    if not isinstance(blob, Mapping) or not isinstance(engine, Mapping):
        return False
    blob_version = blob.get("state_version")
    engine_version = engine.get("state_version")
    if blob_version not in STRSS_VERSIONS or engine_version not in STRSS_VERSIONS:
        return blob_version == engine_version
    writes = _version_set(blob, "write_versions", blob_version)
    if blob_version not in writes:
        return False
    return blob_version in _version_set(engine, "read_versions", engine_version)


def migration_reason(source, target, *, same_engine: bool) -> str:
    """Motivo de incompatibilidade de migracao STRSESS normalizada ("" = compativel).

    Portavel v3 cruza engines so' com os quatro campos de identidade iguais e leitura
    compativel; v1/v2 (ou v3 nao portavel) so' vai para a mesma engine que gravou o blob,
    mesmo quando os contratos sao identicos.
    """
    if is_portable(source) and is_portable(target):
        why = portable_field_mismatch(source, target)
        if why:
            return f"strata_portable_{why}_mismatch"
        if not strsess_version_ok(source, target):
            return "state_version_mismatch"
        return ""
    if source != target:
        return "strata_contract_mismatch"
    if not same_engine:
        return "strata_not_portable"
    return ""


#: Corpo de erro HTTP 409 da Strata be4367b6 quando a engine reiniciou e a epoch do
#: cliente e' antiga (`OLD_EPOCH` / `ENGINE_RESTART_ERROR`).
_EPOCH_RESTART_MARKERS = ("old_epoch", "engine_restart_error", "engine_restart")


def strata_flags(cfg) -> bool:
    """Backend Strata: qualquer uma das flags opt-in (`strata_dialect` / `slotops_strata_compat`)."""
    return bool(getattr(cfg, "strata_dialect", False)
                or getattr(cfg, "slotops_strata_compat", False))


def old_epoch_error(exc) -> bool:
    """409 `OLD_EPOCH` / `ENGINE_RESTART_ERROR` da Strata (restart da engine).

    So' o par status + marcador no corpo conta; qualquer outro 409 permanece ambiguo.
    """
    if getattr(exc, "status", None) != 409:
        return False
    body = getattr(exc, "body", None)
    text = getattr(exc, "text", "")
    blob = (json.dumps(body, default=str, ensure_ascii=False) if body is not None
            else str(text or "")).lower()
    return any(marker in blob for marker in _EPOCH_RESTART_MARKERS)


def old_epoch_reason(exc) -> str:
    """Motivo registrado para um `old_epoch_error` (para auditoria da invalidacao)."""
    blob = (json.dumps(getattr(exc, "body", None), default=str, ensure_ascii=False)
            if getattr(exc, "body", None) is not None else str(getattr(exc, "text", "") or "")).lower()
    if "engine_restart_error" in blob:
        return "strata_409_engine_restart_error"
    if "old_epoch" in blob:
        return "strata_409_old_epoch"
    return "strata_409_epoch_restart"


def held_tokens_trustworthy(cfg, observed_epoch, trusted_epoch) -> bool:
    """`/slots.held_tokens` e `slot_held` NAO zeram no restart da Strata (be4367b6).

    Com flags Strata ligadas, uma mudanca de `engine_epoch` invalida a crenca local de
    residencia/posse: o valor publicado pertence ao processo antigo e nao pode ser usado
    como prova de KV vivo. No fork (flags desligadas) nada muda.
    """
    if not strata_flags(cfg):
        return True
    if (isinstance(observed_epoch, str) and observed_epoch
            and isinstance(trusted_epoch, str) and trusted_epoch
            and observed_epoch != trusted_epoch):
        return False
    return True


def ledger_epoch(cfg, backend: str) -> str | None:
    """Ultima `engine_epoch` gravada no ledger de slot-operations do backend.

    A placa so' recebe `engine_epoch` no primeiro sample de saude; antes disso uma sessao
    ja' pode estar residente com KV gravado sob a epoch do ledger. Com flags Strata, essa
    epoch e' a referencia para detectar restart mesmo com `board.engine_epoch` ainda None.
    """
    import hashlib
    import sqlite3
    from pathlib import Path

    root = getattr(cfg, "slotops_ledger_dir", "")
    if not root:
        return None
    db = Path(root) / (".pool-slot-operations-"
                       + hashlib.sha256(backend.encode()).hexdigest()[:16] + ".sqlite3")
    if not db.is_file():
        return None
    try:
        with sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True) as conn:
            row = conn.execute("SELECT epoch FROM meta WHERE owner=? AND epoch IS NOT NULL "
                               "AND epoch!=''", ("backend:" + backend,)).fetchone()
            return row[0] if row else None
    except Exception:   # noqa: BLE001 - ledger ausente nao derruba a amostra de saude
        return None


def epoch_invalidation_record(backend: str, reason: str,
                              old_epoch: str | None, new_epoch: str | None) -> dict:
    """Registro do descarte da posse/residencia apos troca de epoch observada."""
    return {"backend": backend, "reason": reason,
            "old_epoch": old_epoch, "new_epoch": new_epoch,
            "slot_held_trusted": False, "held_tokens_trusted": False}


def stale_epoch_park_invalidated(sched, backend: str, before: int) -> bool:
    """True se um save de park disparou invalidacao Strata por 409 de epoch antiga."""
    inval = getattr(sched, "epoch_invalidations", None)
    if not isinstance(inval, list) or len(inval) <= before:
        return False
    rec = inval[-1]
    return (isinstance(rec, dict) and rec.get("backend") == backend
            and str(rec.get("reason", "")).startswith("strata_409_"))


def invalidate_epoch_residency(app, backend: str, reason: str,
                               old_epoch: str | None = None,
                               new_epoch: str | None = None) -> dict | None:
    """Descarta a crenca local de residencia/posse daquele backend apos troca de epoch.

    Atua somente com flags Strata; no fork/default e' no-op. Limpa `slot_sessions`/
    `slot_tokens`, marcas virtuais e o cache de `/slots` (com `held_tokens` da epoch
    antiga) e registra o motivo na scheduler para auditoria.
    """
    states = getattr(getattr(app, "pool", None), "states", {})
    cfg = getattr(states.get(backend), "cfg", None)
    if not strata_flags(cfg):
        return None
    sched = getattr(app, "scheduler", None)
    if sched is None:
        return None
    defer = getattr(sched, "_defer_window_epoch_park", None)
    if defer is None or not defer(backend, reason, old_epoch, new_epoch):
        sched.invalidate_board_sessions(backend, reason=reason,
                                        old_epoch=old_epoch, new_epoch=new_epoch)
    probe = getattr(app, "probe", None)
    slots_cache = getattr(probe, "_slots_cache", None)
    if isinstance(slots_cache, dict):
        slots_cache.pop(backend, None)
    _log.warning("strata epoch: backend=%s %s->%s motivo=%s; "
                 "slot_held e /slots.held_tokens da epoch antiga descartados",
                 backend, old_epoch or "-", new_epoch or "-", reason)
    return epoch_invalidation_record(backend, reason, old_epoch, new_epoch)


def erase_tolerant(cfg) -> bool:
    """`slotops_strata_compat`: aceita erase recusado sem apagar a marca privada."""
    return bool(getattr(cfg, "slotops_strata_compat", False))


def erase_refused(exc) -> bool:
    """Recusa explicita de erase (400/501/unsupported/failed) que nao apagou nada."""
    outcome = getattr(exc, "outcome", None)
    status = getattr(exc, "status", None)
    if outcome in ("erase_unsupported", "no_slot_save", "terminal_failed"):
        return True
    if outcome == "preaccept_rejected":
        return status in (400, 501)
    return status in (400, 501)


def note_erase_unsupported(metrics, backend: str, slot: int, exc) -> dict:
    """Log e metrica proprios; devolve o resultado que NAO conta como apagado."""
    _log.warning("erase_unsupported backend=%s slot=%s status=%s outcome=%s",
                 backend, slot, getattr(exc, "status", None), getattr(exc, "outcome", None))
    if metrics is not None:
        try:
            metrics._safe(metrics.erase_unsupported, backend)
        except Exception:    # noqa: BLE001 - metrica nunca derruba o pedido
            pass
    return {"n_erased": 0, "erase_unsupported": True}


def token_count(data) -> int:
    """`count` inteiro positivo ou tamanho de `tokens`/`ids` da resposta de `/tokenize`."""
    if not isinstance(data, dict):
        return 0
    count = data.get("count")
    if type(count) is int and count > 0:
        return count
    for key in ("tokens", "ids"):
        values = data.get(key)
        if isinstance(values, list) and values:
            return len(values)
    return 0


def prefill_request(path: str, prompt, slot: int) -> tuple[str, dict]:
    """Caminho e corpo do prefill sem gerar: `/v1/completions` troca n_predict por max_tokens."""
    if path == "/v1/completions":
        return path, {"prompt": prompt, "max_tokens": 0, "cache_prompt": True, "id_slot": slot}
    return "/completion", {"prompt": prompt, "n_predict": 0, "cache_prompt": True, "id_slot": slot}


def prefill_path_for(app, backend: str) -> str:
    """`prefill_completion_path` do backend dono do prefill, por nome."""
    st = getattr(getattr(app, "pool", None), "states", {}).get(backend)
    return getattr(getattr(st, "cfg", None), "prefill_completion_path", "/completion") or "/completion"


def token_ids(data) -> list[int] | None:
    """Lista de ids de `tokens`/`ids` da resposta de `/tokenize`, ou None se invalida."""
    if not isinstance(data, dict):
        return None
    for key in ("tokens", "ids"):
        values = data.get(key)
        if isinstance(values, list) and values and all(type(t) is int for t in values):
            return list(values)
    return None


def normalize_terminal(result, strata_compat: bool):
    """Strata `condemned` e' terminal fracassado: vira `failed`, nunca sucesso."""
    if strata_compat and isinstance(result, dict) and result.get("status") == "condemned":
        return {**result, "status": "failed"}
    return result


async def submit(store, request, endpoint, body, op_id):
    """POST de slot-op; Strata (`slotops_strata_compat`) responde a falha DEPOIS de aceitar como
    4xx/5xx com o op ja' terminal no ledger (server.py 90ea30e85, `slot_action`): devolve esse
    envelope (o fluxo segue para validacao + ACK) em vez de deixar o op `pending` para sempre."""
    try:
        return await request("POST", endpoint, body)
    except Exception as exc:
        if not getattr(store, "strata_compat", False) or getattr(exc, "status", None) is None:
            raise
        if old_epoch_error(exc):
            raise
        try:
            late = await request("GET", f"/slot-operations/{op_id}", None)
        except Exception:                 # noqa: BLE001 - 404 = nao aceito: o erro original vale
            raise exc from None
        if isinstance(late, dict) and late.get("op_id") == op_id and late.get("status") in (
                "completed", "failed", "cancelled_before_start"):
            _log.warning("slotops strata: op %s terminal %s depois de HTTP %s", op_id,
                         late.get("status"), getattr(exc, "status", None))
            return late
        raise


def prefill_refused(cfg) -> bool:
    """Origem `engine_kind: strata` nao faz prefill de handoff: o 90ea30e85 so' aceita `prompt`
    texto em `/v1/completions`, le `max_tokens: 0` como SEM teto e `/completion` e' 404."""
    return getattr(cfg, "engine_kind", "") == "strata"


def error_kind(exc) -> str:
    """`error.kind` de um erro HTTP de engine (ex.: `unsupported`), "" se ausente."""
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, dict) and isinstance(err.get("kind"), str):
            return err["kind"]
        if isinstance(body.get("kind"), str):
            return body["kind"]
    return ""


def strata_compat_for(app, backend: str) -> bool:
    """Flag `slotops_strata_compat` do backend dono do ledger, por nome."""
    st = getattr(getattr(app, "pool", None), "states", {}).get(backend)
    return bool(getattr(getattr(st, "cfg", None), "slotops_strata_compat", False))


def require_published_for(app, backend: str) -> bool:
    """Flag `state_contract_require_published` do backend, por nome."""
    st = getattr(getattr(app, "pool", None), "states", {}).get(backend)
    return bool(getattr(getattr(st, "cfg", None), "state_contract_require_published", False))


async def handoff_tokens(handoff, st, body):
    """Tokenizacao do handoff; `/apply-template` 404 em backend Strata usa `/tokenize` nativo."""
    from .engine import EngineFail
    from .handoff import HandoffError, _engine_error

    model = handoff.model_of(st)
    send = {k: v for k, v in body.items() if k != "model"} if model else body
    engine = handoff.app.engine
    target = engine.target(st)
    timeout = handoff.s.handoff_timeout_s
    try:
        try:
            templated = await engine.apply_template(target, send, timeout=timeout, model=model)
        except EngineFail as exc:
            if not (getattr(st.cfg, "strata_dialect", False) and exc.status == 404):
                raise
            tokens = token_ids(await engine.tokenize(target, send, timeout=timeout, model=model))
            if tokens is None:
                raise HandoffError("invalid tokens") from None
            return tokens
        prompt = templated.get("prompt")
        if not isinstance(prompt, str):
            raise HandoffError("non-text template")
        result = await engine.tokenize(target, {
            "content": prompt, "add_special": True, "parse_special": True},
            timeout=timeout, model=model)
    except EngineFail as exc:
        raise _engine_error(exc) from exc
    tokens = result.get("tokens")
    if not isinstance(tokens, list) or not tokens or any(type(t) is not int for t in tokens):
        raise HandoffError("invalid tokens")
    return tokens

def endpoint_identity(app, backend: str, model: str, cfg, client, state) -> dict:
    """Campos de identidade de `EndpointFacts` (backend, engine_id, model e filho do router)."""
    model_name = str(model or getattr(client, "model", "") or getattr(cfg, "handoff_model", "") or "")
    engine_id = str(state.get("engine_id") or getattr(client, "engine_id", "")
                    or getattr(cfg, "engine_id", "") or "")
    child = model_name
    if getattr(cfg, "router", False):
        manager = app.modes.get(backend)
        known = getattr(manager, "known", None) if manager is not None else None
        aliases = getattr(manager, "aliases", None) if manager is not None else None
        if manager is not None and model_name and (
                known is None or model_name in known or model_name in (aliases or {})):
            try:
                resolved = manager.resolve(model_name)
            except Exception:      # noqa: BLE001 - sem resolucao, vale o nome pedido
                resolved = None
            if resolved:
                child = str(resolved)
    else:
        aliases = getattr(cfg, "model_aliases", None) or {}
        if isinstance(aliases, Mapping) and model_name in aliases:
            child = str(aliases.get(model_name) or model_name)
    return {"backend": str(backend), "engine_id": engine_id, "model": model_name, "child": child}
