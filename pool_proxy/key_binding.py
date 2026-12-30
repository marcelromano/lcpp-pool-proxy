"""P-014: vinculo da sessao a chave do cliente (`x-pool-key-id`).

Modos em `settings.privacy.key_binding`: `off` (default, comportamento atual),
`transition` (com chave = identidade vinculada; sem chave = atual) e `strict`
(sem chave => 400). A chave bruta nunca sai daqui: escopo e ids sao sha256.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass

HEADER_KEY_ID = "x-pool-key-id"
HEADER_SESSION_ID = "x-session-id"
MODES = ("off", "transition", "strict")
KEY_ID_RE = re.compile(r"pk1-[0-9a-f]{32}")
SESSION_ID_RE = re.compile(r"k1-[0-9a-f]{32}")
_KEY_DOMAIN = b"pool-key-binding:key:v1\0"
_SESSION_DOMAIN = b"pool-key-binding:session:v1\0"
_CHAIN_DOMAIN = b"pool-key-binding:chain:v1\0"
BOUND_PREFIX = "bnd-"
UNBOUND_PREFIX = "u-"
_BOUND_HEX = 56


@dataclass(frozen=True)
class KeyContext:
    mode: str = "off"
    scope: str | None = None
    header_sid: str = ""


def settings_mode(settings) -> str:
    privacy = getattr(settings, "privacy", None)
    mode = getattr(privacy, "key_binding", "off")
    return mode if isinstance(mode, str) and mode in MODES else "off"


def _header(headers, name: str) -> str | None:
    if headers is None:
        return None
    value = headers.get(name)
    if value is None:
        value = headers.get(name.lower())
    if value is None:
        try:
            for key in headers:
                if isinstance(key, str) and key.lower() == name.lower():
                    value = headers.get(key)
                    break
        except TypeError:
            value = None
    return value.strip() if isinstance(value, str) else None


def scope_of_key(key_id: str) -> str:
    return hashlib.sha256(_KEY_DOMAIN + key_id.encode("utf-8")).hexdigest()


def _bound_token(digest: str) -> str:
    return BOUND_PREFIX + digest[:_BOUND_HEX]


def escape_unbound(sid: str) -> str:
    """Mantem o espaco sem vinculo fora do prefixo dos ids vinculados."""
    if sid.startswith((BOUND_PREFIX, UNBOUND_PREFIX)):
        return UNBOUND_PREFIX + sid
    return sid


def bound_session_id(scope: str | None, sid: str) -> str:
    if not scope or not sid:
        return ""
    digest = hashlib.sha256(_SESSION_DOMAIN + scope.encode("ascii") + b"\0"
                            + sid.encode("utf-8")).hexdigest()
    return _bound_token(digest)


def chain_token(h, scope: str | None) -> str:
    digest = h.copy().hexdigest()
    return _bound_token(digest) if scope else digest


def chain_hasher(scope: str | None):
    h = hashlib.sha256()
    if scope:
        h.update(_CHAIN_DOMAIN + scope.encode("ascii"))
    return h


def context_for(settings, headers) -> KeyContext:
    mode = settings_mode(settings)
    raw_key = _header(headers, HEADER_KEY_ID)
    raw_sid = _header(headers, HEADER_SESSION_ID)
    header_sid = raw_sid or ""
    if mode == "off":
        return KeyContext("off", None, header_sid)
    key_ok = raw_key is not None and KEY_ID_RE.fullmatch(raw_key) is not None
    if mode == "strict":
        sid_ok = raw_sid is None or SESSION_ID_RE.fullmatch(raw_sid) is not None
        if not key_ok or not sid_ok:
            return KeyContext(mode, None, header_sid)
        return KeyContext(mode, scope_of_key(raw_key), header_sid)
    scope = scope_of_key(raw_key) if key_ok else None
    return KeyContext(mode, scope, header_sid)


def bound_header(ctx: KeyContext | None, raw_sid: str) -> str:
    if ctx is not None and ctx.mode != "off" and isinstance(raw_sid, str):
        if ctx.scope and raw_sid.strip():
            return bound_session_id(ctx.scope, raw_sid.strip())
        if not ctx.scope:
            return escape_unbound(raw_sid)
    return raw_sid


def _hash_chain(messages, scope: str | None):
    h = chain_hasher(scope)
    legacy_h = hashlib.sha256() if scope else None
    chain, legacy0, legacy1 = [], None, None
    for idx, m in enumerate(messages or ()):
        raw = json.dumps(m, sort_keys=True, ensure_ascii=False)
        h.update(raw.encode())
        chain.append(chain_token(h, scope))
        if legacy_h is not None:
            legacy_h.update(raw.encode())
            if idx == 0:
                legacy0 = legacy_h.copy().hexdigest()
            elif idx == 1:
                legacy1 = legacy_h.copy().hexdigest()
    legacy = legacy1 if legacy1 is not None else legacy0
    return chain, legacy


def bind_info(info, ctx: KeyContext | None) -> None:
    """Aplica o contexto ao RequestInfo (re-hasheia a cadeia se preciso)."""
    scope = ctx.scope if ctx is not None else None
    header_sid = ctx.header_sid if ctx is not None else getattr(info, "header_sid", "")
    if scope:
        existing = getattr(info, "key_scope", None)
        legacy = getattr(info, "legacy_conv_sid", None)
        if existing != scope:
            msgs = getattr(info, "messages", None)
            if isinstance(msgs, list):
                chain, legacy = _hash_chain(msgs, scope)
                if chain:
                    info.chain = chain
                info.legacy_conv_sid = legacy
        chain = getattr(info, "chain", ()) or ()
        conv = chain[1] if len(chain) >= 2 else None
        hb = bound_session_id(scope, header_sid) if header_sid else ""
        info.key_scope = scope
        info.header_sid = header_sid
        info.bound_session_id = hb or conv
        legacy_ids = []
        if header_sid:
            legacy_ids.append(header_sid)
            if legacy and len(chain) >= 2 and legacy not in legacy_ids:
                legacy_ids.append(legacy)
        elif legacy:
            legacy_ids.append(legacy)
        info.legacy_ids = tuple(legacy_ids)
    else:
        info.key_scope = None
        info.header_sid = header_sid
        info.bound_session_id = None
        legacy_ids = ()
        if header_sid and ctx is not None and getattr(ctx, "mode", "off") != "off":
            legacy_ids = (header_sid,)
        info.legacy_ids = legacy_ids


def bind_request(app, request, info=None) -> KeyContext:
    settings = getattr(getattr(app, "cfg", None), "settings", None)
    ctx = context_for(settings, getattr(request, "headers", None))
    if info is not None and ((ctx is not None and ctx.mode != "off") or ctx.scope
                             or getattr(info, "key_scope", None)):
        bind_info(info, ctx)
    return ctx


def session_private(privacy, info=None, *sids, extra_ids=()) -> bool:
    if privacy is None:
        return False
    ids = []
    for sid in (*sids, *extra_ids):
        if isinstance(sid, str) and sid and sid not in ids:
            ids.append(sid)
    if info is not None:
        header_sid = getattr(info, "header_sid", "")
        if isinstance(header_sid, str) and header_sid and header_sid not in ids:
            ids.append(header_sid)
        bound = getattr(info, "bound_session_id", None)
        if isinstance(bound, str) and bound and bound not in ids:
            ids.append(bound)
        for sid in getattr(info, "legacy_ids", ()) or ():
            if isinstance(sid, str) and sid and sid not in ids:
                ids.append(sid)
    return any(privacy.session(sid) for sid in ids)
