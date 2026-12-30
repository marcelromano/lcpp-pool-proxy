"""Regra persistente da marca `kv_privacy.slot` aplicada ao handoff direto."""
from __future__ import annotations

import logging

from .engine import slot_op_path

log = logging.getLogger("pool_proxy")


def request_identity(app, request, info):
    headers = getattr(request, "headers", None)
    hdr = (headers.get('x-session-id') or '').strip() if headers is not None else ''
    sessions = getattr(app, 'sessions', None)
    conv = sessions.sid(info) if sessions is not None else None
    chain = getattr(info, 'chain', None)
    request_sid = hdr or conv or (chain[0] if chain else None)
    privacy = getattr(app, 'kv_privacy', None)
    protected = bool(
        (headers is not None and headers.get('x-no-kv-persist') == '1')
        or (privacy and (privacy.session(conv) or privacy.session(hdr or conv)))
    )
    return request_sid, protected


async def source_no_cache(ch, source, slot, timeout, request_sid):
    privacy = getattr(ch.app, 'kv_privacy', None)
    mark = bool(privacy and privacy.slot(source.cfg.name, slot))
    owner = (getattr(source, 'slot_sid', None) or {}).get(slot)
    owner_ok = bool(request_sid and owner is not None and str(owner) == str(request_sid))
    no_cache = bool(mark and not owner_ok)
    if mark:
        try:
            await ch.req(source, "POST", slot_op_path("erase", slot), {}, timeout=timeout)
        except Exception as exc:              # noqa: BLE001 - recusa segue sem cache
            log.warning("handoff: erase da origem %s/%s falhou (%s); segue com cache_prompt=false",
                        source.cfg.name, slot, type(exc).__name__)
            no_cache = True
    return no_cache

