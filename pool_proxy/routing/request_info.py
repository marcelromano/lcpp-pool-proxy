"""`RequestInfo` — o pedido ja' medido, pronto para decisao (RESTRUCTURE §4 S2).

Extraido verbatim de `pool_proxy/router.py`: mesma estimativa de tokens (chars/
`chars_per_token` + tokens de imagem), mesma cadeia de hashes de prefixo por mensagem e
mesmo campo `model`. Nao conhece HTTP nem placa: e' o dado que o roteamento consome.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

from ..config import Settings
from .. import key_binding


@dataclass
class RequestInfo:
    messages: list[dict]
    est_prompt_tokens: int
    max_tokens: int
    has_image: bool
    chain: list[str] = field(default_factory=list)   # hash em cadeia: chain[k-1] = prefixo de k mensagens
    chain_est: list[int] = field(default_factory=list)  # tokens estimados do prefixo de k mensagens
    # preenchidos pelo SlotProbe (exp24): so backends que responderam ao probe
    reuse: dict[str, int] = field(default_factory=dict)       # prefixo reaproveitavel (tokens)
    slot: dict[str, int | None] = field(default_factory=dict) # id_slot de maior afinidade
    exact_tokens: bool = False
    hint: str | None = None          # probe legado (find_owner): backend dono do prefixo
    model: str = ""                  # campo `model` do pedido (usado por backends router)
    # F-1015: `n_prefix_shared` publicado no `/slots` do SLOT ESCOLHIDO pelo probe, por backend.
    # Snapshot do ultimo pedido lido naquele slot (t2774), nunca inferido de outro campo.
    # `None` = sem fonte/sem escolha; `0` = zero publicado. Nao altera selecao de rota.
    prefix_share: dict[str, int | None] = field(default_factory=dict)
    key_scope: str | None = None
    header_sid: str = ""
    bound_session_id: str | None = None
    legacy_conv_sid: str | None = None
    legacy_ids: tuple[str, ...] = ()

    @classmethod
    def from_body(cls, body: dict, s: Settings, *, key_ctx=None) -> "RequestInfo":
        msgs = body.get("messages") or []
        chars, imgs = 0, 0
        for m in msgs:
            c = m.get("content")
            if isinstance(c, str):
                chars += len(c)
            elif isinstance(c, list):
                for p in c:
                    if not isinstance(p, dict):
                        continue
                    if p.get("type") in ("image_url", "image", "input_image"):
                        imgs += 1
                    elif isinstance(p.get("text"), str):
                        chars += len(p["text"])
            if m.get("tool_calls"):
                chars += len(json.dumps(m["tool_calls"]))
        if body.get("tools"):
            chars += len(json.dumps(body["tools"]))
        est = int(chars / s.chars_per_token) + imgs * s.image_tokens
        mt = body.get("max_tokens") or body.get("max_completion_tokens") or s.default_max_tokens
        scope = getattr(key_ctx, "scope", None)
        chain, h, cest, acc = [], key_binding.chain_hasher(scope), [], 0
        legacy_h = hashlib.sha256() if scope else None
        legacy0 = legacy1 = None
        for idx, m in enumerate(msgs):
            raw = json.dumps(m, sort_keys=True, ensure_ascii=False)
            h.update(raw.encode())
            chain.append(key_binding.chain_token(h, scope))
            if legacy_h is not None:
                legacy_h.update(raw.encode())
                if idx == 0:
                    legacy0 = legacy_h.copy().hexdigest()
                elif idx == 1:
                    legacy1 = legacy_h.copy().hexdigest()
            acc += len(raw)
            cest.append(int(acc / s.chars_per_token))
        mdl = body.get("model")
        info = cls(msgs, est, int(mt), imgs > 0, chain, cest,
                   model=mdl if isinstance(mdl, str) else "")
        if scope:
            info.key_scope = scope
            info.legacy_conv_sid = legacy1 if legacy1 is not None else legacy0
        if key_ctx is not None:
            key_binding.bind_info(info, key_ctx)
        return info
