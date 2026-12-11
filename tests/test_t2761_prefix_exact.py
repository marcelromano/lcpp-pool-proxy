"""t2761 — o **modo exato** do probe (`prefix_hash`) e' uma flag do pool, desligada por default.

Contexto: a t2718 publicou os campos do `/slots` atras de `LLAMA_EXP24_PREFIX_HASH=1` justamente
porque `prefix_hash` e' a chave de capability do pool (`engine.py::EngineClient.capability`): um
engine que publicasse o hash trocaria o modo do pool (espelho -> exato) no primeiro deploy, sem
decisao. Esta suite fixa a regra complementar: **mesmo com o hash publicado no `/slots`**, o pool
so' usa o modo exato quando `settings.probe_prefix_hash_exact` esta ligado.

O que muda entre os dois modos, com o MESMO engine exp24:
  - ligado  -> afinidade por hash de bloco, `id_slot` injetado (`reason == "affinity"`);
  - desligado -> a placa entra como "sem exp24": nenhuma afinidade por hash, rota por custo e a
    estimativa do espelho local decidem; a contagem exata de tokens (t1393) continua valendo.

CPU puro (aiohttp fake, sem engine real).
"""
from __future__ import annotations

import asyncio

from conftest import Fake
from test_probe import BLK, Exp24Fake, conv, fnv_blocks, follow, prime, render, tok  # noqa: F401


async def _affinity_case(env, **settings):
    """Backend b pior em decode mas dono do prefixo: e' a assinatura do modo exato."""
    a, b = Exp24Fake("a"), Exp24Fake("b")
    p = await env([a, b], [{"decode_tps": 100, "prefill_tps": 50},
                           {"decode_tps": 30, "prefill_tps": 50}],
                  probe_slots_ttl_s=0, **settings)
    base = conv(2000, "q1")
    prime(b, 1, base)
    st, backend, reason, _ = await p.chat(follow(base, "q2"), body={"max_tokens": 16})
    return p, a, b, (st, backend, reason)


async def test_default_off_ignores_published_hash(env):
    p, a, b, outcome = await _affinity_case(env)           # sem a flag = default (desligado)
    st, backend, reason = outcome
    assert (st, reason) == (200, "cost")                   # rota por custo: a e' melhor em decode
    assert backend == "a"
    assert b.requests == []                                 # b (dono do prefixo) nem foi usado
    assert "id_slot" not in a.requests[-1]["body"]           # nada de afinidade injetada
    assert p.app.probe.caps == {"a": False, "b": False}     # hash publicado, modo exato negado
    assert p.app.probe.exact_enabled() is False
    flags = (await (await p.http.get(p.url + "/stats")).json())["flags"]
    assert flags["prefix_hash_exact"] is False              # auditavel no /stats


async def test_flag_on_restores_exact_mode(env):
    p, a, b, outcome = await _affinity_case(env, probe_prefix_hash_exact=True)
    st, backend, reason = outcome
    assert (st, backend, reason) == (200, "b", "affinity")
    assert b.requests[-1]["body"]["id_slot"] == 1
    assert p.app.probe.caps == {"a": True, "b": True}
    assert a.calls.get("slots", 0) >= 1                     # /slots continua sendo lido (capability)
    flags = (await (await p.http.get(p.url + "/stats")).json())["flags"]
    assert flags["prefix_hash_exact"] is True


async def test_off_keeps_exact_token_count(env):
    """A contagem de tokens nao depende da flag: a admissao continua exata (t1393)."""
    plain, x = Exp24Fake("plain"), Exp24Fake("x")
    p = await env([plain, x], [{"decode_tps": 100}, {"decode_tps": 30}], probe_slots_ttl_s=0)
    body = conv(1500, "q1")
    res = await p.app.probe.analyze([p.app.pool.states["plain"], p.app.pool.states["x"]],
                                    {"messages": body})
    assert res.prompt_tokens == len(tok(render({"messages": body})))
    assert res.backends == {}                               # nenhuma afinidade sem o modo exato
    assert p.app.probe._tok_cache                             # mas a tokenizacao foi feita
    tok_cached = next(iter(p.app.probe._tok_cache.values()))
    assert tok_cached["hash"] is None                       # hash descartado na origem (t2761)


async def test_on_backend_without_hash_stays_off(env):
    """Flag ligada + engine SEM patch exp24: nada muda (a flag nao inventa hash)."""
    a, b = Fake("a"), Fake("b")
    p = await env([a, b], [{"decode_tps": 30}, {"decode_tps": 68}],
                  probe_slots_ttl_s=0, probe_prefix_hash_exact=True)
    st, backend, reason, _ = await p.chat([{"role": "user", "content": "oi"}])
    assert (st, backend, reason) == (200, "b", "cost")
    assert not p.app.probe.caps["a"] and not p.app.probe.caps["b"]


async def test_flag_off_survives_slots_recheck(env):
    """O re-teste de capability (probe_recheck_s) nao pode reabrir o modo exato sozinho."""
    exp = Exp24Fake("exp")
    p = await env([exp], [{}], probe_slots_ttl_s=0, probe_recheck_s=0)
    base = conv(900)
    prime(exp, 0, base)
    await p.chat(follow(base, "q2"))
    await p.chat(follow(base, "q3"))
    assert p.app.probe.caps == {"exp": False}
    assert exp.calls.get("slots", 0) >= 2                   # leu /slots de novo, negou de novo
    assert exp.requests[-1]["body"].get("id_slot") in (None, 0)


def test_usable_prefix_unaffected_by_flag():
    """A regra de prefixo utilizavel e' pura: a flag decide QUANDO chamar, nao COMO."""
    ids = list(range(768))
    slot = {"prefix_hash": fnv_blocks(ids), "n_cached_tokens": 768,
            "n_checkpoints": 0, "ckpt_pos_max": -1}
    ext = fnv_blocks(ids + list(range(9000, 9200)))
    from pool_proxy.routing.probe import usable_prefix
    assert usable_prefix(slot, ext, 968) == 768
    assert usable_prefix(slot, fnv_blocks(ids[:300] + [7] * 468), 968) == BLK
