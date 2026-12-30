"""P-014: vinculo da sessao a chave do cliente (`x-pool-key-id`).

Cobre o contrato do pool: identidade derivada de (chave, x-session-id) e hash da
conversa com a chave; afinidade, cofre, marcas, purga, frio, indice e request-log
isolados por chave; modos off/transition/strict; flag off identica; marca antiga
protege sem ser purgada; restart relendo marcas; cabecalho nunca vai a engine nem
aparece cru em log. No estrito, so rotas de inferencia, formatos pk1-/k1- fechados
e violacao = 400 com X-Pool-Reason: key_binding sem tocar KV.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import types
from pathlib import Path

import pytest
from aiohttp import web

from bench.harness import make_rig
from pool_proxy.app import App
from pool_proxy.config import Settings, from_dict
from pool_proxy.config.schema import PrivacyCfg
from pool_proxy.http.proxy import DROP_REQ
from pool_proxy.kvprivacy import KVPrivacy
from pool_proxy.obs import logredact
from pool_proxy.routing.pool import Pool
from pool_proxy.routing.request_info import RequestInfo
from pool_proxy.sessions import LowSessions
from test_t2503_vault_cold import (_VAULT_FRIO, _cold_vault, _geracoes, _hotdir, _make,
                                   _put_snapshot, _reinicia)

KEY_A = "pk1-" + "a" * 32
KEY_B = "pk1-" + "b" * 32
KEY_SID = "k1-" + "c" * 32
KEY_ENV = "P014_CLIENT_KEY_ENV"


def _kb():
    from pool_proxy import key_binding
    return key_binding


def _settings(mode="transition", **over):
    return Settings(privacy=PrivacyCfg(key_binding=mode, **over))


def _ctx(settings, key="", sid=""):
    headers = {}
    if key:
        headers["x-pool-key-id"] = key
    if sid:
        headers["x-session-id"] = sid
    return _kb().context_for(settings, headers)


def _bound(key, sid):
    kb = _kb()
    return kb.bound_session_id(kb.scope_of_key(key), sid)


def _body(tag="primeiro"):
    return {"model": "pool", "messages": [
        {"role": "system", "content": "sistema"}, {"role": "user", "content": tag}]}


class _Req:
    def __init__(self, headers):
        self.headers = headers

    def get(self, key, default=None):
        return default


class _SpyReq(_Req):
    def __init__(self, headers):
        super().__init__(headers)
        self.reads = 0

    async def read(self):
        self.reads += 1
        return b"{}"


def _persistidas(tmp_path, ids):
    hot, idx_dir = _hotdir(tmp_path / "hot"), tmp_path / "idx"
    sched, _park, _clock, cfg = _make(hot, vault=_VAULT_FRIO, index_dir=idx_dir)
    sched.vault_cold = _cold_vault(tmp_path, hot_dir=hot)
    recs = {}
    for sid in ids:
        rec, _path = _put_snapshot(hot, sched, sid, size=2048, age_s=7 * 3600)
        recs[sid] = rec
    sched.sweep_vault()
    assert sched.vault_cold.wait_idle(10.0)
    sched.sweep_vault()
    for rec in recs.values():
        assert isinstance(rec.v4_cold, dict) and rec.v4_cold.get("generation")
    return sched, recs, cfg


# ------------------------------------------------------------------ config
def test_config_default_off_modos_e_strict_exige_client_key_env():
    raw = {"models": ["pool"], "backends": [{"name": "b", "url": "http://127.0.0.1:1"}]}
    assert from_dict(raw).settings.privacy.key_binding == "off"
    for mode in ("off", "transition", "strict"):
        settings = {"privacy": {"key_binding": mode}}
        if mode == "strict":
            settings["client_key_env"] = KEY_ENV
        cfg = from_dict({**raw, "settings": settings})
        assert cfg.settings.privacy.key_binding == mode
    with pytest.raises(ValueError, match="client_key_env"):
        from_dict({**raw, "settings": {"privacy": {"key_binding": "strict"}}})
    with pytest.raises(ValueError, match="privacy.key_binding"):
        from_dict({**raw, "settings": {"privacy": {"key_binding": "turbo"}}})
    with pytest.raises(ValueError, match="chaves desconhecidas"):
        from_dict({**raw, "settings": {"privacy": {"key_bind": "strict"}}})


# ------------------------------------------------------------------ identidade
def test_off_e_identico_com_e_sem_chave():
    kb = _kb()
    s_off, s_tr = _settings("off"), _settings("transition")
    base = RequestInfo.from_body(_body(), s_off)
    for settings, headers, legacy in (
            (s_off, {"x-pool-key-id": KEY_A, "x-session-id": "S"}, ()),
            (s_tr, {"x-session-id": "S"}, ("S",))):
        ctx = kb.context_for(settings, headers)
        info = RequestInfo.from_body(_body(), settings, key_ctx=ctx)
        assert ctx.scope is None
        assert kb.bound_header(ctx, "S") == "S"
        assert info.chain == base.chain
        assert info.bound_session_id is None and info.legacy_ids == legacy
        assert LowSessions.sid(info) == base.chain[1]


def test_chaves_diferentes_mesmo_session_id_nao_compartilham_identidade_nem_afinidade():
    kb = _kb()
    s = _settings()
    body = _body("conversa compartilhada")
    ctx_a, ctx_b = _ctx(s, KEY_A, "S"), _ctx(s, KEY_B, "S")
    a = RequestInfo.from_body(body, s, key_ctx=ctx_a)
    b = RequestInfo.from_body(body, s, key_ctx=ctx_b)
    assert ctx_a.scope != ctx_b.scope
    assert a.bound_session_id != b.bound_session_id
    assert LowSessions.sid(a) != LowSessions.sid(b)
    assert a.chain != b.chain
    assert all(v.startswith(kb.BOUND_PREFIX) for v in a.chain + b.chain)
    assert kb.bound_header(ctx_a, "S").startswith(kb.BOUND_PREFIX)
    assert kb.bound_header(ctx_a, "S") != kb.bound_header(ctx_b, "S")
    # o hash antigo (sem chave) continua reconhecido para a marca legada
    old = RequestInfo.from_body(body, _settings("off")).chain[1]
    assert old in a.legacy_ids and old in b.legacy_ids
    assert "S" in a.legacy_ids and "S" in b.legacy_ids
    # determinismo: mesma chave + mesma sessao => mesmo id interno
    assert RequestInfo.from_body(body, s, key_ctx=ctx_a).bound_session_id == a.bound_session_id

    # sem x-session-id o hash da conversa tambem leva a chave
    no_sid_a = RequestInfo.from_body(body, s, key_ctx=_ctx(s, KEY_A))
    no_sid_b = RequestInfo.from_body(body, s, key_ctx=_ctx(s, KEY_B))
    assert no_sid_a.bound_session_id != no_sid_b.bound_session_id
    assert no_sid_a.bound_session_id == no_sid_a.chain[1]

    # afinidade do pool e' chaveada pelo hash da conversa
    cfg = from_dict({"models": ["pool"], "backends": [
        {"name": "a", "url": "http://127.0.0.1:1"},
        {"name": "b", "url": "http://127.0.0.1:2"}]})
    pool = Pool(cfg)
    pool.record_affinity(a, "a")
    assert pool._affinity_lookup(a) == "a"
    assert pool._affinity_lookup(b) is None
    # flag off: as duas chaves caem na MESMA cadeia (comportamento atual)
    off_a = RequestInfo.from_body(body, _settings("off"), key_ctx=_ctx(_settings("off"), KEY_A, "S"))
    off_b = RequestInfo.from_body(body, _settings("off"), key_ctx=_ctx(_settings("off"), KEY_B, "S"))
    assert off_a.chain == off_b.chain


def test_fora_do_estrito_chave_mal_formada_e_ignorada_e_estrito_valida_formatos():
    kb = _kb()
    s_tr, s_st = _settings("transition"), _settings("strict")
    base = RequestInfo.from_body(_body(), s_tr)
    for bad in ("chave-A", "pk1-" + "a" * 31, "pk1-" + "A" * 32,
                "pk1-" + "a" * 32 + "x", ""):
        ctx = kb.context_for(s_tr, {"x-pool-key-id": bad, "x-session-id": "S"})
        assert ctx.scope is None, bad
        info = RequestInfo.from_body(_body(), s_tr, key_ctx=ctx)
        assert info.chain == base.chain and info.bound_session_id is None
        assert kb.bound_header(ctx, "S") == "S"

    assert kb.context_for(s_st, {"x-pool-key-id": KEY_A}).scope
    assert kb.context_for(s_st, {"x-pool-key-id": KEY_A, "x-session-id": KEY_SID}).scope
    for h in ({}, {"x-pool-key-id": "pk1-" + "a" * 31},
              {"x-pool-key-id": KEY_A, "x-session-id": "S"},
              {"x-pool-key-id": KEY_A, "x-session-id": "k1-" + "d" * 31},
              {"x-pool-key-id": KEY_A, "x-session-id": "k1-" + "D" * 32},
              {"x-pool-key-id": KEY_A, "x-session-id": ""}):
        ctx = kb.context_for(s_st, h)
        assert ctx.mode == "strict" and ctx.scope is None, h


def test_espacos_vinculado_e_sem_vinculo_sao_disjuntos_por_construcao():
    kb = _kb()
    s = _settings("transition")
    ctx_key = _ctx(s, KEY_A, KEY_SID)
    bound_hdr = kb.bound_header(ctx_key, KEY_SID)
    assert bound_hdr.startswith(kb.BOUND_PREFIX) and len(bound_hdr) <= 64
    ctx_unbound = kb.context_for(s, {})
    escaped = kb.bound_header(ctx_unbound, bound_hdr)
    assert escaped != bound_hdr and not escaped.startswith(kb.BOUND_PREFIX)
    assert escaped.startswith(kb.UNBOUND_PREFIX)
    # escaping e' injetivo entre ids sem vinculo
    assert kb.bound_header(ctx_unbound, kb.BOUND_PREFIX + "x") != kb.bound_header(ctx_unbound, "x")
    assert kb.bound_header(ctx_unbound, kb.UNBOUND_PREFIX + "x") != kb.bound_header(
        ctx_unbound, kb.BOUND_PREFIX + "x")

    keyed = RequestInfo.from_body(_body(), s, key_ctx=ctx_key)
    keyed_nohdr = RequestInfo.from_body(_body(), s, key_ctx=_ctx(s, KEY_A))
    assert LowSessions.sid(keyed).startswith(kb.BOUND_PREFIX)
    assert LowSessions.sid(keyed_nohdr).startswith(kb.BOUND_PREFIX)
    assert kb.bound_header(ctx_unbound, LowSessions.sid(keyed)) != LowSessions.sid(keyed)
    assert kb.bound_header(ctx_unbound, LowSessions.sid(keyed_nohdr)) != LowSessions.sid(keyed_nohdr)
    unbound = RequestInfo.from_body(_body(), s, key_ctx=ctx_unbound)
    assert not any(v.startswith(kb.BOUND_PREFIX) for v in unbound.chain)
    assert len(unbound.chain[0]) == 64 and ":" not in unbound.chain[0]

    # afinidade do pool tambem nao cruza os espacos
    cfg = from_dict({"models": ["pool"], "backends": [
        {"name": "a", "url": "http://127.0.0.1:1"},
        {"name": "b", "url": "http://127.0.0.1:2"}]})
    pool = Pool(cfg)
    pool.record_affinity(keyed, "a")
    assert pool._affinity_lookup(keyed) == "a"
    assert pool._affinity_lookup(unbound) is None
    # flag off nao escapa nem prefixa nada
    off_ctx = _kb().context_for(_settings("off"), {})
    assert _kb().bound_header(off_ctx, bound_hdr) == bound_hdr
    off_info = RequestInfo.from_body(_body(), _settings("off"), key_ctx=off_ctx)
    assert len(off_info.chain[0]) == 64 and off_info.chain[0] == unbound.chain[0]


# ------------------------------------------------------------------ corte/sem vinculo
async def test_sem_vinculo_nao_purga_nem_compartilha_cofre_do_id_vinculado(tmp_path):
    kb = _kb()
    bound = _bound(KEY_A, KEY_SID)
    assert bound.startswith(kb.BOUND_PREFIX)
    sched, recs, cfg = _persistidas(tmp_path, [bound])
    gen = recs[bound].v4_cold["generation"]
    cfg.settings.privacy.key_binding = "transition"
    cfg.settings.privacy.purge_refused_by_session_header = True
    app = object.__new__(App)
    app._started = False
    app.scheduler = sched
    app.cfg = cfg
    app.kv_privacy = KVPrivacy(tmp_path / "kv-privacy.sqlite3")
    app.sessions = types.SimpleNamespace(sid=LowSessions.sid)
    for headers in ({"x-session-id": bound, "x-no-kv-persist": "1"},
                    {"x-pool-key-id": "pk1-" + "a" * 31, "x-session-id": bound,
                     "x-no-kv-persist": "1"}):
        resp = await app.chat(_Req(headers))
        assert resp.status == 503 and resp.headers.get("X-Pool-Reason") == "starting"
    assert isinstance(recs[bound].v4_cold, dict)
    assert (tmp_path / "cold" / gen / "state.bin").exists()
    assert {r["sid"] for r in sched.vault_index.rows()} == {bound}
    assert app.kv_privacy.session(bound) is False


# ------------------------------------------------------------------ cofre/frio/indice/purga
async def test_duas_chaves_e_legado_nao_se_purdam_no_cofre_frio_e_indice(tmp_path):
    legacy = "s-legado"
    id_a, id_b = _bound(KEY_A, legacy), _bound(KEY_B, legacy)
    sched, recs, cfg = _persistidas(tmp_path, [legacy, id_a, id_b])
    assert _geracoes(tmp_path)
    assert {r["sid"] for r in sched.vault_index.rows()} == {legacy, id_a, id_b}
    gen_a = recs[id_a].v4_cold["generation"]
    gen_b = recs[id_b].v4_cold["generation"]
    gen_legacy = recs[legacy].v4_cold["generation"]

    # P-012 ligada + vinculo: pedido da chave A so' purga o KV da chave A
    cfg.settings.privacy.key_binding = "transition"
    cfg.settings.privacy.purge_refused_by_session_header = True
    app = object.__new__(App)
    app._started = False
    app.scheduler = sched
    app.cfg = cfg
    app.kv_privacy = KVPrivacy(tmp_path / "kv-privacy.sqlite3")
    app.sessions = types.SimpleNamespace(sid=LowSessions.sid)
    req = _Req({"x-pool-key-id": KEY_A, "x-session-id": legacy,
                "x-no-kv-persist": "1"})
    resp = await app.chat(req)
    assert resp.status == 503 and resp.headers.get("X-Pool-Reason") == "starting"

    assert recs[id_a].v4_cold is None
    assert app.kv_privacy.session(id_a) is True
    assert app.kv_privacy.session(legacy) is False       # nao marca/purga o legado
    assert app.kv_privacy.session(id_b) is False
    assert isinstance(recs[id_b].v4_cold, dict)
    assert isinstance(recs[legacy].v4_cold, dict)
    assert (tmp_path / "cold" / gen_b / "state.bin").exists()
    assert (tmp_path / "cold" / gen_legacy / "state.bin").exists()
    assert not (tmp_path / "cold" / gen_a / "state.bin").exists()
    assert {r["sid"] for r in sched.vault_index.rows()} == {legacy, id_b}


async def test_marca_privada_antiga_protege_pedido_da_chave(tmp_path):
    s = _settings()
    privacy = KVPrivacy(tmp_path / "kv-privacy.sqlite3")
    app = object.__new__(App)
    app.cfg = types.SimpleNamespace(settings=s)
    app.kv_privacy = privacy
    app.sessions = types.SimpleNamespace(sid=LowSessions.sid)

    # marca antiga pelo x-session-id cru
    privacy.mark("session", "s-legado")
    body = _body()
    ctx = _ctx(s, KEY_A, "s-legado")
    info = RequestInfo.from_body(body, s, key_ctx=ctx)
    req = _Req({"x-pool-key-id": KEY_A, "x-session-id": "s-legado"})
    assert app._note_private(req, info.bound_session_id, LowSessions.sid(info), info=info) is True
    assert info._private_pending is not None
    app._apply_private_pending(info)
    assert privacy.session("s-legado") is True            # marca antiga intacta
    assert privacy.session(LowSessions.sid(info)) is True  # marca nova so' sob a chave

    # marca antiga pelo hash da conversa sem chave
    old_conv = RequestInfo.from_body(body, _settings("off")).chain[1]
    privacy.mark("session", old_conv)
    ctx2 = _ctx(s, KEY_A)
    info2 = RequestInfo.from_body(body, s, key_ctx=ctx2)
    assert old_conv in info2.legacy_ids
    req2 = _Req({"x-pool-key-id": KEY_A})
    assert app._note_private(req2, info2.bound_session_id, LowSessions.sid(info2), info=info2) is True


@pytest.mark.parametrize("legacy_id", ["bnd-legado", "u-legado"])
async def test_transition_sem_chave_preserva_marca_legada_com_prefixo(tmp_path, legacy_id):
    s = _settings("transition")
    privacy = KVPrivacy(tmp_path / f"{legacy_id}.sqlite3")
    privacy.mark("session", legacy_id)
    body = {"model": "pool", "messages": [{"role": "user", "content": "oi"}]}
    ctx = _kb().context_for(s, {"x-session-id": legacy_id})
    info = RequestInfo.from_body(body, s, key_ctx=ctx)
    hdr_eff = _kb().bound_header(ctx, legacy_id)
    assert hdr_eff != legacy_id
    assert legacy_id in info.legacy_ids
    assert _kb().session_private(privacy, info, LowSessions.sid(info), hdr_eff) is True


@pytest.mark.parametrize("legacy_id", ["bnd-legado", "u-legado"])
async def test_transition_sem_chave_forward_marca_slot_privado(tmp_path, legacy_id, monkeypatch):
    monkeypatch.setenv("POOL_PROXY_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("POOL_REQUEST_LOG", str(tmp_path / "request-log.jsonl"))
    rig = await make_rig(tmp_path, [{"name": "3090", "np": 1}],
                         settings={"privacy": {"key_binding": "transition"}})
    try:
        rig.app.kv_privacy.mark("session", legacy_id)
        status, _headers, text = await rig.request(
            "/v1/chat/completions",
            {"model": "pool", "messages": [{"role": "user", "content": "oi"}]},
            headers={"x-session-id": legacy_id})
        assert status == 200, text
        assert rig.app.kv_privacy.slot("3090", 0) is True
    finally:
        await rig.stop()


@pytest.mark.parametrize("n_msgs,mark_idx,header,expected", [
    (1, 0, "", True), (2, 1, "", True), (2, 0, "", False),
    (1, 0, KEY_SID, False), (2, 1, KEY_SID, True), (2, 0, KEY_SID, False),
])
def test_marca_antiga_cobre_todo_id_que_a_base_usava(tmp_path, n_msgs, mark_idx, header, expected):
    body = {"model": "pool", "messages": [
        {"role": "user", "content": "oi"}] if n_msgs == 1 else [
        {"role": "system", "content": "sistema"}, {"role": "user", "content": "oi"}]}
    off_info = RequestInfo.from_body(body, _settings("off"))
    s = _settings("transition")
    privacy = KVPrivacy(tmp_path / "kv-privacy.sqlite3")
    privacy.mark("session", off_info.chain[mark_idx])
    app = object.__new__(App)
    app.cfg = types.SimpleNamespace(settings=s)
    app.kv_privacy = privacy
    app.sessions = types.SimpleNamespace(sid=LowSessions.sid)
    hdrs = {"x-pool-key-id": KEY_A}
    if header:
        hdrs["x-session-id"] = header
    info = RequestInfo.from_body(body, s, key_ctx=_ctx(s, KEY_A, header))
    req = _Req(hdrs)
    assert (app._note_private(req, info.bound_session_id, LowSessions.sid(info),
                             info=info) is True) is expected


async def test_corte_nao_reaproveita_kv_salvo_no_id_antigo(tmp_path):
    hot, idx_dir = _hotdir(tmp_path / "hot"), tmp_path / "idx"
    sched, _park, _clock, _cfg = _make(hot, vault={"index": {"enabled": True}}, index_dir=idx_dir)
    old_id = "S-do-corte"
    rec_old, path = _put_snapshot(hot, sched, old_id)
    sched._vault_index_put(rec_old)
    bound = _bound(KEY_A, old_id)
    assert bound != old_id
    lease = await sched.submit(bound, "27b", 100, 100)
    try:
        rec_new = sched.vault.get(bound)
        assert rec_new is not None and rec_new.v4_snapshot is None
        assert rec_new is not rec_old
        assert rec_old.v4_snapshot["filename"] == path.name
    finally:
        lease.release()


def _restart_vault(root, sid):
    hot, idx = _hotdir(root / "hot"), root / "idx"
    sched, _p, _c, _cfg = _make(hot, vault=_VAULT_FRIO, index_dir=idx)
    sched.vault_cold = _cold_vault(root, hot_dir=hot)
    rec, _path = _put_snapshot(hot, sched, sid, size=2048, age_s=7 * 3600)
    sched.sweep_vault()
    assert sched.vault_cold.wait_idle(10.0)
    sched.sweep_vault()
    assert isinstance(rec.v4_cold, dict)
    return _reinicia(root, hot, idx)


async def test_restart_rele_marcas_vinculadas_e_nao_ressuscita_indice(tmp_path):
    db = tmp_path / "kv-privacy.sqlite3"
    s = _settings("transition", purge_refused_by_session_header=True)
    legacy = "s-reinicio"
    id_a, id_b = _bound(KEY_A, legacy), _bound(KEY_B, legacy)
    app = object.__new__(App)
    app._started = False
    app.cfg = types.SimpleNamespace(settings=s)
    app.kv_privacy = KVPrivacy(db)
    req = _Req({"x-pool-key-id": KEY_A, "x-session-id": legacy,
                "x-no-kv-persist": "1"})
    assert (await app.chat(req)).status == 503
    assert app.kv_privacy.session(id_a) is True
    assert app.kv_privacy.session(legacy) is False
    assert app.kv_privacy.session(id_b) is False

    reloaded = KVPrivacy(db)
    assert reloaded.session(id_a) is True
    assert reloaded.session(legacy) is False
    assert reloaded.session(id_b) is False

    root = tmp_path / "vault"
    root.mkdir()
    novo = _restart_vault(root, id_a)
    assert novo.recover_vault_index(is_private=reloaded.session) == 0
    assert novo.vault.get(id_a) is None
    assert not _geracoes(root)


# ------------------------------------------------------------------ estrito
async def test_estrito_violacao_400_com_reason_e_sem_tocar_kv():
    marks = []

    class _Privacy:
        def mark(self, *a):
            marks.append(("mark", a))

        def session(self, sid):
            marks.append(("session", sid))
            return False

    class _Sched:
        def mark_session_private(self, sid):
            marks.append(("purge", sid))

    s = _settings("strict", purge_refused_by_session_header=True)
    app = object.__new__(App)
    app._started = False
    app.cfg = types.SimpleNamespace(settings=s)
    app.kv_privacy = _Privacy()
    app.scheduler = _Sched()
    app.sessions = types.SimpleNamespace(sid=LowSessions.sid)
    for headers in ({}, {"x-pool-key-id": "pk1-" + "a" * 31},
                    {"x-pool-key-id": KEY_A, "x-session-id": "S"}):
        req = _SpyReq(headers)
        resp = await app.chat(req)
        assert resp.status == 400
        assert resp.headers.get("X-Pool-Reason") == "key_binding"
        assert req.reads == 0
    assert marks == []


async def test_middleware_estrito_so_em_rotas_de_inferencia_e_formatos_fechados(monkeypatch):
    monkeypatch.setenv(KEY_ENV, "token-estrito")
    dono = App.__new__(App)
    dono.cfg = types.SimpleNamespace(settings=types.SimpleNamespace(
        client_key_env=KEY_ENV, privacy=PrivacyCfg(key_binding="strict")))
    chamadas = []

    async def sentinel(req):
        chamadas.append((req.method, req.path))
        return web.json_response({"ok": True})

    class _R:
        def __init__(self, method, path, headers):
            self.method, self.path, self.headers = method, path, headers

    async def call(method, path, headers=None):
        return await dono._client_auth(_R(method, path, headers or {}), sentinel)

    auth = {"Authorization": "Bearer token-estrito"}
    inferencia = ("/v1/chat/completions", "/v1/embeddings", "/v1/ocr",
                  "/v1/audio/transcriptions", "/inference", "/v1/audio/speech",
                  "/pool/media/v1/audio/transcriptions", "/pool/media/comfy/img/jobs")
    for path in inferencia:
        resp = await call("POST", path, dict(auth))
        assert resp.status == 400 and resp.headers.get("X-Pool-Reason") == "key_binding", path
    assert chamadas == []
    for headers in (dict(auth, **{"x-pool-key-id": "pk1-" + "A" * 32}),
                    dict(auth, **{"x-pool-key-id": KEY_A, "x-session-id": "k1-" + "d" * 31})):
        resp = await call("POST", "/v1/chat/completions", headers)
        assert resp.status == 400 and resp.headers.get("X-Pool-Reason") == "key_binding"
    assert chamadas == []
    for headers in (dict(auth, **{"x-pool-key-id": KEY_A}),
                    dict(auth, **{"x-pool-key-id": KEY_A, "x-session-id": KEY_SID})):
        assert (await call("POST", "/v1/chat/completions", headers)).status == 200
    chamadas.clear()
    nao_inferencia = [
        ("GET", "/health"), ("GET", "/stats"), ("GET", "/metrics"), ("GET", "/slots"),
        ("GET", "/v1/models"), ("GET", "/pool/media/stats"), ("GET", "/pool/plan"),
        ("POST", "/pool/drain"), ("POST", "/pool/resume"), ("POST", "/pool/setup"),
        ("POST", "/pool/vault/purge"),
    ]
    for method, path in nao_inferencia:
        resp = await call(method, path, {} if path == "/health" else dict(auth))
        assert resp.status == 200, (method, path, resp.status)
    assert chamadas == nao_inferencia


# ------------------------------------------------------------------ HTTP real
async def _wait_line(sid, timeout=10.0):
    path = Path(os.environ["POOL_REQUEST_LOG"])
    loop = asyncio.get_running_loop()
    end = loop.time() + timeout
    while loop.time() < end:
        if path.exists():
            rows = [json.loads(line) for line in
                    path.read_text(encoding="utf-8").splitlines() if line]
            hit = [r for r in rows if r.get("sid") == sid and r.get("status") == 200]
            if hit:
                return hit[-1]
        await asyncio.sleep(0.02)
    raise AssertionError(f"request-log sem sid={sid} em {path}")


async def test_request_log_sid_derivado_e_cabecalho_fora_da_engine_e_do_log(tmp_path, caplog):
    segredo = "pk1-" + "0123456789abcdef" * 2
    sid = "sess-compartilhada-p014"
    bound = _bound(segredo, sid)
    rig = await make_rig(tmp_path, [{"name": "3090", "np": 1}],
                         settings={"privacy": {"key_binding": "transition"}})
    try:
        with caplog.at_level(logging.DEBUG):
            status, _headers, text = await rig.request(
                "/v1/chat/completions", _body(),
                headers={"x-pool-key-id": segredo, "x-session-id": sid})
        assert status == 200, text
        linha = await _wait_line(bound)
        assert linha["sid"] == bound and linha["sid"] != sid
        assert segredo not in json.dumps(linha)
        assert segredo not in caplog.text
        envios = [r["headers"] for e in rig.engines.values() for r in e.requests]
        assert envios and all("x-pool-key-id" not in h for h in envios)
        assert "x-pool-key-id" in DROP_REQ
    finally:
        await rig.stop()


async def test_modo_estrito_http_400_com_reason_sem_engine_e_aceita_chave_valida(tmp_path, monkeypatch):
    monkeypatch.setenv(KEY_ENV, "token-estrito")
    rig = await make_rig(tmp_path, [{"name": "3090", "np": 1}],
                         settings={"privacy": {"key_binding": "strict"},
                                   "client_key_env": KEY_ENV})
    auth = {"Authorization": "Bearer token-estrito"}
    try:
        invalidos = (
            dict(auth),
            dict(auth, **{"x-pool-key-id": "pk1-" + "a" * 31}),
            dict(auth, **{"x-pool-key-id": KEY_A, "x-session-id": "S"}),
            dict(auth, **{"x-pool-key-id": KEY_A, "x-session-id": "k1-" + "d" * 31}),
        )
        for headers in invalidos:
            status, hdrs, text = await rig.request(
                "/v1/chat/completions", _body(), headers=headers)
            assert status == 400, text
            assert hdrs.get("X-Pool-Reason") == "key_binding"
        assert not any(e.requests for e in rig.engines.values())
        for headers in (dict(auth, **{"x-pool-key-id": KEY_A}),
                        dict(auth, **{"x-pool-key-id": KEY_A, "x-session-id": KEY_SID})):
            status, _h, text = await rig.request(
                "/v1/chat/completions", _body(), headers=headers)
            assert status == 200, text
        envios = [r["headers"] for e in rig.engines.values() for r in e.requests]
        assert envios and all("x-pool-key-id" not in h for h in envios)
    finally:
        await rig.stop()


async def test_flag_off_mantem_sid_cru_e_continua_sem_repassar_chave(tmp_path):
    rig = await make_rig(tmp_path, [{"name": "3090", "np": 1}])
    try:
        segredo = "SEGREDO-OFF-P014"
        status, _h, text = await rig.request(
            "/v1/chat/completions", _body(),
            headers={"x-pool-key-id": segredo, "x-session-id": "s-off-p014"})
        assert status == 200, text
        linha = await _wait_line("s-off-p014")
        assert linha["sid"] == "s-off-p014"
        envios = [r["headers"] for e in rig.engines.values() for r in e.requests]
        assert envios and all("x-pool-key-id" not in h for h in envios)
    finally:
        await rig.stop()


def test_x_pool_key_id_redigido_no_logredact():
    out = logredact.redact("x-pool-key-id: SEGREDO-KEY-RAW")
    assert "SEGREDO-KEY-RAW" not in out and logredact.REDACTED in out
    assert "x-session-id: s-visivel" in logredact.redact("x-session-id: s-visivel")
