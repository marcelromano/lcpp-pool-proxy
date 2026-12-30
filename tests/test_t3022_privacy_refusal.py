"""P-010: pedido privado recusado ANTES da fila ainda purga o KV persistido da sessao.

O `submit` chamava `mark_session_private` depois das recusas (janela/ctx/fila cheia) e os
503 de admissao (setup indisponivel) saiam antes de qualquer `submit`: copia fria e linha
do indice do cofre ficavam de pe, e o restart restaurava a sessao. A marca persistida em
`kv_privacy` tambem so' usava o hash da conversa (`sessions.sid`), que nao casa com a chave
do scheduler/index (`x-session-id`)."""
from __future__ import annotations

import types

import pytest

from pool_proxy.app import App
from pool_proxy.kvprivacy import KVPrivacy
from pool_proxy.scheduler import BackpressureReject, CtxUnreachable
from test_t2503_vault_cold import (_VAULT_FRIO, _cold_vault, _geracoes, _hotdir, _make,
                                   _put_snapshot, _reinicia)


def _persistida(tmp_path, sid):
    hot, idx_dir = _hotdir(tmp_path / "hot"), tmp_path / "idx"
    sched, _park, _clock, cfg = _make(hot, vault=_VAULT_FRIO, index_dir=idx_dir)
    sched.vault_cold = _cold_vault(tmp_path, hot_dir=hot)
    rec, path = _put_snapshot(hot, sched, sid, size=2048, age_s=7 * 3600)
    sched.sweep_vault()
    assert sched.vault_cold.wait_idle(10.0)
    sched.sweep_vault()
    assert not path.exists() and isinstance(rec.v4_cold, dict)
    return sched, rec, hot, idx_dir, cfg


class _Req:
    def __init__(self, headers=None):
        self.headers = headers or {}

    def get(self, key, default=None):
        return default


class _Info:
    model = "qwen3.6-35b"
    est_prompt_tokens = 100
    max_tokens = 16
    chain = ["msg"]
    no_kv_persist = True


@pytest.mark.asyncio
async def test_submit_recusado_por_fila_cheia_purga_copia_fria_e_indice(tmp_path):
    sched, rec, hot, idx_dir, _cfg = _persistida(tmp_path, "s-recusa-fila")
    sched.cfg.max_queue_depth = 0
    with pytest.raises(BackpressureReject):
        await sched.submit("s-recusa-fila", "27b", 100, 100, no_kv_persist=True)
    assert rec.v4_cold is None and not _geracoes(tmp_path)
    assert sched.vault_index.rows() == []
    novo = _reinicia(tmp_path, hot, idx_dir)
    assert novo.recover_vault_index() == 0
    assert novo.vault.get("s-recusa-fila") is None


@pytest.mark.asyncio
async def test_submit_recusado_por_ctx_purga_copia_fria_e_indice(tmp_path):
    sched, rec, hot, idx_dir, _cfg = _persistida(tmp_path, "s-recusa-ctx")
    with pytest.raises(CtxUnreachable):
        await sched.submit("s-recusa-ctx", "27b", 10 ** 9, 100, no_kv_persist=True)
    assert rec.v4_cold is None and not _geracoes(tmp_path)
    assert sched.vault_index.rows() == []
    novo = _reinicia(tmp_path, hot, idx_dir)
    assert novo.recover_vault_index() == 0
    assert novo.vault.get("s-recusa-ctx") is None


@pytest.mark.asyncio
async def test_503_de_setup_purga_kv_e_persiste_marca_pelo_x_session_id(tmp_path):
    sched, rec, hot, idx_dir, _cfg = _persistida(tmp_path, "s-recusa-setup")
    app = object.__new__(App)
    app.scheduler = sched
    app.units = types.SimpleNamespace(product_of=lambda model: "35b")
    app.sessions = types.SimpleNamespace(sid=lambda info: "hash-conv")
    app.cfg = types.SimpleNamespace(settings=types.SimpleNamespace(
        privacy=types.SimpleNamespace(purge_refused_by_session_header=True)))
    app.kv_privacy = KVPrivacy(tmp_path / "kv-privacy.sqlite3")

    req = _Req({"x-session-id": "s-recusa-setup", "x-no-kv-persist": "1"})
    resp = await app._chat_scheduled(req, b"{}", {}, _Info())
    assert resp.status == 503
    assert resp.headers.get("X-Pool-Reason") == "setup_unavailable"
    # a marca persistida usa o id do scheduler (x-session-id), o mesmo da linha do indice
    assert app.kv_privacy.session("s-recusa-setup") is True
    assert app.kv_privacy.session("hash-conv") is True
    assert rec.v4_cold is None and not _geracoes(tmp_path)
    assert sched.vault_index.rows() == []
    novo = _reinicia(tmp_path, hot, idx_dir)
    assert novo.recover_vault_index(is_private=app.kv_privacy.session) == 0
    assert novo.vault.get("s-recusa-setup") is None


@pytest.mark.asyncio
async def test_503_de_startup_purga_antes_do_parse_quando_ha_x_session_id(tmp_path):
    sched, rec, hot, idx_dir, _cfg = _persistida(tmp_path, "s-recusa-start")
    app = object.__new__(App)
    app._started = False
    app.scheduler = sched
    app.cfg = types.SimpleNamespace(settings=types.SimpleNamespace(
        privacy=types.SimpleNamespace(purge_refused_by_session_header=True)))
    app.kv_privacy = KVPrivacy(tmp_path / "kv-privacy.sqlite3")
    req = _Req({"x-session-id": "s-recusa-start", "x-no-kv-persist": "1"})
    resp = await app.chat(req)
    assert resp.status == 503
    assert resp.headers.get("X-Pool-Reason") == "starting"
    assert app.kv_privacy.session("s-recusa-start") is True
    assert rec.v4_cold is None and not _geracoes(tmp_path)
    assert sched.vault_index.rows() == []
