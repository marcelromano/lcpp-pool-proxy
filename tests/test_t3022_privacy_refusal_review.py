"""P-010 (revisao da t3022): lacunas da purga de KV privado em recusa antes da fila."""
from __future__ import annotations

import json
import types
from pathlib import Path

import pytest

from pool_proxy.app import App
from pool_proxy.kvprivacy import KVPrivacy
from pool_proxy.routing.request_info import RequestInfo
from pool_proxy.sessions import LowSessions
from test_t2503_vault_cold import (_VAULT_FRIO, _cold_vault, _geracoes, _hotdir, _make,
                                   _put_snapshot, _reinicia)
from test_t3022_privacy_refusal import _Info, _persistida, _Req

SETTINGS = types.SimpleNamespace(chars_per_token=4, image_tokens=0, default_max_tokens=16)
UMA = [{"role": "user", "content": "oi"}]
DUAS = [{"role": "system", "content": "s"}, {"role": "user", "content": "oi"}]


class _ReqCorpo(_Req):
    def __init__(self, headers, body):
        super().__init__(headers)
        self._raw = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.lido = 0

    async def read(self):
        self.lido += 1
        return self._raw


def _app(tmp_path, sched, *, flag=True, **over):
    app = object.__new__(App)
    app._started = False
    app.scheduler = sched
    settings = types.SimpleNamespace(**vars(SETTINGS))
    settings.privacy = types.SimpleNamespace(purge_refused_by_session_header=flag)
    app.cfg = types.SimpleNamespace(settings=settings)
    app.sessions = types.SimpleNamespace(sid=LowSessions.sid)
    app.kv_privacy = KVPrivacy(tmp_path / "kv-privacy.sqlite3")
    for nome, valor in over.items():
        setattr(app, nome, valor)
    return app


def _purgada(tmp_path, sched, rec):
    return rec.v4_cold is None and not _geracoes(tmp_path) and sched.vault_index.rows() == []


# -- caminhos de recusa sem purga ---------------------------------------------------------
@pytest.mark.parametrize("msgs,pos", [(UMA, 0), (DUAS, 1)])
async def test_503_de_startup_sem_x_session_id_purga_pela_conversa(tmp_path, msgs, pos):
    sid = RequestInfo.from_body({"messages": msgs}, SETTINGS).chain[pos]
    sched, rec, _hot, _idx, _cfg = _persistida(tmp_path, sid)
    app = _app(tmp_path, sched)
    resp = await app.chat(_ReqCorpo({"x-no-kv-persist": "1"}, {"messages": msgs}))
    assert resp.status == 503 and app.kv_privacy.session(sid)
    assert _purgada(tmp_path, sched, rec)


@pytest.mark.parametrize("corpo", [b"{", b"[]", b'{"messages": 3}', b'{"messages": ["x"]}'])
async def test_503_de_startup_com_corpo_invalido_continua_503(tmp_path, corpo):
    sched, rec, _hot, _idx, _cfg = _persistida(tmp_path, "s-alheia")
    resp = await _app(tmp_path, sched).chat(_ReqCorpo({"x-no-kv-persist": "1"}, corpo))
    assert resp.status == 503 and isinstance(rec.v4_cold, dict)


async def test_falha_ao_persistir_a_marca_ainda_purga(tmp_path):
    sched, rec, _hot, _idx, _cfg = _persistida(tmp_path, "s-marca")
    app = _app(tmp_path, sched)

    def quebra(*_a, **_k):
        raise OSError("disco cheio")
    app.kv_privacy.mark = quebra
    with pytest.raises(OSError):
        await app.chat(_Req({"x-session-id": "s-marca", "x-no-kv-persist": "1"}))
    assert _purgada(tmp_path, sched, rec)


async def test_recusa_com_header_purga_tambem_o_kv_salvo_pelo_hash_da_conversa(tmp_path):
    sched, rec, _hot, _idx, _cfg = _persistida(tmp_path, "hash-conv")
    app = _app(tmp_path, sched, units=types.SimpleNamespace(product_of=lambda model: "35b"),
               sessions=types.SimpleNamespace(sid=lambda info: "hash-conv"))
    req = _Req({"x-session-id": "s-outra", "x-no-kv-persist": "1"})
    assert (await app._chat_scheduled(req, b"{}", {}, _Info())).status == 503
    assert app.kv_privacy.session("hash-conv") and _purgada(tmp_path, sched, rec)


async def test_x_session_id_com_prefixo_anon_tambem_persiste_a_marca(tmp_path):
    sched, _rec, _hot, _idx, _cfg = _persistida(tmp_path, "anon-cliente")
    app = _app(tmp_path, sched)
    await app.chat(_Req({"x-session-id": "anon-cliente", "x-no-kv-persist": "1"}))
    assert app.kv_privacy.session("anon-cliente")


# -- purga/marca indevida -----------------------------------------------------------------
async def test_pedido_sem_marca_nao_purga_nem_le_o_corpo(tmp_path):
    sched, rec, _hot, _idx, _cfg = _persistida(tmp_path, "s-publica")
    req = _ReqCorpo({"x-session-id": "s-publica"}, {"messages": DUAS})
    assert (await _app(tmp_path, sched).chat(req)).status == 503
    assert isinstance(rec.v4_cold, dict) and req.lido == 0


async def test_marca_herdada_da_conversa_nao_contamina_o_x_session_id_alheio(tmp_path):
    """Mesmo inicio de conversa de um pedido privado: o turno e' protegido, mas a sessao de
    quem nunca pediu privacidade nao vira privada para sempre (nem espalha a marca)."""
    sched, _rec, _hot, _idx, _cfg = _persistida(tmp_path, "s-publica")
    app = _app(tmp_path, sched, units=types.SimpleNamespace(product_of=lambda model: "35b"),
               sessions=types.SimpleNamespace(sid=lambda info: "hash-conv"))
    app.kv_privacy.mark("session", "hash-conv")
    assert (await app._chat_scheduled(_Req({"x-session-id": "s-publica"}), b"{}", {},
                                      _Info())).status == 503
    assert not app.kv_privacy.session("s-publica")


# -- corrida com save/promocao/boot em voo ------------------------------------------------
async def test_marca_durante_o_checkpoint_nao_deixa_snapshot(tmp_path):
    hot = _hotdir(tmp_path / "hot")
    sched, park, _clock, _cfg = _make(hot, vault=_VAULT_FRIO, index_dir=tmp_path / "idx")

    async def save_v4(backend, slot, session_id, model=""):
        nome = f"unit-{backend}-{slot}-corrida.bin"
        (hot / nome).write_bytes(b"x" * 64)
        sched.mark_session_private(session_id)       # recusa privada com o save em voo
        return {"filename": nome, "session_id": session_id}, 64, 0.01
    lease = await sched.submit("s-voo", "27b", 100, 100)
    park.save_v4 = save_v4
    await sched.complete_turn(lease, 5000, save_checkpoint=True)
    assert sched.vault.get("s-voo").v4_snapshot is None
    assert not list(Path(hot).glob("unit-*.bin")) and sched.vault_index.rows() == []


async def test_marca_durante_a_promocao_nao_devolve_o_kv_ao_tmpfs(tmp_path):
    sched, rec, hot, _idx, _cfg = _persistida(tmp_path, "s-promo")
    original = sched.vault_cold.promote

    def promote(alvo):
        handle = original(alvo)
        sched.mark_session_private("s-promo")
        return handle
    sched.vault_cold.promote = promote
    assert await sched._vault_promote(rec) is False
    assert rec.v4_snapshot is None and not list(Path(hot).glob("unit-*.bin"))
    assert _purgada(tmp_path, sched, rec)


async def test_marca_durante_a_copia_fria_some_na_varredura(tmp_path):
    hot = _hotdir(tmp_path / "hot")
    sched, _p, _c, _cfg = _make(hot, vault=_VAULT_FRIO, index_dir=tmp_path / "idx")
    sched.vault_cold = _cold_vault(tmp_path, hot_dir=hot)
    copia = sched.vault_cold._copy

    def copy(job):
        sched.mark_session_private("s-copia")
        copia(job)
    sched.vault_cold._copy = copy
    rec, _path = _put_snapshot(hot, sched, "s-copia", size=2048, age_s=7 * 3600)
    sched.sweep_vault()
    assert sched.vault_cold.wait_idle(10.0)
    sched.sweep_vault()
    assert _purgada(tmp_path, sched, rec)


async def test_marca_durante_o_recover_do_boot_nao_ressuscita_a_sessao(tmp_path):
    hot, idx = _hotdir(tmp_path / "hot"), tmp_path / "idx"
    velho, _p, _c, _cfg = _make(hot, vault=_VAULT_FRIO, index_dir=idx)
    velho._vault_index_put(_put_snapshot(hot, velho, "s-boot")[0])
    novo = _reinicia(tmp_path, hot, idx)
    marcas: set[str] = set()

    def is_private(sid):
        antes = sid in marcas
        if not marcas:               # a recusa 503 chega logo depois da leitura da marca
            marcas.add(sid)
            novo.mark_session_private(sid)
        return antes
    novo.recover_vault_index(is_private=is_private)
    rec = novo.vault.get("s-boot")
    assert marcas == {"s-boot"}
    assert rec is None or (rec.no_kv_persist and rec.v4_snapshot is None)
    assert not _geracoes(tmp_path) and novo.vault_index.rows() == []


async def test_purga_na_recusa_tira_a_sessao_da_conta_do_host_virtual(tmp_path):
    hot = _hotdir(tmp_path / "hot")
    sched, _p, _c, _cfg = _make(hot, virtual_slots={"enabled": True})
    _put_snapshot(hot, sched, "s-host")
    sched.virt.mark_parked("s-host", 1024, 100)
    sched.cfg.max_queue_depth = 0
    from pool_proxy.scheduler import BackpressureReject
    with pytest.raises(BackpressureReject):
        await sched.submit("s-host", "27b", 100, 100, no_kv_persist=True)
    assert sched.virt.residency("s-host") == "absent"


# -- flags do cofre desligadas ------------------------------------------------------------
async def test_vault_desligado_recusa_privada_nao_cria_arquivo(tmp_path):
    hot = _hotdir(tmp_path / "hot")
    sched, _p, _c, _cfg = _make(hot, index_dir=tmp_path / "idx")
    app = _app(tmp_path, sched)
    resp = await app.chat(_Req({"x-session-id": "s-off", "x-no-kv-persist": "1"}))
    assert resp.status == 503 and sched.vault.get("s-off") is None
    assert not (tmp_path / "idx").exists() and not (tmp_path / "cold").exists()


def test_gate_de_tamanho_de_modulo_da_arvore_real():
    from test_f302_module_size_gate import module_size_gate
    raiz = Path(__file__).resolve().parents[1]
    resultado = module_size_gate.check_module_sizes(raiz)
    assert resultado["ok"], module_size_gate.format_result(resultado)
