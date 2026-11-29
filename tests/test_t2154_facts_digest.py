"""t2154 (R1) — identidade do GGUF no caminho do pedido nao pode reler 12 GB por turno.

`units.endpoint_facts` e chamado pelo scheduler a cada turno (checkpoint v4 pos-turno) e duas
vezes por migracao. Antes usava `ColdHandoff.digest`, que le o arquivo inteiro a cada chamada:
no control-host isso custou ~35 s por chamada no meio do pedido (medido em 22/11, turno de 0,3 s com
39 s de parede). Estes testes fixam o contrato do cache:

* cache quente (chave `(caminho, tamanho, mtime_ns)`) -> nao chama `digest`;
* cache frio -> chama `digest` UMA vez e passa a reusar;
* arquivo mudou (tamanho/mtime) -> invalida e mede de novo;
* sem cache possivel (hash falha) -> `endpoint_facts` devolve None (fail-closed), nunca um sha
  inventado.
"""
from __future__ import annotations

import asyncio
import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from pool_proxy import units as units_mod
from pool_proxy.units import endpoint_facts

STATE_CONTRACT = {
    "family": "mainline-v1.0.0+fork",
    "kv_layout": "upstream-v1.0.0-rotation",
    "state_version": 4,
    "read_versions": [4],
    "write_versions": [4],
}


class FakeColdHandoff:
    """CopIA minima do ColdHandoff: cache por (path, size, mtime_ns) + contagem de hashs."""

    def __init__(self, path: Path):
        self.path = path
        self.hashes: dict[tuple, str] = {}
        self.hash_tasks: dict[str, asyncio.Task] = {}
        self.digest_calls = 0
        self.fail = False

    def hash_key(self, path):
        st = Path(path).stat()
        return (str(Path(path).absolute()), st.st_size, st.st_mtime_ns)

    def ready_digest(self, path):
        key = self.hash_key(path)
        if key not in self.hashes and key[0] not in self.hash_tasks:
            self.hash_tasks[key[0]] = asyncio.create_task(self._hash(key))
        return self.hashes.get(key)

    async def _hash(self, key):
        try:
            value = await asyncio.to_thread(self.digest, key[0])
            if self.hash_key(key[0]) == key:
                self.hashes[key] = value
        finally:
            self.hash_tasks.pop(key[0], None)

    def digest(self, path):
        self.digest_calls += 1
        if self.fail:
            raise OSError("disco fora")
        data = Path(path).read_bytes()
        return hashlib.sha256(data).hexdigest()

    def operations_for(self, st):
        return object()

    async def req(self, st, method, path, body=None):
        raise AssertionError("nao deveria falar com a engine neste teste")


def _app(path: Path):
    cfg = SimpleNamespace(
        name="rx-27b", router=False, np=2, ctx_max=131072, kv_unified_ctx=131072,
        handoff_gguf_path=str(path), handoff_model_path="/models/swift.gguf",
        handoff_preset={"cache-type-k": "q8_0", "cache-type-v": "q4_0"},
    )
    st = SimpleNamespace(cfg=cfg)
    return SimpleNamespace(
        pool=SimpleNamespace(states={"rx-27b": st}),
        modes={},
        cold_handoff=FakeColdHandoff(path),
    )


@pytest.fixture(autouse=True)
def _fake_discover(monkeypatch):
    async def discover(request, client, **_kw):   # t2420: o contrato real ganhou `observe`
        return {"state_contract": dict(STATE_CONTRACT)}
    monkeypatch.setattr(units_mod.state_contract, "discover", discover)


def test_cache_frio_mede_uma_vez_e_reusa(tmp_path):
    gguf = tmp_path / "swift.gguf"
    gguf.write_bytes(b"x" * 4096)
    app = _app(gguf)

    first = asyncio.run(endpoint_facts(app, "rx-27b"))
    assert first is not None
    assert first.gguf_sha256 == hashlib.sha256(b"x" * 4096).hexdigest()
    assert app.cold_handoff.digest_calls == 1

    for _ in range(3):                      # tres turnos seguidos: nenhum rehash
        again = asyncio.run(endpoint_facts(app, "rx-27b"))
        assert again.gguf_sha256 == first.gguf_sha256
    assert app.cold_handoff.digest_calls == 1


def test_arquivo_mudou_invalida_o_cache(tmp_path):
    gguf = tmp_path / "swift.gguf"
    gguf.write_bytes(b"a" * 1024)
    app = _app(gguf)
    assert asyncio.run(endpoint_facts(app, "rx-27b")).gguf_sha256
    gguf.write_bytes(b"b" * 2048)            # tamanho e conteudo diferentes
    facts = asyncio.run(endpoint_facts(app, "rx-27b"))
    assert facts.gguf_sha256 == hashlib.sha256(b"b" * 2048).hexdigest()
    assert app.cold_handoff.digest_calls == 2


def test_sem_hash_possivel_falha_fechado(tmp_path):
    gguf = tmp_path / "swift.gguf"
    gguf.write_bytes(b"c" * 512)
    app = _app(gguf)
    app.cold_handoff.fail = True
    assert asyncio.run(endpoint_facts(app, "rx-27b")) is None


def test_sem_handoff_gguf_nao_inventa_identidade(tmp_path):
    gguf = tmp_path / "swift.gguf"
    gguf.write_bytes(b"d" * 512)
    app = _app(gguf)
    app.pool.states["rx-27b"].cfg.handoff_gguf_path = ""
    assert asyncio.run(endpoint_facts(app, "rx-27b")) is None
