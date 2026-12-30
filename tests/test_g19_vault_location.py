"""G19/B-11: Location state machine integrated into the vault index (flag OFF by default)."""
from __future__ import annotations

import os
import sqlite3
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.dirname(__file__))

from test_r0_scheduler import FakeClock, FakeParkAndTransport, FakeProbe, make_scheduler_cfg  # noqa: E402
from test_t2155_vault import _healthy  # noqa: E402

from pool_proxy.config.schema import VaultIndexCfg  # noqa: E402
from pool_proxy.kvtier_api import index_enabled  # noqa: E402
from pool_proxy.obs.metrics import Metrics  # noqa: E402
from pool_proxy.scheduler import GlobalScheduler  # noqa: E402
from pool_proxy.vaultindex import (DELETING, SERVING, WRITING,  # noqa: E402
                                   VaultIndex)


def _rec(sid="s1", filename="g1.bin", nbytes=4, product="27b", board="b", slot=0,
         tokens=128, now=1000.0, cold=None):
    return SimpleNamespace(
        session_id=sid, product=product, board=board, slot=slot, tokens=tokens,
        last_active_at=now, v4_snapshot=({"filename": filename, "session_id": sid}
                                         if filename else None),
        v4_owner=sid, v4_layout="", v4_bytes=nbytes, v4_cold=cold, v4_codec_laps=0,
        v4_origin={"backend": "b", "product": product, "family": "f",
                   "state_version": 4},
    )


def test_disabled_flag_keeps_old_index_shape_and_no_location_table(tmp_path):
    idx = VaultIndex(tmp_path, enabled=True, history=True, location=False)
    (tmp_path / "g1.bin").write_bytes(b"1234")
    assert idx.put(_rec(), now=10.0)
    assert idx.rows() and idx.rows()[0]["file"] == "g1.bin"
    assert "state" not in idx.rows()[0]
    assert "states" not in idx.stats()
    assert idx.reserve("s1", "other.bin") is None
    assert idx.contagem() == {WRITING: 0, SERVING: 0, DELETING: 0}
    with sqlite3.connect(idx.path) as db:
        tables = {r[0] for r in db.execute(
            "SELECT name FROM sqlite_master WHERE type='table'")}
    assert "vault_location" not in tables
    assert VaultIndexCfg().location is False
    assert not index_enabled(VaultIndexCfg(enabled=False, history=False, location=False))
    assert index_enabled(VaultIndexCfg(enabled=False, history=False, location=True))
    cfg = make_scheduler_cfg(scheduler_over={"vault": {"index": {"location": True}}})
    assert cfg.settings.units.scheduler.vault.index.location is True
    cfg2 = make_scheduler_cfg(scheduler_over={"vault": {}})
    assert cfg2.settings.units.scheduler.vault.index.location is False


def test_contract_restart_fence_expiry_generation_and_old_row(tmp_path):
    agora = [1000.0]

    def abre():
        return VaultIndex(tmp_path, enabled=True, location=True,
                          clock=lambda: agora[0], prazo_s=60.0)

    antes = abre()
    boa = antes.reservar("s1", "g1.bin")
    (tmp_path / "g1.bin").write_bytes(b"1234")
    assert antes.confirmar(boa, 4)
    meio = antes.reservar("s1", "g2.bin")
    (tmp_path / "g2.bin").write_bytes(b"12")          # queda antes da confirmacao
    assert antes.servir("s1").filename == "g1.bin"
    assert antes.contagem() == {WRITING: 1, SERVING: 1, DELETING: 0}
    assert "g2.bin" in antes.protegidos()

    depois = abre()                                   # restart
    assert depois.servir("s1").filename == "g1.bin"
    assert depois.contagem() == {WRITING: 1, SERVING: 1, DELETING: 0}
    assert depois.stats()["states"] == depois.contagem()
    assert "g2.bin" in depois.protegidos()
    assert depois.recover()[0]["file"] == "g1.bin"    # writing nunca volta
    assert not depois.confirmar(meio, 2)               # cerca do epoch
    assert not antes.confirmar(meio, 2)                # escritor zumbi
    zumbi = antes.put(_rec(filename="g2.bin", nbytes=2, now=agora[0]), now=agora[0])
    assert zumbi is False
    assert {r["file"] for r in depois.rows()} == {"g1.bin"}

    agora[0] += 61.0
    depois.expirar()
    depois.purgar()
    assert not (tmp_path / "g2.bin").exists()
    assert depois.contagem() == {WRITING: 0, SERVING: 1, DELETING: 0}

    velha = depois.reservar("s1", "g3.bin")
    nova = depois.reservar("s1", "g4.bin")
    assert velha.generation > meio.generation
    assert nova.generation > velha.generation
    for loc in (velha, nova):
        (tmp_path / loc.filename).write_bytes(b"123")
    assert depois.confirmar(nova, 3)
    assert not depois.confirmar(velha, 3)
    assert depois.servir("s1").filename == "g4.bin"

    # flag OFF antigo: linha no snapshot_index sem estado vira serving na migracao
    antigo_dir = tmp_path / "old"
    antigo_dir.mkdir()
    antigo = VaultIndex(antigo_dir, enabled=True, location=False)
    (antigo_dir / "g1.bin").write_bytes(b"1234")
    assert antigo.put(_rec())
    novo = VaultIndex(antigo_dir, enabled=True, location=True)
    assert novo.contagem() == {WRITING: 0, SERVING: 1, DELETING: 0}
    assert [r["file"] for r in novo.recover()] == ["g1.bin"]
    assert novo.servir("s1").filename == "g1.bin"


def test_failed_save_is_never_serving_and_truncated_file_rejected(tmp_path):
    idx = VaultIndex(tmp_path, enabled=True, location=True)
    reserva = idx.reservar("s1", "g1.bin")
    assert idx.contagem() == {WRITING: 1, SERVING: 0, DELETING: 0}
    assert not idx.confirmar(reserva, 4)                # arquivo ausente
    (tmp_path / "g1.bin").write_bytes(b"12")            # arquivo truncado
    assert not idx.confirmar(reserva, 4)
    assert idx.rows() == []
    assert idx.servir("s1") is None
    with pytest.raises(ValueError):
        idx.reservar("s1", "../fora.bin")
    with pytest.raises(ValueError):
        idx.reservar("s1", "a/b.bin")


class _LocationFileTransport(FakeParkAndTransport):
    """Save v4 real no diretorio quente, aceitando o filename reservado."""

    def __init__(self, clock, directory: Path, *, size=128, fail=False, hold=None):
        super().__init__(clock)
        self.dir = Path(directory)
        self.size = int(size)
        self.fail = bool(fail)
        self.hold = hold
        self.sched = None
        self.seen: list[tuple] = []

    async def save_v4(self, backend, slot, session_id, model="", filename=None):
        await self.clock.sleep(self.save_s)
        if self.sched is not None:
            self.seen.append((filename, dict(self.sched.vault_index.contagem())))
        if self.fail:
            raise RuntimeError("save falhou")
        if filename:
            (self.dir / filename).write_bytes(b"z" * self.size)
        return ({"session_id": session_id, "origin": backend, "slot": slot,
                 "filename": filename or "unit-fallback.bin", "tokens": 4096,
                 "bytes": self.size}, self.size, self.save_s)


def _sched(directory: Path, transport, *, location=True):
    clock = transport.clock
    vault = {"index": {"enabled": True, "location": location,
                       "dir": str(directory / "vault-index")}}
    cfg = make_scheduler_cfg(scheduler_over={"vault": vault, "checkpoint_on_turn": True})
    sched = GlobalScheduler(
        cfg.settings.units, {b.name: b for b in cfg.backends}, ops=transport,
        transport=transport, metrics=Metrics(), clock=clock.now, sleep=clock.sleep,
        host_probe=FakeProbe(), snapshot_dir=str(directory / "hot"),
        vault_index_dir=str(directory / "vault-index"),
    )
    transport.sched = sched
    _healthy(sched)
    return sched, clock


async def test_scheduler_reserves_before_save_and_confirms_after(tmp_path):
    hot = tmp_path / "hot"
    hot.mkdir()
    clock = FakeClock()
    transport = _LocationFileTransport(clock, hot)
    sched, _ = _sched(tmp_path, transport)
    assert sched.vault_index.location is True
    assert await sched._park_session("backend-au", 0, "s1", "27b") is True
    filename, counts_in_save = transport.seen[0]
    assert filename and counts_in_save == {WRITING: 1, SERVING: 0, DELETING: 0}
    assert sched.vault_index.contagem() == {WRITING: 0, SERVING: 1, DELETING: 0}
    assert sched.snapshot()["vault"]["index"]["states"] == {
        WRITING: 0, SERVING: 1, DELETING: 0}
    rows = sched.vault_index.rows()
    assert [(r["sid"], r["file"], r["state"]) for r in rows] == [
        ("s1", filename, SERVING)]
    assert filename in sched.vault_index.names()
    assert sched.vault_index.servir("s1").filename == filename


async def test_scheduler_failed_save_restart_and_expiry(tmp_path):
    hot = tmp_path / "hot"
    hot.mkdir()
    clock = FakeClock()
    transport = _LocationFileTransport(clock, hot, fail=True)
    sched, _ = _sched(tmp_path, transport)
    with pytest.raises(Exception):
        await sched._park_session("backend-au", 0, "s1", "27b")
    filename, counts_in_save = transport.seen[0]
    assert counts_in_save == {WRITING: 1, SERVING: 0, DELETING: 0}
    assert sched.vault_index.contagem() == {WRITING: 1, SERVING: 0, DELETING: 0}
    assert sched.vault_index.rows() == []
    assert sched.vault_index.servir("s1") is None

    # restart: a reserva escrita nao vira sessao servida; o nome segue protegido
    clock2 = FakeClock()
    transport2 = _LocationFileTransport(clock2, hot)
    sched2, _ = _sched(tmp_path, transport2)
    assert sched2.recover_vault_index() == 0
    assert sched2.vault_index.contagem() == {WRITING: 1, SERVING: 0, DELETING: 0}
    assert filename in sched2.vault_index.names()

    # apos o prazo, sweep purga a reserva e o arquivo parcial (se existir)
    (hot / filename).write_bytes(b"p")
    sched2.vault_index.prazo_s = 60.0
    clock2.t += 61.0
    out = sched2.sweep_vault()
    assert out["sessions"] == 0
    assert sched2.vault_index.contagem() == {WRITING: 0, SERVING: 0, DELETING: 0}
    assert not (hot / filename).exists()
    assert filename not in sched2.vault_index.names()


async def test_demotion_marks_deleting_before_unlink_and_crash_does_not_serve(tmp_path, monkeypatch):
    hot = tmp_path / "hot"
    hot.mkdir()
    clock = FakeClock()
    transport = _LocationFileTransport(clock, hot)
    sched, _ = _sched(tmp_path, transport)
    filename = "unit-backend-ax.bin"
    (hot / filename).write_bytes(b"abcd")
    rec = _rec(sid="s1", filename=filename, nbytes=4)
    rec.v4_snapshot["slot"] = 0
    sched.vault.records["s1"] = rec
    sched._vault_index_put(rec)
    assert sched.vault_index.servir("s1").filename == filename

    seen = {}

    def crash_before_put(_rec):
        seen["counts"] = sched.vault_index.contagem()
        seen["served"] = sched.vault_index.servir(_rec.session_id)
        raise RuntimeError("queda entre unlink e put")

    monkeypatch.setattr(sched, "_vault_index_put", crash_before_put)
    monkeypatch.setattr(sched, "vault_cold", SimpleNamespace(drop=lambda ref: None))
    ref = {"generation": "g1", "hot": filename, "size": 4}
    with pytest.raises(RuntimeError):
        sched._vault_apply_demotion(rec, ref, "lru")
    assert not (hot / filename).exists()
    assert seen["served"] is None
    assert seen["counts"][DELETING] == 1
    assert seen["counts"][SERVING] == 0

    # restart depois da queda: a Location deleting nao e' recuperada nem servida
    novo = VaultIndex(tmp_path / "vault-index", enabled=True, location=True,
                      snapshot_dir=hot)
    assert novo.recover() == []
    assert novo.servir("s1") is None
    assert novo.contagem() == {WRITING: 0, SERVING: 0, DELETING: 0}


def test_refused_confirm_never_purges_the_referenced_snapshot(tmp_path):
    """`n_written` menor que o arquivo nao e' truncamento: confirma e nao purga."""
    agora = [1000.0]
    idx = VaultIndex(tmp_path, enabled=True, location=True,
                     clock=lambda: agora[0], prazo_s=60.0)
    idx.reservar("s1", "g1.bin")
    (tmp_path / "g1.bin").write_bytes(b"123456")          # cabecalho alem do n_written
    (tmp_path / "g1.bin.ckpt").write_bytes(b"ck")
    assert idx.put(_rec(nbytes=4), now=agora[0])
    agora[0] += 61.0
    idx.reap()
    assert (tmp_path / "g1.bin").exists()
    assert idx.servir("s1").filename == "g1.bin"


def test_reaped_reservation_is_not_resurrected_without_a_file(tmp_path):
    agora = [1000.0]
    idx = VaultIndex(tmp_path, enabled=True, location=True,
                     clock=lambda: agora[0], prazo_s=60.0)
    idx.reservar("s1", "g1.bin")
    agora[0] += 61.0
    idx.reap()
    assert idx.put(_rec(), now=agora[0]) is False
    assert idx.rows() == []


async def test_demotion_unlink_failure_keeps_the_hot_location(tmp_path, monkeypatch):
    hot = tmp_path / "hot"
    hot.mkdir()
    clock = FakeClock()
    sched, _ = _sched(tmp_path, _LocationFileTransport(clock, hot))
    (hot / "unit-backend-ba.bin").write_bytes(b"abcd")
    rec = _rec(filename="unit-backend-ba.bin")
    sched.vault.records["s1"] = rec
    sched._vault_index_put(rec)
    monkeypatch.setattr(sched, "vault_cold", SimpleNamespace(drop=lambda ref: None))
    real_unlink = Path.unlink

    def recusa(self, *a, **kw):
        if self.name == "unit-backend-ba.bin":
            raise PermissionError("ocupado")
        return real_unlink(self, *a, **kw)

    with monkeypatch.context() as m:
        m.setattr(Path, "unlink", recusa)
        assert sched._vault_apply_demotion(rec, {"generation": "g", "hot": "unit-backend-ba.bin",
                                                 "size": 4}, "lru") is False
    sched.vault_index.reap()
    assert (hot / "unit-backend-ba.bin").exists()
    assert sched.vault_index.servir("s1").filename == "unit-backend-ba.bin"


# -- revisao do porte (P-009): o registro vivo do cofre manda na purga ----------------


async def test_refused_confirm_keeps_the_file_the_record_still_references(tmp_path, monkeypatch):
    """`put` falhou (sqlite ocupado): a reserva expira, mas o registro aponta o arquivo."""
    hot = tmp_path / "hot"
    hot.mkdir()
    clock = FakeClock()
    transport = _LocationFileTransport(clock, hot)
    sched, _ = _sched(tmp_path, transport)
    real_db = sched.vault_index._location_put

    def ocupado(*a, **kw):
        return False

    monkeypatch.setattr(sched.vault_index, "_location_put", ocupado)
    assert await sched._park_session("backend-au", 0, "s1", "27b") is True
    monkeypatch.setattr(sched.vault_index, "_location_put", real_db)
    filename = sched.vault.get("s1").v4_snapshot["filename"]
    assert sched.vault_index.contagem()[WRITING] == 1
    sched.vault_index.prazo_s = 60.0
    clock.t += 61.0
    sched.sweep_vault()
    assert (hot / filename).exists()
    assert sched.vault.get("s1").v4_snapshot["filename"] == filename
    assert sched.vault_index.servir("s1") is None      # nao confirmada: nunca servida


async def test_index_delete_during_a_save_in_flight_keeps_the_new_file(tmp_path):
    """Despejo do snapshot ANTIGO (`_vault_index_del`) enquanto o novo esta' sendo salvo."""
    hot = tmp_path / "hot"
    hot.mkdir()
    clock = FakeClock()

    class _DespejaNoMeio(_LocationFileTransport):
        async def save_v4(self, backend, slot, session_id, model="", filename=None):
            (self.dir / filename).write_bytes(b"z" * 64)     # engine ja' escrevendo
            self.sched._vault_index_del(session_id)
            assert (self.dir / filename).exists()
            return await super().save_v4(backend, slot, session_id, model, filename)

    sched, _ = _sched(tmp_path, _DespejaNoMeio(clock, hot))
    assert await sched._park_session("backend-au", 0, "s1", "27b") is True
    filename = sched.vault.get("s1").v4_snapshot["filename"]
    assert (hot / filename).exists()
    assert sched.vault_index.servir("s1").filename == filename


def test_older_generation_refused_but_referenced_is_not_purged(tmp_path):
    """Dois saves do mesmo sid terminam fora de ordem: o registro fica com o mais velho."""
    hot = tmp_path / "hot"
    hot.mkdir()
    clock = FakeClock()
    sched, _ = _sched(tmp_path, _LocationFileTransport(clock, hot))
    idx = sched.vault_index
    velha, nova = "unit-backend-bg.bin", "unit-backend-be.bin"
    for nome in (velha, nova):
        idx.reservar("s1", nome, now=clock.now())
        (hot / nome).write_bytes(b"abcd")
    rec = _rec(filename=nova)
    sched.vault.records["s1"] = rec
    sched._vault_index_put(rec)
    rec.v4_snapshot = {"filename": velha, "session_id": "s1"}
    sched._vault_index_put(rec)                          # recusada: geracao mais velha
    idx.prazo_s = 60.0
    clock.t += 61.0
    sched.sweep_vault()
    assert (hot / velha).exists()


def test_purge_is_skipped_when_references_cannot_be_read(tmp_path):
    idx = VaultIndex(tmp_path, enabled=True, location=True, prazo_s=0.0)
    idx.reservar("s1", "g1.bin")
    (tmp_path / "g1.bin").write_bytes(b"1234")

    def quebra():
        raise RuntimeError("cofre em mutacao")

    idx.em_uso = quebra
    assert idx.reap() == 0
    assert (tmp_path / "g1.bin").exists()


def test_reenabling_after_a_flag_off_period_trusts_the_newer_legacy_row(tmp_path):
    """Liga (reserva sem confirmacao) -> desliga (grava o mesmo arquivo) -> religa."""
    agora = [1000.0]
    ligado = VaultIndex(tmp_path, enabled=True, location=True,
                        clock=lambda: agora[0], prazo_s=60.0)
    ligado.reservar("s1", "g1.bin")
    (tmp_path / "g1.bin").write_bytes(b"1234")
    desligado = VaultIndex(tmp_path, enabled=True, location=False)
    assert desligado.put(_rec(now=agora[0]), now=agora[0])
    agora[0] += 61.0
    religado = VaultIndex(tmp_path, enabled=True, location=True,
                          clock=lambda: agora[0], prazo_s=60.0)
    assert [r["file"] for r in religado.recover()] == ["g1.bin"]
    assert (tmp_path / "g1.bin").exists()
    assert religado.contagem() == {WRITING: 0, SERVING: 1, DELETING: 0}
    # a conversao e' unica: um religar posterior nao reabre nada
    denovo = VaultIndex(tmp_path, enabled=True, location=True,
                        clock=lambda: agora[0], prazo_s=60.0)
    assert [r["file"] for r in denovo.recover()] == ["g1.bin"]
    assert denovo.contagem() == {WRITING: 0, SERVING: 1, DELETING: 0}
