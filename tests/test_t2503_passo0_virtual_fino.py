"""t2503 passo 0 — sessoes one-shot no cofre e guarda de espaco livre do tmpfs.

Duas correcoes que vao a producao antes do resto da t2503 (as duas com regressao aqui):

**(a) `virtual_slots.min_park_tokens` (default 4096).** O Hermes faz ~100 chamadas one-shot
por 2 h (prompt ~560 tokens, geracao 4); cada uma virava uma sessao propria e cada uma
estacionava um `unit-*.bin` de ~200 MB (o overhead FIXO de 188,5 MiB do 35B, medido na
t2311) — 61 arquivos = 13,6 GiB do tmpfs em 30/11. Vítima abaixo do piso nao vai para o
cofre: o slot e' liberado sem save e sem chamar a engine.

**(b) guarda de espaco livre (`vault.min_free_bytes`, default 2 GiB).** Antes de qualquer
save/park o cofre mede o mount (`shutil.disk_usage`), despeja LRU se faltar folga e, se
ainda faltar, **recusa** (`no_space`) sem POST para a engine. Em 30/11 18:21 o `/kvslots`
chegou a 32/32 GiB, o save caiu em ENOSPC no 27B e no 35B e o cliente viu 503.
"""
from __future__ import annotations

import os
import shutil
import sys
from collections import namedtuple
from pathlib import Path

import pytest

sys.path.insert(0, os.path.dirname(__file__))

from test_r0_scheduler import (  # noqa: E402
    FakeClock,
    FakeParkAndTransport,
    FakeProbe,
    make_scheduler_cfg,
    set_v4_facts,
)
from test_t2155_vault import _healthy  # noqa: E402

from pool_proxy import config as cfgmod  # noqa: E402
from pool_proxy.obs.metrics import Metrics  # noqa: E402
from pool_proxy.scheduler import GlobalScheduler  # noqa: E402
from pool_proxy.virtual_slots import ABSENT  # noqa: E402

GIB = 1024 ** 3
_Usage = namedtuple("_Usage", "total used free")


class _SlotTransport(FakeParkAndTransport):
    """Devolve um handle com `filename` (o `unit-*.bin` que o cofre indexaria)."""

    def __init__(self, clock, directory: Path, size: int = 4096) -> None:
        super().__init__(clock)
        self.dir = Path(directory)
        self.size = int(size)
        self.saves = 0

    async def save_v4(self, backend, slot, session_id, model=""):
        self.saves += 1
        fname = f"unit-{backend}-{slot}-{session_id}.bin"
        (self.dir / fname).write_bytes(b"s" * self.size)
        return ({"session_id": session_id, "filename": fname, "bytes": self.size,
                 "tokens": 560, "origin": backend, "slot": slot}, self.size, 0.01)


def _make(directory, *, vault=None, virt=None, transport=None, index_dir=None):
    clock = FakeClock()
    over = {"checkpoint_on_turn": True}
    if vault is not None:
        over["vault"] = vault
    if virt is not None:
        over["virtual_slots"] = virt
    cfg = make_scheduler_cfg(scheduler_over=over)
    park = transport or _SlotTransport(clock, Path(directory))
    set_v4_facts(park)
    sched = GlobalScheduler(
        cfg.settings.units,
        {b.name: b for b in cfg.backends},
        ops=park,
        transport=park,
        metrics=Metrics(),
        clock=clock.now,
        sleep=clock.sleep,
        host_probe=FakeProbe(),
        snapshot_dir=str(directory),
        low_session_max_bytes=cfg.settings.low_session_max_bytes,
        vault_index_dir=str(index_dir or (Path(directory) / "vault-index")),
    )
    _healthy(sched)
    return sched, park, clock, cfg


def _victim(sched, sid="vitima", *, tokens=560, size=None, slot=0, board="rtx3090-27b"):
    """Sessao residente no slot `slot` com snapshot antigo (opcional)."""
    b = sched.boards[board]
    b.mark_slot_used(slot, sid, tokens)
    sched.virt.mark_resident(sid, b.backend, slot, tokens,
                            nbytes=int(size or 0))
    rec = sched.vault.ensure(sid, "27b", now=sched.clock())
    rec.tokens = tokens
    rec.board = board
    rec.slot = slot
    if size:
        path = Path(sched.snapshot_dir) / f"unit-{board}-{slot}-{sid}.bin"
        path.write_bytes(b"x" * int(size))
        rec.v4_snapshot = {"filename": path.name, "session_id": sid, "bytes": int(size)}
        rec.v4_bytes = int(size)
    return b, rec


# ---------------------------------------------------------------------------
# (a) min_park_tokens
# ---------------------------------------------------------------------------


def test_min_park_tokens_default_e_validacao():
    assert cfgmod.schema.VirtSlotsCfg().min_park_tokens == 4096
    assert cfgmod.schema.VaultCfg().min_free_bytes == 2 * GIB
    with pytest.raises(ValueError, match="min_park_tokens"):
        cfgmod.from_dict({
            "models": ["local/pool"],
            "backends": [{"name": "b", "url": "http://127.0.0.1:1", "np": 1}],
            "settings": {"units": {"scheduler": {"virtual_slots": {"min_park_tokens": -1}}}},
        })
    with pytest.raises(ValueError, match="min_free_bytes"):
        cfgmod.from_dict({
            "models": ["local/pool"],
            "backends": [{"name": "b", "url": "http://127.0.0.1:1", "np": 1}],
            "settings": {"units": {"scheduler": {"vault": {"min_free_bytes": -1}}}},
        })


async def test_vitima_one_shot_nao_estaciona(tmp_path):
    sched, park, _clock, _cfg = _make(tmp_path, virt={"enabled": True})
    board, rec = _victim(sched, tokens=560)

    await sched._park_slot_for(board, 0, "hermes-novo")

    assert park.saves == 0                     # a engine NEM foi chamada
    assert not list(Path(tmp_path).glob("unit-*.bin"))
    assert sched.virt.stats.discarded_small == 1
    assert sched.virt.stats.parks == 0
    assert board.slot_sessions.get(0) is None  # slot liberado
    assert sched.virt.residency("vitima") == ABSENT
    assert sched.vault.get("vitima") is None
    metricas = sched.metrics.render([])
    assert "min_park_tokens" in metricas


async def test_vitima_one_shot_com_snapshot_antigo_libera_o_tmpfs(tmp_path):
    sched, park, _clock, _cfg = _make(tmp_path, virt={"enabled": True})
    board, rec = _victim(sched, tokens=560, size=2048)
    antigo = Path(tmp_path) / rec.v4_snapshot["filename"]
    assert antigo.exists()

    await sched._park_slot_for(board, 0, "hermes-novo")

    assert park.saves == 0
    assert not antigo.exists()                 # o snapshot antigo tambem sai
    assert sched.vault_bytes() == 0
    assert sched.vault_evictions.get("min_park_tokens") == 1


async def test_vitima_acima_do_piso_continua_estacionando(tmp_path):
    sched, park, _clock, _cfg = _make(tmp_path, virt={"enabled": True})
    board, rec = _victim(sched, tokens=8192)

    await sched._park_slot_for(board, 0, "outra")

    assert park.saves == 1
    assert sched.virt.stats.parks == 1
    assert sched.virt.stats.discarded_small == 0
    assert len(list(Path(tmp_path).glob("unit-*.bin"))) == 1


async def test_tokens_desconhecidos_nao_sao_descartados(tmp_path):
    """0 = desconhecido (nao prova que a sessao e' pequena): estaciona como antes."""
    sched, park, _clock, _cfg = _make(tmp_path, virt={"enabled": True})
    board, rec = _victim(sched, tokens=0)

    await sched._park_slot_for(board, 0, "outra")

    assert park.saves == 1
    assert sched.virt.stats.discarded_small == 0


async def test_min_park_tokens_zero_desliga_a_regra(tmp_path):
    sched, park, _clock, _cfg = _make(tmp_path, virt={"enabled": True,
                                                      "min_park_tokens": 0})
    board, rec = _victim(sched, tokens=560)

    await sched._park_slot_for(board, 0, "outra")

    assert park.saves == 1
    assert sched.virt.stats.discarded_small == 0


# ---------------------------------------------------------------------------
# (b) guarda de espaco livre antes do save/park
# ---------------------------------------------------------------------------


def _fake_usage(monkeypatch, sched, *, free_now, vault_at_start=None):
    """`disk_usage` sintetico: o livre cresce quando o cofre despeja."""
    base = int(vault_at_start if vault_at_start is not None else sched.vault_bytes())

    def fake(_directory):
        liberado = max(0, base - sched.vault_bytes())
        return _Usage(total=32 * GIB, used=32 * GIB - free_now, free=int(free_now) + liberado)

    monkeypatch.setattr(shutil, "disk_usage", fake)


async def test_sem_folga_no_tmpfs_nao_chama_a_engine(tmp_path, monkeypatch):
    sched, park, _clock, _cfg = _make(tmp_path, virt={"enabled": True})
    _fake_usage(monkeypatch, sched, free_now=64 * 1024 ** 2)      # 64 MiB, sem nada a liberar
    rec = sched.vault.ensure("s-sem-espaco", "27b", now=sched.clock())
    rec.tokens = 65_536
    rec.v4_bytes = 0

    with pytest.raises(Exception) as exc:
        await sched._park_session("rtx3090-27b", 0, "s-sem-espaco", "", reason="eviction")
    assert "no_space" in str(exc.value)
    assert park.saves == 0                    # nenhum POST para a engine
    assert sched.virt.stats.refused.get("no_space") == 1
    assert sched.virt.stats.park_failures == 1


async def test_sem_folga_despeja_lru_antes_de_recusar(tmp_path, monkeypatch):
    sched, park, _clock, _cfg = _make(tmp_path, virt={"enabled": True},
                                      vault={"min_free_bytes": 1024 ** 2})
    outro = sched.vault.ensure("s-antiga", "27b", now=sched.clock())
    velho = Path(tmp_path) / "unit-rtx3090-27b-1-antiga.bin"
    velho.write_bytes(b"v" * (1024 ** 2))     # 1 MiB, ociosa e despejavel
    outro.v4_snapshot = {"filename": velho.name, "session_id": "s-antiga"}
    outro.v4_bytes = 1024 ** 2
    outro.last_active_at = 0.0
    # 64 KiB livres, folga exigida de 1 MiB: o LRU de 1 MiB e' o que fecha a conta
    _fake_usage(monkeypatch, sched, free_now=64 * 1024)
    rec = sched.vault.ensure("s-nova", "27b", now=sched.clock())
    rec.tokens = 0

    await sched._park_session("rtx3090-27b", 0, "s-nova", "", reason="eviction")

    assert park.saves == 1                    # despejou o LRU e coube: save pode rodar
    assert not velho.exists()
    assert sched.vault_evictions.get("lru_admission") == 1


async def test_folga_suficiente_nao_mexe_em_nada(tmp_path, monkeypatch):
    sched, park, _clock, _cfg = _make(tmp_path, virt={"enabled": True})
    outro = sched.vault.ensure("s-antiga", "27b", now=sched.clock())
    velho = Path(tmp_path) / "unit-rtx3090-27b-1-antiga.bin"
    velho.write_bytes(b"v" * 4096)
    outro.v4_snapshot = {"filename": velho.name, "session_id": "s-antiga"}
    outro.v4_bytes = 4096
    _fake_usage(monkeypatch, sched, free_now=10 * GIB)

    await sched._park_session("rtx3090-27b", 0, "s-nova", "", reason="eviction")

    assert park.saves == 1
    assert velho.exists()


async def test_checkpoint_sem_folga_nao_chama_a_engine(tmp_path, monkeypatch):
    sched, park, clock, _cfg = _make(tmp_path, virt={"enabled": True})
    _fake_usage(monkeypatch, sched, free_now=32 * 1024 ** 2)
    board = sched.boards["rtx3090-27b"]
    board.mark_slot_used(0, "s-turno", 65_536)

    class _Lease:
        board = "rtx3090-27b"
        slot = 0
        session_id = "s-turno"
        product = "27b"

    await sched.complete_turn(_Lease(), 65_536)
    assert park.saves == 0
    assert sched.vault.get("s-turno").v4_snapshot is None


async def test_guarda_desligada_por_zero(tmp_path, monkeypatch):
    sched, park, _clock, _cfg = _make(tmp_path, virt={"enabled": True},
                                      vault={"min_free_bytes": 0})
    _fake_usage(monkeypatch, sched, free_now=1 * 1024 ** 2)
    rec = sched.vault.ensure("s-zero", "27b", now=sched.clock())
    rec.tokens = 0

    await sched._park_session("rtx3090-27b", 0, "s-zero", "", reason="eviction")
    assert park.saves == 1
