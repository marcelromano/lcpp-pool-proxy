"""t2509 #2 (sugestao #2 da t2501) — o piso de park pelos tokens REAIS do slot.

O passo 0 da t2503 fez a vitima one-shot (`0 < tokens < min_park_tokens`) ser descartada
sem save. O `tokens` que ele compara, porem, e' o **estimado** do pedido
(`est_prompt_tokens + max_tokens`, o mesmo numero que o cofre guarda no registro): para um
one-shot do Hermes (prompt ~560, geracao ~4, `max_tokens` 1024) o estimado passa do piso e
a sessao continua estacionando os 188,5 MiB de overhead fixo do 35B. O numero que importa
e' o KV **real** do slot, que o `/slots` ja' publica (`n_prompt_tokens`/`n_cached_tokens`
e, sem tarefa, `kv_capacity`).

Este teste fixa o que o #2 pede:

1. estimado acima do piso + real abaixo => **descarta** (e' o caso do Hermes);
2. estimado abaixo + real acima => **estaciona** (a estimativa nunca descarta sozinha);
3. `/slots` ilegivel/mudo, slot com tarefa em voo ou sem contador => cai no registro
   (comportamento anterior) — a regra nunca age por duvida;
4. `min_park_tokens: 0` nao faz nem a leitura do `/slots`;
5. o log diz a origem do numero (`task`/`kv_capacity`/`registro`) — calibrar o piso deixa
   de ser adivinhacao.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.dirname(__file__))

from test_r0_scheduler import FakeClock, FakeParkAndTransport, FakeProbe, make_scheduler_cfg, set_v4_facts  # noqa: E402
from test_t2155_vault import _healthy  # noqa: E402

from pool_proxy.obs.metrics import Metrics  # noqa: E402
from pool_proxy.scheduler import GlobalScheduler  # noqa: E402
from pool_proxy.virtual_slots import ABSENT  # noqa: E402


class _Slots(FakeParkAndTransport):
    """Transporte com `/slots` controlado; conta leituras e saves."""

    def __init__(self, clock, directory: Path, slots=None):
        super().__init__(clock)
        self.dir = Path(directory)
        self.slots = slots
        self.views = 0
        self.saves = 0

    async def save_v4(self, backend, slot, session_id, model=""):
        self.saves += 1
        fname = f"unit-{backend}-{slot}-{session_id}.bin"
        (self.dir / fname).write_bytes(b"s" * 4096)
        return ({"session_id": session_id, "filename": fname, "bytes": 4096,
                 "tokens": 560, "origin": backend, "slot": slot}, 4096, 0.01)


def _make(directory, *, slots=None, virt=None):
    clock = FakeClock()
    over = {"checkpoint_on_turn": True}
    if virt is not None:
        over["virtual_slots"] = virt
    cfg = make_scheduler_cfg(scheduler_over=over)
    park = _Slots(clock, Path(directory), slots=slots)
    set_v4_facts(park)

    async def slot_view(backend, model=""):
        park.views += 1
        return park.slots

    sched = GlobalScheduler(
        cfg.settings.units, {b.name: b for b in cfg.backends}, ops=park, transport=park,
        metrics=Metrics(), clock=clock.now, sleep=clock.sleep, host_probe=FakeProbe(),
        snapshot_dir=str(directory),
        low_session_max_bytes=cfg.settings.low_session_max_bytes,
        vault_index_dir=str(directory / "vault-index"),
    )
    _healthy(sched)
    sched.slot_view = slot_view
    return sched, park


def _victim(sched, sid="vitima", *, tokens=9000, slot=0, board="rtx3090-27b"):
    b = sched.boards[board]
    b.mark_slot_used(slot, sid, tokens)
    sched.virt.mark_resident(sid, b.backend, slot, tokens)
    rec = sched.vault.ensure(sid, "27b", now=sched.clock())
    rec.tokens = tokens
    rec.board = board
    rec.slot = slot
    return b, rec


async def test_estimado_acima_e_real_abaixo_descarta(tmp_path):
    """O caso do Hermes: `est_prompt+max_tokens` = 9000, KV real = 560."""
    sched, park = _make(tmp_path, slots=[{"id": 0, "n_prompt_tokens": 560}],
                        virt={"enabled": True})
    board, _rec = _victim(sched, tokens=9000)

    await sched._park_slot_for(board, 0, "hermes-novo")

    assert park.saves == 0                            # nada foi para o cofre
    assert park.views == 1                            # a leitura do /slots aconteceu
    assert sched.virt.stats.discarded_small == 1
    assert sched.virt.residency("vitima") == ABSENT
    assert not list(Path(tmp_path).glob("unit-*.bin"))


async def test_estimado_abaixo_e_real_acima_estaciona(tmp_path):
    """A estimativa nunca descarta sozinha: o KV real e' quem manda."""
    sched, park = _make(tmp_path, slots=[{"id": 0, "kv_capacity": {"known": True,
                                                                  "used_cells": 8192}}],
                        virt={"enabled": True})
    board, _rec = _victim(sched, tokens=560)

    await sched._park_slot_for(board, 0, "outra")

    assert park.saves == 1
    assert sched.virt.stats.parks == 1
    assert sched.virt.stats.discarded_small == 0


@pytest.mark.parametrize("slots", [
    None,                                                     # /slots ilegivel
    [],                                                       # sem leitura
    [{"id": 0, "is_processing": True, "n_prompt_tokens": 560}],  # tarefa em voo
    [{"id": 0}],                                              # sem contador nenhum
    [{"id": 1, "n_prompt_tokens": 560}],                      # o slot da vitima nao esta la
])
async def test_sem_leitura_confiavel_cai_no_registro(tmp_path, slots):
    sched, park = _make(tmp_path, slots=slots, virt={"enabled": True})
    board, _rec = _victim(sched, tokens=560)          # registro abaixo do piso

    await sched._park_slot_for(board, 0, "outra")

    assert park.saves == 0
    assert sched.virt.stats.discarded_small == 1      # mesma decisao de antes (registro)


async def test_slot_vazio_conhecido_nao_e_leitura_ilegivel(tmp_path):
    """t2520: `kv_capacity.used_cells == 0` e' dado, nao duvida — nao cai no registro.

    Antes (t2509) esse caso entrava no parametro "slot vazio" de
    `test_sem_leitura_confiavel_cai_no_registro`: a leitura era descartada, valia o
    `tokens` ESTIMADO do registro e o despejo tentava salvar um slot vazio ->
    `sem_tokens (kv_vazio)` -> `park_failed` -> 503 (journal de 01/12). Agora e' o
    caminho do `_discard_empty_victim`: slot liberado, zero save, sessao fria.
    """
    sched, park = _make(tmp_path, slots=[{"id": 0, "kv_capacity": {"known": True,
                                                                  "used_cells": 0}}],
                        virt={"enabled": True})
    board, _rec = _victim(sched, tokens=9000)         # o registro diz 9000, o engine 0

    await sched._park_slot_for(board, 0, "outra")

    assert park.saves == 0                            # nada a salvar: nao chama a engine
    assert sched.virt.stats.discarded_empty == 1
    assert sched.virt.stats.discarded_small == 0
    assert sched.virt.stats.refused == {}
    assert sched.virt.residency("vitima") == ABSENT
    assert board.slot_sessions.get(0) is None


async def test_registro_acima_do_piso_sem_leitura_estaciona(tmp_path):
    sched, park = _make(tmp_path, slots=None, virt={"enabled": True})
    board, _rec = _victim(sched, tokens=9000)

    await sched._park_slot_for(board, 0, "outra")

    assert park.saves == 1
    assert sched.virt.stats.discarded_small == 0


async def test_piso_desligado_nao_le_o_slots(tmp_path):
    sched, park = _make(tmp_path, slots=[{"id": 0, "n_prompt_tokens": 1}],
                        virt={"enabled": True, "min_park_tokens": 0})
    board, _rec = _victim(sched, tokens=560)

    await sched._park_slot_for(board, 0, "outra")

    assert park.saves == 1
    assert park.views == 0                            # nem a leitura acontece
    assert sched.virt.stats.discarded_small == 0


async def test_log_diz_a_origem_do_numero(tmp_path, caplog):
    sched, _park = _make(tmp_path, slots=[{"id": 0, "n_prompt_tokens": 560}],
                         virt={"enabled": True})
    board, _rec = _victim(sched, tokens=9000)
    with caplog.at_level("INFO", logger="pool_proxy.scheduler"):
        await sched._park_slot_for(board, 0, "outra")
    assert any("560 tokens (task)" in r.getMessage() for r in caplog.records),         [r.getMessage() for r in caplog.records]
