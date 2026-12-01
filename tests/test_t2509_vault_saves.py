"""t2509 #1 (sugestao #1 da t2501) — o `save_recusado` da engine no `/stats`, com serie.

O que aconteceu em 30/11 18:21: o `/kvslots` chegou a 32/32 GiB, o POST
`/slots/N?action=save` passou a ser recusado pela engine (ENOSPC) nos dois modelos e o
cliente viu 503. O pool **sabia** (`units: save de ... recusado: save_recusado (...)`) mas
so' no journal: o `/stats` mostrava `park_failed`/`failed`, sem o motivo, e o `grep` de 7
dias foi a unica leitura possivel.

O que este teste fixa:

1. `SlotStateStore._refuse_save` classifica a recusa (`engine` = `save_recusado`,
   `envelope`, `precheck`) e conta no MESMO contador que o `/stats` le';
2. save com sucesso conta `ok`;
3. `/stats.scheduler.vault.saves` tem forma **estavel** (todos os motivos, zeros
   inclusive) e reflete os contadores — o dono e' o `Metrics`, um lugar so';
4. a serie `pool_scheduler_vault_saves_total{result,reason}` e' publicada (e' o que um
   alerta lê: `increase(...{result="refused",reason="engine"}[10m]) > 0`);
5. o contador sobrevive ao restart (t2401: `counters_payload`/`restore_counters`);
6. a guarda do tmpfs (`no_space`, t2503) e o erro de transporte entram no mesmo lugar.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.dirname(__file__))

from test_r0_scheduler import FakeClock, FakeParkAndTransport, FakeProbe, make_scheduler_cfg  # noqa: E402
from test_t2155_vault import _healthy  # noqa: E402

from pool_proxy.obs.metrics import SAVE_REFUSED_REASONS, Metrics  # noqa: E402
from pool_proxy.scheduler import GlobalScheduler  # noqa: E402
from pool_proxy.units import SlotStateStore  # noqa: E402


class _Cold:
    """`ColdHandoff.req` falso: a engine aceita (`accept`) ou recusa com excecao."""

    def __init__(self, *, accept=True, exc=None):
        self.accept = accept
        self.exc = exc
        self.calls = 0

    async def req(self, _st, _method, _path, _body=None, publish=None, **_kw):
        self.calls += 1
        if self.exc is not None:
            raise self.exc
        if publish is not None:
            publish({"status": "completed"})
        return {"status": "completed", "n_written": 12}


def _app(tmp_path, *, accept=True, exc=None, metrics=None):
    st = SimpleNamespace(operation_blocked=False, dirty_fenced=False)
    return SimpleNamespace(
        pool=SimpleNamespace(states={"b": st}),
        cold_handoff=_Cold(accept=accept, exc=exc),
        metrics=metrics if metrics is not None else Metrics(),
        cfg=SimpleNamespace(settings=SimpleNamespace(handoff_target_dir=str(tmp_path))),
    )


def _sched(metrics, directory):
    clock = FakeClock()
    cfg = make_scheduler_cfg(scheduler_over={"vault": {}, "virtual_slots": {"enabled": True}})
    park = FakeParkAndTransport(clock)
    sched = GlobalScheduler(
        cfg.settings.units, {b.name: b for b in cfg.backends}, ops=park, transport=park,
        metrics=metrics, clock=clock.now, sleep=clock.sleep, host_probe=FakeProbe(),
        snapshot_dir=str(directory),
    )
    _healthy(sched)
    return sched


# ---------------------------------------------------------------------------
# 1. classificacao das recusas do store (o `save_recusado` do journal)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("why,reason", [
    ("save_recusado (HandoffError)", "engine"),
    ("envelope_sem_terminal_completed", "envelope"),
    ("sem_tokens (sem_contadores: slot restaurado sem tarefa e sem kv_capacity)", "precheck"),
    ("slot_com_tarefa_em_voo", "precheck"),
    ("backend_sob_fence/operacao_bloqueada", "precheck"),
])
def test_recusa_de_save_e_classificada(tmp_path, why, reason):
    metrics = Metrics()
    app = _app(tmp_path, metrics=metrics)
    SlotStateStore(app)._refuse_save("b", 0, why, "sessao-1")
    assert metrics.scheduler_vault_saves == {("refused", reason): 1}


async def test_save_com_sucesso_conta_ok(tmp_path, monkeypatch):
    metrics = Metrics()
    app = _app(tmp_path, metrics=metrics)
    store = SlotStateStore(app)

    async def _slots(_st, _model):
        return [{"id": 0, "n_prompt_tokens": 512}]

    monkeypatch.setattr(store, "_slots", _slots)
    out = await store.save("b", "m", slot=0, session_id="s1")
    assert out["tokens"] == 512
    assert metrics.scheduler_vault_saves == {("ok", "ok"): 1}
    # o nome do arquivo vem do dono unico (S18)
    from pool_proxy.kv import snapshot as snaps
    assert snaps.is_unit_name(out["filename"])


async def test_recusa_da_engine_nao_vira_excecao_e_conta(tmp_path):
    metrics = Metrics()
    app = _app(tmp_path, metrics=metrics, exc=RuntimeError("engine recusou (ENOSPC)"))
    store = SlotStateStore(app)

    async def _slots(_st, _model):
        return [{"id": 0, "n_prompt_tokens": 512}]

    store._slots = _slots
    assert await store.save("b", "m", slot=0, session_id="s1") is None
    assert metrics.scheduler_vault_saves[("refused", "engine")] == 1


# ---------------------------------------------------------------------------
# 2. `/stats` (forma estavel) e a serie do Prometheus
# ---------------------------------------------------------------------------


def test_stats_tem_forma_estavel_e_le_o_contador(tmp_path):
    metrics = Metrics()
    sched = _sched(metrics, tmp_path)
    # nada aconteceu ainda: todos os motivos aparecem zerados (contrato, nao chave dinamica)
    zerado = sched.snapshot()["vault"]["saves"]
    assert set(zerado) == {"ok", "refused", "refused_total"}
    assert set(zerado["refused"]) == set(SAVE_REFUSED_REASONS)
    assert zerado == {"ok": 0, "refused": {r: 0 for r in SAVE_REFUSED_REASONS},
                      "refused_total": 0}

    metrics.scheduler_vault_save("ok", "ok")
    metrics.scheduler_vault_save("refused", "engine")
    metrics.scheduler_vault_save("refused", "engine")
    metrics.scheduler_vault_save("refused", "no_space")
    bloco = sched.snapshot()["vault"]["saves"]
    assert bloco["ok"] == 1
    assert bloco["refused"]["engine"] == 2
    assert bloco["refused"]["no_space"] == 1
    assert bloco["refused"]["envelope"] == 0
    assert bloco["refused_total"] == 3


def test_metrica_publicada_para_alerta(tmp_path):
    metrics = Metrics()
    metrics.scheduler_vault_save("refused", "engine")
    texto = metrics.render([])
    linha = [l for l in texto.splitlines()
             if l.startswith("pool_scheduler_vault_saves_total")]
    assert any('result="refused"' in l and 'reason="engine"' in l and l.endswith(" 1")
               for l in linha), linha


def test_contador_sobrevive_ao_restart(tmp_path):
    metrics = Metrics()
    metrics.scheduler_vault_save("refused", "engine")
    metrics.scheduler_vault_save("ok", "ok")
    payload = metrics.counters_payload()
    novo = Metrics()
    assert novo.restore_counters(payload) >= 1
    assert novo.scheduler_vault_saves[("refused", "engine")] == 1
    assert novo.scheduler_vault_saves[("ok", "ok")] == 1


# ---------------------------------------------------------------------------
# 3. a guarda do tmpfs e o erro de transporte caem no mesmo contador
# ---------------------------------------------------------------------------

_Usage = __import__("collections").namedtuple("_Usage", "total used free")
GIB = 1024 ** 3


async def test_no_space_e_transporte_contam_no_mesmo_lugar(tmp_path, monkeypatch):
    import shutil
    import pool_proxy.scheduler.vaulttier as vaulttier

    metrics = Metrics()
    sched = _sched(metrics, tmp_path)
    monkeypatch.setattr(shutil, "disk_usage",
                        lambda _d: _Usage(32 * GIB, 32 * GIB - 64 * 1024 ** 2, 64 * 1024 ** 2))
    rec = sched.vault.ensure("s-sem-espaco", "27b", now=sched.clock())
    rec.tokens = 65_536
    with pytest.raises(Exception):
        await sched._park_session("rtx3090-27b", 0, "s-sem-espaco", "", reason="eviction")
    assert metrics.scheduler_vault_saves[("refused", "no_space")] == 1
    assert sched.snapshot()["vault"]["saves"]["refused"]["no_space"] == 1

    # erro de transporte (a engine nao respondeu): motivo proprio, nao "park_failed" mudo
    metrics2 = Metrics()
    clock = FakeClock()
    # folga desligada: este caso e' do TRANSPORTE (o do tmpfs esta' acima)
    cfg = make_scheduler_cfg(scheduler_over={"vault": {"min_free_bytes": 0},
                                            "virtual_slots": {"enabled": True}})

    class _Boom(FakeParkAndTransport):
        async def save_v4(self, backend, slot, session_id, model=""):
            raise RuntimeError("timeout")

    park = _Boom(clock)
    sched2 = GlobalScheduler(
        cfg.settings.units, {b.name: b for b in cfg.backends}, ops=park, transport=park,
        metrics=metrics2, clock=clock.now, sleep=clock.sleep, host_probe=FakeProbe(),
        snapshot_dir=str(tmp_path),
    )
    _healthy(sched2)
    sched2.vault.ensure("s-x", "27b", now=sched2.clock()).tokens = 1024
    with pytest.raises(Exception):
        await sched2._park_session("rtx3090-27b", 0, "s-x", "", reason="eviction")
    assert metrics2.scheduler_vault_saves[("refused", "transport")] == 1
