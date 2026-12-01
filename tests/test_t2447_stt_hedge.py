"""t2447 — hedge: CPU (`ggml-small`) em paralelo com a espera pela GPU do STT.

Na recusa transitória da 3090 (`window`/`busy`) o pool dispara JÁ a transcrição no CPU e,
em paralelo, espera a GPU até `stt.on_demand.wait_s`. Regra do dono: se a placa liberar
dentro do prazo, a resposta entregue é a DA GPU — mesmo que a CPU já tenha terminado
(o `small` erra ~5x mais: t2432, WER 0,1298 vs 0,0243). Se não liberar, o CPU é entregue
assim que termina: o prazo é teto da espera pela GPU, nunca um atraso artificial.

`stt.on_demand.hedge: false` volta ao comportamento da t2441 (esperar e só então o CPU) —
é o rollback testado em `test_t2441_stt_wait.py` (fixture `only_t2441`).

`hedge_gpu_eta_s` (default 0 = sem limite) é o teto opcional da ETA declarada pela fila
(`GpuWindows.remaining_s`): com o CPU já pronto e a janela declarando fechar longe, a
resposta sai pelo CPU na hora — o limite do caso "GPU libera perto do fim".
"""
from __future__ import annotations

import asyncio
import time
from pathlib import Path

import pytest
import yaml

from pool_proxy.config import from_dict
from pool_proxy.config.schema import SttOnDemandCfg
from conftest import assert_subset
from pool_proxy.stt import SMALL, TURBO
from test_stt import form, mock_gpu, post, service  # noqa: F401 (fixtures reexportadas)
from test_t2441_stt_wait import table, timed

LIVE = Path(__file__).resolve().parents[1] / 'deploy/config-t2318-combined.yaml'


async def later(delay, fn):
    """Roda `fn()` depois de `delay` s (libera a CPU, muda a ETA, ...)."""
    async def run():
        await asyncio.sleep(delay)
        fn()
    return asyncio.create_task(run())


def window_until(seconds):
    """`blocked` que fecha a janela depois de `seconds` s de parede."""
    until = time.monotonic() + seconds
    return lambda _units: time.monotonic() < until


def table_until(stt, seconds=None, remaining=None):
    """`table()` cujo `blocked` fecha depois de `seconds` s (None = janela que nao fecha)."""
    s = table(stt, blocked=True, remaining=remaining)
    if seconds is not None:
        s.gpu_windows.blocked = window_until(seconds)
    return s


# -- o caminho feliz: o CPU parte junto e a GPU ganha ---------------------

async def test_cpu_starts_while_the_gpu_is_blocked_and_the_gpu_still_wins(service, monkeypatch):
    """A janela fecha dentro do prazo: a resposta é da GPU e a perna da CPU é descartada."""
    p, cpu, gpu = service
    with monkeypatch.context() as m:
        stt, a, _ = mock_gpu(p, gpu, m)
        p.app.scheduler = table_until(stt, 0.3)
        stt.profile.wait_s = 3.0
        try:
            (status, backend, _), elapsed = await timed(p)
            assert (status, backend) == (200, 'whisper-turbo')
            # a CPU correu em paralelo de verdade (o pedido chegou ao `:8098`)
            assert len(cpu.requests) == 1
            assert gpu.requests and a.run.await_count >= 1
            assert stt.counts['hedge', 'gpu'] == 1
            assert not [k for k in stt.counts if k[0] in ('wait', 'fallback')]
            assert elapsed < 3.0
            last = stt.hedge_last
            assert last['backend'] == 'gpu' and last['reason'] is None
            assert last['cpu_s'] is not None and last['cpu_s'] < 1.0
        finally:
            await stt.close()


async def test_gpu_wins_even_when_the_cpu_finished_first(service, monkeypatch):
    """Regra do dono: CPU pronta NÃO ganha da GPU que libera dentro do prazo."""
    p, cpu, gpu = service
    with monkeypatch.context() as m:
        stt, a, _ = mock_gpu(p, gpu, m)
        p.app.scheduler = table_until(stt, 0.4)
        stt.profile.wait_s = 2.0
        cpu.hold = asyncio.Event()          # CPU "instantânea": termina antes da GPU
        cpu.hold.set()
        try:
            (status, backend, text), _ = await timed(p)
            assert (status, backend) == (200, 'whisper-turbo')
            assert 'gpu transcription' in text
            assert stt.counts['hedge', 'gpu'] == 1
            assert not stt.counts['hedge', 'cpu']
            # a CPU estava pronta quando a GPU ganhou (custo de CPU medido e registrado)
            assert stt.hedge_last['cpu_s'] is not None
        finally:
            await stt.close()


# -- a janela não fecha: o CPU é entregue assim que termina ---------------

async def test_window_outlasting_the_budget_does_not_add_the_cpu_time(service, monkeypatch):
    """Janela maior que o orçamento: o CPU já está pronto quando o prazo estoura.

    O ganho do hedge é não SOMAR o tempo do CPU ao orçamento (t2441: `wait_s` + CPU).
    Quem decide se seguramos até o prazo é a regra do dono (a GPU dentro do prazo ganha):
    a resposta da CPU é entregue no instante em que o prazo estoura, não depois.
    """
    p, cpu, gpu = service
    with monkeypatch.context() as m:
        stt, a, _ = mock_gpu(p, gpu, m)
        p.app.scheduler = table(stt, blocked=True)
        stt.profile.wait_s = 0.6
        cpu.hold = asyncio.Event()          # CPU leva ~0,4 s (metade do orçamento)
        task = await later(0.4, cpu.hold.set)
        try:
            (status, backend, _), elapsed = await timed(p)
            assert (status, backend) == (200, SMALL)
            assert 0.55 <= elapsed < 1.2, elapsed   # 0,6 s do prazo, não 0,6 + 0,4
            assert stt.counts['hedge', 'cpu'] == 1
            assert stt.counts['fallback', 'window'] == 1
            assert stt.counts['cpu', '200'] == 1
            assert stt.hedge_last['cpu_s'] >= 0.35
            assert not gpu.requests and a.run.await_count == 0
        finally:
            task.cancel()
            await stt.close()


async def test_cpu_that_outlasts_the_budget_is_delivered_when_it_finishes(service, monkeypatch):
    """CPU mais lenta que o orçamento: entrega quando ela termina (não há o que esperar)."""
    p, cpu, gpu = service
    with monkeypatch.context() as m:
        stt, a, _ = mock_gpu(p, gpu, m)
        p.app.scheduler = table(stt, blocked=True)
        stt.profile.wait_s = 0.2
        cpu.hold = asyncio.Event()
        task = await later(0.5, cpu.hold.set)
        try:
            (status, backend, _), elapsed = await timed(p)
            assert (status, backend) == (200, SMALL)
            assert 0.45 <= elapsed < 1.2, elapsed
            assert stt.counts['hedge', 'cpu'] == 1
            assert stt.hedge_last['backend'] == 'cpu'
            assert stt.hedge_last['reason'] == 'window'
            assert stt.hedge_last['cpu_s'] >= 0.45
            assert not gpu.requests
        finally:
            task.cancel()
            await stt.close()


# -- quem NÃO entra no hedge ----------------------------------------------

@pytest.mark.parametrize('state', ['setup', 'disabled'])
async def test_operational_refusal_goes_straight_to_the_cpu(service, monkeypatch, state):
    """Recusa operacional: CPU direto e sem perna dupla (a GPU não volta sozinha)."""
    p, cpu, gpu = service
    with monkeypatch.context() as m:
        stt, a, _ = mock_gpu(p, gpu, m)
        stt.profile.wait_s = 5.0
        if state == 'setup':
            p.app.scheduler.switching = 'S-INK'
        else:
            stt.actuator = None
        try:
            (status, backend, _), elapsed = await timed(p)
            assert (status, backend) == (200, SMALL)
            assert elapsed < 0.25
            assert stt.counts['fallback', state] == 1
            assert not [k for k in stt.counts if k[0] == 'hedge']
            assert stt.hedge_last is None
            assert len(cpu.requests) == 1
        finally:
            await stt.close()


async def test_cpu_already_busy_keeps_the_t2441_path(service, monkeypatch):
    """CPU ocupada (outra nota em voo): não dispara uma segunda — espera e devolve 429."""
    p, cpu, gpu = service
    with monkeypatch.context() as m:
        stt, a, _ = mock_gpu(p, gpu, m)
        p.app.scheduler = table(stt, blocked=True)
        stt.profile.wait_s = 0.3
        stt.cpu_busy = True               # outra requisição ocupando o `:8098`
        try:
            (status, backend, _), elapsed = await timed(p)
            assert (status, backend) == (429, None)
            assert elapsed >= 0.3             # pagou o orçamento da t2441
            assert not cpu.requests
            assert not [k for k in stt.counts if k[0] == 'hedge']
            assert stt.counts['wait', 'cpu'] == 1
        finally:
            stt.cpu_busy = False
            await stt.close()


async def test_hedge_false_is_the_t2441_behaviour(service, monkeypatch):
    """`hedge: false` = rollback: espera o orçamento e só então o CPU."""
    p, cpu, gpu = service
    with monkeypatch.context() as m:
        stt, a, _ = mock_gpu(p, gpu, m)
        p.app.scheduler = table(stt, blocked=True)
        stt.profile.wait_s = 0.4
        monkeypatch.setattr(stt.profile, 'hedge', False)
        try:
            (status, backend, _), elapsed = await timed(p)
            assert (status, backend) == (200, SMALL)
            assert elapsed >= 0.4
            assert stt.counts['wait', 'cpu'] == 1
            assert not [k for k in stt.counts if k[0] == 'hedge']
        finally:
            await stt.close()


async def test_wait_zero_makes_the_hedge_inert(service, monkeypatch):
    """Sem orçamento não há o que hedgear: `wait_s: 0` segue sendo a t2437."""
    p, cpu, gpu = service
    with monkeypatch.context() as m:
        stt, a, _ = mock_gpu(p, gpu, m)
        p.app.scheduler = table(stt, blocked=True)
        stt.profile.wait_s = 0
        try:
            (status, backend, _), elapsed = await timed(p)
            assert (status, backend) == (200, SMALL)
            assert elapsed < 0.25
            assert not [k for k in stt.counts if k[0] == 'hedge']
            assert len(cpu.requests) == 1
        finally:
            await stt.close()


async def test_cpu_leg_failure_answers_503_without_a_second_cpu_try(service, monkeypatch):
    """A perna da CPU falhou (`upstream`): 503, sem repetir o mesmo request no CPU."""
    p, cpu, gpu = service
    cpu.status = 503
    with monkeypatch.context() as m:
        stt, a, _ = mock_gpu(p, gpu, m)
        p.app.scheduler = table(stt, blocked=True)
        stt.profile.wait_s = 0.3
        try:
            (status, backend, _), elapsed = await timed(p)
            assert (status, backend) == (503, None)
            assert elapsed < 1.0
            assert len(cpu.requests) == 1          # uma tentativa, não duas
            assert stt.counts['cpu', 'upstream'] == 1
            assert stt.counts['fallback', 'window'] == 1
            assert not stt.counts['hedge', 'cpu']
        finally:
            await stt.close()


# -- limite opcional pela ETA da janela (`hedge_gpu_eta_s`) ----------------

async def test_eta_limit_skips_the_hedge_when_the_window_declares_far(service, monkeypatch):
    """Janela de 600 s (ETA 598 s) com teto de 3 s: CPU direto, sem tocar na GPU."""
    p, cpu, gpu = service
    with monkeypatch.context() as m:
        stt, a, _ = mock_gpu(p, gpu, m)
        p.app.scheduler = table(stt, blocked=True, remaining=598.0)
        stt.profile.wait_s = 5.0
        monkeypatch.setattr(stt.profile, 'hedge_gpu_eta_s', 3.0)
        try:
            (status, backend, _), elapsed = await timed(p)
            assert (status, backend) == (200, SMALL)
            assert elapsed < 0.5
            assert stt.counts['hedge', 'eta_skip'] == 1
            assert not stt.counts['hedge', 'cpu']
            assert not gpu.requests and a.run.await_count == 0
        finally:
            await stt.close()


async def test_eta_limit_keeps_the_hedge_when_the_window_fits(service, monkeypatch):
    """Janela que declara fechar em 1,5 s e teto de 3 s: o hedge vale (GPU ganha)."""
    p, cpu, gpu = service
    with monkeypatch.context() as m:
        stt, a, _ = mock_gpu(p, gpu, m)
        p.app.scheduler = table_until(stt, 0.3, remaining=1.5)
        stt.profile.wait_s = 3.0
        monkeypatch.setattr(stt.profile, 'hedge_gpu_eta_s', 3.0)
        try:
            (status, backend, _), _ = await timed(p)
            assert (status, backend) == (200, 'whisper-turbo')
            assert stt.counts['hedge', 'gpu'] == 1
            assert not stt.counts['hedge', 'eta_skip']
        finally:
            await stt.close()


async def test_eta_limit_delivers_the_cpu_as_soon_as_it_is_ready(service, monkeypatch):
    """O caso "GPU libera perto do fim": CPU pronta e a janela declarando longe → CPU já."""
    p, cpu, gpu = service
    with monkeypatch.context() as m:
        stt, a, _ = mock_gpu(p, gpu, m)
        eta = [1.0]                       # cabe no teto na entrada...
        p.app.scheduler = table(stt, blocked=True, remaining=eta)
        stt.profile.wait_s = 5.0
        monkeypatch.setattr(stt.profile, 'hedge_gpu_eta_s', 2.0)
        cpu.hold = asyncio.Event()
        task = await later(0.3, lambda: (eta.__setitem__(0, 600.0), cpu.hold.set()))
        try:
            (status, backend, _), elapsed = await timed(p)
            assert (status, backend) == (200, SMALL)
            assert 0.25 <= elapsed < 1.5, elapsed     # não esperou os 5 s
            assert stt.counts['hedge', 'cpu'] == 1
            assert stt.hedge_last['backend'] == 'cpu'
        finally:
            task.cancel()
            await stt.close()


# -- observabilidade ------------------------------------------------------

async def test_hedge_counters_and_gauge_show_up_in_metrics(service, monkeypatch):
    p, cpu, gpu = service
    with monkeypatch.context() as m:
        stt, a, _ = mock_gpu(p, gpu, m)
        p.app.scheduler = table(stt, blocked=True)
        stt.profile.wait_s = 2.0
        try:
            await post(p)
            out = stt.metrics()
            assert 'pool_stt_total{backend="hedge",result="cpu"} 1' in out
            assert 'pool_stt_hedge_enabled 1' in out
            assert 'pool_stt_hedge_eta_limit_s 0.0' in out
            assert 'pool_stt_wait_budget_s 2.0' in out
        finally:
            await stt.close()


async def test_stats_stt_hedge_block_reports_the_last_outcome(service, monkeypatch):
    p, cpu, gpu = service
    with monkeypatch.context() as m:
        stt, a, _ = mock_gpu(p, gpu, m)
        p.app.scheduler = table(stt, blocked=True)
        stt.profile.wait_s = 2.0
        monkeypatch.setattr(stt.profile, 'hedge_gpu_eta_s', 4.0)
        try:
            await post(p)
            bloco = stt.snapshot()['hedge']
            # t2480/F-220: contrato aditivo — o lote novo que acrescentar chave nao reprova
            assert_subset(bloco, {
                'enabled': True, 'eta_limit_s': 4.0, 'last': stt.hedge_last,
                # t2460/F-163: custo acumulado e hedges da ultima hora
                # t2471/F-198: total acumulado (sobrevive ao restart)
                'discarded_cpu_s': 0.0, 'hedges_1h': 1, 'hedges_total': 1,
            }, onde='stats.stt.hedge')
            assert bloco['last']['backend'] == 'cpu'
            assert bloco['last']['reason'] == 'window'
            assert bloco['last']['cpu_s'] is not None
            assert set(bloco['last']) == {'backend', 'reason', 'cpu_s', 'waited_s'}
            assert stt.snapshot()['counters']['hedge'] == {'cpu': 1}
        finally:
            await stt.close()


# -- config ---------------------------------------------------------------

def test_hedge_defaults_and_the_live_config_gets_them():
    assert SttOnDemandCfg().hedge is True            # t2447: default LIGADO
    assert SttOnDemandCfg().hedge_gpu_eta_s == 0.0    # sem limite por default
    cfg = from_dict(yaml.safe_load(LIVE.read_text(encoding='utf-8')))
    profile = cfg.settings.stt.on_demand
    assert profile.enabled is True and profile.hedge is True
    # t2471/D-01: base 3 s com `busy` preservando os 10 s da t2441
    assert profile.wait_s == 3.0 and profile.wait_busy_s == 10.0
    assert profile.hedge_gpu_eta_s == 0.0


def _live_doc():
    return yaml.safe_load(LIVE.read_text(encoding='utf-8'))


@pytest.mark.parametrize('value', ['sim', 1, 0, None, []])
def test_validation_rejects_a_non_boolean_hedge(value):
    doc = _live_doc()
    doc['settings']['stt']['on_demand']['hedge'] = value
    with pytest.raises(ValueError, match='hedge'):
        from_dict(doc)


@pytest.mark.parametrize('value', [-1, -0.5, 121, float('nan'), float('inf'), '3', None])
def test_validation_rejects_an_unusable_eta_limit(value):
    doc = _live_doc()
    doc['settings']['stt']['on_demand']['hedge_gpu_eta_s'] = value
    with pytest.raises(ValueError, match='hedge_gpu_eta_s'):
        from_dict(doc)


def test_hedge_can_be_disabled_in_config():
    doc = _live_doc()
    doc['settings']['stt']['on_demand']['hedge'] = False
    assert from_dict(doc).settings.stt.on_demand.hedge is False
    doc['settings']['stt']['on_demand']['hedge_gpu_eta_s'] = 3
    assert from_dict(doc).settings.stt.on_demand.hedge_gpu_eta_s == 3.0
