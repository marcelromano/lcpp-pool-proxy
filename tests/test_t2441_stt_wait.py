"""t2441 — espera curta pela GPU do STT antes de cair para o `ggml-small` da CPU.

O produto STT recusava na hora qualquer ocupação transitória da 3090 (`window` numa
janela `gpu-run` fina, `busy` com um turno do 27B em voo) e ia para a CPU: WER ~5x
pior e 20-40x mais lento (t2432 §"Notas de operação"). `settings.stt.on_demand.wait_s`
(default 10 s, 0 desliga) faz o pool esperar essa volta — e SÓ ela: recusa operacional
(`setup`, `disabled`, `stop_failed`, `backoff`) continua caindo na CPU na hora, porque
ali a GPU não volta sozinha.
"""
from __future__ import annotations

import asyncio
import time
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest
import yaml

from pool_proxy.config import from_dict
from pool_proxy.gpu_windows import GpuWindows
from pool_proxy.stt import SMALL, TURBO
from test_stt import form, mock_gpu, post, service  # noqa: F401 (fixtures reexportadas)


@pytest.fixture(autouse=True)
def only_t2441(service):
    """t2447: este arquivo mede o caminho SEM a perna da CPU em paralelo.

    O hedge é o default novo (`stt.on_demand.hedge: true`); os cenários da t2441
    (esperar e só então cair para o CPU) continuam existindo e têm de continuar
    testados com `hedge: false` — é o rollback documentado.
    """
    service[0].app.stt.profile.hedge = False


def table(stt, blocked=False, inflight=0, switching=None, remaining=None):
    """Scheduler/`gpu_windows` falsos do lado do STT (mesma forma do `mock_gpu`)."""
    win = NS(enabled=True, fine_active=False, refresh=AsyncMock(),
             blocked=lambda _units: blocked[0] if isinstance(blocked, list) else blocked)
    if remaining is not None:
        win.remaining_s = lambda units: remaining[0] if isinstance(remaining, list) else remaining
    return NS(setup='S-MIX', switching=switching,
              boards={'cpu': NS(inflight=inflight, draining=False, switching=False)},
              gpu_windows=win)


async def timed(p, data=None):
    t0 = time.monotonic()
    out = await post(p, data=data or form())
    return out, time.monotonic() - t0


async def test_short_window_waits_for_the_gpu_instead_of_the_cpu(service, monkeypatch):
    """A janela fecha dentro do orçamento: a resposta é da GPU, não do `small`."""
    p, cpu, gpu = service
    with monkeypatch.context() as m:
        stt, a, _ = mock_gpu(p, gpu, m)
        closed = []
        p.app.scheduler = s = table(stt, blocked=closed)
        closed.append(True)
        stt.profile.wait_s = 2.0
        # a janela some no primeiro poll (o `blocked` é consultado de novo a cada tentativa)
        calls = {'n': 0}

        def blocked(_units):
            calls['n'] += 1
            return calls['n'] <= 1

        s.gpu_windows.blocked = blocked
        try:
            (status, backend, _), elapsed = await timed(p)
            assert (status, backend) == (200, 'whisper-turbo')
            assert elapsed >= stt.WAIT_POLL_S - 0.05      # esperou de verdade
            assert elapsed < 2.0
            assert stt.counts['wait', 'gpu'] == 1
            assert not stt.counts['wait', 'cpu']
            assert not cpu.requests
        finally:
            await stt.close()


async def test_window_that_outlasts_the_budget_falls_back_after_waits(service, monkeypatch):
    """Janela longa: espera no máximo `wait_s` e então o fallback de sempre (nunca 503)."""
    p, cpu, gpu = service
    with monkeypatch.context() as m:
        stt, a, _ = mock_gpu(p, gpu, m)
        p.app.scheduler = table(stt, blocked=True)
        stt.profile.wait_s = 0.3
        try:
            (status, backend, _), elapsed = await timed(p)
            assert (status, backend) == (200, SMALL)
            assert 0.3 <= elapsed < 2.0
            assert stt.counts['fallback', 'window'] == 1
            assert stt.counts['wait', 'cpu'] == 1
            assert not gpu.requests and a.run.await_count == 0
        finally:
            await stt.close()


async def test_busy_companion_turn_waits_then_serves_on_gpu(service, monkeypatch):
    """`busy` é o turno do 27B em voo: segundos, não minutos — esperar sempre vale."""
    p, cpu, gpu = service
    with monkeypatch.context() as m:
        stt, a, s = mock_gpu(p, gpu, m)
        s.boards['cpu'].inflight = 1
        stt.profile.wait_s = 2.0

        async def free_the_27b():
            await asyncio.sleep(0.2)
            s.boards['cpu'].inflight = 0

        task = asyncio.create_task(free_the_27b())
        try:
            (status, backend, _), elapsed = await timed(p)
            assert (status, backend) == (200, 'whisper-turbo')
            assert 0.15 <= elapsed < 2.0
            assert stt.counts['wait', 'gpu'] == 1
            assert not cpu.requests
        finally:
            task.cancel()
            await stt.close()


@pytest.mark.parametrize('state', ['setup', 'disabled'])
async def test_operational_refusal_never_waits(service, monkeypatch, state):
    """`setup` (troca em curso) não volta em segundos: não gasta o orçamento."""
    p, cpu, gpu = service
    with monkeypatch.context() as m:
        stt, a, s = mock_gpu(p, gpu, m)
        stt.profile.wait_s = 5.0
        if state == 'setup':
            s.switching = 'S-INK'
        else:
            stt.actuator = None           # `_refusal` devolve 'disabled'
        try:
            (status, backend, _), elapsed = await timed(p)
            assert (status, backend) == (200, SMALL)
            assert elapsed < 0.25
            assert stt.counts['fallback', state] == 1
            assert not [k for k in stt.counts if k[0] == 'wait']
        finally:
            await stt.close()


async def test_wait_zero_keeps_the_pre_t2441_behaviour(service, monkeypatch):
    p, cpu, gpu = service
    with monkeypatch.context() as m:
        stt, a, _ = mock_gpu(p, gpu, m)
        p.app.scheduler = table(stt, blocked=True)
        stt.profile.wait_s = 0
        try:
            (status, backend, _), elapsed = await timed(p)
            assert (status, backend) == (200, SMALL)
            assert elapsed < 0.25
            assert not [k for k in stt.counts if k[0] == 'wait']
        finally:
            await stt.close()


async def test_wait_counters_show_up_in_metrics(service, monkeypatch):
    p, cpu, gpu = service
    with monkeypatch.context() as m:
        stt, a, _ = mock_gpu(p, gpu, m)
        p.app.scheduler = table(stt, blocked=True)
        stt.profile.wait_s = 0.05
        try:
            await post(p)
            assert ('wait' in {b for (b, _r) in stt.counts})
            out = stt.metrics()
            assert 'pool_stt_total{backend="wait",result="cpu"} 1' in out
            # o orçamento em vigor aparece no /metrics (verificação do deploy)
            assert 'pool_stt_wait_budget_s 0.05' in out
        finally:
            await stt.close()


async def test_window_eta_shortens_the_nap_but_never_the_budget(service, monkeypatch):
    """ETA menor que o poll: acorda no ETA. ETA maior que o orçamento: espera o orçamento."""
    p, cpu, gpu = service
    with monkeypatch.context() as m:
        stt, a, _ = mock_gpu(p, gpu, m)
        p.app.scheduler = table(stt, blocked=True, remaining=0.1)
        stt.profile.wait_s = 1.0
        try:
            # `blocked` continua True: cai na CPU, mas só depois do orçamento (a ETA
            # encurta a soneca, não decide desistir).
            (status, backend, _), elapsed = await timed(p)
            assert (status, backend) == (200, SMALL)
            assert 0.9 <= elapsed < 2.0
            assert stt.counts['wait', 'cpu'] == 1
        finally:
            await stt.close()


async def test_eta_is_a_ceiling_and_must_not_stretch_the_nap(service, monkeypatch):
    """`max_s=600` num ticket que fecha em 0,4 s: a espera reage no passo do poll.

    Regressão do erro medido no A/B (t2441 §2): usar a ETA como duração da soneca
    fazia o pedido dormir o orçamento inteiro (10 s) mesmo com a janela fechando em
    4 s — 13,0 s de latência onde 3,7 s bastavam.
    """
    p, cpu, gpu = service
    with monkeypatch.context() as m:
        stt, a, _ = mock_gpu(p, gpu, m)
        stt.profile.wait_s = 10.0
        names = {'n': 0}

        def blocked(_units):
            names['n'] += 1
            return names['n'] <= 1          # a janela some no primeiro retry

        p.app.scheduler = table(stt, blocked=True, remaining=598.0)
        p.app.scheduler.gpu_windows.blocked = blocked
        try:
            (status, backend, _), elapsed = await timed(p)
            assert (status, backend) == (200, 'whisper-turbo')
            # reage no passo do poll (1 s), não nos 10 s do orçamento nem nos 598 da ETA
            assert elapsed < 3.0, elapsed
            assert stt.counts['wait', 'gpu'] == 1
        finally:
            await stt.close()


# -- config ---------------------------------------------------------------

def test_default_and_the_live_config_carry_the_budget_per_reason():
    """t2471/D-01: base 3 s, `busy` 10 s — e o `wait_s: 0` continua desligando tudo."""
    path = Path(__file__).resolve().parents[1] / 'deploy/config-t2318-combined.yaml'
    cfg = from_dict(yaml.safe_load(path.read_text(encoding='utf-8')))
    profile = cfg.settings.stt.on_demand
    assert profile.enabled is True            # a instância viva roda STT na GPU
    assert profile.wait_s == 3.0              # t2471/D-01: `window` vale 3 s (era 10 s)
    assert profile.wait_busy_s == 10.0        # `busy` continua valendo um turno do 27B
    # 0 é o "desligado" explícito (comportamento da t2437) e continua válido
    from pool_proxy.config.schema import SttOnDemandCfg
    assert SttOnDemandCfg().wait_s == 3.0
    assert SttOnDemandCfg().wait_window_s is None and SttOnDemandCfg().wait_busy_s is None


@pytest.mark.parametrize('value', [-1, -0.5, 121, float('nan'), float('inf'), '10', None])
def test_validation_rejects_unusable_wait(value):
    path = Path(__file__).resolve().parents[1] / 'deploy/config-t2318-combined.yaml'
    doc = yaml.safe_load(path.read_text(encoding='utf-8'))
    doc['settings']['stt']['on_demand']['wait_s'] = value
    with pytest.raises(ValueError, match='wait_s'):
        from_dict(doc)


# -- ETA observada da janela (`GpuWindows.remaining_s`) --------------------

def ticket(state='running', max_s=600, age_s=0, kind='broad'):
    return {'id': 'native-ticket', 'state': state, 'max_s': max_s,
            'age_s': age_s, 'lane': 'fast', 'kind': kind}


def windows(queue):
    async def fetch(unit):
        rows = queue[unit]
        return None if rows is None else {'tickets': rows}

    sch = NS(cfg=NS(gpu_queue_sources={u: 'cuda' for u in queue},
                    gpu_window_poll_s=0.5, gpu_window_unknown_retry_s=60),
             clock=lambda: 0.0, boards={}, _build_board=lambda *a: None)
    w = GpuWindows(sch, fetch)
    return w, queue


async def test_remaining_s_scopes_to_the_units_and_the_fine_tickets():
    w, queue = windows({'u-3090': [ticket(max_s=600, age_s=570)], 'u-rx': [ticket(max_s=900)]})
    await w.refresh(force=True)
    assert w.remaining_s(('u-3090',)) == 30.0     # 600 - 570 do ticket em curso
    # ticket fino em OUTRO CT bloqueia pelo `fine_active`: tem de entrar na conta
    queue['u-rx'] = [ticket(max_s=900, kind='fine')]
    await w.refresh(force=True)
    assert w.remaining_s(('u-3090',)) == 30.0 + 900.0
    # sem ticket nenhum: não há estimativa (quem chama não espera)
    queue['u-3090'] = []
    queue['u-rx'] = []
    await w.refresh(force=True)
    assert w.remaining_s(('u-3090',)) is None


async def test_remaining_s_is_fail_closed_on_an_unreadable_queue():
    w, queue = windows({'u-3090': [ticket(max_s=600, age_s=590)]})
    queue['u-rx'] = None                          # fila ilegível => rows None
    await w.refresh(force=True)
    assert w.remaining_s(('u-3090',)) == 10.0     # a unidade pedida está legível
    assert w.remaining_s(('u-rx',)) is None       # pedir a ilegível não estima nada
    queue['u-backend-e'] = [{'id': 'x', 'state': 'running', 'max_s': 'nao-numero', 'age_s': 1}]
    w.rows['u-backend-e'] = queue['u-backend-e']
    assert w.remaining_s(('u-backend-e',)) is None
