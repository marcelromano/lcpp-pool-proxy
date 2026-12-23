"""t2480 — lote do pool 3 (F-217, F-218, F-219, F-220).

F-217: histograma `pool_stt_wait_seconds{reason,result}` — a duracao da espera pela GPU por
MOTIVO (`window`/`busy`) e por quem fechou a espera (`gpu`/`cpu`/`timeout`). Era a ressalva
declarada da t2471 (§1.1/§10) e a sugestao 1 dela: `wait/gpu` dizia que a espera comprou GPU,
nunca QUANTO se esperou — e e' a distribuicao que revisa o `wait_s`.

F-218: retry UNICO das etapas pendentes quando o watchdog do `App._start` estoura. O caso e'
"etapa lenta mas nao travada" (o `/slots`/handshake que demora mais que o prazo num boot com
engine subindo); as etapas ja' concluidas NAO repetem, e um travamento deterministico
termina no 2o estouro com `attempts: 2` no `/stats.startup`.

F-219: alerta `pool_stt_leg_warm_vram_low` — sidecar quente + VRAM livre do COMPANHEIRO
abaixo de `warm_min_free_mib` (3000 MiB = `WHISPER_MIN_FREE_MIB` da unit do rtx3090-host) por 3
amostras seguidas. So' observa: nada e' derrubado (quem derruba o sidecar em voo e' o
`min_free_inflight_mib`).

F-220: `assert_subset`/`assert_keys` no `tests/conftest.py` — o `/stats` e' contrato aditivo,
e os testes de bloco nao deviam precisar de edicao so' porque um lote acrescentou um campo.
"""
from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
import yaml

from bench.harness import make_rig
from conftest import ANY, assert_keys, assert_subset
from pool_proxy import app as appmod
from pool_proxy.config import from_dict
from pool_proxy.config.schema import SttOnDemandCfg
from pool_proxy.handoff import ColdHandoff
from pool_proxy.stt import SMALL, WaitHistogram
from test_stt import mock_gpu, post, service  # noqa: F401 (fixtures reexportadas)
from test_t2441_stt_wait import table, timed
from test_t2447_stt_hedge import table_until

LIVE = Path(__file__).resolve().parents[1] / 'deploy/config-t2318-combined.yaml'


def _doc():
    return yaml.safe_load(LIVE.read_text(encoding='utf-8'))


def _series(stt):
    """`{(reason, result): {...}}` do histograma, para assercao por serie."""
    return {(s['reason'], s['result']): s for s in stt.snapshot()['wait']['series']}


# -- F-217: histograma da espera -------------------------------------------

def test_histogram_buckets_are_cumulative_and_serialized_for_prometheus():
    """Contrato do texto do `/metrics`: `_bucket` cumulativo, `+Inf`, `_sum` e `_count`."""
    hist = WaitHistogram()
    hist.observe('window', 'gpu', 0.2)
    hist.observe('window', 'gpu', 2.5)
    hist.observe('window', 'timeout', 3.0)
    out = '\n'.join(hist.lines())
    assert '# TYPE pool_stt_wait_seconds histogram' in out
    # 0.2 cai no balde 0,25; 2,5 no de 3; 3,0 tambem no de 3 (o `le` e' inclusivo)
    assert 'pool_stt_wait_seconds_bucket{reason="window",result="gpu",le="0.25"} 1' in out
    assert 'pool_stt_wait_seconds_bucket{reason="window",result="gpu",le="2"} 1' in out
    assert 'pool_stt_wait_seconds_bucket{reason="window",result="gpu",le="3"} 2' in out
    assert 'pool_stt_wait_seconds_bucket{reason="window",result="gpu",le="+Inf"} 2' in out
    assert 'pool_stt_wait_seconds_sum{reason="window",result="gpu"} 2.700' in out
    assert 'pool_stt_wait_seconds_count{reason="window",result="gpu"} 2' in out
    assert 'pool_stt_wait_seconds_count{reason="window",result="timeout"} 1' in out
    # lixo nao vira serie (a observacao nunca pode derrubar a rota)
    hist.observe('window', 'gpu', 'x')
    assert hist.series[('window', 'gpu')]['count'] == 2
    assert WaitHistogram().lines() == []


async def test_wait_that_buys_the_gpu_is_one_gpu_sample_with_its_duration(service, monkeypatch):
    """Sem hedge: a janela fecha dentro do orcamento -> `reason=window,result=gpu`."""
    p, cpu, gpu = service
    with monkeypatch.context() as m:
        stt, _a, _s = mock_gpu(p, gpu, m)
        stt.profile.hedge = False
        monkeypatch.setattr(stt.profile, 'wait_s', 2.0)
        estado = {'n': 0}

        s = table_until(stt, 0.2)
        original = s.gpu_windows.blocked

        def blocked(units):
            estado['n'] += 1
            return original(units)

        s.gpu_windows.blocked = blocked
        p.app.scheduler = s
        try:
            (status, backend, _), elapsed = await timed(p)
            assert (status, backend) == (200, 'whisper-turbo')
            serie = _series(stt)
            assert set(serie) == {('window', 'gpu')}, serie
            amostra = serie[('window', 'gpu')]
            assert amostra['count'] == 1
            assert amostra['sum_s'] == pytest.approx(elapsed, abs=0.2)
            assert 0 < amostra['mean_s'] < 2.0
            assert not cpu.requests
        finally:
            await stt.close()


async def test_wait_that_exhausts_the_budget_is_a_timeout_sample(service, monkeypatch):
    """Sem hedge: janela que nao fecha -> `result=timeout` (o prazo do motivo acabou)."""
    p, _cpu, gpu = service
    with monkeypatch.context() as m:
        stt, _a, _s = mock_gpu(p, gpu, m)
        stt.profile.hedge = False
        monkeypatch.setattr(stt.profile, 'wait_s', 0.25)
        p.app.scheduler = table(stt, blocked=True)
        try:
            assert (await post(p))[:2] == (200, SMALL)
            serie = _series(stt)
            assert set(serie) == {('window', 'timeout')}, serie
            assert serie[('window', 'timeout')]['count'] == 1
            assert stt.counts['wait_timeout', 'window'] >= 1
            out = stt.metrics()
            assert 'pool_stt_wait_seconds_count{reason="window",result="timeout"} 1' in out
        finally:
            await stt.close()


async def test_hedge_winning_the_gpu_is_a_gpu_sample(service, monkeypatch):
    """Hedge: a GPU libera dentro do prazo -> `reason=window,result=gpu` (uma amostra)."""
    p, _cpu, gpu = service
    with monkeypatch.context() as m:
        stt, _a, _s = mock_gpu(p, gpu, m)
        monkeypatch.setattr(stt.profile, 'wait_s', 3.0)
        p.app.scheduler = table_until(stt, 0.2)
        try:
            assert (await post(p))[:2] == (200, 'whisper-turbo')
            serie = _series(stt)
            assert set(serie) == {('window', 'gpu')}, serie
            assert serie[('window', 'gpu')]['count'] == 1
            assert serie[('window', 'gpu')]['sum_s'] > 0.0
        finally:
            await stt.close()


async def test_hedge_that_exhausts_the_budget_is_a_timeout_sample(service, monkeypatch):
    """Hedge com a janela que nao fecha: a CPU entrega e a espera foi `timeout`."""
    p, _cpu, gpu = service
    with monkeypatch.context() as m:
        stt, _a, _s = mock_gpu(p, gpu, m)
        monkeypatch.setattr(stt.profile, 'wait_s', 0.25)
        p.app.scheduler = table(stt, blocked=True)
        try:
            assert (await post(p))[:2] == (200, SMALL)
            serie = _series(stt)
            assert set(serie) == {('window', 'timeout')}, serie
            assert serie[('window', 'timeout')]['count'] == 1
        finally:
            await stt.close()


async def test_busy_reason_is_its_own_series(service, monkeypatch):
    """A recusa `busy` (turno do 27B em voo) vira a serie `reason=busy`."""
    p, _cpu, gpu = service
    with monkeypatch.context() as m:
        stt, _a, s = mock_gpu(p, gpu, m)
        stt.profile.hedge = False
        monkeypatch.setattr(stt.profile, 'wait_s', 0.25)
        monkeypatch.setattr(stt.profile, 'wait_busy_s', 0.25)
        s.boards['cpu'].inflight = 1          # recusa `busy`
        try:
            assert (await post(p))[:2] == (200, SMALL)
            assert set(_series(stt)) == {('busy', 'timeout')}, _series(stt)
        finally:
            await stt.close()


async def test_no_budget_means_no_sample(service, monkeypatch):
    """`wait_s: 0` (t2437): o pedido nem passa pela espera, entao nao ha' amostra."""
    p, _cpu, gpu = service
    with monkeypatch.context() as m:
        stt, _a, _s = mock_gpu(p, gpu, m)
        stt.profile.hedge = False
        monkeypatch.setattr(stt.profile, 'wait_s', 0)
        p.app.scheduler = table(stt, blocked=True)
        try:
            assert (await post(p))[:2] == (200, SMALL)
            assert _series(stt) == {}
            assert 'pool_stt_wait_seconds' not in stt.metrics()
        finally:
            await stt.close()


async def test_stats_and_metrics_publish_the_wait_block(service, monkeypatch):
    """`/stats.stt.wait` (orcamento + series) e as linhas do `/metrics` na mesma leitura."""
    p, _cpu, gpu = service
    with monkeypatch.context() as m:
        stt, _a, _s = mock_gpu(p, gpu, m)
        stt.profile.hedge = False
        monkeypatch.setattr(stt.profile, 'wait_s', 0.25)
        p.app.scheduler = table(stt, blocked=True)
        try:
            await post(p)
            bloco = stt.snapshot()['wait']
            assert_subset(bloco, {'budget_s': 0.25, 'window_s': 0.25, 'busy_s': 0.25},
                          onde='stats.stt.wait')
            assert len(bloco['series']) == 1
            serie = bloco['series'][0]
            assert (serie['reason'], serie['result'], serie['count']) ==                 ('window', 'timeout', 1)
            assert serie['sum_s'] >= 0.2 and serie['mean_s'] == pytest.approx(serie['sum_s'])
            out = stt.metrics()
            assert '# TYPE pool_stt_wait_seconds histogram' in out
            assert 'pool_stt_wait_seconds_count{reason="window",result="timeout"} 1' in out
        finally:
            await stt.close()


# -- F-219: alerta de VRAM do companheiro com o sidecar quente -------------

def _companion(s, total=23.5, used=20.0):
    """A placa do companheiro no estado do pool (`vram_free_gib` = total - used)."""
    board = s.boards['cpu']
    board.vram_total_gib = total
    board.vram_used_gib = used
    return board


def _metrics_of(stt, needle):
    return [line for line in stt.metrics().splitlines() if needle in line]


async def test_warm_guard_alerts_after_three_flat_samples_of_the_companion(service, monkeypatch,
                                                                          caplog):
    """Sidecar quente + companheiro abaixo do piso por 3 amostras -> alerta no /metrics e /stats."""
    p, _cpu, gpu = service
    caplog.set_level('WARNING')
    with monkeypatch.context() as m:
        stt, _a, s = mock_gpu(p, gpu, m)
        monkeypatch.setattr(stt.profile, 'warm_min_free_mib', 4096)
        monkeypatch.setattr(stt.profile, 'idle_s', 60)     # o TTL nao derruba no meio do teste
        _companion(s, used=20.5)          # 3 GiB livres = 3072 MiB < 4096
        leg = stt.primary
        try:
            assert (await post(p))[:2] == (200, 'whisper-turbo')
            assert leg.warm and leg.warm_free_mib == pytest.approx(3072, abs=2)
            # `_touch` ja' amostrou uma vez; o alerta exige 3 amostras seguidas
            assert leg.warm_alert is False and leg.warm_low_samples == 1
            leg._sample_warm_guard()
            assert leg.warm_low_samples == 2 and leg.warm_alert is False
            leg._sample_warm_guard()
            assert leg.warm_low_samples == 3 and leg.warm_alert is True
            assert any('sidecar quente com o companheiro' in rec.message
                       for rec in caplog.records)
            linhas = _metrics_of(stt, 'pool_stt_leg_warm_vram_low{')
            assert linhas == [f'pool_stt_leg_warm_vram_low{{leg="{leg.name}",'
                             f'companion="cpu"}} 1'], linhas
            guarda = stt.snapshot()['warm_guard']
            assert guarda == [{'leg': leg.name, 'companion': 'cpu', 'min_free_mib': 4096,
                               'free_mib': pytest.approx(3072, abs=2), 'low_samples': 3,
                               'alert': True}]
            assert_subset(stt.snapshot(), {'warm_guard': ANY})
        finally:
            await stt.close()


async def test_warm_guard_clears_when_the_companion_gets_its_room_back(service, monkeypatch):
    """A folga volta: o alerta apaga e a amostra nao acende de novo com uma leitura so'."""
    p, _cpu, gpu = service
    with monkeypatch.context() as m:
        stt, _a, s = mock_gpu(p, gpu, m)
        monkeypatch.setattr(stt.profile, 'warm_min_free_mib', 4096)
        monkeypatch.setattr(stt.profile, 'idle_s', 60)
        board = _companion(s, used=21.0)      # 2,5 GiB = 2560 MiB
        leg = stt.primary
        try:
            assert (await post(p))[:2] == (200, 'whisper-turbo')
            for _ in range(2):
                leg._sample_warm_guard()
            assert leg.warm_alert is True
            board.vram_used_gib = 10.0        # 13,5 GiB livres: folga de sobra
            leg._sample_warm_guard()
            assert leg.warm_alert is False and leg.warm_low_samples == 0
            board.vram_used_gib = 21.0
            leg._sample_warm_guard()
            assert leg.warm_alert is False, 'uma amostra ruim nao reacende o alerta'
            assert leg.warm_low_samples == 1
            # sem leitura de VRAM (ponte muda) nao ha alarme nem latch
            board.vram_total_gib = 0.0
            leg._sample_warm_guard()
            assert leg.warm_free_mib is None and leg.warm_alert is False
            assert _metrics_of(stt, 'pool_stt_leg_warm_vram_low{') == []
        finally:
            await stt.close()


async def test_warm_guard_is_off_by_default_and_off_when_the_leg_is_cold(service, monkeypatch):
    """`warm_min_free_mib: 0` (default) nao publica nada; com sidecar frio tambem nao."""
    p, _cpu, gpu = service
    with monkeypatch.context() as m:
        stt, _a, s = mock_gpu(p, gpu, m)
        monkeypatch.setattr(stt.profile, 'idle_s', 60)
        _companion(s, used=22.0)
        leg = stt.primary
        try:
            assert SttOnDemandCfg().warm_min_free_mib == 0
            assert (await post(p))[:2] == (200, 'whisper-turbo')
            leg._sample_warm_guard()
            assert leg.warm_free_mib is None and leg.warm_alert is False
            assert _metrics_of(stt, 'pool_stt_leg_warm_') == []
            assert stt.snapshot()['warm_guard'] == []
            # guarda LIGADO, mas a perna esta' fria: nada a alertar
            monkeypatch.setattr(stt.profile, 'warm_min_free_mib', 4096)
            leg.warm = False
            leg._sample_warm_guard()
            assert leg.warm_free_mib is None and leg.warm_alert is False
        finally:
            await stt.close()


def test_warm_guard_config_validation_and_defaults():
    """O piso entra no schema (0 = off) e a validacao recusa o que nao e' inteiro de MiB."""
    assert SttOnDemandCfg().warm_min_free_mib == 0
    assert from_dict(_doc()).settings.stt.on_demand.warm_min_free_mib == 3000  # F-1146: piso da unit q5
    for valor in (-1, 65537, 1.5, '4096', True, None):
        doc = _doc()
        doc['settings']['stt']['on_demand']['warm_min_free_mib'] = valor
        with pytest.raises(ValueError, match='warm_min_free_mib'):
            from_dict(doc)


# -- F-218: retry unico das etapas pendentes do `_start` -------------------

def _hang_first_call(monkeypatch):
    """`ColdHandoff.reconcile_startup` pendura no 1o passo e passa no 2o (etapa lenta)."""
    nunca = asyncio.Event()
    chamadas = {'n': 0}

    async def uma_vez(self):
        chamadas['n'] += 1
        if chamadas['n'] == 1:
            await nunca.wait()

    monkeypatch.setattr(ColdHandoff, 'reconcile_startup', uma_vez)
    return chamadas


def _slow_once(monkeypatch, seconds=0.2):
    """Etapa LENTA (mas que termina, sem watchdog): conta as chamadas e libera sozinha."""
    chamadas = {'n': 0}
    original = ColdHandoff.reconcile_startup

    async def lenta(self):
        chamadas['n'] += 1
        await asyncio.sleep(seconds)
        return await original(self)

    monkeypatch.setattr(ColdHandoff, 'reconcile_startup', lenta)
    return chamadas


def _hang_always(monkeypatch):
    """A MESMA etapa pendura nas duas tentativas (travamento deterministico)."""
    nunca = asyncio.Event()
    chamadas = {'n': 0}

    async def sempre(self):
        chamadas['n'] += 1
        await nunca.wait()

    monkeypatch.setattr(ColdHandoff, 'reconcile_startup', sempre)
    return chamadas


async def test_slow_stage_is_retried_once_and_the_boot_completes(tmp_path, monkeypatch, caplog):
    """1o estouro em `sessions` -> retry unico pula o que ja' fez e o pool sobe pronto."""
    chamadas = _hang_first_call(monkeypatch)
    caplog.set_level('WARNING')
    restores = {'n': 0}
    original = appmod.App._restore_counters

    def contando(self):
        restores['n'] += 1
        return original(self)

    monkeypatch.setattr(appmod.App, '_restore_counters', contando)
    rig = await make_rig(tmp_path, [{"name": 'amd', "np": 1}],
                         settings={"start_timeout_s": 0.25})
    try:
        app = rig.app
        assert chamadas['n'] == 2, chamadas          # a etapa em voo recomecou uma vez
        assert app._started is True
        assert_subset(app.startup, {
            'attempts': 2, 'retried': True, 'retry_stage': 'sessions',
            'timed_out': False, 'cause': None, 'failure': None, 'stages_pending': [],
            'timeout_s': 0.25,
        }, onde='startup')
        # as etapas concluidas no 1o passo NAO repetiram: `counters` roda uma vez por boot
        assert restores['n'] == 1, restores
        # e a subida termina com TODAS as etapas, na ordem
        assert app.startup['stages_done'] == [n for n, _ in app._start_steps()]
        assert any('retry unico' in rec.message for rec in caplog.records)
        # o pool esta' realmente pronto: o pedido nao recebe 503 `starting`
        status, headers, _ = await rig.chat([{"role": "user", "content": "oi"}])
        assert status == 200 and headers.get('X-Pool-Reason') != 'starting'
        async with rig.http.get(rig.url + '/stats') as r:
            body = await r.json()
        assert_subset(body['startup'], {'attempts': 2, 'retried': True,
                                        'retry_stage': 'sessions', 'timed_out': False},
                      onde='stats.startup')
    finally:
        await rig.stop()


async def test_a_deterministic_hang_still_fails_closed_after_the_second_attempt(
        tmp_path, monkeypatch, caplog):
    """Trava de verdade: 2 tentativas, `_started` falso, 503 `starting` e a causa no /stats."""
    chamadas = _hang_always(monkeypatch)
    caplog.set_level('ERROR')
    rig = await make_rig(tmp_path, [{"name": 'amd', "np": 1}],
                         settings={"start_timeout_s": 0.15})
    try:
        app = rig.app
        assert chamadas['n'] == 2, chamadas
        assert app._started is False
        assert_subset(app.startup, {'attempts': 2, 'retried': True, 'retry_stage': 'sessions',
                                    'timed_out': True, 'cause': 'sessions',
                                    'failure': 'start_timeout'}, onde='startup')
        # o que NAO concluiu (`sessions`, que estava em voo, e tudo depois) fica pendente
        # t2503/F-298: `vault` (indice duravel do cofre) entrou ENTRE `session` e `tiers` e
        # conclui: e' o unico passo novo antes do que estava em voo.
        # F-424/t2523: `guard` e' a PRIMEIRA etapa (linha de boot do cofre) e tambem conclui.
        concluidas = ('guard', 'counters', 'session', 'vault', 'tiers')
        assert app.startup['stages_pending'] == [
            n for n, _ in app._start_steps() if n not in concluidas]
        assert app.startup['stages_done'] == list(concluidas)
        status, headers, _ = await rig.chat([{"role": "user", "content": "oi"}])
        assert status == 503 and headers.get('X-Pool-Reason') == 'starting'
        assert app._health_task is not None and not app._health_task.done()
        assert any('estourou o prazo total' in rec.message for rec in caplog.records)
    finally:
        await rig.stop()


async def test_watchdog_off_does_not_retry_and_keeps_the_old_single_attempt(
        tmp_path, monkeypatch):
    """`start_timeout_s: 0` (rollback): sem watchdog e sem retry, uma tentativa so'.

    A etapa e' LENTA mas termina (0,2 s): com watchdog ela estouraria o prazo; sem ele o
    boot segue e o `attempts` prova que nao houve retry. Nunca pendure a etapa aqui — sem
    watchdog nao existe quem a cancele.
    """
    chamadas = _slow_once(monkeypatch, 0.2)
    rig = await make_rig(tmp_path, [{"name": 'amd', "np": 1}],
                         settings={"start_timeout_s": 0})
    try:
        assert rig.app._started is True and chamadas['n'] == 1
        assert_subset(rig.app.startup, {'attempts': 1, 'retried': False,
                                        'retry_stage': None}, onde='startup')
    finally:
        await rig.stop()


def test_start_steps_declare_the_retryable_units():
    """A lista e' o contrato do retry: nomes estaveis, cada um com a sua funcao."""
    app = object.__new__(appmod.App)
    nomes = [n for n, _ in app._start_steps()]
    # F-424/t2523: `guard` e' a PRIMEIRA etapa (linha de boot do cofre no journal/
    # `/stats.startup`), e `ready` continua sendo a ultima.
    assert nomes[0] == 'guard' and nomes[1] == 'counters' and nomes[-1] == 'ready'
    for obrigatoria in ('sessions', 'scheduler.reconcile', 'testjobs.start'):
        assert obrigatoria in nomes
    # `modes.start`/`background.start`/`scheduler.start`/`swap35.start` sao SINCRONAS: e'
    # nelas que os `create_task` moram (uma etapa cancelada a meio nao duplica task)
    assert nomes.index('modes.sync') < nomes.index('modes.start')
    assert nomes.index('scheduler.reconcile') < nomes.index('scheduler.start')


# -- F-220: contrato aditivo do /stats nos testes --------------------------

def test_assert_subset_accepts_extra_keys_and_rejects_missing_or_divergent():
    bloco = {'a': 1, 'b': 'x', 'novo': True}
    assert_subset(bloco, {'a': 1, 'b': 'x'})          # campo novo nao reprova
    assert_subset(bloco, {'novo': ANY})                # ANY = so' a presenca
    with pytest.raises(AssertionError, match='faltam chaves'):
        assert_subset(bloco, {'nao_existe': 1})
    with pytest.raises(AssertionError, match='valores divergentes'):
        assert_subset(bloco, {'a': 2})
    with pytest.raises(AssertionError, match='esperava dict'):
        assert_subset(['a'], {'a': 1})


def test_assert_keys_is_the_leak_guard_and_names_what_is_extra():
    bloco = {'a': 1, 'b': 2}
    assert_keys(bloco, {'a', 'b'})
    assert_keys(bloco, {'a', 'b', 'c'})               # declarar a mais e' tolerado
    with pytest.raises(AssertionError, match='NAO declaradas'):
        assert_keys(bloco, {'a'})
