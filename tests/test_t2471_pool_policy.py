"""t2471 — lote do pool (F-184/D-01+D-02, F-197, F-198, F-199).

F-184/D-01 (fecha F-146): o orçamento de espera pela GPU do STT passou a ser **por motivo**
— `wait_window_s` (janela `gpu-run`/fila: 3 s) x `wait_busy_s` (turno do 27B: 10 s) — com o
`wait_s` base em 3 s. A decisão sai dos dados vivos do `:8100` (`/stats.stt` + `/metrics`):
no dia 29/11 foram 2 transcrições reais servidas pela GPU, 1 espera que **terminou dentro do
orçamento** e **zero** fallbacks de CPU (`pool_stt_total`), e a recusa vigente era `window`
— o motivo cujo prazo é atraso puro (piso CPU medido de 6,3 s na t2447).

F-184/D-02: `idle_policy: window` mantém o sidecar quente até a janela pedir a unidade (é a
janela que precisa da VRAM, não a ociosidade), com `idle_max_s` de teto absoluto.

F-197: a retentativa da reconciliação no laço de saúde faz **uma** chamada para todas as
placas pendentes (`reconcile_virtual_sessions(backends=[...])`, `gather` interno) em vez de N
chamadas em série (cada `/slots` mudo custava `reconcile_timeout_s` por placa, por ciclo).

F-198: `discarded_cpu_s`/`hedges_total` entram no retrato de counters da t2401 (sobrevivem
ao restart do processo).

F-199: `asyncio.timeout` no `App._start` inteiro, com a etapa em voo no log e no
`/stats.startup` (sem `_started`: fail-closed, 503 `starting`).
"""
from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
import yaml

from bench.harness import make_rig
from pool_proxy.obs import counters as countersmod
from pool_proxy.config import from_dict
from pool_proxy.config.schema import SttOnDemandCfg
from pool_proxy.scheduler import GlobalScheduler
from pool_proxy.stt import SMALL
from test_stt import form, mock_gpu, post, service  # noqa: F401 (fixtures reexportadas)
from test_t2441_stt_wait import table, timed
from conftest import assert_subset
from test_t2447_stt_hedge import table_until

LIVE = Path(__file__).resolve().parents[1] / 'deploy/config-t2318-combined.yaml'


def _doc():
    return yaml.safe_load(LIVE.read_text(encoding='utf-8'))


# -- F-184/D-01: orçamento por motivo --------------------------------------

def test_live_config_declares_the_budget_per_reason():
    """O que está no repo (a config do `:8100`) e o que o schema faz com `None`."""
    profile = from_dict(_doc()).settings.stt.on_demand
    assert profile.wait_s == 3.0            # janela: 3 s (era 10 s)
    assert profile.wait_busy_s == 10.0      # busy: o turno do 27B continua valendo 10 s
    assert profile.wait_window_s is None    # herda o `wait_s`
    assert SttOnDemandCfg().wait_s == 3.0


async def test_budget_is_per_reason_and_zero_disables_only_that_reason(service, monkeypatch):
    """`window` 3 s x `busy` 10 s; `wait_busy_s: 0` cai na hora sem mexer em `window`."""
    p, _cpu, gpu = service
    with monkeypatch.context() as m:
        stt, _a, _s = mock_gpu(p, gpu, m)
        monkeypatch.setattr(stt.profile, 'wait_s', 3.0)
        monkeypatch.setattr(stt.profile, 'wait_busy_s', 10.0)
        assert stt.budget_for('window') == 3.0
        assert stt.budget_for('busy') == 10.0
        assert stt.budget_for(None) == 3.0
        monkeypatch.setattr(stt.profile, 'wait_busy_s', 0)
        assert stt.budget_for('busy') == 0.0
        assert stt.budget_for('window') == 3.0
        # `wait_s: 0` desliga TUDO (t2437) — nem um `wait_busy_s: 10` ressuscita a espera
        monkeypatch.setattr(stt.profile, 'wait_s', 0)
        monkeypatch.setattr(stt.profile, 'wait_busy_s', 10.0)
        assert stt.budget_for('busy') == 0.0 and stt.budget_for('window') == 0.0


async def test_busy_with_zero_budget_goes_straight_to_the_cpu(service, monkeypatch):
    """`wait_busy_s: 0`: recusa `busy` responde pelo `small` sem esperar (t2437 nesse motivo)."""
    p, _cpu, gpu = service
    with monkeypatch.context() as m:
        stt, a, s = mock_gpu(p, gpu, m)
        stt.profile.hedge = False
        monkeypatch.setattr(stt.profile, 'wait_s', 3.0)
        monkeypatch.setattr(stt.profile, 'wait_busy_s', 0)
        s.boards['cpu'].inflight = 1          # recusa `busy`
        try:
            (status, backend, _), elapsed = await timed(p)
            assert (status, backend) == (200, SMALL)
            assert elapsed < 1.0, elapsed
            a.run.assert_not_awaited()
            assert stt.counts['refusal', 'busy'] == 1
            assert stt.counts['wait_timeout', 'busy'] == 0
        finally:
            await stt.close()


async def test_window_with_a_budget_waits_and_counts_the_refusal(service, monkeypatch):
    """Recusa `window` dentro do orçamento: a resposta é da GPU e a recusa fica contada."""
    p, _cpu, gpu = service
    with monkeypatch.context() as m:
        stt, a, _s = mock_gpu(p, gpu, m)
        stt.profile.hedge = False
        monkeypatch.setattr(stt.profile, 'wait_s', 2.0)
        p.app.scheduler = table_until(stt, 0.2)
        try:
            (status, backend, _), elapsed = await timed(p)
            assert (status, backend) == (200, 'whisper-turbo')
            assert elapsed < 2.0
            assert stt.counts['refusal', 'window'] == 1
            assert stt.counts['wait', 'gpu'] == 1
            assert a.run.await_count >= 1
        finally:
            await stt.close()


async def test_wait_timeout_names_the_reason_that_exhausted_the_budget(service, monkeypatch):
    """O motivo que esgotou o prazo vai para o `/metrics` (é o dado da F-146)."""
    p, _cpu, gpu = service
    with monkeypatch.context() as m:
        stt, _a, _s = mock_gpu(p, gpu, m)
        stt.profile.hedge = False
        monkeypatch.setattr(stt.profile, 'wait_s', 0.25)
        p.app.scheduler = table(stt, blocked=True)
        try:
            (status, backend, _), _elapsed = await timed(p)
            assert (status, backend) == (200, SMALL)
            assert stt.counts['wait_timeout', 'window'] >= 1
            out = stt.metrics()
            assert 'pool_stt_wait_budget_s 0.25' in out
            assert 'pool_stt_wait_budget_window_s 0.25' in out
            assert 'pool_stt_wait_budget_busy_s 0.25' in out
            assert 'pool_stt_total{backend="wait_timeout",result="window"}' in out
            assert 'pool_stt_total{backend="refusal",result="window"}' in out
        finally:
            await stt.close()


def test_validation_rejects_unusable_per_reason_budgets():
    for chave in ('wait_window_s', 'wait_busy_s'):
        for value in (-1, 121, float('nan'), '3', []):
            doc = _doc()
            doc['settings']['stt']['on_demand'][chave] = value
            with pytest.raises(ValueError, match=chave):
                from_dict(doc)


# -- F-184/D-02: sidecar quente por política -------------------------------

def test_idle_policy_defaults_to_the_t2441_behaviour():
    cfg = SttOnDemandCfg()
    assert cfg.idle_policy == 'idle' and cfg.idle_max_s == 1800.0
    assert from_dict(_doc()).settings.stt.on_demand.idle_policy == 'window'


@pytest.mark.parametrize('value', ['sempre', '', 1, None])
def test_validation_rejects_an_unknown_idle_policy(value):
    doc = _doc()
    doc['settings']['stt']['on_demand']['idle_policy'] = value
    with pytest.raises(ValueError, match='idle_policy'):
        from_dict(doc)


@pytest.mark.parametrize('value', [0, -1, float('nan'), '60'])
def test_validation_rejects_an_unusable_idle_cap(value):
    doc = _doc()
    doc['settings']['stt']['on_demand']['idle_max_s'] = value
    with pytest.raises(ValueError, match='idle_max_s'):
        from_dict(doc)


async def test_window_policy_keeps_the_sidecar_warm_until_the_window(service, monkeypatch):
    """`idle_policy: window`: ociosidade não derruba o sidecar; a janela derruba."""
    p, cpu, gpu = service
    with monkeypatch.context() as m:
        stt, a, s = mock_gpu(p, gpu, m)
        monkeypatch.setattr(stt.profile, 'idle_policy', 'window')
        monkeypatch.setattr(stt.profile, 'idle_s', 0.02)   # "passou da ociosidade"
        monkeypatch.setattr(stt, 'IDLE_POLL_S', 0.02)
        try:
            assert (await post(p))[:2] == (200, 'whisper-turbo')
            assert stt.warm
            # 10 x a ociosidade SEM janela: continua quente (nada de cold start na 2a nota)
            await asyncio.sleep(0.2)
            assert stt.warm
            assert [c.args for c in a.run.await_args_list] == [('start', 'stt/whisper-turbo')]
            # a janela pede a unidade: o sidecar solta a VRAM no próximo passo
            s.gpu_windows.blocked = lambda _units: True
            for _ in range(100):
                if not stt.warm:
                    break
                await asyncio.sleep(0.02)
            assert not stt.warm
            assert a.run.await_args_list[-1].args == ('stop', 'stt/whisper-turbo')
            assert not cpu.requests
        finally:
            await stt.close()


async def test_window_policy_still_has_an_absolute_cap(service, monkeypatch):
    """Sem janela nenhuma, `idle_max_s` solta a placa (teto de segurança da VRAM)."""
    p, _cpu, gpu = service
    with monkeypatch.context() as m:
        stt, a, _s = mock_gpu(p, gpu, m)
        monkeypatch.setattr(stt.profile, 'idle_policy', 'window')
        monkeypatch.setattr(stt.profile, 'idle_s', 0.02)
        monkeypatch.setattr(stt.profile, 'idle_max_s', 0.05)
        monkeypatch.setattr(stt, 'IDLE_POLL_S', 0.02)
        try:
            assert (await post(p))[:2] == (200, 'whisper-turbo')
            for _ in range(100):
                if not stt.warm:
                    break
                await asyncio.sleep(0.02)
            assert not stt.warm
            assert a.run.await_args_list[-1].args == ('stop', 'stt/whisper-turbo')
        finally:
            await stt.close()


# -- F-198: discarded_cpu_s/hedges_total no retrato de counters ------------

async def test_hedge_totals_go_into_the_counters_snapshot(service, monkeypatch, tmp_path):
    """`discarded_cpu_s`/`hedges_total` no payload da t2401 e de volta no restore."""
    p, _cpu, gpu = service
    with monkeypatch.context() as m:
        stt, _a, _s = mock_gpu(p, gpu, m)
        monkeypatch.setattr(stt.profile, 'wait_s', 0.2)
        p.app.scheduler = table(stt, blocked=True)   # a janela não fecha: a CPU vence
        try:
            assert (await post(p))[:2] == (200, SMALL)
            assert stt.hedges_total == 1
            # o custo acumulado vem do `_hedge_account` (coberto na t2447/t2460); aqui o que
            # importa é o RETRATO levar os dois números
            stt.discarded_cpu_s = 1.25
            bloco = stt.counters_payload()
            # t2480/F-220: o retrato e' aditivo (o lote novo pode acrescentar chaves)
            assert_subset(bloco, {'discarded_cpu_s': 1.25, 'hedges_total': 1},
                          onde='counters_payload.stt')
            # o retrato do App carrega o bloco...
            fake = p.app.scheduler
            p.app.scheduler = None        # este teste não sobe `virtual_slots`
            try:
                payload = p.app._collect_counters()
            finally:
                p.app.scheduler = fake
            assert payload['stt'] == bloco
            # ...e o arquivo também (o leitor do próximo boot lê os dois números)
            store = countersmod.CounterStore(path=str(tmp_path / 'counters.json'))
            assert store.save(payload)
            assert store.load()['stt']['hedges_total'] == 1
            # restore soma (o restart conta de onde parou) e é tolerante a lixo
            assert stt.restore_counters(store.load()['stt']) == 2
            assert stt.hedges_total == 2
            assert stt.discarded_cpu_s == pytest.approx(2.5)
            assert stt.restore_counters({'discarded_cpu_s': 'x', 'hedges_total': None}) == 0
            assert stt.restore_counters(None) == 0
            out = stt.metrics()
            assert 'pool_stt_hedges_total 2' in out
            assert stt.snapshot()['hedge']['hedges_total'] == 2
        finally:
            await stt.close()


# -- F-197: retentativa da reconciliação em paralelo no laço de saúde ------

UNITS_SETTINGS = {
    "units": {
        "enabled": True, "default_mode": "S-MIX",
        "units": {"backend-ch": {"arch": "hip", "vram_gib": 19.2},
                  "u-rx-35b": {"arch": "hip", "vram_gib": 19.2}},
        "products": {"35b": {"ctx_min": 262144, "prefer": ["backend-ch"]}},
        "modes": {"S-MIX": {"placements": [
            {"product": "35b", "backend": "amd", "units": ["backend-ch"],
             "model": "pool", "ctx": 262144},
            {"product": "35b", "backend": "rx", "units": ["u-rx-35b"],
             "model": "pool", "ctx": 262144}]}},
        "scheduler": {
            "enabled": True, "rx_thermal_gate": False,
            "virtual_slots": {"enabled": True, "host_cap_bytes": 0,
                              "restore_mbps": 950.0, "save_mbps": 1030.0,
                              "profile": "amd_pair",
                              "backends": ["amd", "rx"], "products": ["35b"],
                              "reconcile_parallel": True},
            "vault": {"max_bytes": 1024 ** 3},
        },
    },
}
NAMES = ('amd', 'rx')


async def _rig(tmp_path):
    return await make_rig(tmp_path, [{"name": n, "np": 3, "fail": "slots"} for n in NAMES],
                          settings=UNITS_SETTINGS)


async def _stop_health_loop(rig):
    """Congela o laco de saude: estes testes chamam o hook na mao (sem corrida)."""
    task = rig.app._health_task
    if task is not None:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        rig.app._health_task = None


def _medir(monkeypatch):
    chamadas: list[set[str]] = []
    original = GlobalScheduler.reconcile_virtual_sessions

    async def wrapper(self, backend="", backends=None):
        chamadas.append(set(backends) if backends is not None else ({backend} if backend else set()))
        return await original(self, backend, backends)

    monkeypatch.setattr(GlobalScheduler, "reconcile_virtual_sessions", wrapper)
    return chamadas


async def test_health_retry_reconciles_every_pending_board_in_one_call(tmp_path, monkeypatch):
    """Duas placas mudas no boot: a saúde as reconcilia numa chamada só (e fecha a pendência)."""
    chamadas = _medir(monkeypatch)
    rig = await _rig(tmp_path)
    try:
        await _stop_health_loop(rig)
        sched = rig.app.scheduler
        assert rig.app._virt_reconcile_pending == set(NAMES)
        for n in NAMES:
            sched.virt.mark_resident(f"fantasma-{n}", n, 2, 4096)
            assert sched.virtual_residency(f"fantasma-{n}") == "vram"
        chamadas.clear()
        # as duas engines terminam de subir: o primeiro sample bom reconcilia tudo
        for n in NAMES:
            rig.engines[n].fail = ""
        await rig.app.check_all()
        assert all(rig.app.pool.states[n].healthy for n in NAMES)
        await rig.app._reconcile_pending_virtual_on_health()
        assert chamadas == [set(NAMES)], chamadas       # UMA chamada, com as duas placas
        assert rig.app._virt_reconcile_pending == set()
        for n in NAMES:
            assert sched.virtual_residency(f"fantasma-{n}") == "absent"
            assert sched.metrics.scheduler_virtual_reconciled[n] == 1
        # idempotente: sem pendência o hook não chama nada
        chamadas.clear()
        await rig.app._reconcile_pending_virtual_on_health()
        assert chamadas == []
    finally:
        await rig.stop()


async def test_backends_filter_touches_only_the_named_board(tmp_path):
    """O filtro `backends=[...]` é do scheduler, não do chamador: só a placa nomeada é lida."""
    rig = await _rig(tmp_path)
    try:
        await _stop_health_loop(rig)
        sched = rig.app.scheduler
        for n in NAMES:
            rig.engines[n].fail = ''           # `/slots` legível: a leitura PROVA algo
            sched.virt.mark_resident(f"fantasma-{n}", n, 2, 4096)
        await sched.reconcile_virtual_sessions(backends=['amd'])
        assert sched.virtual_residency('fantasma-amd') == 'absent'
        assert sched.virtual_residency('fantasma-rx') == 'vram'   # não foi tocada
        assert await sched.reconcile_virtual_sessions(backends=[]) == 0
        assert sched.virtual_residency('fantasma-rx') == 'vram'
    finally:
        await rig.stop()


async def test_health_retry_on_a_muted_slot_keeps_the_pendency_and_the_next_cycle_retries(
        tmp_path, monkeypatch):
    """`/slots` ainda mudo: a pendência NÃO fecha (nada é dado como conferido por dúvida)."""
    chamadas = _medir(monkeypatch)
    rig = await _rig(tmp_path)
    try:
        await _stop_health_loop(rig)
        sched = rig.app.scheduler
        sched.virt.mark_resident("fantasma", NAMES[0], 2, 4096)
        await rig.app.check_all()
        chamadas.clear()
        await rig.app._reconcile_pending_virtual_on_health()
        assert chamadas == [set(NAMES)]
        assert rig.app._virt_reconcile_pending == set(NAMES)
        assert sched.virtual_residency("fantasma") == "vram"
        # a leitura volta: o ciclo seguinte fecha (uma chamada, as duas placas)
        for n in NAMES:
            rig.engines[n].fail = ""
        await rig.app.check_all()
        await rig.app._reconcile_pending_virtual_on_health()
        assert rig.app._virt_reconcile_pending == set()
        assert sched.virtual_residency("fantasma") == "absent"
    finally:
        await rig.stop()


# -- F-199: prazo total do `App._start` ------------------------------------

def _hang_stage(monkeypatch, stage='sessions'):
    """Faz a etapa `sessions` do `_start` pendurar para sempre (sem I/O)."""
    from pool_proxy.handoff import ColdHandoff
    nunca = asyncio.Event()

    async def travado(self):
        await nunca.wait()

    monkeypatch.setattr(ColdHandoff, 'reconcile_startup', travado)
    return nunca


async def test_start_timeout_breaks_the_hang_and_publishes_the_cause(tmp_path, monkeypatch, caplog):
    """`_start` estourado: bind acontece, `_started` fica falso e a etapa vai ao /stats."""
    _hang_stage(monkeypatch)
    caplog.set_level('ERROR')
    rig = await make_rig(tmp_path, [{"name": 'amd', "np": 1}],
                         settings={"start_timeout_s": 0.15})
    try:
        app = rig.app
        assert app._started is False
        assert app.startup['timed_out'] is True
        assert app.startup['cause'] == 'sessions'
        assert app.startup['failure'] == 'start_timeout'
        assert app.startup['timeout_s'] == 0.15
        # o pedido recebe o 503 explícito (nunca roteamento sem `units`/`modes` sincronizados)
        status, headers, _ = await rig.chat([{"role": "user", "content": "oi"}])
        assert status == 503 and headers.get('X-Pool-Reason') == 'starting'
        # a causa é legível numa leitura, e o laco de saude continua de pe
        async with rig.http.get(rig.url + '/stats') as r:
            body = await r.json()
        assert body['startup']['cause'] == 'sessions'
        assert body['startup']['timed_out'] is True
        assert app._health_task is not None and not app._health_task.done()
        assert any('estourou o prazo total' in rec.message for rec in caplog.records)
    finally:
        await rig.stop()


async def test_start_watchdog_off_keeps_the_old_behaviour(tmp_path, monkeypatch):
    """`start_timeout_s: 0` = sem watchdog (rollback): a subida normal não é afetada."""
    rig = await make_rig(tmp_path, [{"name": 'amd', "np": 1}],
                         settings={"start_timeout_s": 0})
    try:
        assert rig.app._started is True
        assert rig.app.startup['timed_out'] is False and rig.app.startup['cause'] is None
        async with rig.http.get(rig.url + '/stats') as r:
            body = await r.json()
        assert_subset(body['startup'], {'timeout_s': 0.0, 'stage': 'ready',
                                        'timed_out': False, 'cause': None,
                                        # t2480/F-218: um retry unico, usado ou nao
                                        'attempts': 1, 'retried': False,
                                        'stages_pending': []},
                      onde='stats.startup')
    finally:
        await rig.stop()


@pytest.mark.parametrize('value', [-1, float('nan'), '60', True])
def test_validation_rejects_an_unusable_start_timeout(value):
    doc = _doc()
    doc['settings']['start_timeout_s'] = value
    with pytest.raises(ValueError, match='start_timeout_s'):
        from_dict(doc)
