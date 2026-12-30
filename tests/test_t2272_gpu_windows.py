"""Native queue -> placement failover, no GPU/SSH, incident and restore."""
import pytest

from pool_proxy.scheduler import BoardStatus, WindowUnavailable
from test_t2160_setups import make_sched


def ticket(state='running', max_s=600, age_s=100):
    return {'id': 'native-ticket', 'state': state, 'max_s': max_s,
            'age_s': age_s, 'lane': 'fast'}


def setup():
    sched, park, _ = make_sched()
    clock = park.clock
    sched.units_cfg.default_mode = 'S-MIX'
    sched.setup = 'S-MIX'
    park.ready['backend-b'] = True
    sched._init_boards_for_setup('S-MIX')
    from pool_proxy.scheduler import BoardHealthSample, ThermalState
    for b in sched.boards.values():
        b.thermal = ThermalState(required=False)
        sched.update_board_health(b.backend, BoardHealthSample(
            http_ok=True, engine_on_gpu=True, thermal=None))
    sched.cfg.gpu_queue_sources = {'u-rx': 'rx', 'u-3090': 'cuda', 'u-backend-e': 'backend-e'}
    sched.cfg.gpu_window_products = {
        '35b': {'priority': 100, 'allow_displace': True, 'min_ctx': 262144, 'min_np': 2},
        '27b': {'priority': 10}}
    from pool_proxy.gpu_windows import GpuWindows
    queue = {'u-rx': [ticket()], 'u-3090': [], 'u-backend-e': []}
    async def fetch(unit):
        rows = queue[unit]
        return {'tickets': rows} if rows is not None else None
    sched.gpu_windows = GpuWindows(sched, fetch)
    return sched, park, clock, queue


@pytest.mark.asyncio
async def test_cooperative_retention_and_third_observer_fence_amd_placement():
    s, park, _, _ = setup()
    queues = {"u-rx": {"tickets": [], "retention": {"id": "lost", "state": "retained"}},
              "u-backend-e": {"tickets": []}, "u-3090": {"tickets": []}}

    async def fetch(unit):
        return queues[unit]

    windows = s.gpu_windows
    windows.fetch = fetch
    await windows.refresh(force=True)
    assert windows.blocked(("u-rx", "u-backend-e"))
    assert not windows.ticket_held(("u-rx", "u-backend-e"))
    assert not windows.blocked(("u-3090",))
    # Recovery on the actuator does not excuse an unknown or occupied observer.
    queues["u-rx"]["retention"] = None
    for unreadable_or_busy in (None, {"tickets": [ticket("waiting")]}, {"tickets": "bad"}):
        queues["u-backend-e"] = unreadable_or_busy
        await windows.refresh(force=True)
        assert windows.blocked(("u-rx", "u-backend-e"))
    queues["u-backend-e"] = {"tickets": []}
    await windows.refresh(force=True)
    assert not windows.blocked(("u-rx", "u-backend-e"))
    assert not park.events


@pytest.mark.asyncio
async def test_incident_waiting_precedes_health_failure_and_manual_setup_is_rejected():
    s, p, c, q = setup()
    q['u-rx'] = [ticket('waiting')]
    await s.gpu_windows.refresh()
    assert s.boards['backend-b'].healthy
    assert s.boards['backend-b'].status == BoardStatus.WINDOW
    assert not await s.switch_setup('S-35N')
    assert not p.events  # no drain/stop/start on either board on refused switch


@pytest.mark.asyncio
async def test_incident_failover_and_restore_hysteresis():
    s, p, c, q = setup()
    await s.gpu_windows.tick('35b')
    assert s.setup == 'S-35N'
    assert ('activate', 'backend-bx') in p.events
    assert not any(e[1] in ('rx-27b', 'backend-b') for e in p.events)
    assert s.boards['rx-27b'].status == BoardStatus.WINDOW
    assert s.gpu_windows.return_setup == 'S-MIX'
    q['u-rx'] = []  # gpu-run removes ticket only after command restore exits
    c.t += s.cfg.gpu_window_poll_s + 0.01   # t2275: leitura periodica e' coalescida
    await s.gpu_windows.tick()
    assert s.setup == 'S-35N'
    c.t += s.cfg.gpu_window_restore_s + 1
    await s.gpu_windows.tick()
    assert s.setup == 'S-MIX'
    assert s.gpu_windows.return_setup is None
    assert ('activate', 'backend-b') in p.events


@pytest.mark.asyncio
async def test_simultaneous_rx_cuda_returns_explicit_eta_without_engine_activity():
    s, p, c, q = setup()
    q['u-3090'] = [ticket(max_s=900, age_s=200)]
    with pytest.raises(WindowUnavailable) as err:
        await s.submit('session', '35b', 100, 10)
    assert err.value.retry_after_s == 700
    assert not p.events


@pytest.mark.asyncio
async def test_overlapping_windows_keep_restore_cycle_until_last_completion():
    s, p, c, q = setup()
    await s.gpu_windows.tick('35b')
    q['u-3090'] = [ticket()]
    q['u-rx'] = []
    c.t += s.cfg.gpu_window_poll_s + 0.01   # t2275: leitura periodica e' coalescida
    await s.gpu_windows.tick()
    c.t += 100
    await s.gpu_windows.tick()
    assert s.gpu_windows.return_setup == 'S-MIX'
    q['u-3090'] = []
    c.t += s.cfg.gpu_window_poll_s + 0.01
    await s.gpu_windows.tick()
    # With CUDA ceded and RX restored, fail-safe may move 35B back to RX;
    # this is NOT completion of the restore cycle while a ticket still exists.
    assert s.gpu_windows.return_setup == 'S-MIX'
    c.t += 31
    await s.gpu_windows.tick()
    assert s.setup == 'S-MIX'
    assert s.gpu_windows.return_setup is None


@pytest.mark.asyncio
async def test_unknown_queue_fail_closed_and_never_released_by_eta():
    s, p, c, q = setup()
    q['u-3090'] = None
    q['u-rx'] = [ticket(age_s=9999)]
    await s.gpu_windows.tick('35b')
    assert s.gpu_windows.blocked(['u-3090'])
    assert s.gpu_windows.blocked(['u-rx'])
    assert not p.events
    assert s.gpu_windows.retry_after() == 60


@pytest.mark.asyncio
async def test_http_503_retry_after_is_native_queue_eta():
    from types import SimpleNamespace
    import json
    from pool_proxy.app import App
    s, p, c, q = setup()
    q['u-3090'] = [ticket(max_s=900, age_s=200)]
    app = SimpleNamespace(scheduler=s, units=SimpleNamespace(product_of=lambda _: '35b'))
    request = SimpleNamespace(headers={'x-session-id': 'fake-session'})
    info = SimpleNamespace(model='qwen3.6-35b')
    response = await App._chat_scheduled(app, request, b'{}', {}, info)
    assert response.status == 503
    assert response.headers['Retry-After'] == '700'
    assert 'gpu-run' in json.loads(response.body)['error']['message']
    assert not p.events


@pytest.mark.asyncio
async def test_another_board_preserves_displaced_product_without_permission():
    from pool_proxy.config import PlacementCfg
    s, p, c, q = setup()
    s.cfg.gpu_window_products['35b']['allow_displace'] = False
    s.units_cfg.modes['S-35N'].placements.append(PlacementCfg(
        product='27b', backend='backend-a', units=['u-backend-e'], ctx=131072))
    await s.gpu_windows.tick('35b')
    assert s.setup == 'S-35N'
    assert ('activate', 'backend-a') in p.events


@pytest.mark.asyncio
async def test_queue_read_is_the_external_executor_endpoint(monkeypatch):
    from pool_proxy.gpu_executor_client import ExecutorClient
    client = ExecutorClient('http://fake', lambda: 'not-logged')
    seen = []
    async def req(method, path):
        seen.append((method, path))
        return 200, {'tickets': [ticket('waiting')]}
    monkeypatch.setattr(client, '_req', req)
    assert (await client.queue())['tickets'][0]['state'] == 'waiting'
    assert seen == [('GET', '/v1/queue')]


@pytest.mark.asyncio
@pytest.mark.parametrize('state,status', [('running', 200), ('reserved', 200), ('waiting', 409)])
async def test_native_barrier_marks_board_before_ack(state, status):
    from types import SimpleNamespace
    from pool_proxy.testjobs_runtime import TestJobsRuntime
    s, p, c, q = setup()
    q['u-rx'] = [ticket(state)]
    runtime = SimpleNamespace(app=SimpleNamespace(scheduler=s), auth_ok=lambda _: True)
    async def body():
        return {'unit': 'u-rx', 'ticket': 'native-ticket'}
    response = await TestJobsRuntime.ep_gpu_window(runtime, SimpleNamespace(json=body))
    assert response.status == status
    assert s.boards['backend-b'].status == BoardStatus.WINDOW
    assert not p.events


@pytest.mark.asyncio
@pytest.mark.parametrize('stopped', [False, True])
async def test_native_barrier_waits_for_optional_stt_fence(stopped):
    from types import SimpleNamespace as NS
    from unittest.mock import AsyncMock
    from pool_proxy.testjobs_runtime import TestJobsRuntime
    s, p, c, q = setup()
    q['u-3090'] = [ticket('running')]
    fence = AsyncMock(return_value=stopped)
    runtime = NS(app=NS(scheduler=s, stt=NS(fence=fence)), auth_ok=lambda _: True)

    async def body():
        return {'unit': 'u-3090', 'ticket': 'native-ticket'}

    response = await TestJobsRuntime.ep_gpu_window(runtime, NS(json=body))
    assert response.status == (200 if stopped else 503)
    fence.assert_awaited_once_with('u-3090')
    assert not p.events


@pytest.mark.asyncio
@pytest.mark.parametrize('rule', [
    {'priority': 0, 'allow_displace': True},
    {'priority': 100, 'allow_displace': False},
    {'priority': 100, 'allow_displace': True, 'min_ctx': 524288},
    {'priority': 100, 'allow_displace': True, 'min_np': 3},
    {'enabled': False},
])
async def test_product_policy_and_capacity_contract(rule):
    s, p, c, q = setup()
    s.cfg.gpu_window_products['35b'] = rule
    await s.gpu_windows.tick('35b')
    assert s.setup == 'S-MIX'
    assert not p.events


@pytest.mark.asyncio
async def test_new_waiting_window_resets_restore_hysteresis():
    s, p, c, q = setup()
    await s.gpu_windows.tick('35b')
    q['u-rx'] = []
    await s.gpu_windows.tick()
    c.t += 29
    q['u-rx'] = [ticket('waiting')]
    await s.gpu_windows.tick()
    q['u-rx'] = []
    c.t += 2
    await s.gpu_windows.tick()
    assert s.setup == 'S-35N'


@pytest.mark.asyncio
async def test_unknown_or_malformed_response_does_not_enable_start():
    s, p, c, q = setup()
    async def broken(unit):
        return {'tickets': [{'state': 'bogus'}]}
    s.gpu_windows.fetch = broken
    await s.gpu_windows.refresh()
    for pl in s.placements_for_setup('S-35N'):
        assert not s._can_activate(pl)


# ---------------------------------------------------------------- t2275 (revisao)
@pytest.mark.asyncio
async def test_empty_queues_at_boot_do_not_report_a_restore_cycle():
    """Pool que nasce com filas vazias nao "restaurou" nada: /stats nao pode mentir."""
    s, p, c, q = setup()
    q['u-rx'] = []
    await s.gpu_windows.refresh(force=True)
    assert s.gpu_windows.restore_events == 0
    assert s.gpu_windows.observed_active is False
    assert s.gpu_windows.snapshot()['active'] is False
    q['u-rx'] = [ticket()]
    await s.gpu_windows.refresh(force=True)
    assert s.gpu_windows.observed_active is True
    q['u-rx'] = []
    c.t += 1
    await s.gpu_windows.refresh(force=True)
    assert s.gpu_windows.restore_events == 1


@pytest.mark.asyncio
async def test_polling_is_coalesced_but_the_fence_ack_forces_a_read():
    """Sem coalescer, o worker (250 ms) + cada request davam ~4 GET/s por unidade."""
    from types import SimpleNamespace
    from pool_proxy.testjobs_runtime import TestJobsRuntime
    s, p, c, q = setup()
    calls = []
    async def fetch(unit):
        calls.append((unit, c.t))
        return {'tickets': q[unit]}
    s.gpu_windows.fetch = fetch
    await s.gpu_windows.refresh(force=True)
    n = len(calls)
    await s.gpu_windows.refresh()
    await s.gpu_windows.refresh()
    assert len(calls) == n                      # dentro do TTL: sem leitura nova
    c.t += s.cfg.gpu_window_poll_s + 0.01
    await s.gpu_windows.refresh()
    assert len(calls) == n + len(q)             # passado o TTL: le de novo
    # A barreira (o ACK que autoriza o comando da janela) nunca pode ler cache.
    q['u-rx'] = [ticket('running')]
    runtime = SimpleNamespace(app=SimpleNamespace(scheduler=s), auth_ok=lambda _: True)
    async def body():
        return {'unit': 'u-rx', 'ticket': 'native-ticket'}
    n = len(calls)
    response = await TestJobsRuntime.ep_gpu_window(runtime, SimpleNamespace(json=body))
    assert response.status == 200
    assert len(calls) > n


@pytest.mark.asyncio
async def test_failover_never_carries_a_blocked_placement_into_start_pls():
    """Nem com reason=gpu-window-failover uma placa cedida entra em start_pls."""
    from pool_proxy.config import PlacementCfg
    s, p, c, q = setup()
    # S-35N ganha o par AMD (u-rx+u-backend-e): cedido exatamente durante a janela.
    s.units_cfg.modes['S-35N'].placements.append(PlacementCfg(
        product='35b', backend='backend-b', units=['u-rx', 'u-backend-e'], ctx=262144))
    q['u-rx'] = [ticket('running')]
    await s.gpu_windows.refresh(force=True)
    started = []
    async def activate(backend, model):
        started.append(backend)
    p.activate = activate
    assert await s.switch_setup('S-35N', 'gpu-window-failover')
    assert 'backend-bx' in started              # a 3090 (livre) sobe
    assert 'backend-b' not in started        # o placement da RX cedida NAO sobe


@pytest.mark.asyncio
async def test_offload_placement_without_router_is_not_eligible_and_does_not_raise():
    from pool_proxy.config import PlacementCfg
    s, p, c, q = setup()
    s.unit_router = None
    s.setup = 'setup-inexistente'                # sem modo: nao pode explodir com KeyError
    pl = PlacementCfg(product='35b', backend='backend-b', units=['u-rx', 'u-backend-e'],
                      ctx=262144, offload=True)
    q['u-rx'] = [ticket()]
    await s.gpu_windows.refresh(force=True)
    assert s.gpu_windows.eligible(pl) is False


@pytest.mark.asyncio
async def test_ctx_and_np_floor_of_the_declared_setup_is_respected():
    from pool_proxy.config import PlacementCfg
    s, p, c, q = setup()
    s.cfg.gpu_window_products['35b'] = {'priority': 100, 'allow_displace': True}
    # contrato declarado do 35b no S-MIX: 262144/slot e np 2
    narrow = PlacementCfg(product='35b', backend='backend-bx', units=['u-3090'],
                          ctx=131072)
    s.units_cfg.modes['S-35N'].placements = [narrow]
    q['u-rx'] = [ticket()]
    await s.gpu_windows.refresh(force=True)
    assert not s.gpu_windows.eligible(narrow)    # reduzir ctx nunca
    await s.gpu_windows.tick('35b')
    assert s.setup == 'S-MIX'


@pytest.mark.asyncio
async def test_np_floor_is_the_declared_one_by_default_and_configurable_per_product():
    """'Nunca reduzir np' e' o PADRAO; a troca de capacidade exige regra explicita."""
    from pool_proxy.config import PlacementCfg
    s, p, c, q = setup()
    s.cfg.gpu_window_products['35b'] = {'priority': 100, 'allow_displace': True, 'min_np': 2}
    s.backends_cfg['backend-b'].np = 3          # par AMD: -c 786432 -np 3
    s.backends_cfg['backend-bx'].np = 2            # 3090: -c 524288 -np 2
    s.gpu_windows._boards.clear()
    pl = next(p for p in s.units_cfg.modes['S-35N'].placements if p.product == '35b')
    q['u-rx'] = []                                  # janela so na backend-e: RX livre
    q['u-backend-e'] = [ticket()]
    await s.gpu_windows.refresh(force=True)
    assert not s.gpu_windows.eligible(pl)           # declarado manda: 2 < 3
    assert s.gpu_windows.refusal(pl) == 'np'
    assert s.gpu_windows.plan('35b') is None        # plano impossivel...
    assert '35b|np' in s.gpu_windows.snapshot()['refusals']   # ...e visivel no /stats
    s.cfg.gpu_window_products['35b']['np_floor'] = 'configured'
    s.gpu_windows._elig.clear()
    assert s.gpu_windows.eligible(pl)               # autorizado explicitamente
    await s.gpu_windows.tick('35b')
    assert s.setup == 'S-35N'                       # 35B na 3090, 27B preservado na RX
    assert ('activate', 'backend-bx') in p.events
    assert ('activate', 'rx-27b') in p.events


@pytest.mark.asyncio
async def test_ctx_floor_is_never_configurable_and_blocks_a_narrow_candidate():
    from pool_proxy.config import PlacementCfg
    s, p, c, q = setup()
    narrow = PlacementCfg(product='35b', backend='backend-bx', units=['u-3090'],
                          ctx=131072)
    s.units_cfg.modes['S-35N'].placements = [narrow]
    s.cfg.gpu_window_products['35b'] = {'priority': 100, 'allow_displace': True,
                                        'min_ctx': 131072, 'np_floor': 'configured'}
    q['u-backend-e'] = [ticket()]
    await s.gpu_windows.refresh(force=True)
    assert not s.gpu_windows.eligible(narrow)       # produto exige 262144/slot
    assert s.gpu_windows.refusal(narrow) == 'ctx'


# ---------------------------------------------------------------- t2284 (G4 boot & allow_displace)
def _setup_t2275_boot():
    from pool_proxy.gpu_windows import GpuWindows
    from pool_proxy.scheduler import ThermalState
    sched, park, _ = make_sched()
    clock = park.clock
    sched.units_cfg.default_mode = 'S-MIX'
    sched.setup = 'S-MIX'
    park.ready['backend-b'] = True
    # Config ativa desde a decisao do dono de 26/11 (t2293): 35b priority 200 > 27b 100
    sched.cfg.gpu_queue_sources = {'u-rx': 'rx', 'u-3090': 'cuda', 'u-backend-e': 'backend-e'}
    sched.cfg.gpu_window_products = {
        '35b': {'enabled': True, 'priority': 200, 'allow_displace': True,
                'min_ctx': 262144, 'min_np': 2, 'np_floor': 'configured'},
        '27b': {'enabled': True, 'priority': 100, 'allow_displace': False,
                'min_ctx': 131072, 'min_np': 2},
    }
    sched._init_boards_for_setup('S-MIX')
    for b in sched.boards.values():
        b.thermal = ThermalState(required=False)
    queue = {'u-rx': [], 'u-3090': [], 'u-backend-e': []}

    async def fetch(unit):
        rows = queue[unit]
        return {'tickets': rows} if rows is not None else None

    sched.gpu_windows = GpuWindows(sched, fetch)
    return sched, park, clock, queue


@pytest.mark.asyncio
async def test_boot_with_active_rx_window_waits_for_reconciliation_before_any_displacement():
    """Reproduz o incidente G4 (t2279): boot do pool com janela ativa na RX.

    t2293: depois da reconciliacao completa o deslocamento do 27B E' autorizado (decisao
    do dono de 26/11); antes dela, nunca — nem plano, nem dreno.
    """
    from pool_proxy.scheduler import BoardHealthSample
    s, p, c, q = _setup_t2275_boot()
    q['u-rx'] = [ticket(max_s=600, age_s=100)]

    # Antes de qualquer reconciliacao (health/on_gpu nao rodou), tick() nao troca setup
    assert not s.gpu_windows.reconciled()
    await s.gpu_windows.tick('35b')
    assert s.setup == 'S-MIX'
    assert not p.events
    assert not s.gpu_windows.reconciled()
    with pytest.raises(WindowUnavailable) as err:
        await s.submit('session', '35b', 100, 10)
    assert err.value.retry_after_s == 500
    assert not p.events

    # Reconciliacao parcial (so backend-b; backend-au ainda pendente): segue bloqueado
    s.update_board_health('backend-b', BoardHealthSample(http_ok=True, engine_on_gpu=True))
    assert not s.gpu_windows.reconciled()
    c.t += s.cfg.gpu_window_poll_s + 0.01
    await s.gpu_windows.tick('35b')
    assert s.setup == 'S-MIX'
    assert not p.events

    # Reconciliacao completa (todas as placas): agora sim o plano existe e o 27B e'
    # deslocado UMA vez, com prova de que a perda vem da janela na RX (t2293).
    s.update_board_health('backend-au', BoardHealthSample(http_ok=True, engine_on_gpu=True))
    assert s.gpu_windows.reconciled()
    assert s.boards['backend-au'].status == BoardStatus.AVAILABLE
    assert s.boards['backend-b'].status == BoardStatus.WINDOW
    assert s.gpu_windows.plan('35b') == 'S-35N'
    c.t += s.cfg.gpu_window_poll_s + 0.01
    await s.gpu_windows.tick('35b')
    assert s.setup == 'S-35N'
    assert ('activate', 'backend-bx') in p.events
    assert ('deactivate', 'backend-au') in p.events
    assert not any(e[1] in ('rx-27b', 'backend-b') for e in p.events)
    assert s.gpu_windows.snapshot()['displaced'] == {'35b': ['27b']}


@pytest.mark.asyncio
async def test_allow_displace_requires_positive_proof_of_available_board():
    """Com prioridades IGUAIS, allow_displace exige prova positiva de placa AVAILABLE do 27B.

    (O caminho de prioridade estritamente maior e' outro: ver o cenario t2293 abaixo.)
    """
    from pool_proxy.scheduler import BoardHealthSample
    s, p, c, q = _setup_t2275_boot()
    s.cfg.gpu_window_products['35b']['priority'] = 100   # empata com o 27b de proposito
    for b in s.boards.values():
        s.update_board_health(b.backend, BoardHealthSample(http_ok=True, engine_on_gpu=True))
    q['u-backend-e'] = [ticket()]
    await s.gpu_windows.refresh(force=True)

    # Sem prova de que u-rx esta disponivel para rx-27b, nao pode deslocar o 27B
    p.present['u-rx'] = False
    assert s.gpu_windows.plan('35b') is None
    await s.gpu_windows.tick('35b')
    assert s.setup == 'S-MIX'
    assert not p.events

    # Com u-rx disponivel e livre, rx-27b prova que o 27B mantem placa AVAILABLE -> S-35N
    p.present['u-rx'] = True
    assert s.gpu_windows.plan('35b') == 'S-35N'
    await s.gpu_windows.tick('35b')
    assert s.setup == 'S-35N'
    assert ('activate', 'backend-bx') in p.events
    assert ('activate', 'rx-27b') in p.events


@pytest.mark.asyncio
async def test_t2275_scenarios_rx_mi50_restore_and_unknown():
    """Cenarios A, B, C e D da t2275 (A revisto pela decisao de 26/11: ver t2293 abaixo)."""
    from pool_proxy.scheduler import BoardHealthSample

    # A: janela na RX -> 35B desloca o 27B da 3090 (S-35N) e o 27B fica em 503
    s, p, c, q = _setup_t2275_boot()
    for b in s.boards.values():
        s.update_board_health(b.backend, BoardHealthSample(http_ok=True, engine_on_gpu=True))
    q['u-rx'] = [ticket(max_s=600, age_s=100)]
    await s.gpu_windows.tick('35b')
    assert s.setup == 'S-35N'
    assert ('activate', 'backend-bx') in p.events
    assert ('deactivate', 'backend-au') in p.events
    assert not any(e[1] in ('rx-27b', 'backend-b') for e in p.events)
    assert '35b' in s.gpu_windows.available_products()
    with pytest.raises(WindowUnavailable) as err:
        await s.submit('s', '27b', 100, 10)
    assert err.value.retry_after_s == 500

    # B + C: janela na backend-e -> S-35N (35B na 3090, 27B na RX); fim da janela com histerese 30s
    s, p, c, q = _setup_t2275_boot()
    for b in s.boards.values():
        s.update_board_health(b.backend, BoardHealthSample(http_ok=True, engine_on_gpu=True))
    q['u-backend-e'] = [ticket()]
    await s.gpu_windows.tick('35b')
    assert s.setup == 'S-35N'
    assert s.gpu_windows.return_setup == 'S-MIX'
    assert ('activate', 'backend-bx') in p.events
    assert ('activate', 'rx-27b') in p.events

    q['u-backend-e'] = []
    c.t += s.cfg.gpu_window_poll_s + 0.01
    await s.gpu_windows.tick()
    assert s.setup == 'S-35N'
    c.t += 29
    await s.gpu_windows.tick()
    assert s.setup == 'S-35N'
    c.t += 2
    await s.gpu_windows.tick()
    assert s.setup == 'S-MIX'
    assert s.gpu_windows.return_setup is None
    assert s.gpu_windows.restore_events == 1

    # D: fila ilegivel -> fail-closed com Retry-After=60, sem eventos
    s, p, c, q = _setup_t2275_boot()
    for b in s.boards.values():
        s.update_board_health(b.backend, BoardHealthSample(http_ok=True, engine_on_gpu=True))
    q['u-rx'] = None
    await s.gpu_windows.tick('35b')
    assert s.gpu_windows.blocked(['u-rx'])
    assert s.gpu_windows.retry_after() == 60
    assert s.setup == 'S-MIX'
    assert not p.events


# ---------------------------------------------------------------- t2293 (decisao do dono, 26/11)
# (A) durante a janela na RX o 35B DESLOCA o 27B da 3090: o 27B fica indisponivel
# (503 + Retry-After) ate' a janela terminar e o pool volta ao S-MIX pela histerese.
def _active_config_path():
    from pathlib import Path
    return Path(__file__).resolve().parents[1] / "deploy" / "config-t2275-gpu-window.yaml"


def test_t2293_active_config_gives_35b_strict_priority_and_explicit_displace():
    """A config que vai ao control-host precisa dizer, por escrito, a decisao de 26/11."""
    from pool_proxy import config as cfgmod
    cfg = cfgmod.load(str(_active_config_path()))
    rules = cfg.settings.units.scheduler.gpu_window_products
    assert rules['35b']['priority'] > rules['27b']['priority']
    assert rules['35b']['allow_displace'] is True
    assert rules['27b']['allow_displace'] is False
    # capacidade: ctx nunca reduz; np do 35B so' com autorizacao explicita
    assert rules['35b']['min_ctx'] >= 262144
    assert rules['35b']['np_floor'] == 'configured'


@pytest.mark.asyncio
async def test_t2293_ticket_na_rx_desloca_27b_com_503_e_volta_ao_smix():
    """Ticket na RX => S-35N (35B na 3090), 27B 503 + Retry-After, volta ao S-MIX."""
    from types import SimpleNamespace
    from pool_proxy.app import App
    from pool_proxy.scheduler import BoardHealthSample
    s, p, c, q = _setup_t2275_boot()
    for b in s.boards.values():
        s.update_board_health(b.backend, BoardHealthSample(http_ok=True, engine_on_gpu=True))
    q['u-rx'] = [ticket(max_s=600, age_s=100)]
    await s.gpu_windows.tick('35b')

    # 1. S-MIX -> S-35N: o 35B assume a 3090 e o 27B perde a placa dela.
    assert s.setup == 'S-35N'
    assert ('drain', 'backend-au') in p.events
    assert ('deactivate', 'backend-au') in p.events
    assert ('activate', 'backend-bx') in p.events
    # nada sobe na RX cedida (nem rx-27b, nem backend-b) e nada foi reduzido
    assert not any(e[1] in ('rx-27b', 'backend-b') for e in p.events)
    assert s.boards['backend-bx'].status == BoardStatus.AVAILABLE
    assert s.boards['backend-bx'].slots_total >= 2
    assert s.boards['backend-bx'].ctx_max >= 262144
    assert s.gpu_windows.snapshot()['displaced'] == {'35b': ['27b']}

    # 2. 35B servido; 27B indisponivel: 503 + Retry-After = ETA da fila da RX.
    assert '35b' in s.gpu_windows.available_products(100)
    with pytest.raises(WindowUnavailable) as err:
        await s.submit('s27', '27b', 100, 10)
    assert err.value.retry_after_s == 500
    app = SimpleNamespace(scheduler=s, units=SimpleNamespace(product_of=lambda _: '27b'))
    request = SimpleNamespace(headers={'x-session-id': 'fake-session'})
    response = await App._chat_scheduled(app, request, b'{}', {}, SimpleNamespace(model='qwen3.8-27b'))
    assert response.status == 503
    assert response.headers['Retry-After'] == '500'
    # a janela continua: nenhum plano do 27B (nao ha histerese antecipada nem deslocamento inverso)
    assert s.gpu_windows.plan('27b') is None

    # 3. Fim da janela: volta automatica ao S-MIX com histerese de 30 s.
    q['u-rx'] = []
    c.t += s.cfg.gpu_window_poll_s + 0.01
    await s.gpu_windows.tick()
    assert s.setup == 'S-35N' and s.gpu_windows.return_setup == 'S-MIX'
    c.t += 29
    await s.gpu_windows.tick()
    assert s.setup == 'S-35N'
    c.t += 2
    await s.gpu_windows.tick()
    assert s.setup == 'S-MIX'
    assert s.gpu_windows.return_setup is None
    assert s.gpu_windows.restore_events == 1
    assert s.gpu_windows.snapshot()['displaced'] == {}
    assert ('activate', 'backend-au') in p.events
    assert ('activate', 'backend-b') in p.events
    assert '27b' in s.gpu_windows.available_products(100)
    assert not [e for e in p.events if e[0] == 'activate' and s.gpu_windows.blocked(
        next(pl.units for m in s.units_cfg.modes.values()
             for pl in m.placements if pl.backend == e[1]))]


@pytest.mark.asyncio
async def test_t2293_displacement_requires_an_observed_window_ticket():
    """Prioridade maior NAO basta: a perda tem de ser causada por ticket observado."""
    from pool_proxy.scheduler import BoardHealthSample
    # (a) a placa alternativa do 27B esta' ausente (engine fora) -> nao sacrifica o 27B
    s, p, c, q = _setup_t2275_boot()
    for b in s.boards.values():
        s.update_board_health(b.backend, BoardHealthSample(http_ok=True, engine_on_gpu=True))
    p.present['u-rx'] = False
    q['u-backend-e'] = [ticket()]
    await s.gpu_windows.refresh(force=True)
    assert s.gpu_windows.plan('35b') is None
    await s.gpu_windows.tick('35b')
    assert s.setup == 'S-MIX'
    assert not p.events
    assert '35b|displace_27b_nao_janela' in s.gpu_windows.snapshot()['refusals']
    assert s.gpu_windows.snapshot()['displaced'] == {}

    # (b) fila da RX ILEGIVEL cerca a placa mas nao e' janela -> tambem nao sacrifica
    s, p, c, q = _setup_t2275_boot()
    for b in s.boards.values():
        s.update_board_health(b.backend, BoardHealthSample(http_ok=True, engine_on_gpu=True))
    q['u-rx'] = None
    await s.gpu_windows.refresh(force=True)
    assert s.gpu_windows.blocked(['u-rx'])
    assert s.gpu_windows.plan('35b') is None
    await s.gpu_windows.tick('35b')
    assert s.setup == 'S-MIX'
    assert not p.events


@pytest.mark.asyncio
async def test_t2293_27b_never_displaces_the_35b_back():
    """allow_displace: false no 27B mantem o caminho inverso proibido durante a janela."""
    from pool_proxy.scheduler import BoardHealthSample
    s, p, c, q = _setup_t2275_boot()
    for b in s.boards.values():
        s.update_board_health(b.backend, BoardHealthSample(http_ok=True, engine_on_gpu=True))
    q['u-rx'] = [ticket()]
    await s.gpu_windows.tick('35b')
    assert s.setup == 'S-35N'
    events = list(p.events)
    assert s.gpu_windows.plan('27b') is None
    await s.gpu_windows.tick('27b')
    assert s.setup == 'S-35N'
    assert p.events == events                     # nenhum dreno/stop/start novo
    with pytest.raises(WindowUnavailable):
        await s.submit('s27', '27b', 100, 10)


# ---------------------------------------------------------------- t2318 (isolamento de medida fina)
@pytest.mark.asyncio
async def test_t2318_fine_ticket_never_displaces_and_still_gives_503_retry_after():
    """Ticket `kind=fine` na RX: o 35B NAO toma a 3090 e recebe 503 + Retry-After.

    Sem esta regra o deslocamento carrega o 35B na 3090 no meio da janela fina e o
    churn de host invalidou o controle R6 da t2313 (630/39,5 -> 202,5/28,3 t/s).
    """
    from pool_proxy.scheduler import BoardHealthSample
    s, p, c, q = _setup_t2275_boot()
    for b in s.boards.values():
        s.update_board_health(b.backend, BoardHealthSample(http_ok=True, engine_on_gpu=True))
    fine = {**ticket(state='running', max_s=600, age_s=100), 'kind': 'fine'}
    q['u-rx'] = [fine]
    await s.gpu_windows.refresh(force=True)
    assert s.gpu_windows.fine_active
    assert s.gpu_windows.snapshot()['fine']['units'] == ['u-rx']
    assert s.gpu_windows.plan('35b') is None
    await s.gpu_windows.tick('35b')
    assert s.setup == 'S-MIX'
    assert not p.events                              # nada de dreno/stop/activate
    with pytest.raises(WindowUnavailable) as err:
        await s.submit('session', '35b', 100, 10)
    assert err.value.retry_after_s == 500            # ETA do ticket, nao infinito
    assert not p.events


@pytest.mark.asyncio
async def test_t2318_broad_ticket_keeps_the_owner_decided_displacement():
    """`kind=broad` (ou ticket antigo, sem campo) mantem a decisao do dono de 26/11."""
    from pool_proxy.scheduler import BoardHealthSample
    for rows in ({**ticket(), 'kind': 'broad'}, ticket()):
        s, p, c, q = _setup_t2275_boot()
        for b in s.boards.values():
            s.update_board_health(b.backend, BoardHealthSample(http_ok=True,
                                                               engine_on_gpu=True))
        q['u-rx'] = [rows]
        await s.gpu_windows.refresh(force=True)
        assert not s.gpu_windows.fine_active
        await s.gpu_windows.tick('35b')
        assert s.setup == 'S-35N'
        assert ('activate', 'backend-bx') in p.events


@pytest.mark.asyncio
async def test_t2318_fine_ticket_blocks_the_restore_switch_too():
    """Sem troca de setup enquanto houver ticket fine — a volta tambem espera."""
    from pool_proxy.scheduler import BoardHealthSample
    s, p, c, q = _setup_t2275_boot()
    for b in s.boards.values():
        s.update_board_health(b.backend, BoardHealthSample(http_ok=True, engine_on_gpu=True))
    q['u-rx'] = [ticket()]                    # broad: desloca normalmente
    await s.gpu_windows.tick('35b')
    assert s.setup == 'S-35N' and s.gpu_windows.return_setup == 'S-MIX'
    q['u-rx'] = [{**ticket(state='running'), 'kind': 'fine'}]   # so' a janela fina
    await s.gpu_windows.tick()
    c.t += s.cfg.gpu_window_restore_s + 1
    n = len(p.events)
    await s.gpu_windows.tick()
    assert s.setup == 'S-35N'                 # nao volta no meio da janela fina
    assert len(p.events) == n
    q['u-rx'] = []                            # janela fina acabou
    c.t += s.cfg.gpu_window_poll_s + 0.01
    await s.gpu_windows.tick()
    c.t += s.cfg.gpu_window_restore_s + 1
    await s.gpu_windows.tick()
    assert s.setup == 'S-MIX'
    assert s.gpu_windows.return_setup is None


@pytest.mark.asyncio
async def test_t2318_unknown_kind_fails_closed_like_every_other_queue_field():
    """`kind` presente e invalido = fila ilegivel: nao cerca por janela nem desloca."""
    from pool_proxy.scheduler import BoardHealthSample
    s, p, c, q = _setup_t2275_boot()
    for b in s.boards.values():
        s.update_board_health(b.backend, BoardHealthSample(http_ok=True, engine_on_gpu=True))
    q['u-rx'] = [{**ticket(), 'kind': 'fino'}]
    await s.gpu_windows.refresh(force=True)
    assert s.gpu_windows.rows['u-rx'] is None
    assert s.gpu_windows.blocked(['u-rx'])
    assert s.gpu_windows.plan('35b') is None
    await s.gpu_windows.tick('35b')
    assert s.setup == 'S-MIX'
    assert not p.events


@pytest.mark.asyncio
async def test_t2318_pool_stats_reads_the_same_keys_with_the_executor_token():
    """`/pool/stats` (t2298 sug. 6): leitura autenticada pelo token de executor."""
    from types import SimpleNamespace
    from pool_proxy.testjobs_runtime import TestJobsRuntime
    s, p, c, q = _setup_t2275_boot()
    q['u-rx'] = [{**ticket(), 'kind': 'fine'}]
    await s.gpu_windows.refresh(force=True)
    pool = SimpleNamespace(states={})
    app = SimpleNamespace(scheduler=s, units=None, pool=pool)
    from aiohttp import web
    unauthorized = lambda: web.json_response({"error": {"message": "unauthorized"}},
                                             status=401)  # noqa: E731
    runtime = SimpleNamespace(app=app, auth_ok=lambda _: True,
                              _unauthorized=unauthorized)
    response = await TestJobsRuntime.ep_pool_stats(runtime, SimpleNamespace())
    import json
    body = json.loads(response.body)
    assert response.status == 200 and body['readonly'] is True
    assert body['scheduler']['gpu_windows']['fine']['active'] is True
    assert body['drain'] == {}
    # sem token nao ha leitura
    runtime = SimpleNamespace(app=app, auth_ok=lambda _: False,
                              _unauthorized=unauthorized)
    response = await TestJobsRuntime.ep_pool_stats(runtime, SimpleNamespace())
    assert response.status == 401


# ---------------------------------------------------------------- t2318 adendo do dono
# Failover SOB DEMANDA: ticket na RX nao sobe o 35B por si so; quem desloca e' um PEDIDO do
# 35B, que espera a troca em fila. A volta ao 27B na 3090 exige `idle_s` do 35B E pedido do
# 27B. Com o ticket encerrado, a histerese existente retoma o S-MIX.
@pytest.mark.asyncio
async def test_t2318_ticket_alone_does_not_load_the_35b_on_the_3090():
    from pool_proxy.scheduler import BoardHealthSample
    s, p, c, q = _setup_t2275_boot()
    for b in s.boards.values():
        s.update_board_health(b.backend, BoardHealthSample(http_ok=True, engine_on_gpu=True))
    q['u-rx'] = [ticket(max_s=600, age_s=100)]
    await s.gpu_windows.refresh(force=True)
    # o worker do scheduler chama tick() sem produto: nenhuma troca motivada pelo ticket
    await s.gpu_windows.tick()
    assert s.setup == 'S-MIX'
    assert not p.events
    assert s.gpu_windows.snapshot()['displaced'] == {}
    # o 27B continua sendo servido pela 3090 (nada foi deslocado)
    assert '27b' in s.gpu_windows.available_products()
    assert not s.gpu_windows.demand_snapshot()
    # e o PRIMEIRO pedido do 35B e' o que dispara o deslocamento: ele fica em fila
    # (hold) em vez de levar 503, e e' servido quando a troca termina.
    lease = await s.submit('s35', '35b', 100, 10)
    try:
        assert s.setup == 'S-35N'
        assert ('activate', 'backend-bx') in p.events
    finally:
        lease.release()


@pytest.mark.asyncio
async def test_t2318_a_35b_request_triggers_the_displacement_and_holds_instead_of_503():
    from pool_proxy.scheduler import BoardHealthSample
    s, p, c, q = _setup_t2275_boot()
    for b in s.boards.values():
        s.update_board_health(b.backend, BoardHealthSample(http_ok=True, engine_on_gpu=True))
    q['u-rx'] = [ticket(max_s=600, age_s=100)]
    await s.gpu_windows.refresh(force=True)
    assert s.gpu_windows.hold_ok('35b') is False       # ainda sem pedido: 503 honesto
    await s.gpu_windows.tick('35b')                     # e' o que o 1o pedido faz
    assert s.setup == 'S-35N'
    assert ('activate', 'backend-bx') in p.events
    assert ('deactivate', 'backend-au') in p.events
    assert not any(e[1] in ('rx-27b', 'backend-b') for e in p.events)
    assert s.gpu_windows.snapshot()['displaced'] == {'35b': ['27b']}
    assert s.gpu_windows.demand_snapshot() == {}        # pedido atendido, demanda consumida
    # o 27B agora esta' fora da 3090: 503 + Retry-After da fila da RX
    with pytest.raises(WindowUnavailable) as err:
        await s.submit('s27', '27b', 100, 10)
    assert err.value.retry_after_s == 500


@pytest.mark.asyncio
async def test_t2318_idle_35b_plus_a_27b_request_brings_the_27b_back():
    from pool_proxy.scheduler import BoardHealthSample
    s, p, c, q = _setup_t2275_boot()
    for b in s.boards.values():
        s.update_board_health(b.backend, BoardHealthSample(http_ok=True, engine_on_gpu=True))
    q['u-rx'] = [ticket(max_s=600, age_s=100)]
    await s.gpu_windows.refresh(force=True)
    await s.gpu_windows.tick('35b')
    assert s.setup == 'S-35N'
    # sem pedido do 27B, o 35B pode ficar: nem com o idle vencido ha' troca
    c.t += s.cfg.gpu_window_idle_return_s + 1
    await s.gpu_windows.tick()
    assert s.setup == 'S-35N'
    # o pedido do 27B chegou: com o 35B ocioso, volta para o setup declarado
    await s.gpu_windows.tick('27b')
    assert s.setup == 'S-MIX'
    assert s.gpu_windows.snapshot()['displaced'] == {}
    assert s.gpu_windows.return_setup == 'S-MIX'   # ainda ha' janela: a volta final vem depois


@pytest.mark.asyncio
async def test_t2318_idle_return_requires_the_idle_window_and_not_only_the_27b_request():
    from pool_proxy.scheduler import BoardHealthSample
    s, p, c, q = _setup_t2275_boot()
    for b in s.boards.values():
        s.update_board_health(b.backend, BoardHealthSample(http_ok=True, engine_on_gpu=True))
    q['u-rx'] = [ticket(max_s=600, age_s=100)]
    await s.gpu_windows.refresh(force=True)
    await s.gpu_windows.tick('35b')
    assert s.setup == 'S-35N'
    c.t += s.cfg.gpu_window_idle_return_s - 5          # ainda nao ocioso o bastante
    n = len(p.events)
    await s.gpu_windows.tick('27b')
    assert s.setup == 'S-35N'
    assert len(p.events) == n


@pytest.mark.asyncio
async def test_t2318_window_end_restores_smix_even_after_an_idle_return():
    """A volta por inatividade nao substitui a histerese: com o ticket encerrado, S-MIX."""
    from pool_proxy.scheduler import BoardHealthSample
    s, p, c, q = _setup_t2275_boot()
    for b in s.boards.values():
        s.update_board_health(b.backend, BoardHealthSample(http_ok=True, engine_on_gpu=True))
    q['u-rx'] = [ticket(max_s=600, age_s=100)]
    await s.gpu_windows.refresh(force=True)
    await s.gpu_windows.tick('35b')
    c.t += s.cfg.gpu_window_idle_return_s + 1
    await s.gpu_windows.tick('27b')
    assert s.setup == 'S-MIX'
    q['u-rx'] = []
    c.t += s.cfg.gpu_window_poll_s + 0.01
    await s.gpu_windows.tick()
    c.t += s.cfg.gpu_window_restore_s + 1
    await s.gpu_windows.tick()
    assert s.setup == 'S-MIX'
    assert s.gpu_windows.return_setup is None
    assert s.gpu_windows.restore_events == 1
