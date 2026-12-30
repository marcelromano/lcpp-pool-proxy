"""F-719/t2862 — recusa NOMEADA da troca e volta ao setup DECLARADO (incidente de 08/12).

O que aconteceu: `POST /pool/setup S-MIX` (a volta depois do aceite do S-Q4) respondeu 202
e morreu em 2-6 ms com `last_switch {"from": "S-Q4", "to": "S-MIX", "ok": false,
"error": null}` — nenhuma linha no journal. A placa do par estava cercada por um ticket
`gpu-run` (o `blocked_starts` da t2275), e o `return False` era mudo. Dias antes do
incidente o parque ja' tinha ficado preso em `setup=S-Q4` com `declared=S-MIX`; o ciclo da
janela fez `S-35N -> S-Q4 (gpu-window-restore)`, restaurando o EFETIVO PRESO em vez do
DECLARADO, e o 35B de producao ficou parado ate' alguem repetir o POST a mao.

Este arquivo fixa os tres contratos do F-719:

1. recusa (placa cercada pela janela, fence dos sidecars) devolve `reason` + `Retry-After`
   e chega ao cliente como 4xx, nunca `ok:false` mudo;
2. a volta pos-janela (`gpu-window-restore`) tem como alvo o DECLARADO (ou o `back_setup`
   do perfil `on_demand`), nunca o efetivo de antes da janela;
3. `setup != declared` depois de uma troca recusada deixa divida (`setup_pending`) e o
   worker reconcilia sozinho quando a placa desocupar.

Sem GPU, sem SSH, sem relogio de parede: duplos do `test_t2160_setups` + `FakeClock`.
"""
from __future__ import annotations

import asyncio

import pytest

import pool_proxy.scheduler.setup as setup_mod
from pool_proxy.gpu_windows import GpuWindows
from pool_proxy.scheduler import BoardHealthSample, SetupSwitchRefused, ThermalState
from test_t2160_setups import _app, _client, make_sched


def ticket(state='running', max_s=600, age_s=100):
    return {'id': 'native-ticket', 'state': state, 'max_s': max_s,
            'age_s': age_s, 'lane': 'fast'}


def park_setup(*, effective='S-35N', declared='S-MIX', rts=('u-rx',)):
    """Scheduler no setup EFETIVO dado, com o DECLARADO diferente e janela gpu-run aberta.

    `rts` = unidades com ticket na fila nativa (a janela). O parque nasce com as placas do
    setup EFETIVO (as do declarado ainda nao subiram) — o retrato do incidente.
    """
    sched, park, _cfg = make_sched()
    sched.units_cfg.default_mode = declared
    sched.setup = effective
    for backend in ('backend-b', 'backend-bx', 'rx-27b', 'backend-au'):
        park.ready[backend] = True
    sched._init_boards_for_setup(effective)
    for b in sched.boards.values():
        b.thermal = ThermalState(required=False)
        sched.update_board_health(b.backend, BoardHealthSample(
            http_ok=True, engine_on_gpu=True, thermal=None))
    sched.cfg.gpu_queue_sources = {'u-rx': 'rx', 'u-3090': 'cuda', 'u-backend-e': 'backend-e'}
    sched.cfg.gpu_window_products = {
        '35b': {'priority': 100, 'allow_displace': True, 'min_ctx': 262144, 'min_np': 2},
        '27b': {'priority': 10}}
    queue = {unit: ([ticket()] if unit in rts else []) for unit in sched.cfg.gpu_queue_sources}

    async def fetch(unit):
        rows = queue[unit]
        return {'tickets': rows} if rows is not None else None

    sched.gpu_windows = GpuWindows(sched, fetch)
    return sched, park, queue


# ---------------------------------------------------------------------------
# 1. a recusa deixou de ser muda
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_volta_recusada_por_janela_tem_motivo_e_eta(caplog):
    """O caso do incidente: `S-35N -> S-MIX` com um ticket vivo no par (u-rx)."""
    s, park, _q = park_setup(effective='S-35N', declared='S-MIX', rts=('u-rx',))
    await s.gpu_windows.refresh(force=True)
    assert await s.switch_setup('S-MIX', 'aceite t2851 volta') is False
    # comportamento antigo: `False` e nada mais. Agora: motivo nomeado, ETA e journal.
    refusal = s.last_refusal
    assert isinstance(refusal, SetupSwitchRefused)
    assert refusal.reason == 'gpu_window'
    assert 'u-rx' in refusal.message and 'S-MIX' in refusal.message
    assert refusal.retry_after >= 1 and refusal.status == 409
    assert not park.events                       # nem dreno, nem stop, nem start
    assert s.setup == 'S-35N'                    # efetivo intacto
    assert any('RECUSADA (gpu_window)' in r.message for r in caplog.records)


@pytest.mark.asyncio
async def test_last_switch_nunca_mais_ok_false_com_error_null():
    """A troca roda no fundo: o `/stats` tem de contar o motivo, nao `error: null`."""
    s, _park, _q = park_setup(effective='S-35N', declared='S-MIX', rts=('u-rx',))
    await s.gpu_windows.refresh(force=True)
    assert await s._run_setup_switch('S-MIX', 'aceite t2851 volta') is False
    info = s.last_switch
    assert info['ok'] is False
    assert info['error']                         # nunca mais null
    assert info['refused']['reason'] == 'gpu_window'
    assert info['refused']['retry_after_s'] >= 1
    assert (info['from'], info['to']) == ('S-35N', 'S-MIX')
    assert info['seconds'] < 5.0                 # morreu rapido: era recusa, nao dreno


@pytest.mark.asyncio
async def test_post_pool_setup_recusa_com_409_e_retry_after(monkeypatch):
    """O 202 seguido de `ok:false` mudo vira 409 + `Retry-After` + `reason` no aceite."""
    monkeypatch.setenv('POOL_SETUP_KEY', 's3cr3t')
    s, park, _q = park_setup(effective='S-35N', declared='S-MIX', rts=('u-rx',))
    await s.gpu_windows.refresh(force=True)
    client = await _client(_app(s))
    try:
        headers = {'Authorization': 'Bearer s3cr3t'}
        r = await client.post('/pool/setup', headers=headers, json={'setup': 'S-MIX'})
        assert r.status == 409
        assert int(r.headers['Retry-After']) >= 1
        body = await r.json()
        assert body['error']['reason'] == 'gpu_window'
        assert 'u-rx' in body['error']['message']
        assert body['state']['setup_pending'] is None    # nao chegou a virar divida
        assert body['state']['last_refusal']['reason'] == 'gpu_window'
        assert not park.events
        assert s.setup == 'S-35N' and s.switching is None
        # a fila da janela some: o MESMO POST e' aceito e a troca conclui
        _q['u-rx'] = []
        await s.gpu_windows.refresh(force=True)
        r = await client.post('/pool/setup', headers=headers, json={'setup': 'S-MIX'})
        assert r.status == 202
        await asyncio.gather(*list(s._switch_tasks))
        assert s.setup == 'S-MIX' and s.last_switch['ok'] is True
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_fence_dos_sidecars_recusado_tambem_tem_motivo():
    """Hipotese do brief (`stt/embed` segurando a placa): recusa nomeada, nao `False` seco."""
    s, park, _q = park_setup(effective='S-35N', declared='S-MIX', rts=())

    async def fence_false():
        return False

    s.before_setup_switch = fence_false
    await s.gpu_windows.refresh(force=True)
    assert await s.switch_setup('S-MIX', 'manual') is False
    assert s.last_refusal.reason == 'sidecar_fence'
    assert s.last_refusal.retry_after >= 1
    assert s.switching is None and not park.events
    await s._run_setup_switch('S-MIX', 'manual')
    assert s.last_switch['refused']['reason'] == 'sidecar_fence'
    assert s.last_switch['error']


@pytest.mark.asyncio
async def test_aceite_valido_nao_carrega_recusa_antiga():
    """`last_switch.refused` e `last_refusal` sao do ULTIMO pedido (troca boa os limpa)."""
    s, _park, q = park_setup(effective='S-35N', declared='S-MIX', rts=('u-rx',))
    await s.gpu_windows.refresh(force=True)
    assert await s._run_setup_switch('S-MIX', 'manual') is False
    assert s.last_switch.get('refused')
    q['u-rx'] = []
    await s.gpu_windows.refresh(force=True)
    assert await s._run_setup_switch('S-MIX', 'manual') is True
    assert s.last_switch['ok'] is True
    assert 'refused' not in s.last_switch
    assert s.last_refusal is None


# ---------------------------------------------------------------------------
# 2. a volta pos-janela vai para o DECLARADO
# ---------------------------------------------------------------------------


def test_alvo_da_volta_e_o_declarado_ou_o_back_setup_do_perfil():
    s, _park, _q = park_setup(effective='S-MIX', declared='S-35N', rts=())
    assert s.gpu_windows.return_target('S-MIX') == 'S-35N'      # declarado, nao o efetivo
    assert s.gpu_windows.return_target('S-35N') == 'S-35N'      # ja' e' o declarado
    # perfil `on_demand` dono do setup interrompido: a volta e' o `back_setup` DELE
    perfil = type('P', (), {'setup': 'S-MIX', 'back_setup': 'S-AG'})()
    s.units_cfg.on_demand.profiles = [perfil]
    assert s.gpu_windows.return_target('S-MIX') == 'S-AG'
    # config sem declarado valido: mantem o efetivo (nunca um setup que nao existe)
    s.units_cfg.on_demand.profiles = []
    s.units_cfg.default_mode = ''
    assert s.gpu_windows.return_target('S-MIX') == 'S-MIX'


@pytest.mark.asyncio
async def test_restore_pos_janela_volta_para_o_declarado_e_nao_para_o_efetivo_preso():
    """`return_setup` e' o DECLARADO mesmo com o parque preso em outro setup."""
    # Efetivo = S-MIX, declarado = S-35N (o "preso" do incidente), janela na RX.
    s, _park, q = park_setup(effective='S-MIX', declared='S-35N', rts=('u-rx',))
    s.gpu_windows.note_demand('35b')
    await s.gpu_windows.tick('35b')
    assert s.setup == 'S-35N'                       # failover sob demanda (janela)
    # O bug do F-719: aqui ficava 'S-MIX' (o efetivo de antes da janela).
    assert s.gpu_windows.return_setup == 'S-35N'
    assert s.gpu_windows.return_setup == s.units_cfg.default_mode
    # janela fechada + histerese: nada a trocar (o parque ja' esta no declarado)
    q['u-rx'] = []
    await s.gpu_windows.refresh(force=True)
    s.gpu_windows.clear_since = s.clock() - s.cfg.gpu_window_restore_s - 1
    await s.gpu_windows.tick()
    assert s.gpu_windows.return_setup is None
    assert s.setup == 'S-35N'


@pytest.mark.asyncio
async def test_restore_pos_janela_remonta_o_declarado_a_partir_do_failover():
    """Ciclo completo: preso em S-MIX, janela leva a S-35N, a volta remonta o declarado."""
    s, _park, q = park_setup(effective='S-35N', declared='S-MIX', rts=('u-backend-e',))
    # Ocupa o parque em S-35N (efetivo) e força um failover para o declarado S-MIX
    # (a placa do 35B na 3090 e' cercada; o par RX+backend-e esta' livre).
    q['u-backend-e'] = []
    q['u-3090'] = [ticket()]
    await s.gpu_windows.refresh(force=True)
    s.gpu_windows.note_demand('35b')
    await s.gpu_windows.tick('35b')
    assert s.setup == 'S-MIX'
    assert s.gpu_windows.return_setup == 'S-MIX'     # declarado = alvo da volta
    # janela fechada: a volta roda depois da histerese e termina NO DECLARADO
    q['u-3090'] = []
    await s.gpu_windows.refresh(force=True)
    for b in s.boards.values():
        s.update_board_health(b.backend, BoardHealthSample(
            http_ok=True, engine_on_gpu=True, thermal=None))
    s.gpu_windows.clear_since = s.clock() - s.cfg.gpu_window_restore_s - 1
    await s.gpu_windows.tick()
    assert s.setup == s.units_cfg.default_mode == 'S-MIX'
    assert s.gpu_windows.return_setup is None


# ---------------------------------------------------------------------------
# 3. reconciliacao efetivo -> declarado
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_reconciliacao_efetivo_para_declarado_quando_a_placa_desocupa(caplog):
    s, park, q = park_setup(effective='S-35N', declared='S-MIX', rts=('u-rx',))
    await s.gpu_windows.refresh(force=True)
    assert await s.switch_setup('S-MIX', 'aceite t2851 volta') is False
    # a troca para o DECLARADO foi recusada: a divida fica anotada, nao esquecida
    assert s.declared_pending == 'S-MIX'
    # ... e o worker nao reconcilia com a placa cercada
    assert await s.reconcile_declared_setup() is False
    assert s.setup == 'S-35N'
    # a janela fecha; depois da histerese o parque volta SOZINHO ao declarado
    q['u-rx'] = []
    await s.gpu_windows.refresh(force=True)
    s.gpu_windows.clear_since = s.clock() - s.cfg.gpu_window_restore_s - 1
    assert await s.reconcile_declared_setup() is True
    assert s.setup == 'S-MIX' == s.units_cfg.default_mode
    assert s.declared_pending is None
    assert ('activate', 'backend-b') in park.events
    assert any('reconciliando setup efetivo S-35N -> declarado S-MIX' in r.message
               for r in caplog.records)


@pytest.mark.asyncio
async def test_reconciliacao_nao_mexe_em_setup_sob_demanda_sem_divida():
    """`S-Q4`/`S-INK`/`S-FN` sao NAO declarados de proposito: sem divida, nada acontece."""
    s, park, _q = park_setup(effective='S-35N', declared='S-MIX', rts=())
    s.declared_pending = None
    await s.gpu_windows.refresh(force=True)
    assert await s.reconcile_declared_setup() is False
    assert s.setup == 'S-35N'
    assert not park.events
    # setup valido, divida ja' resolvida: idem (nao entra em laco de troca)
    s.declared_pending = 'S-MIX'
    s.setup = 'S-MIX'
    assert await s.reconcile_declared_setup() is False
    assert s.declared_pending is None and not park.events


@pytest.mark.asyncio
async def test_divida_nao_nasce_de_recusa_para_setup_nao_declarado():
    """Só a volta ao declarado vira divida; recusa de outro alvo nao arma reconciliacao."""
    s, _park, _q = park_setup(effective='S-35N', declared='S-AG', rts=('u-rx',))
    await s.gpu_windows.refresh(force=True)
    assert await s.switch_setup('S-MIX', 'manual') is False      # S-MIX nao e' o declarado
    assert s.last_refusal is not None                           # recusa continua nomeada
    assert s.last_refusal.reason == 'gpu_window'
    assert s.declared_pending is None


@pytest.mark.asyncio
async def test_worker_chama_a_reconciliacao_no_ciclo():
    """A reconciliacao e' do worker (250 ms), nao de um relogio de parede."""
    s, _park, q = park_setup(effective='S-35N', declared='S-MIX', rts=('u-rx',))
    await s.gpu_windows.refresh(force=True)
    assert await s.switch_setup('S-MIX', 'aceite') is False
    assert s.declared_pending == 'S-MIX'
    q['u-rx'] = []
    await s.gpu_windows.refresh(force=True)
    s.gpu_windows.clear_since = s.clock() - s.cfg.gpu_window_restore_s - 1
    s.start()
    try:
        for _ in range(20):
            await asyncio.sleep(0.02)
            if s.setup == 'S-MIX':
                break
        assert s.setup == 'S-MIX'
        assert s.declared_pending is None
    finally:
        await s.stop()


def test_excecao_de_recusa_e_exportada_pelo_pacote():
    """`http/setup` e os testes importam do pacote, nao do modulo interno."""
    from pool_proxy import scheduler
    assert scheduler.SetupSwitchRefused is setup_mod.SetupSwitchRefused
    assert issubclass(scheduler.SetupSwitchRefused, Exception)
