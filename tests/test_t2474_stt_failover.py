"""t2474 — STT: failover com UMA engine whisper por vez (decisao do dono, 29/11).

A rota do produto passou a ser uma CADEIA declarada na config:

    `stt.on_demand` (producao: `whisper-turbo` na 3090/backend-bz)
      -> `stt.backup[]` (producao: `whisper-turbo-backend-e` na backend-e/backend-r)
        -> `cpu_url` (piso: `ggml-small` do :8098)

Regras testadas aqui:

* a proxima perna SO' e' tentada quando a anterior recusa/esta' indisponivel — a rota
  normal (`3090 -> CPU`) fica identica a da t2441..t2471;
* **nunca** duas engines whisper ligadas ao mesmo tempo: a perna que vai subir derruba as
  outras (`stop`) e RECUSA (`exclusive`) em vez de matar pedido em voo;
* o portao da placa (`probe_url`/`min_free_mib`/`max_junction_c`) recusa a backend-e por
  `vram`/`thermal`/`gate_unknown` ANTES de subir e derruba o sidecar em voo;
* `/metrics` publica `pool_stt_legs`, `pool_stt_leg_warm`, `pool_stt_leg_free_mib` e
  `pool_stt_leg_junction_c`; `/stats` publica `chain` so' com mais de uma perna.

Nada aqui toca GPU, CT ou rede externa: os `whisper-server` sao fakes locais e a ponte do
portao e' um servidor aiohttp com payload mutavel.
"""
from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest
import yaml
from aiohttp import web

from pool_proxy.config import from_dict
from pool_proxy.stt import SMALL, TURBO
from test_stt import Whisper, form, post  # noqa: F401 (fixtures/utilitarios reexportados)

LIVE = Path(__file__).resolve().parents[1] / 'deploy/config-t2318-combined.yaml'


class Bridge:
    """Ponte read-only falsa do portao (contrato do `backend-e` da ponte do rx-host)."""

    def __init__(self, payload=None):
        self.payload = payload if payload is not None else {
            'backend-e': {'vram_free_mib': 3330, 'junction_c': 49.0, 'watchdog': {'alert': False}},
        }
        self.requests = 0
        self.runner = None
        self.url = ''

    async def start(self):
        app = web.Application()
        app.router.add_get('/snapshot', self._get)
        self.runner = web.AppRunner(app)
        await self.runner.setup()
        site = web.TCPSite(self.runner, '127.0.0.1', 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        self.url = f'http://127.0.0.1:{port}/snapshot'
        return self

    async def _get(self, request):
        self.requests += 1
        return web.json_response(self.payload)

    async def stop(self):
        await self.runner.cleanup()


def wired(p, first, second, windows, *, events=None):
    """Liga as pernas da cadeia (1a = 3090, 2a = backend-e) aos fakes e a fila falsa."""
    stt = p.app.stt
    assert len(stt.legs) == 2, len(stt.legs)
    events = events if events is not None else []

    def act(name):
        def run(action, backend):
            events.append((name, action, backend))
            return True
        return NS(run=AsyncMock(side_effect=run))

    acts = []
    for leg, w, name in zip(stt.legs, (first, second), ('3090', 'backend-e')):
        a = act(name)
        leg.actuator = a
        leg.profile.enabled = True
        leg.profile.url = w.url
        leg.profile.idle_s = 0.04
        leg.profile.inference_s = 0.15
        acts.append(a)
    stt.legs[0].profile.unit = 'u-3090'
    stt.legs[0].profile.companion = 'cpu'
    stt.legs[0].profile.setups = ['S-MIX']
    stt.legs[1].profile.unit = 'u-backend-e'
    stt.legs[1].profile.companion = 'backend-b'
    stt.legs[1].profile.setups = []
    stt.profile.wait_s = 3.0
    s = NS(setup='S-MIX', switching=None, stop=AsyncMock(),
           boards={'cpu': NS(inflight=0, draining=False, switching=False),
                   'backend-b': NS(inflight=0, draining=False, switching=False)},
           gpu_windows=NS(enabled=True, fine_active=False,
                          blocked=lambda units: any(windows.get(u, False) for u in units),
                          remaining_s=lambda units: 0.2, refresh=AsyncMock()))
    p.app.scheduler = s
    p.app.pool.states['cpu'].healthy = True
    p.app.pool.states.setdefault('backend-b', NS(
        healthy=True, paused=False, operation_blocked=False, inflight=0, queued=0,
        handoff_busy=False))
    return stt, acts, events


@pytest.fixture
async def chain(env, monkeypatch):
    monkeypatch.setenv('STT_TEST_KEY', 'secret')
    cpu, cuda, mi50 = (await Whisper('cpu').start(), await Whisper('cuda3090').start(),
                       await Whisper('backend-e').start())
    p = await env([cpu], [{}], client_key_env='STT_TEST_KEY',
                  stt={'cpu_url': cpu.url, 'max_file_bytes': 20,
                       'on_demand': {'name': 'whisper-turbo'},
                       'backup': [{'name': 'whisper-turbo-backend-e', 'unit': 'u-backend-e',
                                   'service': 'whisper-turbo-backend-e'}]})
    yield p, cpu, cuda, mi50
    await mi50.stop()
    await cuda.stop()


# -- ordem da cadeia -------------------------------------------------------

async def test_normal_route_is_the_3090_and_never_touches_the_mi50(chain):
    """Rota normal = 3090 (1a perna); a backend-e nao e' acionada nem contatada."""
    p, cpu, cuda, mi50 = chain
    stt, acts, events = wired(p, cuda, mi50, {})
    try:
        assert (await post(p))[:2] == (200, 'whisper-turbo')
        assert [len(x.requests) for x in (cuda, mi50, cpu)] == [1, 0, 0]
        assert events == [('3090', 'start', TURBO)]
        assert stt.counts['leg:whisper-turbo', '200'] == 1
    finally:
        await stt.close()


async def test_3090_in_a_window_falls_over_to_the_mi50_after_stopping_the_3090(chain):
    """3090 indisponivel (`window`): a backend-e responde — e a 3090 e' derrubada ANTES."""
    p, cpu, cuda, mi50 = chain
    windows = {'u-3090': True}
    stt, acts, events = wired(p, cuda, mi50, windows)
    # a 3090 estava quente de um pedido anterior: a exclusao mutua tem de derrubar
    stt.legs[0].warm = True
    stt.legs[0].need_stop = True
    try:
        assert (await post(p))[:2] == (200, 'whisper-turbo-backend-e')
        assert [len(x.requests) for x in (cuda, mi50, cpu)] == [0, 1, 0]
        assert events == [('3090', 'stop', TURBO), ('backend-e', 'start', TURBO)], events
        assert stt.counts['leg:whisper-turbo-backend-e', '200'] == 1
        # e a backend-e esta' quente, a 3090 nao
        assert stt.legs[1].warm and not stt.legs[0].warm
    finally:
        await stt.close()


async def test_both_gpus_refused_delivers_from_the_cpu_hedge(chain):
    """As duas placas cercadas: o hedge da CPU entrega (piso do produto), sem GPU."""
    p, cpu, cuda, mi50 = chain
    windows = {'u-3090': True, 'u-backend-e': True}
    stt, acts, events = wired(p, cuda, mi50, windows)
    stt.profile.wait_s = 0.2
    try:
        status, backend, body = await post(p)
        assert (status, backend) == (200, SMALL)
        assert 'cpu transcription' in body
        assert [len(x.requests) for x in (cuda, mi50)] == [0, 0]
        assert stt.counts['hedge', 'cpu'] == 1
        assert stt.hedge_last['backend'] == 'cpu'
        assert stt.hedge_last['reason'] == 'window'
    finally:
        await stt.close()


# -- exclusao mutua (uma engine whisper por vez) ---------------------------

async def test_mi50_refuses_when_the_3090_has_an_in_flight_request(chain):
    """Nunca matar a transcricao da outra perna: a backend-e recusa e o CPU responde."""
    p, cpu, cuda, mi50 = chain
    windows = {'u-3090': True}
    stt, acts, events = wired(p, cuda, mi50, windows)
    stt.profile.wait_s = 0
    stt.legs[0].gpu_busy = True          # pedido em voo na 3090 (nunca derrubar)
    try:
        status, backend, _ = await post(p)
        assert (status, backend) == (200, SMALL)
        assert stt.counts['exclusive', 'exclusive'] == 1
        assert not events, events           # nem stop da 3090 nem start da backend-e
        assert not mi50.requests and not cuda.requests
    finally:
        stt.legs[0].gpu_busy = False
        await stt.close()


async def test_relasing_returns_to_the_3090_and_stops_the_mi50(chain):
    """A janela da 3090 fecha: a proxima nota volta para a 3090 (backend-e derrubada)."""
    p, cpu, cuda, mi50 = chain
    windows = {'u-3090': True}
    stt, acts, events = wired(p, cuda, mi50, windows)
    try:
        assert (await post(p))[:2] == (200, 'whisper-turbo-backend-e')
        windows['u-3090'] = False
        events.clear()
        assert (await post(p))[:2] == (200, 'whisper-turbo')
        assert events == [('backend-e', 'stop', TURBO), ('3090', 'start', TURBO)], events
        assert [len(x.requests) for x in (cuda, mi50)] == [1, 1]
    finally:
        await stt.close()


# -- portao da placa (VRAM/juncao) da backend-e ---------------------------------

async def test_vram_gate_refuses_the_mi50_before_loading_the_model(chain):
    p, cpu, cuda, mi50 = chain
    bridge = await Bridge({'backend-e': {'vram_free_mib': 1200, 'junction_c': 50.0}}).start()
    windows = {'u-3090': True}
    stt, acts, events = wired(p, cuda, mi50, windows)
    stt.profile.wait_s = 0            # sem laco de espera: uma tentativa por perna
    leg = stt.legs[1]
    leg.profile.probe_url = bridge.url
    leg.profile.min_free_mib = 2600
    leg.profile.max_junction_c = 92
    try:
        status, backend, _ = await post(p)
        assert (status, backend) == (200, SMALL)
        assert stt.counts['gate', 'vram'] == 1
        assert not mi50.requests
        assert ('backend-e', 'start', TURBO) not in events
        assert leg.free_mib == 1200 and leg.junction_c == 50.0
        out = stt.metrics()
        assert 'pool_stt_leg_free_mib{leg="whisper-turbo-backend-e"} 1200' in out
        assert 'pool_stt_leg_junction_c{leg="whisper-turbo-backend-e"} 50' in out
        snap = stt.snapshot()
        assert snap['chain'][1]['gate'] == 'vram'
        assert snap['chain'][1]['min_free_mib'] == 2600
    finally:
        await bridge.stop()
        await stt.close()


async def test_junction_gate_and_watchdog_alert_refuse_the_mi50(chain):
    p, cpu, cuda, mi50 = chain
    bridge = await Bridge({'backend-e': {'vram_free_mib': 3330, 'junction_c': 93.0}}).start()
    windows = {'u-3090': True}
    stt, acts, events = wired(p, cuda, mi50, windows)
    stt.profile.wait_s = 0            # sem laco de espera: uma tentativa por perna
    leg = stt.legs[1]
    leg.profile.probe_url = bridge.url
    leg.profile.min_free_mib = 2600
    leg.profile.max_junction_c = 92
    try:
        assert (await post(p))[:2] == (200, SMALL)
        assert stt.counts['gate', 'thermal'] == 1
        # o vigia de juncao alertando tambem veta, mesmo com juncao "fria"
        bridge.payload = {'backend-e': {'vram_free_mib': 3330, 'junction_c': 40.0,
                                   'watchdog': {'alert': True, 'stopped_at': None}}}
        assert (await post(p))[:2] == (200, SMALL)
        assert stt.counts['gate', 'thermal'] == 2
        assert not mi50.requests
    finally:
        await bridge.stop()
        await stt.close()


async def test_gate_is_fail_closed_when_the_bridge_is_down(chain):
    """Ponte muda/ausente e' `gate_unknown` (nunca otimista): a perna nao sobe."""
    p, cpu, cuda, mi50 = chain
    windows = {'u-3090': True}
    stt, acts, events = wired(p, cuda, mi50, windows)
    stt.profile.wait_s = 0
    leg = stt.legs[1]
    leg.profile.probe_url = 'http://127.0.0.1:9/snapshot'   # porta fechada
    leg.profile.min_free_mib = 2600
    try:
        assert (await post(p))[:2] == (200, SMALL)
        assert stt.counts['gate', 'gate_unknown'] == 1
        assert not mi50.requests
        assert leg.probe_error is not None
    finally:
        await stt.close()


async def test_gate_closing_in_flight_stops_the_mi50_sidecar(chain):
    """Veto EM VOO: a VRAM aperta com o sidecar quente -> o pool derruba so' a backend-e."""
    p, cpu, cuda, mi50 = chain
    bridge = await Bridge({'backend-e': {'vram_free_mib': 3330, 'junction_c': 50.0}}).start()
    windows = {'u-3090': True}
    stt, acts, events = wired(p, cuda, mi50, windows)
    leg = stt.legs[1]
    leg.GATE_POLL_S = 0.05
    leg.profile.probe_url = bridge.url
    leg.profile.min_free_mib = 2600            # piso de SUBIDA (nao se aplica em voo)
    leg.profile.min_free_inflight_mib = 600    # piso EM VOO (com o modelo ja' carregado)
    leg.profile.idle_s = 30            # o TTL nao e' o que derruba aqui
    try:
        assert (await post(p))[:2] == (200, 'whisper-turbo-backend-e')
        assert leg.warm
        bridge.payload = {'backend-e': {'vram_free_mib': 300, 'junction_c': 50.0}}
        for _ in range(100):
            if not leg.warm:
                break
            await asyncio.sleep(0.02)
        assert not leg.warm
        assert stt.counts['gate', 'vram_inflight'] == 1
        assert ('backend-e', 'stop', TURBO) in events
    finally:
        await bridge.stop()
        await stt.close()


# -- observabilidade -------------------------------------------------------

async def test_snapshot_and_metrics_publish_the_chain(chain):
    p, cpu, cuda, mi50 = chain
    windows = {'u-backend-e': True}
    stt, acts, events = wired(p, cuda, mi50, windows)
    try:
        snap = stt.snapshot()
        assert [leg['name'] for leg in snap['chain']] == ['whisper-turbo',
                                                         'whisper-turbo-backend-e']
        assert snap['chain'][0]['refusal'] is None
        assert snap['chain'][1]['refusal'] == 'window'
        assert snap['gpu_refusal'] is None
        out = stt.metrics()
        assert 'pool_stt_legs 2' in out
        assert 'pool_stt_leg_warm{leg="whisper-turbo-backend-e"} 0' in out
    finally:
        await stt.close()


# -- validacao da config ---------------------------------------------------

def _doc(**backup):
    doc = yaml.safe_load(LIVE.read_text())
    doc['settings']['stt']['backup'] = [backup]
    return doc


def _leg(**kw):
    base = {'name': 'whisper-turbo-backend-e', 'unit': 'u-backend-e', 'host': 'root@backend-r',
            'service': 'whisper-turbo-backend-e', 'url': 'http://192.0.2.1:8097',
            'companion': 'backend-b', 'setups': [], 'enabled': True,
            'probe_url': 'http://192.0.2.1:8010/snapshot',
            'min_free_mib': 2600, 'max_junction_c': 92}
    base.update(kw)
    return base


def test_live_config_has_the_backup_leg_and_one_engine_on():
    """A config do deploy (t2493) carrega a cadeia da t2474: 1a perna 3090, 2a backend-e, 1 engine por vez.

    Antes da t2493 o arquivo do repo estava ATRAS da viva e este teste garantia `backup == []`
    (a viva tinha a cadeia so' no destino, escrita pelo `deploy-stt.py --apply`). Agora o
    arquivo do repo E' a viva (`tests/fixtures/`), entao o contrato passa a ser o oposto:
    a cadeia declarada e' exatamente a que a producao executa.
    """
    cfg = from_dict(yaml.safe_load(LIVE.read_text()))
    assert cfg.settings.stt.one_engine is True
    assert [leg.service for leg in [cfg.settings.stt.on_demand, *cfg.settings.stt.backup]] == [
        'whisper-turbo', 'whisper-turbo-backend-e']
    backup = cfg.settings.stt.backup[0]
    assert (backup.unit, backup.idle_policy, backup.wait_s, backup.hedge) == (
        'u-backend-e', 'idle', 0.0, False)
    assert (backup.min_free_mib, backup.min_free_inflight_mib, backup.max_junction_c) == (
        2600, 600, 92)
    # F-1146 (dono, 20/12): sob S-Q4 o companheiro e' o Qwen4 da 3090, e S-Q4 e' o unico setup.
    assert cfg.settings.stt.on_demand.companion == 'backend-cd'
    assert cfg.settings.stt.on_demand.setups == ['S-Q4']


def test_backup_leg_with_gate_and_no_setup_is_valid():
    cfg = from_dict(_doc(**_leg()))
    leg = cfg.settings.stt.backup[0]
    assert (leg.unit, leg.setups, leg.min_free_mib, leg.max_junction_c) == \
        ('u-backend-e', [], 2600, 92)
    assert leg.probe_url.endswith('/snapshot')


def test_backup_leg_cannot_repeat_the_primary_unit():
    with pytest.raises(ValueError, match='repetido'):
        from_dict(_doc(**_leg(unit='u-3090')))


def test_backup_leg_cannot_be_an_engine_unit():
    with pytest.raises(ValueError, match='unit própria'):
        from_dict(_doc(**_leg(service='backend-ae')))


def test_backup_leg_unusable_gate_thresholds_are_rejected():
    with pytest.raises(ValueError, match='min_free_mib'):
        from_dict(_doc(**_leg(min_free_mib=-1)))
    with pytest.raises(ValueError, match='max_junction_c'):
        from_dict(_doc(**_leg(max_junction_c=200)))


def test_backup_leg_gate_inflight_and_adoption_are_validated():
    cfg = from_dict(_doc(**_leg(min_free_inflight_mib=600, adopt_warm=True)))
    leg = cfg.settings.stt.backup[0]
    assert (leg.min_free_inflight_mib, leg.adopt_warm) == (600, True)
    with pytest.raises(ValueError, match='min_free_inflight_mib'):
        from_dict(_doc(**_leg(min_free_inflight_mib=-1)))
    with pytest.raises(ValueError, match='adopt_warm'):
        from_dict(_doc(**_leg(adopt_warm='sim')))


def test_one_engine_must_be_a_real_boolean():
    doc = yaml.safe_load(LIVE.read_text())
    doc['settings']['stt']['one_engine'] = 'sim'
    with pytest.raises(ValueError, match='one_engine'):
        from_dict(doc)

async def test_adopt_warm_uses_a_third_party_sidecar_without_start(chain):
    """Sidecar ja' no ar (dono externo): a perna adota, nao sobe/derruba e aplica o veto."""
    p, cpu, cuda, mi50 = chain
    bridge = await Bridge({'backend-e': {'vram_free_mib': 824, 'junction_c': 50.0}}).start()
    windows = {'u-3090': True}
    stt, acts, events = wired(p, cuda, mi50, windows)
    stt.profile.wait_s = 0
    leg = stt.legs[1]
    leg.profile.probe_url = bridge.url
    leg.profile.min_free_mib = 2600            # piso de SUBIDA: 824 < 2600 (nao vale em voo)
    leg.profile.min_free_inflight_mib = 600    # piso EM VOO: 824 >= 600 (aberto)
    leg.profile.adopt_warm = True
    try:
        # o fake da backend-e ja' responde /health: a perna e' adotada, sem `start`
        assert (await post(p))[:2] == (200, 'whisper-turbo-backend-e')
        assert events == [], events
        assert len(mi50.requests) == 1
        assert leg.warm
        assert stt.counts['leg:whisper-turbo-backend-e', '200'] == 1
    finally:
        await bridge.stop()
        await stt.close()


async def test_adopt_warm_still_vetoes_a_closed_gate(chain):
    """Mesmo adotando, a juncao acima do teto recusa (o veto em voo vale desde o inicio)."""
    p, cpu, cuda, mi50 = chain
    bridge = await Bridge({'backend-e': {'vram_free_mib': 824, 'junction_c': 93.0}}).start()
    windows = {'u-3090': True}
    stt, acts, events = wired(p, cuda, mi50, windows)
    stt.profile.wait_s = 0
    leg = stt.legs[1]
    leg.profile.probe_url = bridge.url
    leg.profile.min_free_inflight_mib = 600
    leg.profile.max_junction_c = 92
    leg.profile.adopt_warm = True
    try:
        assert (await post(p))[:2] == (200, SMALL)
        assert stt.counts['gate', 'thermal_inflight'] == 1
        assert not mi50.requests and not leg.warm
    finally:
        await bridge.stop()
        await stt.close()
