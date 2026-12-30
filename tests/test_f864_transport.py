import asyncio
import json
from types import SimpleNamespace

import pytest

from pool_proxy.f864_switch import BACKENDS
from pool_proxy.f864_transport import RestrictedSSH, open_scope


@pytest.fixture
def scheduler():
    config = SimpleNamespace(
        enabled=True, action_timeout_s=5,
        command=['ssh', '{host}', 'unit', '{action}', '{unit}'],
        engines={backend: SimpleNamespace(host=source, unit=unit)
                 for backend, (source, unit) in BACKENDS.items()},
    )
    return SimpleNamespace(units_cfg=SimpleNamespace(actuator=config),
                           on_demand=SimpleNamespace(for_product=lambda name: name))


@pytest.mark.asyncio
async def test_open_scope_only_snapshots_both_actuators(scheduler, monkeypatch):
    calls = []

    async def spawn(*args, **kwargs):
        calls.append(args)

        async def communicate():
            return json.dumps(dict(ok=True, state='running', identity=args[-2] + ':42:7')).encode(), b''

        return SimpleNamespace(communicate=communicate, returncode=0)

    monkeypatch.setattr(asyncio, 'create_subprocess_exec', spawn)
    with pytest.raises(ValueError):
        await open_scope(scheduler, {'u-rx': 'amd', 'u-backend-e': 'backend-e'})
    assert not calls
    scope = await open_scope(scheduler, {'u-3090': 'nv', 'u-rx': 'amd'})
    assert calls == [('ssh', 'u-3090', 'f864', 'nv', 'snapshot'),
                     ('ssh', 'u-rx', 'f864', 'amd', 'snapshot')]
    assert scope.identities == {'u-3090': 'nv:42:7', 'u-rx': 'amd:42:7'}
    assert scope.profile == 'qwen4'


@pytest.mark.asyncio
@pytest.mark.parametrize('output,rc', [(b'x' * 1025, 0), (b'{', 0), (b'{}', 1)])
async def test_snapshot_refuses_unconfirmed_response(scheduler, monkeypatch, output, rc):
    async def communicate():
        return output, b''

    async def spawn(*args, **kwargs):
        return SimpleNamespace(communicate=communicate, returncode=rc)

    monkeypatch.setattr(asyncio, 'create_subprocess_exec', spawn)
    with pytest.raises(ConnectionError):
        await RestrictedSSH(scheduler).snapshot('u-rx', 'amd')


@pytest.mark.asyncio
async def test_snapshot_timeout_kills_and_reaps_ssh(scheduler, monkeypatch):
    events = []

    async def communicate():
        raise asyncio.TimeoutError

    async def wait():
        events.append('wait')

    async def spawn(*args, **kwargs):
        return SimpleNamespace(communicate=communicate, wait=wait, kill=lambda: events.append('kill'))

    monkeypatch.setattr(asyncio, 'create_subprocess_exec', spawn)
    with pytest.raises(asyncio.TimeoutError):
        await RestrictedSSH(scheduler).snapshot('u-rx', 'amd')
    assert events == ['kill', 'wait']
