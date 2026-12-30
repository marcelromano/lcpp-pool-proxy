from pathlib import Path
from runpy import run_path
from subprocess import CompletedProcess
from types import SimpleNamespace as NS

import pytest

sm = run_path(str(Path(__file__).resolve().parents[1] / 'tools' / 'sidecar_smoke.py'))
COMMAND = ('ssh', '-i', sm['KEY'], '-o', 'IdentitiesOnly=yes', '-o', 'BatchMode=yes',
           '-o', 'StrictHostKeyChecking=yes', '{host}', 'unit', '{action}', '{unit}')


def target(ct, unit):
    return sm['Target'](ct, unit, COMMAND, 5)


def profile(host, service, **kwargs):
    return NS(host=host, service=service, unit=host, enabled=True, **kwargs)


def test_f876b_inventory_stt_backup_cpu_e_media():
    settings = NS(units=NS(actuator=NS(command=COMMAND)),
                  stt=NS(on_demand=profile('backend-at', 'whisper'), backup=[profile('backend-e', 'whisper')]),
                  embed=NS(on_demand=profile('backend-at', 'embed', fallback=profile('backend-at', 'embed-cpu'))),
                  media=NS(enabled=True, action_timeout_s=90, command=COMMAND, backends={
                      'stt': NS(host='CT-ID', unit='stt', always_on=False),
                      'tts': NS(host='', unit='', always_on=True),
                  }))
    targets = sm['inventory'](settings)
    assert {(t.host, t.unit) for t in targets} == {
        ('backend-at', 'whisper'), ('backend-e', 'whisper'), ('backend-at', 'embed'), ('backend-at', 'embed-cpu'), ('CT-ID', 'stt')}
    for t in targets:
        sm['verify_transport'](t)
    with pytest.raises(ValueError, match='chave'):
        sm['verify_transport'](sm['Target']('CT-ID', 'stt', ('ssh',), 5))


def fake(states, denied=None, fails=None):
    actions = []

    def run(t, action):
        argv = t.argv(action)
        assert argv[-4:] == [t.host, 'unit', action, t.unit]
        assert argv[2] == sm['KEY']
        if t == denied:
            return CompletedProcess(argv, 255, '', 'Permission denied')
        if action == 'status':
            active = states[t]
            return CompletedProcess(argv, 0 if active else 3,
                                    f'   Loaded: loaded (/unit)\n   Active: {"active" if active else "inactive"} (dead)\n')
        actions.append((t.host, action))
        states[t] = action == 'start'
        return CompletedProcess(argv, 1 if (t, action) == fails else 0)

    return actions, run


def test_f876b_confirma_stop_start_e_restauracao_em_todos_os_hosts():
    a, b = target('backend-at', 'whisper'), target('CT-ID', 'stt')
    states = {a: True, b: False}
    actions, run = fake(states)
    sm['smoke']([a, b], run)
    assert actions == [('backend-at', 'stop'), ('backend-at', 'start'), ('CT-ID', 'start'), ('CT-ID', 'stop')]
    assert states == {a: True, b: False}


def test_f876b_rc255_bloqueia_todas_as_mutacoes():
    a, b = target('backend-at', 'whisper'), target('CT-ID', 'stt')
    actions, run = fake({a: True, b: False}, denied=b)
    with pytest.raises(RuntimeError, match='CT-ID/stt.*rc=255'):
        sm['smoke']([a, b], run)
    assert not actions


def test_f876b_tenta_restaurar_mesmo_com_falha_apos_mudar_estado():
    a = target('CT-ID', 'stt')
    states = {a: False}
    actions, run = fake(states, fails=(a, 'start'))
    with pytest.raises(RuntimeError, match='start: rc=1'):
        sm['smoke']([a], run)
    assert actions == [('CT-ID', 'start'), ('CT-ID', 'stop')]
    assert not states[a]


def test_f876b_rejeita_identidade_adicional_e_nao_reusa_socket(monkeypatch):
    t = target('CT-ID', 'stt')

    def ssh_config(argv, **kwargs):
        assert argv[:6] == ['ssh', '-G', '-S', 'none', '-o', 'PreferredAuthentications=publickey']
        assert argv[-1] == 'CT-ID'
        return CompletedProcess(argv, 0, f'identityfile {sm["KEY"]}\nidentityfile /other\n', '')

    monkeypatch.setattr('subprocess.run', ssh_config)
    with pytest.raises(RuntimeError, match='exclusivamente'):
        sm['verify_effective_identity'](t)
