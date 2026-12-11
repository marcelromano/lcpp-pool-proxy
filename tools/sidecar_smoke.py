#!/usr/bin/env python3
"""Planeja (offline) ou exercita (janela autorizada no control-host) o atuador dos sidecars."""
from __future__ import annotations

import argparse
import os
import signal
import re
import socket
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

POOL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(POOL))
from pool_proxy.config import load

KEY = '/etc/pool-proxy/actuator_key'


@dataclass(frozen=True)
class Target:
    host: str
    unit: str
    command: tuple[str, ...]
    timeout: float

    def argv(self, action):
        return [token.replace('{host}', self.host).replace('{unit}', self.unit)
                .replace('{action}', action) for token in self.command]


def inventory(settings):
    base = settings.units.actuator
    targets = {}

    def add(host, unit, command, timeout):
        if not host or not unit:
            raise ValueError('sidecar habilitado sem host ou unit')
        # Deduplique o mesmo transporte/unit; caminhos diferentes precisam de provas diferentes.
        key = (host, unit, tuple(command))
        targets[key] = Target(*key, timeout)

    seen_units = set()
    for profile in (settings.stt.on_demand, *settings.stt.backup):
        if profile.unit not in seen_units and profile.enabled:
            add(profile.host, profile.service, base.command, 5)
        seen_units.add(profile.unit)
    embed = settings.embed.on_demand
    for profile in (embed, embed.fallback):
        if profile is not None and profile.enabled:
            add(profile.host, profile.service, base.command, 5)
    media = settings.media
    if media.enabled:
        for backend in media.backends.values():
            if not backend.always_on:
                add(backend.host, backend.unit, media.command, media.action_timeout_s)
    if not targets:
        raise ValueError('nenhum sidecar atuado na config; confira se é a config efetiva')
    return list(targets.values())


def verify_transport(target):
    cmd = target.command
    if (not cmd or cmd[0] != 'ssh' or cmd[-4:] != ('{host}', 'unit', '{action}', '{unit}')
            or [cmd[i + 1] for i, token in enumerate(cmd[:-1]) if token == '-i'] != [KEY]
            or not all(option in cmd for option in ('IdentitiesOnly=yes', 'BatchMode=yes',
                                                     'StrictHostKeyChecking=yes'))):
        raise ValueError(f'{target.host}/{target.unit}: argv não fixa chave e política SSH do atuador')


def ssh_argv(target, action):
    argv = target.argv(action)
    # Conexão nova e só publickey: um socket compartilhado esconderia a autenticação.
    return [argv[0], "-S", "none", "-o", "PreferredAuthentications=publickey", *argv[1:]]


def verify_effective_identity(target):
    argv = ssh_argv(target, "status")[:-3]
    result = subprocess.run([argv[0], "-G", *argv[1:]], capture_output=True, text=True,
                            errors="replace", timeout=target.timeout, check=False)
    identities = [line.split(maxsplit=1)[1] for line in result.stdout.splitlines()
                  if line.startswith("identityfile ")]
    if result.returncode or identities != [KEY]:
        raise RuntimeError(f"{target.host}/{target.unit}: SSH efetivo não tem exclusivamente a chave do atuador")


def invoke(target, action):
    return subprocess.run(ssh_argv(target, action), capture_output=True, text=True, errors="replace",
                          timeout=target.timeout, check=False)


def state(target, run):
    result = run(target, 'status')
    # `is-active --quiet` sozinho confunde failed e inactive (rc=3).
    if re.search(r'^\s*Loaded: loaded\s', result.stdout, re.M):
        if result.returncode == 0 and re.search(r'^\s*Active: active\s', result.stdout, re.M):
            return 'active'
        if result.returncode == 3 and re.search(r'^\s*Active: inactive\s', result.stdout, re.M):
            return 'inactive'
    raise RuntimeError(f'{target.host}/{target.unit} status: rc={result.returncode} ou estado não estável')


def change(target, action, run):
    result = run(target, action)
    print(f'{target.host}/{target.unit} {action} rc={result.returncode}', flush=True)
    if result.returncode:
        raise RuntimeError(f'{target.host}/{target.unit} {action}: rc={result.returncode}')
    expected = 'active' if action == 'start' else 'inactive'
    if state(target, run) != expected:
        raise RuntimeError(f'{target.host}/{target.unit} {action}: esperado {expected}')


def smoke(targets, run=invoke):
    # Nenhuma ação se alguma unit não puder ser inspecionada, inclusive SSH 255.
    initial = [(target, state(target, run)) for target in targets]
    for target, before in initial:
        first, restore = ('stop', 'start') if before == 'active' else ('start', 'stop')
        if state(target, run) != before:
            raise RuntimeError(f'{target.host}/{target.unit}: estado mudou desde o preflight')
        try:
            change(target, first, run)
        finally:
            # Até timeout/erro no primeiro comando pode ter aplicado a ação remotamente.
            try:
                change(target, restore, run)
            except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
                raise RuntimeError(f'RESTORE FALHOU ({before} esperado): {exc}') from exc


def interrupted(_signum, _frame):
    raise KeyboardInterrupt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, help='config efetiva/candidata do deploy')
    parser.add_argument('--execute', action='store_true', help='somente em janela autorizada e drenada')
    args = parser.parse_args()
    try:
        targets = inventory(load(args.config).settings)
        for target in targets:
            print(f'{target.host}\t{target.unit}', flush=True)
            verify_transport(target)
        if args.execute:
            import pwd  # Linux somente: nunca acionar de Windows
            if socket.gethostname().split('.')[0] != 'control-host' or pwd.getpwuid(os.geteuid()).pw_name != 'pool-proxy':
                raise ValueError('--execute exige control-host (control-host) como usuário pool-proxy')
            signal.signal(signal.SIGTERM, interrupted)
            for target in targets:
                verify_effective_identity(target)
            smoke(targets)
            print('PASS: stop/start e estado inicial restaurado em todos os alvos')
        else:
            print('PLANO: nenhuma conexão realizada')
    except KeyboardInterrupt:
        parser.exit(130, "sidecar-smoke: interrompido; confira o estado das units antes de reabrir\n")
    except (OSError, ValueError, RuntimeError, ImportError, subprocess.TimeoutExpired) as exc:
        parser.exit(1, f'sidecar-smoke: {exc}\n')


if __name__ == '__main__':
    main()
