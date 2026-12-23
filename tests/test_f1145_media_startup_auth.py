"""F-1145: media habilitada exige client_key_env no arranque do processo.

A checagem e' do CLI, nao do `from_dict`: a config pode ser construida sem ambiente para
testes e geracao de documentos, mas o servico nao pode subir com uma familia de rotas que
sempre exigiria a chave e cuja variavel nao existe (ou esta' vazia).
"""
from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from pool_proxy import cli

pytestmark = pytest.mark.fast


def settings(enabled: bool, env: str = "") -> SimpleNamespace:
    return SimpleNamespace(media=SimpleNamespace(enabled=enabled), client_key_env=env)


def test_media_desligada_nao_exige_chave():
    cli.require_media_client_key(settings(False), {})
    cli.require_media_client_key(settings(False, "POOL_CLIENT_KEY"), {})


def test_media_ligada_sem_nome_de_variavel():
    with pytest.raises(cli.MediaAuthConfigError) as exc:
        cli.require_media_client_key(settings(True), {})
    assert "settings.client_key_env" in str(exc.value)


@pytest.mark.parametrize("valor", [None, "", "   ", "\t\n"])
def test_media_ligada_com_variavel_ausente_ou_vazia(valor):
    ambiente = {} if valor is None else {"POOL_CLIENT_KEY": valor}
    with pytest.raises(cli.MediaAuthConfigError) as exc:
        cli.require_media_client_key(settings(True, "POOL_CLIENT_KEY"), ambiente)
    assert "POOL_CLIENT_KEY" in str(exc.value)


def test_media_ligada_com_valor_presente():
    cli.require_media_client_key(
        settings(True, "POOL_CLIENT_KEY"), {"POOL_CLIENT_KEY": "segredo"})


def test_ambiente_injetado_nao_le_os_env_reais(monkeypatch):
    monkeypatch.setenv("POOL_CLIENT_KEY", "valor-real")
    with pytest.raises(cli.MediaAuthConfigError):
        cli.require_media_client_key(settings(True, "POOL_CLIENT_KEY"), {})


def test_cli_recusa_subir_com_exit_5_antes_do_guard(tmp_path, monkeypatch, capsys):
    cfg = SimpleNamespace(settings=settings(True))
    monkeypatch.setattr(cli.cfgmod, "load", lambda path: cfg)

    def recusa(settings):
        assert settings is cfg.settings
        raise cli.MediaAuthConfigError("settings.media.enabled requires settings.client_key_env")

    monkeypatch.setattr(cli, "require_media_client_key", recusa)

    def guard_nao_devia(*args, **kwargs):
        raise AssertionError("o guard foi adquirido antes da validacao de media")

    monkeypatch.setattr(cli.vault_guard, "acquire", guard_nao_devia)
    monkeypatch.setattr(sys, "argv", ["pool-proxy", "-c", str(tmp_path / "config.yaml")])

    with pytest.raises(SystemExit) as exc:
        cli.main()

    assert exc.value.code == cli.EXIT_MEDIA_AUTH == 5
    assert "settings.media.enabled requires settings.client_key_env" in capsys.readouterr().err
