"""F-238/t2514 — o tmpfs do cofre tem UM dono vivo por vez (2a instancia nao sobe).

O incidente do t2487 §7 (e o da t1795 antes, sem registro): a segunda instancia do pool-proxy
(staging/medicao em porta propria) herda `settings.handoff_source_dir`/`handoff_target_dir`
da config viva; o `sweep_vault` -> `prune_orphan_snapshots` dela apaga todo `unit-*.bin` que
o indice DELA nao cita — 19 snapshots de producao apagados no primeiro ciclo.

A guarda e' uma trava de SO (`flock`/`msvcrt.locking`) num **dotfile dentro** do diretorio
que ela protege (`.pool-owner.lock`, F-422/t2522): o SO solta na morte do processo, entao
arquivo velho de um boot anterior nao vira falso positivo, e a poda/contagem de bytes do
cofre ignoram o arquivo. Duas instancias no mesmo diretorio: a segunda falha alto
(`cli.main` sai com rc 3) em vez de virar um segundo dono silencioso.
"""
from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from pool_proxy import vault_guard


@pytest.fixture(autouse=True)
def _limpa():
    vault_guard.reset()
    yield
    vault_guard.reset()


def _cfg(tmp_path: Path, source: str = "", target: str = "") -> SimpleNamespace:
    return SimpleNamespace(settings=SimpleNamespace(handoff_source_dir=source,
                                                    handoff_target_dir=target))


def _segunda_instancia(cofre: Path, state_dir: Path):
    """Roda `vault_guard.acquire` em OUTRO processo (a trava do SO e' entre processos)."""
    import subprocess
    import sys

    raiz = str(Path(__file__).resolve().parents[1])
    linhas = [
        "import sys",
        f"sys.path.insert(0, {raiz!r})",
        "from types import SimpleNamespace",
        "from pool_proxy import vault_guard",
        "cfg = SimpleNamespace(settings=SimpleNamespace(",
        f"    handoff_source_dir={str(cofre)!r}, handoff_target_dir={str(cofre)!r}))",
        "try:",
        f"    vault_guard.acquire(cfg, instance='staging', state_dir={str(state_dir)!r})",
        "except vault_guard.VaultOwnerConflict as exc:",
        "    print('CONFLICT', exc.directory, exc.owner.get('instance'),",
        "          exc.owner.get('state_dir'))",
        "    raise SystemExit(vault_guard.EXIT_OWNER_CONFLICT)",
        "print('ACQUIRED')",
    ]
    return subprocess.run([sys.executable, "-c", chr(10).join(linhas)],
                          capture_output=True, text=True, timeout=120)


def test_duas_instancias_no_mesmo_diretorio_a_segunda_nao_sobe(tmp_path):
    cofre = tmp_path / "kvslots" / "handoff"
    primeiro = vault_guard.acquire(_cfg(tmp_path, str(cofre), str(cofre)),
                                   instance="producao", state_dir="/var/lib/pool-proxy")
    try:
        assert primeiro.active is True
        assert primeiro.holds(cofre) is True
        registro = vault_guard.read_owner(cofre)
        assert registro["instance"] == "producao"
        assert registro["state_dir"] == "/var/lib/pool-proxy"
        assert registro["pid"] == os.getpid()

        saida = _segunda_instancia(cofre, tmp_path / "state")
        assert saida.returncode == vault_guard.EXIT_OWNER_CONFLICT == 3, saida
        # a mensagem diz ONDE, QUEM e O QUE FAZER (era o que faltava para o staging nao
        # repetir o incidente: o diretorio e o dono, nao so' "em uso")
        assert "CONFLICT" in saida.stdout
        assert "producao" in saida.stdout and "/var/lib/pool-proxy" in saida.stdout
        assert str(cofre) in saida.stdout
        assert "cofre" in saida.stderr and "handoff_source_dir" in saida.stderr
        assert "ja' tem um dono VIVO" in saida.stderr
    finally:
        primeiro.close()

    # restart legitimo: a trava morreu com o `close` (o SO faz isso em crash tambem)
    segundo = vault_guard.acquire(_cfg(tmp_path, str(cofre)), instance="restart",
                                  state_dir=str(tmp_path / "state2"))
    try:
        assert segundo.holds(cofre)
        assert vault_guard.read_owner(cofre)["instance"] == "restart"
    finally:
        segundo.close()


def test_diretorios_isolados_nao_brigam(tmp_path):
    a = tmp_path / "a" / "handoff"
    b = tmp_path / "b" / "handoff"
    cfg_a = _cfg(tmp_path, str(a), str(a))
    cfg_b = _cfg(tmp_path, str(b), str(b))
    ga = vault_guard.acquire(cfg_a, instance="a")
    gb = vault_guard.acquire(cfg_b, instance="b")
    try:
        assert ga.holds(a) and gb.holds(b)
        assert not ga.holds(b) and not gb.holds(a)
        assert not vault_guard.dir_has_foreign_owner(a)      # somos nos
    finally:
        ga.close()
        gb.close()


def test_reacquire_do_mesmo_processo_nao_conflita(tmp_path):
    cofre = tmp_path / "handoff"
    g1 = vault_guard.acquire(_cfg(tmp_path, str(cofre)), instance="x")
    g2 = vault_guard.acquire(_cfg(tmp_path, str(cofre)), instance="x")
    try:
        assert g1.holds(cofre)
        assert not g2.active            # nada novo a travar: o `g1` ja' e' o dono
        assert vault_guard.dir_has_foreign_owner(cofre) is False
    finally:
        g1.close()
        g2.close()


def test_arquivo_de_dono_velho_nao_bloqueia(tmp_path):
    """Registro de um processo morto (trava do SO liberada) e' evidencia, nao autoridade."""
    cofre = tmp_path / "handoff"
    cofre.mkdir()
    caminho = vault_guard._owner_path(cofre)
    caminho.write_text('{"pid": 999999, "instance": "staging-morto"}', encoding="utf-8")
    guard = vault_guard.acquire(_cfg(tmp_path, str(cofre)), instance="novo")
    try:
        assert guard.holds(cofre)
        assert vault_guard.read_owner(cofre)["instance"] == "novo"
    finally:
        guard.close()


def test_config_sem_cofre_nao_trava_nada(tmp_path):
    guard = vault_guard.acquire(_cfg(tmp_path, "", ""))
    assert guard.active is False
    assert guard.info()["dirs"] == []


def test_trava_mora_dentro_do_cofre(tmp_path):
    """F-422/t2522: o arquivo de dono e' um dotfile DENTRO do diretorio do cofre.

    Fora dele (diretorio pai) a unit de producao nao consegue gravar — `/kvslots` e'
    `root:root 755` e so' `/kvslots/handoff` esta' nos `ReadWritePaths` —, e o guard
    degradava sem trava (deploy e5c0c99).
    """
    cofre = tmp_path / "kvslots" / "handoff"
    guard = vault_guard.acquire(_cfg(tmp_path, str(cofre)), instance="x")
    try:
        assert vault_guard._owner_path(cofre) == cofre / vault_guard.OWNER_FILE
        assert vault_guard._owner_path(cofre).parent == cofre
        assert list(cofre.iterdir()) == [cofre / vault_guard.OWNER_FILE]
        assert vault_guard.is_owner_file(vault_guard.OWNER_FILE) is True
    finally:
        guard.close()


def test_cli_sai_com_rc_3_quando_o_cofre_tem_dono(monkeypatch, tmp_path, capsys):
    """O boot do servico (`cli.main`) transforma o conflito em rc 3 — nada sobe."""
    from pool_proxy import cli

    cofre = tmp_path / "handoff"
    cofre.mkdir()
    fd = os.open(vault_guard._owner_path(cofre), os.O_RDWR | os.O_CREAT, 0o600)
    assert vault_guard._try_lock(fd) is True          # trava de outro dono vivo
    try:
        cfg = _cfg(tmp_path, str(cofre), str(cofre))
        cfg.settings.client_key_env = ""
        cfg.host, cfg.port = "127.0.0.1", 0
        monkeypatch.setattr(cli.cfgmod, "load", lambda _p: cfg)
        monkeypatch.setattr(cli, "build_parser", lambda: SimpleNamespace(
            parse_args=lambda: SimpleNamespace(config=str(tmp_path / "x.yaml"),
                                               host=None, port=None)))
        chamou = []
        monkeypatch.setattr(cli.web, "run_app", lambda *a, **k: chamou.append(a))
        with pytest.raises(SystemExit) as exc:
            cli.main()
        assert exc.value.code == vault_guard.EXIT_OWNER_CONFLICT == 3
        assert chamou == []            # o servidor nem chegou a subir
    finally:
        vault_guard._unlock(fd)
        os.close(fd)


def test_poda_de_orfaos_respeita_dono_estrangeiro(tmp_path, caplog):
    """`prune_orphan_snapshots` nao apaga o cofre de outro processo vivo (defesa em 2o nivel)."""
    from test_t2155_vault import _files, _make

    cofre = tmp_path / "handoff"
    cofre.mkdir()
    orfao = cofre / "unit-rtx3090-27b-0-producao.bin"
    orfao.write_bytes(b"x" * 128)
    sched, _park, _clock, _cfg = _make(cofre, vault={"ttl_s": 0, "max_bytes": 0})

    # a trava do dono do cofre presa por OUTRO handle = o que um staging vivo faria
    fd = os.open(vault_guard._owner_path(cofre), os.O_RDWR | os.O_CREAT, 0o600)
    try:
        assert vault_guard._try_lock(fd) is True
        assert vault_guard.dir_has_foreign_owner(cofre) is True
        assert sched.prune_orphan_snapshots(grace_s=0) == 0
        assert orfao.exists()
        assert "outro dono VIVO" in caplog.text
    finally:
        vault_guard._unlock(fd)
        os.close(fd)

    # sem dono estrangeiro, a mesma varredura poda o orfao (comportamento de sempre) e o
    # arquivo de dono CONTINUA la' (t2522: a poda nunca toca o `.pool-owner.lock`)
    assert vault_guard.dir_has_foreign_owner(cofre) is False
    assert sched.prune_orphan_snapshots(grace_s=0) == 1
    assert _files(cofre) == {vault_guard.OWNER_FILE}
