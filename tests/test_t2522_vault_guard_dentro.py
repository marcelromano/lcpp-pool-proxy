"""F-422/t2522 — o lock do guard mora DENTRO do cofre (o pai, em producao, nao e' gravavel).

O achado do deploy e5c0c99 (01/12): `vault_guard: nao abri
/kvslots/handoff-<hash>.pool-owner.lock (OSError); diretorio fica sem trava`. A trava do
F-238 (t2514) ficava no diretorio **pai** do cofre, e no host de producao esse pai e'
`/kvslots` (`root:root 755`, fora dos `ReadWritePaths` da unit: `User=pool-proxy`,
`ProtectSystem=strict`, `ReadWritePaths=/kvslots-cold -/kvslots/handoff
/var/lib/pool-proxy`). Resultado: o `os.open(O_CREAT)` dava `EACCES`, o guard degradava (o
pool continua servindo, por desenho) e a protecao ficava **inativa justamente no host que
ela protege** — sem nada no `/stats` dizendo isso.

O que este arquivo fixa:

1. o arquivo de dono e' `<dir>/.pool-owner.lock`, DENTRO do diretorio do cofre (e do
   `vault.cold.dir`), onde a unit tem escrita (`/kvslots/handoff` e' `root:kvslots 2770`);
2. o mesmo cenario de permissoes de producao (pai sem escrita, cofre gravavel) trava de
   verdade e a 2a instancia sai com rc 3;
3. sem escrita no proprio cofre o guard **degrada com motivo**: WARNING no journal e
   `/stats.scheduler.vault.guard` = `inativo` + `guard: inativo (…)`, sem abrir journal;
4. poda de orfaos, contagem de bytes, indice duravel e reconciliacao do tier frio **ignoram**
   o dotfile (apaga-lo nao soltaria a trava aberta, mas deixaria a proxima instancia criar
   um arquivo novo no mesmo caminho e virar um segundo dono).
"""
from __future__ import annotations

import errno
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.dirname(__file__))

from test_t2155_vault import _files, _make, _put_snapshot  # noqa: E402

from pool_proxy import vault_guard  # noqa: E402
from pool_proxy.kv import snapshot as snaps  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

#: `chmod` so' vale no POSIX; como root o proprio dono ignora as permissoes (o cenario de
#: producao e' `User=pool-proxy`, um usuario sem privilegio).
POSIX = pytest.mark.skipif(os.name != "posix", reason="permissoes de diretorio sao POSIX")
POSIX_NAO_ROOT = pytest.mark.skipif(
    os.name != "posix" or getattr(os, "geteuid", lambda: 1)() == 0,
    reason="como root o cenario de 'sem permissao de escrita' nao existe",
)


@pytest.fixture(autouse=True)
def _limpo():
    vault_guard.reset()
    yield
    vault_guard.reset()


def _cfg(cofre: Path, *, cold: str = "") -> SimpleNamespace:
    settings = SimpleNamespace(handoff_source_dir=str(cofre),
                               handoff_target_dir=str(cofre))
    if cold:
        settings.units = SimpleNamespace(scheduler=SimpleNamespace(
            vault=SimpleNamespace(cold=SimpleNamespace(enabled=True, dir=cold))))
    return SimpleNamespace(settings=settings)


def _segunda_instancia(cofre: Path, state_dir: Path) -> subprocess.CompletedProcess:
    """`vault_guard.acquire` em OUTRO processo (a trava do SO e' entre processos)."""
    linhas = [
        "import sys",
        f"sys.path.insert(0, {str(ROOT)!r})",
        "from types import SimpleNamespace",
        "from pool_proxy import vault_guard",
        "cfg = SimpleNamespace(settings=SimpleNamespace(",
        f"    handoff_source_dir={str(cofre)!r}, handoff_target_dir={str(cofre)!r}))",
        "try:",
        f"    vault_guard.acquire(cfg, instance='staging', state_dir={str(state_dir)!r})",
        "except vault_guard.VaultOwnerConflict as exc:",
        "    print('CONFLICT', exc.directory)",
        "    raise SystemExit(vault_guard.EXIT_OWNER_CONFLICT)",
        "print('ACQUIRED')",
    ]
    return subprocess.run([sys.executable, "-c", chr(10).join(linhas)],
                          capture_output=True, text=True, timeout=120)


# ------------------------------------------------------------------ 1. onde o lock mora
def test_o_arquivo_de_dono_mora_dentro_do_cofre(tmp_path):
    """A regra do F-422: `<dir>/.pool-owner.lock`, um dotfile do proprio diretorio."""
    cofre = tmp_path / "kvslots" / "handoff"
    guard = vault_guard.acquire(_cfg(cofre), instance="producao")
    try:
        assert vault_guard._owner_path(cofre) == cofre / vault_guard.OWNER_FILE
        assert (cofre / vault_guard.OWNER_FILE).is_file()
        assert guard.holds(cofre) is True
        assert vault_guard.read_owner(cofre)["instance"] == "producao"
    finally:
        guard.close()


def test_o_dotfile_nunca_entra_no_namespace_unit(tmp_path):
    """Se o nome mudar, tem de continuar sendo NAO-snapshot (poda e bytes nao o veem)."""
    nome = vault_guard.OWNER_FILE
    assert vault_guard.is_owner_file(nome) is True
    assert vault_guard.is_owner_file("unit-x-0-abc.bin") is False
    assert snaps.is_vault_snapshot_name(nome) is False
    assert snaps.base_name(nome).startswith("unit-") is False
    # sidecar do arquivo de dono tambem nao e' snapshot (familia do cofre e' `unit-*`)
    for membro in (nome, nome + ".dft"):
        assert snaps.is_vault_snapshot_name(membro) is False


# ------------------------------------------------- 2. permissoes de producao (POSIX)
@POSIX_NAO_ROOT
def test_permissoes_de_producao_travam_com_o_pai_sem_escrita(tmp_path):
    """`/kvslots` (pai) sem escrita + `/kvslots/handoff` do usuario: o guard trava.

    Era exatamente esta combinacao que deixava o guard inativo em producao: o arquivo de
    dono no pai nao abria; dentro do cofre abre.
    """
    pai = tmp_path / "kvslots"
    cofre = pai / "handoff"
    cofre.mkdir(parents=True)
    os.chmod(pai, 0o555)                      # analogo de root:root 755 lido por nao-dono
    os.chmod(cofre, 0o770)                    # analogo de root:kvslots 2770
    try:
        # prova de que o cenario reproduz producao: criar arquivo NO PAI falha
        with pytest.raises(PermissionError):
            (pai / "handoff-abc.pool-owner.lock").write_text("{}")
        before = vault_guard._owner_path(cofre).parent
        guard = vault_guard.acquire(_cfg(cofre), instance="producao")
        try:
            assert before == cofre                          # dentro, nao no pai
            assert guard.active is True and guard.holds(cofre)
            assert (cofre / vault_guard.OWNER_FILE).is_file()
            estado = vault_guard.status()
            assert estado["state"] == "ativo"
            assert estado["line"] == "guard: ativo"
            assert estado["dirs"][0]["held"] is True
            # 2a instancia no mesmo cofre: rc 3 (a trava e' do SO, entre processos)
            saida = _segunda_instancia(cofre, tmp_path / "state")
            assert saida.returncode == vault_guard.EXIT_OWNER_CONFLICT == 3, saida
            assert "CONFLICT" in saida.stdout
            assert str(cofre) in saida.stderr and "ja' tem um dono VIVO" in saida.stderr
        finally:
            guard.close()
        # restart legitimo: a trava morreu com o close e o mesmo cofre aceita o novo dono
        segundo = vault_guard.acquire(_cfg(cofre), instance="restart")
        try:
            assert segundo.holds(cofre)
        finally:
            segundo.close()
    finally:
        os.chmod(pai, 0o755)
        os.chmod(cofre, 0o755)


@POSIX_NAO_ROOT
def test_cofre_sem_escrita_degrada_com_motivo_e_stats(tmp_path, caplog):
    """Sem escrita no proprio cofre o pool sobe, mas o `/stats` diz que o guard esta' inativo."""
    cofre = tmp_path / "kvslots" / "handoff"
    cofre.mkdir(parents=True)
    os.chmod(cofre, 0o555)
    try:
        sched, _park, _clock, _cfg_ = _make(cofre, vault={"ttl_s": 0, "max_bytes": 0})
        with caplog.at_level("WARNING", logger="pool_proxy.vault_guard"):
            guard = vault_guard.acquire(_cfg(cofre), instance="producao")
        try:
            assert guard.active is False
            assert "SEM TRAVA" in caplog.text
            assert "sem permissao de escrita" in caplog.text      # motivo, nao so' OSError
            assert "INATIVO" in caplog.text
            bloco = sched.snapshot()["vault"]["guard"]
            assert bloco["state"] == "inativo"
            assert "sem permissao de escrita" in bloco["reason"]
            assert bloco["line"].startswith("guard: inativo (")
            assert bloco["dirs"][0]["lock"] == str(cofre / vault_guard.OWNER_FILE)
            assert bloco["dirs"][0]["held"] is False
            # o pool continua servindo o `/stats` (degradar nunca derruba o pool)
            assert sched.prune_orphan_snapshots(grace_s=0) == 0
        finally:
            guard.close()
    finally:
        os.chmod(cofre, 0o755)


# ------------------------------------- 3. degradacao visivel sem depender de chmod
def test_degradacao_aparece_no_stats_com_motivo(tmp_path, monkeypatch, caplog):
    """Mesma exigencia do teste POSIX, reproduzivel em qualquer plataforma.

    `os.open` do arquivo de dono negado (o `EACCES` de producao): o boot segue, o journal
    tem WARNING com o motivo e o `/stats.scheduler.vault.guard` responde `inativo` + frase.
    """
    cofre = tmp_path / "kvslots" / "handoff"
    real_open = os.open

    def _open_negado(path, *args, **kwargs):
        if str(path).endswith(vault_guard.OWNER_FILE):
            raise PermissionError(errno.EACCES, "Permission denied", str(path))
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(os, "open", _open_negado)
    sched, _park, _clock, _cfg_ = _make(cofre, vault={"ttl_s": 0, "max_bytes": 0})
    with caplog.at_level("WARNING", logger="pool_proxy.vault_guard"):
        guard = vault_guard.acquire(_cfg(cofre), instance="producao")
    try:
        assert guard.active is False
        assert "vault_guard: cofre" in caplog.text and "sem permissao de escrita" in caplog.text
        assert "guard INATIVO" in caplog.text
        bloco = sched.snapshot()["vault"]["guard"]
        assert bloco["state"] == "inativo"
        assert "sem permissao de escrita" in bloco["reason"]
        assert bloco["line"] == f"guard: inativo ({bloco['reason']})"
        assert "sem permissao de escrita" in bloco["line"]
    finally:
        guard.close()
    monkeypatch.undo()
    # liberado o `os.open`, o mesmo diretorio trava e o `/stats` volta a dizer `ativo`
    guard = vault_guard.acquire(_cfg(cofre), instance="producao")
    try:
        bloco = sched.snapshot()["vault"]["guard"]
        assert bloco["state"] == "ativo" and bloco["reason"] == ""
        assert bloco["line"] == "guard: ativo"
    finally:
        guard.close()


def test_stats_sem_cofre_e_com_guard_desligado(tmp_path):
    """`ativo`/`inativo` sempre com motivo: pool sem cofre e `POOL_VAULT_OWNER=0`."""
    vazio = SimpleNamespace(settings=SimpleNamespace(handoff_source_dir="",
                                                     handoff_target_dir=""))
    guard = vault_guard.acquire(vazio)
    try:
        bloco = vault_guard.status()
        assert bloco["state"] == "inativo"
        assert "sem cofre configurado" in bloco["reason"]
        assert bloco["line"] == f"guard: inativo ({bloco['reason']})"
    finally:
        guard.close()
    vault_guard.disable("POOL_VAULT_OWNER=0")
    bloco = vault_guard.status()
    assert bloco["state"] == "inativo"
    assert "POOL_VAULT_OWNER=0" in bloco["reason"]


def test_cli_com_o_guard_desligado_diz_o_motivo_no_stats(tmp_path, monkeypatch):
    """`POOL_VAULT_OWNER=0`: o pool sobe sem trava e o `/stats` diz o motivo, nao "ativo"."""
    from pool_proxy import cli

    cofre = tmp_path / "kvslots" / "handoff"
    cofre.mkdir(parents=True)
    cfg = SimpleNamespace(settings=SimpleNamespace(handoff_source_dir=str(cofre),
                                                  handoff_target_dir=str(cofre),
                                                  client_key_env=""),
                          host="127.0.0.1", port=0)
    monkeypatch.setenv("POOL_VAULT_OWNER", "0")
    monkeypatch.setattr(cli.cfgmod, "load", lambda _p: cfg)
    monkeypatch.setattr(cli, "build_parser", lambda: SimpleNamespace(
        parse_args=lambda: SimpleNamespace(config=str(tmp_path / "x.yaml"),
                                           host=None, port=None)))

    class FakeApp:
        def __init__(self, *_a, **_k) -> None:
            pass

        def build(self):
            return object()

    subiu = []
    monkeypatch.setattr(cli, "App", FakeApp)
    monkeypatch.setattr(cli.web, "run_app", lambda *a, **k: subiu.append(a))
    cli.main()
    assert subiu                                    # o servidor subiu (nao e' rc 3)
    estado = vault_guard.status()
    assert estado["state"] == "inativo"
    assert "POOL_VAULT_OWNER=0" in estado["reason"]
    assert not (cofre / vault_guard.OWNER_FILE).exists()   # desligado = nao cria nada


# ------------------------------- 4. poda/bytes/indice/reconciliacao ignoram o dotfile
def test_poda_e_contagem_de_bytes_ignoram_o_arquivo_de_dono(tmp_path):
    cofre = tmp_path / "kvslots" / "handoff"
    sched, _park, _clock, _cfg_ = _make(cofre, vault={"ttl_s": 0, "max_bytes": 0})
    guard = vault_guard.acquire(_cfg(cofre), instance="producao")
    try:
        owner_path = cofre / vault_guard.OWNER_FILE
        assert owner_path.is_file()
        _put_snapshot(cofre, sched, "s1", size=1024)
        assert sched.vault_bytes() == 1024                # o dono nao entra na conta
        orfao = cofre / "unit-backend-bi.bin"
        orfao.write_bytes(b"x" * 64)
        # mtime no passado: com grace_s=0 a poda compara mtime com o relógio, e sob carga
        # (gate em paralelo) / granularidade do FS o órfão recém-escrito podia parecer "novo".
        velho = time.time() - 3600
        os.utime(orfao, (velho, velho))
        assert sched.prune_orphan_snapshots(grace_s=0) == 1
        assert not orfao.exists()                         # orfao sai...
        assert owner_path.is_file()                             # ...e o arquivo de dono fica
        assert _files(cofre) == {vault_guard.OWNER_FILE, "unit-backend-bn.bin"}
        assert sched.vault_bytes() == 1024
        assert sched.snapshot()["vault"]["snapshots"] == 1
    finally:
        guard.close()


def test_reconciliacao_do_frio_preserva_o_arquivo_de_dono(tmp_path):
    """`ColdVault.recover` (boot do tier frio) nao trata o dotfile como lixo nem orfao."""
    from pool_proxy.config.schema import VaultColdCfg
    from pool_proxy.vaultcold import ColdVault

    frio = tmp_path / "kvslots-cold" / "vault"
    frio.mkdir(parents=True)
    guard = vault_guard.acquire(_cfg(tmp_path / "handoff", cold=str(frio)))
    try:
        owner_path = frio / vault_guard.OWNER_FILE
        assert owner_path.is_file()
        cold = ColdVault(VaultColdCfg(enabled=True, dir=str(frio)), str(tmp_path / "hot"))
        cold.recover()
        assert owner_path.is_file()                             # nem apagado, nem "orfao"
        assert cold.stats()["generations"] == 0
        assert cold.stats()["bytes"] == 0                 # o dono nao e' geracao fria
        assert guard.holds(frio) is True
    finally:
        guard.close()
