"""F-399 (t2518) — o diretorio do tier FRIO do cofre tambem tem um dono vivo por vez.

A t2514/F-238 fechou o buraco do tmpfs (`handoff_source_dir`/`handoff_target_dir`): duas
instancias no mesmo diretorio apagavam os snapshots uma da outra no `prune_orphan_snapshots`.
O plugin do tier frio (t2503/F-298) abriu o **mesmo tipo** de buraco num segundo namespace:
`/kvslots-cold/vault/<geracao>/state.bin` — o TTL de uma instancia (`ColdVault.expire`)
apaga as geracoes que a outra escreveu, e o `recover` de uma pode quarentenar o ledger da
outra.

Aqui a regra e' a mesma e no mesmo lugar (`pool_proxy/vault_guard.py`): o boot trava o
diretorio frio declarado em `units.scheduler.vault.cold.dir` **quando a flag do plugin esta'
ligada**. Desligado, o guard nao cria nem toca o caminho (o `/kvslots-cold` e' do host).
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, os.path.dirname(__file__))

from conftest import make_cfg  # noqa: E402

from pool_proxy import vault_guard  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


@pytest.fixture(autouse=True)
def _owner_limpo():
    """Nada preso entre testes. O arquivo de dono mora DENTRO do diretorio (F-422/t2522):
    nao ha' mais env para trocar o diretorio do lock — um override criaria o risco de duas
    instancias olharem arquivos diferentes e nao se verem."""
    assert not hasattr(vault_guard, "OWNER_DIR_ENV")
    vault_guard.reset()
    yield
    vault_guard.reset()


def _cfg(tmp_path, *, cold_enabled=True, cold_dir=None, handoff=None):
    cold = {"enabled": cold_enabled, "dir": str(cold_dir or (tmp_path / "cold"))}
    settings = {"units": {"scheduler": {"vault": {"cold": cold}}}}
    if handoff:
        settings["handoff_source_dir"] = str(handoff)
        settings["handoff_target_dir"] = str(handoff)
    return make_cfg([{"name": "a", "url": "http://127.0.0.1:1"}], **settings)


def test_diretorio_frio_entra_na_lista_so_com_a_flag_ligada(tmp_path):
    """`_configured_dirs` e' o dono da lista: a flag decide se o caminho e' travado."""
    frio = tmp_path / "cold"
    ligado = vault_guard._configured_dirs(_cfg(tmp_path, cold_enabled=True, cold_dir=frio))
    assert [str(p) for p in ligado] == [str(frio)]

    desligado = vault_guard._configured_dirs(_cfg(tmp_path, cold_enabled=False, cold_dir=frio))
    assert desligado == [], desligado


def test_a_config_ja_proibe_o_frio_ser_o_proprio_cofre(tmp_path):
    """`cold.dir` == `handoff_target_dir` reprova na config (t2503); o guard trava os dois
    caminhos quando sao diferentes — a deducao de caminho igual continua valendo para a
    lista (dois `handoff_*_dir` iguais nao viram duas travas)."""
    cofre = tmp_path / "kvslots"
    with pytest.raises(ValueError, match="nao pode ser o diretorio do cofre"):
        _cfg(tmp_path, cold_enabled=True, cold_dir=cofre, handoff=cofre)
    dirs = vault_guard._configured_dirs(_cfg(tmp_path, cold_enabled=True, handoff=cofre))
    assert [str(p) for p in dirs] == [str(cofre), str(tmp_path / "cold")]


def test_acquire_trava_e_registra_o_diretorio_frio(tmp_path):
    """Com a flag ligada o boot trava o frio, cria o diretorio e deixa o dono legivel."""
    frio = tmp_path / "cold"
    guard = vault_guard.acquire(_cfg(tmp_path, cold_enabled=True, cold_dir=frio))
    try:
        assert guard.holds(frio)
        assert frio.is_dir()
        dono = vault_guard.read_owner(frio)
        assert dono["pid"] == os.getpid()
        assert dono["dir"] == str(frio)
        assert not vault_guard.dir_has_foreign_owner(frio)   # o dono somos nos
    finally:
        guard.close()
    assert not guard.holds(frio)


def test_outro_processo_vivo_ve_o_diretorio_frio_ocupado(tmp_path):
    """A direcao que importa: quem chega depois ve^ dono VIVO (nao um arquivo velho)."""
    frio = tmp_path / "cold"
    guard = vault_guard.acquire(_cfg(tmp_path, cold_enabled=True, cold_dir=frio))
    try:
        script = (
            "import sys, os\n"
            f"sys.path.insert(0, {str(ROOT)!r})\n"
            "from pool_proxy import vault_guard\n"
            f"print(vault_guard.dir_has_foreign_owner({str(frio)!r}))\n"
        )
        res = subprocess.run([sys.executable, "-c", script], cwd=str(ROOT), text=True,
                             capture_output=True, timeout=120)
        assert res.returncode == 0, res.stderr
        assert res.stdout.strip() == "True", res.stdout + res.stderr
    finally:
        guard.close()
    assert not vault_guard.dir_has_foreign_owner(frio)


def test_flag_desligada_nao_cria_o_diretorio_frio(tmp_path):
    """Guard nao e' efeito colateral: com o plugin off, o caminho nem e' criado."""
    frio = tmp_path / "cold"
    guard = vault_guard.acquire(_cfg(tmp_path, cold_enabled=False, cold_dir=frio))
    try:
        assert not guard.active or not guard.holds(frio)
        assert not frio.exists()
    finally:
        guard.close()


_CONFLITO = r"""
import sys
__ROOT__, __FRIO__ = sys.argv[1], sys.argv[2]
sys.path.insert(0, __ROOT__)
from conftest import make_cfg
from pool_proxy import vault_guard

cfg = make_cfg([{"name": "a", "url": "http://127.0.0.1:1"}],
               units={"scheduler": {"vault": {"cold": {"enabled": True,
                                                      "dir": __FRIO__}}}})
try:
    vault_guard.acquire(cfg)
except vault_guard.VaultOwnerConflict as exc:
    print("CONFLITO", exc.owner.get("pid"), str(exc.directory))
else:
    print("SEM-CONFLITO")
"""


def test_conflito_no_frio_derruba_o_boot_e_nomeia_o_diretorio(tmp_path):
    """Outra instancia viva no mesmo frio: `VaultOwnerConflict` com o caminho na mensagem."""
    frio = tmp_path / "cold"
    primeira = vault_guard.acquire(_cfg(tmp_path, cold_enabled=True, cold_dir=frio))
    try:
        env = {**os.environ, "PYTHONPATH": str(ROOT) + os.pathsep + str(HERE)}
        res = subprocess.run([sys.executable, "-c", _CONFLITO, str(ROOT), str(frio)],
                             cwd=str(ROOT), text=True, capture_output=True,
                             timeout=120, env=env)
        assert res.returncode == 0, res.stderr
        assert res.stdout.startswith("CONFLITO"), res.stdout + res.stderr
        assert str(frio) in res.stdout
    finally:
        primeira.close()
    # liberado o dono, a segunda entra
    segunda = vault_guard.acquire(_cfg(tmp_path, cold_enabled=True, cold_dir=frio))
    try:
        assert segunda.holds(frio)
    finally:
        segunda.close()
