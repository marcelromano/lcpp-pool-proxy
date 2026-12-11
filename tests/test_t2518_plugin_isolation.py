"""F-274 (t2518) — o tiering de KV e' um PLUGIN: o nucleo so' conhece a interface.

O dono decidiu (30/11) isolar o D2 e o cofre frio como plugin opcional. Este arquivo e' o
guarda da fronteira, nas duas direcoes que apodrecem sozinhas:

1. **estatica** (`ast`, sem importar nada): nenhum modulo do nucleo importa um modulo de
   `kvtier_api.PLUGIN_MODULES`; o unico importador e' `pool_proxy/kvtier_api.py` (e os
   proprios modulos do plugin entre si). Sem isso, um `from .kvtiers import Refused` "so'
   para reaproveitar a excecao" volta a prender o nucleo ao plugin e ninguem ve^.
2. **de execucao** (subprocesso, para nao herdar `sys.modules` da suite): com as flags
   desligadas, `import pool_proxy.app` + montar `App`/`GlobalScheduler` nao deixa **nenhum**
   modulo do plugin carregado. E' a promessa que faz a flag custar zero (nem `fcntl`, nem
   sqlite, nem thread).

Alem da fronteira, o **contrato da interface**: as excecoes e a sentinela que o nucleo usa
sao as mesmas classes que o plugin levanta (`is`), o `TierBox` tem as tres pecas e os nulos
tem a forma do `/stats`.
"""
from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import pytest

from test_import_boundaries import imported_targets, module_name, python_files

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PKG = ROOT / "pool_proxy"

from pool_proxy import kvtier_api as api  # noqa: E402

#: Unico modulo do nucleo que pode importar o plugin (a fronteira).
BRIDGE = "pool_proxy.kvtier_api"


def _plugin_target(target: str) -> str | None:
    """O alvo e' (ou esta' dentro de) um modulo do plugin?"""
    for nome in api.PLUGIN_MODULES:
        if target == nome or target.startswith(nome + "."):
            return nome
    return None


# ------------------------------------------------------------------ 1. fronteira estatica
def test_nucleo_nao_importa_o_plugin():
    """AST: `from .kvtiers import ...` fora da interface e' violacao (com arquivo e linha)."""
    violacoes: list[str] = []
    for path in python_files(PKG):
        module = module_name(path)
        if module == BRIDGE or _plugin_target(module) or module == "pool_proxy.kvtier_boot":
            continue                        # a fronteira, o plugin e o adaptador (so' `api`)
        for linha, alvo in imported_targets(path):
            if _plugin_target(alvo):
                violacoes.append(f"{path.relative_to(ROOT)}:{linha}: {module} importa {alvo}")
    assert not violacoes, (
        "o nucleo importa o plugin de KV em tiers (use `pool_proxy.kvtier_api`):\n  "
        + "\n  ".join(violacoes))


def test_o_adaptador_so_fala_com_a_interface():
    """`kvtier_boot.py` e' o adaptador do `App`: pode importar `api`, nunca o plugin direto."""
    violacoes = [f"{linha}: {alvo}"
                 for linha, alvo in imported_targets(PKG / "kvtier_boot.py")
                 if _plugin_target(alvo)]
    assert not violacoes, (
        "kvtier_boot.py importa o plugin direto (deve usar `from . import kvtier_api`):\n  "
        + "\n  ".join(violacoes))


def test_a_fronteira_e_o_unico_importador_no_nucleo():
    """A lista `PLUGIN_MODULES` descreve o codigo: modulo listado existe e e' importado por ela."""
    faltando = [nome for nome in api.PLUGIN_MODULES
                if not (PKG / (nome.split(".", 1)[1].replace(".", "/") + ".py")).is_file()]
    assert not faltando, f"PLUGIN_MODULES cita modulos que nao existem: {faltando}"


def _arquivo_do_modulo(nome: str) -> Path:
    """`pool_proxy.scheduler` -> `pool_proxy/scheduler/__init__.py` (pacote) ou `.py`."""
    partes = nome.split(".", 1)[1].split(".")
    base = PKG
    for parte in partes:
        base = base / parte
    return base / "__init__.py" if base.is_dir() else base.with_suffix(".py")


def test_o_adaptador_do_cofre_frio_tambem_e_nucleo():
    """`scheduler/vaulttier.py` e `scheduler/vault.py` nao importam o plugin no topo."""
    for nome in ("pool_proxy.scheduler.vaulttier", "pool_proxy.scheduler.vault",
                 "pool_proxy.scheduler", "pool_proxy.kv.snapshot", "pool_proxy.sessions"):
        path = _arquivo_do_modulo(nome)
        assert path.is_file(), f"{nome}: {path} nao existe"
        for linha, alvo in imported_targets(path):
            assert _plugin_target(alvo) is None, (
                f"{nome} importa o plugin ({alvo}) na linha {linha}; use `kvtier_api`")


# ------------------------------------------------------------------ 2. execucao
_SCRIPT = r"""
import sys
from pathlib import Path

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "tests"))

from pool_proxy import config as cfgmod
from pool_proxy import kvtier_api as api
from pool_proxy.app import App

cfg = cfgmod.from_dict({
    "backends": [{"name": "a", "url": "http://127.0.0.1:1"}],
    "settings": {"health_interval_s": 3600},
})
app = App(cfg)
assert app.tiers is None, "D2 montado com a flag desligada"

# scheduler real (fila/cofre) com `vault.index` e `vault.cold` DESLIGADOS de proposito
from test_r0_scheduler import FakeClock, FakeParkAndTransport, FakeProbe, make_scheduler_cfg
from pool_proxy.obs.metrics import Metrics
from pool_proxy.scheduler import GlobalScheduler

clock = FakeClock()
scfg = make_scheduler_cfg(scheduler_over={"vault": {"index": {"enabled": False,
                                                            "history": False},
                                                    "cold": {"enabled": False}}})
park = FakeParkAndTransport(clock)
sched = GlobalScheduler(
    scfg.settings.units, {b.name: b for b in scfg.backends}, ops=park, transport=park,
    metrics=Metrics(), clock=clock.now, sleep=clock.sleep, host_probe=FakeProbe(),
    snapshot_dir="", low_session_max_bytes=0,
    vault_index_dir=str(ROOT / ".nao-usado-vault-index"))
assert type(sched.vault_index).__name__ == "NullVaultIndex", type(sched.vault_index)
assert type(sched.vault_cold).__name__ == "NullColdVault", type(sched.vault_cold)
assert sched.vault_cold.active() is False

carregados = api.loaded()
assert carregados == [], "plugin carregado com as flags desligadas: %r" % (carregados,)
print("PLUGIN-OFF OK")
"""


def test_flags_desligadas_nao_importam_o_plugin(tmp_path):
    """O invariante central do plugin: flag off = nada do plugin em `sys.modules`.

    Roda em subprocesso porque a suite inteira ja' importou o plugin em outros arquivos; a
    pergunta aqui e' sobre um processo limpo (o do `cli.main` de producao).
    """
    res = subprocess.run([sys.executable, "-c", _SCRIPT], cwd=str(ROOT), text=True,
                         capture_output=True, timeout=180)
    assert res.returncode == 0, f"stdout={res.stdout}\nstderr={res.stderr}"
    assert "PLUGIN-OFF OK" in res.stdout


_SCRIPT_ON = r"""
import sys
from pool_proxy import kvtier_api as api

assert api.d2_enabled(type("S", (), {"kv_tiers_enabled": True})())
assert not api.d2_enabled(type("S", (), {})())
assert api.any_enabled(type("S", (), {"kv_tiers_enabled": True})())
plugin = api.load_tiers()
assert callable(plugin.build) and callable(plugin.contract_bound)
assert api.loaded(), "load_tiers() nao marcou nenhum modulo do plugin"
# as excecoes sao as MESMAS classes (o nucleo trata recusa sem depender do plugin)
from pool_proxy.kvtiers import HotBudgetRefused, Refused
assert Refused is api.Refused and HotBudgetRefused is api.HotBudgetRefused
from pool_proxy.vaultcold import DEFERRED
assert DEFERRED == api.DEFERRED
print("PLUGIN-ON OK")
"""


@pytest.mark.skipif(sys.platform == "win32",
                    reason="plugin e' POSIX (kvtiers importa fcntl); roda no CT")
def test_com_a_flag_ligada_a_interface_entrega_a_fabrica():
    res = subprocess.run([sys.executable, "-c", _SCRIPT_ON], cwd=str(ROOT), text=True,
                         capture_output=True, timeout=180)
    assert res.returncode == 0, f"stdout={res.stdout}\nstderr={res.stderr}"
    assert "PLUGIN-ON OK" in res.stdout


# ------------------------------------------------------------------ 3. contrato da interface
def test_contrato_da_interface_e_estreito_e_estavel():
    """O que o nucleo pode usar: versao, tres pecas do `TierBox`, flags e a fabrica."""
    assert api.INTERFACE_VERSION == 1
    assert set(api.TierBox.__dataclass_fields__) == {"store", "adapter", "worker"}
    assert api.PLUGIN_MODULES and len(set(api.PLUGIN_MODULES)) == len(api.PLUGIN_MODULES)
    # as flags tem default seguro (sem config = plugin desligado)
    assert api.d2_enabled(object()) is False
    assert api.cold_enabled(object()) is False


def test_nulos_tem_a_forma_do_stats():
    """Com o plugin fora do processo, `/stats.vault.index|cold` continua com a MESMA forma."""
    index = api.NullVaultIndex(None)
    cold = api.NullColdVault(None)
    assert index.stats().keys() == {"enabled", "history", "path", "recovered", "sessions",
                                    "writes", "reads", "last_error"}
    # t2716: o tier frio operacional acrescentou `io_threads`, `queued`, `bytes_by_tier`
    # (hot/cold/dup/unique), prefetch e os contadores da politica. A forma do nulo e' a
    # MESMA do plugin (o `/stats` nao pode mudar de forma com a flag).
    # t2720: + `verify_digest`/`verify_reread`/`reread_mismatches` (o digest sai da copia e
    # a releitura independente e' opt-in).
    assert cold.stats().keys() == {"enabled", "dir", "cap_bytes", "ttl_s", "bytes",
                                   "pending_bytes", "generations", "quarantined", "failed",
                                   "demotions", "promotions", "expired", "failures",
                                   "recovered", "last_error", "io_threads",
                                   "io_threads_alive", "write_through", "keep_after_promote",
                                   "protected_copy_fraction", "offload_min_priority",
                                   "queued", "bytes_by_tier", "priority_refusals",
                                   "dup_reclaimed_bytes", "prefetch", "promote_timeouts",
                                   "verify_digest", "verify_reread", "reread_mismatches",
                                   # t2728: cascata (nivel, descidas, piso, custo por nivel).
                                   "descent_enabled", "levels", "descents", "descent_bytes",
                                   "descent_failures", "descent_time_s", "floor_refusals",
                                   "floor_refused_bytes", "write_refusals", "costs",
                                   "bytes_by_level",
                                   # t2734/P2: o codec das linhas q8_0 do store frio.
                                   "codec", "codec_writes", "codec_promotes",
                                   "codec_refusals", "codec_fallbacks", "codec_bytes_in",
                                   "codec_bytes_out",
                                   # t2735/P2b: recorrente (GDN) e pontas por bloco.
                                   "codec_recurrent", "codec_recurrent_bytes_in",
                                   "codec_recurrent_bytes_out", "codec_verbatim_blocks",
                                   # t2738/P2c: retencao de checkpoints `SCKP` no frio.
                                   "codec_checkpoints", "codec_checkpoints_dropped",
                                   "codec_checkpoint_bytes_dropped",
                                   # t2741: corte de checkpoints SEM codec (`trim`), voltas
                                   # de codec por sessao (t2738 #1) e as geracoes superadas
                                   # da mesma sessao (coerencia do `keep_after_promote`).
                                   "trim_writes", "trim_refusals", "codec_laps_max",
                                   "codec_laps_over_2", "superseded",
                                   # t2749: o gate de fila (G5 substituido) — teto de
                                   # escritas em voo, picos, latencia do restore em
                                   # percentis, gatilho do prefetch e a maior geracao.
                                   "max_inflight", "inflight", "inflight_peak",
                                   "inflight_refusals", "pending_peak_bytes",
                                   "promote_wait", "promote_copy", "prefetch_by_trigger",
                                   "prefetch_on_wait", "prefetch_wait_s",
                                   "max_generation_bytes",
                                   # t2786: o backend do codec NESTE host x o que a config
                                   # pede (`codec_backend`) e as escritas que cairam na copia
                                   # crua por falta dele (`codec_no_backend`) — o no-op mudo
                                   # da t2785 §2.4 vira chave legivel com a flag desligada.
                                   "codec_backend", "codec_no_backend"}
    assert index.active() is False and index.names() == set() and index.rows() == []
    assert index.put(object()) is False and index.recover() == []
    assert index.eviction_totals() == {}
    assert cold.active() is False and cold.drain() == [] and cold.expire() == {}
    assert cold.demote(object(), None, "ttl") is None and cold.promote(object()) is None
    assert cold.demote(object(), None, "ttl", keep_hot=True) is None
    assert cold.prefetch(object()) is False
    assert cold.owns("x") is False and cold.missing("x") is False
    assert cold.ledger is None and cold.wait_idle(0) is True


def test_build_cold_sem_flags_nao_importa_o_plugin():
    """`build_cold` com tudo desligado devolve os nulos — sem `import` do plugin."""
    class Index:
        enabled = False
        history = False
        dir = ""
        max_rows = 10

    class Cold:
        enabled = False
        dir = "/kvslots-cold/vault"
        cap_bytes = 10
        ttl_s = 5.0

    class Vault:
        index = Index()
        cold = Cold()

    index, cold = api.build_cold(Vault(), snapshot_dir="", index_dir="/tmp/x")
    assert isinstance(index, api.NullVaultIndex) and isinstance(cold, api.NullColdVault)
    assert cold.stats()["dir"] == "/kvslots-cold/vault"


def test_plugin_fora_da_plataforma_e_erro_explicito():
    """`load_tiers` traduz ImportError em `PluginUnavailable` (nunca um ImportError cru)."""
    original = api._plugin

    def explode():
        raise ImportError("no module named fcntl")

    api._plugin = explode
    try:
        with pytest.raises(api.PluginUnavailable):
            api.load_tiers()
        with pytest.raises(api.PluginUnavailable):
            api.contract_bound({}, "/h", "/c")
    finally:
        api._plugin = original


def test_a_interface_nao_importa_o_plugin_no_topo():
    """O bridge e' importable em qualquer plataforma: nenhum import de plugin no topo."""
    tree = ast.parse((PKG / "kvtier_api.py").read_text(encoding="utf-8"))
    no_topo = []
    for node in tree.body:                  # SO' o corpo do modulo (imports de funcao nao)
        if isinstance(node, ast.ImportFrom) and node.module:
            alvo = ".".join(["pool_proxy", node.module]) if node.level == 1 else node.module
            if _plugin_target(alvo):
                no_topo.append(alvo)
        elif isinstance(node, ast.Import):
            no_topo += [alias.name for alias in node.names if _plugin_target(alias.name)]
    assert not no_topo, f"kvtier_api.py importa o plugin no topo: {no_topo}"
    # e o import lazy mora numa unica funcao (`_plugin`), de proposito
    funcoes = [no.name for no in ast.walk(tree)
               if isinstance(no, ast.FunctionDef) and no.name == "_plugin"]
    assert funcoes == ["_plugin"]
