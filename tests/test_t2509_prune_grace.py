"""t2509 #4 (sugestao #4 da t2501) — carencia da poda de orfaos maior com o indice ligado.

A `prune_orphan_snapshots` apaga `unit-*.bin` que nenhum registro (e nenhum nome do indice
duravel) cita, com carencia `grace_s` para nao tocar em save em curso. A t2503 deixou 60 s
fixos. Com o indice **ligado** (`vault.index.enabled`), a posse passa a ser decidida pela
lista gravada no sqlite, mas a ordem dos fatos no disco e' `arquivo -> linha`: o arquivo
aparece no tmpfs quando a engine salva e a linha entra em `_vault_index_put` **depois** do
save voltar (ate ~20 s para 262k no 35B, mais a cadencia de 30 s da varredura). Uma janela
de 60 s pode tratar um save lento como orfao; a t2509 #4 pede a janela maior quando o
indice esta' ligado. Com ele desligado, 60 s (comportamento da t2503) continua.

Este teste fixa:

1. resolucao da carencia: 60 s sem indice, 300 s com indice, valor explicito vence;
2. efeito real na poda: arquivo de 120 s sai com o indice desligado e fica com ele ligado;
3. `prune_orphan_snapshots(grace_s=...)` continua aceitando um valor pontual (testes e
   operacao manual);
4. validacao da config e `/stats.scheduler.vault.index.orphan_grace_s`;
5. nada muda na regra de posse: nome citado pelo indice nunca e' podado.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, os.path.dirname(__file__))

from test_r0_scheduler import FakeClock, FakeParkAndTransport, FakeProbe, make_scheduler_cfg, set_v4_facts  # noqa: E402
from test_t2155_vault import _healthy  # noqa: E402

from pool_proxy import config as cfgmod  # noqa: E402
from pool_proxy.obs.metrics import Metrics  # noqa: E402
from pool_proxy.scheduler import GlobalScheduler  # noqa: E402


def _make(directory, *, vault=None, index_dir=None):
    clock = FakeClock()
    over = {"checkpoint_on_turn": True}
    if vault is not None:
        over["vault"] = vault
    cfg = make_scheduler_cfg(scheduler_over=over)
    park = FakeParkAndTransport(clock)
    set_v4_facts(park)
    sched = GlobalScheduler(
        cfg.settings.units, {b.name: b for b in cfg.backends}, ops=park, transport=park,
        metrics=Metrics(), clock=clock.now, sleep=clock.sleep, host_probe=FakeProbe(),
        snapshot_dir=str(directory),
        low_session_max_bytes=cfg.settings.low_session_max_bytes,
        vault_index_dir=str(index_dir or (Path(directory) / "vault-index")),
    )
    _healthy(sched)
    return sched


def _orfao(directory: Path, *, age_s: float) -> Path:
    path = directory / "unit-rtx3090-27b-0-orfao.bin"
    path.write_bytes(b"x" * 128)
    when = time.time() - age_s
    os.utime(path, (when, when))
    return path


# ---------------------------------------------------------------------------
# 1. resolucao da carencia
# ---------------------------------------------------------------------------


def test_carencia_60_sem_indice_e_300_com_indice(tmp_path):
    sched = _make(tmp_path)
    assert sched.orphan_grace_s() == 60.0
    sched.vault_index.enabled = True
    assert sched.orphan_grace_s() == 300.0


def test_valor_explicito_vence_os_dois(tmp_path):
    sched = _make(tmp_path, vault={"index": {"enabled": True, "orphan_grace_s": 10}})
    assert sched.orphan_grace_s() == 10.0
    sched.vault_index.enabled = False
    assert sched.orphan_grace_s() == 10.0


# ---------------------------------------------------------------------------
# 2. efeito real na poda
# ---------------------------------------------------------------------------


def test_arquivo_de_120_s_sai_sem_indice_e_fica_com_indice(tmp_path):
    off = tmp_path / "off"
    off.mkdir()
    sched = _make(off)
    velho = _orfao(off, age_s=120)
    assert sched.prune_orphan_snapshots() == 1
    assert not velho.exists()

    on = tmp_path / "on"
    on.mkdir()
    sched = _make(on, vault={"index": {"enabled": True}},
                  index_dir=tmp_path / "idx")
    sched.vault_index.recovered = True          # boot ja' leu o indice
    recente = _orfao(on, age_s=120)             # 120 s < 300 s: save pode estar em curso
    assert sched.prune_orphan_snapshots() == 0
    assert recente.exists()
    antigo = _orfao(on, age_s=3600)             # 1 h: orfao provado
    assert sched.prune_orphan_snapshots() == 1
    assert not antigo.exists()


def test_grace_pontual_continua_valendo(tmp_path):
    sched = _make(tmp_path, vault={"index": {"enabled": True}},
                  index_dir=tmp_path / "idx")
    sched.vault_index.recovered = True
    arquivo = _orfao(tmp_path, age_s=120)
    assert sched.prune_orphan_snapshots(grace_s=5) == 1
    assert not arquivo.exists()


def test_nome_citado_pelo_indice_nunca_e_podado(tmp_path):
    sched = _make(tmp_path, vault={"index": {"enabled": True}},
                  index_dir=tmp_path / "idx")
    sched.vault_index.recovered = True
    citado = tmp_path / "unit-rtx3090-27b-0-citado.bin"
    citado.write_bytes(b"k" * 64)
    when = time.time() - 7 * 24 * 3600
    os.utime(citado, (when, when))
    sched.vault_index.names = lambda: {citado.name}
    assert sched.prune_orphan_snapshots() == 0
    assert citado.exists()


# ---------------------------------------------------------------------------
# 3. config e `/stats`
# ---------------------------------------------------------------------------


def test_config_valida_e_default_automatico():
    assert cfgmod.schema.VaultIndexCfg().orphan_grace_s == 0.0     # 0 = automatico
    with pytest.raises(ValueError, match="orphan_grace_s"):
        cfgmod.from_dict({
            "models": ["local/pool"],
            "backends": [{"name": "b", "url": "http://127.0.0.1:1", "np": 1}],
            "settings": {"units": {"scheduler": {"vault": {"index": {
                "orphan_grace_s": -1}}}}},
        })


def test_stats_mostra_a_carencia_vigente(tmp_path):
    sched = _make(tmp_path, vault={"index": {"enabled": True}},
                  index_dir=tmp_path / "idx")
    bloco = sched.snapshot()["vault"]["index"]
    assert bloco["orphan_grace_s"] == 300.0
    assert bloco["enabled"] is True
