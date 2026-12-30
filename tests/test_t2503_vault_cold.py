"""t2503/F-298 — cofre v4: orcamento do tmpfs, indice duravel e rebaixamento para o frio.

Quatro entregas desta tarefa, todas com a flag **desligada** por padrao:

1. **Orcamento do tmpfs num lugar so'** (`vault.tmpfs_bytes`/`handoff_slack_bytes` +
   `budget_report()`): cofre + `low_session` + folga do handoff <= `/kvslots`. A config viva
   dos 30/11 nao declarava o mount (20 + 6 + 2 = 28 GiB de 32 GiB); a t2724 passou a declarar
   (`vault.tmpfs_bytes: 32 GiB` + o bloco `vault.pool`) e a fixture propria deste modulo cobre
   o caminho antigo **sem** `tmpfs_bytes`.
2. **Indice duravel do cofre** reusando `snapshot_index` (`kind='session'`): o boot
   recupera as sessoes e o `prune_orphan_snapshots` so' poda **depois** do recover — sem
   isso um restart jogou fora 88 snapshots em 7 dias (t2501 §1.2).
3. **Plugin de rebaixamento/promocao** no `_evict_snapshot` (`vault.cold.enabled: false`):
   geracao imutavel, verify O(1) + sha256 assincrono, quarentena, rollback, TTL 48 h, teto
   96 GiB, kill switch. Mecanica do `TierStore` (t1780-t1784), **sem** o contrato de engine.
4. **Historico de despejos por motivo** que sobrevive ao restart (t2501 sugestao #1).

Sem GPU, sem rede e sem tocar `/kvslots*`: tudo em `tmp_path` com os duplos do R0/t2155.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, os.path.dirname(__file__))

from test_r0_scheduler import (  # noqa: E402  (harness do R0)
    FakeClock,
    FakeParkAndTransport,
    FakeProbe,
    make_scheduler_cfg,
    set_v4_facts,
)
from test_t2155_vault import _FileTransport, _files, _healthy  # noqa: E402

from pool_proxy import config as cfgmod  # noqa: E402
from pool_proxy.config.schema import VaultColdCfg  # noqa: E402
from pool_proxy.obs.metrics import Metrics  # noqa: E402
from pool_proxy.scheduler import GlobalScheduler  # noqa: E402
from pool_proxy.snapshots import missing_snapshot  # noqa: E402
from pool_proxy.vaultcold import DEFERRED, ColdVault  # noqa: E402
from pool_proxy.vaultindex import FILENAME, VaultIndex  # noqa: E402

GIB = 1024 ** 3
CWD = Path(__file__).resolve().parents[1]
DEPLOY = CWD / "deploy"
#: t2729 — config ANTIGA (anterior a t2503) com o cofre sem `tmpfs_bytes` declarado. Fixture
#: propria: a config VIVA passou a declarar o mount em 05/12 (t2724) e nao exercita mais o
#: caminho "mount nao declarado, orcamento inerte".
ANTIGA_SEM_TMPFS = Path(__file__).resolve().parent / "fixtures" / "config-antiga-sem-tmpfs.yaml"


# ---------------------------------------------------------------------------
# harness
# ---------------------------------------------------------------------------


def _make(directory, *, vault: dict | None = None, transport=None, index_dir=None,
          **sched_over):
    """Scheduler com cofre + indice isolado (nada no diretorio de estado da suite)."""
    clock = FakeClock()
    over = {"checkpoint_on_turn": True}
    if vault is not None:
        over["vault"] = vault
    over.update(sched_over)
    cfg = make_scheduler_cfg(scheduler_over=over)
    park = transport or FakeParkAndTransport(clock)
    set_v4_facts(park)
    sched = GlobalScheduler(
        cfg.settings.units,
        {b.name: b for b in cfg.backends},
        ops=park,
        transport=park,
        metrics=Metrics(),
        clock=clock.now,
        sleep=clock.sleep,
        host_probe=FakeProbe(),
        snapshot_dir=str(directory),
        low_session_max_bytes=cfg.settings.low_session_max_bytes,
        vault_index_dir=str(index_dir or (Path(directory) / "vault-index")),
    )
    _healthy(sched)
    return sched, park, clock, cfg


def _put_snapshot(directory, sched, sid, *, size=1024, age_s=0.0, board="backend-au",
                  slot=0, filename=None, tokens=16384):
    fname = filename or f"unit-{board}-{slot}-{sid}.bin"
    (Path(directory) / fname).write_bytes(b"x" * int(size))
    rec = sched.vault.ensure(sid, "27b", now=sched.clock())
    rec.board = board
    rec.slot = slot
    rec.tokens = tokens
    rec.last_active_at = sched.clock() - float(age_s)
    rec.v4_snapshot = {"filename": fname, "session_id": sid, "bytes": int(size),
                       "origin": board, "slot": slot, "tokens": tokens}
    rec.v4_owner = sid
    rec.v4_bytes = int(size)
    return rec, Path(directory) / fname


def _cold_vault(directory, *, cap_bytes=10 * GIB, ttl_s=48 * 3600.0, enabled=True,
                hot_dir=None, verify_async=True, **over):
    cfg = VaultColdCfg(enabled=enabled, dir=str(Path(directory) / "cold"),
                       cap_bytes=cap_bytes, ttl_s=ttl_s, verify_async=verify_async, **over)
    return ColdVault(cfg, str(hot_dir or directory))


def _hotdir(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


# ---------------------------------------------------------------------------
# 1) orcamento do tmpfs num lugar so'
# ---------------------------------------------------------------------------


def _raw_config(vault: dict, *, low_session_max_bytes: int | None = None) -> dict:
    return {
        "models": ["local/pool"],
        "backends": [{"name": "backend-au", "url": "http://127.0.0.1:8001", "np": 1,
                      "ctx_max": 131072}],
        "settings": {
            **({"low_session_max_bytes": low_session_max_bytes}
               if low_session_max_bytes is not None else {}),
            "units": {"scheduler": {"vault": vault}},
        },
    }


def test_orcamento_do_tmpfs_aceita_a_conta_viva():
    raw = _raw_config({"max_bytes": 20 * GIB, "tmpfs_bytes": 32 * GIB,
                       "handoff_slack_bytes": 2 * GIB})
    cfg = cfgmod.from_dict(raw)
    report = cfg.settings.units.scheduler.vault.budget_report(
        cfg.settings.low_session_max_bytes)
    assert report["declared"] is True
    assert report["budget_bytes"] == 28 * GIB
    assert report["fits"] is True


def test_orcamento_do_tmpfs_reprova_estouro():
    raw = _raw_config({"max_bytes": 20 * GIB, "tmpfs_bytes": 32 * GIB,
                       "handoff_slack_bytes": 2 * GIB}, low_session_max_bytes=20 * GIB)
    with pytest.raises(ValueError, match="orcamento do tmpfs estourado"):
        cfgmod.from_dict(raw)


def test_orcamento_sem_tamanho_declarado_nao_quebra_config_antiga():
    """Config ANTIGA (sem `tmpfs_bytes` declarado) continua valendo byte a byte: `0` e' inerte.

    t2729: a fixture e' PROPRIA (`fixtures/config-antiga-sem-tmpfs.yaml`) de proposito. Ate
    04/12 este teste lia a config VIVA (`deploy/config-t2318-combined.yaml`) porque ela nascia
    com `tmpfs_bytes: 0`; a t2724 (dono, 05/12) passou a DECLARAR os 32 GiB, entao a viva
    deixou de exercitar o caminho antigo — quem o exercita agora e' esta fixture, e a viva tem
    assert proprio de orcamento (`test_t2638_shadow_coverage.py::
    test_config_viva_reduz_o_cofre_e_fixa_o_teto_de_parks`).
    """
    cfg = cfgmod.load(str(ANTIGA_SEM_TMPFS))
    vault = cfg.settings.units.scheduler.vault
    assert vault.tmpfs_bytes == 0
    assert vault.budget_report(cfg.settings.low_session_max_bytes)["fits"] is None
    # as antigas com `low_session_max_bytes: 20 GiB` tambem carregam (regra de rollback):
    # 20 GiB de cofre + 20 GiB de low NAO cabem em 32 GiB e a config carrega assim mesmo,
    # porque sem `tmpfs_bytes` declarado a conta nao tem contra o que ser comparada.
    assert cfg.settings.low_session_max_bytes == 20 * GIB
    assert vault.max_bytes == 20 * GIB
    assert cfgmod.load(str(DEPLOY / "config-handoff-router.yaml")) is not None


def test_orcamento_negativo_reprova():
    with pytest.raises(ValueError, match="nao podem ser negativos"):
        cfgmod.from_dict(_raw_config({"tmpfs_bytes": -1}))


def test_bloco_cold_validado_mesmo_com_a_flag_desligada():
    with pytest.raises(ValueError, match="chaves desconhecidas"):
        cfgmod.from_dict(_raw_config({"cold": {"enable": True}}))
    with pytest.raises(ValueError, match="cap_bytes/ttl_s"):
        cfgmod.from_dict(_raw_config({"cold": {"cap_bytes": -1}}))
    with pytest.raises(ValueError, match="dir deve ser absoluto"):
        cfgmod.from_dict(_raw_config({"cold": {"enabled": True, "dir": "cold"}}))
    cfg = cfgmod.from_dict(_raw_config({"cold": {"enabled": False}}))
    cold = cfg.settings.units.scheduler.vault.cold
    assert cold.enabled is False and cold.cap_bytes == 96 * GIB
    assert cold.ttl_s == 48 * 3600.0


def test_bloco_cold_reprova_dir_igual_ao_cofre():
    raw = _raw_config({"cold": {"enabled": True, "dir": "/kvslots/handoff"}})
    raw["settings"]["handoff_target_dir"] = "/kvslots/handoff"
    with pytest.raises(ValueError, match="nao pode ser o diretorio do cofre"):
        cfgmod.from_dict(raw)


# ---------------------------------------------------------------------------
# 2) indice duravel (snapshot_index) + poda so' depois do recover
# ---------------------------------------------------------------------------


def test_indice_desligado_por_padrao_e_inerte(tmp_path):
    sched, _park, _clock, cfg = _make(tmp_path)
    assert cfg.settings.units.scheduler.vault.index.enabled is False
    assert sched.vault_index.enabled is False
    assert sched.recover_vault_index() == 0
    assert not (tmp_path / "vault-index" / FILENAME).exists()


def test_indice_duravel_recupera_a_sessao_no_boot(tmp_path):
    idx_dir = tmp_path / "idx"
    sched, _park, _clock, _cfg = _make(_hotdir(tmp_path / "hot"), vault={"index": {"enabled": True}},
                                       index_dir=idx_dir)
    rec, path = _put_snapshot(tmp_path / "hot", sched, "s-recupera", size=4096)
    sched._vault_index_put(rec)
    assert (idx_dir / FILENAME).exists()

    # "restart": outro scheduler, mesmo diretorio do cofre e mesmo indice.
    sched2, _p2, _c2, _cfg2 = _make(_hotdir(tmp_path / "hot"), vault={"index": {"enabled": True}},
                                    index_dir=idx_dir)
    assert sched2.recover_vault_index() == 1
    rec2 = sched2.vault.get("s-recupera")
    assert rec2 is not None
    assert rec2.v4_snapshot["filename"] == path.name
    assert rec2.v4_bytes == 4096
    assert rec2.tokens == 16384
    assert sched2.vault_index.recovered is True


def test_poda_de_orfaos_so_roda_depois_do_recover(tmp_path):
    hot, idx_dir = tmp_path / "hot", tmp_path / "idx"
    sched, _park, _clock, _cfg = _make(_hotdir(hot), vault={"index": {"enabled": True}},
                                       index_dir=idx_dir)
    rec, path = _put_snapshot(hot, sched, "s-vivo", size=2048)
    sched._vault_index_put(rec)
    # arquivo sem registro nenhum (orfao de verdade), antigo
    orfao = hot / "unit-backend-bi.bin"
    orfao.write_bytes(b"y" * 128)
    old = time.time() - 3600
    os.utime(orfao, (old, old))

    # sem recover (indice nao lido), a poda fica suspensa: nada e' apagado
    sched.vault_index.recovered = False
    sched.prune_orphan_snapshots()
    assert path.exists() and orfao.exists()

    # boot: recupera o indice e so' entao poda — o indexado fica, o orfao sai
    sched2, _p2, _c2, _cfg2 = _make(_hotdir(hot), vault={"index": {"enabled": True}},
                                    index_dir=idx_dir)
    sched2.prune_orphan_snapshots()           # ainda antes do recover (no-op)
    assert path.exists() and orfao.exists()
    assert sched2.recover_vault_index() == 1
    assert sched2.prune_orphan_snapshots() == 1
    assert path.exists()
    assert not orfao.exists()


def test_poda_respeita_nome_citado_pelo_indice(tmp_path):
    hot, idx_dir = tmp_path / "hot", tmp_path / "idx"
    sched, _park, _clock, _cfg = _make(_hotdir(hot), vault={"index": {"enabled": True}},
                                       index_dir=idx_dir)
    rec, path = _put_snapshot(hot, sched, "s-citado", size=1024)
    sched._vault_index_put(rec)
    # o registro em memoria some (simula restart parcial), o indice continua citando
    sched.vault.records.clear()
    sched.prune_orphan_snapshots()
    assert path.exists()


def test_recover_descarta_linha_cujo_arquivo_sumiu(tmp_path):
    hot, idx_dir = tmp_path / "hot", tmp_path / "idx"
    sched, _park, _clock, _cfg = _make(_hotdir(hot), vault={"index": {"enabled": True}},
                                       index_dir=idx_dir)
    rec, path = _put_snapshot(hot, sched, "s-sumiu", size=512)
    sched._vault_index_put(rec)
    path.unlink()

    sched2, _p2, _c2, _cfg2 = _make(_hotdir(hot), vault={"index": {"enabled": True}},
                                    index_dir=idx_dir)
    assert sched2.recover_vault_index() == 0
    assert sched2.vault.get("s-sumiu") is None
    assert sched2.vault_index.eviction_totals() == {}
    assert sched2.vault_index.rows() == []


def test_indice_desligado_mantem_o_comportamento_antigo(tmp_path):
    sched, _park, _clock, _cfg = _make(tmp_path)
    rec, path = _put_snapshot(tmp_path, sched, "s-antigo", size=1024)
    (tmp_path / "unit-backend-br.bin").write_bytes(b"z")
    old = time.time() - 3600
    os.utime(tmp_path / "unit-backend-br.bin", (old, old))
    assert sched.prune_orphan_snapshots() == 1
    assert path.exists()


# ---------------------------------------------------------------------------
# 3) plugin do tier frio: demote -> libera tmpfs; promote -> volta
# ---------------------------------------------------------------------------


def test_cold_desligado_e_o_unlink_de_hoje(tmp_path):
    sched, _park, _clock, _cfg = _make(tmp_path, vault={"cold": {"enabled": False}})
    rec, path = _put_snapshot(tmp_path, sched, "s-hot", size=1024, age_s=7 * 3600)
    out = sched.sweep_vault()
    assert out["evicted_ttl"] == 1
    assert not path.exists()
    assert rec.v4_cold is None
    assert sched.vault_cold.stats()["bytes"] == 0
    assert not (tmp_path / "cold").exists()      # nem o diretorio do frio e' criado


async def test_cold_promote_materializa_e_mantem_a_copia(tmp_path):
    """t2716/#3: `keep_after_promote` (default true) — a geracao fria **fica**.

    A geracao e' imutavel: promover de novo uma sessao que voltou a ser despejada e'
    `os.replace` de uma copia ja' pronta, nao uma copia nova. E' o
    `disk_keep_copy_after_restore` do TRT-LLM; a duplicata que isso cria no teto e' assunto
    do `protected_copy_fraction` (ver `test_t2716_*`).
    """
    hot = tmp_path / "hot"
    hot.mkdir()
    sched, _park, _clock, _cfg = _make(_hotdir(hot),
                                       vault={"cold": {"enabled": True},
                                              "index": {"enabled": True}},
                                       index_dir=tmp_path / "idx")
    sched.vault_cold = _cold_vault(tmp_path, hot_dir=hot)
    rec, path = _put_snapshot(hot, sched, "s-volta", size=2048, age_s=7 * 3600)

    sched.sweep_vault()
    assert sched.vault_cold.wait_idle(10.0)
    sched.sweep_vault()
    assert not path.exists() and isinstance(rec.v4_cold, dict)
    gen = rec.v4_cold["generation"]
    assert (tmp_path / "cold" / gen / "state.bin").exists()

    assert await sched._vault_promote(rec) is True
    assert rec.v4_cold is None
    assert rec.v4_snapshot["filename"].startswith("unit-cold-")
    novo = hot / rec.v4_snapshot["filename"]
    assert novo.exists() and novo.stat().st_size == 2048
    assert (tmp_path / "cold" / gen / "state.bin").exists()   # a copia fria fica
    assert sched.vault_cold.stats()["bytes"] == 2048
    assert sched.vault_cold.stats()["promotions"] == 1
    assert sched.vault_cold.stats()["bytes_by_tier"]["unique"] == 2048
    assert missing_snapshot(rec.v4_snapshot["filename"], [str(hot)], sched.vault_cold) is False
    # a sessao dentro do cofre conta os bytes de novo
    assert sched.vault_bytes() == 2048
    assert sched.vault_index.rows()[0]["file"] == rec.v4_snapshot["filename"]


async def test_cold_promote_sem_keep_apaga_a_copia(tmp_path):
    """t2716/#3: `keep_after_promote: false` = o comportamento antigo da t2503."""
    hot = tmp_path / "hot"
    hot.mkdir()
    sched, _park, _clock, _cfg = _make(_hotdir(hot),
                                       vault={"cold": {"enabled": True},
                                              "index": {"enabled": True}},
                                       index_dir=tmp_path / "idx")
    sched.vault_cold = _cold_vault(tmp_path, hot_dir=hot, keep_after_promote=False)
    rec, path = _put_snapshot(hot, sched, "s-volta", size=2048, age_s=7 * 3600)

    sched.sweep_vault()
    assert sched.vault_cold.wait_idle(10.0)
    sched.sweep_vault()
    gen = rec.v4_cold["generation"]

    assert await sched._vault_promote(rec) is True
    assert not (tmp_path / "cold" / gen).exists()      # sem duplicar bytes
    assert sched.vault_cold.stats()["bytes"] == 0


async def test_cold_quarentena_quando_a_copia_esta_truncada(tmp_path):
    hot = tmp_path / "hot"
    hot.mkdir()
    sched, _park, _clock, _cfg = _make(_hotdir(hot),
                                       vault={"cold": {"enabled": True},
                                              "index": {"enabled": True}},
                                       index_dir=tmp_path / "idx")
    sched.vault_cold = _cold_vault(tmp_path, hot_dir=hot)
    rec, path = _put_snapshot(hot, sched, "s-corrompe", size=4096, age_s=7 * 3600)
    sched.sweep_vault()
    assert sched.vault_cold.wait_idle(10.0)
    sched.sweep_vault()
    gen = rec.v4_cold["generation"]
    congelado = tmp_path / "cold" / gen / "state.bin"
    congelado.write_bytes(b"x" * 10)          # raidz1 com disco FAULTED, por exemplo

    assert await sched._vault_promote(rec) is False
    assert rec.v4_cold is None                # sem copia confiavel: volta ao prefill
    assert sched.vault_cold.stats()["quarantined"] == 1
    assert (tmp_path / "cold" / ".quarantine" / gen / "state.bin").exists()
    assert not any(p.name.startswith("unit-cold-") for p in hot.iterdir())
    metricas = sched.metrics.render([])
    assert 'direction="promote"' in metricas and 'result="failed"' in metricas


def test_cold_nunca_demove_kv_privado(tmp_path):
    hot = tmp_path / "hot"
    hot.mkdir()
    sched, _park, _clock, _cfg = _make(_hotdir(hot),
                                       vault={"cold": {"enabled": True},
                                              "index": {"enabled": True}},
                                       index_dir=tmp_path / "idx")
    sched.vault_cold = _cold_vault(tmp_path, hot_dir=hot)
    rec, path = _put_snapshot(hot, sched, "s-privada", size=1024, age_s=7 * 3600)
    rec.no_kv_persist = True

    sched.sweep_vault()
    assert not path.exists()
    assert rec.v4_snapshot is None and rec.v4_cold is None
    assert sched.vault_cold.stats()["bytes"] == 0
    assert sched.vault_index.rows() == []     # indice nao guarda sessao privada


def test_cold_teto_e_ttl(tmp_path):
    hot = tmp_path / "hot"
    hot.mkdir()
    # teto menor que o snapshot: nao demove (cai no unlink de hoje)
    sched, _park, _clock, _cfg = _make(_hotdir(hot),
                                       vault={"cold": {"enabled": True},
                                              "index": {"enabled": True}},
                                       index_dir=tmp_path / "idx")
    sched.vault_cold = _cold_vault(tmp_path, cap_bytes=1024, hot_dir=hot)
    rec, path = _put_snapshot(hot, sched, "s-grande", size=4096, age_s=7 * 3600)
    sched.sweep_vault()
    assert not path.exists() and rec.v4_cold is None
    assert sched.vault_cold.stats()["bytes"] == 0

    # TTL do frio: so' o expirado sai
    sched2, _p2, _c2, _cfg2 = _make(hot, vault={"cold": {"enabled": True}},
                                     index_dir=tmp_path / "idx2")
    cold = _cold_vault(tmp_path / "cold2", ttl_s=3600.0, hot_dir=hot)
    sched2.vault_cold = cold
    rec2, path2 = _put_snapshot(hot, sched2, "s-velha", size=2048, age_s=7 * 3600)
    sched2.sweep_vault()
    assert cold.wait_idle(10.0)
    sched2.sweep_vault()
    assert cold.stats()["generations"] == 1
    # envelhece a geracao: TTL a apaga
    import sqlite3
    with sqlite3.connect(cold.ledger) as db:
        db.execute("UPDATE generations SET created=? ", (time.time() - 7200,))
        db.commit()
    out = cold.expire()
    assert out["removed"] == 1 and out["bytes"] == 2048
    assert cold.stats()["generations"] == 0
    assert rec2.v4_cold is not None           # a referencia so' cai no sweep
    sched2.sweep_vault()


def test_sweep_nao_apaga_o_quente_enquanto_a_copia_esta_em_voo(tmp_path):
    class _CopiaLenta:
        def active(self):
            return True

        def demote(self, rec, path, reason):
            return DEFERRED

        def drain(self):
            return []

        def expire(self, now=None):
            return {}

        def owns(self, name):
            return False

        def drop(self, ref):
            ...

        def stats(self):
            return {"enabled": True, "bytes": 0}

    sched, _park, _clock, _cfg = _make(tmp_path, vault={"cold": {"enabled": True}})
    sched.vault_cold = _CopiaLenta()
    rec, path = _put_snapshot(tmp_path, sched, "s-lenta", size=1024, age_s=7 * 3600)
    out = sched.sweep_vault()
    assert out["deferred"] == 1 and out["evicted_ttl"] == 0
    assert path.exists() and rec.v4_snapshot is not None
    assert sched.vault_bytes() == 1024
    assert sched._vault_deferred["ttl"] == 1


def test_cold_kill_switch_volta_ao_unlink(tmp_path):
    sched, _park, _clock, _cfg = _make(tmp_path, vault={"cold": {"enabled": False}})
    cold = _cold_vault(tmp_path, enabled=False)
    sched.vault_cold = cold
    rec, path = _put_snapshot(tmp_path, sched, "s-ks", size=1024, age_s=7 * 3600)
    sched.sweep_vault()
    assert not path.exists() and rec.v4_cold is None
    assert cold.demote(rec, path, "ttl") is None
    assert not (tmp_path / "cold").exists()


# ---------------------------------------------------------------------------
# 4) historico de despejos + /stats
# ---------------------------------------------------------------------------


def test_historico_de_despejos_sobrevive_ao_restart(tmp_path):
    idx_dir = tmp_path / "idx"
    sched, _park, _clock, _cfg = _make(_hotdir(tmp_path / "hot"), index_dir=idx_dir)
    _put_snapshot(tmp_path / "hot", sched, "s-h1", size=512, age_s=7 * 3600)
    sched.sweep_vault()
    _put_snapshot(tmp_path / "hot", sched, "s-h2", size=512, age_s=7 * 3600)
    sched.sweep_vault()

    # "restart": indice novo, mesmo diretorio -> historico continua la'
    idx = VaultIndex(idx_dir)
    totals = idx.eviction_totals()
    assert totals["ttl"]["n"] == 2
    assert totals["ttl"]["bytes"] == 1024


def test_stats_expoe_indice_frio_e_orcamento(tmp_path):
    sched, _park, _clock, _cfg = _make(tmp_path, vault={"index": {"enabled": True},
                                                        "tmpfs_bytes": 32 * GIB},
                                       index_dir=tmp_path / "idx")
    snap = sched.snapshot()["vault"]
    assert set(snap) >= {"evictions_history", "index", "cold", "budget", "deferred",
                         "index_restored"}
    assert snap["index"]["enabled"] is True
    assert snap["index"]["recovered"] is False
    assert snap["cold"]["enabled"] is False and snap["cold"]["bytes"] == 0
    # t2511 #4: a folga viva do save (2 GiB por default) entra na conta e no `fits`
    assert snap["budget"]["min_free_bytes"] == 2 * GIB
    assert snap["budget"]["budget_bytes"] == 30 * GIB
    assert snap["budget"]["fits"] is True
    assert snap["budget"]["tmpfs_bytes"] == 32 * GIB


def test_tmpfs_budget_report_sem_mount(tmp_path):
    sched, _park, _clock, cfg = _make(tmp_path)
    report = sched.vault_budget()
    assert report["declared"] is False and report["fits"] is None
    assert report["vault_max_bytes"] == int(cfg.settings.units.scheduler.vault.max_bytes)


_VAULT_FRIO = {"cold": {"enabled": True}, "index": {"enabled": True}}


def _demovida(tmp_path, sid="s-fria"):
    """Sessao ja' demovida ao frio, com indice duravel e `location` desligada."""
    hot, idx_dir = _hotdir(tmp_path / "hot"), tmp_path / "idx"
    sched, _p, _c, _cfg = _make(hot, vault=_VAULT_FRIO, index_dir=idx_dir)
    sched.vault_cold = _cold_vault(tmp_path, hot_dir=hot)
    rec, path = _put_snapshot(hot, sched, sid, size=2048, age_s=7 * 3600)
    sched.sweep_vault()
    assert sched.vault_cold.wait_idle(10.0)
    sched.sweep_vault()
    assert not path.exists() and isinstance(rec.v4_cold, dict)
    return sched, rec, hot, idx_dir


def _reinicia(tmp_path, hot, idx_dir):
    novo, _p, _c, _cfg = _make(hot, vault=_VAULT_FRIO, index_dir=idx_dir)
    novo.vault_cold = _cold_vault(tmp_path, hot_dir=hot)
    return novo


def _geracoes(tmp_path):
    return list((tmp_path / "cold").glob("*/state.bin"))


async def test_sessao_demovida_ao_frio_volta_depois_do_restart(tmp_path):
    """A linha do indice da sessao demovida guarda o nome quente, com `location` desligada."""
    _sched, rec, hot, idx_dir = _demovida(tmp_path)
    novo = _reinicia(tmp_path, hot, idx_dir)
    assert novo.recover_vault_index() == 1
    assert novo.vault.get("s-fria").v4_cold["generation"] == rec.v4_cold["generation"]


async def test_pedido_privado_apaga_o_frio_e_nao_volta_no_restart(tmp_path):
    """`no_kv_persist` num turno posterior: copia fria e linha saem na hora."""
    sched, rec, hot, idx_dir = _demovida(tmp_path)
    await sched.submit("s-fria", "27b", 100, 100, no_kv_persist=True)
    assert rec.v4_cold is None and not _geracoes(tmp_path)
    novo = _reinicia(tmp_path, hot, idx_dir)
    assert novo.recover_vault_index() == 0
    assert novo.vault.get("s-fria") is None


async def test_sessao_marcada_privada_nao_volta_do_disco_no_boot(tmp_path):
    """Marca de privacidade persistida (`kv_privacy`) vence a linha do indice no boot."""
    _sched, _rec, hot, idx_dir = _demovida(tmp_path)
    novo = _reinicia(tmp_path, hot, idx_dir)
    assert novo.recover_vault_index(is_private=lambda sid: sid == "s-fria") == 0
    assert novo.vault.get("s-fria") is None and not _geracoes(tmp_path)
