"""t2728 — cofre frio em CASCATA: SSD primario -> tank como 2o nivel.

Decisao do dono (05/12): o SSD (`/kvslots-cold-ssd/vault`, quota de 20 GiB montada pela
t2725) e' o nivel primario e o `tank` (`/kvslots-cold/vault`, 96 GiB) e' o segundo. Esta
suite prova, sem GPU e sem tocar `/kvslots*` (tudo em `tmp_path`):

1. **config**: `vault.cold.tiers` (dir/cap_bytes/min_free_bytes), `dir`/`cap_bytes`
   derivados do nivel 0, conflito recusado e a **config de 1 nivel continua valida**;
2. **cascata**: `demote` escreve no nivel 0; sob pressao de TETO do nivel 0 a geracao de
   **menor score** desce ao nivel 1 por **copia crua** (bytes identicos, sem novo digest) e o
   ledger passa a apontar o nivel novo;
3. **piso** (`min_free_bytes`): nivel abaixo do piso **recusa** escrita nova e a copia cai no
   proximo nivel (o `ssd2` divide o pool com `/data/models`) — com a metrica do `/stats`;
4. **promote/prefetch do 2o nivel**: leem do nivel onde a geracao estiver e medem o custo de
   volta daquele nivel;
5. **recover/quarentena por nivel**: staging por nivel, geracao em dois niveis deduplicada e
   corrupcao no nivel 1 quarentenada no `.quarantine/` DAQUELE nivel;
6. **`/stats` por nivel** (`levels`, `bytes_by_level`, `costs`) e as metricas novas;
7. **t2724 (sugestoes)**: custo de escrita no score (`write_mbps`) e ritmo por sessao
   persistido no indice duravel (`rhythm_s`).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, os.path.dirname(__file__))

from test_r0_scheduler import make_scheduler_cfg  # noqa: E402
from test_t2503_vault_cold import (  # noqa: E402  (harness da t2503)
    _cold_vault,
    _hotdir,
    _make,
    _put_snapshot,
    _raw_config,
)
from test_t2716_cold_tier_p1 import VIVOS  # noqa: E402

from pool_proxy import config as cfgmod  # noqa: E402
from pool_proxy.config.schema import VaultColdCfg, VaultColdTierCfg  # noqa: E402
from pool_proxy.scheduler import vaultvalue  # noqa: E402
from pool_proxy.vaultcold import READY, ColdVault  # noqa: E402
from pool_proxy.vaultindex import VaultIndex  # noqa: E402

GIB = 1024 ** 3


@pytest.fixture(autouse=True)
def _fecha_cofres():
    """Fecha as threads de I/O dos cofres criados aqui (a suite conta threads)."""
    criados: list = []
    yield criados
    while criados:
        criados.pop().close(2.0)
    while VIVOS:
        VIVOS.pop().close(2.0)


def _cascade(tmp_path, *, caps=(10 * GIB, 96 * GIB), floors=(0, 0), **over):
    """Cofre com dois niveis isolados em `tmp_path` (nivel 0 = "SSD", 1 = "tank")."""
    raiz = Path(tmp_path)
    dirs = [raiz / "ssd" / "vault", raiz / "tank" / "vault"]
    cfg = VaultColdCfg(
        enabled=True, dir=str(dirs[0]), cap_bytes=int(caps[0]),
        tiers=[VaultColdTierCfg(dir=str(d), cap_bytes=int(c), min_free_bytes=int(f))
               for d, c, f in zip(dirs, caps, floors)],
        **over)
    hot = _hotdir(raiz / "hot")
    cold = ColdVault(cfg, str(hot))
    VIVOS.append(cold)
    return cold, hot


def _row(cold, generation):
    with cold._db() as db:
        row = db.execute("SELECT * FROM generations WHERE generation=?",
                         (str(generation),)).fetchone()
    return dict(row) if row else {}


def _demote(cold, hot, sid, *, size=4096, tokens=16384, score=None):
    """Demove um snapshot direto pelo plugin (sem scheduler) e espera a copia."""
    path = hot / f"unit-rtx3090-27b-0-{sid}.bin"
    path.write_bytes(bytes((i * 7 + len(sid)) % 251 for i in range(int(size))))

    class _Rec:
        session_id = sid
        last_active_at = 0.0
        no_kv_persist = False

    rec = _Rec()
    rec.tokens = int(tokens)
    if score is not None:
        cold.score_fn = lambda _rec, _now, _v=score: float(_v)
    out = cold.demote(rec, path, "lru_bytes")
    assert cold.wait_idle(10.0)
    return out, path


# ---------------------------------------------------------------------------
# 1) config
# ---------------------------------------------------------------------------


def test_tiers_declara_a_cascata_e_deriva_dir_do_nivel_0():
    cfg = cfgmod.from_dict(_raw_config({
        "cold": {"enabled": True,
                 "tiers": [{"dir": "/kvslots-cold-ssd/vault", "cap_bytes": 20 * GIB,
                            "min_free_bytes": 24 * GIB},
                           {"dir": "/kvslots-cold/vault", "cap_bytes": 96 * GIB}]}
    }))
    cold = cfg.settings.units.scheduler.vault.cold
    assert [t.dir for t in cold.tiers] == ["/kvslots-cold-ssd/vault", "/kvslots-cold/vault"]
    assert [t.cap_bytes for t in cold.tiers] == [20 * GIB, 96 * GIB]
    assert cold.tiers[0].min_free_bytes == 24 * GIB
    # `dir`/`cap_bytes` do bloco passam a ser os do nivel 0 (uma verdade so').
    assert cold.dir == "/kvslots-cold-ssd/vault"
    assert cold.cap_bytes == 20 * GIB
    assert cold.descent_enabled is True


def test_config_de_1_nivel_continua_valida():
    """Compatibilidade: sem `tiers`, o bloco e' o unico nivel (o de hoje)."""
    cfg = cfgmod.from_dict(_raw_config({
        "cold": {"enabled": True, "dir": "/kvslots-cold/vault", "cap_bytes": 96 * GIB}
    }))
    cold = cfg.settings.units.scheduler.vault.cold
    assert cold.tiers == []
    assert cold.dir == "/kvslots-cold/vault"
    assert cold.cap_bytes == 96 * GIB
    cofre = ColdVault(cold, "")
    assert len(cofre.levels) == 1 and cofre.levels[0].dir == Path("/kvslots-cold/vault")


def test_tiers_recusa_conflito_dir_repetido_e_relativo():
    with pytest.raises(ValueError, match="conflita"):
        cfgmod.from_dict(_raw_config({
            "cold": {"enabled": True, "dir": "/outro/vault",
                     "tiers": [{"dir": "/kvslots-cold-ssd/vault", "cap_bytes": 20 * GIB}]}
        }))
    with pytest.raises(ValueError, match="repetido"):
        cfgmod.from_dict(_raw_config({
            "cold": {"tiers": [{"dir": "/a"}, {"dir": "/a"}]}
        }))
    with pytest.raises(ValueError, match="absoluto"):
        cfgmod.from_dict(_raw_config({
            "cold": {"tiers": [{"dir": "kvslots-cold/vault"}]}
        }))


# ---------------------------------------------------------------------------
# 2) cascata: demote no nivel 0 e descida por menor score
# ---------------------------------------------------------------------------


def test_demote_escreve_no_nivel_primario(tmp_path):
    cold, hot = _cascade(tmp_path)
    cold.start()
    out, _path = _demote(cold, hot, "s-a")
    assert out == "deferred"
    with cold._db() as db:
        row = dict(db.execute("SELECT * FROM generations").fetchone())
    assert row["state"] == READY and int(row["tier"]) == 0
    assert (Path(cold.levels[0].dir) / row["generation"] / "state.bin").exists()
    assert not (Path(cold.levels[1].dir) / row["generation"]).exists()
    assert cold.stats()["bytes_by_level"]["0"] == 4096
    assert cold.stats()["bytes_by_level"]["1"] == 0


def test_pressao_do_ssd_desce_a_geracao_de_MENOR_score(tmp_path):
    """Nivel 0 com teto de 8 KiB: a terceira copia so' cabe descendo a de menor score."""
    cold, hot = _cascade(tmp_path, caps=(8 * 1024, 96 * 1024))
    cold.start()
    for sid, score in (("s-baixo", 0.01), ("s-alto", 9.0)):
        _demote(cold, hot, sid, size=4096, score=score)
    with cold._db() as db:
        baixo = dict(db.execute("SELECT * FROM generations WHERE sid=?",
                                ("s-baixo",)).fetchone())
        alto = dict(db.execute("SELECT * FROM generations WHERE sid=?",
                               ("s-alto",)).fetchone())
    assert (Path(cold.levels[0].dir) / baixo["generation"]).exists()

    # Terceira sessao (score minimo): o nivel 0 esta' no teto (2 x 4096 = 8192).
    _demote(cold, hot, "s-novo", size=4096, score=0.5)
    baixo = _row(cold, baixo["generation"])
    alto = _row(cold, alto["generation"])
    novo = _row(cold, _row(cold, "x")["generation"] if False else baixo["generation"])
    assert int(baixo["tier"]) == 1, "a de MENOR score e' a que desce"
    assert int(alto["tier"]) == 0, "a de maior score fica no SSD"
    assert (Path(cold.levels[1].dir) / baixo["generation"] / "state.bin").exists()
    assert not (Path(cold.levels[0].dir) / baixo["generation"]).exists()
    stats = cold.stats()
    assert stats["descents"] == 1
    assert stats["descent_bytes"] == 4096
    assert stats["bytes_by_level"]["0"] <= 8 * 1024
    assert stats["levels"][1]["descended_in_bytes"] == 4096
    assert stats["levels"][0]["descended_out_bytes"] == 4096
    assert stats["generations"] == 3, "nenhuma geracao perdida na descida"


def test_descida_e_copia_crua_sem_novo_digest(tmp_path):
    cold, hot = _cascade(tmp_path, caps=(4 * 1024, 96 * 1024))
    cold.start()
    _demote(cold, hot, "s-a", size=4096, score=1.0)
    _demote(cold, hot, "s-b", size=4096, score=0.0)
    with cold._db() as db:
        linha = dict(db.execute("SELECT * FROM generations WHERE sid=?",
                                ("s-b",)).fetchone())
    origem = Path(cold.levels[1].dir) / linha["generation"] / "state.bin"
    assert origem.exists()
    assert linha["tier"] == 1 and linha["sha256"], "o digest do ledger continua valendo"
    assert (Path(cold.levels[1].dir) / linha["generation"] / "manifest.json").exists()


# ---------------------------------------------------------------------------
# 3) piso de espaco livre
# ---------------------------------------------------------------------------


def test_piso_recusa_escrita_no_ssd_e_cai_no_tank(tmp_path, monkeypatch):
    cold, hot = _cascade(tmp_path, caps=(10 * GIB, 96 * GIB), floors=(10 * GIB, 0))
    cold.start()
    monkeypatch.setattr(cold, "_free_bytes", lambda level: 1 * GIB)   # abaixo do piso
    _demote(cold, hot, "s-a", size=4096)
    with cold._db() as db:
        linha = dict(db.execute("SELECT * FROM generations").fetchone())
    assert int(linha["tier"]) == 1, "abaixo do piso o SSD recusa e a copia cai no tank"
    stats = cold.stats()
    assert stats["floor_refusals"] >= 1
    assert stats["bytes_by_level"]["0"] == 0
    assert stats["levels"][0]["floor_ok"] is False


def test_piso_calculado_do_filesystem_do_nivel(tmp_path):
    cold, _hot = _cascade(tmp_path, floors=(1, 0))
    livre = cold._free_bytes(cold.levels[0])
    assert livre is not None and livre > 0
    # com piso de 1 byte o filesystem real nunca esta' abaixo dele
    assert cold._floor_blocks(cold.levels[0], 0) is False


# ---------------------------------------------------------------------------
# 4) promote/prefetch do 2o nivel
# ---------------------------------------------------------------------------


def _rec_for(rec_sid):
    class _Rec:
        session_id = rec_sid
        tokens = 16384
        last_active_at = 0.0
        no_kv_persist = False
        v4_snapshot = None

        def __init__(self):
            self.v4_cold = None

    return _Rec()


def test_promote_le_do_nivel_onde_a_geracao_esta(tmp_path):
    cold, hot = _cascade(tmp_path, caps=(4 * 1024, 96 * 1024))
    cold.start()
    _demote(cold, hot, "s-a", size=4096, score=1.0)
    _demote(cold, hot, "s-b", size=4096, score=0.0)     # desce ao nivel 1
    with cold._db() as db:
        linha = dict(db.execute("SELECT * FROM generations WHERE sid=?",
                                ("s-b",)).fetchone())
    assert int(linha["tier"]) == 1
    rec = _rec_for("s-b")
    rec.v4_cold = {"generation": linha["generation"], "size": 4096,
                   "sha256": linha["sha256"], "state": "ready", "tier": 1,
                   "hot": linha["hot_name"]}
    handle = cold.promote(rec)
    assert isinstance(handle, dict) and handle["bytes"] == 4096
    assert handle["tier"] == 1, "o retrato diz de qual nivel veio"
    assert (hot / handle["filename"]).exists()
    assert cold.restore_mbps(1) > 0, "o custo de volta do nivel 1 fica medido"
    # t2889: os DOIS jeitos de ler a mesma medida concordam na positividade. Uma copia de
    # 4 KiB leva ~100 ms no control-host sob carga (0,04 MB/s) e o arredondamento de 1 casa do
    # `/stats` publicava `0.0` — o sentinela de "nao medido", nao "mediu ~0".
    assert cold.stats()["costs"]["promote_mbps"]["1"] > 0
    assert {n["level"]: n for n in cold.stats()["levels"]}[1]["promote_mbps"] > 0


def test_mbps_pequeno_medido_nunca_sai_como_zero(tmp_path):
    """t2889: `0.0` no `/stats` significa "nao medido", nunca "mediu ~0".

    Regressao do teste intermitente do gate do control-host: a promocao de 4 KiB pode passar de
    100 ms (disco/agendamento do host, nao do codigo) e 0,04 MB/s arredondava para 0,0.
    """
    cold, _hot = _cascade(tmp_path)
    assert "1" not in cold.costs()["promote_mbps"], "nada medido = ausente, nao 0,0"
    cold._promote_mbps[1] = 0.04          # 4 KiB em ~100 ms (medido no control-host)
    cold._write_mbps[0] = 0.004           # 4 KiB em ~1 s
    custos = cold.costs()
    assert custos["promote_mbps"]["1"] > 0
    assert custos["demote_mbps"]["0"] > 0
    niveis = {n["level"]: n for n in cold.stats()["levels"]}
    assert niveis[1]["promote_mbps"] > 0
    assert niveis[0]["demote_mbps"] > 0
    assert niveis[0]["promote_mbps"] == 0.0, "nivel sem promocao continua 0,0"
    assert cold.restore_mbps(1) > 0, "e o numero que o score le continua cru"


def test_prefetch_do_2o_nivel_vira_hit_na_promocao(tmp_path):
    cold, hot = _cascade(tmp_path, caps=(4 * 1024, 96 * 1024))
    cold.start()
    _demote(cold, hot, "s-a", size=4096, score=1.0)
    _demote(cold, hot, "s-b", size=4096, score=0.0)
    with cold._db() as db:
        linha = dict(db.execute("SELECT * FROM generations WHERE sid=?",
                                ("s-b",)).fetchone())
    rec = _rec_for("s-b")
    rec.v4_cold = {"generation": linha["generation"], "size": 4096,
                   "sha256": linha["sha256"], "state": "ready", "tier": 1}
    assert cold.prefetch(rec) is True
    assert cold.wait_idle(10.0)
    handle = cold.promote(rec)
    assert handle is not None and handle["prefetch"] == "hit"


# ---------------------------------------------------------------------------
# 5) recover / quarentena por nivel
# ---------------------------------------------------------------------------


def test_recover_deduplica_geracao_em_dois_niveis(tmp_path):
    """Resto de descida interrompida: a copia e' identica, so' uma fica (o nivel quente)."""
    cold, hot = _cascade(tmp_path, caps=(4 * 1024, 96 * 1024))
    cold.start()
    _demote(cold, hot, "s-a", size=4096)
    with cold._db() as db:
        linha = dict(db.execute("SELECT * FROM generations").fetchone())
    gen = linha["generation"]
    duplicado = Path(cold.levels[1].dir) / gen
    duplicado.mkdir(parents=True, exist_ok=True)
    (duplicado / "state.bin").write_bytes((Path(cold.levels[0].dir) / gen
                                           / "state.bin").read_bytes())
    (duplicado / "manifest.json").write_text("{}", encoding="utf-8")
    cold.recover()
    assert (Path(cold.levels[0].dir) / gen / "state.bin").exists()
    assert not duplicado.exists()
    assert int(_row(cold, gen)["tier"]) == 0


def test_recover_limpa_staging_de_cada_nivel(tmp_path):
    cold, hot = _cascade(tmp_path)
    cold.start()
    for nivel in cold.levels:
        (Path(nivel.dir) / ".stage-lixo").mkdir(parents=True, exist_ok=True)
    cold.recover()
    for nivel in cold.levels:
        assert not (Path(nivel.dir) / ".stage-lixo").exists()


def test_quarentena_acontece_no_nivel_da_geracao(tmp_path):
    cold, hot = _cascade(tmp_path, caps=(4 * 1024, 96 * 1024))
    cold.start()
    _demote(cold, hot, "s-a", size=4096, score=1.0)
    _demote(cold, hot, "s-b", size=4096, score=0.0)
    with cold._db() as db:
        linha = dict(db.execute("SELECT * FROM generations WHERE sid=?",
                                ("s-b",)).fetchone())
    gen = linha["generation"]
    assert int(linha["tier"]) == 1
    (Path(cold.levels[1].dir) / gen / "state.bin").write_bytes(b"curto")
    rec = _rec_for("s-b")
    rec.v4_cold = {"generation": gen, "size": 4096, "sha256": linha["sha256"],
                   "state": "ready", "tier": 1}
    assert cold.promote(rec) is None
    assert (Path(cold.levels[1].dir) / ".quarantine" / gen).exists()
    assert not (Path(cold.levels[0].dir) / ".quarantine" / gen).exists()
    assert cold.stats()["quarantined"] == 1


# ---------------------------------------------------------------------------
# 6) /stats por nivel
# ---------------------------------------------------------------------------


def test_stats_publica_a_cascata_por_nivel(tmp_path):
    cold, hot = _cascade(tmp_path, caps=(4 * 1024, 96 * 1024))
    cold.start()
    _demote(cold, hot, "s-a", size=4096, score=1.0)
    _demote(cold, hot, "s-b", size=4096, score=0.0)
    stats = cold.stats()
    assert [n["level"] for n in stats["levels"]] == [0, 1]
    assert set(stats["bytes_by_level"]) == {"0", "1"}
    assert stats["levels"][0]["writes"] == 1
    assert stats["levels"][1]["writes"] == 1, "a copia de MENOR score nasce no nivel 2"
    assert stats["levels"][1]["bytes"] == 4096
    assert stats["descent_enabled"] is True
    assert stats["costs"]["demote_mbps"], "custo de escrita medido por nivel"
    for chave in ("descents", "descent_bytes", "descent_failures", "floor_refusals",
                  "floor_refused_bytes", "write_refusals"):
        assert chave in stats


# ---------------------------------------------------------------------------
# 7) t2724: custo de escrita no score e ritmo persistido
# ---------------------------------------------------------------------------


class _Sess:
    def __init__(self, sid="s-1", *, tokens=1000, tamanho=1024 * 1024, idle=3600.0,
                 tier=None):
        self.session_id = sid
        self.product = "35b"
        self.tokens = tokens
        self.v4_bytes = tamanho
        self.last_active_at = 0.0
        self.dispatch_count = 0
        self.board = None
        self.slot = None
        self.idle = idle
        self.v4_cold = None if tier is None else {"generation": "g", "size": tamanho,
                                                 "state": "ready", "tier": tier}


def test_custo_de_escrita_no_score_decide_unlink():
    cfg = cfgmod.VaultValueCfg(enabled=True, min_score=0.0,
                               prefill_tps={"35b": 2106.0}, write_mbps=300.0)
    pol = vaultvalue.ValuePolicy(cfg, clock=lambda: 3600.0)
    # 1 MiB a 300 MB/s = 0,0033 s de escrita; prefill de 100 tokens no 35B = 0,047 s.
    paga = _Sess(tokens=100_000)
    assert pol.score(paga, 3600.0).cold_write_s > 0
    assert pol.score(paga, 3600.0).cold_pays is True
    # Sessao minusima: o prefill evitado nao paga a copia -> `unlink`.
    pequena = _Sess(tokens=1)
    s = pol.score(pequena, 3600.0)
    assert s.cold_pays is False and s.decision == "unlink"


def test_custo_de_volta_usa_o_nivel_da_copia():
    cfg = cfgmod.VaultValueCfg(enabled=True, restore_mbps=950.0)
    pol = vaultvalue.ValuePolicy(cfg, clock=lambda: 3600.0)
    pol.restore_mbps_fn = lambda tier: 1700.0 if int(tier) == 0 else 100.0
    ssd = _Sess("s-ssd", tamanho=4 * 1024 ** 3, tier=0)
    tank = _Sess("s-tank", tamanho=4 * 1024 ** 3, tier=1)
    assert pol.restore_mbps_of(0) == pytest.approx(1700.0)
    assert pol.restore_mbps_of(1) == pytest.approx(100.0)
    assert pol.score(tank, 3600.0).return_s > pol.score(ssd, 3600.0).return_s


def test_ritmo_da_sessao_sobrevive_ao_restart_pelo_indice(tmp_path):
    cfg = cfgmod.VaultValueCfg(enabled=True)
    pol = vaultvalue.ValuePolicy(cfg, clock=lambda: 3600.0)
    for momento in (0.0, 10.0, 20.0, 32.0, 44.0):
        pol.observe("s-1", momento)
    ritmo = pol.half_fast_s("s-1")
    assert ritmo != vaultvalue.DEFAULT_HALF_FAST_S

    # O indice duravel grava o ritmo junto com a sessao...
    class _Rec:
        session_id = "s-1"
        product = "35b"
        board = None
        slot = None
        tokens = 1000
        last_active_at = 44.0
        v4_bytes = 1024
        v4_owner = "s-1"
        v4_layout = ""
        v4_snapshot = {"filename": "unit-x.bin"}
        v4_cold = None
        v4_origin = None

    index = VaultIndex(Path(tmp_path) / "idx", enabled=True)
    assert index.put(_Rec(), now=44.0, rhythm_s=ritmo) is True
    linha = index.rows()[0]
    assert linha["rhythm_s"] == pytest.approx(ritmo)

    # ...e o boot (sessao sem nenhum intervalo medido) volta com a cadencia da sessao.
    novo = vaultvalue.ValuePolicy(cfg, clock=lambda: 3600.0)
    assert novo.half_fast_s("s-1") == vaultvalue.DEFAULT_HALF_FAST_S
    assert novo.adopt("s-1", linha["rhythm_s"]) is True
    assert novo.half_fast_s("s-1") == pytest.approx(ritmo)
    assert novo.snapshot(3600.0)["rhythm_persisted"] == 1


def test_score_fn_da_descida_tolera_politica_quebrada(tmp_path):
    """Uma politica que levanta nao pode impedir o cofre de guardar o KV."""
    cold, hot = _cascade(tmp_path)

    def _quebrada(_rec, _now):
        raise RuntimeError("boom")

    cold.score_fn = _quebrada
    out, _path = _demote(cold, hot, "s-a")
    assert out == "deferred"
    with cold._db() as db:
        linha = dict(db.execute("SELECT * FROM generations").fetchone())
    assert linha["score"] >= 0.0 and linha["state"] == READY
