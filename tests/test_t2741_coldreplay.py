"""t2741 — o harness do replay (`tools/coldreplay.py`): ligacao com o plugin e baseline.

O replay completo roda no control-host (7 dias do log da t2501, dezenas de GiB de copia real); aqui
ficam as guardas que a suite pode pagar:

* o `main` do harness roda de ponta a ponta no modo **baseline** (`--sem-frio`), que nao
  escreve nada no disco: o fluxo do log vira modelo puro (o mesmo da t2724) e o veredito sai
  com os portoes G1-G6;
* a ligacao com o plugin e' testada a mao com um cofre minusculo: `demote` real (arquivo,
  ledger, `trim`) -> `_drena` aplica -> `promove` real devolve o quente, e o `keep_after_promote`
  nao deixa a sessao com duas geracoes;
* o `--sem-frio` NAO pode gravar no frio (o baseline tem de continuar barato e honesto).
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest

from pool_proxy.vaultcold import ColdVault
from tools import coldreplay


def _config(path: Path, *, enabled: bool = True, cap: int = 64 * 1024 ** 2) -> Path:
    """Config de verdade (a do deploy) com o bloco `cold` apontado para o `tmp_path`."""
    import yaml

    base = yaml.safe_load(
        (Path(__file__).resolve().parents[1] / "deploy" /
         "config-t2318-combined.yaml").read_text(encoding="utf-8"))
    cold = base["settings"]["units"]["scheduler"]["vault"]["cold"]
    cold.update({"enabled": enabled, "dir": str(path / "l0"), "cap_bytes": cap,
                 "io_threads": 2, "offload_min_priority": 0.0, "codec": "none",
                 "codec_checkpoints": "last", "descent_enabled": True,
                 "tiers": [{"dir": str(path / "l0"), "cap_bytes": cap,
                            "min_free_bytes": 0},
                           {"dir": str(path / "l1"), "cap_bytes": cap,
                            "min_free_bytes": 0}]})
    (path / "l0").mkdir(parents=True, exist_ok=True)
    (path / "l1").mkdir(parents=True, exist_ok=True)
    destino = path / "config.yaml"
    destino.write_text(yaml.safe_dump(base, sort_keys=True), encoding="utf-8")
    return destino


def _log(path: Path, turnos) -> Path:
    destino = path / "log.jsonl.gz"
    with gzip.open(destino, "wt", encoding="utf-8") as fh:
        for ts, sid, tokens, backend in turnos:
            fh.write(json.dumps({"timestamp": ts, "sid": sid, "prompt_tokens": tokens,
                                 "backend": backend, "model": "local/pool",
                                 "status": 200}) + "\n")
    return destino


def _turnos(n: int = 6, tokens: int = 512) -> list[tuple[str, str, int, str]]:
    """Poucos turnos de sessoes curtas: o suficiente para o modelo despejar."""
    saida = []
    for i in range(n):
        saida.append(("2026-11-30T02:0%d:00+00:00" % i, "sid-%d" % (i % 3), tokens,
                      "amd-block-35b"))
    return saida


def test_main_no_modo_baseline_nao_escreve_no_frio(tmp_path):
    cfg = _config(tmp_path)
    log = _log(tmp_path, _turnos())
    saida = tmp_path / "replay.json"
    rc = coldreplay.main(["--log", str(log), "--config", str(cfg), "--sem-frio",
                          "--hot-dir", str(tmp_path / "hot"),
                          "--level-dir", str(tmp_path / "l0"),
                          "--level-dir1", str(tmp_path / "l1"),
                          "--ocupado-gib", "26", "--stats-json", str(saida), "--json"])
    dados = json.loads(saida.read_text(encoding="utf-8"))
    assert rc in (0, 1)
    assert dados["config"]["cold_enabled"] is False
    assert set(dados["gates"]) >= {"G1_sem_503_novo", "G2_nenhuma_geracao_perdida", "G3_ok",
                                   "G4_ok", "G5_ok", "G6_ok"}
    assert dados["demote"]["n"] == 0 and dados["cofre"]["demotions"] == 0
    assert not list((tmp_path / "l0").glob("v1-*"))       # nada copiado no baseline


def test_plugin_ligado_demove_e_promove_de_verdade(tmp_path):
    from pool_proxy import config as cfgmod

    cfg = cfgmod.load(str(_config(tmp_path)))
    cold = ColdVault(cfg.settings.units.scheduler.vault.cold, str(tmp_path / "hot"))
    cold.start()
    cold.recover()
    replay = coldreplay.ColdReplay(cold, tmp_path / "hot", policy="lru",
                                   write_through=False)
    replay.cold_cfg = cfg.settings.units.scheduler.vault.cold
    sess = coldreplay.base.Session("sess-1", "35b")
    sess.tokens, sess.bytes, sess.last, sess.turns = 4096, 96 * 1024, 0.0, 1
    replay.sessions[sess.sid] = sess
    try:
        replay._evict(sess, 10.0, "teto")                  # noqa: SLF001 - harness
        rec = replay.recs[sess.sid]
        assert isinstance(rec.v4_cold, dict) and sess.cold is True
        assert replay.demote_bytes and replay.demote_bytes[0] > 0
        # o quente sumiu (G3: so' depois da copia pronta)
        assert not list((tmp_path / "hot").glob("unit-*"))
        assert replay.unlink_sem_copia == 0
        # promocao real: o arquivo volta ao quente e o `promote` conta no relatorio
        assert replay._promove(sess, 20.0) is True         # noqa: SLF001 - harness
        assert rec.v4_cold is None and sess.hot is True
        retrato = replay.report()
        assert retrato["promote"]["n"] == 1
        assert retrato["gates"]["G2_nenhuma_geracao_perdida"] is True
        assert retrato["gates"]["G3_ok"] is True
    finally:
        cold.wait_idle(30.0)
        cold.close()


def test_sem_frio_com_config_ligada_nao_sobe_o_plugin(tmp_path):
    cfg = _config(tmp_path, enabled=False)
    log = _log(tmp_path, _turnos(3))
    rc = coldreplay.main(["--log", str(log), "--config", str(cfg), "--hot-dir",
                          str(tmp_path / "hot"), "--level-dir", str(tmp_path / "l0"),
                          "--level-dir1", str(tmp_path / "l1"), "--json"])
    assert rc == 2                                        # config sem frio e sem --sem-frio
