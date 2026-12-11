"""t2741 — corte de checkpoints SEM codec, voltas de codec por sessao e coerencia do
`keep_after_promote`.

O que este arquivo cobra (brief `ai_docs/briefs/t-cofre-ligar-frio.md`, item 2):

* `codec_checkpoints: last` **sem** codec (`codec: none`) e' o corte do apendice `SCKP` na
  copia crua (`trim_checkpoints`): o membro frio fica menor, nenhum byte do estado muda,
  `stats.trim_writes` conta a passagem e `codec_laps` continua 0 (corte nao e' codec);
* recusa do corte (cauda que nao fecha) cai na copia crua INTEIRA — a sessao nunca se perde
  pelo corte — e `trim_refusals` conta a ocorrencia;
* a promocao do membro cortado confere o digest do **arquivo cortado** (o da origem nao
  serviria de invariante) e nao manda nada para quarentena;
* `codec_laps` conta as voltas de `encode`+`decode` da LInhagem: o `promote` devolve o numero
  da geracao ao `rec` e o `demote` soma 1 so' quando o codec roda; o ledger e o `/stats`
  publicam `max`/`over_2` (o alerta e' `> 2`, t2738 #1);
* `keep_after_promote` coerente: uma sessao tem no maximo UMA geracao `ready` — a varredura
  (`expire`) descarta a superada, sem tocar em geracao em voo.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from test_t2738_checkpoints import _blob, _cold, _Rec, _scan      # noqa: E402

from pool_proxy.config import validate                            # noqa: E402
from pool_proxy.config.schema import VaultColdCfg                 # noqa: E402
from pool_proxy.obs import metrics as obsmod                      # noqa: E402
from pool_proxy.vaultcold import ColdVault                        # noqa: E402


def _demote(vault: ColdVault, rec, path: Path) -> dict:
    """Demove e devolve a referencia `ready` (a copia pode terminar em voo)."""
    ref = vault.demote(rec, Path(path), "teste")
    if not isinstance(ref, dict):
        vault.wait_idle(timeout=60.0)
        row = vault._row_for_hot(Path(path).name)
        ref = vault._ref(row) if row else None
    assert isinstance(ref, dict), "a copia fria nao ficou pronta"
    return ref


# ---------------------------------------------------------------------------
# 1) corte sem codec (`codec: none` + `codec_checkpoints: last`)
# ---------------------------------------------------------------------------


def test_trim_sem_codec_diminui_o_membro_e_promove_o_cortado(tmp_path):
    src = _blob(tmp_path / "state.bin", checkpoints=3)
    vault = _cold(tmp_path, codec="none", codec_checkpoints="last")
    try:
        rec = _Rec("sess-trim")
        ref = _demote(vault, rec, Path(src["path"]))
        assert ref["codec"] == "none"                    # copia crua, sem envelope
        assert ref["size"] < src["size"]                 # o corte tirou 2 checkpoints
        assert ref["stored"] == ref["size"]              # cru: disco == estado logico
        assert ref["codec_laps"] == 0                    # corte de bytes nao e' codec
        # o membro no frio e' o blob cortado: 1 checkpoint (o de maior `pos_max`)
        _lay, _reg, ck = _scan(str(vault.levels[0].dir / ref["generation"] / "state.bin"))
        assert len(ck) == 1 and ck[0]["pos_max"] == 100 + 37 * 2
        numeros = vault.stats()
        assert numeros["trim_writes"] == 1 and numeros["trim_refusals"] == 0
        assert numeros["codec_checkpoints_dropped"] == 2
        assert numeros["codec_checkpoint_bytes_dropped"] > 0
        assert numeros["codec_laps_max"] == 0 and numeros["codec_laps_over_2"] == 0
        # promocao: o arquivo volta com o tamanho logico e SEM quarentena
        rec.v4_cold = ref
        handle = vault.promote(rec)
        assert isinstance(handle, dict)
        assert handle["bytes"] == ref["size"]
        assert (tmp_path / handle["filename"]).stat().st_size == ref["size"]
        assert vault.stats()["quarantined"] == 0 and vault.stats()["failures"] == 0
        # e o estado que voltou e' o cortado (1 checkpoint), nao a origem
        _l, _r, ck2 = _scan(str(tmp_path / handle["filename"]))
        assert len(ck2) == 1
    finally:
        vault.wait_idle(timeout=60.0)
        vault.close()


def test_trim_recusado_cai_na_copia_crua_inteira(tmp_path):
    src = _blob(tmp_path / "state.bin", checkpoints=0, dft=b"", spec=b"")
    with open(src["path"], "ab") as fh:
        fh.write(b"ZZZZ" + b"\0" * 32)                   # cauda desconhecida: trim recusa
    vault = _cold(tmp_path, codec="none", codec_checkpoints="last")
    try:
        ref = _demote(vault, _Rec("sess-cru"), Path(src["path"]))
        assert ref["size"] == Path(src["path"]).stat().st_size
        assert vault.stats()["trim_refusals"] == 1
        assert vault.stats()["trim_writes"] == 0
    finally:
        vault.wait_idle(timeout=60.0)
        vault.close()


def test_trim_all_e_o_caminho_de_hoje(tmp_path):
    src = _blob(tmp_path / "state.bin", checkpoints=3)
    vault = _cold(tmp_path, codec="none", codec_checkpoints="all")
    try:
        ref = _demote(vault, _Rec("sess-all"), Path(src["path"]))
        assert ref["size"] == Path(src["path"]).stat().st_size
        assert vault.stats()["trim_writes"] == 0
    finally:
        vault.wait_idle(timeout=60.0)
        vault.close()


# ---------------------------------------------------------------------------
# 2) voltas de codec por sessao
# ---------------------------------------------------------------------------


def test_codec_laps_soma_uma_por_volta_e_o_alerta_enxerga(tmp_path):
    src = _blob(tmp_path / "state.bin", checkpoints=3)
    vault = _cold(tmp_path, codec="tq3", codec_checkpoints="all")
    rec = _Rec("sess-voltas")
    rec.v4_codec_laps = 0
    atual = Path(src["path"])
    try:
        for volta in (1, 2, 3):
            ref = _demote(vault, rec, atual)
            assert ref["codec"] == "tq3"
            assert ref["codec_laps"] == volta
            numeros = vault.stats()
            assert numeros["codec_laps_max"] == volta
            assert numeros["codec_laps_over_2"] == (1 if volta > 2 else 0)
            # promocao: o estado volta ao quente com a linhagem da geracao
            rec.v4_cold = ref
            rec.v4_snapshot = None
            handle = vault.promote(rec)
            assert isinstance(handle, dict)
            assert rec.v4_codec_laps == volta
            atual = tmp_path / handle["filename"]
        # o alerta le' o gauge e dispara ACIMA de 2 (nao em 2)
        m = obsmod.Metrics()
        m.set_scheduler_vault_codec_laps(3, 1)
        texto = m.render([])
        assert "pool_scheduler_vault_codec_laps_max 3" in texto
        assert "pool_scheduler_vault_codec_laps_over_2 1" in texto
    finally:
        vault.wait_idle(timeout=60.0)
        vault.close()


def test_gauge_de_voltas_so_existe_com_o_frio_ligado():
    m = obsmod.Metrics()
    assert "pool_scheduler_vault_codec_laps_max" not in m.render([])
    m.set_scheduler_vault_codec_laps(0, 0)               # frio ligado, nenhuma volta
    texto = m.render([])
    assert "pool_scheduler_vault_codec_laps_max 0" in texto
    assert "pool_scheduler_vault_codec_laps_over_2 0" in texto


def test_alerta_de_voltas_de_codec(tmp_path):
    from tools import pp_alert

    # serie ausente (frio desligado) nao alerta
    vazio = pp_alert.avaliar({"pool_setup_switches_15m": 0.0})
    assert vazio["codec_laps_alert"] is False and vazio["codec_laps_max"] is None
    # 2 voltas ainda e' o limite (alerta so' ACIMA de 2, t2738 #1)
    dois = pp_alert.avaliar({"pool_setup_switches_15m": 0.0},
                            codec_laps_max=2.0, codec_laps_over_2=1.0)
    assert dois["codec_laps_alert"] is False
    tres = pp_alert.avaliar({"pool_setup_switches_15m": 0.0},
                            codec_laps_max=3.0, codec_laps_over_2=1.0)
    assert tres["codec_laps_alert"] is True
    item = pp_alert.montar_item_codec_laps(tres)
    assert item["chave"] == pp_alert.CODEC_LAPS_CHAVE
    assert "voltas de codec" in item["titulo"]
    assert "codec: none" in item["contexto"]             # o rollback de uma linha


# ---------------------------------------------------------------------------
# 3) `keep_after_promote` coerente: no maximo uma geracao `ready` por sessao
# ---------------------------------------------------------------------------


def test_keep_after_promote_nao_acumula_geracao_da_mesma_sessao(tmp_path):
    a = _blob(tmp_path / "state-a.bin", checkpoints=3)
    b = _blob(tmp_path / "state-b.bin", checkpoints=3, seed=9)
    vault = _cold(tmp_path, codec="none", keep_after_promote=True)
    try:
        rec = _Rec("sess-dup")
        ref_a = _demote(vault, rec, Path(a["path"]))
        rec.v4_cold = ref_a
        handle = vault.promote(rec)
        assert isinstance(handle, dict)
        # `keep_after_promote: true` mantem a geracao promovida (duplicata do quente)
        assert vault.stats()["generations"] == 1
        # a sessao segue e e' demovida de novo: geracao nova
        rec.v4_cold = None
        ref_b = _demote(vault, rec, Path(b["path"]))
        assert ref_b["generation"] != ref_a["generation"]
        assert vault.stats()["generations"] == 2          # ate' a varredura
        out = vault.expire()
        assert out.get("superseded") == 1
        numeros = vault.stats()
        assert numeros["generations"] == 1                # so' a mais nova fica
        assert numeros["superseded"] == 1
        assert vault._row(ref_b["generation"]) is not None
        assert vault._row(ref_a["generation"]) is None
    finally:
        vault.wait_idle(timeout=60.0)
        vault.close()


def test_supersede_nao_toca_em_geracao_de_outra_sessao(tmp_path):
    a = _blob(tmp_path / "state-a.bin", checkpoints=2)
    b = _blob(tmp_path / "state-b.bin", checkpoints=2, seed=11)
    vault = _cold(tmp_path, codec="none")
    try:
        _demote(vault, _Rec("sess-1"), Path(a["path"]))
        _demote(vault, _Rec("sess-2"), Path(b["path"]))
        out = vault.expire()
        assert not out.get("superseded")
        assert vault.stats()["generations"] == 2
    finally:
        vault.wait_idle(timeout=60.0)
        vault.close()


# ---------------------------------------------------------------------------
# 4) config: `last` sem codec e' valido e chega intacto ao plugin
# ---------------------------------------------------------------------------


def test_config_aceita_corte_sem_codec():
    cru = {"enabled": True, "codec": "none", "codec_checkpoints": "last",
           "codec_recurrent": "none"}
    cfg = validate._vault_cold(cru)
    assert cfg.codec == "none" and cfg.codec_checkpoints == "last"


def test_plugin_nao_rebaixa_o_corte_com_codec_none(tmp_path):
    cfg = VaultColdCfg(enabled=True, dir=str(tmp_path / "cold"), cap_bytes=1024 ** 3,
                       codec="none", codec_checkpoints="last")
    vault = ColdVault(cfg, str(tmp_path))
    try:
        assert vault.codec_checkpoints == "last"
        assert vault.stats()["codec_checkpoints"] == "last"
        blob = json.dumps(vault.stats())
        assert '"codec_laps_max": 0' in blob and '"trim_writes": 0' in blob
    finally:
        vault.close()
