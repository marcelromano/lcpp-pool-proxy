"""t2720 (#2 do brief `t-pool-admissao-p3`) — o digest do frio sai da propria copia.

O que a t2716 mediu (work/t2716/medicoes.md §3): o `demote` levava **14,2 s** para um blob
de 3,4 GiB e **2,4 s** sem o verify — a segunda passada de `sha256` (`_sha256(path)` depois
do `os.replace`) custava ~12 s dos 14, mais que a copia. O `promote`/prefetch nunca tiveram
esse problema porque hasheiam o stream que ja' esta' passando.

Esta suite prova o conserto e os dois lados dele:

1. o `demote` calcula o sha256 **durante** a copia e guarda no ledger — a segunda leitura
   nao acontece (o `_sha256` de releitura nao e' chamado);
2. a **promocao continua conferindo** o digest: copia corrompida do mesmo tamanho vira
   quarentena, nunca restauracao silenciosa;
3. geracao antiga sem digest (criada com `verify_async: false`) e' **completada** pela
   promocao: verificar deixa de ser opcional por heranca;
4. `verify_reread: true` devolve a releitura independente (rollback de 1 chave) e
   `verify_reread` sem `verify_async` e' recusado pela config.

Sem GPU e sem `/kvslots*`: `tmp_path` com o harness da t2503.
"""
from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, os.path.dirname(__file__))

from test_t2503_vault_cold import (  # noqa: E402  (harness da t2503)
    _cold_vault,
    _hotdir,
    _make,
    _put_snapshot,
    _raw_config,
)

from pool_proxy import config as cfgmod  # noqa: E402
from pool_proxy import vaultcold  # noqa: E402


def _row(cold, generation: str) -> dict:
    with cold._db() as db:
        row = db.execute("SELECT * FROM generations WHERE generation=?",
                         (str(generation),)).fetchone()
    return dict(row)


def _setup(tmp_path, *, cold_over=None):
    hot = _hotdir(tmp_path / "hot")
    sched, _park, _clock, _cfg = _make(hot,
                                       vault={"cold": {"enabled": True},
                                              "index": {"enabled": True}},
                                       index_dir=tmp_path / "idx")
    cold = _cold_vault(tmp_path, hot_dir=hot, **dict(cold_over or {}))
    sched.vault_cold = cold
    return sched, cold, hot


def _demote(sched, cold, hot, sid="s-frio", size=4096):
    rec, path = _put_snapshot(hot, sched, sid, size=size, age_s=7 * 3600)
    sched.sweep_vault()
    assert cold.wait_idle(10.0)
    sched.sweep_vault()                 # drena as conclusoes: libera o quente
    assert isinstance(rec.v4_cold, dict), "a sessao nao foi demovida"
    return rec, path


# ---------------------------------------------------------------------------
# 1) o digest sai da copia (uma passada)
# ---------------------------------------------------------------------------


def test_demote_calcula_o_sha256_na_copia_sem_reler_o_frio(tmp_path, monkeypatch):
    sched, cold, hot = _setup(tmp_path)
    chamadas: list[str] = []
    original = vaultcold._sha256

    def espiao(path):
        chamadas.append(str(path))
        return original(path)

    monkeypatch.setattr(vaultcold, "_sha256", espiao)
    rec, path = _demote(sched, cold, hot)
    gen = rec.v4_cold["generation"]
    frio = tmp_path / "cold" / gen / "state.bin"
    # o digest e' o do conteudo (a copia aconteceu e esta' correta)
    assert _row(cold, gen)["sha256"] == hashlib.sha256(frio.read_bytes()).hexdigest()
    # e NAO houve releitura do arquivo frio: a unica leitura foi a da copia
    assert chamadas == [], f"o demote releu o frio para hashear: {chamadas}"
    assert not path.exists()            # o quente foi liberado (copia pronta e verificavel)


def test_promocao_confere_o_digest_e_quarentena_a_copia_adulterada(tmp_path):
    sched, cold, hot = _setup(tmp_path)
    rec, _path = _demote(sched, cold, hot, size=4096)
    gen = rec.v4_cold["generation"]
    frio = tmp_path / "cold" / gen / "state.bin"
    # mesmo TAMANHO, conteudo diferente: so' o sha256 pega (o `stat` de O(1) nao pega)
    dados = bytearray(frio.read_bytes())
    dados[0] ^= 0xFF
    frio.write_bytes(bytes(dados))
    assert cold.stats()["quarantined"] == 0
    import asyncio
    assert asyncio.run(sched._vault_promote(rec)) is False
    assert cold.stats()["quarantined"] == 1
    assert rec.v4_cold is None or rec.v4_snapshot is None
    # nada foi materializado no quente
    assert not any(p.name.startswith("unit-cold-") for p in hot.iterdir())


def test_verify_async_desligado_nao_grava_digest(tmp_path):
    """Rollback: sem digest nao ha comparacao — o comportamento da t2503 sem verify."""
    sched, cold, hot = _setup(tmp_path, cold_over={"verify_async": False})
    rec, _path = _demote(sched, cold, hot, size=2048)
    gen = rec.v4_cold["generation"]
    assert _row(cold, gen)["sha256"] == ""
    assert cold.stats()["verify_digest"] is False


def test_releitura_independente_atras_da_flag(tmp_path, monkeypatch):
    """`verify_reread: true` = o caminho caro de antes, com a divergencia contada."""
    sched, cold, hot = _setup(tmp_path, cold_over={"verify_reread": True})
    chamadas: list[str] = []
    original = vaultcold._sha256

    def espiao(path):
        chamadas.append(str(path))
        return original(path)

    monkeypatch.setattr(vaultcold, "_sha256", espiao)
    _rec, _path = _demote(sched, cold, hot)
    assert len(chamadas) == 1, "a releitura independente tem de acontecer uma vez"
    assert cold.stats()["verify_reread"] is True
    assert cold.stats()["reread_mismatches"] == 0


def test_releitura_que_diverge_vira_quarentena(tmp_path, monkeypatch):
    sched, cold, hot = _setup(tmp_path, cold_over={"verify_reread": True})
    monkeypatch.setattr(vaultcold, "_sha256", lambda path: "0" * 64)
    rec, _path = _put_snapshot(hot, sched, "s-ruim", size=1024, age_s=7 * 3600)
    sched.sweep_vault()
    assert cold.wait_idle(10.0)
    sched.sweep_vault()
    # t2728: a varredura seguinte TENTA de novo (a linha que falhou nao e' cache de erro) e
    # o numero de tentativas dependia do instante em que a thread de I/O terminava — a
    # corrida existia na base (com 0,3 s de espera ela da' 2 la' tambem). Esperar o pool
    # ocioso antes de ler o retrato e' o que torna o teste determinista; o que importa
    # continua cobrado: a divergencia e' contada, nada vira geracao `ready` e o quente fica.
    assert cold.wait_idle(10.0)
    assert cold.stats()["reread_mismatches"] >= 1
    assert cold.stats()["failures"] >= 1
    assert cold.stats()["generations"] == 0


# ---------------------------------------------------------------------------
# 2) a promocao completa o digest de geracao antiga
# ---------------------------------------------------------------------------


async def test_promocao_grava_o_digest_de_geracao_sem_sha(tmp_path):
    """Geracao criada sem digest: o `promote` mede o stream e grava (proxima ja' compara)."""
    sched, cold, hot = _setup(tmp_path, cold_over={"verify_async": False})
    rec, _path = _demote(sched, cold, hot, size=2048)
    gen = rec.v4_cold["generation"]
    assert _row(cold, gen)["sha256"] == ""
    assert await sched._vault_promote(rec) is True
    frio = tmp_path / "cold" / gen / "state.bin"
    assert _row(cold, gen)["sha256"] == hashlib.sha256(frio.read_bytes()).hexdigest()
    # e a partir daqui a copia adulterada e' pega
    dados = bytearray(frio.read_bytes())
    dados[-1] ^= 0xFF
    frio.write_bytes(bytes(dados))
    rec.v4_cold = {"generation": gen, "hot": rec.v4_snapshot["filename"]
                   if rec.v4_snapshot else "", "size": 2048}
    assert await sched._vault_promote(rec) is False
    assert cold.stats()["quarantined"] == 1


# ---------------------------------------------------------------------------
# 3) config
# ---------------------------------------------------------------------------


def test_config_recusa_releitura_sem_digest():
    with pytest.raises(ValueError, match="verify_reread exige verify_async"):
        cfgmod.from_dict(_raw_config({"cold": {"verify_reread": True, "verify_async": False}}))
    cfg = cfgmod.from_dict(_raw_config({"cold": {"verify_reread": True}}))
    cold = cfg.settings.units.scheduler.vault.cold
    assert cold.verify_reread is True and cold.verify_async is True
    # default: sem releitura (o conserto da t2720 vale sem configurar nada)
    padrao = cfgmod.from_dict(_raw_config({"cold": {}}))
    assert padrao.settings.units.scheduler.vault.cold.verify_reread is False
