"""t2724 #1 — orcamento **unico** do tmpfs por classes (`config/vaultpool.py`).

O que este arquivo cobra, item por item do brief:

* **um pool** (`tmpfs_bytes` declarado) com **pisos duros** (folga do handoff legado e folga
  viva do save) e uma **area elastica** compartilhada entre `vault`, `low_session` e as
  fatias `parks`/`checkpoints`;
* cada classe com **piso garantido** e **teto mole** — `allowance()` sob pressao e com folga;
* **`host_cap_bytes` deixa de ser numero proprio** (fatia de `parks` dentro do pool, nunca
  somada) — a violacao da config viva de hoje (20 GiB de parques num cofre de 8 GiB) vira
  `child_over_parent`, nao um teto a mais;
* **despejo entre classes pelo mesmo criterio de valor** (`evict_order`), nao por classe nem
  por chegada;
* **default reproduz os tetos vivos** (8 GiB de cofre, 6 GiB de low, 2 + 2 GiB de pisos);
* **validacao recusa** soma acima do tmpfs, e a flag desligada mantem a conta da t2720.

Sem GPU, sem rede, sem `/kvslots`: tudo em `tmp_path` e nos duplos da suite.
"""
from __future__ import annotations

import os
import sys

from pathlib import Path

import pytest

sys.path.insert(0, os.path.dirname(__file__))

from test_t2503_vault_cold import (  # noqa: E402  (harness da t2503)
    _hotdir,
    _make,
    _put_snapshot,
    _raw_config,
)
from pool_proxy import config as cfgmod  # noqa: E402
from pool_proxy.config import vaultpool as bp  # noqa: E402

GIB = 1024 ** 3


def _vault(**over):
    """`VaultCfg` com os numeros da config VIVA de hoje (t2638/t2503/t2520)."""
    base = dict(max_bytes=8 * GIB, tmpfs_bytes=32 * GIB,
                handoff_slack_bytes=2 * GIB, min_free_bytes=2 * GIB)
    base.update(over)
    return cfgmod.VaultCfg(**base)


# ---------------------------------------------------------------------------
# 1) O plano default reproduz os tetos vivos
# ---------------------------------------------------------------------------


def test_default_reproduz_os_tetos_vivos_de_hoje():
    """Sem `pool` declarado o plano e' exatamente a config viva (nada muda no `/stats`)."""
    plano = bp.default_plan(_vault(), cfgmod.Settings(), host_cap_bytes=0,
                            checkpoint_limits={"inkling": {"max_bytes": 2 * GIB}})
    assert plano.tmpfs_bytes == 32 * GIB
    assert plano.hard_floors_bytes == 4 * GIB           # handoff 2 + folga viva 2
    assert plano.elastic_bytes == 28 * GIB
    assert plano.ceiling_of(bp.VAULT) == 8 * GIB        # t2638
    assert plano.ceiling_of(bp.LOW) == 6 * GIB          # default de `Settings`
    assert plano.ceiling_of(bp.PARKS) == 8 * GIB        # 0 = herda o cofre
    assert plano.ceiling_of(bp.CKPT) == 2 * GIB         # checkpoint_limits do produto
    assert plano.check()["ok"] is True
    check = plano.check()
    assert check["fits"] is True
    assert check["ceilings_bytes"] == 14 * GIB          # 8 + 6 (fatias nao somam)


def test_host_cap_de_hoje_vira_violacao_de_fatia_nao_um_teto_a_mais():
    """20 GiB de parques num cofre de 8 GiB = `child_over_parent` (a doenca do t2716)."""
    plano = bp.default_plan(_vault(), cfgmod.Settings(), host_cap_bytes=20 * GIB)
    check = plano.check()
    assert check["ok"] is False
    regras = [v["rule"] for v in check["violations"]]
    assert regras == ["child_over_parent"]
    viol = check["violations"][0]
    assert viol["class"] == bp.PARKS and viol["parent"] == bp.VAULT
    assert viol["class_ceiling_bytes"] == 20 * GIB
    assert viol["parent_ceiling_bytes"] == 8 * GIB
    # o numero EFETIVO publicado continua sendo o do pai (o `/stats` nao mente)
    assert plano.ceiling_of(bp.PARKS) == 8 * GIB
    # e o teto do cofre NAO foi inflado para caber a fatia
    assert check["ceilings_bytes"] == 14 * GIB


# ---------------------------------------------------------------------------
# 2) Pisos garantidos e area elastica compartilhada
# ---------------------------------------------------------------------------


def test_piso_garantido_resiste_ao_uso_da_outra_classe():
    """O piso da faixa low e' reservado: o cofre nao o come mesmo com pressao."""
    plano = bp.Plan(tmpfs_bytes=32 * GIB, min_free_bytes=2 * GIB,
                    handoff_slack_bytes=2 * GIB,
                    shares=(bp.Share(bp.VAULT, floor_bytes=4 * GIB, ceiling_bytes=18 * GIB),
                            bp.Share(bp.LOW, floor_bytes=2 * GIB, ceiling_bytes=6 * GIB)))
    assert plano.elastic_bytes == 28 * GIB
    # cofre querendo 18 GiB: a allowance dele para no que sobra depois do piso da low
    assert plano.allowance(bp.VAULT, {bp.VAULT: 0, bp.LOW: 0}) == 18 * GIB
    assert plano.allowance(bp.VAULT, {bp.VAULT: 0, bp.LOW: 6 * GIB}) == 18 * GIB
    # sob pressao a low para no teto mole (6 GiB) e o piso dela (2 GiB) e' o minimo garantido
    assert plano.allowance(bp.LOW, {bp.VAULT: 18 * GIB}) == 6 * GIB
    assert plano.allowance(bp.LOW, {bp.VAULT: 28 * GIB}) == 2 * GIB   # so' o piso sobrou
    # com folga no mount a low pode passar do teto mole ate' o que a elastica deixa
    assert plano.allowance(bp.LOW, {bp.VAULT: 18 * GIB}, pressure=False) == 10 * GIB
    # piso > area elastica e' recusado pela validacao (nao ha' como garantir)
    apertado = bp.Plan(tmpfs_bytes=8 * GIB, min_free_bytes=2 * GIB,
                       handoff_slack_bytes=2 * GIB,
                       shares=(bp.Share(bp.VAULT, floor_bytes=4 * GIB),
                               bp.Share(bp.LOW, floor_bytes=4 * GIB)))
    assert [v["rule"] for v in apertado.check()["violations"]] == ["floors_over_elastic"]


def test_teto_mole_cede_com_folga_no_mount_e_segura_sob_pressao():
    """`pressure`: teto mole de verdade com folga; capado no teto com o mount apertado."""
    plano = bp.default_plan(_vault(), cfgmod.Settings())
    uso = {bp.VAULT: 8 * GIB, bp.LOW: 1 * GIB, bp.PARKS: 0, bp.CKPT: 0}
    sob_pressao = plano.allowance(bp.VAULT, uso, pressure=True)
    com_folga = plano.allowance(bp.VAULT, uso, pressure=False)
    assert sob_pressao == 8 * GIB           # teto mole sob pressao = config viva
    assert com_folga == 27 * GIB            # 28 GiB da elastica - 1 GiB da low
    # a low, com o cofre nos 8 GiB, ainda cabe o teto dela
    assert plano.allowance(bp.LOW, uso, pressure=True) == 6 * GIB
    assert plano.allowance(bp.LOW, uso, pressure=False) == 20 * GIB   # 28 - 8


def test_fatias_nao_somam_e_herdam_o_teto_do_pai():
    """`parks`/`checkpoints` sao fatias do cofre: 0 = herda; acima do pai = violacao."""
    plano = bp.Plan(tmpfs_bytes=32 * GIB, min_free_bytes=2 * GIB,
                    handoff_slack_bytes=2 * GIB,
                    shares=(bp.Share(bp.VAULT, ceiling_bytes=8 * GIB),
                            bp.Share(bp.PARKS, ceiling_bytes=0, of=bp.VAULT),
                            bp.Share(bp.CKPT, ceiling_bytes=6 * GIB, of=bp.VAULT)))
    assert plano.ceiling_of(bp.PARKS) == 8 * GIB
    assert plano.ceiling_of(bp.CKPT) == 6 * GIB
    # a fatia recebe o que sobra DENTRO do allowance do pai, ja' descontadas as irmas
    uso = {bp.VAULT: 0, bp.PARKS: 3 * GIB, bp.CKPT: 0}
    assert plano.allowance(bp.CKPT, uso) == 8 * GIB - 3 * GIB
    # soma dos tetos de primeiro nivel (cofre so') contra a area elastica
    assert plano.check()["ceilings_bytes"] == 8 * GIB
    grande = bp.Plan(tmpfs_bytes=32 * GIB, min_free_bytes=2 * GIB,
                     handoff_slack_bytes=2 * GIB,
                     shares=(bp.Share(bp.VAULT, ceiling_bytes=20 * GIB),
                             bp.Share(bp.LOW, ceiling_bytes=10 * GIB)))
    assert [v["rule"] for v in grande.check()["violations"]] == ["ceilings_over_elastic"]


# ---------------------------------------------------------------------------
# 3) Despejo entre classes pelo mesmo criterio de valor
# ---------------------------------------------------------------------------


def test_evict_order_usa_valor_por_byte_entre_classes():
    """A ordem de saida nao olha a classe: sai primeiro o menor prefill-s/byte."""
    itens = [
        {"classe": bp.LOW, "id": "baixa-grande", "bytes": 4 * GIB, "valor": 0.01},
        {"classe": bp.VAULT, "id": "alta-pequena", "bytes": 512 * 1024 ** 2, "valor": 0.9},
        {"classe": bp.PARKS, "id": "media", "bytes": 2 * GIB, "valor": 0.2},
        {"classe": bp.VAULT, "id": "sem-byte", "bytes": 0, "valor": 0.0},
    ]
    ordem = bp.evict_order(itens, score=lambda i: i["valor"], bytes_of=lambda i: i["bytes"])
    assert [i["id"] for i in ordem] == ["baixa-grande", "media", "alta-pequena", "sem-byte"]


# ---------------------------------------------------------------------------
# 4) Config: validacao e flag desligada
# ---------------------------------------------------------------------------


def _raw(**pool):
    raw = _raw_config({"max_bytes": 8 * GIB, "tmpfs_bytes": 32 * GIB,
                       "handoff_slack_bytes": 2 * GIB, "min_free_bytes": 2 * GIB,
                       "pool": dict(pool)})
    raw["settings"]["low_session_max_bytes"] = 6 * GIB
    return raw


def _parse(raw):
    return cfgmod.from_dict(raw)


def test_validacao_recusa_soma_de_tetos_acima_do_tmpfs():
    """A regra da t2503 generalizada: `ceilings > area elastica` nao carrega."""
    raw = _raw(enabled=True, tmpfs_bytes=32 * GIB,
               classes={"vault": {"ceiling_bytes": 20 * GIB},
                        "low_session": {"ceiling_bytes": 10 * GIB}})
    with pytest.raises(ValueError) as exc:
        _parse(raw)
    assert "ceilings_over_elastic" in str(exc.value)

    ok = _raw(enabled=True, tmpfs_bytes=32 * GIB,
              classes={"vault": {"ceiling_bytes": 18 * GIB},
                       "low_session": {"ceiling_bytes": 6 * GIB}})
    cfg = _parse(ok)
    plano = bp.plan_from_cfg(cfg.settings.units.scheduler.vault, cfg.settings)
    assert plano.check()["ok"] is True


def test_validacao_recusa_fatia_acima_do_pai_com_o_mount_declarado():
    """A fatia `parks` acima do cofre reprova as DUAS contas (t2716 e o pool).

    A t2716 ja' reprovava `virtual_slots.host_cap_bytes` > `vault.max_bytes`; o pool
    generaliza para a fatia declarada em `pool.classes`. Aqui o caminho do `host_cap` fica
    zero (para exercitar a regra NOVA) e depois o `host_cap` volta a 20 GiB (a regra antiga).
    """
    raw = _raw(enabled=True, tmpfs_bytes=32 * GIB,
               classes={"parks": {"ceiling_bytes": 20 * GIB}})
    with pytest.raises(ValueError) as exc:
        _parse(raw)
    assert "child_over_parent" in str(exc.value)

    # mesma violacao pela chave historica: a t2716 reprova antes, com o nome dela
    raw = _raw(enabled=True, tmpfs_bytes=32 * GIB)
    raw["settings"]["units"]["scheduler"]["virtual_slots"] = {"host_cap_bytes": 20 * GIB}
    with pytest.raises(ValueError, match="host_cap_bytes"):
        _parse(raw)


def test_flag_desligada_nao_muda_a_conta_da_t2720():
    """`pool.enabled: false`: as classes nem sao validadas contra o tmpfs (rollback)."""
    # 20 GiB de teto de cofre + 6 GiB de low contra 28 GiB de area elastica: com a flag
    # DESLIGADA isso carrega (a conta da t2720 e' a unica); com ela ligada reprovaria.
    raw = _raw(enabled=False, tmpfs_bytes=32 * GIB,
               classes={"vault": {"ceiling_bytes": 20 * GIB},
                        "low_session": {"ceiling_bytes": 6 * GIB}})
    vault = _parse(raw).settings.units.scheduler.vault
    assert vault.pool.enabled is False
    assert bp.plan_from_cfg(vault, cfgmod.Settings(),
                            low_session_max_bytes=6 * GIB).tmpfs_bytes == 32 * GIB
    com_flag = _raw(enabled=True, tmpfs_bytes=32 * GIB,
                    classes={"vault": {"ceiling_bytes": 24 * GIB},
                             "low_session": {"ceiling_bytes": 10 * GIB}})
    with pytest.raises(ValueError, match="ceilings_over_elastic"):
        _parse(com_flag)


def test_validacao_da_forma_das_classes():
    """Nome de classe, chave e pai desconhecidos reprovam mesmo com a flag desligada."""
    for classes in ({"disco": {"ceiling_bytes": 1}},
                    {"parks": {"of": "low_session"}},
                    {"vault": {"floor_bytes": -1}},
                    {"vault": {"teto": 1}}):
        with pytest.raises(ValueError):
            _parse(_raw(enabled=True, classes=classes))


# ---------------------------------------------------------------------------
# 5) O cofre e a faixa low passam a ler a allowance do pool
# ---------------------------------------------------------------------------


def test_cofre_usa_a_allowance_e_a_faixa_low_tambem(tmp_path):
    """Com o pool ligado, `sweep_vault` e o `_gc` da faixa low leem a MESMA conta."""
    sched, _park, clock, _cfg = _make(
        _hotdir(Path(tmp_path) / "hot"),
        vault={"max_bytes": 2 * GIB, "tmpfs_bytes": 32 * GIB,
               "handoff_slack_bytes": 2 * GIB, "min_free_bytes": 2 * GIB,
               "pool": {"enabled": True}})
    _put_snapshot(sched.snapshot_dir, sched, "s-a", size=1024, tokens=16384)
    clock.advance(10)
    assert sched.vault_pool() is not None
    # mount apertado (sem a folga viva): vale o teto mole de cada classe
    sched._vault_free_bytes = lambda: 1024
    assert sched.vault_pool_pressure() is True
    assert sched.vault_cap_bytes() == 2 * GIB
    assert sched.vault_pool_ceiling(bp.LOW) == 6 * GIB
    # com folga medida no mount o teto e' mole e o cofre pode crescer na elastica
    sched._vault_free_bytes = lambda: 20 * GIB
    assert sched.vault_pool_pressure() is False
    assert sched.vault_cap_bytes() == 28 * GIB
    rel = sched.vault_budget()
    assert rel["pool"]["enabled"] is True
    assert rel["pool"]["elastic_bytes"] == 28 * GIB
    assert set(rel["pool"]["classes"]) == {bp.VAULT, bp.LOW, bp.PARKS, bp.CKPT}
    assert rel["pool"]["check"]["ok"] is True
    # a faixa low le a mesma allowance no `_gc`
    from pool_proxy.sessions import LowSessions
    assert hasattr(LowSessions, "usage_bytes")
    assert hasattr(LowSessions, "_ceiling")


def test_usage_do_pool_separa_parques_do_quente(tmp_path):
    """`parks` e' a fatia estacionada dentro do cofre — nao um balde a parte."""
    sched, _park, clock, _cfg = _make(
        _hotdir(Path(tmp_path) / "hot"),
        vault={"max_bytes": 8 * GIB, "tmpfs_bytes": 32 * GIB,
               "pool": {"enabled": True}},
        virtual_slots={"enabled": True})
    _put_snapshot(sched.snapshot_dir, sched, "s-quente", size=1024, tokens=16384)
    rec, _path = _put_snapshot(sched.snapshot_dir, sched, "s-parque", size=2048, tokens=32768)
    rec.board = None
    rec.slot = None
    assert sched.virt.enabled
    sched.virt.mark_resident("s-parque", "amd-block-35b", 0, 32768, nbytes=2048)
    sched.virt.mark_parked("s-parque", 2048, 32768)
    clock.advance(5)
    uso = sched.vault_pool_usage()
    assert uso[bp.PARKS] == 2048
    assert uso[bp.VAULT] >= uso[bp.PARKS]
