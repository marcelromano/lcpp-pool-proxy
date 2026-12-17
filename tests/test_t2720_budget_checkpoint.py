"""t2720 (#2, sugestao 6 da t2716) — `checkpoint_limits` dentro do `budget_report()`.

O `budget_report()` (t2503/F-298) e' o lugar unico onde o tmpfs e' somado: cofre +
`low_session` + folga do handoff + folga viva contra o `/kvslots`. O `checkpoint_limits` do
scheduler (t2616/C8) ficou de fora: o teto do save completo **por turno** e' um numero que
o operador precisa ler junto do orcamento — e um teto por produto maior que o cofre inteiro
promete um blob que o cofre nunca guardaria (a mesma doenca do `host_cap_ok`).

O que esta suite fixa:

1. os limites aparecem no relatorio (`checkpoint_limits`, `checkpoint_bytes`,
   `checkpoint_ok`) e o `vault_budget()` do scheduler os entrega;
2. `checkpoint_ok: False` quando um teto por produto passa de `vault.max_bytes`;
3. **nada de contar duas vezes**: os checkpoints NAO somam ao `budget_bytes` (o blob do
   turno mora DENTRO de `vault.max_bytes`) — a aritmetica da t2511 continua identica;
4. sem limites declarados o relatorio nao muda (rollback: `{}` -> `None`/0).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(__file__))

from test_t2503_vault_cold import _raw_config  # noqa: E402  (mesma config minima)

from pool_proxy import config as cfgmod  # noqa: E402
from pool_proxy.config.schema import VaultCfg  # noqa: E402

GIB = 1024 ** 3


def test_relatorio_traz_os_tetos_de_checkpoint():
    vault = VaultCfg(max_bytes=8 * GIB, tmpfs_bytes=32 * GIB,
                     handoff_slack_bytes=2 * GIB, min_free_bytes=2 * GIB)
    report = vault.budget_report(6 * GIB, floor_bytes=2 * GIB,
                                 checkpoint_limits={"inkling": {"max_bytes": 1 * GIB,
                                                                "min_interval_s": 600}})
    assert report["checkpoint_limits"] == {"inkling": {"max_bytes": 1 * GIB,
                                                       "min_interval_s": 600.0}}
    assert report["checkpoint_bytes"] == 1 * GIB
    assert report["checkpoint_ok"] is True
    # a conta do tmpfs nao muda: o checkpoint mora DENTRO do cofre
    assert report["budget_bytes"] == 8 * GIB + 6 * GIB + 2 * GIB + 2 * GIB
    assert report["fits"] is True


def test_checkpoint_maior_que_o_cofre_reprova_a_promessa():
    vault = VaultCfg(max_bytes=8 * GIB, tmpfs_bytes=32 * GIB)
    report = vault.budget_report(6 * GIB, checkpoint_limits={
        "inkling": {"max_bytes": 12 * GIB, "min_interval_s": 0}})
    assert report["checkpoint_ok"] is False
    assert report["checkpoint_bytes"] == 12 * GIB
    assert report["fits"] is True          # o tmpfs cabe; a promessa por produto e' que nao


def test_sem_limites_o_relatorio_fica_como_antes():
    vault = VaultCfg(max_bytes=20 * GIB, tmpfs_bytes=32 * GIB, handoff_slack_bytes=2 * GIB)
    base = vault.budget_report(6 * GIB)
    assert base["checkpoint_limits"] == {}
    assert base["checkpoint_bytes"] == 0
    assert base["checkpoint_ok"] is None
    # a chave nova nao desloca nenhum numero da conta da t2511
    assert base["budget_bytes"] == 20 * GIB + 6 * GIB + 2 * GIB


def test_entrada_invalida_e_descartada_sem_derrubar_a_leitura():
    vault = VaultCfg(max_bytes=8 * GIB)
    report = vault.budget_report(0, checkpoint_limits={"x": "nao-e-mapa",
                                                       "y": {"max_bytes": "muito"}})
    assert report["checkpoint_limits"] == {}
    assert report["checkpoint_ok"] is None


def test_vault_budget_do_scheduler_entrega_os_limites():
    """O caminho real (`GlobalScheduler.vault_budget`) publica o bloco no `/stats`."""
    raw = _raw_config({"max_bytes": 8 * GIB, "tmpfs_bytes": 0})
    raw["settings"]["units"]["scheduler"]["checkpoint_limits"] = {
        "27b": {"max_bytes": 2 * GIB, "min_interval_s": 0}}
    cfg = cfgmod.from_dict(raw)
    sched_cfg = cfg.settings.units.scheduler
    assert sched_cfg.checkpoint_limits["27b"]["max_bytes"] == 2 * GIB
    # a mesma conta que o `vaulttier.vault_budget` faz (sem scheduler/CLOCK no teste)
    report = sched_cfg.vault.budget_report(
        cfg.settings.low_session_max_bytes,
        checkpoint_limits=sched_cfg.checkpoint_limits)
    assert report["checkpoint_bytes"] == 2 * GIB
    assert report["checkpoint_ok"] is True


def test_vault_budget_publica_limites_no_scheduler_vivo(tmp_path):
    """O método consumido por `/stats` encaminha os limites da config efetivamente carregada."""
    from test_t2503_vault_cold import _make

    sched, _park, _clock, _cfg = _make(
        tmp_path / "vault", vault={"max_bytes": 8 * GIB, "tmpfs_bytes": 32 * GIB},
        checkpoint_limits={"27b": {"max_bytes": 2 * GIB, "min_interval_s": 600}})
    report = sched.vault_budget()
    assert report["checkpoint_limits"] == {
        "27b": {"max_bytes": 2 * GIB, "min_interval_s": 600.0}}
    assert report["checkpoint_bytes"] == 2 * GIB
    assert report["checkpoint_ok"] is True
    assert report["budget_bytes"] == 8 * GIB + _cfg.settings.low_session_max_bytes + 4 * GIB
