"""t2716 — tier frio operacional (P1 da auditoria TRT-LLM) + orcamento unico.

Quatro entregas do brief `t-cofre-frio-p1`, todas com a flag **desligada** por padrao
(`vault.cold.enabled: false`, `vault.retention.enabled: false`):

1. **P1 inteiro do plugin** (`vaultcold.py`): N threads de I/O com fila de prioridade
   (`promote`/prefetch > `demote` > `verify`), `write_through`, `keep_after_promote`,
   `protected_copy_fraction`, prefetch no enfileiramento e o `/stats` do `vault_cold`.
2. **Orcamento unico**: `virtual_slots.host_cap_bytes` <= `vault.max_bytes`, imposto pela
   validacao da config (com o orcamento declarado) e publicado por `budget_report()`.
3. **`cold_tier_offload_min_priority`**: abaixo do limiar, `unlink()` em vez de demover —
   protege o frio dos one-shots (a licao do `min_park_tokens`).
4. **Retencao quente kvq-ready**: "ativa ou alta probabilidade de hit" com teto de N
   sessoes longas no tmpfs (o criterio do dono, 05/12).

Sem GPU, sem rede e sem tocar `/kvslots*`: tudo em `tmp_path`, com os duplos do R0/t2155.
A medicao de I/O (1/2/4/8 threads, blob de 3,4 GiB) vive em `work/t2716/bench_cold_io.py`.
"""
from __future__ import annotations

import os
import sys
import threading
import time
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
from pool_proxy.kvtier_api import session_priority  # noqa: E402

GIB = 1024 ** 3


def _sched_with_cold(tmp_path, *, cold_over=None, vault_over=None, index=True):
    """Scheduler + cofre num `tmp_path` isolado (nada no diretorio de estado da suite)."""
    hot = _hotdir(Path(tmp_path) / "hot")
    vault = dict(vault_over or {})
    vault.setdefault("cold", {"enabled": True})
    if index:
        vault.setdefault("index", {"enabled": True})
    sched, park, clock, cfg = _make(hot, vault=vault,
                                    index_dir=Path(tmp_path) / "idx")
    cold = _cold_vault(Path(tmp_path) / "frio", hot_dir=hot, **dict(cold_over or {}))
    sched.vault_cold = cold
    VIVOS.append(cold)
    return sched, cold, hot, clock


#: Cofres criados neste arquivo: a fixture de baixo fecha as threads de I/O no fim do teste
#: (uma thread `pool-vault-cold` viva muda o `active_count()` do resto da suite).
VIVOS: list = []


@pytest.fixture(autouse=True)
def _fecha_cofres():
    yield
    while VIVOS:
        VIVOS.pop().close(2.0)


def _rec_with_cold(tmp_path, sched, sid, *, size=1024, tokens=16384, board="rtx3090-27b",
                   slot=0, dispatch=0, idle_s=3600.0):
    """Sessao ja' demovida: `v4_cold` pronto e nenhum snapshot quente."""
    rec, path = _put_snapshot(sched.snapshot_dir, sched, sid, size=size, tokens=tokens,
                              board=board, slot=slot, age_s=idle_s)
    rec.dispatch_count = dispatch
    return rec


# ---------------------------------------------------------------------------
# 1) N threads e fila de prioridade
# ---------------------------------------------------------------------------


def test_fila_de_io_atende_leitura_antes_da_escrita(tmp_path):
    """`promote`/prefetch furam a fila: um restore nao espera atras de uma escrita.

    A ordem e' do **tipo de I/O** (o `disk_io_threads` do TRT-LLM), nao do pedido: uma
    escrita que chegou primeiro nao ganha passagem por isso.
    """
    sched, cold, _hot, _clock = _sched_with_cold(tmp_path, cold_over={"io_threads": 1})
    cold._stopped = True                    # nada drena: a fila e' inspecionada parada
    cold._submit("demote", {"generation": "v1-escrita"}, vaultcold.IO_WRITE)
    cold._submit("demote", {"generation": "v1-escrita2"}, vaultcold.IO_WRITE)
    cold._submit("promote", {"generation": "v1-leitura"}, vaultcold.IO_READ)

    _prio, _seq, primeiro = cold._q.get_nowait()
    assert primeiro["kind"] == "promote"    # a leitura saiu primeiro, apesar do FIFO
    _p, _s, segundo = cold._q.get_nowait()
    assert segundo["generation"] == "v1-escrita"     # FIFO DENTRO da prioridade
    assert cold.stats()["queued"] == {"demote": 2, "promote": 1}


def test_n_threads_de_copia_e_close_para_todas(tmp_path):
    """`io_threads` sobe N threads nomeadas e o `close()` nao deixa nenhuma viva."""
    sched, cold, hot, _clock = _sched_with_cold(tmp_path, cold_over={"io_threads": 4})
    rec, path = _put_snapshot(hot, sched, "s-io", size=4096, age_s=7 * 3600)
    sched.sweep_vault()
    assert cold.wait_idle(10.0)
    nomes = [t.name for t in threading.enumerate() if t.name.startswith("pool-vault-cold")]
    assert len(nomes) >= 4 and "pool-vault-cold" in nomes
    assert cold.stats()["io_threads"] == 4 and cold.stats()["io_threads_alive"] == 4

    fios = list(cold._threads)
    cold.close(5.0)
    assert [t for t in fios if t.is_alive()] == []
    assert cold.stats()["io_threads_alive"] == 0


def test_promocao_e_despejo_simultaneos_mantem_o_ledger_invariante(tmp_path):
    """Thread-safety: promover enquanto o cofre despeja nao cria geracao orfa.

    Invariantes do ledger conferidos no fim: toda linha `ready` tem `state.bin`; nenhuma
    linha `copying` sobrou (toda reserva foi concluida ou marcada como falha); a sessao
    promovida nao aponta para uma geracao que nao existe.
    """
    sched, cold, hot, _clock = _sched_with_cold(tmp_path, cold_over={"io_threads": 3})
    recs = []
    for i in range(6):
        rec, _path = _put_snapshot(hot, sched, "s-sim-%d" % i, size=2048 + i * 64,
                                   age_s=7 * 3600)
        recs.append(rec)
    sched.sweep_vault()
    assert cold.wait_idle(20.0)
    sched.sweep_vault()
    assert cold.stats()["generations"] == 6

    def promover(rec):
        try:
            cold.promote(rec)
        except Exception as exc:            # noqa: BLE001 - o teste falha na asercao
            raise AssertionError("promote levantou: %r" % (exc,))

    fios = [threading.Thread(target=promover, args=(rec,)) for rec in recs[:3]]
    for fio in fios:
        fio.start()
    # Uma varredura concorrente (o que o ciclo do scheduler faz a cada 30 s).
    sched.sweep_vault()
    for fio in fios:
        fio.join(20.0)

    assert cold.wait_idle(20.0)
    import sqlite3
    with sqlite3.connect(cold.ledger) as db:
        linhas = db.execute("SELECT generation,state FROM generations").fetchall()
    assert all(state != "copying" for _gen, state in linhas), linhas
    for generation, state in linhas:
        if state == "ready":
            assert (cold.root / generation / "state.bin").exists(), generation
    assert cold.stats()["quarantined"] == 0
    assert cold.stats()["promotions"] == 3


# ---------------------------------------------------------------------------
# 2) write_through e 3) keep_after_promote
# ---------------------------------------------------------------------------


def test_write_through_copia_antes_da_pressao_e_quente_fica(tmp_path):
    """`write_through`: a copia nasce na varredura e o arquivo quente **fica** (duplicata).

    Quando a eviccao de verdade chega (TTL), a geracao ja' esta' `ready`: o tmpfs e'
    liberado **sem** copiar de novo (nenhuma geracao nova, mesmo `generation`).
    """
    sched, cold, hot, clock = _sched_with_cold(
        tmp_path, cold_over={"write_through": True, "write_through_idle_s": 60.0})
    rec, path = _put_snapshot(hot, sched, "s-wt", size=4096, age_s=600)
    out = sched.sweep_vault()
    assert out["write_through"] == 1
    assert cold.wait_idle(10.0)
    sched.sweep_vault()                     # drena a copia concluida

    assert path.exists() and rec.v4_snapshot is not None     # quente intacto
    assert isinstance(rec.v4_cold, dict)                     # e a copia fria existe
    generation = rec.v4_cold["generation"]
    assert (cold.root / generation / "state.bin").exists()
    assert cold.stats()["bytes_by_tier"]["dup"] == 4096      # duplicata contabilizada
    assert cold.stats()["bytes_by_tier"]["unique"] == 0
    demotions = cold.stats()["demotions"]

    # Agora o TTL: despeja de verdade. A copia ja' existe, entao nao ha' copia nova.
    clock.advance(8 * 3600)
    sched.sweep_vault()
    assert not path.exists() and rec.v4_snapshot is None
    assert rec.v4_cold["generation"] == generation
    assert cold.stats()["demotions"] == demotions            # nenhuma copia nova
    assert cold.stats()["bytes_by_tier"]["unique"] == 4096   # virou copia unica


def test_protected_copy_fraction_limita_as_duplicatas_no_teto(tmp_path):
    """`protected_copy_fraction` separa duplicata de copia unica no `cap_bytes`."""
    sched, cold, hot, _clock = _sched_with_cold(
        tmp_path, cold_over={"write_through": True, "write_through_idle_s": 60.0,
                             "cap_bytes": 6000, "protected_copy_fraction": 0.5})
    rec, path = _put_snapshot(hot, sched, "s-dup", size=4096, age_s=600)
    sched.sweep_vault()
    assert cold.wait_idle(10.0)
    sched.sweep_vault()
    assert cold.stats()["bytes_by_tier"]["dup"] == 4096

    # Uma segunda sessao de 4096 nao cabe (4096 + 4096 > 6000): as duplicatas sao
    # liberadas primeiro, mas a fracao protegida (metade do teto) fica.
    rec2, _path2 = _put_snapshot(hot, sched, "s-dup2", size=4096, age_s=600)
    assert cold._room_for(4096) is False
    assert cold.stats()["bytes"] == 4096            # teto respeitado
    assert cold.stats()["generations"] == 1


def test_keep_after_promote_reaproveita_a_geracao_no_segundo_despejo(tmp_path):
    """Promover e voltar a ser despejada nao paga copia nova (geracao imutavel)."""
    sched, cold, hot, clock = _sched_with_cold(tmp_path)
    rec, path = _put_snapshot(hot, sched, "s-keep", size=3072, age_s=7 * 3600)
    sched.sweep_vault()
    assert cold.wait_idle(10.0)
    sched.sweep_vault()
    generation = rec.v4_cold["generation"]

    assert sched_run(sched, rec) is True
    assert rec.v4_cold is None
    quente = rec.v4_snapshot["filename"]
    assert (hot / quente).exists() and (cold.root / generation).exists()
    copias = cold.stats()["demotions"]

    # A sessao promovida e' despejada de novo: a nova geracao nasce para o nome quente novo
    # (`unit-cold-*`) e a varredura descarta a ANTIGA (t2741: uma sessao tem no maximo uma
    # geracao `ready` — a antiga nunca mais seria promovida e, com codec, guardaria um estado
    # de lap anterior como se fosse o atual).
    clock.advance(7 * 3600)
    sched.sweep_vault()
    assert cold.wait_idle(10.0)
    sched.sweep_vault()
    assert cold.stats()["generations"] == 1         # so' a nova fica (t2741)
    assert cold.stats()["superseded"] == 1
    assert cold.stats()["demotions"] == copias + 1


def sched_run(sched, rec):
    """Chama `_vault_promote` sem event loop (o pool o chama em `asyncio.to_thread`)."""
    import asyncio

    return asyncio.new_event_loop().run_until_complete(sched._vault_promote(rec))


# ---------------------------------------------------------------------------
# 4) prefetch no enfileiramento
# ---------------------------------------------------------------------------


def test_prefetch_no_enfileiramento_vira_hit_no_despacho(tmp_path):
    """A leitura disparada no enfileiramento e' consumida pelo `promote` do despacho."""
    sched, cold, hot, _clock = _sched_with_cold(tmp_path)
    rec, _path = _put_snapshot(hot, sched, "s-pf", size=4096, age_s=7 * 3600)
    sched.sweep_vault()
    assert cold.wait_idle(10.0)
    sched.sweep_vault()
    assert isinstance(rec.v4_cold, dict)

    assert sched._vault_prefetch(rec) is True
    assert cold.wait_idle(10.0)
    adiantado = list(Path(hot).glob(vaultcold.PREFETCH_PREFIX + "*"))
    assert len(adiantado) == 1                      # copia pronta, fora do snapshot
    assert rec.v4_snapshot is None

    handle = cold.promote(rec)
    assert handle is not None and handle["prefetch"] == "hit"
    assert cold.prefetch_hits == 1
    assert list(Path(hot).glob(vaultcold.PREFETCH_PREFIX + "*")) == []
    assert (hot / handle["filename"]).stat().st_size == 4096


def test_prefetch_sem_copia_adiantada_e_miss(tmp_path):
    """Sem prefetch (ou com o arquivo adiantado descartado) o despacho paga a copia."""
    sched, cold, hot, _clock = _sched_with_cold(tmp_path)
    rec, _path = _put_snapshot(hot, sched, "s-pf2", size=2048, age_s=7 * 3600)
    sched.sweep_vault()
    assert cold.wait_idle(10.0)
    sched.sweep_vault()

    handle = cold.promote(rec)
    assert handle is not None and handle["prefetch"] == "miss"
    assert cold.prefetch_misses == 1 and cold.prefetch_requests == 0


def test_prefetch_nao_duplica_pedido_e_recover_limpa_o_adiantado(tmp_path):
    """Pedido repetido nao enfileira duas leituras; o boot apaga `.prefetch-*` orfao."""
    sched, cold, hot, _clock = _sched_with_cold(tmp_path)
    rec, _path = _put_snapshot(hot, sched, "s-pf3", size=1024, age_s=7 * 3600)
    sched.sweep_vault()
    assert cold.wait_idle(10.0)
    sched.sweep_vault()

    assert cold.prefetch(rec) is True
    assert cold.prefetch(rec) is False              # ainda em voo: nao repete
    assert cold.wait_idle(10.0)
    assert cold.prefetch(rec) is False              # ja' pronto: nao repete
    assert cold.prefetch_requests == 1

    cold.recover()
    assert list(Path(hot).glob(vaultcold.PREFETCH_PREFIX + "*")) == []
    assert cold.promote(rec)["prefetch"] == "miss"


# ---------------------------------------------------------------------------
# 5) cold_tier_offload_min_priority
# ---------------------------------------------------------------------------


def test_prioridade_de_sessao_por_banda_e_prefill():
    """Banda 1 (slot vivo) > 2 (turno recente) > 3 (lote); tokens pesam dentro da banda."""
    class Rec:
        board = None
        slot = None
        dispatch_count = 0
        last_active_at = 1000.0
        tokens = 0

    lote = Rec()
    agente = Rec()
    agente.dispatch_count = 2
    interativa = Rec()
    interativa.board, interativa.slot = "rx-27b", 1
    assert session_priority(lote, 1000.0) < session_priority(agente, 1000.0)
    assert session_priority(agente, 1000.0) < session_priority(interativa, 1000.0)
    curta = Rec()
    curta.board, curta.slot, curta.tokens = "rx-27b", 1, 1024
    longa = Rec()
    longa.board, longa.slot, longa.tokens = "rx-27b", 1, 65536
    assert session_priority(curta, 1000.0) < session_priority(longa, 1000.0)
    # turno velho volta para a banda 3
    velho = Rec()
    velho.dispatch_count = 3
    assert session_priority(velho, 1000.0 + 2 * vaultcold.ACTIVE_WINDOW_S) == \
        session_priority(lote, 1000.0 + 2 * vaultcold.ACTIVE_WINDOW_S)


def test_abaixo_do_limiar_de_prioridade_o_one_shot_cai_no_unlink(tmp_path):
    """`offload_min_priority`: one-shot nao ocupa o disco que guarda quem volta."""
    sched, cold, hot, _clock = _sched_with_cold(tmp_path, cold_over={"offload_min_priority": 30})
    one_shot, caminho = _put_snapshot(hot, sched, "s-oneshot", size=1024, age_s=7 * 3600,
                                      board=None, slot=None, tokens=560)
    sched.sweep_vault()
    assert cold.wait_idle(10.0)
    assert not caminho.exists() and one_shot.v4_cold is None
    assert cold.stats()["bytes"] == 0
    assert cold.stats()["priority_refusals"] == 1

    # A interativa (slot vivo, 16k tokens) do MESMO cofre vai ao frio normalmente.
    rec, caminho2 = _put_snapshot(hot, sched, "s-interativa", size=1024, age_s=7 * 3600)
    sched.sweep_vault()
    assert cold.wait_idle(10.0)
    sched.sweep_vault()
    assert not caminho2.exists() and isinstance(rec.v4_cold, dict)
    assert cold.stats()["bytes"] == 1024


# ---------------------------------------------------------------------------
# 6) retencao quente kvq-ready
# ---------------------------------------------------------------------------


def test_teto_de_sessoes_longas_no_tmpfs(tmp_path):
    """`max_long_sessions`: o excedente de sessoes longas sai (o ativo fica)."""
    sched, cold, hot, _clock = _sched_with_cold(
        tmp_path, vault_over={"retention": {"enabled": True, "max_long_sessions": 2,
                                            "long_session_tokens": 131072,
                                            "hit_window_s": 3600.0, "min_turns": 2}})
    recs = []
    for i in range(4):
        rec, _path = _put_snapshot(hot, sched, "s-longa-%d" % i, size=1024,
                                   tokens=131072, age_s=1800 * (i + 1))
        rec.dispatch_count = 1                       # voltou 1x: abaixo do `min_turns`
        rec.board, rec.slot = None, None             # nenhuma e' "ativa" (ociosa > 900 s)
        recs.append(rec)
    out = sched.sweep_vault()
    assert cold.wait_idle(20.0)
    esperado = out["retention_evicted"] + out["deferred"]
    out = sched.sweep_vault()
    esperado += out["retention_evicted"] + out["deferred"]
    assert cold.wait_idle(20.0)
    sched.sweep_vault()
    assert esperado >= 1
    # 2 ficam no tmpfs (o teto do dono); o excedente foi para o frio, nao apagado.
    assert len([r for r in recs if r.v4_snapshot is not None]) <= 2
    assert cold.stats()["generations"] >= 1


def test_sessao_ativa_nao_e_despejada_pelo_teto_de_longas(tmp_path):
    """A sessao **ativa** (slot vivo) fica: o teto e' do excedente ocioso."""
    sched, cold, hot, _clock = _sched_with_cold(
        tmp_path, vault_over={"retention": {"enabled": True, "max_long_sessions": 1,
                                            "long_session_tokens": 131072,
                                            "hit_window_s": 3600.0, "min_turns": 2}})
    ativa, caminho_ativa = _put_snapshot(hot, sched, "s-ativa", size=1024, tokens=200000,
                                         age_s=30.0)
    ativa.dispatch_count = 3
    # Primeira checagem: `_session_resident` do harness nao a conhece; simula a banda 1
    # marcando o turno recente (a segunda metade do criterio "ativa").
    ociosa, caminho_ociosa = _put_snapshot(hot, sched, "s-ociosa", size=1024,
                                            tokens=200000, age_s=30 * 3600)
    ociosa.dispatch_count = 0
    ociosa.board, ociosa.slot = None, None

    sched.sweep_vault()
    assert cold.wait_idle(10.0)
    sched.sweep_vault()
    assert caminho_ativa.exists() and ativa.v4_snapshot is not None
    assert not caminho_ociosa.exists() and isinstance(ociosa.v4_cold, dict)


def test_retencao_desligada_mantem_o_lru_de_hoje(tmp_path):
    """Flag OFF: `_vault_lru_key` e' o LRU puro da t2155 (nada muda na config viva)."""
    sched, _cold, hot, _clock = _sched_with_cold(tmp_path)
    rec, _path = _put_snapshot(hot, sched, "s-lru", size=1024, age_s=10.0)
    rec.dispatch_count = 5
    assert sched._vault_policy_on() is False
    assert sched._vault_lru_key(rec) == (float(rec.last_active_at or 0.0), rec.session_id)


def test_prioridade_ordena_o_lru_dentro_da_banda(tmp_path):
    """Com a politica ligada, o lote sai antes da interativa mesmo sendo mais recente."""
    sched, cold, hot, _clock = _sched_with_cold(
        tmp_path, cold_over={"offload_min_priority": 30},
        vault_over={"max_bytes": 2048})
    lote, _p1 = _put_snapshot(hot, sched, "s-lote", size=1500, tokens=560, age_s=10.0,
                              board=None, slot=None)
    interativa, _p2 = _put_snapshot(hot, sched, "s-int", size=1500, tokens=65536,
                                    age_s=100.0)
    assert sched._vault_policy_on() is True
    assert sched._vault_lru_key(lote) < sched._vault_lru_key(interativa)
    out = sched.sweep_vault()
    assert out["evicted_lru"] + out["evicted_ttl"] >= 1
    assert cold.wait_idle(10.0)
    # O lote foi despejado primeiro (prioridade menor), mesmo com acesso mais recente.
    assert lote.v4_snapshot is None
    assert interativa.v4_snapshot is not None


# ---------------------------------------------------------------------------
# 7) orcamento unico (#2 do brief)
# ---------------------------------------------------------------------------


def test_host_cap_nao_passa_do_cofre_com_orcamento_declarado():
    """`host_cap_bytes` > `vault.max_bytes` reprova quando o mount foi declarado."""
    raw = _raw_config({"max_bytes": 8 * GIB, "tmpfs_bytes": 32 * GIB})
    raw["settings"]["units"]["scheduler"]["virtual_slots"] = {
        "enabled": True, "host_cap_bytes": 20 * GIB}
    with pytest.raises(ValueError, match="host_cap_bytes"):
        cfgmod.from_dict(raw)

    # Declarado dentro do cofre: carrega.
    raw["settings"]["units"]["scheduler"]["virtual_slots"]["host_cap_bytes"] = 4 * GIB
    cfg = cfgmod.from_dict(raw)
    assert cfg.settings.units.scheduler.virtual_slots.host_cap_bytes == 4 * GIB


def test_budget_report_publica_o_teto_efetivo_das_virtuais():
    """`budget_report()` e' a fonte unica: numero efetivo (`min`) + a violacao."""
    from pool_proxy.config.schema import VaultCfg

    report = VaultCfg(max_bytes=8 * GIB, tmpfs_bytes=32 * GIB).budget_report(
        6 * GIB, host_cap_bytes=20 * GIB)
    assert report["virtual_host_cap_declared"] == 20 * GIB
    assert report["virtual_host_cap_bytes"] == 8 * GIB      # min(declarado, cofre)
    assert report["host_cap_ok"] is False
    assert report["fits"] is True                           # a conta do tmpfs nao muda

    ok = VaultCfg(max_bytes=8 * GIB, tmpfs_bytes=32 * GIB).budget_report(
        6 * GIB, host_cap_bytes=0)
    assert ok["host_cap_ok"] is True
    assert ok["virtual_host_cap_bytes"] == 8 * GIB          # 0 = herda o cofre


def test_stats_do_cold_expoe_fila_bytes_por_tier_e_prefetch(tmp_path):
    """`/stats.vault.cold` ganha a forma do tier frio operacional (contrato estavel)."""
    sched, cold, hot, _clock = _sched_with_cold(tmp_path, cold_over={"io_threads": 2})
    rec, _path = _put_snapshot(hot, sched, "s-stats", size=1024, age_s=7 * 3600)
    sched.sweep_vault()
    assert cold.wait_idle(10.0)
    sched.sweep_vault()
    snap = sched.snapshot()["vault"]["cold"]
    assert snap["io_threads"] == 2
    assert set(snap["bytes_by_tier"]) == {"hot", "cold", "dup", "unique"}
    assert snap["bytes"] == 1024 and snap["bytes_by_tier"]["cold"] == 1024
    assert snap["bytes_by_tier"]["unique"] == 1024 and snap["bytes_by_tier"]["dup"] == 0
    assert snap["keep_after_promote"] is True
    assert snap["write_through"] is False
    assert snap["prefetch"] == {"requests": 0, "hits": 0, "misses": 0}
    assert {"io_threads_alive", "queued", "priority_refusals", "dup_reclaimed_bytes",
            "promote_timeouts", "offload_min_priority",
            "protected_copy_fraction"} <= set(snap)


def test_cold_null_tem_a_mesma_forma_do_plugin():
    """O nulo (`NullColdVault`) responde com a forma do `/stats` do plugin (flag OFF)."""
    from pool_proxy.config.schema import VaultColdCfg
    from pool_proxy.kvtier_api import NullColdVault

    nulo = NullColdVault(VaultColdCfg(io_threads=5, write_through=True))
    real = vaultcold.ColdVault(VaultColdCfg(enabled=False), "")
    assert set(nulo.stats()) == set(real.stats())
    assert nulo.stats()["io_threads"] == 5
    assert nulo.stats()["write_through"] is True
    assert nulo.stats()["bytes_by_tier"] == {"hot": 0, "cold": 0, "dup": 0, "unique": 0}
