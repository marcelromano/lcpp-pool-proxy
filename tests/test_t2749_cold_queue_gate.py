"""t2749 — G5 substituido pelo GATE DE FILA, `prefetch` por espera real e observacao.

O que este arquivo fixa (item 1, 2 e 3 do brief `t-cofre-frio-g5fila`):

1. **gate de fila** (`tools/coldgate.py`) — F1 fila limitada (`max_inflight` declarado e
   `inflight_peak <= max_inflight`), F2 bytes limitados (`pending_peak_bytes <=
   max_inflight * maior sessao`) e F3 o cliente nao espera a copia
   (`promote_wait.p95_s <= 30 s` e `promote_timeouts == 0`). Verde, reprovado e
   **inconclusivo** (sem promocao amostrada) sao tres desfechos diferentes;
2. o plugin publica os numeros do gate (`max_inflight`, `inflight`/pico, `pending_peak_bytes`,
   `promote_wait`/`promote_copy` em percentis) e o teto de fila **recusa** a eviccao acima
   dele (`inflight_refusals`), caindo no `unlink()` de hoje;
3. `prefetch_on_wait`/`prefetch_wait_s`: com a flag OFF o disparo continua no enfileiramento
   (t2716); com a flag ON ele so' acontece quando a espera REAL do pedido chega ao limiar, e
   o `/stats` separa os dois gatilhos;
4. a observacao de producao (`tools/cold_observe.py`) le `/stats` + journal e monta a tabela
   com o veredito — `janela_h` honesta e anomalia listada.

CPU puro, `tmp_path` e nenhum socket: nao toca `/kvslots*`, engine nem GPU.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pool_proxy import config as cfgmod                      # noqa: E402
from pool_proxy.config.schema import VaultColdCfg             # noqa: E402
from pool_proxy.scheduler.vaultpolicy import VaultPolicyMixin  # noqa: E402
from pool_proxy.vaultcold import (                            # noqa: E402
    G5_PROMOTE_P95_S,
    ColdVault,
    _percentiles,
)
from tools.cold_observe import conta_journal, observacao, render  # noqa: E402
from tools.coldgate import _cold_of, g5_queue_gate             # noqa: E402

MIB = 1024 ** 2


# ---------------------------------------------------------------------------
# harness
# ---------------------------------------------------------------------------


class _Rec:
    """Registro minimo de sessao (o que o plugin le de um `rec` do cofre)."""

    def __init__(self, sid="s1", tokens=16384, cold=None):
        self.session_id = sid
        self.tokens = tokens
        self.no_kv_persist = False
        self.v4_snapshot = None
        self.v4_cold = cold
        self.v4_codec_laps = 0
        self.last_active_at = 0.0


def _vault(directory, **over):
    cfg = VaultColdCfg(enabled=True, dir=str(Path(directory) / "cold"),
                       cap_bytes=10 * 1024 ** 3, ttl_s=48 * 3600.0, **over)
    return ColdVault(cfg, str(directory))


def _demote(vault, directory, sid="s1", size=4096):
    hot = Path(directory) / f"unit-{sid}.bin"
    hot.write_bytes(b"x" * int(size))
    return vault.demote(_Rec(sid), hot, "drift")


# ---------------------------------------------------------------------------
# 1) gate de fila: os tres desfechos e cada clausula
# ---------------------------------------------------------------------------


def _cold(**over):
    base = {
        "enabled": True,
        "max_inflight": 8,
        "inflight": 0,
        "inflight_peak": 3,
        "inflight_refusals": 0,
        "pending_bytes": 0,
        "pending_peak_bytes": 3 * 1000,
        "max_generation_bytes": 1000,
        "promote_wait": {"n": 5, "p50_s": 0.4, "p95_s": 1.2, "p99_s": 1.4, "max_s": 1.5},
        "promote_timeouts": 0,
        "failures": 0,
        "levels": [{"level": 0, "cap_bytes": 1000}],
    }
    base.update(over)
    return base


def test_gate_verde_quando_as_tres_clausulas_fecham():
    veredito = g5_queue_gate(_cold())
    assert veredito["ok"] is True, veredito
    assert all(veredito["checks"][c] is True for c in
               ("F1_fila_limitada", "F2_bytes_limitados", "F3_cliente_nao_espera"))
    assert veredito["motivos"] == [] and veredito["inconclusivo"] == []


def test_gate_reprova_fila_sem_teto():
    """`max_inflight: 0` = fila sem limite: e' o caminho por onde o tmpfs espera o disco."""
    veredito = g5_queue_gate(_cold(max_inflight=0))
    assert veredito["ok"] is False
    assert veredito["checks"]["F1_fila_limitada"] is False
    assert any("max_inflight" in motivo for motivo in veredito["motivos"])


def test_gate_reprova_pico_acima_do_teto():
    veredito = g5_queue_gate(_cold(inflight_peak=9))
    assert veredito["checks"]["F1_fila_limitada"] is False


def test_gate_reprova_bytes_acima_da_conta():
    """F2: 9 reservas de 1000 B com teto 8 nao cabem na conta (mesmo com pico de fila baixo)."""
    veredito = g5_queue_gate(_cold(pending_peak_bytes=8 * 1000 + 1))
    assert veredito["checks"]["F2_bytes_limitados"] is False
    assert veredito["numeros"]["teto_bytes"] == 8 * 1000


def test_gate_usa_o_teto_do_nivel_quando_o_ledger_esta_vazio():
    veredito = g5_queue_gate(_cold(max_generation_bytes=0, pending_peak_bytes=0))
    assert veredito["checks"]["F2_bytes_limitados"] is True
    assert veredito["numeros"]["max_generation_bytes"] == 1000


def test_gate_reprova_p95_do_promote_acima_do_limite():
    veredito = g5_queue_gate(_cold(promote_wait={"n": 9, "p95_s": G5_PROMOTE_P95_S + 0.1}))
    assert veredito["ok"] is False
    assert veredito["checks"]["F3_cliente_nao_espera"] is False


def test_gate_reprova_timeout_de_promocao_mesmo_com_p95_baixo():
    veredito = g5_queue_gate(_cold(promote_timeouts=1))
    assert veredito["checks"]["F3_cliente_nao_espera"] is False


def test_gate_eh_inconclusivo_sem_promocao_amostrada():
    """Ausencia de evidencia nao e' verde: sem amostra de `promote` o F3 e' `None`."""
    veredito = g5_queue_gate(_cold(promote_wait={"n": 0, "p95_s": None}))
    assert veredito["ok"] is None
    assert veredito["checks"]["F3_cliente_nao_espera"] is None
    assert veredito["inconclusivo"]


def test_cold_of_aceita_stats_inteiro_vault_ou_cold():
    cold = _cold()
    assert _cold_of({"scheduler": {"vault": {"cold": cold}}}) == cold
    assert _cold_of({"cold": cold}) == cold
    assert _cold_of(cold) == cold
    with pytest.raises(ValueError):
        _cold_of({"nada": 1})


def test_percentis_do_portao_sao_nearest_rank():
    p = _percentiles([0.1, 0.2, 0.3, 0.4] * 5)
    # nearest-rank (20 amostras): p50 = 10a, p95 = 19a, max = ultima
    assert p["n"] == 20 and p["p50_s"] == 0.2 and p["p95_s"] == 0.4 and p["max_s"] == 0.4
    assert _percentiles([]) == {"n": 0, "p50_s": None, "p95_s": None, "p99_s": None,
                                "max_s": None}


# ---------------------------------------------------------------------------
# 2) o plugin publica (e respeita) o teto de fila
# ---------------------------------------------------------------------------


def test_plugin_recusa_eviccao_acima_do_teto_de_fila(tmp_path):
    vault = _vault(tmp_path, max_inflight=1, io_threads=1)
    first = _demote(vault, tmp_path, "s1")
    assert first is not None                      # reserva feita (DEFERRED)
    segundo = _demote(vault, tmp_path, "s2")      # fila cheia: cai no unlink() de hoje
    assert segundo is None
    stats = vault.stats()
    assert stats["max_inflight"] == 1
    assert stats["inflight"] == 1 and stats["inflight_peak"] == 1
    assert stats["inflight_refusals"] == 1
    vault.wait_idle(10.0)
    vault.close(5.0)
    assert vault.stats()["inflight"] == 0         # a reserva sai quando a copia publica


def test_plugin_publica_pico_de_bytes_e_latencia_do_promote(tmp_path):
    vault = _vault(tmp_path, max_inflight=8)
    rec = _Rec("s1")
    hot = Path(tmp_path) / "unit-s1.bin"
    hot.write_bytes(b"y" * (512 * 1024))
    assert vault.demote(rec, hot, "drift") is not None
    assert vault.wait_idle(20.0)
    stats = vault.stats()
    assert stats["pending_peak_bytes"] >= 512 * 1024
    assert stats["pending_bytes"] == 0            # reserva liberada na publicacao
    assert stats["max_generation_bytes"] == 512 * 1024
    ref = vault._row_for_hot(hot.name)
    assert ref is not None
    rec.v4_cold = vault._ref(ref)
    rec.v4_snapshot = None
    handle = vault.promote(rec)
    assert isinstance(handle, dict), vault.stats()
    stats = vault.stats()
    espera, copia = stats["promote_wait"], stats["promote_copy"]
    assert espera["n"] == 1 and espera["p95_s"] is not None
    assert copia["n"] == 1 and copia["p95_s"] is not None
    assert stats["promote_timeouts"] == 0
    assert g5_queue_gate(stats)["checks"]["F3_cliente_nao_espera"] in (True, False)
    vault.close(5.0)


def test_plugin_conta_prefetch_por_gatilho(tmp_path):
    vault = _vault(tmp_path)
    rec = _Rec("s1")
    hot = Path(tmp_path) / "unit-s1.bin"
    hot.write_bytes(b"z" * 4096)
    assert vault.demote(rec, hot, "drift") is not None
    assert vault.wait_idle(20.0)
    ref = vault._row_for_hot(hot.name)
    rec.v4_cold = vault._ref(ref)
    assert vault.prefetch(rec, trigger="wait") is True
    vault.wait_idle(20.0)
    stats = vault.stats()
    assert stats["prefetch_by_trigger"] == {"wait": 1}
    assert stats["prefetch"]["requests"] == 1
    vault.close(5.0)


# ---------------------------------------------------------------------------
# 3) config: `max_inflight` e o par do prefetch por espera
# ---------------------------------------------------------------------------


def _config(cold: dict):
    return cfgmod.from_dict({
        "models": ["local/pool"],
        "backends": [{"name": "a", "url": "http://127.0.0.1:1", "np": 1, "ctx_max": 32768}],
        "settings": {"units": {"scheduler": {"vault": {"cold": cold}}}},
    })


def test_config_aceita_o_gate_de_fila():
    cfg = _config({"enabled": True, "dir": "/tmp/frio", "max_inflight": 4,
                   "prefetch_on_wait": True, "prefetch_wait_s": 7.5})
    cold = cfg.settings.units.scheduler.vault.cold
    assert cold.max_inflight == 4
    assert cold.prefetch_on_wait is True and cold.prefetch_wait_s == 7.5


def test_config_default_do_gate_de_fila():
    cfg = _config({"enabled": True, "dir": "/tmp/frio"})
    cold = cfg.settings.units.scheduler.vault.cold
    assert cold.max_inflight == 8            # teto de fila ligado por default
    assert cold.prefetch_on_wait is False    # disparo por espera atras de flag desligada
    assert cold.prefetch_wait_s == 5.0


@pytest.mark.parametrize("campo,valor", [("max_inflight", -1), ("max_inflight", 1.5),
                                         ("prefetch_wait_s", -0.1)])
def test_config_recusa_numeros_invalidos_do_gate(campo, valor):
    with pytest.raises(ValueError):
        _config({"enabled": True, "dir": "/tmp/frio", campo: valor})


# ---------------------------------------------------------------------------
# 4) prefetch: enfileiramento (flag OFF) x espera real (flag ON)
# ---------------------------------------------------------------------------


class _ColdStub:
    def __init__(self, on_wait: bool, wait_s: float = 5.0):
        self.prefetch_on_wait = on_wait
        self.prefetch_wait_s = wait_s
        self.chamadas: list[tuple[str, float | None]] = []

    def active(self) -> bool:
        return True

    def prefetch(self, rec, trigger="enqueue"):
        self.chamadas.append((trigger, getattr(rec, "wait_s", None)))
        return True


class _Sched(VaultPolicyMixin):
    def __init__(self, cold):
        self.vault_cold = cold


def test_prefetch_com_flag_off_dispara_no_enfileiramento():
    cold = _ColdStub(on_wait=False)
    sched = _Sched(cold)
    assert sched._vault_prefetch_deferred() is False
    assert sched._vault_prefetch(_Rec("s1"), trigger="enqueue") is True
    assert cold.chamadas == [("enqueue", None)]


def test_prefetch_com_flag_on_espera_o_limiar_da_espera_real():
    cold = _ColdStub(on_wait=True, wait_s=5.0)
    sched = _Sched(cold)
    assert sched._vault_prefetch_deferred() is True
    # 4,9 s de espera real: ainda nao e' hora (nada e' adiantado a toa)
    assert sched._vault_prefetch(_Rec("s1"), trigger="wait", wait_s=4.9) is False
    assert cold.chamadas == []
    # 5,1 s: a leitura adiantada tem tempo de terminar antes do despacho
    assert sched._vault_prefetch(_Rec("s1"), trigger="wait", wait_s=5.1) is True
    assert cold.chamadas == [("wait", None)]


# ---------------------------------------------------------------------------
# 5) observacao de producao: tabela, janela honesta e anomalias
# ---------------------------------------------------------------------------


_STATS = {
    "scheduler": {"vault": {"cold": _cold(
        demotions=4, promotions=2, expired=0, generations=2, bytes=20_000, dir="/kvslots-cold-ssd/vault",
        prefetch={"requests": 3, "hits": 2, "misses": 1},
        prefetch_by_trigger={"wait": 3}, codec="none", codec_laps_max=0,
        codec_laps_over_2=0,
        levels=[{"level": 0, "dir": "/kvslots-cold-ssd/vault", "bytes": 20_000,
                 "cap_bytes": 40_000, "free_bytes": 1_000_000, "floor_ok": True,
                 "generations": 2, "demote_mbps": 206.7, "promote_mbps": 1700.0},
                {"level": 1, "dir": "/kvslots-cold/vault", "bytes": 0, "cap_bytes": 90_000,
                 "free_bytes": 200_000_000, "floor_ok": None, "generations": 0,
                 "demote_mbps": 146.0, "promote_mbps": 0.0}])}}
}

_JOURNAL = """2026-12-06T01:27:25+0000 pool-proxy[1]: vaultcold: geracao v1-a demovida para v1-9 (1 bytes, drift)
2026-12-06T01:30:00+0000 pool-proxy[1]: vaultcold: fila de escrita no teto (8 em voo, max_inflight=8); s9 cai no unlink()
2026-12-06T02:00:00+0000 pool-proxy[1]: aiohttp.access 198.51.100.4 [06/Dec/2026:02:00:00 +0000] "POST /v1/chat/completions HTTP/1.1" 503 361 "-" "x"
2026-12-06T13:30:00+0000 pool-proxy[1]: vaultcold: geracao v1-b em QUARENTENA (promote: sha256 divergente)
"""


def test_observacao_monta_a_tabela_e_o_veredito():
    obs = observacao(_STATS, _JOURNAL, desde="2026-12-06T01:27:00Z")
    assert obs["janela_h"] == pytest.approx(12.05, abs=0.01)
    assert obs["cold"]["demotions"] == 4 and obs["cold"]["promotions"] == 2
    assert obs["journal"]["demote_ok"] == 1
    assert obs["journal"]["demote_recusado"] == 1
    assert obs["journal"]["promote_falha"] == 1
    assert obs["journal"]["http_503_por_rota"] == {"/v1/chat/completions": 1}
    assert obs["gate"]["ok"] is True
    # anomalias de verdade (quarentena e 503) entram na lista, nao no silencio
    assert any("quarentena" in a or "promocao" in a for a in obs["anomalias"])
    assert any("503" in a for a in obs["anomalias"])
    texto = render(obs)
    assert "| **gate de fila (G5)** | **VERDE** |" in texto
    assert "nivel 1 /kvslots-cold/vault" in texto


def test_observacao_denuncia_janela_curta():
    obs = observacao(_STATS, "2026-12-06T01:30:00+0000 pool-proxy[1]: nada\n",
                     desde="2026-12-06T01:27:00Z")
    assert obs["janela_h"] == pytest.approx(0.05, abs=0.01)
    assert any("< 12 h" in a for a in obs["anomalias"])


def test_observacao_sem_journal_declara_janela_desconhecida():
    obs = observacao(_STATS)
    assert obs["janela_h"] is None
    assert obs["journal"] == {}
    assert "desconhecida" in render(obs)


def test_conta_journal_nao_confunde_503_no_corpo():
    marcas = conta_journal('2026-12-06T01:00:00+0000 x "GET /health HTTP/1.1" 200 42\n')
    assert marcas["http_503"] == 0
    assert marcas["http_503_por_rota"] == {}


def test_cli_do_gate_e_da_observacao_rodam(tmp_path):
    """Os dois CLIs leem JSON de arquivo e imprimem o veredito (nenhum socket)."""
    import subprocess

    stats = tmp_path / "stats.json"
    stats.write_text(json.dumps(_STATS), encoding="utf-8")
    journal = tmp_path / "pp.log"
    journal.write_text(_JOURNAL, encoding="utf-8")
    py = sys.executable
    gate = subprocess.run([py, "tools/coldgate.py", "--stats-json", str(stats), "--json"],
                          cwd=str(Path(__file__).resolve().parents[1]),
                          capture_output=True, text=True)
    assert gate.returncode == 0, gate.stderr
    assert json.loads(gate.stdout)["ok"] is True
    obs = subprocess.run([py, "tools/cold_observe.py", "--stats-json", str(stats),
                          "--journal", str(journal), "--desde", "2026-12-06T01:27:00Z"],
                         cwd=str(Path(__file__).resolve().parents[1]),
                         capture_output=True, text=True)
    assert "gate de fila" in obs.stdout
    assert obs.returncode == 1          # ha' anomalia (quarentena e 503): nao e' verde limpo
