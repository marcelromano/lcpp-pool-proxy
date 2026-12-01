"""t2155/R1d — cofre de snapshots v4 do scheduler: TTL, LRU, teto em bytes e rotulo do setup.

O cofre (`SessionVault`) guardava o snapshot de cada sessao (~1,2 GB) para sempre no tmpfs
de 32 GB compartilhado com o handoff legado: com algumas dezenas de sessoes o diretorio
enchia e o save passava a falhar com ENOSPC (foi o que derrubou a migracao para
`cold_fallback` na t2154). Esta suite cobre, sem GPU e sem rede:

* configuracao: `units.scheduler.vault.{max_bytes,ttl_s,sweep_s}` com defaults e validacao;
* fluxo: cada checkpoint registra um snapshot no cofre e poda o anterior da mesma sessao;
* TTL: snapshot ocioso sai do tmpfs, a sessao vira cold e o indice e limpo;
* LRU sob pressao: com o cofre acima do teto, saem os snapshots de ultimo acesso mais antigo
  ate voltar ao limite (e nenhum arquivo alem dos das sessoes indexadas e tocado);
* protecao: sessao com pedido em voo, na fila, em migracao pendente/em curso ou com troca de
  setup em andamento nunca e despejada;
* fail-safe: se o unlink falhar, a sessao vira cold na mesma hora (nada aponta para arquivo
  ausente) e o despejo aparece na metrica com `reason="unlink_failed"`;
* metricas `pool_scheduler_vault_bytes` / `pool_scheduler_vault_evictions_total{reason}` e o
  bloco `vault` do `/stats`;
* rotulo do setup ativo: modos com placements identicos desempatam pelo `default_mode`
  (antes o primeiro do YAML, `M-sep`, rotulava o `/stats` de um parque que roda S-AG).
"""
from __future__ import annotations

import os
import sys
import uuid
from pathlib import Path

import pytest

sys.path.insert(0, os.path.dirname(__file__))

from test_r0_scheduler import (  # noqa: E402  (harness do R0 reaproveitado)
    BoardHealthSample,
    FakeClock,
    FakeParkAndTransport,
    FakeProbe,
    ThermalState,
    make_scheduler_cfg,
    set_v4_facts,
)

from pool_proxy import config as cfgmod  # noqa: E402
from pool_proxy.obs.metrics import Metrics  # noqa: E402
from pool_proxy.scheduler import GlobalScheduler  # noqa: E402
from pool_proxy.units import UnitRouter  # noqa: E402

HERE = Path(__file__).resolve().parent
R1_CANDIDATE = HERE.parent / "deploy" / "config-r1-candidate.yaml"
GIB = 1024 ** 3


# ---------------------------------------------------------------------------
# harness
# ---------------------------------------------------------------------------


class _FileTransport(FakeParkAndTransport):
    """Save v4 de verdade no diretorio do cofre: arquivo `unit-*.bin` + handle com filename."""

    def __init__(self, clock: FakeClock, directory: Path, size: int = 2048) -> None:
        super().__init__(clock)
        self.dir = Path(directory)
        self.size = int(size)

    async def save_v4(self, backend, slot, session_id, model=""):
        await self.clock.sleep(self.save_s)
        fname = f"unit-{backend}-{slot}-{uuid.uuid4().hex[:12]}.bin"
        (self.dir / fname).write_bytes(b"z" * self.size)
        blob = {"session_id": session_id, "origin": backend, "slot": slot,
                "filename": fname, "tokens": 16384, "bytes": self.size}
        return blob, self.size, self.save_s


def _healthy(sched: GlobalScheduler) -> None:
    for b in sched.boards.values():
        sched.update_board_health(b.backend, BoardHealthSample(
            http_ok=True,
            engine_on_gpu=True,
            thermal=(
                ThermalState(required=True, power_cap_w=238.0, sclk_mhz=2075,
                             sclk_level="2", perf_level="manual")
                if b.thermal.required else None
            ),
        ))


def _make(directory, *, vault: dict | None = None, transport=None, **sched_over):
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
    )
    _healthy(sched)
    return sched, park, clock, cfg


def _put_snapshot(directory, sched, sid, *, size=1024, age_s=0.0, board="rtx3090-27b",
                  slot=0, filename=None):
    """Indexa uma sessao com snapshot no tmpfs falso (`directory`)."""
    fname = filename or f"unit-{board}-{slot}-{sid}.bin"
    (Path(directory) / fname).write_bytes(b"x" * int(size))
    rec = sched.vault.ensure(sid, "27b", now=sched.clock())
    rec.board = board
    rec.slot = slot
    rec.tokens = 16384
    rec.v4_snapshot = {"session_id": sid, "filename": fname, "slot": slot,
                       "origin": board, "tokens": 16384}
    rec.v4_owner = sid
    rec.v4_bytes = int(size)
    rec.last_active_at = sched.clock() - float(age_s)
    return rec


def _files(directory) -> set[str]:
    return {p.name for p in Path(directory).iterdir()}


def _metrics(sched: GlobalScheduler) -> str:
    return sched.metrics.render([])


# ---------------------------------------------------------------------------
# 1. configuracao
# ---------------------------------------------------------------------------


def test_vault_cfg_defaults_override_e_validacao():
    cfg = make_scheduler_cfg()
    v = cfg.settings.units.scheduler.vault
    assert v.max_bytes == 20 * GIB
    assert v.ttl_s == pytest.approx(6 * 3600.0)
    assert v.sweep_s == pytest.approx(30.0)

    # A config de producao (R1) declara a politica explicitamente e carrega no parser real.
    prod = cfgmod.load(str(R1_CANDIDATE))
    pv = prod.settings.units.scheduler.vault
    assert pv.max_bytes == 20 * GIB
    assert pv.ttl_s == pytest.approx(21600.0)
    assert prod.settings.units.scheduler.enabled is True

    over = make_scheduler_cfg(scheduler_over={
        "vault": {"max_bytes": 1024, "ttl_s": 60, "sweep_s": 5}})
    ov = over.settings.units.scheduler.vault
    assert (ov.max_bytes, ov.ttl_s, ov.sweep_s) == (1024, 60.0, 5.0)

    # Kill switch explicito: 0 desliga a politica (nao e valor invalido).
    off = make_scheduler_cfg(scheduler_over={"vault": {"max_bytes": 0, "ttl_s": 0}})
    assert off.settings.units.scheduler.vault.max_bytes == 0
    assert off.settings.units.scheduler.vault.ttl_s == 0.0

    with pytest.raises(ValueError, match="vault"):
        make_scheduler_cfg(scheduler_over={"vault": {"max_bytes": -1}})
    with pytest.raises(ValueError, match="vault"):
        make_scheduler_cfg(scheduler_over={"vault": {"ttl_s": -1}})
    with pytest.raises(ValueError, match="vault"):
        make_scheduler_cfg(scheduler_over={"vault": {"sweep_s": 0}})
    with pytest.raises(ValueError, match="chaves desconhecidas"):
        make_scheduler_cfg(scheduler_over={"vault": {"nope": 1}})


# ---------------------------------------------------------------------------
# 2. fluxo: checkpoint alimenta o cofre e poda o snapshot anterior da sessao
# ---------------------------------------------------------------------------


async def test_fluxo_de_turnos_mantem_um_snapshot_por_sessao(tmp_path):
    park = _FileTransport(FakeClock(), tmp_path, size=4096)
    sched, _park, _clock, _cfg = _make(tmp_path, transport=park)

    lease = await sched.submit("s1", "27b", 16384, 64)
    await sched.complete_turn(lease, 16448)
    lease.release()
    first = sched.vault.get("s1").v4_snapshot["filename"]
    assert _files(tmp_path) == {first}
    assert sched.vault_bytes() == 4096

    lease2 = await sched.submit("s1", "27b", 16500, 64)
    await sched.complete_turn(lease2, 16564)
    lease2.release()
    second = sched.vault.get("s1").v4_snapshot["filename"]
    assert second != first
    # Um arquivo por sessao: o anterior sai do tmpfs no mesmo checkpoint (t2154/t2155).
    assert _files(tmp_path) == {second}
    assert sched.vault_bytes() == 4096

    snap = sched.snapshot()["vault"]
    assert snap["bytes"] == 4096
    assert snap["snapshots"] == 1
    assert snap["max_bytes"] == 20 * GIB
    assert snap["ttl_s"] == pytest.approx(21600.0)


# ---------------------------------------------------------------------------
# 3. TTL
# ---------------------------------------------------------------------------


async def test_ttl_despeja_snapshot_ocioso_e_marca_sessao_cold(tmp_path):
    sched, _park, clock, _cfg = _make(tmp_path, vault={"ttl_s": 600, "max_bytes": 0})
    _put_snapshot(tmp_path, sched, "velha", size=1024, age_s=700)
    _put_snapshot(tmp_path, sched, "nova", size=2048, age_s=10)

    out = sched.sweep_vault()

    assert out["evicted_ttl"] == 1
    assert _files(tmp_path) == {"unit-rtx3090-27b-0-nova.bin"}
    assert sched.vault.get("velha") is None          # indice ocioso limpo junto
    assert sched.vault.get("nova").v4_snapshot is not None
    assert sched.vault_bytes() == 2048
    assert sched.snapshot()["vault"]["evictions"] == {"ttl": 1}

    metrics = _metrics(sched)
    assert "pool_scheduler_vault_bytes 2048" in metrics
    assert 'pool_scheduler_vault_evictions_total{reason="ttl"} 1' in metrics

    # Varredura seguinte e idempotente: nada mais venceu.
    assert sched.sweep_vault()["evicted_ttl"] == 0

    # `ttl_s: 0` desliga o TTL (kill switch): nada e despejado por idade.
    clock.t += 10 ** 6
    sched.cfg.vault.ttl_s = 0.0
    assert sched.sweep_vault()["evicted_ttl"] == 0
    assert sched.vault.get("nova") is not None


# ---------------------------------------------------------------------------
# 4. LRU sob pressao
# ---------------------------------------------------------------------------


async def test_lru_sob_pressao_respeita_teto_em_bytes(tmp_path):
    sched, _park, _clock, _cfg = _make(tmp_path, vault={"max_bytes": 2500, "ttl_s": 0})
    for i, age in enumerate((400, 300, 200, 100)):        # s0 = mais antiga
        _put_snapshot(tmp_path, sched, f"s{i}", size=1024, age_s=age, slot=i % 2)
    (tmp_path / "handoff-legado.bin").write_bytes(b"y" * 9999)   # arquivo de outro fluxo

    assert sched.vault_bytes() == 4096
    out = sched.sweep_vault()

    assert out["evicted_lru"] == 2
    assert out["bytes"] == 2048
    assert sched.vault_bytes() <= 2500
    left = _files(tmp_path)
    assert left == {"unit-rtx3090-27b-0-s2.bin", "unit-rtx3090-27b-1-s3.bin",
                    "handoff-legado.bin"}
    assert sched.snapshot()["vault"]["evictions"] == {"lru_bytes": 2}

    # Teto desligado: nada sai mesmo com o cofre acima de qualquer limite.
    sched.cfg.vault.max_bytes = 0
    _put_snapshot(tmp_path, sched, "extra", size=1024, age_s=999)
    assert sched.sweep_vault()["evicted_lru"] == 0


# ---------------------------------------------------------------------------
# 5. sessao em uso/migracao protegida
# ---------------------------------------------------------------------------


async def test_sessao_em_migracao_ativa_nao_e_despejada(tmp_path):
    sched, _park, _clock, _cfg = _make(tmp_path, vault={"max_bytes": 1024, "ttl_s": 60})
    _put_snapshot(tmp_path, sched, "em-voo", size=1024, age_s=10_000)
    _put_snapshot(tmp_path, sched, "na-fila", size=1024, age_s=10_000)
    _put_snapshot(tmp_path, sched, "migrando", size=1024, age_s=10_000)
    _put_snapshot(tmp_path, sched, "pendente", size=1024, age_s=10_000)
    _put_snapshot(tmp_path, sched, "livre", size=1024, age_s=900)

    sched._inflight_sessions["em-voo"] = 1
    sched._migrating_session = "migrando"
    sched.queue.append(type("Q", (), {"session_id": "na-fila", "cancelled": False})())
    sched._pending_migrations["req-1"] = type(
        "M", (), {"plan": type("P", (), {"session_id": "pendente"})()})()

    out = sched.sweep_vault()

    assert "unit-rtx3090-27b-0-em-voo.bin" in _files(tmp_path)
    assert "unit-rtx3090-27b-0-na-fila.bin" in _files(tmp_path)
    assert "unit-rtx3090-27b-0-migrando.bin" in _files(tmp_path)
    assert "unit-rtx3090-27b-0-pendente.bin" in _files(tmp_path)
    assert "unit-rtx3090-27b-0-livre.bin" not in _files(tmp_path)
    assert out["evicted_ttl"] == 1
    for sid in ("em-voo", "na-fila", "migrando", "pendente"):
        assert sched.vault.get(sid).v4_snapshot is not None

    # Solta o lease: agora a sessao e elegivel (TTL vencido) e sai.
    sched._inflight_sessions.pop("em-voo")
    sched.sweep_vault()
    assert "unit-rtx3090-27b-0-em-voo.bin" not in _files(tmp_path)


async def test_troca_de_setup_em_andamento_nao_despeja(tmp_path):
    sched, _park, _clock, _cfg = _make(tmp_path, vault={"max_bytes": 1024, "ttl_s": 60})
    _put_snapshot(tmp_path, sched, "s1", size=2048, age_s=10_000)
    sched.switching = "S-MIX"

    out = sched.sweep_vault()

    assert out["evicted_ttl"] == 0 and out["evicted_lru"] == 0
    assert _files(tmp_path) == {"unit-rtx3090-27b-0-s1.bin"}
    assert sched.vault.get("s1").v4_snapshot is not None


# ---------------------------------------------------------------------------
# 6. fail-safe do unlink
# ---------------------------------------------------------------------------


async def test_unlink_falha_marca_sessao_cold_sem_mentir_no_gauge(tmp_path):
    sched, _park, _clock, _cfg = _make(tmp_path, vault={"max_bytes": 0, "ttl_s": 60})
    rec = _put_snapshot(tmp_path, sched, "travada", size=1024, age_s=900)
    fname = rec.v4_snapshot["filename"]
    (tmp_path / fname).unlink()
    (tmp_path / fname).mkdir()          # unlink de diretorio -> IsADirectoryError (OSError)

    out = sched.sweep_vault()

    assert out["evicted_ttl"] == 1
    assert sched.vault.get("travada").v4_snapshot is None     # cold: nao aponta para nada
    assert sched.vault.get("travada").v4_bytes == 0
    assert sched.snapshot()["vault"]["evictions"] == {"unlink_failed": 1}
    metrics = _metrics(sched)
    assert 'pool_scheduler_vault_evictions_total{reason="unlink_failed"} 1' in metrics
    assert "pool_scheduler_vault_bytes 0" in metrics


# ---------------------------------------------------------------------------
# 7. rotulo do setup ativo no /stats
# ---------------------------------------------------------------------------


def test_sync_desempata_pelo_modo_declarado():
    """M-sep e S-AG com os mesmos placements: o /stats tem de dizer S-AG (default)."""
    cfg = cfgmod.load(str(R1_CANDIDATE))
    # t2169: o `default_mode` da config viva virou `S-MIX`, entao este teste fixa o cenario
    # original (declarado S-AG) para continuar provando o desempate da t2155. O caso do
    # default novo (S-MIX declarado com parque S-AG de pe) esta em
    # `test_t2169_setup_kept_down.py::test_sync_rotula_o_setup_de_pe_com_default_s_mix`.
    cfg.settings.units.default_mode = "S-AG"
    clock = FakeClock()
    park = FakeParkAndTransport(clock)
    park.ready = {"rtx3090-27b": True, "rx-27b": True}
    router = UnitRouter(cfg.settings.units, park, clock=clock.now)

    assert router.modes["M-sep"] and router.modes["S-AG"]
    mode = router.sync(running={"rtx3090-27b", "rx-27b"})

    assert mode == "S-AG"
    snap = router.snapshot()
    assert snap["mode"] == "S-AG"
    assert snap["mode_declared"] == "S-AG"
    assert snap["mode_block"] is True
    assert snap["mode_description"]

    # Modo nao declarado com mais placas de pe continua vencendo: S-MIX (3090 + bloco AMD)
    # tem os dois placements de pe, o S-AG declarado so um.
    park.ready = {"rtx3090-27b": True, "amd-block-35b": True, "rx-27b": True}
    assert router.sync(running={"rtx3090-27b", "amd-block-35b"}) == "S-MIX"


def test_stats_expoe_setup_e_cofre(tmp_path):
    """`/stats` (via snapshot do scheduler) rotula setup ativo e o estado do cofre."""
    sched, _park, _clock, _cfg = _make(tmp_path, vault={"max_bytes": 4096})
    _put_snapshot(tmp_path, sched, "s1", size=1024)
    body = sched.snapshot()
    assert body["setup"] == "S-AG"
    assert body["setup_declared"] == "S-AG"
    assert body["vault"]["bytes"] == 1024
    assert body["vault"]["max_bytes"] == 4096
    assert body["vault"]["sessions"] == 1


# ---------------------------------------------------------------------------
# 8. orfaos de restart
# ---------------------------------------------------------------------------


async def test_orfaos_de_restart_saem_do_tmpfs(tmp_path):
    """Restart = indice em memoria vazio; `unit-*.bin` sem dono tem de sair (senao enche)."""
    import time as _time

    sched, _park, _clock, _cfg = _make(tmp_path, vault={"max_bytes": 0, "ttl_s": 0})
    velho = tmp_path / "unit-rtx3090-27b-0-orfao-velho.bin"
    velho.write_bytes(b"o" * 512)
    os.utime(velho, (0, 0))                      # mtime de 1970: mais velho que a carencia
    novo = tmp_path / "unit-rtx3090-27b-0-em-curso.bin"
    novo.write_bytes(b"n" * 512)                 # mtime agora: pode ser save em andamento
    outro = tmp_path / "sess-legado.bin"         # namespace do handoff legado: intocado
    outro.write_bytes(b"l" * 512)
    referenciado = _put_snapshot(tmp_path, sched, "viva", size=512)

    out = sched.sweep_vault()

    assert not velho.exists()
    assert novo.exists() and outro.exists()
    assert (tmp_path / referenciado.v4_snapshot["filename"]).exists()
    assert sched.snapshot()["vault"]["evictions"] == {"orphan": 1}
    metrics = _metrics(sched)
    assert 'pool_scheduler_vault_evictions_total{reason="orphan"} 1' in metrics
    assert out["snapshots"] == 1

    # Carencia vencida: agora o "em curso" tambem e orfao e sai.
    os.utime(novo, (0, 0))
    sched.sweep_vault()
    assert not novo.exists() and outro.exists()
