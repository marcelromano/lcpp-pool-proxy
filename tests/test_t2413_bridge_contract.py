"""t2413 item 4 — contrato ponte -> pool com fixtures do `/health` REAL (F-086).

Sugestao 5 da t2410: os testes do pool usavam payload escrito a mao
(`test_t2151_http_health.bridge_payload`), entao um campo novo/renomeado na ponte so'
aparecia em producao. Aqui os fixtures sao **o corpo do `GET /health`** de cada ponte,
gerados pelo codigo de producao (`tests/fixtures/bridge-health/gen_fixtures.py`) e
consumidos pelo `HttpHealthCollector` de verdade — o elo que faltava entre as duas suites.

Cobre tambem o item 3 do lado do pool: os contadores de journal que a ponte passou a
publicar (`journal_reads`, `journal_degraded_total`, `journal_failed_total`,
`journal_bytes_last`) viram metrica do pool, com o **mesmo** payload do fixture.

Nada aqui fala com CT/GPU/rede externa: o fixture e' um arquivo e o "transporte" e' um
`fetcher` que devolve o JSON; o relogio do coletor e' injetado (`ts` do fixture + 1 s).
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

from pool_proxy import config as cfgmod
from pool_proxy.metrics import Metrics
from pool_proxy.scheduler import BoardState, HttpHealthCollector, ThermalState

AQUI = Path(__file__).resolve().parent
FIXTURES = AQUI / "fixtures" / "bridge-health"
DEPLOY_DIR = AQUI.parent / "deploy"
R1_CANDIDATE = DEPLOY_DIR / "config-r1-candidate.yaml"
AMD = "rx-amd.json"
NVIDIA = "rtx3090-nvidia.json"
TS = 1_700_000_500.0            # `ts` fixo dos fixtures (ver gen_fixtures.py)


def fixture(nome: str) -> dict:
    return json.loads((FIXTURES / nome).read_text(encoding="utf-8"))


def manifest() -> dict:
    return json.loads((FIXTURES / "MANIFEST.json").read_text(encoding="utf-8"))


def collector_para(nome: str, **kwargs) -> HttpHealthCollector:
    """Coletor com o payload real da ponte e relogio no instante do fixture (+1 s)."""
    payload = fixture(nome)
    return HttpHealthCollector(
        "http://rx-host:8010/health",
        engines=kwargs.pop("engines", {}),
        fetcher=lambda url, timeout: payload,
        clock=kwargs.pop("clock", lambda: TS + 1.0),
        **kwargs,
    )


def board_for(name: str, *, thermal_required: bool = True) -> BoardState:
    return BoardState(
        backend=name, units=("u-x",), arch="hip", setup="S-MIX", product="27b",
        model="pool", slots_total=1, ctx_max=8192, vram_total_gib=19.2,
        thermal=ThermalState(required=thermal_required),
    )


def gerador():
    """Importa o gerador dos fixtures (mesmo modulo que produziu os JSONs)."""
    spec = importlib.util.spec_from_file_location(
        "t2413_gen_fixtures", FIXTURES / "gen_fixtures.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module


# ---------------------------------------------------------------------------
# 1. integridade dos fixtures
# ---------------------------------------------------------------------------


def test_manifesto_bate_com_os_fixtures():
    man = manifest()
    assert man["ts"] == TS
    for nome in (AMD, NVIDIA):
        texto = (FIXTURES / nome).read_text(encoding="utf-8")
        assert hashlib.sha256(texto.encode("utf-8")).hexdigest() == \
            man["arquivos"][nome]["sha256"], (
                f"{nome} fora do manifesto: rode "
                "`python tests/fixtures/bridge-health/gen_fixtures.py`")
        payload = json.loads(texto)
        assert payload["schema"] == 1
        assert payload["ts"] == TS
        assert man["arquivos"][nome]["source"] == payload["source"]
        assert sorted(man["arquivos"][nome]["engines"]) == sorted(payload["engines"])


@pytest.mark.parametrize("nome", [AMD, NVIDIA])
def test_fixture_e_o_que_a_ponte_publica_hoje(nome, tmp_path):
    """O fixture nao pode envelhecer: e' o `/health` gerado agora pelo codigo da ponte."""
    gen = gerador()
    if nome == AMD:
        gerado = gen.build_amd(tmp_path / "amd")
    else:
        gerado = gen.build_nvidia(tmp_path / "nvidia")
    assert gerado == fixture(nome), (
        "o `/health` da ponte mudou: rode "
        "`python tests/fixtures/bridge-health/gen_fixtures.py`")


# ---------------------------------------------------------------------------
# 2. o coletor do pool aceita o payload real (caminho feliz e fail-closed)
# ---------------------------------------------------------------------------


async def test_amd_fixture_prova_a_engine_na_gpu():
    col = collector_para(AMD, engines={"rx-27b": "u-rx-27b"},
                         expected_uuid="GPU-2d4056c3af2f7817")
    sample = await col.collect(board_for("rx-27b"))
    assert sample is not None
    assert sample.engine_on_gpu is True
    assert sample.http_ok is True
    assert sample.vram_used_gib == pytest.approx(18.69, abs=0.01)
    assert sample.vram_total_gib == pytest.approx(19.98, abs=0.01)
    assert sample.engine_epoch and sample.engine_epoch.startswith("6595:")
    assert sample.thermal is not None and sample.thermal.in_contract is True
    assert sample.thermal.power_cap_w == pytest.approx(238.0)
    assert sample.thermal.junction_c == pytest.approx(106.0)
    assert col.last_error is None


async def test_nvidia_fixture_prova_a_engine_na_gpu():
    col = collector_para(NVIDIA, engines={"rtx3090-27b": "nvidia-ik"},
                         expected_uuid="GPU-63063a5a-39b7-6276-8837-53730aefc19d")
    sample = await col.collect(board_for("rtx3090-27b", thermal_required=False))
    assert sample.engine_on_gpu is True
    assert sample.http_ok is True
    assert sample.vram_used_gib == pytest.approx(19.39, abs=0.01)
    assert sample.vram_total_gib == pytest.approx(24.0, abs=0.01)
    assert sample.thermal is None       # a ponte do rtx3090-host nao e' dona da termica da RX
    assert col.last_error is None


async def test_amd_fixture_engine_parada_continua_fail_closed():
    """A engine de 35B esta `inactive` no fixture (`journal_reason=unit_inactive`)."""
    col = collector_para(AMD, engines={"amd-block-35b": "u-hip-35b"})
    sample = await col.collect(board_for("amd-block-35b"))
    assert sample.engine_on_gpu is False
    assert sample.vram_used_gib == 0.0
    # prova positiva (payload valido, `on_gpu=false`): telemetria da placa presente, engine
    # nao provada e motivo explicito no lugar do silencio
    assert sample.thermal is not None
    assert "engine_not_on_gpu" in (col.last_error or "")
    assert col.last_transition["amd-block-35b"]["state"] == "absent"


async def test_amd_fixture_com_uuid_de_outra_placa_e_recusado():
    col = collector_para(AMD, engines={"rx-27b": "u-rx-27b"},
                         expected_uuid="GPU-63063a5a-39b7-6276-8837-53730aefc19d")
    sample = await col.collect(board_for("rx-27b"))
    assert sample.engine_on_gpu is False
    assert "uuid" in (col.last_error or "")


# ---------------------------------------------------------------------------
# 3. contrato de campos: a ponte publica tudo o que o pool le
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("nome,unit", [(AMD, "u-rx-27b"), (NVIDIA, "nvidia-ik")])
def test_ponte_publica_os_contadores_de_journal_que_o_pool_consome(nome, unit):
    eng = fixture(nome)["engines"][unit]
    for local, campo in HttpHealthCollector.JOURNAL_FIELDS:
        assert campo in eng, f"{nome}: a ponte nao publica {campo}"
        assert isinstance(eng[campo], int), f"{nome}: {campo} nao e' inteiro"
    # o formato do t2410 tambem continua la (o coletor le `on_gpu`/`journal_checked`)
    for campo in ("on_gpu", "journal_checked", "journal_state", "cpu_fallback", "vram_gib"):
        assert campo in eng, f"{nome}: campo do contrato ausente: {campo}"


def test_config_viva_mapeia_exatamente_os_backends_dos_fixtures():
    """O elo que ninguem testava: os backends da config do R1 existem no `/health`."""
    cfg = cfgmod.load(str(R1_CANDIDATE))
    bridges = cfg.settings.units.scheduler.health_bridges
    por_url = {b.url: b for b in bridges}
    amd = por_url["http://rx-host:8010/health"]
    nvidia = por_url["http://rtx3090-host:8011/health"]
    publicados_amd = set(fixture(AMD)["backends"])
    publicados_nv = set(fixture(NVIDIA)["backends"])
    assert set(amd.engines) <= publicados_amd
    assert set(nvidia.engines) <= publicados_nv
    # e cada unit mapeada existe no payload (senao o pool veria `engine_missing`)
    for bridge, nome in ((amd, AMD), (nvidia, NVIDIA)):
        units = set(fixture(nome)["engines"])
        assert set(bridge.engines.values()) <= units
    # UUIDs da config batem com os das pontes
    assert fixture(AMD)["gpu"]["uuid"] == amd.expected_uuid
    assert fixture(NVIDIA)["gpu"]["uuid"] == nvidia.expected_uuid


# ---------------------------------------------------------------------------
# 4. item 3: os contadores da ponte viram metrica do pool
# ---------------------------------------------------------------------------


async def test_contadores_de_journal_da_ponte_viram_metrica_do_pool():
    metrics = Metrics()
    col = collector_para(AMD, engines={"rx-27b": "u-rx-27b"}, metrics=metrics)
    await col.collect(board_for("rx-27b"))
    assert metrics.health_bridge_journal["rx-27b"] == (1, 0, 0, 196608)
    texto = metrics.render(())
    assert 'pool_health_bridge_journal_reads_total{backend="rx-27b"} 1' in texto
    assert 'pool_health_bridge_journal_degraded_total{backend="rx-27b"} 0' in texto
    assert 'pool_health_bridge_journal_failed_total{backend="rx-27b"} 0' in texto
    assert 'pool_health_bridge_journal_bytes_last{backend="rx-27b"} 196608' in texto


async def test_ponte_antiga_sem_os_campos_nao_inventa_metrica():
    payload = fixture(AMD)
    eng = payload["engines"]["u-rx-27b"]
    for _local, campo in HttpHealthCollector.JOURNAL_FIELDS:
        eng.pop(campo)
    metrics = Metrics()
    col = HttpHealthCollector(
        "http://rx-host:8010/health", engines={"rx-27b": "u-rx-27b"},
        fetcher=lambda url, timeout: payload, clock=lambda: TS + 1.0, metrics=metrics)
    sample = await col.collect(board_for("rx-27b"))
    assert sample.engine_on_gpu is True          # o resto do contrato segue valendo
    assert metrics.health_bridge_journal == {}
    assert "pool_health_bridge_journal" not in metrics.render(())


async def test_contadores_da_ponte_desatualizados_nao_quebram_o_pool():
    """Campo com lixo (string/negativo) nao derruba a coleta nem publica numero errado."""
    payload = fixture(AMD)
    eng = payload["engines"]["u-rx-27b"]
    eng["journal_reads"] = "muitas"
    metrics = Metrics()
    col = HttpHealthCollector(
        "http://rx-host:8010/health", engines={"rx-27b": "u-rx-27b"},
        fetcher=lambda url, timeout: payload, clock=lambda: TS + 1.0, metrics=metrics)
    sample = await col.collect(board_for("rx-27b"))
    assert sample.engine_on_gpu is True
    assert metrics.health_bridge_journal == {}

    payload = fixture(AMD)
    payload["engines"]["u-rx-27b"].update(journal_reads=5, journal_degraded_total=-3,
                                          journal_failed_total=2, journal_bytes_last=0)
    metrics = Metrics()
    col = HttpHealthCollector(
        "http://rx-host:8099/health", engines={"rx-27b": "u-rx-27b"},
        fetcher=lambda url, timeout: payload, clock=lambda: TS + 1.0, metrics=metrics)
    await col.collect(board_for("rx-27b"))
    assert metrics.health_bridge_journal["rx-27b"] == (5, 0, 2, 0)
