"""F-277/t2514 — o relogio VIRTUAL nos testes de scheduler e' o que mantem a suite plana.

A sugestao #4 da t2494 (S22) pedia converter `test_t2160` (setups), `test_t2198` (on-demand)
e `test_t2487` (histerese) para o relogio virtual: eles eram os que "esperavam parede" e
custavam ~15 s da suite rapida. A conversao ja' aconteceu (todos usam `bench.fakes.FakeClock`
ou `bench.clock.VirtualClock`); o que faltava era a **guarda** — sem ela, o proximo teste que
precisar de "meio segundo de folga" volta a pagar parede e a suite rapida perde o sentido.

A regra que este arquivo fixa (a mesma dos duplos em `bench/`, S3):

* arquivo de teste de **politica do scheduler** usa um relogio virtual da bancada;
* nao chama `time.sleep` (parede) nem `asyncio.sleep(<positivo>)` — `asyncio.sleep(0)` e'
  so' um ponto de rendicao do loop e continua valendo;
* o `slow` continua declarado em `SLOW_FILES` para quem PRECISA de parede (dreno, subprocesso,
  sysfs): a regra vale para a politica, nao para a bancada de tempo real.

Medido em 2026-12-01 (Windows, `.venv`): os quatro arquivos somam **0,49 s** para 69 testes
(`pytest -q --durations=0 tests/test_t2160_setups.py tests/test_t2198_on_demand.py
tests/test_t2487_ondemand_hysteresis.py`), contra os ~15 s que a t2494 estimava de ganho.
"""
from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

#: Arquivos que dirigem a POLITICA do scheduler (setups, on-demand, histerese) e o harness
#: do R0: nenhum deles pode esperar parede (o ganho some no primeiro `sleep(0.5)`).
POLITICA = (
    "tests/test_t2160_setups.py",
    "tests/test_t2198_on_demand.py",
    "tests/test_t2487_ondemand_hysteresis.py",
    "tests/test_t2317_inkling.py",
    "tests/test_r0_scheduler.py",
)

RELOGIO_VIRTUAL = re.compile(r"\b(FakeClock|VirtualClock)\b")


def _fonte(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


@pytest.mark.parametrize("rel", POLITICA)
def test_politica_do_scheduler_usa_relogio_virtual(rel):
    if (ROOT / ".public-mirror").exists() and not (ROOT / rel).is_file():
        pytest.skip("test depends on the internal repository layout")
    fonte = _fonte(rel)
    assert RELOGIO_VIRTUAL.search(fonte), (
        f"{rel} nao usa FakeClock/VirtualClock: a politica do scheduler roda em tempo "
        "virtual (bench/fakes.py + bench/clock.py); esperar parede tira ~15 s da suite rapida")


@pytest.mark.parametrize("rel", POLITICA)
def test_politica_do_scheduler_nao_espera_parede(rel):
    if (ROOT / ".public-mirror").exists() and not (ROOT / rel).is_file():
        pytest.skip("test depends on the internal repository layout")
    fonte = _fonte(rel)
    assert "time.sleep(" not in fonte, f"{rel}: `time.sleep` (parede) na politica do scheduler"
    for no in ast.walk(ast.parse(fonte)):
        if not isinstance(no, ast.Call):
            continue
        alvo = no.func
        nome = getattr(alvo, "attr", getattr(alvo, "id", ""))
        if nome != "sleep" or not no.args:
            continue
        # `self.clock.sleep(...)`/`clock.sleep(...)` E' o relogio virtual da bancada.
        base = ast.unparse(alvo.value) if isinstance(alvo, ast.Attribute) else ""
        if "clock" in base:
            continue
        arg = no.args[0]
        # `asyncio.sleep(0)` rende o loop e nao espera: so' o positivo e' proibido.
        if isinstance(arg, ast.Constant) and isinstance(arg.value, (int, float)):
            assert arg.value == 0, (
                f"{rel}:{no.lineno}: `sleep({arg.value})` de parede na politica; use "
                "`clock.sleep(...)`/`clock.advance(...)` da bancada")


def test_slow_continua_para_quem_precisa_de_parede():
    """A regra nao engole a bancada real: os arquivos de tempo real seguem em `SLOW_FILES`."""
    from conftest import SLOW_FILES

    assert "tests/test_drain.py" in SLOW_FILES
    assert "tests/test_handoff.py" in SLOW_FILES
    for rel in POLITICA:
        assert rel not in SLOW_FILES, f"{rel} nao pode ser `slow`: e' politica com relogio virtual"
