"""L5/t2875 — gauges de PLACA e energia no `/metrics` (`pool_gpu_*`).

O `/metrics` do pool publicava ~100 nomes `pool_*` de **decisao**, mas nenhum gauge de placa:
VRAM livre/total, temperatura, potencia e "engine no ar" so' existiam no JSON do
`/stats.health` (ponte de saude) e no `_build_board`. Prova de uso do defeito: o
`tools/pp_alert.py` le **so'** `/metrics`, entao VRAM baixa, temperatura e engine ausente
eram invisiveis para o unico vigia automatico do canal do dono.

O que estes testes fixam (o portao de CPU do brief):

1. fixture de payload da ponte (3 backends: um completo, um sem o campo de potencia, um com
   amostra VENCIDA) -> o `render()` produz os gauges certos e **omite** o que e' stale;
2. cardinalidade: linhas de serie <= `backends x 8`;
3. tipo Prometheus: `# HELP` + `# TYPE ... gauge` e valor nao finito DESCARTADO (nunca
   `NaN`/`Inf` no texto do expositor);
4. nenhuma coleta nova no caminho do scrap (o `render()` so' le o retrato);
5. kill switch `settings.metrics_gpu_gauges` (a familia inteira some);
6. a regra nova do `tools/pp_alert.py`: VRAM livre abaixo do limiar com amostra FRESCA
   dispara, amostra vencida NAO dispara (fail-closed contra alerta fantasma).

Nada aqui abre socket de engine, host ou CT: o transporte da ponte e' injetado
(`fetcher_factory`), como em `test_t2156_multi_bridge.py`.
"""
from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import pytest

from pool_proxy.config import HealthBridgeCfg
from pool_proxy.obs.metrics import Metrics
from pool_proxy.scheduler import BoardState, ThermalState

ROOT = Path(__file__).resolve().parents[1]
GIB = 1024 ** 3

URL_RX = "http://192.0.2.167:8010/health"
URL_3090 = "http://192.0.2.66:8011/health"
URL_35B = "http://192.0.2.167:8012/health"

RX_27B, RTX_27B, BLOCK_35B = "rx-27b", "rtx3090-27b", "amd-block-35b"


# --------------------------------------------------------------------------- fixtures
class Relogio:
    """Relogio de parede controlavel (o coletor e o expositor leem o MESMO instante)."""

    def __init__(self, agora: float = 1_000.0) -> None:
        self.agora = float(agora)

    def __call__(self) -> float:
        return self.agora

    def avancar(self, segundos: float) -> None:
        self.agora += float(segundos)


def payload(*, ts: float, uuid: str, total_gib: float, used_gib: float,
            unit: str, engine_gib: float, temps: dict | None = None,
            power: dict | None = None, on_gpu: bool = True) -> dict:
    """Payload de ponte no contrato real (`schema: 1`, `gpu`, `engines`) recortado.

    `power={}` remove a potencia (ponte que nao publica) e `temps=None` remove a temperatura:
    os dois casos de "campo faltando" que o gauge tem de tratar como AUSENCIA, nunca zero.
    """
    gpu: dict = {"uuid": uuid, "read_ok": True, "vram_used_gib": used_gib,
                 "vram_total_gib": total_gib, "errors": []}
    if temps is not None:
        gpu["temps_c"] = dict(temps)
        gpu["temp_max_c"] = max(temps.values())
    if power:
        gpu.update(power)
    return {
        "schema": 1, "readonly": True, "ts": ts, "gpu": gpu,
        "engines": {unit: {"unit": unit, "active": True, "health_ok": True,
                           "pid": 4242, "started_at": ts - 30.0,
                           "vram_gib": engine_gib, "on_gpu": on_gpu,
                           "journal_checked": True, "cpu_fallback": not on_gpu}},
        "ok": True,
    }


def pontes(*, hold_35b: float = 60.0, hold_outras: float = 120.0) -> list[HealthBridgeCfg]:
    return [
        HealthBridgeCfg(url=URL_RX, engines={RX_27B: "u-rx-27b"}, timeout_s=2.0,
                        max_age_s=10.0, absent_hold_s=hold_outras, min_vram_gib=0.5),
        HealthBridgeCfg(url=URL_3090, engines={RTX_27B: "nvidia-ik"}, timeout_s=2.0,
                        max_age_s=10.0, absent_hold_s=hold_outras, min_vram_gib=0.5),
        HealthBridgeCfg(url=URL_35B, engines={BLOCK_35B: "u-hip-35b"}, timeout_s=2.0,
                        max_age_s=10.0, absent_hold_s=hold_35b, min_vram_gib=0.5),
    ]


def board(backend: str) -> BoardState:
    return BoardState(
        backend=backend, units=("u-x",), arch="hip", setup="S-AG", product="27b",
        model="m", slots_total=1, ctx_max=32768, vram_total_gib=19.2,
        thermal=ThermalState(required=False),
    )


def fetcher_de(payloads: dict[str, dict | None], chamadas: list[str] | None = None):
    """`fetcher_factory` da ponte: URL -> callback que devolve o payload fixo (sem HTTP)."""
    def factory(url: str):
        def buscar(_url: str, _timeout: float):
            if chamadas is not None:
                chamadas.append(url)
            return payloads.get(url)
        return buscar
    return factory


def coletor(*, relogio: Relogio, metrics: Metrics, payloads: dict[str, dict | None],
            hold_35b: float = 60.0, hold_outras: float = 120.0,
            chamadas: list[str] | None = None):
    """Despacho por ponte com transporte e relogio injetados (sem HTTP, sem host).

    Montado a mao de proposito: o `build_health_collector` de producao nao aceita `clock`,
    e o teste precisa do MESMO relogio no coletor e no expositor para exercitar a idade.
    """
    from pool_proxy.health_bridges import MultiBridgeHealthCollector
    from pool_proxy.scheduler import HttpHealthCollector

    factory = fetcher_de(payloads, chamadas)
    return MultiBridgeHealthCollector([
        HttpHealthCollector(cfg.url, engines=cfg.engines, timeout_s=cfg.timeout_s,
                            max_age_s=cfg.max_age_s, min_vram_gib=cfg.min_vram_gib,
                            fetcher=factory(cfg.url),
                            absent_hold_s=cfg.absent_hold_s, metrics=metrics,
                            clock=relogio)
        for cfg in pontes(hold_35b=hold_35b, hold_outras=hold_outras)
    ])


async def coletar(coletores, backends: list[str]) -> None:
    for backend in backends:
        await coletores.collect(board(backend))


def payloads_do_portao(ts: float) -> dict[str, dict]:
    """Os tres backends do portao: completo, sem potencia e (depois) vencido."""
    return {
        URL_RX: payload(ts=ts, uuid="GPU-aaaaaaaa", total_gib=19.98, used_gib=19.0,
                        unit="u-rx-27b", engine_gib=18.7,
                        temps={"edge": 85.0, "junction": 84.0, "mem": 98.0},
                        power={"power_avg_w": 223.0, "power_cap_w": 238.0}),
        # ponte que NAO publica potencia: o gauge de watts nao pode sair para este backend
        URL_3090: payload(ts=ts, uuid="GPU-bbbbbbbb", total_gib=24.0, used_gib=19.4,
                          unit="nvidia-ik", engine_gib=19.39, temps={"gpu": 40.0},
                          power={}),
        URL_35B: payload(ts=ts, uuid="GPU-cccccccc", total_gib=19.98, used_gib=5.0,
                         unit="u-hip-35b", engine_gib=4.8, temps={"gpu": 61.0},
                         power={"power_avg_w": 180.0}),
    }


def render(metrics: Metrics) -> str:
    return metrics.render([])


def series(texto: str, prefixo: str = "pool_gpu_") -> list[str]:
    """Linhas de SERIE (sem `#`), para cardinalidade e presenca por familia."""
    return [ln for ln in texto.splitlines() if ln.startswith(prefixo)]


# ----------------------------------------------------------------- 1. gauges publicados
async def test_gauges_das_tres_placas_e_omitacao_do_vencido():
    relogio = Relogio()
    metrics = Metrics(clock=relogio)
    col = coletor(relogio=relogio, metrics=metrics,
                  payloads=payloads_do_portao(relogio.agora),
                  hold_35b=60.0, hold_outras=120.0)
    await coletar(col, [RX_27B, RTX_27B, BLOCK_35B])
    texto = render(metrics)

    # VRAM livre = (total - usada) da MESMA amostra do `/stats.health`, em BYTES
    assert f'pool_gpu_vram_free_bytes{{backend="{RX_27B}",unit="u-rx-27b"}} ' \
           f'{(19.98 - 18.7) * GIB:.0f}' in texto.replace("\r\n", "\n")
    assert f'pool_gpu_vram_total_bytes{{backend="{RTX_27B}",unit="nvidia-ik"}} ' \
           f'{24.0 * GIB:.0f}' in texto
    # temperatura = maior sensor do payload (a `mem` da RX e' a regua da F-097)
    assert f'pool_gpu_temp_celsius{{backend="{RX_27B}",unit="u-rx-27b"}} 98.0' in texto
    assert f'pool_gpu_temp_celsius{{backend="{RTX_27B}",unit="nvidia-ik"}} 40.0' in texto
    # potencia: presente onde a ponte publica, AUSENTE na ponte sem o campo
    assert f'pool_gpu_power_watts{{backend="{RX_27B}",unit="u-rx-27b"}} 223.00' in texto
    assert f'pool_gpu_power_watts{{backend="{BLOCK_35B}"' in texto
    assert f'pool_gpu_power_watts{{backend="{RTX_27B}"' not in texto
    # engine no ar por backend + idade sempre publicada
    assert f'pool_gpu_engine_on_gpu{{backend="{RX_27B}"}} 1' in texto
    for backend in (RX_27B, RTX_27B, BLOCK_35B):
        assert f'pool_gpu_sample_age_seconds{{backend="{backend}"' in texto

    # 61 s depois: a ponte do 35B vence (hold 60 s) e so' a IDADE dela sai; as outras duas
    # continuam (hold 120 s) — teto por ponte, nao global.
    relogio.avancar(61.0)
    texto = render(metrics)
    assert f'pool_gpu_vram_free_bytes{{backend="{BLOCK_35B}"' not in texto
    assert f'pool_gpu_temp_celsius{{backend="{BLOCK_35B}"' not in texto
    assert f'pool_gpu_engine_on_gpu{{backend="{BLOCK_35B}"' not in texto
    assert f'pool_gpu_sample_age_seconds{{backend="{BLOCK_35B}",unit="u-hip-35b"}} 61.000' in texto
    assert f'pool_gpu_vram_free_bytes{{backend="{RX_27B}"' in texto
    assert f'pool_gpu_engine_on_gpu{{backend="{RTX_27B}"}} 1' in texto

    # e 121 s depois as tres venceram: nenhuma familia de numero, so' idade
    relogio.avancar(60.0)
    texto = render(metrics)
    familias = {ln.split("{")[0].split(" ")[0] for ln in series(texto)}
    assert familias == {"pool_gpu_sample_age_seconds"}, familias
    assert "pool_gpu_vram_free_bytes 0" not in texto       # nunca zero no lugar de ausencia


async def test_amostra_que_o_coletor_recusa_nao_vira_gauge():
    """Payload velho na hora da leitura: o coletor nao publica (nem 0, nem valor velho)."""
    relogio = Relogio()
    metrics = Metrics(clock=relogio)
    pay = payloads_do_portao(relogio.agora)
    pay[URL_RX] = payload(ts=relogio.agora - 300.0, uuid="GPU-aaaaaaaa", total_gib=19.98,
                          used_gib=19.0, unit="u-rx-27b", engine_gib=18.7,
                          temps={"edge": 85.0}, power={"power_avg_w": 200.0})
    col = coletor(relogio=relogio, metrics=metrics, payloads=pay)
    await coletar(col, [RX_27B, RTX_27B])
    texto = render(metrics)
    assert f'pool_gpu_vram_free_bytes{{backend="{RX_27B}"' not in texto
    assert f'pool_gpu_sample_age_seconds{{backend="{RX_27B}"' not in texto
    assert f'pool_gpu_vram_free_bytes{{backend="{RTX_27B}"' in texto


async def test_sem_ponte_configurada_nada_e_publicado():
    metrics = Metrics()
    assert series(render(metrics)) == []
    assert "pool_gpu_" not in render(metrics)


# ------------------------------------------------------------------ 2. cardinalidade
async def test_cardinalidade_por_backend():
    relogio = Relogio()
    metrics = Metrics(clock=relogio)
    col = coletor(relogio=relogio, metrics=metrics,
                  payloads=payloads_do_portao(relogio.agora))
    backends = [RX_27B, RTX_27B, BLOCK_35B]
    await coletar(col, backends)
    texto = render(metrics)
    linhas = series(texto)
    assert len(linhas) <= len(backends) * 8, linhas
    por_backend = {b: [ln for ln in linhas if f'backend="{b}"' in ln] for b in backends}
    for backend, do_backend in por_backend.items():
        assert len(do_backend) <= 8, (backend, do_backend)


# ------------------------------------------------------------------ 3. tipo Prometheus
async def test_help_type_e_valor_nao_finito_descartado():
    relogio = Relogio()
    metrics = Metrics(clock=relogio)
    metrics.set_gpu_sample("placa-boa", unit="u-1", at=relogio.agora, engine_on_gpu=True,
                           vram_used_gib=4.0, vram_total_gib=20.0, temp_c=70.0,
                           power_w=200.0)
    # lixo de leitura: NaN/Inf nunca chegam ao texto do expositor
    metrics.set_gpu_sample("placa-ruim", unit="u-2", at=relogio.agora, engine_on_gpu=True,
                           vram_used_gib=float("nan"), vram_total_gib=20.0,
                           temp_c=float("nan"), power_w=float("inf"))
    metrics.set_gpu_sample("placa-total-zero", unit="u-3", at=relogio.agora,
                           engine_on_gpu=False, vram_used_gib=0.0, vram_total_gib=0.0,
                           temp_c=71.5, power_w=0.0)
    texto = render(metrics)
    for familia in ("pool_gpu_vram_free_bytes", "pool_gpu_vram_total_bytes",
                    "pool_gpu_temp_celsius", "pool_gpu_power_watts",
                    "pool_gpu_engine_on_gpu", "pool_gpu_sample_age_seconds"):
        assert f"# TYPE {familia} gauge" in texto, familia
        assert f"# HELP {familia} " in texto, familia
    # a placa com NaN nao publica VRAM nem temperatura/potencia; so' a idade
    assert 'pool_gpu_vram_free_bytes{backend="placa-ruim"' not in texto
    assert 'pool_gpu_temp_celsius{backend="placa-ruim"' not in texto
    assert 'pool_gpu_power_watts{backend="placa-ruim"' not in texto
    assert 'pool_gpu_engine_on_gpu{backend="placa-ruim"}' in texto
    # 0 W e' valor LEGITIMO (placa ociosa): sai como 0.00
    assert 'pool_gpu_power_watts{backend="placa-total-zero",unit="u-3"} 0.00' in texto
    # total desconhecido (0) nao vira "0 bytes livres"
    assert 'pool_gpu_vram_free_bytes{backend="placa-total-zero"' not in texto
    assert 'pool_gpu_vram_total_bytes{backend="placa-total-zero"' not in texto
    baixo = texto.lower()
    assert " nan" not in baixo and " inf" not in baixo.replace(" info", "")


# ------------------------------------------------- 4. o scrap nao coleta (so' le o retrato)
async def test_render_nao_chama_a_ponte():
    relogio = Relogio()
    metrics = Metrics(clock=relogio)
    chamadas: list[str] = []
    col = coletor(relogio=relogio, metrics=metrics,
                  payloads=payloads_do_portao(relogio.agora), chamadas=chamadas)
    await coletar(col, [RX_27B, RTX_27B, BLOCK_35B])
    antes = len(chamadas)
    for _ in range(5):
        render(metrics)
    assert len(chamadas) == antes
    assert 'pool_gpu_vram_free_bytes{backend="rx-27b"' in render(metrics)


# -------------------------------------------------------------------- 5. kill switch
async def test_kill_switch_tira_a_familia_inteira():
    relogio = Relogio()
    metrics = Metrics(clock=relogio, gpu_gauges=False)
    col = coletor(relogio=relogio, metrics=metrics,
                  payloads=payloads_do_portao(relogio.agora))
    await coletar(col, [RX_27B, RTX_27B, BLOCK_35B])
    assert metrics.gpu_samples == {}
    assert series(render(metrics)) == []


def test_app_liga_o_switch_pela_config():
    """`settings.metrics_gpu_gauges` chega ao `Metrics` do App (default ON)."""
    from conftest import Fake, make_cfg
    from pool_proxy.app import App

    fake = Fake("a")
    fake.url = "http://127.0.0.1:1"
    ligado = App(make_cfg([{"name": "a", "url": fake.url, "engine_id": "e",
                            "engine_owner": "p"}]))
    assert ligado.metrics.gpu_gauges is True
    desligado = App(make_cfg([{"name": "a", "url": fake.url, "engine_id": "e",
                               "engine_owner": "p"}], metrics_gpu_gauges=False))
    assert desligado.metrics.gpu_gauges is False


# ------------------------------------------------------- 6. a regra nova do pp_alert.py
def _carrega_pp_alert():
    caminho = ROOT / "tools" / "pp_alert.py"
    spec = importlib.util.spec_from_file_location("pp_alert_t2875", caminho)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _metrics_texto(*, livre_gib: float, idade_s: float, backend: str = "rx-27b",
                   unit: str = "u-rx-27b", com_idade: bool = True) -> str:
    linhas = ["# TYPE pool_gpu_vram_free_bytes gauge",
              f'pool_gpu_vram_free_bytes{{backend="{backend}",unit="{unit}"}} '
              f'{livre_gib * GIB:.0f}']
    if com_idade:
        linhas += ["# TYPE pool_gpu_sample_age_seconds gauge",
                   f'pool_gpu_sample_age_seconds{{backend="{backend}",unit="{unit}"}} '
                   f'{idade_s:.3f}']
    # uma serie antiga qualquer: o `/metrics` continua sendo do pool
    linhas += ["# TYPE pool_setup_switches_15m gauge", "pool_setup_switches_15m 0"]
    return "\n".join(linhas) + "\n"


def test_pp_alert_dispara_com_vram_baixa_e_amostra_fresca():
    m = _carrega_pp_alert()
    texto = _metrics_texto(livre_gib=0.4, idade_s=5.0)
    baixas = m.gpu_vram_baixa(texto)
    assert [b["backend"] for b in baixas] == ["rx-27b"]
    veredito = m.avaliar(m.parse_metrics(texto), series=m.somar_series(texto),
                         gpu_low=baixas, agora=1_000.0)
    assert veredito["gpu_alert"] is True
    item = m.montar_item_gpu(veredito)
    assert item["schema"] == "fila-ingest/1"
    assert item["chave"] == m.GPU_CHAVE
    assert "rx-27b" in item["titulo"] or "rx-27b" in item["contexto"]
    assert "key=" not in item["contexto"] and "Bearer" not in item["contexto"]


def test_pp_alert_nao_dispara_com_amostra_vencida_nem_sem_idade():
    m = _carrega_pp_alert()
    # mesma VRAM baixa, mas a amostra tem 10 min: alerta fantasma proibido
    vencida = _metrics_texto(livre_gib=0.4, idade_s=600.0)
    assert m.gpu_vram_baixa(vencida) == []
    veredito = m.avaliar(m.parse_metrics(vencida), series=m.somar_series(vencida),
                         gpu_low=m.gpu_vram_baixa(vencida), agora=1_000.0)
    assert veredito["gpu_alert"] is False
    # sem a serie de idade (expositor antigo) tambem nao alerta: fail-closed
    sem_idade = _metrics_texto(livre_gib=0.4, idade_s=0.0, com_idade=False)
    assert m.gpu_vram_baixa(sem_idade) == []


def test_pp_alert_vram_ok_nao_dispara():
    m = _carrega_pp_alert()
    texto = _metrics_texto(livre_gib=8.0, idade_s=3.0)
    assert m.gpu_vram_baixa(texto) == []
    veredito = m.avaliar(m.parse_metrics(texto), series=m.somar_series(texto),
                         gpu_low=[], agora=1_000.0)
    assert veredito["gpu_alert"] is False


def test_pp_alert_limiar_default_nao_dispara_na_operacao_normal_da_rx():
    """~1 GiB livre e' o normal da RX com o 27B montado (payload real da ponte): sem alarme."""
    m = _carrega_pp_alert()
    assert m.GPU_VRAM_MIN_FREE_BYTES / 1024 ** 3 == pytest.approx(0.5)
    texto = _metrics_texto(livre_gib=1.08, idade_s=4.0)
    assert m.gpu_vram_baixa(texto) == []


def test_pp_alert_uma_linha_por_placa_nao_por_backend():
    """Dois backends na MESMA placa (troca de setup) viram UM item, com o pior caso."""
    m = _carrega_pp_alert()
    texto = (
        'pool_gpu_vram_free_bytes{backend="amd-block-27b",unit="u-hip-35b"} '
        f'{0.3 * GIB:.0f}\n'
        'pool_gpu_vram_free_bytes{backend="amd-block-35b",unit="u-hip-35b"} '
        f'{0.1 * GIB:.0f}\n'
        'pool_gpu_sample_age_seconds{backend="amd-block-27b",unit="u-hip-35b"} 2.0\n'
        'pool_gpu_sample_age_seconds{backend="amd-block-35b",unit="u-hip-35b"} 3.0\n'
    )
    baixas = m.gpu_vram_baixa(texto)
    assert len(baixas) == 1
    assert baixas[0]["unit"] == "u-hip-35b"
    assert baixas[0]["backend"] == "amd-block-35b"      # o menor livre da placa
    assert baixas[0]["free_bytes"] / GIB == pytest.approx(0.1)


def test_pp_alert_main_emite_o_item_da_regra_de_gpu(tmp_path):
    """Ponta a ponta do vigia: metrica em arquivo -> item no dropbox (sem rede)."""
    m = _carrega_pp_alert()
    metrica = tmp_path / "metrics.txt"
    metrica.write_text(_metrics_texto(livre_gib=0.2, idade_s=2.0), encoding="utf-8")
    dropbox = tmp_path / "dropbox"
    estado = tmp_path / "estado"
    rc = m.main(["--metrics-file", str(metrica), "--dropbox", str(dropbox),
                 "--estado", str(estado), "--cooldown", "0"])
    assert rc == 10
    itens = list(dropbox.glob("*.json"))
    assert len(itens) == 1
    assert m._slug(m.GPU_CHAVE) in itens[0].name


def test_pp_alert_json_inclui_a_regra(tmp_path, capsys):
    m = _carrega_pp_alert()
    metrica = tmp_path / "metrics.txt"
    metrica.write_text(_metrics_texto(livre_gib=0.2, idade_s=2.0), encoding="utf-8")
    rc = m.main(["--metrics-file", str(metrica), "--dry-run", "--json",
                 "--estado", str(tmp_path / "estado")])
    assert rc == 0                                   # dry-run: nada publicado
    saida = capsys.readouterr().out.strip().splitlines()[-1]
    import json as _json
    dados = _json.loads(saida)
    assert dados["schema"] == "pp-alert/1"
    assert "gpu" in dados["alerts"]
    assert dados["gpu_low"][0]["backend"] == "rx-27b"


def test_valor_nao_finito_nao_quebra_o_parse_do_alerta():
    """`NaN` no texto (pool antigo/estranho) nao vira "VRAM baixa" por comparacao."""
    m = _carrega_pp_alert()
    texto = ('pool_gpu_vram_free_bytes{backend="rx-27b",unit="u-rx-27b"} nan\n'
             'pool_gpu_sample_age_seconds{backend="rx-27b",unit="u-rx-27b"} 1.0\n')
    assert m.gpu_vram_baixa(texto) == []
    assert math.isnan(float("nan"))
