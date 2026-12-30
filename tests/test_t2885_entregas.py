"""t2885/F-714 — o registro de entregas de config (formato, coerencia e a promocao de uma entrega).

O contrato do arquivo do deploy saiu das constantes Python e virou dado por entrega em
`tests/fixtures/contract/entregas/<entrega>.json` (regras em `tests/entregas.py`). O valor
disso nao esta' no formato: esta' em (a) nenhuma folha declarada poder mentir sobre a config e
(b) promover uma entrega nova custar UM arquivo — os dois grupos de teste abaixo.

O que este modulo prova:

1. o registro carrega e passa nas regras do carregador (motivo/rollback obrigatorios, id ==
   nome do arquivo, base conhecida, sem folha declarada por duas entregas);
2. `added`/`removed`/`changed`/`dropped` apontam para a config REAL: folha acrescentada tem de
   existir no arquivo do deploy; folha que "muda contra a base X" tem de existir nessa base com
   o valor `antes` e no deploy com o valor `depois`; folha removida contra X tem de existir em
   X e NAO existir no deploy (declaracao morta nao protege nada);
3. uma entrega nova entra escrevendo UM JSON: o catalogo cresce com ele, sem tocar em
   `test_t2318_combined_config.py` nem `test_t2487_inkling_35.py`; e o mesmo JSON com uma folha
   ja' declarada por outra entrega e' recusado (a uniao nao pode mentir).
"""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import pytest
import yaml

import entregas
from entregas import (acrescentadas, arquivos, carregar, descartadas, EntregaInvalida,
                      mudancas, removidas)

ROOT = Path(__file__).resolve().parents[1]
DEPLOY = ROOT / "deploy"
COMBINED = DEPLOY / "config-t2318-combined.yaml"

#: Referencia de cada base declarada em `entregas.BASES`.
BASES = {
    "live-t2275": DEPLOY / "config-t2275-gpu-window.yaml",
    "live-CT-ID": (Path(__file__).resolve().parent
                   / "fixtures" / "config-t2318-combined-live-a62e797f.yaml"),
    "canario-g4b": DEPLOY / "config-canario-g4b-35b.yaml",
    "candidato-t2317": DEPLOY / "config-t2317-inkling.yaml",
}

#: Id de entrega: `tNNNN` (com sufixo de variante, ex. `t2852c`) ou o commit quando o assunto
#: nao cita tarefa (`commit-1df0e2e`), inclusive slug tematico (`commit-pd-auto`). Id inventado
#: (`outros`, `final2`) nao entra.
ID_ENTREGA = re.compile(r"^(?:t\d{4}[a-z]?|f\d{3,5}-(?:p\d+|[a-z])|commit-(?:[0-9a-f]{7}|[a-z0-9]+(?:-[a-z0-9]+)*))$")


def _flat(obj, path=()) -> dict[tuple[str, ...], object]:
    """YAML -> {(caminho...): valor}, com a MESMA regra dos testes de contrato."""
    out: dict[tuple[str, ...], object] = {}
    if isinstance(obj, dict):
        for key, val in obj.items():
            out.update(_flat(val, path + (str(key),)))
    elif isinstance(obj, list):
        for pos, item in enumerate(obj):
            key = None
            if isinstance(item, dict):
                for cand in ("name", "product", "backend", "model_name", "url", "unit"):
                    if isinstance(item.get(cand), str):
                        key = item[cand]
                        break
            out.update(_flat(item, path + (key or str(pos),)))
    else:
        out[path] = obj
    return out


def _load(path: Path) -> dict[tuple[str, ...], object]:
    return _flat(yaml.safe_load(path.read_text(encoding="utf-8")))


def _indice(config: dict[tuple[str, ...], object]) -> dict[str, tuple[str, ...]]:
    """``{caminho pontuado: chave}`` — o caminho pontuado NAO e' reversivel: ha chave com ponto
    dentro (a URL da ponte de saude, o alias `inkling-2-mini-doc`), entao `split(".")` mentiria
    justamente nas folhas que o contrato mais precisa cobrar."""
    return {".".join(k): k for k in config}


@pytest.fixture(scope="module")
def configs():
    """``{nome: (indice caminho pontuado -> chave, valores)}`` das quatro referencias."""
    out = {}
    for nome, caminho in {"deploy": COMBINED, **BASES}.items():
        valores = _load(caminho)
        out[nome] = (_indice(valores), valores)
    return out


# ------------------------------------------------------------------ 1. formato do registro
def test_o_registro_carrega_e_cada_entrega_diz_por_que_existe():
    dados = carregar()
    assert len(dados) >= 20, f"registro pequeno demais ({len(dados)} entregas): suspeito"
    for nome, entrega in dados.items():
        assert ID_ENTREGA.match(nome), (f"{nome}: id fora do padrao "
                                        "(tNNNN, fNNN-fatia ou commit-<sha7|slug>)")
        assert entrega["motivo"].strip() and entrega["rollback"].strip(), nome
        if not entrega.get("added"):
            # entrega sem folha nova so' se declara `changed`/`removed`/`dropped`
            assert (entrega.get("changed") or entrega.get("removed")
                    or entrega.get("dropped")), f"{nome}: arquivo vazio"
    # o mesmo registro que os dois testes de contrato leem
    assert sorted(dados) == sorted(arquivos())


def test_o_formato_recusa_entrega_sem_motivo_ou_com_id_trocado(tmp_path):
    """O carregador recusa o que a lista anonima aceitava: sem motivo, sem rollback, id errado."""
    original = json.loads((entregas.DIR / "t2480.json").read_text(encoding="utf-8"))
    (tmp_path / "t2480.json").write_text(json.dumps(dict(original, motivo="")), encoding="utf-8")
    with pytest.raises(EntregaInvalida, match="motivo"):
        carregar(tmp_path)

    (tmp_path / "t2480.json").write_text(json.dumps(dict(original, entrega="t9999")),
                                         encoding="utf-8")
    with pytest.raises(EntregaInvalida, match="nome do arquivo"):
        carregar(tmp_path)

    base_errada = dict(original, changed=[{"caminho": "settings.x", "antes": 1, "depois": 2,
                                           "bases": ["viva-que-nao-existe"]}])
    (tmp_path / "t2480.json").write_text(json.dumps(base_errada), encoding="utf-8")
    with pytest.raises(EntregaInvalida, match="base desconhecida"):
        carregar(tmp_path)


# ----------------------------------------------------- 2. nenhuma declaracao morta/mentirosa
def test_toda_folha_declarada_existe_no_arquivo_do_deploy(configs):
    indice, _valores = configs["deploy"]
    mortas = [f for f in acrescentadas() if f not in indice]
    assert not mortas, ("folha declarada que nao existe no deploy (declaracao morta)",
                        mortas[:10])
    cinzas = [f for f in descartadas() if f in indice]
    assert not cinzas, ("folha descartada que ESTA' no deploy (declaracao contraditoria)",
                        cinzas)


def test_removidas_e_mudadas_conferem_com_a_base_e_com_o_deploy(configs):
    indice_deploy, valores_deploy = configs["deploy"]
    problemas = []
    for item in (i for e in carregar().values() for i in e.get("removed", [])):
        for base in item["bases"]:
            indice = configs[base][0]
            if item["caminho"] not in indice:
                problemas.append(f"removed {item['caminho']}: nao existe em {base}")
            if item["caminho"] in indice_deploy:
                problemas.append(f"removed {item['caminho']}: ESTA' no deploy")
    for item in (i for e in carregar().values() for i in e.get("changed", [])):
        for base in item["bases"]:
            indice, valores = configs[base]
            chave = indice.get(item["caminho"])
            if chave is None:
                problemas.append(f"changed {item['caminho']}: nao existe em {base}")
            elif valores[chave] != item["antes"]:
                problemas.append(f"changed {item['caminho']}: em {base} vale "
                                 f"{valores[chave]!r}, nao {item['antes']!r}")
        chave = indice_deploy.get(item["caminho"])
        if chave is None:
            problemas.append(f"changed {item['caminho']}: sumiu do deploy")
        elif valores_deploy[chave] != item["depois"]:
            problemas.append(f"changed {item['caminho']}: no deploy vale "
                             f"{valores_deploy[chave]!r}, nao {item['depois']!r}")
    assert not problemas, "declaracao incoerente com as configs:\n  " + "\n  ".join(problemas[:20])


def test_as_contagens_do_catalogo_nao_mudaram_na_migracao():
    """Prova da migracao (t2885): mesmos conjuntos de antes das listas `ADDED_*`/`CHANGED_*`.

    O primeiro numero e' o TAMANHO do catalogo e cresce a cada entrega aditiva: 474 era o
    conjunto no dia da migracao; a t2896 acrescentou 25 folhas (o par denso->denso do Qwen4:
    seis `handoff_*` no `backend-d` e o backend `backend-cd`), entao 499; a t2916
    acrescentou 7 (descritor exigido e `spec-type` nas duas pontas, `backend-cd` no atuador/
    ponte/log, `low_session_save_from` e o `prefer[2]` do produto), entao 506; a t2942
    (ativada pela t2946/F-807) acrescentou 43 (a folha `scheduler.policy` e o bloco
    `units.traffic` em `mode: shadow`: matriz de 10 perfis, janela e histerese), entao 549; a
    O historico t2942 documentava 549; as 6 folhas da cadeia F-792 elevam a base para 555.
    t2991/F-870t acrescenta 4 (flag `scheduler.modular: shadow` + `units.modular` com
    exclusao do preset de medicao e identidade gguf 35B), total 559; t2992/F-106t acrescenta
    83 (bloco `settings.media` de VOZ: backends, produtos, aliases e ladder que repassa o
    model), total 642; t3003/F-106 E2 acrescenta 63 folhas de ComfyUI/setup, total 705;
    a mesma t3003 acrescenta 2 (`declared_only` do preset comfyui-3090 e `exclude_named.1`
    = S-COMFY-3090 com modular ACTIVE), total 707; F-936 P1 e A acrescentam uma
    folha cada (flag e base declarada), total 709; F-937 (commit-b35ff80) acrescenta 1
    (`scheduler.qwen4_pressure_balance`), total 710; P-024 acrescenta 2
    (`settings.units.scheduler.migration_econ.mode` e `.pairs.0`), total 720.
    F-1146 (STT de 20/12) muda 2 folhas contra a viva do control-host (`companion` e `setups.0` da
    perna 3090), entao as mudadas `live-CT-ID` vao de 15 a 17.
    P-025 (25/12) acrescenta `backends.backend-d.kv_unified_ctx`, total 721.
    O PD automatico (commit-pd-auto) acrescenta as 7 folhas de `settings.pd`, total 728.
    commit-strata-3090 (Strata na 3090) troca 4 `handoff_preset.*` por 4 chaves de engine
    (`engine_kind`, `strata_dialect`, `slotops_strata_compat`, `health_loaded_field`),
    mantendo o catalogo em 728 folhas; as 4 descartadas sobem o descarte a 10.
    Os outros cinco numeros (removidas/descartadas/mudadas) ficam congelados.
    """
    assert (len(acrescentadas()), len(removidas(base="live-t2275")),
            len(removidas(base="live-CT-ID")), len(descartadas()),
            len(mudancas(base="live-t2275")), len(mudancas(base="live-CT-ID"))) \
        == (728, 8, 6, 10, 4, 17)  # +4 novas e -4 handoff_preset descartadas (Strata 3090)


# --------------------------------------------------- 3. promover entrega = escrever UM arquivo
def test_entrega_nova_entra_com_um_arquivo_so(tmp_path):
    """O ponto da t2885: nenhum teste precisa ser editado para uma entrega nova existir."""
    for caminho in entregas.DIR.glob("*.json"):
        shutil.copy2(caminho, tmp_path / caminho.name)
    antes = acrescentadas(diretorio=tmp_path)
    nova = {
        "schema": entregas.SCHEMA,
        "entrega": "t2899",
        "base": "deploy/config-t2318-combined.yaml",
        "motivo": "entrega de teste: uma folha aditiva, sem tocar em nada existente",
        "rollback": "remover a folha acrescentada (o default do schema volta a valer)",
        "added": ["settings.units.scheduler.gpu_window_unknown_retry_s"],
        "changed": [{"caminho": "settings.units.scheduler.gpu_window_restore_s", "antes": 30,
                     "depois": 45, "bases": ["live-t2275"]}],
    }
    (tmp_path / "t2899.json").write_text(json.dumps(nova), encoding="utf-8")
    depois = acrescentadas(diretorio=tmp_path)
    assert depois == sorted(set(antes) | {"settings.units.scheduler.gpu_window_unknown_retry_s"})
    assert mudancas("t2899", diretorio=tmp_path) == [
        ("settings.units.scheduler.gpu_window_restore_s", 30, 45)]


def test_a_mesma_folha_em_duas_entregas_e_recusada(tmp_path):
    """A uniao mentiria sobre a base: duas entregas declarando a mesma folha nao entram."""
    for caminho in entregas.DIR.glob("*.json"):
        shutil.copy2(caminho, tmp_path / caminho.name)
    copia = json.loads((entregas.DIR / "t2480.json").read_text(encoding="utf-8"))
    copia["entrega"] = "t2898"
    (tmp_path / "t2898.json").write_text(json.dumps(copia), encoding="utf-8")
    with pytest.raises(EntregaInvalida, match="declarada em `added`"):
        carregar(tmp_path)
