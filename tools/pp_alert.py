#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""pp_alert.py — alertas operacionais do pool no canal do dono (fila/dropbox).

Nasceu com o F-241/t2514 (flapping de setup). Hoje avalia SETE regras, cada uma com a
sua chave de cooldown e o seu item:

1. **flapping de setup** (F-241/t2514) — `pool_setup_switches_15m > 2`. A metrica e o WARNING
   existem desde a t2487, mas o incidente de 29/11 (4 trocas em 9 min, 74-118 s cada) so'
   apareceu porque alguem abriu o `journalctl`.
2. **falhas de despacho** (F-419/t2523) — `sum(pool_scheduler_dispatch_failures_total) > 2`
   em 10 min. A t2520 #1 converteu a falha de contencao (save/restore do despejo, migracao
   v4, transporte) em 503 no lugar do 500 de 3,5 min; o cliente passou a ver "indisponivel",
   mas nada avisava que o pool estava QUEBRANDO no meio do despacho. O contador tem os
   rotulos `backend` e `type` (tipo da excecao): o item diz onde e como.
3. **guard do cofre** (F-423/t2523) — `pool_scheduler_vault_guard_active == 0`. O F-422
   (t2522) mostrou o guard degradando em silencio no host (arquivo de dono fora dos
   `ReadWritePaths`): o `/stats` tinha o motivo, mas ninguem abria o painel. A serie ausente
   NAO alerta (pool sem cofre configurado nao tem o que proteger). Desde o F-427/t2529 o
   expositor publica tambem `pool_scheduler_vault_guard_dir_active{dir}` e o item diz QUAL
   diretorio ficou sem trava.
4. **KV perdido na ultima hora** (F-415/t2519#8) — `increase(pool_kv_lost_total{reason}
   [1h]) > 0` nos motivos `save_recusado`, `host_cap` e `park_failed`. Era a mesma perda
   contada em tres series diferentes (`scheduler_vault_saves{result="refused",reason=
   "engine"}`, `scheduler_virtual_refusals{reason="host_cap"}` e `...{reason="park_failed"}`),
   cada painel/alerta fazendo a propria soma. O `pool_kv_lost_total{reason}` fecha numa serie
   so' e o item diz quantos eventos de cada motivo houve na hora. Serie ausente (= pool
   anterior ao t2623) NAO alerta.
5. **shadow vivo e cego** (F-516b/t2638) — `pool_shadow_configured{shadow} == 1` **e**
   `pool_shadow_quiet_s{shadow} >= 24 h`, para `kv_value`, `placement` e `load_switch`: o
   experimento esta' ligado na config e nao avalia ha' um dia (o caminho de codigo morreu ou
   nao e' chamado). Foi o achado da t2637: 48 h de `kv_value_shadow: true` com ZERO
   avaliacoes e nenhum aviso. Serie ausente (pool anterior ao t2638) NAO alerta.

6. **voltas de codec por sessao no frio** (t2741/t2738 #1) —
   `pool_scheduler_vault_codec_laps_max > 2`. O `tq3` recomprime as linhas q8_0 e o erro NAO e'
   ponto fixo: a 4a volta ja' muda a continuacao gulosa em 128 tokens (t2738 §3.2/§5). O item
   diz o pior caso, quantas geracoes passaram do limite e o rollback de uma linha
   (`codec: none`). Serie ausente = tier frio desligado (nao alerta); com o cofre ligado e
   `codec: none` o numero fica em 0 (o corte de checkpoints e' copia de bytes, nao codec).

7. **VRAM de placa baixa** (L5/t2875, o estudo t2866/F-727) —
   `pool_gpu_vram_free_bytes < --min-gpu-vram-gib` **com** `pool_gpu_sample_age_seconds`
   fresco (`<= --gpu-max-age-s`). Ate' a t2875 placa nao existia no `/metrics`: VRAM baixa,
   temperatura e engine ausente eram invisiveis para este vigia (que le **so'** `/metrics`).
   Amostra VENCIDA nao alerta (o expositor tambem para de publicar os numeros dela): um
   gauge obsoleto virando alarme fantasma e' o risco declarado da alavanca.

E, desde o F-428/t2529, ele **se auto-monitora**: `rc 3` (nao leu a metrica) e `rc 4` (nao
publicou) eram invisiveis no timer (oneshot + `SuccessExitStatus=0 10` + timer "waiting").
Cada execucao grava `<estado>/pp-alert.prom` (textfile para o expositor) com
`pp_alert_last_ok`, `pp_alert_last_run`, `pp_alert_last_rc`, `pp_alert_runs_total{result}` e
`pp_alert_items_total{rule}` — e a regra externa `time() - pp_alert_last_ok > 900` e' o que
enxerga um vigia morto/cego. Alem disso, o rc 3/4 emite um item proprio
(`pool:alert:pp_alert`) no dropbox quando o caminho de escrita ainda funciona.

Le o `/metrics` do pool (ou um arquivo, para teste/dry-run), avalia as regras e escreve um
item `fila-ingest/1` por regra disparada no dropbox, com cooldown por chave para um defeito
longo nao virar 30 itens/hora.

    python tools/pp_alert.py                       # le http://127.0.0.1:8100/metrics
    python tools/pp_alert.py --metrics-file m.txt  # le do arquivo (sem HTTP)
    python tools/pp_alert.py --dry-run             # imprime o que faria; nao grava
    python tools/pp_alert.py --json                # 1 linha, schema pp-alert/1

Rc: 0 avaliado (com ou sem alerta) · 10 alerta emitido · 2 uso · 3 nao conseguiu ler a
metrica · 4 nao conseguiu publicar (dropbox) — o item nao se perde em silencio, e o proprio
rc 3/4 fica visivel no `pp-alert.prom` e (best-effort) num item `pool:alert:pp_alert`.

A janela de 10 min das falhas de despacho e' medida pelo proprio script: o `_total` e' um
contador monotonico e o timer roda a cada 2 min, entao o historico de amostras
(`<estado>/dispatch-failures.json`, 10 min) da' o delta real da janela — um `> 2` entre
duas leituras esconderia a conta gotas (1 falha a cada 2 min tambem passa do limite). O KV
perdido usa a MESMA mecanica com janela de 1 h (`<estado>/kv-lost.json`, uma coluna por
motivo) e cooldown igual a janela: o alerta horario nao repete o mesmo quadro quatro vezes.

O que NAO faz: nao troca setup, nao reinicia, nao toca em engine/config. E' leitura + um
arquivo no dropbox de alertas (o mesmo caminho que os outros alertas ja' usam).

Sem segredo no texto: o item leva so' numeros, nomes de metrica/label e o veredito da regra
(nada de `key=`, `Bearer`, prompt ou conteudo de requisicao). O `POOL_CLIENT_KEY` sai de env
e nunca e' escrito.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

#: Regra operacional (a MESMA do `SETUP_FLAP_*` do `pool_proxy/obs/metrics.py`): mais de 2
#: trocas concluidas em 15 min = o parque esta' pagando troca cara repetida.
FLAP_MAX = 2
FLAP_WINDOW_S = 900.0
CHAVE = "pool:flap:setup_switches_15m"
COOLDOWN_S = 900.0

#: F-419/t2523: falha de despacho. O contador e' monotonico (`_total`); a janela de 10 min
#: vem do historico de amostras que este script guarda (o timer roda a cada 2 min).
DISPATCH_METRIC = "pool_scheduler_dispatch_failures_total"
DISPATCH_MAX = 2
DISPATCH_WINDOW_S = 600.0
DISPATCH_CHAVE = "pool:dispatch:dispatch_failures_10m"
DISPATCH_HISTORICO = "dispatch-failures.json"

#: F-423/t2523: gauge do guard do cofre (F-238/F-422). `== 0` = algum diretorio do cofre
#: ficou sem trava; serie AUSENTE = pool sem cofre configurado (nao alerta).
GUARD_METRIC = "pool_scheduler_vault_guard_active"
GUARD_CHAVE = "pool:guard:vault_guard_active"

#: F-427/t2529: o MESMO estado por diretorio. O item do guard passa a dizer QUAL diretorio
#: degradou (o agregado so' diz que algum degradou).
GUARD_DIR_METRIC = "pool_scheduler_vault_guard_dir_active"

#: F-415/t2519#8: KV PERDIDO na ultima HORA, pela serie unica `pool_kv_lost_total{reason}`
#: (o `kv_lost_total{reason}` da fila). O contador e' monotonico e o timer roda a cada 2 min:
#: a janela de 1 h vem do historico de amostras que este script guarda (como as falhas de
#: despacho, so' que com a janela de 1 h). O gatilho le os TRES motivos do item — os outros
#: (`no_victim`, `no_space`, ...) ficam na serie para diagnostico, nao para acordar o dono.
#:
#: Limite 0 = "qualquer KV perdido nesses tres motivos na hora avisa". Nao e' 2 como o
#: flapping/despacho: `save_recusado`, `host_cap` e `park_failed` NAO sao ruido de operacao
#: normal — cada um significa prefill pago de novo (t2616/C12 mede os segundos).
KV_LOST_METRIC = "pool_kv_lost_total"
KV_LOST_REASONS = ("save_recusado", "host_cap", "park_failed")
KV_LOST_MAX = 0.0
KV_LOST_WINDOW_S = 3600.0
KV_LOST_CHAVE = "pool:kv:kv_lost_1h"
KV_LOST_HISTORICO = "kv-lost.json"

#: t2638/F-516b: SHADOW VIVO E CEGO. As tres gauges `pool_shadow_*` dizem, por shadow
#: (`kv_value` do t2591, `placement` do t2616/C14 e `load_switch` do t2578), se a flag esta'
#: ligada na config (`configured`), quantas avaliacoes ele registrou (`evaluations`) e ha'
#: quanto tempo NAO avalia (`quiet_s` — relogio, refeito a cada leitura do `/metrics`).
#:
#: Por que esta regra existe: a t2637 mediu **48 h** com `kv_value_shadow: true` e zero
#: avaliacoes — o `/stats` dizia `enabled: false` (que significava "o objeto nunca foi
#: construido") e ninguem foi avisado; so' uma sessao de revisao, abrindo `/stats` + sqlite
#: do cofre + journal, descobriu. `configured == 1` e `quiet_s >= 24 h` fecha a classe
#: "experimento ligado medindo nada" para os tres shadows de uma vez.
#:
#: Serie AUSENTE (pool anterior a t2638) NAO alerta: nada a observar. A janela e' 24 h, entao
#: o cooldown minimo e' a propria janela (um dia, nao um item a cada 2 min).
SHADOW_PREFIX = "pool_shadow_"
SHADOW_QUIET_S = 86400.0
SHADOW_CHAVE = "pool:shadow:shadow_blind_24h"

#: t2654 (sugestao 1 da t2648): EMBEDDER INDISPONIVEL. O pool passou a servir
#: `POST /v1/embeddings` com o BGE-M3 carregado sob demanda (`settings.embed.on_demand`) e
#: publica `pool_embed_up`: `1` = o produto aceitaria um pedido agora (quente ou em repouso,
#: sobe no primeiro pedido); `0` = NAO aceitaria (janela `gpu-run` aberta, setup errado,
#: unit parada por falha, portao da placa fechado). Sem embedder no ar o OpenViking nao
#: indexa NADA — o servidor antigo do OpenViking ficou meses apontando para um embedder
#: morto sem que ninguem visse (t2648 §4.1). Serie AUSENTE = pool sem o produto
#: configurado (nao alerta).
#:
#: O cooldown e' de 30 min: `pool_embed_up == 0` tambem aparece em toda janela `gpu-run`
#: (comportamento correto e esperado), entao um item por janela e' o que se quer — nao um
#: a cada 2 min. `--embed-min-down` (default 2) exige N leituras seguidas em `0` antes de
#: avisar: uma janela de 4 s nao acorda o dono, um embedder fora do ar por 4 min sim.
EMBED_METRIC = "pool_embed_up"
EMBED_CHAVE = "pool:embed:embed_unavailable"
EMBED_DOWN_HISTORICO = "embed-down.json"
EMBED_MIN_DOWN = 2
EMBED_COOLDOWN_S = 1800.0

#: t2741/t2738 #1: **voltas de codec por sessao** no tier frio. O `tq3` recomprime as
#: linhas q8_0 e o erro NAO e' ponto fixo: a 4a volta ja' muda a continuacao gulosa em 128
#: tokens (t2738 §3.2/§5), e ate' hoje nada contava as voltas — a divergencia seria
#: silenciosa. O plugin publica dois gauges: o pior caso do ledger
#: (`pool_scheduler_vault_codec_laps_max`) e quantas geracoes passaram de 2
#: (`..._over_2`). Serie AUSENTE = tier frio desligado (nao alerta); com o cofre ligado e
#: `codec: none` as duas ficam em 0 (corte de checkpoints e' copia de bytes, nao codec).
CODEC_LAPS_METRIC = "pool_scheduler_vault_codec_laps_max"
CODEC_LAPS_OVER2_METRIC = "pool_scheduler_vault_codec_laps_over_2"
CODEC_LAPS_CHAVE = "pool:vault:cold_codec_laps"
CODEC_LAPS_MAX = 2
#: 1 h: a volta so' cresce quando a sessao e' demovida e volta — um item por hora diz
#: "esta sessao longa ja' pagou 3+ voltas", sem repetir o mesmo quadro a cada 2 min.
CODEC_LAPS_COOLDOWN_S = 3600.0

#: L5/t2875: VRAM de placa. Os dois gauges nascem juntos no expositor
#: (`pool_proxy/obs/metrics.py`), entao a leitura de um sem a idade do outro = expositor de
#: outra geracao: fail-closed, nao alerta.
#: `0` e' valor legitimo de potencia e de VRAM livre: a idade e' o que separa "placa cheia"
#: de "amostra velha" (o expositor omite os numeros quando a amostra vence).
GPU_VRAM_FREE_METRIC = "pool_gpu_vram_free_bytes"
GPU_AGE_METRIC = "pool_gpu_sample_age_seconds"
#: Limiar default = 0,5 GiB. NAO subir para 1 GiB: a RX com o 27B montado opera em ~1 GiB
#: livre (payload real da ponte: 18,9 de 19,98 GiB usados), entao um limiar de 1 GiB
#: dispararia em operacao normal. O numero e' ajustavel por `--min-gpu-vram-gib`.
GPU_VRAM_MIN_FREE_BYTES = 0.5 * 1024 ** 3
GPU_SAMPLE_MAX_AGE_S = 60.0                      # acima disso a amostra nao serve para alertar
GPU_CHAVE = "pool:gpu:vram_free"

#: F-428/t2529: o `pp_alert.py` se auto-monitora. Sem isso, rc 3 (nao leu a metrica) e rc 4
#: (nao publicou) sao INVISIVEIS: o timer fica "active (waiting)" e o canal do dono nao
#: recebe nada — um alerta cego nao avisa que esta' cego.
#:   * `<estado>/pp-alert.prom` — textfile para o expositor (node_exporter textfile
#:     collector): `pp_alert_last_ok` (epoch da ultima avaliacao OK), `pp_alert_last_run`,
#:     `pp_alert_last_rc`, `pp_alert_runs_total{result}` e `pp_alert_items_total{rule}`;
#:   * a regra externa que enxerga o cego: `time() - pp_alert_last_ok > 900` (o timer roda
#:     a cada 2 min; 15 min sem OK = o alerta morreu) — documentada em docs/operations.md;
#:   * rc 3/4 TAMBEM emitem um item proprio (`pool:alert:pp_alert`) no dropbox quando o
#:     caminho de escrita funciona (best-effort, sem recursao: a falha de publicacao nao
#:     tenta publicar de novo).
SELF_PROM = "pp-alert.prom"
SELF_ESTADO = "pp-alert-self.json"
SELF_CHAVE = "pool:alert:pp_alert"
SELF_REGRAS = ("flap", "dispatch", "guard", "kv_lost", "shadow",
               "embed", "codec_laps", "gpu", "self")

#: Dropbox do canal (o `alerta_fila.sh` usa `/var/lib/alertas-fila/dropbox`; o
#: `restart-loop-alert.sh` usa `/var/lib/restart-loop-alert/dropbox` — os dois sao colhidos
#: pelo mesmo `fila ingest`, e o pool usa o do alerta compartilhado).
DROPBOX = "/var/lib/alertas-fila/dropbox"
ESTADO = "/var/lib/alertas-fila"


# --------------------------------------------------------------------- leitura
def parse_samples(texto: str) -> list[tuple[str, dict[str, str], float]]:
    """Amostras do expositor Prometheus: `[(nome, {rotulo: valor}, valor)]` (ordem do arquivo).

    `parse_metrics` (compat) devolve a ULTIMA amostra por nome — bom para gauge. Contador com
    rotulos (`{backend,type}`) precisa da SOMA: e' o que `somar_series` faz.
    """
    out: list[tuple[str, dict[str, str], float]] = []
    for linha in texto.splitlines():
        linha = linha.strip()
        if not linha or linha.startswith("#"):
            continue
        try:
            nome_com_rotulos, valor = linha.rsplit(" ", 1)
            valor_f = float(valor)
        except ValueError:
            continue
        nome, _, rotulos_txt = nome_com_rotulos.partition("{")
        rotulos: dict[str, str] = {}
        if rotulos_txt:
            for item in rotulos_txt.rstrip("}").split(","):
                chave, _, val = item.partition("=")
                rotulos[chave.strip()] = val.strip().strip('"')
        out.append((nome.strip(), rotulos, valor_f))
    return out


def parse_metrics(texto: str) -> dict[str, float]:
    """Samples do expositor Prometheus -> {nome: valor} (ignora comentarios/rotulos).

    Contador com varios rotulos fica com o ULTIMO valor (nao a soma): use `somar_series`
    para somar. Gauge/`_15m` (uma amostra so') e' o caso deste helper.
    """
    out: dict[str, float] = {}
    for nome, _rotulos, valor in parse_samples(texto):
        out[nome] = valor
    return out


def somar_series(texto: str) -> dict[str, float]:
    """`{nome: soma de todas as amostras}` — contadores com rotulos (`{backend,type}`)."""
    out: dict[str, float] = {}
    for nome, _rotulos, valor in parse_samples(texto):
        out[nome] = out.get(nome, 0.0) + valor
    return out


def series_por_rotulo(texto: str, nome_serie: str, rotulo: str) -> dict[str, float]:
    """`{valor do rotulo: soma das amostras}` de UMA serie (F-415: `pool_kv_lost_total`).

    Contador com rotulos precisa da soma por rotulo: `parse_metrics` guardaria so' a ultima
    linha (um motivo) e `somar_series` juntaria todos os motivos num numero que nao diz
    qual perdeu o KV. Serie ausente = `{}` (pool anterior a t2623).
    """
    out: dict[str, float] = {}
    for nome, rotulos, valor in parse_samples(texto):
        if nome != nome_serie:
            continue
        chave = rotulos.get(rotulo) or ""
        if not chave:
            continue
        out[chave] = out.get(chave, 0.0) + valor
    return out


def fetch_metrics(url: str, key: str = "", timeout_s: float = 5.0) -> str:
    """GET no `/metrics` do pool; headers com a chave quando ela existe (nunca no log)."""
    req = urllib.request.Request(url, headers={"Accept": "text/plain"})
    if key:
        req.add_header("Authorization", f"Bearer {key}")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:   # noqa: S310 - host local
        return resp.read().decode("utf-8", "replace")


# --------------------------------------- F-427/t2529: diretorios degradados
# --------------------------------------- F-516b/t2638: saude dos shadows
def shadow_health_series(texto: str) -> dict[str, dict]:
    """`{shadow: {configured, quiet_s, evaluations}}` das gauges `pool_shadow_*` (t2638).

    Uma leitura so' das tres series por shadow. Shadow sem nenhuma das tres amostras nao
    aparece (`{}` = pool anterior a t2638, ou scheduler ainda nao subiu) — o alerta nao
    dispara por ausencia, so' por dado.
    """
    out: dict[str, dict] = {}
    for nome, rotulos, valor in parse_samples(texto):
        if not nome.startswith(SHADOW_PREFIX):
            continue
        shadow = rotulos.get("shadow") or ""
        if not shadow:
            continue
        estado = out.setdefault(shadow, {"configured": False, "quiet_s": None,
                                         "evaluations": 0})
        if nome == "pool_shadow_configured":
            estado["configured"] = valor != 0
        elif nome == "pool_shadow_quiet_s":
            estado["quiet_s"] = float(valor)
        elif nome == "pool_shadow_evaluations_total":
            estado["evaluations"] = int(valor)
    return out


def shadows_cegos(saude: dict[str, dict] | None, *, limite_s: float = SHADOW_QUIET_S
                  ) -> list[dict]:
    """Shadows LIGADOS que nao avaliam ha' `limite_s` (`[]` = nenhum, ou sem a serie)."""
    out: list[dict] = []
    for shadow, estado in sorted((saude or {}).items()):
        if not estado.get("configured"):
            continue                       # flag desligada: nada a cobrar
        quiet = estado.get("quiet_s")
        if quiet is None or float(quiet) < float(limite_s):
            continue
        out.append({"shadow": str(shadow), "quiet_s": float(quiet),
                    "evaluations": int(estado.get("evaluations") or 0)})
    return out


def guard_dirs_degradados(texto: str) -> list[str]:
    """Diretorios do cofre com `pool_scheduler_vault_guard_dir_active == 0`.

    Ordem estavel e sem duplicata: e' o que o item do guard mostra ao operador.
    `[]` quando a serie nao existe (pool antigo / sem cofre): o item cai no texto antigo.
    """
    vistos: list[str] = []
    for nome, rotulos, valor in parse_samples(texto):
        if nome != GUARD_DIR_METRIC or valor != 0:
            continue
        diretorio = rotulos.get("dir") or ""
        if diretorio and diretorio not in vistos:
            vistos.append(diretorio)
    return vistos


# ------------------------------ t2654: embedder disponivel (pool_embed_up)
def embed_down_samples(texto: str) -> list[float] | None:
    """Valores de `pool_embed_up` (1 por leitura); `None` = serie ausente (produto off)."""
    vistos = [valor for nome, _rotulos, valor in parse_samples(texto)
              if nome == EMBED_METRIC]
    return vistos or None


def embed_historico_path(estado: str | Path = ESTADO) -> Path:
    return Path(estado) / EMBED_DOWN_HISTORICO


def ler_embed_historico(estado: str | Path = ESTADO) -> list[list[float]]:
    """Amostras `[[ts, up], ...]` (vazio quando nao existe/ilegivel)."""
    try:
        dados = json.loads(embed_historico_path(estado).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    amostras: list[list[float]] = []
    for par in dados.get("samples") or ():
        try:
            ts, up = float(par[0]), float(par[1])
        except (TypeError, ValueError, IndexError):
            continue
        amostras.append([ts, up])
    return sorted(amostras, key=lambda p: p[0])


def gravar_embed_historico(amostras: list[list[float]], estado: str | Path = ESTADO, *,
                           agora: float, janela_s: float = 3600.0) -> None:
    """Grava as ultimas amostras (atomico; poda o que saiu da janela)."""
    corte = agora - janela_s
    manter = [[float(ts), float(up)] for ts, up in amostras if ts >= corte][-120:]
    destino = embed_historico_path(estado)
    try:
        destino.parent.mkdir(parents=True, exist_ok=True)
        tmp = destino.with_suffix(destino.suffix + f".tmp.{os.getpid()}")
        tmp.write_text(json.dumps({"schema": "pp-alert-embed/1",
                                   "samples": manter}) + "\n",
                       encoding="utf-8")
        os.replace(tmp, destino)
    except OSError:
        pass


def embed_leituras_abaixo(historico: list[list[float]], *, minimo: int = EMBED_MIN_DOWN
                          ) -> int | None:
    """Quantas leituras SEGUIDAS (as mais recentes) vieram com `up == 0`.

    `None` quando nao ha' historico (1a execucao: a linha de base nao e' um alerta). A
    histerese e' o que impede uma janela `gpu-run` de 4 s de acordar o dono: com o timer de
    2 min, `2` leituras seguidas = ~2-4 min de embedder fora do ar.
    """
    if not historico:
        return None
    seguidas = 0
    for _ts, up in reversed(historico):
        if float(up) != 0:
            break
        seguidas += 1
    return seguidas


def gpu_vram_baixa(texto: str, *, min_free_bytes: float = GPU_VRAM_MIN_FREE_BYTES,
                   max_age_s: float = GPU_SAMPLE_MAX_AGE_S) -> list[dict]:
    """Placas com VRAM livre abaixo do limiar E amostra FRESCA (L5/t2875).

    Regra: o gauge de VRAM livre so' vale com a idade da mesma placa ao lado. Amostra mais
    velha que `max_age_s` (ou sem a serie de idade) NAO alerta — o expositor ja' omite os
    numeros de uma amostra vencida, e um numero velho virando alarme e' o risco declarado
    da alavanca. Ordem estavel por backend. `[]` quando nao ha' serie (pool antigo).
    """
    livres: dict[str, dict] = {}
    idades: dict[str, float] = {}
    for nome, rotulos, valor in parse_samples(texto):
        backend = rotulos.get("backend") or ""
        if not backend or not math.isfinite(valor):
            continue
        if nome == GPU_VRAM_FREE_METRIC:
            livres[backend] = {"backend": backend, "unit": rotulos.get("unit") or "",
                               "free_bytes": valor}
        elif nome == GPU_AGE_METRIC:
            idades[backend] = valor
    # Uma linha por PLACA, nao por backend: durante uma troca de setup a mesma placa aparece
    # sob dois backends (`amd-block-27b`/`amd-block-35b` -> `u-hip-35b`); a identidade estavel
    # do expositor e' o `unit`. Fica o MENOR livre da placa (o pior caso, nao a media).
    por_unidade: dict[str, dict] = {}
    for backend in sorted(livres):
        idade = idades.get(backend)
        if idade is None or idade > max_age_s:
            continue
        dado = livres[backend]
        if dado["free_bytes"] >= min_free_bytes:
            continue
        chave = dado["unit"] or backend
        atual = por_unidade.get(chave)
        if atual is None or dado["free_bytes"] < atual["free_bytes"]:
            por_unidade[chave] = {**dado, "age_s": idade}
    return [por_unidade[chave] for chave in sorted(por_unidade)]

# ------------------------------- F-428/t2529: estado do proprio pp_alert (auto-monitoracao)
def _self_paths(estado: str | Path, prom: str | Path | None = None) -> tuple[Path, Path]:
    base = Path(estado)
    return base / SELF_ESTADO, (Path(prom) if prom else base / SELF_PROM)


def ler_self(estado: str | Path = ESTADO) -> dict:
    """Estado persistido entre execucoes (`{}` normalizado quando nao existe/ilegivel)."""
    vazio = {"schema": "pp-alert-self/1", "last_ok": None, "last_run": None,
             "last_rc": None, "runs": {}, "items": {}}
    try:
        dados = json.loads(_self_paths(estado)[0].read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return vazio
    if not isinstance(dados, dict):
        return vazio
    for chave in ("runs", "items"):
        limpo: dict[str, int] = {}
        for nome, valor in (dados.get(chave) or {}).items():
            try:
                limpo[str(nome)] = max(0, int(valor))
            except (TypeError, ValueError):
                continue
        dados[chave] = limpo
    for chave in ("last_ok", "last_run"):
        try:
            dados[chave] = None if dados.get(chave) is None else float(dados[chave])
        except (TypeError, ValueError):
            dados[chave] = None
    return dados


def render_self(estado: dict) -> str:
    """Texto Prometheus do proprio pp_alert (sem nome de host, sem segredo)."""
    linhas: list[str] = []
    last_ok = estado.get("last_ok")
    linhas += ["# HELP pp_alert_last_ok Epoch da ultima execucao do pp_alert que AVALIOU o "
               "/metrics do pool com sucesso (F-428).",
               "# TYPE pp_alert_last_ok gauge"]
    if last_ok is not None:
        linhas.append(f"pp_alert_last_ok {float(last_ok):.0f}")
    if estado.get("last_run") is not None:
        linhas += ["# TYPE pp_alert_last_run gauge",
                   f"pp_alert_last_run {float(estado['last_run']):.0f}"]
    if estado.get("last_rc") is not None:
        linhas += ["# HELP pp_alert_last_rc Rc da ultima execucao (0/10 ok, 3 cego, 4 sem "
                   "publicar).",
                   "# TYPE pp_alert_last_rc gauge",
                   f"pp_alert_last_rc {int(estado['last_rc'])}"]
    linhas += ["# HELP pp_alert_runs_total Execucoes do pp_alert por resultado "
               "(ok|read_error|no_metrics|publish_error).",
               "# TYPE pp_alert_runs_total counter"]
    for resultado, valor in sorted((estado.get("runs") or {}).items()):
        linhas.append(f'pp_alert_runs_total{{result="{resultado}"}} {int(valor)}')
    linhas += ["# HELP pp_alert_items_total Itens PUBLICADOS no canal, por regra "
               "(flap|dispatch|guard|self).",
               "# TYPE pp_alert_items_total counter"]
    for regra, valor in sorted((estado.get("items") or {}).items()):
        linhas.append(f'pp_alert_items_total{{rule="{regra}"}} {int(valor)}')
    return "\n".join(linhas) + "\n"


def registrar_execucao(estado: str | Path = ESTADO, *, resultado: str, rc: int,
                       itens: list[str] | tuple[str, ...] = (),
                       agora: float | None = None,
                       prom: str | Path | None = None) -> bool:
    """Grava o estado + o textfile do expositor (atomico). Nunca levanta; `False` = falhou.

    `resultado` = `ok` (avaliou, com ou sem alerta), `read_error` (rc 3 sem ler),
    `no_metrics` (rc 3 leu outro processo) ou `publish_error` (rc 4). `itens` sao as REGRAS
    emitidas nesta rodada (`flap`/`dispatch`/`guard`/`self`). `last_ok` so' avanca em `ok`:
    uma execucao cega NAO pode parecer saudavel.
    """
    momento = time.time() if agora is None else float(agora)
    atual = ler_self(estado)
    atual["runs"] = dict(atual.get("runs") or {})
    atual["runs"][str(resultado)] = atual["runs"].get(str(resultado), 0) + 1
    atual["items"] = dict(atual.get("items") or {})
    for regra in itens:
        atual["items"][str(regra)] = atual["items"].get(str(regra), 0) + 1
    if resultado == "ok":
        atual["last_ok"] = momento
    atual["last_run"] = momento
    atual["last_rc"] = int(rc)
    estado_path, prom_path = _self_paths(estado, prom)
    texto = render_self(atual)
    try:
        estado_path.parent.mkdir(parents=True, exist_ok=True)
        for destino, corpo in ((estado_path, json.dumps(atual, sort_keys=True) + "\n"),
                               (prom_path, texto)):
            tmp = destino.with_suffix(destino.suffix + f".tmp.{os.getpid()}")
            tmp.write_text(corpo, encoding="utf-8")
            os.replace(tmp, destino)
    except OSError:
        return False
    return True


# ------------------------------------------- F-419/t2523: historico da janela de 10 min
def _historico_path(estado: str | Path = ESTADO) -> Path:
    return Path(estado) / DISPATCH_HISTORICO


def ler_historico(estado: str | Path = ESTADO) -> list[list[float]]:
    """Amostras `[[ts, total], ...]` da ultima execucao (`[]` se nao houver/ilegivel)."""
    try:
        dados = json.loads(_historico_path(estado).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    amostras: list[list[float]] = []
    for par in dados.get("samples") or ():
        try:
            ts, total = float(par[0]), float(par[1])
        except (TypeError, ValueError, IndexError):
            continue
        amostras.append([ts, total])
    return sorted(amostras, key=lambda p: p[0])


def gravar_historico(amostras: list[list[float]], estado: str | Path = ESTADO,
                     *, agora: float, janela_s: float = DISPATCH_WINDOW_S) -> None:
    """Grava as amostras da janela (atomico; poda o que ja' saiu e guarda a de referencia)."""
    corte = agora - janela_s
    manter = [p for p in amostras if p[0] >= corte]
    # guarda a amostra imediatamente anterior ao corte (a base do delta da proxima rodada)
    antigas = [p for p in amostras if p[0] < corte]
    if antigas:
        manter = [max(antigas, key=lambda p: p[0])] + manter
    destino = _historico_path(estado)
    try:
        destino.parent.mkdir(parents=True, exist_ok=True)
        tmp = destino.with_suffix(destino.suffix + f".tmp.{os.getpid()}")
        tmp.write_text(json.dumps({"schema": "pp-alert-dispatch/1",
                                   "samples": [[float(ts), float(total)]
                                               for ts, total in manter[-200:]]}) + "\n",
                       encoding="utf-8")
        os.replace(tmp, destino)
    except OSError:
        pass


def delta_janela(historico: list[list[float]], total: float, *, agora: float,
                 janela_s: float = DISPATCH_WINDOW_S) -> tuple[float, float]:
    """Delta do contador na janela: `(falhas, cobertura_s)`.

    Base = amostra mais antiga dentro da janela (ou a imediatamente anterior ao corte, para o
    delta cobrir os 10 min cheios). Sem base (1ª execucao) → `(0, 0)`: o primeiro sample e' a
    linha de base, nao um alerta. Contador DIMINUIU = reset (restart sem `counters.json`):
    a base e' descartada e conta-se desde zero.
    """
    if not historico:
        return 0.0, 0.0
    if total < historico[-1][1]:
        return total, 0.0                           # reset: conta o que apareceu desde 0
    dentro = [p for p in historico if p[0] >= agora - janela_s]
    base = dentro[0] if dentro else historico[-1]
    return max(0.0, total - base[1]), max(0.0, agora - base[0])


# ------------------------------------------- F-415/t2519#8: historico da janela de 1 h
def _historico_kv_path(estado: str | Path = ESTADO) -> Path:
    return Path(estado) / KV_LOST_HISTORICO


def ler_historico_kv(estado: str | Path = ESTADO) -> list[list[float]]:
    """Amostras `[[ts, save_recusado, host_cap, park_failed], ...]` (`[]` se ilegivel)."""
    try:
        dados = json.loads(_historico_kv_path(estado).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    amostras: list[list[float]] = []
    for linha in dados.get("samples") or ():
        try:
            ts = float(linha[0])
            motivos = [float(v) for v in linha[1:1 + len(KV_LOST_REASONS)]]
        except (TypeError, ValueError, IndexError):
            continue
        if len(motivos) != len(KV_LOST_REASONS):
            continue
        amostras.append([ts, *motivos])
    return sorted(amostras, key=lambda linha: linha[0])


def gravar_historico_kv(amostras: list[list[float]], estado: str | Path = ESTADO, *,
                        agora: float, janela_s: float = KV_LOST_WINDOW_S) -> None:
    """Grava as amostras da janela de 1 h (atomico; guarda a base da proxima rodada)."""
    corte = agora - janela_s
    manter = [linha for linha in amostras if linha[0] >= corte]
    antigas = [linha for linha in amostras if linha[0] < corte]
    if antigas:
        manter = [max(antigas, key=lambda linha: linha[0])] + manter
    destino = _historico_kv_path(estado)
    try:
        destino.parent.mkdir(parents=True, exist_ok=True)
        tmp = destino.with_suffix(destino.suffix + f".tmp.{os.getpid()}")
        tmp.write_text(json.dumps({"schema": "pp-alert-kv-lost/1",
                                   "reasons": list(KV_LOST_REASONS),
                                   "samples": [[float(v) for v in linha]
                                               for linha in manter[-700:]]}) + "\n",
                       encoding="utf-8")
        os.replace(tmp, destino)
    except OSError:
        pass


def delta_janela_kv(historico: list[list[float]], atuais: list[float], *, agora: float,
                    janela_s: float = KV_LOST_WINDOW_S) -> tuple[list[float], float]:
    """Delta POR MOTIVO na janela: `([delta...], cobertura_s)` (mesma regra do despacho).

    Base = amostra mais antiga dentro da janela (ou a imediatamente anterior ao corte); sem
    base (1a execucao) -> zeros, porque o primeiro sample e' a linha de base. Contador que
    DIMINUIU em qualquer motivo = processo novo (restart sem `counters.json`): conta desde
    zero nesse motivo, como o `delta_janela` do despacho.
    """
    zeros = [0.0] * len(KV_LOST_REASONS)
    if not historico:
        return zeros, 0.0
    base = historico[0]
    resets = [total < base[i + 1] for i, total in enumerate(atuais)]
    deltas = [float(total) if resets[i] else float(total) - base[i + 1]
              for i, total in enumerate(atuais)]
    if all(resets):
        # TODOS os motivos abaixo da base: o pool reiniciou sem `counters.json` e o que
        # existe hoje apareceu desde zero — nao ha janela medida para tras.
        return deltas, 0.0
    return deltas, max(0.0, agora - base[0])


# --------------------------------------------------------------------- regras
def avaliar(samples: dict[str, float], *, maximo: float = FLAP_MAX,
            series: dict[str, float] | None = None,
            historico: list[list[float]] | None = None,
            agora: float | None = None,
            kv_series: dict[str, float] | None = None,
            historico_kv: list[list[float]] | None = None,
            max_kv: float = KV_LOST_MAX,
            shadows: dict[str, dict] | None = None,
            shadow_quiet_s: float = SHADOW_QUIET_S,
            embed_up: float | None = None,
            embed_seguidas: int | None = None,
            embed_min_down: int = EMBED_MIN_DOWN,
            codec_laps_max: float | None = None,
            codec_laps_over_2: float | None = None,
            max_codec_laps: float = CODEC_LAPS_MAX,
            gpu_low: list[dict] | None = None) -> dict:
    """Veredito das regras (puro: nao toca em disco nem em rede).

    `samples` = `parse_metrics` (gauges); `series` = `somar_series` (contadores com rotulos);
    `historico`/`agora` alimentam a janela das falhas de despacho; `kv_series` (por rotulo,
    `series_por_rotulo`) e `historico_kv` a janela de 1 h do KV perdido. Sem `series` a regra
    do F-419 fica com `dispatch_failures=None` (metrica ausente nao vira "0 falhas");
    `kv_series=None` faz o mesmo com o F-415 (pool anterior a serie). `shadows` (t2638) e' o
    `shadow_health_series`: sem ele a regra do shadow fica desligada (pool anterior).
    `embed_up`/`embed_seguidas` (t2654) alimentam a regra do embedder: `up == 0` por
    `embed_min_down` leituras SEGUIDAS. `embed_up=None` (serie ausente = produto nao
    configurado) nao alerta. `gpu_low` (L5/t2875) e' o que `gpu_vram_baixa`
    achou — placas cheias com amostra FRESCA; vazio = nada a alertar, e a
    serie ausente NAO vira placa cheia.
    """
    series = series or {}
    trocas = samples.get("pool_setup_switches_15m")
    flaps = samples.get("pool_setup_flap_total", 0.0)
    despacho = series.get(DISPATCH_METRIC)
    guard = samples.get(GUARD_METRIC)
    falhas, cobertura = (delta_janela(historico or [], despacho, agora=agora or time.time())
                         if despacho is not None else (None, None))
    kv_agora = None if kv_series is None else [float(kv_series.get(r, 0.0))
                                               for r in KV_LOST_REASONS]
    kv_delta, kv_cobertura = (delta_janela_kv(historico_kv or [], kv_agora,
                                              agora=agora or time.time())
                              if kv_agora is not None else (None, None))
    # Nenhuma das series conhecidas: o `/metrics` nao e' deste processo (o caso que o
    # rc 3 da t2514 cobria). Uma regra sem a sua serie NAO derruba as outras: o guard e as
    # falhas de despacho existem mesmo num processo anterior ao `_15m`.
    nada = trocas is None and despacho is None and guard is None and kv_agora is None \
        and not shadows
    cegos = shadows_cegos(shadows, limite_s=shadow_quiet_s)
    return {
        "ok": not nada,
        "motivo": "metrica ausente" if nada else "",
        "switches": trocas,
        "flaps": flaps,
        "max": maximo,
        "window_s": FLAP_WINDOW_S,
        "flapping": bool(trocas is not None and trocas > maximo),
        # F-419/t2523
        "dispatch_failures": despacho,
        "dispatch_delta": falhas,
        "dispatch_window_s": DISPATCH_WINDOW_S,
        "dispatch_max": DISPATCH_MAX,
        "dispatch_alert": bool(falhas is not None and falhas > DISPATCH_MAX),
        # F-423/t2523 (ausente = sem cofre: nao alerta)
        "guard_active": guard,
        "guard_alert": bool(guard is not None and guard == 0),
        # F-415/t2519#8 (ausente = pool anterior a serie: nao alerta)
        "kv_lost": kv_agora,
        "kv_lost_delta": kv_delta,
        "kv_lost_cobertura_s": kv_cobertura,
        "kv_lost_window_s": KV_LOST_WINDOW_S,
        "kv_lost_max": max_kv,
        "kv_lost_alert": bool(kv_delta is not None and sum(kv_delta) > max_kv),
        # F-516b/t2638: shadow ligado e sem avaliacao na janela ("vivo e cego")
        "shadow_health": dict(shadows or {}),
        "shadow_cegos": cegos,
        "shadow_window_s": float(shadow_quiet_s),
        "shadow_alert": bool(cegos),
        # t2654: embedder sob demanda (ausente = produto nao configurado)
        "embed_up": embed_up,
        "embed_seguidas": embed_seguidas,
        "embed_min_down": int(embed_min_down),
        "embed_alert": bool(embed_up is not None and embed_up == 0
                            and embed_seguidas is not None
                            and embed_seguidas >= int(embed_min_down)),
        # t2741/t2738 #1: voltas de codec por sessao (ausente = tier frio desligado)
        "codec_laps_max": codec_laps_max,
        "codec_laps_over_2": codec_laps_over_2,
        "codec_laps_limit": float(max_codec_laps),
        "codec_laps_alert": bool(codec_laps_max is not None
                                  and float(codec_laps_max) > float(max_codec_laps)),
        # L5/t2875 (lista vazia = nenhuma placa cheia com amostra fresca)
        "gpu_low": list(gpu_low or ()),
        "gpu_min_free_bytes": GPU_VRAM_MIN_FREE_BYTES,
        "gpu_max_age_s": GPU_SAMPLE_MAX_AGE_S,
        "gpu_alert": bool(gpu_low),
    }


def _base_item(titulo: str, contexto: str, *, chave: str, motivo: str, origem: str,
               quem: str, extra: dict | None = None) -> dict:
    return {
        "schema": "fila-ingest/1",
        "chave": chave,
        "titulo": titulo[:120],
        "contexto": contexto[:400],
        "placa": "—",
        "quem": quem,
        "gpu_h": 0,
        "motivo": motivo,
        "origem": origem or f"pp_alert@{os.uname().nodename if hasattr(os, 'uname') else 'host'}",
        "criado_em": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "fonte": "",
        **(extra or {}),
    }


def montar_item(veredito: dict, *, chave: str = CHAVE, origem: str = "",
                quem: str = "coordenador") -> dict:
    """Item `fila-ingest/1` do alerta de FLAPPING (o mesmo schema do `alerta_fila.sh`)."""
    trocas = veredito.get("switches")
    titulo = (f"pool: flapping de setup — {trocas:g} trocas de setup em "
              f"{FLAP_WINDOW_S / 60:.0f} min (limite {FLAP_MAX})" if trocas is not None
              else "pool: /metrics sem pool_setup_switches_15m")
    contexto = (
        "`pool_setup_switches_15m > 2`: o parque troca de setup em serie "
        f"({trocas:g} trocas na janela; flaps={veredito.get('flaps', 0):g}). "
        "Cada troca custa 74-118 s (t2487) e derruba a sessao no ar. Ver "
        "`/stats` -> `scheduler.on_demand.profiles[].last_decision` e "
        "`pool_setup_switch_seconds`; com os dois produtos quentes o conserto e' de "
        "POLITICA (histerese/`S-INK-35`). Nada foi reiniciado nem trocado."
    ) if trocas is not None else (
        "O `/metrics` do pool respondeu sem `pool_setup_switches_15m`: ou o processo e' "
        "anterior a t2487, ou a coleta pegou outro endpoint. Nada foi tocado.")
    return _base_item(titulo, contexto, chave=chave, motivo="pool_setup_switches_15m",
                      origem=origem, quem=quem)


def montar_item_dispatch(veredito: dict, *, origem: str = "",
                         quem: str = "coordenador") -> dict:
    """F-419/t2523: item das falhas de DESPACHO (contador `_total` por backend/tipo)."""
    delta = veredito.get("dispatch_delta") or 0.0
    total = veredito.get("dispatch_failures") or 0.0
    titulo = (f"pool: {delta:g} falha(s) de despacho em "
              f"{DISPATCH_WINDOW_S / 60:.0f} min (limite {DISPATCH_MAX}; total {total:g})")
    contexto = (
        "`sum(increase(pool_scheduler_dispatch_failures_total[10m])) > 2`: o scheduler "
        "reservou o slot e QUEBROU no meio do despacho (despejo/save, migracao v4, "
        "transporte) — a t2520 #1 transformou isso em 503 no cliente. Ver "
        "`/metrics` -> `pool_scheduler_dispatch_failures_total{backend,type}`, "
        "`pool_scheduler_backpressure_total{action=\"reject\"}` e o WARNING "
        "\"despacho ... falhou no meio da contencao\" no journal. Nada foi reiniciado."
    )
    return _base_item(titulo, contexto, chave=DISPATCH_CHAVE, motivo=DISPATCH_METRIC,
                      origem=origem, quem=quem)


def montar_item_guard(veredito: dict, *, origem: str = "",
                      quem: str = "coordenador") -> dict:
    """F-423/t2523: item do guard do cofre inativo (`pool_scheduler_vault_guard_active==0`).

    F-427/t2529: quando o expositor tem a serie por diretorio, o item diz QUAL degradou
    (antes o operador tinha de abrir o `/stats` para descobrir).
    """
    titulo = "pool: guard do cofre INATIVO (F-238 sem protecao)"
    dirs = list(veredito.get("guard_dirs") or ())
    if dirs:
        titulo = ("pool: guard do cofre sem trava em "
                  + ", ".join(dirs[:3]) + (" (+%d)" % (len(dirs) - 3) if len(dirs) > 3
                                            else ""))
    detalhe = (" Diretorios SEM trava: " + ", ".join(dirs) + "." if dirs else "")
    contexto = (
        "`pool_scheduler_vault_guard_active == 0`: algum diretorio do cofre ficou SEM trava "
        "de dono unico (F-238/F-422)." + detalhe + " O pool continua servindo, mas um "
        "staging no mesmo cofre pode podar os snapshots (t2487 §7). O motivo esta' em "
        "`/stats.scheduler.vault.guard.line` e no WARNING `vault_guard:` do journal: "
        "quase sempre dono/modo do diretorio ou `ReadWritePaths` da unit. Nada foi tocado."
    )
    return _base_item(titulo, contexto, chave=GUARD_CHAVE, motivo=GUARD_METRIC,
                      origem=origem, quem=quem)


def montar_item_kv_lost(veredito: dict, *, origem: str = "",
                        quem: str = "coordenador") -> dict:
    """F-415/t2519#8: item do KV PERDIDO na ultima hora (`pool_kv_lost_total{reason}`).

    O item diz QUANTO e POR QUAL MOTIVO: os tres motivos do gatilho aparecem sempre (zero
    inclusive) para o operador ver a composicao, e o prefixo textual usa o mesmo nome do
    journal/"/stats" (`save_recusado`, `host_cap`, `park_failed`).
    """
    deltas = list(veredito.get("kv_lost_delta") or [0.0] * len(KV_LOST_REASONS))
    partes = [f"{motivo}={int(round(valor))}" for motivo, valor in zip(KV_LOST_REASONS, deltas)]
    total = int(round(sum(deltas)))
    titulo = (f"pool: KV perdido — {total} evento(s) em "
              f"{KV_LOST_WINDOW_S / 3600:.0f} h ({', '.join(partes)})")
    contexto = (
        "`increase(pool_kv_lost_total{reason=~\"save_recusado|host_cap|park_failed\"}[1h]) > "
        f"{veredito.get('kv_lost_max', KV_LOST_MAX):g}`: o pool perdeu KV e vai PAGAR prefill "
        f"de novo ({', '.join(partes)} na janela). `save_recusado` = a engine recusou o POST "
        "`action=save` (ENOSPC no tmpfs do cofre, o caso de 30/11 18:21); `host_cap` = a "
        "admissao recusou a vitima pelo teto do cofre (o pedido que chega fica sem slot); "
        "`park_failed` = o park nao completou depois do POST. Ver "
        "`/metrics` -> `pool_scheduler_vault_saves_total{result=\"refused\"}` e "
        "`pool_scheduler_virtual_refusals_total{reason}`, `/stats.scheduler.vault.saves` e "
        "`/stats.scheduler.virtual_slots.stats.refused`, e `df -h` do diretorio do cofre. "
        "Nada foi reiniciado nem trocado."
    )
    return _base_item(titulo, contexto, chave=KV_LOST_CHAVE, motivo=KV_LOST_METRIC,
                      origem=origem, quem=quem)


def montar_item_shadow(veredito: dict, *, origem: str = "",
                       quem: str = "coordenador") -> dict:
    """F-516b/t2638: item do SHADOW VIVO E CEGO (flag ligada, sem avaliacao ha' 24 h).

    O item nomeia os shadows cegos, ha' quanto tempo nao avaliam e quantas decisoes
    registraram. E' um alerta de EXPERIMENTO (nao de incidente): o pool serve normalmente;
    o que esta' quebrado e' a coleta que ia decidir alguma coisa.
    """
    cegos = list(veredito.get("shadow_cegos") or [])
    janela_h = max(1.0, float(veredito.get("shadow_window_s", SHADOW_QUIET_S)) / 3600.0)
    partes = [f"{c.get('shadow')} (quiet={float(c.get('quiet_s') or 0) / 3600.0:.1f} h, "
              f"decisoes={int(c.get('evaluations') or 0)})" for c in cegos]
    nomes = ", ".join(str(c.get("shadow")) for c in cegos) or "—"
    titulo = f"pool: shadow vivo e cego — {nomes} sem avaliar ha' {janela_h:.0f} h"
    contexto = (
        f"`pool_shadow_configured{{shadow}} == 1` e `pool_shadow_quiet_s{{shadow}} >= "
        f"{janela_h:.0f} h`: o experimento esta' LIGADO na config e nao avalia ha' "
        f"{janela_h:.0f} h — {', '.join(partes)}. E' o defeito que o F-516 mediu (48 h de "
        "`kv_value_shadow: true` e ZERO avaliacoes, sem aviso): o caminho que chamava o "
        "shadow nao esta' sendo executado. Confira `/stats.scheduler.vault.value_shadow` "
        "(`configured`, `calls`, `kinds`), `/stats.scheduler.shadow_plan` e "
        "`/stats.scheduler.load_switch` (`shadow_decisions`, `ticks`); se o experimento "
        "perdeu o sentido, DESLIGUE a flag — shadow ligado e cego so' custa leitura. "
        "Nada foi reiniciado nem trocado."
    )
    return _base_item(titulo, contexto, chave=SHADOW_CHAVE, motivo="pool_shadow_quiet_s",
                      origem=origem, quem=quem)


def montar_item_embed(veredito: dict, *, origem: str = "",
                      quem: str = "coordenador") -> dict:
    """t2654: item do EMBEDDER INDISPONIVEL (`pool_embed_up == 0` por N leituras).

    O item e' de PRODUTO (nao de placa): sem embedder no ar o OpenViking nao indexa nada, e
    o modo de falha e' silencioso — o servidor antigo ficou meses apontando para um embedder morto
    (t2648 §4.1). Por isso o texto diz o que conferir em ordem: janela `gpu-run`, recusa do
    `/stats.embed.refusal`, unit no rtx3090-host e portao da placa.
    """
    seguidas = veredito.get("embed_seguidas")
    titulo = ("pool: embedder INDISPONIVEL (pool_embed_up=0"
              + (f" ha' {int(seguidas)} leituras" if isinstance(seguidas, (int, float))
                 else "") + ")")
    contexto = (
        "`pool_embed_up == 0`: o produto `POST /v1/embeddings` (BGE-M3 sob demanda, "
        "`settings.embed.on_demand`) NAO aceitaria um pedido agora — o OpenViking nao "
        "consegue indexar nem buscar. Ler `/stats.embed` nesta ordem: `refusal` (`window` = "
        "janela `gpu-run` na u-3090, esperado e volta sozinho; `setup` = o parque esta' num "
        "setup fora de `embed.on_demand.setups`; `backoff`/`start_failed` = a unit falhou e "
        "o pool esta' esperando `retry_after_s`; `vram`/`thermal`/`gate_unknown` = portao "
        "da placa), `warm`, `loading`, `last_load_s` e `counters` (`start.failed`) + "
        "`journalctl -u pool-proxy` no control-host e `journalctl -u bge-m3-embed-nvidia` no rtx3090-host. "
        "O embedder sobe no primeiro pedido: `up=1` com `warm=0` e' repouso normal. Nada "
        "foi reiniciado nem trocado."
    )
    return _base_item(titulo, contexto, chave=EMBED_CHAVE, motivo=EMBED_METRIC,
                      origem=origem, quem=quem)


def montar_item_codec_laps(veredito: dict, *, origem: str = "",
                           quem: str = "coordenador") -> dict:
    """t2741/t2738 #1: item de VOLTAS DE CODEC por sessao acima do limite.

    A sessao longa que passa por 4+ voltas de `demote`+`promote` com codec tem a
    continuacao gulosa alterada (t2738 §3.2: NMSE das linhas 0,0324 -> 0,0405 na 4a volta).
    O item diz quantas geracoes passaram do limite e o pior caso, e o que fazer sem
    reiniciar nada: o `/stats.vault.cold.codec_laps_max` mostra o mesmo numero e
    `codec: none` (corte de checkpoints) e' o rollback de uma linha.
    """
    maximo = veredito.get("codec_laps_max")
    acima = veredito.get("codec_laps_over_2")
    limite = float(veredito.get("codec_laps_limit") or CODEC_LAPS_MAX)
    titulo = (f"pool: sessao longa com {float(maximo or 0):g} voltas de codec no frio "
              f"(limite {limite:g})")
    contexto = (
        f"{CODEC_LAPS_METRIC}={float(maximo or 0):g} (limite {limite:g}); "
        f"{int(round(float(acima or 0)))} geracao(oes) `ready` do tier frio passou de "
        f"{limite:g} voltas de demote+promote com codec. O erro do codec NAO e' ponto fixo: "
        "NMSE 0,0324 na 1a volta, 0,0405 na 4a (t2738), e a 4a ja' muda a continuacao gulosa "
        "em 128 tokens. Ver `/stats.vault.cold` (`codec`, `codec_laps_max`, "
        "`codec_checkpoints`) e o ledger do frio. Rollback de uma linha: `codec: none`."
    )
    return _base_item(titulo, contexto, chave=CODEC_LAPS_CHAVE, motivo=CODEC_LAPS_METRIC,
                      origem=origem, quem=quem)


def montar_item_self(resultado: str, *, origem: str = "",                     quem: str = "coordenador") -> dict:
    """F-428/t2529: item de AUTO-monitoracao — o alerta nao conseguiu avaliar/publicar.

    Sem este item, `rc 3`/`rc 4` do timer era invisivel (o service e' oneshot com
    `SuccessExitStatus=0 10` e o timer segue "waiting"): o canal do dono ficava mudo e
    ninguem sabia que o vigia estava cego.
    """
    if resultado == "publish_error":
        titulo = "pool: pp_alert NAO publicou o alerta (canal de alertas quebrado)"
        contexto = (
            "O `tools/pp_alert.py` avaliou as metricas, mas nao conseguiu gravar o item no "
            "dropbox de alertas (rc 4, permissao/espaco no diretorio). Enquanto isso durar, "
            "NENHUM alerta do pool chega ao canal. Ver `systemctl status pp-alert.timer` e "
            "o `journalctl -u pp-alert` (a ultima mensagem diz o tipo do erro); dono/modo do "
            "dropbox em `/var/lib/alertas-fila/dropbox`. Nada foi reiniciado."
        )
    else:
        titulo = "pool: pp_alert CEGO — nao conseguiu ler o /metrics do pool"
        contexto = (
            "O `tools/pp_alert.py` nao conseguiu ler as metricas do pool (rc 3, "
            "`POOL_METRICS_URL`), entao NENHUMA regra (flapping, despacho, guard) esta' "
            "sendo avaliada — o vigia esta cego. Ver `journalctl -u pp-alert` e o `/health` "
            "do pool; o `pp_alert_last_ok` do textfile `" + SELF_PROM + "` para de avancar "
            "nesse caso. Nada foi reiniciado."
        )
    return _base_item(titulo, contexto, chave=SELF_CHAVE, motivo="pp_alert:" + resultado,
                      origem=origem, quem=quem)


def montar_item_gpu(veredito: dict, *, origem: str = "",
                    quem: str = "coordenador") -> dict:
    """L5/t2875: item de VRAM de placa abaixo do limiar (com a amostra fresca).

    O texto leva so' numeros e nomes de backend/unit (nada de caminho, chave ou conteudo):
    a placa cheia e' a causa provavel do 503/cold start que o operador vai ver.
    """
    baixas = list(veredito.get("gpu_low") or ())
    nomes = [str(b.get("backend") or "?") for b in baixas]
    onde = ", ".join(nomes[:3]) + (" (+%d)" % (len(nomes) - 3) if len(nomes) > 3 else "")
    limite_gib = float(veredito.get("gpu_min_free_bytes") or GPU_VRAM_MIN_FREE_BYTES) / 1024 ** 3
    detalhe = "; ".join(
        f"{b.get('backend')} ({b.get('unit') or '?'}): "
        f"{float(b.get('free_bytes') or 0.0) / 1024 ** 3:.2f} GiB livres, "
        f"amostra de {float(b.get('age_s') or 0.0):.0f}s"
        for b in baixas[:3]
    )
    titulo = f"pool: VRAM baixa em {onde} (limite {limite_gib:g} GiB)"
    contexto = (
        f"`{GPU_VRAM_FREE_METRIC} < {limite_gib:g} GiB` com `{GPU_AGE_METRIC}` fresco "
        f"(<= {GPU_SAMPLE_MAX_AGE_S:.0f}s). {detalhe}. "
        "Placa cheia costuma virar `dispatch_failed` (save/restore sem espaco) ou prefill "
        "frio; a leitura e' a mesma do `/stats.health`. Nada foi tocado: a decisao e' de "
        "politica (ctx/np/setup), nao deste vigia. O gauge e' da ULTIMA amostra boa: "
        "amostra vencida deixa de ser publicada, entao serie ausente = leitura ausente "
        "(nunca \"placa livre\")."
    )
    return _base_item(titulo, contexto, chave=GPU_CHAVE, motivo=GPU_VRAM_FREE_METRIC,
                      origem=origem, quem=quem)


# --------------------------------------------------------------------- publicacao
def _slug(chave: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", chave)[:60]


def em_cooldown(chave: str, *, cooldown_s: float = COOLDOWN_S, estado: str = ESTADO,
                agora: float | None = None) -> bool:
    if cooldown_s <= 0:
        return False
    arq = Path(estado) / f"{_slug(chave)}.ultimo"
    try:
        ultimo = float(arq.read_text(encoding="utf-8").strip() or 0)
    except (OSError, ValueError):
        return False
    return (time.time() if agora is None else agora) - ultimo < cooldown_s


def marcar_cooldown(chave: str, *, estado: str = ESTADO, agora: float | None = None) -> None:
    try:
        Path(estado).mkdir(parents=True, exist_ok=True)
        (Path(estado) / f"{_slug(chave)}.ultimo").write_text(
            f"{int(time.time() if agora is None else agora)}\n", encoding="utf-8")
    except OSError:
        pass


def publicar(item: dict, *, dropbox: str = DROPBOX) -> Path:
    """Grava o item no dropbox de forma atomica (`.tmp` -> rename) e devolve o caminho."""
    destino = Path(dropbox)
    destino.mkdir(parents=True, exist_ok=True)
    nome = destino / f"fila-{int(time.time())}-{_slug(item['chave'])}.json"
    tmp = nome.with_suffix(nome.suffix + f".tmp.{os.getpid()}")
    item = dict(item, fonte=str(nome))
    tmp.write_text(json.dumps(item, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, nome)
    return nome


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="alertas do pool: flapping, despacho, guard e KV perdido")
    ap.add_argument("--url", default="http://127.0.0.1:8100/metrics")
    ap.add_argument("--metrics-file", default="", help="le a metrica de um arquivo")
    ap.add_argument("--key-env", default="POOL_CLIENT_KEY")
    ap.add_argument("--max", type=float, default=FLAP_MAX, help="limite do flapping (15 min)")
    ap.add_argument("--max-dispatch", type=float, default=DISPATCH_MAX,
                    help="limite de falhas de despacho na janela (F-419)")
    ap.add_argument("--max-kv-lost", type=float, default=KV_LOST_MAX,
                    help="limite de KV perdido por hora nos tres motivos do F-415 (default 0)")
    ap.add_argument("--min-gpu-vram-gib", type=float, default=GPU_VRAM_MIN_FREE_BYTES / 1024 ** 3,
                    help="VRAM livre abaixo disto alerta, se a amostra for fresca (L5/t2875)")
    ap.add_argument("--gpu-max-age-s", type=float, default=GPU_SAMPLE_MAX_AGE_S,
                    help="idade maxima da amostra de placa para ela valer como alerta")
    ap.add_argument("--cooldown", type=float, default=COOLDOWN_S)
    ap.add_argument("--embed-min-down", type=int, default=EMBED_MIN_DOWN,
                    help="leituras SEGUIDAS com pool_embed_up=0 para alertar (t2654)")
    ap.add_argument("--max-codec-laps", type=float, default=CODEC_LAPS_MAX,
                    help="voltas de codec por sessao no frio acima das quais alerta (t2741)")
    ap.add_argument("--dropbox", default=DROPBOX)
    ap.add_argument("--estado", default=ESTADO)
    ap.add_argument("--self-metrics", default="",
                    help=f"textfile do auto-monitoramento (default: <estado>/{SELF_PROM})")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    prom = a.self_metrics or str(Path(a.estado) / SELF_PROM)

    def fim(resultado: str, rc: int, itens: list[str] | tuple[str, ...] = ()) -> int:
        """F-428: fecha a execucao registrando `resultado`/rc/itens (nunca muda o rc)."""
        if not a.dry_run:
            registrar_execucao(a.estado, resultado=resultado, rc=rc, itens=itens, prom=prom)
        return rc

    def alerta_cego(resultado: str) -> None:
        """rc 3: um item proprio no canal (best-effort, com cooldown, nunca recursivo)."""
        if a.dry_run or em_cooldown(SELF_CHAVE, cooldown_s=a.cooldown, estado=a.estado):
            return
        try:
            publicar(montar_item_self(resultado), dropbox=a.dropbox)
            marcar_cooldown(SELF_CHAVE, estado=a.estado)
        except OSError:
            pass                                   # sem canal: o textfile ainda registra

    try:
        if a.metrics_file:
            texto = Path(a.metrics_file).read_text(encoding="utf-8")
        else:
            texto = fetch_metrics(a.url, os.environ.get(a.key_env, ""))
    except (OSError, urllib.error.URLError) as exc:
        print(f"pp_alert: nao li a metrica ({type(exc).__name__})", file=sys.stderr)
        alerta_cego("read_error")
        return fim("read_error", 3)

    agora = time.time()
    invalido = parse_metrics(texto)
    kv_series = series_por_rotulo(texto, KV_LOST_METRIC, "reason")
    # F-516b/t2638: saude dos shadows (`configured`/`quiet_s`/`evaluations` por shadow).
    saude_shadows = shadow_health_series(texto)
    # t2654: `pool_embed_up` + a histerese de N leituras SEGUIDAS abaixo de 1. Serie
    # ausente = produto nao configurado, e ai' a regra nao existe (nada a cobrar).
    embed_leituras = embed_down_samples(texto)
    embed_up = min(embed_leituras) if embed_leituras else None
    embed_hist = ler_embed_historico(a.estado)
    if embed_up is not None:
        embed_hist = embed_hist + [[agora, embed_up]]
    # t2741/t2738 #1: voltas de codec no frio (serie ausente = tier frio desligado).
    codec_laps_max = invalido.get(CODEC_LAPS_METRIC)
    codec_laps_over_2 = invalido.get(CODEC_LAPS_OVER2_METRIC)
    # L5/t2875: a VRAM livre tem label (`backend`,`unit`), entao a regra le as amostras,
    # nao o `parse_metrics`; e so' alerta com a idade da MESMA placa ao lado.
    gpu_low = gpu_vram_baixa(texto, min_free_bytes=a.min_gpu_vram_gib * 1024 ** 3,
                             max_age_s=a.gpu_max_age_s)
    veredito = avaliar(invalido, maximo=a.max, series=somar_series(texto),
                       historico=ler_historico(a.estado), agora=agora,
                       # F-415: serie ausente (pool antigo) NAO vira "0 perdido"; o `{}`
                       # do `series_por_rotulo` e' distinguido pelo `None`.
                       kv_series=kv_series or None,
                       historico_kv=ler_historico_kv(a.estado), max_kv=a.max_kv_lost,
                       shadows=saude_shadows or None,
                       embed_up=embed_up,
                       embed_seguidas=embed_leituras_abaixo(embed_hist),
                       embed_min_down=a.embed_min_down,
                       codec_laps_max=codec_laps_max,
                       codec_laps_over_2=codec_laps_over_2,
                       max_codec_laps=a.max_codec_laps,
                       gpu_low=gpu_low)
    if not veredito["ok"]:
        print(f"pp_alert: {veredito['motivo']} — nada a fazer", file=sys.stderr)
        alerta_cego("no_metrics")
        return fim("no_metrics", 3)
    # F-427/t2529: a serie POR DIRETORIO (com label) nao cabe no `parse_metrics`; o item do
    # guard a usa para dizer QUAL diretorio degradou.
    veredito["guard_dirs"] = guard_dirs_degradados(texto)
    veredito["dispatch_alert"] = bool(veredito.get("dispatch_delta") is not None
                                      and veredito["dispatch_delta"] > a.max_dispatch)
    if not a.dry_run and embed_up is not None:
        gravar_embed_historico(embed_hist, a.estado, agora=agora)
    veredito["gpu_gauges"] = GPU_VRAM_FREE_METRIC in invalido
    if not a.dry_run and veredito.get("dispatch_failures") is not None:
        # O historico e' o que da' a janela: total + amostra desta rodada.
        gravar_historico(ler_historico(a.estado) + [[agora, veredito["dispatch_failures"]]],
                         a.estado, agora=agora)
    if not a.dry_run and veredito.get("kv_lost") is not None:
        # F-415: uma amostra por motivo; a janela de 1 h e' a mesma ideia do despacho.
        gravar_historico_kv(ler_historico_kv(a.estado) + [[agora, *veredito["kv_lost"]]],
                            a.estado, agora=agora)

    alertas: list[tuple[str, str, dict]] = []
    if veredito["flapping"]:
        alertas.append((CHAVE, "flap", montar_item(veredito)))
    if veredito["dispatch_alert"]:
        alertas.append((DISPATCH_CHAVE, "dispatch", montar_item_dispatch(veredito)))
    if veredito["guard_alert"]:
        alertas.append((GUARD_CHAVE, "guard", montar_item_guard(veredito)))
    if veredito["kv_lost_alert"]:
        alertas.append((KV_LOST_CHAVE, "kv_lost", montar_item_kv_lost(veredito)))
    if veredito["shadow_alert"]:
        alertas.append((SHADOW_CHAVE, "shadow", montar_item_shadow(veredito)))
    if veredito["embed_alert"]:
        alertas.append((EMBED_CHAVE, "embed", montar_item_embed(veredito)))
    if veredito.get("codec_laps_alert"):
        alertas.append((CODEC_LAPS_CHAVE, "codec_laps", montar_item_codec_laps(veredito)))
    if veredito["gpu_alert"]:
        alertas.append((GPU_CHAVE, "gpu", montar_item_gpu(veredito)))

    emitido = False
    emitidos: list[str] = []
    motivos: dict[str, str] = {}
    for chave, nome, item in alertas:
        # F-415: o KV perdido agrega a HORA inteira; um cooldown de 15 min repetiria o mesmo
        # item quatro vezes para a mesma janela. O piso e' a propria janela. F-516b: idem
        # para o shadow (janela de 24 h — um item por dia, nao um a cada 2 min).
        if nome == "kv_lost":
            cooldown = max(a.cooldown, KV_LOST_WINDOW_S)
        elif nome == "shadow":
            cooldown = max(a.cooldown, SHADOW_QUIET_S)
        elif nome == "embed":
            # t2654: 30 min — `up=0` tambem aparece em toda janela `gpu-run` (comportamento
            # correto): um item por janela basta, nao um a cada 2 min.
            cooldown = max(a.cooldown, EMBED_COOLDOWN_S)
        elif nome == "codec_laps":
            # t2741: 1 h — a volta so' cresce a cada ciclo demote/promote da sessao.
            cooldown = max(a.cooldown, CODEC_LAPS_COOLDOWN_S)
        else:
            cooldown = a.cooldown
        if em_cooldown(chave, cooldown_s=cooldown, estado=a.estado, agora=agora):
            motivos[nome] = "cooldown"
        elif a.dry_run:
            motivos[nome] = "dry-run"
        else:
            try:
                publicar(item, dropbox=a.dropbox)
            except OSError as exc:
                print(f"pp_alert: NAO publiquei o alerta ({type(exc).__name__})",
                      file=sys.stderr)
                # F-428: rc 4 nao tenta publicar de novo (o canal e' o que falhou), mas fica
                # registrado no estado/textfile: `pp_alert_runs_total{result="publish_error"}`
                # e `last_ok` parado sao o sinal externo.
                return fim("publish_error", 4, emitidos)
            marcar_cooldown(chave, estado=a.estado, agora=agora)
            motivos[nome] = "emitido"
            emitidos.append(nome)
            emitido = True
    silenciados = [f"{nome}:{motivo}" for nome, motivo in motivos.items()
                   if motivo != "emitido"]

    if a.json:
        print(json.dumps({"schema": "pp-alert/1", "ok": True, "alert": bool(alertas),
                          "emitted": emitido, "silenced": " ".join(silenciados),
                          "switches": veredito["switches"], "max": veredito["max"],
                          "flaps": veredito["flaps"],
                          "dispatch_failures": veredito["dispatch_failures"],
                          "dispatch_delta": veredito["dispatch_delta"],
                          "dispatch_max": a.max_dispatch,
                          "guard_active": veredito["guard_active"],
                          "guard_dirs": veredito.get("guard_dirs") or [],
                          "kv_lost": veredito["kv_lost"],
                          "kv_lost_delta": veredito["kv_lost_delta"],
                          "kv_lost_max": a.max_kv_lost,
                          "kv_lost_window_s": KV_LOST_WINDOW_S,
                          "shadow_configured": {nome: bool(est.get("configured"))
                                                for nome, est in
                                                sorted(saude_shadows.items())},
                          "shadow_quiet_s": {nome: est.get("quiet_s")
                                             for nome, est in sorted(saude_shadows.items())},
                          "shadow_cegos": [c["shadow"] for c in veredito["shadow_cegos"]],
                          "shadow_window_s": SHADOW_QUIET_S,
                          "embed_up": veredito.get("embed_up"),
                          "embed_seguidas": veredito.get("embed_seguidas"),
                          "embed_min_down": a.embed_min_down,
                          "codec_laps_max": veredito.get("codec_laps_max"),
                          "codec_laps_over_2": veredito.get("codec_laps_over_2"),
                          "codec_laps_limit": a.max_codec_laps,
                          "gpu_low": veredito.get("gpu_low") or [],
                          "gpu_min_free_bytes": veredito["gpu_min_free_bytes"],
                          "gpu_max_age_s": veredito["gpu_max_age_s"],
                          "self_metrics": prom,
                          "alerts": [nome for _chave, nome, _item in alertas]},
                         ensure_ascii=False))
    else:
        _imprimir(veredito, a.max_dispatch, motivos)
    return fim("ok", 10 if emitido else 0, emitidos)


def _imprimir(veredito: dict, max_dispatch: float, motivos: dict[str, str]) -> None:
    """Saida humana: uma linha por regra (as do flapping sao as mesmas da t2514)."""
    def _fim(nome: str) -> str:
        motivo = motivos.get(nome)
        if not motivo:
            return ""
        return " — alerta emitido" if motivo == "emitido" else f" — silenciado ({motivo})"

    trocas = veredito.get("switches")
    if veredito["flapping"]:
        print(f"FLAPPING: {trocas:g} trocas em "
              f"{FLAP_WINDOW_S / 60:.0f} min (limite {veredito['max']:g})"
              + _fim("flap"))
    elif trocas is not None:
        print(f"ok: {trocas:g} troca(s) em {FLAP_WINDOW_S / 60:.0f} min "
              f"(limite {veredito['max']:g})")
    delta = veredito.get("dispatch_delta")
    if veredito["dispatch_alert"]:
        print(f"FALHAS DE DESPACHO: {delta:g} em {DISPATCH_WINDOW_S / 60:.0f} min "
              f"(limite {max_dispatch:g}; total {veredito['dispatch_failures']:g})"
              + _fim("dispatch"))
    elif delta is not None:
        print(f"ok: {delta:g} falha(s) de despacho em {DISPATCH_WINDOW_S / 60:.0f} min "
              f"(limite {max_dispatch:g})")
    guard = veredito.get("guard_active")
    if veredito["guard_alert"]:
        dirs = veredito.get("guard_dirs") or []
        onde = f" — sem trava em {', '.join(dirs)}" if dirs else ""
        print("GUARD DO COFRE INATIVO (F-238 sem protecao)" + onde + _fim("guard"))
    elif guard is not None:
        print("ok: guard do cofre ativo")
    deltas = veredito.get("kv_lost_delta")
    if veredito["kv_lost_alert"]:
        partes = ", ".join(f"{motivo}={int(round(valor)):g}" for motivo, valor in
                           zip(KV_LOST_REASONS, deltas or ()))
        print(f"KV PERDIDO: {sum(deltas or ()):g} evento(s) em "
              f"{KV_LOST_WINDOW_S / 3600:.0f} h ({partes}; limite "
              f"{veredito.get('kv_lost_max', KV_LOST_MAX):g})" + _fim("kv_lost"))
    elif deltas is not None:
        print(f"ok: {sum(deltas):g} KV perdido(s) em {KV_LOST_WINDOW_S / 3600:.0f} h "
              "(save_recusado/host_cap/park_failed)")
    # F-516b/t2638: shadow vivo e cego
    cegos = veredito.get("shadow_cegos") or []
    if veredito.get("shadow_alert"):
        partes = ", ".join(f"{c['shadow']}={c['quiet_s'] / 3600:.1f} h" for c in cegos)
        print(f"SHADOW VIVO E CEGO: {partes} sem avaliar "
              f"(limite {SHADOW_QUIET_S / 3600:.0f} h)" + _fim("shadow"))
    elif veredito.get("shadow_health"):
        ligados = [n for n, est in veredito["shadow_health"].items() if est.get("configured")]
        print(f"ok: shadow(s) ligado(s) {', '.join(sorted(ligados)) or '—'} avaliando "
              f"(limite {SHADOW_QUIET_S / 3600:.0f} h sem avaliacao)")
    # t2654: embedder sob demanda
    if veredito.get("embed_alert"):
        print(f"EMBEDDER INDISPONIVEL: pool_embed_up=0 ha' "
              f"{int(veredito.get('embed_seguidas') or 0)} leituras" + _fim("embed"))
    elif veredito.get("embed_up") is not None and float(veredito["embed_up"]) == 0:
        seguidas = veredito.get("embed_seguidas")
        print(f"aviso: pool_embed_up=0 (histerese "
              f"{int(seguidas or 0)}/{int(veredito.get('embed_min_down') or 0)} leituras; "
              "ainda sem alerta)")
    elif veredito.get("embed_up") is not None:
        print(f"ok: embedder disponivel (pool_embed_up={veredito['embed_up']:g})")
    # t2741/t2738 #1: voltas de codec por sessao no frio
    if veredito.get("codec_laps_alert"):
        print(f"VOLTAS DE CODEC: {float(veredito.get('codec_laps_max') or 0):g} no pior caso "
              f"({int(round(float(veredito.get('codec_laps_over_2') or 0)))} geracao(oes) acima "
              f"de {float(veredito.get('codec_laps_limit') or CODEC_LAPS_MAX):g}; "
              "continuacao gulosa em risco)" + _fim("codec_laps"))
    elif veredito.get("codec_laps_max") is not None:
        print(f"ok: {float(veredito['codec_laps_max']):g} volta(s) de codec no pior caso "
              f"(limite {float(veredito.get('codec_laps_limit') or CODEC_LAPS_MAX):g})")
    baixas = veredito.get("gpu_low") or []
    limite_gib = (veredito.get("gpu_min_free_bytes") or GPU_VRAM_MIN_FREE_BYTES) / 1024 ** 3
    if veredito.get("gpu_alert"):
        onde = ", ".join(
            f"{b.get('backend')} {float(b.get('free_bytes') or 0) / 1024 ** 3:.2f}GiB"
            for b in baixas[:3]
        )
        print(f"VRAM DE PLACA BAIXA (limite {limite_gib:g} GiB): {onde}" + _fim("gpu"))
    elif veredito.get("gpu_gauges"):
        print(f"ok: VRAM de placa acima de {limite_gib:g} GiB nas amostras frescas")


if __name__ == "__main__":                       # pragma: no cover - entrada do CLI
    raise SystemExit(main())
