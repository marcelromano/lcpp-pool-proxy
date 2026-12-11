"""t2503/F-298 + t2716 (P1 da auditoria TRT-LLM) — cofre v4 para o tier frio (flag OFF).

O cofre apaga o snapshot da sessao quando o tmpfs aperta: `_evict_snapshot` faz `unlink()`
e a sessao volta como prefill frio. A t2501 mediu o preco disso em 7 dias (66 despejos,
49,41 GiB, ate 41 min de re-prefill se tudo voltasse) e o dano visivel ao cliente (158
respostas 503 em 1 h 29 min com o cofre cheio). Este plugin troca o `unlink()` por uma
**copia para o tier frio** (`/kvslots-cold`, raidz1) — e devolve a copia ao tmpfs quando a
sessao volta.

O dono decidiu o caminho: **plugin**, nao `kv_tiers_*` (aquelas flags exigem
`save_budget_v1`/`snapshot_namespace_v1`, que nenhuma engine anuncia; ver a t2501 §4.2).
Do `TierStore` (t1780-t1784) vem a **mecanica**, nao o contrato:

* geracao imutavel `<root>/<generation>/state.bin` + `manifest.json`, publicada por
  `rename()` atomico de um diretorio de staging no mesmo filesystem;
* ledger sqlite com `synchronous=FULL` (commit de metadados antes/depois da copia);
* verify O(1) no caminho quente (`stat` de tamanho/estado) e **sha256 na propria copia**
  (t2720: uma passada; a releitura independente fica atras de `verify_reread`);
  divergencia = **quarentena** (`<root>/.quarantine/`), nunca restauracao silenciosa;
* TTL e teto do frio que apagam **so' o expirado** (apagar o frio e' perder a sessao);
* rollback: `enabled: false` volta ao `unlink()` de hoje, sem tocar nos arquivos.

Privacidade (`no_kv_persist`): o plugin **nunca** demove. `/kvslots/handoff` e' tmpfs
(volatil); `/kvslots-cold` e' disco — `kvprivacy.py` proibe o KV privado sair do tmpfs.

A invariante e' a do tier: **nunca apagar o que nao esta' no frio**. `demote()` **reserva**
e devolve `DEFERRED`; o chamador (a varredura do cofre) **nao apaga** o arquivo quente. A
conclusao e' drenada no proximo `sweep_vault`, que so' entao libera o tmpfs.

## t2716 — o plugin vira tier frio OPERACIONAL (P1 da auditoria TRT-LLM)

A t2501 mediu 264 MB/s numa thread unica FIFO: 13 s para 3,4 GiB, sempre **no pior
momento** (a copia nascia da pressao, no meio do caminho do cliente). O que muda:

1. **N threads de copia** (`io_threads`, default 3) com fila de **prioridade**:
   leitura (`promote`/prefetch) > escrita de eviccao (`demote`) > `verify_async`. Uma
   escrita que ja' esperou demais nao fura a fila (a prioridade e' do TIPO de I/O, nao do
   pedido), mas um restore nunca espera atras de uma escrita de eviccao.
2. **`write_through`**: a copia fria nasce **antes** da pressao (a varredura do cofre
   copia a sessao ociosa com o tmpfs ainda folgado). Quando a eviccao de verdade chega, a
   geracao ja' esta' `ready` e o tmpfs e' liberado sem pagar a copia.
3. **`keep_after_promote`** (default true): a promocao **nao** apaga a geracao fria; o
   `unlink` do frio fica com o TTL/teto. Promover de novo uma sessao que voltou a ser
   despejada e' `os.replace` de um arquivo ja' copiado.
4. **`protected_copy_fraction`**: separa no `cap_bytes` a **duplicata** (a sessao tambem
   esta' quente — efeito de 2 e 3) da **unica copia**. Sem isso o teto de 96 GiB deixa de
   significar "quantas sessoes cabem".
5. **Prefetch no enfileiramento**: quando o pedido entra na fila e a sessao esta' no frio,
   a leitura comeca ali (`prefetch`), nao no despacho — a copia cabe dentro da espera que
   ja' existe. O `promote()` do despacho consome o arquivo adiantado (`os.replace`, custo
   ~0). Metrica: `pool_scheduler_vault_transfers_total{direction="prefetch",result=hit|miss}`.
6. **`offload_min_priority`** (`cold_tier_offload_min_priority` do TRT-LLM): abaixo do
   limiar a sessao **nao** vai ao frio — cai no `unlink()` de hoje. E' a generalizacao do
   `min_park_tokens` que resolveu o incidente dos one-shots do Hermes: one-shot nao ocupa
   o disco que guarda quem volta.

O tier frio continua **bloqueado por F-305** (tank sem redundancia): tudo aqui e' provado
com a flag OFF, em `tmp_path`, sem tocar `/kvslots*`.

## t2728 — o tier frio vira CASCATA (SSD -> tank)

Decisao do dono (05/12): o **SSD e' o nivel primario** (`/kvslots-cold-ssd/vault`, quota de
20 GiB que a t2725 montou no control-host) e o `tank` (`/kvslots-cold/vault`, 96 GiB) e' o **2o
nivel**. O plugin passa a ter `levels` (`vault.cold.tiers`):

1. `demote` escreve no **primeiro nivel que aceita** (teto + piso de espaco livre).
2. **Pressao de teto** no nivel i: a geracao de **menor score** desce ao nivel i+1 por
   **copia crua** (`state.bin` + `manifest.json` byte a byte, sem decodificar e sem novo
   sha256 — a geracao e' imutavel). O score e' o da t2724 (prefill-segundos por byte),
   capturado no `demote`; sem a politica de valor vale a prioridade da t2716.
3. **Piso de espaco livre** (`min_free_bytes`): o `ssd2` divide o pool com `/data/models`, e
   abaixo do piso o cofre **recusa** escrever no SSD e cai no tank (nunca "desce" por piso:
   piso e' guarda, nao politica).
4. `promote`/`prefetch` leem do nivel onde a geracao estiver (`tier` no ledger),
   `recover`/quarentena varrem **cada nivel**, e o `/stats` publica **por nivel**.
5. A config de **1 nivel continua valida** (`dir`/`cap_bytes` sem `tiers` = o de hoje).

O ledger e' um sqlite so' (no nivel 0) com a coluna `tier`: um ledger **por nivel** daria
duas transacoes para mover uma geracao (descida) e o `promote` teria de varrer N bancos no
caminho do cliente. O que e' "por nivel" sao as **contas** (`bytes`/`pending`/`generations`
por nivel no `/stats`, staging/quarentena/varredura por diretorio de nivel).

## t2749 — o G5 vira GATE DE FILA (o cliente nao espera a copia)

O G5 da t2720 era "mediana do `demote` <= 6 s para 3,4 GiB". A t2727/t2741 mostraram que o
numero nao fecha por desenho: com dados incompressiveis 3,4 GiB levam 16,85 s no SSD e
23,85 s no tank (os "2,4 s" eram page cache) — mas o `demote` e' **assincrono**: o arquivo
quente so' sai quando a copia publica `ready`, entao essa latencia nunca chega ao cliente.
Quem paga I/O no caminho do cliente e' o `promote` (restore). O criterio passa a medir o que
o cliente sente, e o numero que o sustenta e' de **fila**:

* `max_inflight` (config): teto de reservas de escrita em voo. Acima dele a eviccao cai no
  `unlink()` de hoje em vez de enfileirar sem limite — a fila nao pode crescer contra o tmpfs;
* `pending_bytes`/`pending_peak_bytes` + `inflight`/`inflight_peak`: o que a fila de fato
  ocupou (bytes reservados e jobs em voo) e o pico da janela;
* `promote_wait_p50_s`/`p95_s` + `promote_copy_*`: latencia do restore como o cliente a ve'
  (submit -> arquivo no tmpfs, fila incluida) separada do custo puro da copia;
* `prefetch_on_wait`/`prefetch_wait_s`: o `prefetch` deixa de disparar em todo enfileiramento
  e passa a disparar quando a **espera real** na fila chega ao limiar (flag OFF = hoje).

A regra do portao (funcao pura `tools/coldgate.py::g5_queue_gate`) e' F1 fila limitada
(`inflight_peak <= max_inflight`, com `max_inflight` declarado), F2 bytes limitados
(`pending_peak_bytes <= max_inflight * maior sessao`) e F3 cliente nao espera a copia
(`promote_wait_p95_s <= 30 s` e `promote_timeouts == 0`). O `demote` continua publicado
(p50/p95) como **custo de I/O do volume**, nao como portao.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import logging
import math
import os
import queue
import shutil
import sqlite3
import threading
import time
import uuid
from collections import deque
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from .kv import snapshot as snaps
#: t2734/P2: o codec do frio (linhas q8_0 do store). Import de stdlib puro: `blobv4` le' o
#: envelope v4 do engine e `turboquant` sobe numpy apenas se existir (`turboquant._np`).
from . import blobv4 as _blobv4
from . import codec_backend as _codec_backend
from . import coldcodec as _coldcodec
from .coldcodec import CODEC_NONE, CODEC_BITS
#: F-274: a sentinela mora na interface (`kvtier_api`), porque quem a compara
#: (`scheduler/vaulttier.py`) e' nucleo e nao pode importar este modulo. Reexportada aqui
#: para os imports historicos (`from pool_proxy.vaultcold import DEFERRED`) valerem.
#: t2716: a prioridade de sessao (banda x tokens salvos) tambem mora la', pelo mesmo motivo.
from .kvtier_api import DEFERRED, session_priority  # noqa: F401

log = logging.getLogger("pool_proxy.vaultcold")

#: Estados do ledger de geracoes.
COPYING, READY = "copying", "ready"
QUARANTINED, FAILED = "quarantined", "failed"
#: Manifesto do objeto frio (1 membro: o cofre tem um `unit-*.bin` por sessao).
MANIFEST = "manifest.json"
MEMBER = "state.bin"
#: t2716: copia adiantada (prefetch) da geracao fria dentro do tmpfs. O prefixo comeca com
#: `.` porque a varredura do cofre e a poda de orfaos so' olham `unit-*`.
PREFETCH_PREFIX = ".prefetch-"

#: t2716: prioridade da fila de I/O (menor = atendido antes). A **leitura** vem primeiro
#: (e' o restore que o cliente espera), a escrita de eviccao depois e o `verify` por ultimo
#: — a ordem do `disk_io_threads` do TRT-LLM (`kvcache.md:390-430`).
IO_READ, IO_WRITE, IO_VERIFY = 0, 1, 2
#: Sentinela de parada (prioridade acima de todas: acorda antes de qualquer job novo).
IO_STOP = 9

#: t2716: janela de "turno recente" da banda 2 da prioridade de sessao (reexportada).
ACTIVE_WINDOW_S = 900.0
#: t2716: prefill que a sessao economiza quando volta, na escala da prioridade (reexportada).
TOKENS_REF = 32768

#: t2749: quantas amostras de latencia de `promote` o `/stats` resume (p50/p95/max). Janela
#: deslizante: o numero e' "como esta' agora", nao "desde o boot" (o ledger nao guarda
#: duracao de promocao e um p95 de 7 dias esconderia a tarde ruim de hoje).
LATENCY_SAMPLES = 256
#: t2749: teto do `promote` como o cliente o ve' (submit -> arquivo no tmpfs), em segundos.
#: Base medida: 3,4 GiB no SSD ~1,7 GB/s (~2 s) e no tank 146 MB/s (23,85 s, t2741 §4); 30 s
#: e' o pior caso medido do piso mais frio com folga de fila.
G5_PROMOTE_P95_S = 30.0


class ColdLevel:
    """t2728: um nivel da cascata (diretorio + teto + piso de espaco livre).

    `min_free_bytes` e' o piso do **filesystem** (nao do diretorio): o `ssd2` hospeda
    `/data/models` e a decisao do dono e' nunca deixar o pool abaixo de 24 GiB livres. Com
    `0` o nivel so' tem teto.
    """

    __slots__ = ("index", "dir", "cap_bytes", "min_free_bytes")

    def __init__(self, index: int, directory: Any, cap_bytes: int,
                 min_free_bytes: int = 0) -> None:
        self.index = int(index)
        self.dir = Path(str(directory))
        self.cap_bytes = max(0, int(cap_bytes or 0))
        self.min_free_bytes = max(0, int(min_free_bytes or 0))

    def as_dict(self, *, used: int = 0, pending: int = 0, generations: int = 0,
                free_bytes: int | None = None, **extra: Any) -> dict:
        piso = int(self.min_free_bytes)
        out = {
            "level": int(self.index),
            "dir": str(self.dir),
            "cap_bytes": int(self.cap_bytes),
            "min_free_bytes": piso,
            "bytes": int(used),
            "pending_bytes": int(pending),
            "generations": int(generations),
            "free_bytes": None if free_bytes is None else int(free_bytes),
            # `floor_ok` = o filesystem ainda esta' acima do piso (None = nao medido).
            "floor_ok": None if free_bytes is None or piso <= 0 else bool(free_bytes >= piso),
        }
        out.update(extra)
        return out


def _levels_from_cfg(cfg: Any) -> list[ColdLevel]:
    """t2728: niveis da cascata; config sem `tiers` = **um** nivel (`dir`/`cap_bytes`)."""
    brutos = getattr(cfg, "tiers", None) or []
    niveis: list[ColdLevel] = []
    for i, item in enumerate(brutos):
        directory = getattr(item, "dir", "") or getattr(item, "get", lambda *_: "")("dir", "")
        if not str(directory or "").strip():
            continue
        niveis.append(ColdLevel(i, directory,
                                getattr(item, "cap_bytes", 0) or 0,
                                getattr(item, "min_free_bytes", 0) or 0))
    if niveis:
        return niveis
    directory = str(getattr(cfg, "dir", "") or "")
    if not directory:
        return []
    return [ColdLevel(0, directory, getattr(cfg, "cap_bytes", 0) or 0)]


def _clamp(value: Any, low: float, high: float, default: float) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return max(low, min(high, out))


#: Casas decimais do MB/s publicado (`/stats` e `costs()`). O numero e' diagnostico: quem
#: decide (o score da t2724) le `restore_mbps()` **cru**, sem arredondamento.
MBPS_CASAS = 1


def _mbps_publicado(valor: Any) -> float:
    """MB/s do `/stats` com 1 casa — e **nunca** `0.0` para uma medicao real.

    `0.0` e' o sentinela de "ainda nao medi este nivel": `levels[].demote_mbps`/
    `promote_mbps` e o `tools/coldreplay.py` (`demote_mbps or None`) o tratam assim. Arredondar
    1 casa zerava copias pequenas: 4 KiB promovidos em 100 ms (o que o control-host faz sob carga)
    dao 0,04 MB/s e o `costs()` publicava `0.0`, indistinguivel de "nunca promovi daquele
    nivel". Medida minuscula sai com 3 algarismos significativos (`0.04`, `4e-05`) — t2889.
    """
    try:
        numero = float(valor)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(numero) or numero <= 0:
        return 0.0
    arredondado = round(numero, MBPS_CASAS)
    return arredondado if arredondado > 0 else float("%.3g" % numero)


def _percentiles(samples: Any) -> dict:
    """p50/p95/p99/max de uma sequencia de segundos (`n` = 0 devolve tudo nulo).

    Nearest-rank (o mesmo criterio do replay da t2741): sem interpolacao, porque o numero vai
    para um portao e um p95 "suavizado" esconderia justamente a cauda que importa.
    """
    valores = sorted(float(v) for v in samples if v is not None and float(v) >= 0.0)
    n = len(valores)
    if not n:
        return {"n": 0, "p50_s": None, "p95_s": None, "p99_s": None, "max_s": None}

    def _p(frac: float) -> float:
        idx = min(n - 1, max(0, int(math.ceil(frac * n)) - 1))
        return round(valores[idx], 3)

    return {"n": n, "p50_s": _p(0.50), "p95_s": _p(0.95), "p99_s": _p(0.99),
            "max_s": round(valores[-1], 3)}


class ColdVault:
    """Plugin de demote/promote do cofre v4 para `/kvslots-cold` (flag OFF por padrao)."""

    def __init__(self, cfg: Any, hot_dir: str, *, clock=time.time,
                 score_fn=None) -> None:
        self.cfg = cfg
        self.hot_dir = Path(hot_dir) if hot_dir else None
        #: t2728: os niveis da cascata. `self.root`/`self.cap_bytes` continuam sendo o nivel
        #: 0 (compatibilidade: o ledger e os campos do `/stats` de antes).
        self.levels = _levels_from_cfg(cfg)
        self.root = self.levels[0].dir if self.levels else (
            Path(str(getattr(cfg, "dir", "") or "")) if getattr(cfg, "dir", "") else None)
        self.clock = clock
        self.enabled = bool(getattr(cfg, "enabled", False))
        self.cap_bytes = int(getattr(cfg, "cap_bytes", 0) or 0)
        self.ttl_s = float(getattr(cfg, "ttl_s", 0.0) or 0.0)
        self.verify_async = bool(getattr(cfg, "verify_async", True))
        #: t2734/P2: codec do frio (`none` = copia crua de hoje). Quando ligado, o
        #: `state.bin` da geracao e' um envelope `KVQC` com as linhas q8_0 recomprimidas e
        #: tudo o mais byte a byte; o ledger grava `stored`/`codec` e o `manifest.json`
        #: carrega a tag. Qualquer recusa do codec cai na copia crua (a sessao nunca se perde).
        self.codec = str(getattr(cfg, "codec", CODEC_NONE) or CODEC_NONE).strip().lower()
        if self.codec not in CODEC_BITS and self.codec != CODEC_NONE:
            log.warning("vaultcold: codec %r desconhecido; usando 'none'", self.codec)
            self.codec = CODEC_NONE
        self.codec_dim = int(getattr(cfg, "codec_dim", 128) or 128)
        self.codec_seed = int(getattr(cfg, "codec_seed", 0) or 0)
        self.codec_first_n = int(getattr(cfg, "codec_first_n", 256) or 0)
        self.codec_last_n = int(getattr(cfg, "codec_last_n", 512) or 0)
        # t2735/P2b: blocos protegidos em q8_0 (KV do draft MTP) e codec do estado
        # recorrente (GDN). Default = desligado: o envelope sai byte a byte igual ao t2734.
        self.codec_recurrent = str(getattr(cfg, "codec_recurrent", "none") or "none").lower()
        if self.codec_recurrent not in _coldcodec.RECURRENT_CODECS:
            log.warning("vaultcold: codec_recurrent %r desconhecido; usando 'none'",
                        self.codec_recurrent)
            self.codec_recurrent = _coldcodec.RECURRENT_NONE
        # t2786: chave de codec ligada sem backend (kernel nativo nem numpy) e' ERRO de
        # configuracao, nao aviso. A subida ja' recusa (`codec_backend.preflight`); esta e' a
        # segunda barreira para quem monta o plugin por outro caminho (testes, tools) e o que
        # alimenta `/stats.scheduler.vault.cold.codec_backend` — antes o bf16 era rebaixado em
        # silencio no `encode_file` e o `/stats` continuava dizendo `bf16` (t2785 §2.4).
        self.codec_backend = _codec_backend.check(cfg)
        if not self.codec_backend["ok"]:
            log.error("vaultcold: %s", self.codec_backend["detail"])
        # t2759: `codec: none` + `codec_recurrent: bf16` e' VALIDO — o envelope cru (codec id
        # 0) existe exatamente para carregar o recorrente em bf16 com as linhas q8_0
        # atravessando verbatim (t2753: 2,491x contra 1,664x do corte puro, aprovado por
        # margem). Antes da t2759 esta combinacao era desligada com aviso; o rollback
        # continua sendo a mesma chave (`codec_recurrent: none`).
        self.codec_verbatim_blocks = tuple(getattr(cfg, "codec_verbatim_blocks", ()) or ())
        # t2738: quantos checkpoints de contexto (`SCKP`) o frio retem. `all` = hoje; `last`
        # = so' o de maior `pos_max`. O corte e' um segmento do envelope (o estado
        # reconstruido fica **menor**); desde a t2741 ele **nao** exige codec de linha (o
        # `trim_checkpoints` corta a copia crua byte a byte) e desde a t2759 viaja dentro do
        # envelope **cru** quando ha' `codec_recurrent: bf16`.
        self.codec_checkpoints = str(getattr(cfg, "codec_checkpoints", "all") or "all").lower()
        if self.codec_checkpoints not in _coldcodec.CHECKPOINT_KEEP:
            log.warning("vaultcold: codec_checkpoints %r desconhecido; usando 'all'",
                        self.codec_checkpoints)
            self.codec_checkpoints = _coldcodec.CKPT_KEEP_ALL
        if self.codec_checkpoints != _coldcodec.CKPT_KEEP_ALL and self.codec == CODEC_NONE:
            # t2741: o corte de checkpoints **nao** precisa do codec lossy: o `SCKP` e' um
            # apendice de bytes e o `trim_checkpoints` reescreve a copia crua sem tocar um
            # byte do estado (t2738 §2.2: 485,6 -> 340,0 MB, 1,4281x). E' o caminho que o
            # dono escolheu (`codec: none` nas linhas, porque o `tq3` compoe erro a partir da
            # 4a volta) — logo, sem envelope e sem `codec_laps`.
            # t2759: quando ha' `codec_recurrent: bf16` o corte viaja DENTRO do envelope cru
            # (o `_encode` corta junto); este aviso so' vale para o caso sem recorrente codado.
            if self.codec_recurrent == _coldcodec.RECURRENT_NONE:
                log.info("vaultcold: codec_checkpoints=%s sem codec: corte de bytes na copia "
                         "crua (trim_checkpoints), nenhum byte do estado muda",
                         self.codec_checkpoints)
        #: t2741: escritas que passaram pelo `trim_checkpoints` (corte sem codec) e recusas
        #: do corte (cauda que nao fecha: a copia cai na crua inteira).
        self.trim_writes = 0
        self.trim_refusals = 0
        #: t2741/t2738 #1: voltas de codec por sessao (encode+decode ja' aplicados ao estado).
        #: `codec_laps_max`/`codec_laps_over_2` resumem o ledger no `/stats`; a 4a volta ja'
        #: muda a continuacao gulosa em 128 tokens (t2738 §3.2), por isso o alerta em > 2.
        self.codec_laps_max = 0
        self.codec_laps_over_2 = 0
        #: t2749: maior geracao `ready` do ledger (fator da conta de bytes do gate de fila).
        self.max_generation_bytes = 0
        #: t2741: geracoes antigas da MESMA sessao descartadas pela varredura (coerencia do
        #: `keep_after_promote`: uma sessao tem no maximo uma geracao `ready`).
        self.superseded = 0
        self.codec_recurrent_bytes_in = 0
        self.codec_recurrent_bytes_out = 0
        self.codec_checkpoints_dropped = 0
        self.codec_checkpoint_bytes_dropped = 0
        self.codec_writes = 0
        self.codec_fallbacks = 0
        #: t2786: quantas escritas cairam na copia crua porque a chave de codec ligada nao tem
        #: backend neste host (`codec_backend`). Fica FORA do `codec_fallbacks` generico: e' o
        #: contador que o alerta/painel usa para o no-op mudo da t2785 §2.4.
        self.codec_no_backend = 0
        self.codec_promotes = 0
        self.codec_refusals = 0
        self.codec_bytes_in = 0
        self.codec_bytes_out = 0
        self.descent_enabled = bool(getattr(cfg, "descent_enabled", True))
        #: t2728: `score_fn(rec, now) -> float` (a politica de valor da t2724, injetada pelo
        #: scheduler). Sem ela a descida ordena pela prioridade da t2716 (`session_priority`).
        self.score_fn = score_fn
        #: t2720: releitura independente do frio depois da copia (o caminho caro da t2716:
        #: 14,2 s -> 2,4 s de demote sem ela). Default false = hash durante a copia apenas.
        self.verify_reread = bool(getattr(cfg, "verify_reread", False))
        #: t2720: quantas vezes a releitura independente pegou divergencia (metrica).
        self.reread_mismatches = 0
        # -- t2716: tier frio operacional -------------------------------------
        self.io_threads = int(_clamp(getattr(cfg, "io_threads", 3), 1, 32, 3))
        self.write_through = bool(getattr(cfg, "write_through", False))
        self.write_through_idle_s = float(getattr(cfg, "write_through_idle_s", 900.0) or 0.0)
        self.keep_after_promote = bool(getattr(cfg, "keep_after_promote", True))
        self.protected_copy_fraction = _clamp(
            getattr(cfg, "protected_copy_fraction", 1.0), 0.0, 1.0, 1.0)
        self.offload_min_priority = _clamp(
            getattr(cfg, "offload_min_priority", 0.0), 0.0, 100.0, 0.0)
        self.promote_timeout_s = _clamp(getattr(cfg, "promote_timeout_s", 300.0),
                                        0.0, 3600.0, 300.0)
        # -- t2749: o gate de FILA (G5 substituido) ---------------------------
        #: Teto de reservas de escrita em voo (`queued` + `busy` de demote). Acima dele a
        #: eviccao NAO enfileira: cai no `unlink()` de hoje. `0` = sem teto (comportamento da
        #: t2741); o default 8 = 3 threads + espera curta, e o portao F1 exige o valor.
        self.max_inflight = int(_clamp(getattr(cfg, "max_inflight", 8), 0, 1024, 8))
        #: `prefetch` disparado pela **espera real** na fila (flag OFF = dispara no
        #: enfileiramento, como desde a t2716). `prefetch_wait_s` = limiar da espera medida.
        self.prefetch_on_wait = bool(getattr(cfg, "prefetch_on_wait", False))
        self.prefetch_wait_s = float(_clamp(getattr(cfg, "prefetch_wait_s", 5.0),
                                            0.0, 3600.0, 5.0))
        #: Recusas de escrita por teto de fila (`max_inflight`) — o contador do F1.
        self.inflight_refusals = 0
        #: Picos da janela do processo: jobs de escrita em voo e bytes reservados.
        self.inflight_peak = 0
        self.pending_peak_bytes = 0
        #: `prefetch` por gatilho (`enqueue` = todo enfileiramento; `wait` = espera real).
        self.prefetch_by_trigger: dict[str, int] = {}
        #: Latencia do `promote` como o CLIENTE a ve' (submit -> arquivo no tmpfs, fila
        #: incluida) e o custo puro da copia (job -> resultado). Janela deslizante.
        self._promote_wait_samples: deque[float] = deque(maxlen=LATENCY_SAMPLES)
        self._promote_copy_samples: deque[float] = deque(maxlen=LATENCY_SAMPLES)
        self.last_error = ""
        self.demotions = 0
        self.promotions = 0
        self.failures = 0
        self.quarantines = 0
        self.expired = 0
        self.priority_refusals = 0
        self.dup_reclaimed = 0
        self.prefetch_requests = 0
        self.prefetch_hits = 0
        self.prefetch_misses = 0
        self.promote_timeouts = 0
        # -- t2728: cascata (niveis, custo por nivel, metricas) ----------------
        #: Descidas entre niveis (copias cruas), bytes movidos e falhas de descida.
        self.descents = 0
        self.descent_bytes = 0
        self.descent_failures = 0
        #: Tempo total das copias cruas de descida (s) — custo medido por nivel.
        self.descent_time_s = 0.0
        #: Escritas recusadas por **piso de espaco livre** do nivel (item 3 do brief).
        self.floor_refusals = 0
        self.floor_refused_bytes = 0
        #: Jobs que nao acharam nivel com espaco na hora da copia (o quente fica).
        self.write_refusals = 0
        #: MB/s medidos por nivel (EWMA): custo de escrita (demote) e de leitura (promote).
        self._write_mbps: dict[int, float] = {}
        self._promote_mbps: dict[int, float] = {}
        self._descended_in: dict[int, int] = {}
        self._descended_out: dict[int, int] = {}
        self._level_writes: dict[int, int] = {}
        self._level_promotes: dict[int, int] = {}
        #: Cache curto do `disk_usage` por nivel (a varredura pergunta varias vezes por ciclo).
        self._free_cache: dict[int, tuple[float, int | None]] = {}
        self.free_cache_s = 2.0
        self._q: queue.PriorityQueue = queue.PriorityQueue()
        self._threads: list[threading.Thread] = []
        self._seq = itertools.count()
        self._lock = threading.Lock()
        self._done: list[dict] = []
        self._inflight: dict[str, dict] = {}
        #: t2728: bytes reservados POR NIVEL (o teto e o piso sao por nivel).
        self._pending: dict[int, int] = {}
        #: t2728: geracoes com leitura/escrita em voo — a descida nunca move estas.
        self._busy_gens: set[str] = set()
        self._queued: dict[str, int] = {}
        self._busy = 0
        self._prefetched: dict[str, dict] = {}
        self._prefetching: set[str] = set()
        self._recovered = False
        self._stopped = False

    # -- niveis (t2728) -------------------------------------------------
    @property
    def _pending_bytes(self) -> int:
        return sum(int(v) for v in self._pending.values())

    def _level(self, tier: Any) -> ColdLevel | None:
        try:
            indice = int(tier)
        except (TypeError, ValueError):
            return None
        if 0 <= indice < len(self.levels):
            return self.levels[indice]
        return None

    def _pending_of(self, tier: int) -> int:
        return int(self._pending.get(int(tier), 0) or 0)

    def _add_pending(self, tier: int, delta: int) -> None:
        atual = self._pending_of(tier) + int(delta)
        self._pending[int(tier)] = max(0, atual)
        # t2749: pico da janela (o F2 do gate de fila le este numero, nao o instantaneo).
        self.pending_peak_bytes = max(int(self.pending_peak_bytes),
                                      int(self._pending_bytes))

    def _note_inflight(self) -> None:
        """t2749: pico de reservas de escrita em voo (o F1 do gate de fila)."""
        self.inflight_peak = max(int(self.inflight_peak), len(self._inflight))

    def _gen_dir(self, row: dict) -> Path | None:
        """Diretorio de uma geracao no nivel que o ledger manda (None = nivel invalido)."""
        nivel = self._level(row.get("tier"))
        if nivel is None:
            return None
        return nivel.dir / str(row.get("generation") or "")

    def _write_mbps_of(self, tier: Any = None) -> float:
        """MB/s de escrita medido no nivel (`0` = ainda nao medido)."""
        if tier is None:
            valores = [v for v in self._write_mbps.values() if v > 0]
            return sum(valores) / len(valores) if valores else 0.0
        return float(self._write_mbps.get(int(tier), 0.0) or 0.0)

    def restore_mbps(self, tier: Any = None) -> float:
        """MB/s de leitura (promote) medido no nivel — o **custo de volta por nivel**.

        E' o numero que a politica de valor (t2724) usa no lugar do `restore_mbps` global:
        voltar do SSD (~1,7 GB/s medidos na t2725) e voltar do tank nao custam o mesmo.
        Devolve `0.0` quando ainda nao houve promocao naquele nivel (quem chama cai no
        default configurado).
        """
        if tier is None:
            valores = [v for v in self._promote_mbps.values() if v > 0]
            return sum(valores) / len(valores) if valores else 0.0
        return float(self._promote_mbps.get(int(tier), 0.0) or 0.0)

    def costs(self) -> dict:
        """Custo medido por nivel (entra no `/stats` e no score da politica de valor)."""
        return {
            "demote_mbps": {str(k): _mbps_publicado(v)
                            for k, v in sorted(self._write_mbps.items()) if v > 0},
            "promote_mbps": {str(k): _mbps_publicado(v)
                             for k, v in sorted(self._promote_mbps.items()) if v > 0},
        }

    def _observe_cost(self, tabela: dict[int, int | float], tier: int, mbps: float) -> None:
        """EWMA do custo medido (uma copia de 2 GiB ja' estabiliza o numero)."""
        if not math.isfinite(float(mbps)) or float(mbps) <= 0:
            return
        anterior = float(tabela.get(int(tier), 0.0) or 0.0)
        tabela[int(tier)] = float(mbps) if anterior <= 0 else 0.5 * anterior + 0.5 * float(mbps)

    def _free_bytes(self, level: ColdLevel) -> int | None:
        """Espaco livre do FILESYSTEM do nivel (`None` = nao consegui medir)."""
        agora = time.monotonic()
        cached = self._free_cache.get(level.index)
        if cached is not None and agora - cached[0] <= self.free_cache_s:
            return cached[1]
        alvo = level.dir
        try:
            while not alvo.exists() and alvo.parent != alvo:
                alvo = alvo.parent
            livre = int(shutil.disk_usage(str(alvo)).free)
        except OSError:
            livre = None
        self._free_cache[level.index] = (agora, livre)
        return livre

    def _floor_blocks(self, level: ColdLevel, size: int = 0) -> bool:
        """O piso de espaco livre do nivel recusa uma escrita de `size` bytes?"""
        piso = int(level.min_free_bytes)
        if piso <= 0:
            return False
        livre = self._free_bytes(level)
        if livre is None:
            return False                 # nao medido: nao inventa recusa
        return int(livre) - int(size) < piso

    def _cap_room(self, level: ColdLevel, size: int, *, extra_pending: int = 0) -> bool:
        if self._floor_blocks(level, size):
            return False
        if level.cap_bytes <= 0:
            return True
        usado = self._bytes_used(level.index) + self._pending_of(level.index) + extra_pending
        return usado + int(size) <= level.cap_bytes

    def _pick_write_level(self, size: int) -> tuple[int | None, bool]:
        """Nivel que aceita a copia (e se ele precisa **descer** para abrir espaco).

        Regra da cascata (t2728):

        * piso de espaco livre -> o nivel **recusa** e a busca segue no proximo (item 3:
          o SSD abaixo do piso nao recebe escrita nova);
        * teto estourado -> com `descent_enabled` e um nivel mais frio com espaco, a copia e'
          reservada no nivel cheio e a **descida** acontece na thread de I/O (nunca no event
          loop); sem cascata, o nivel cheio recusa e o proximo aceita direto.
        """
        for nivel in self.levels:
            if self._floor_blocks(nivel, size):
                self.floor_refusals += 1
                self.floor_refused_bytes += int(size)
                log.info("vaultcold: nivel %d (%s) abaixo do piso de %d bytes livres; "
                         "escrita nova cai no proximo nivel", nivel.index, nivel.dir,
                         nivel.min_free_bytes)
                continue
            if self._cap_room(nivel, size):
                return nivel.index, False
            if (self.descent_enabled and nivel.index + 1 < len(self.levels)
                    and any(self._cap_room(mais, size)
                            for mais in self.levels[nivel.index + 1:])):
                return nivel.index, True
        return None, False

    # -- ciclo de vida -------------------------------------------------
    def active(self) -> bool:
        return bool(self.enabled and self.root is not None)

    def start(self) -> None:
        """Sobe as threads da copia e reconcilia o estado do ledger com o filesystem."""
        if not self.active():
            return
        self.recover()
        self._ensure_threads()

    @property
    def _thread(self) -> threading.Thread | None:
        """Compatibilidade: a primeira thread de I/O (o pool e' de N desde a t2716)."""
        return self._threads[0] if self._threads else None

    def _ensure_threads(self) -> None:
        if not self.active() or self._stopped:
            return
        if len(self._threads) >= self.io_threads:
            return
        with self._lock:
            while len(self._threads) < self.io_threads:
                idx = len(self._threads)
                name = "pool-vault-cold" if idx == 0 else "pool-vault-cold-%d" % idx
                thread = threading.Thread(target=self._run, name=name, daemon=True)
                thread.start()
                self._threads.append(thread)

    def close(self, timeout: float = 5.0) -> None:
        """Fecha as threads; copias em voo terminam (o ledger fica consistente)."""
        self._stopped = True
        with self._lock:
            threads = list(self._threads)
            self._threads = []
        for _ in threads or [None]:
            self._q.put((IO_STOP, next(self._seq), None))
        for thread in threads:
            thread.join(timeout)

    def wait_idle(self, timeout: float = 10.0) -> bool:
        """Espera as copias pendentes (teste/shutdown). True = nada em voo."""
        deadline = time.monotonic() + max(0.0, float(timeout))
        while time.monotonic() < deadline:
            with self._lock:
                pendentes = any(self._queued.values())
                if not self._inflight and not self._busy and not pendentes:
                    return True
            time.sleep(0.01)
        with self._lock:
            return not self._inflight and not self._busy and not any(self._queued.values())

    # -- fila de I/O (t2716) -------------------------------------------
    def _threads_alive(self) -> bool:
        return any(t.is_alive() for t in self._threads)

    def _can_queue(self) -> bool:
        """Ha' thread viva para executar o job? Sem thread (teste/fechado) roda no chamador."""
        if self._stopped or not self.active():
            return False
        if self._threads_alive():
            return True
        self._ensure_threads()
        return self._threads_alive()

    def _submit(self, kind: str, job: dict, prio: int) -> dict:
        """Enfileira um job de I/O (assincrono). O chamador nunca espera a copia aqui."""
        job["kind"] = kind
        with self._lock:
            self._queued[kind] = self._queued.get(kind, 0) + 1
        self._ensure_threads()
        self._q.put((prio, next(self._seq), job))
        return job

    def _run(self) -> None:
        while True:
            _prio, _seq, job = self._q.get()
            try:
                if job is None:
                    break
                with self._lock:
                    kind = str(job.get("kind") or "")
                    self._queued[kind] = max(0, self._queued.get(kind, 0) - 1)
                    self._busy += 1
                try:
                    self._work(job)
                finally:
                    with self._lock:
                        self._busy = max(0, self._busy - 1)
            finally:
                self._q.task_done()
            if self._stopped:
                break

    def _work(self, job: dict) -> None:
        """Executa um job; a thread nunca morre por excecao de um job."""
        kind = str(job.get("kind") or "")
        try:
            if kind == "demote":
                self._copy(job)
            elif kind == "promote":
                job["result"] = self._promote_job(job)
            elif kind == "prefetch":
                self._prefetch_job(job)
        except Exception as exc:                  # noqa: BLE001 - a thread nunca morre
            self._fail(kind or "io", exc)
            if kind == "demote":
                self._finish(job["generation"], ok=False, error=str(exc),
                             sid=job.get("sid"), hot=job.get("hot"),
                             reason=job.get("reason"), size=int(job.get("size") or 0))
        finally:
            if kind == "promote":
                event = job.get("event")
                if event is not None:
                    event.set()

    # -- ledger --------------------------------------------------------
    @property
    def ledger(self) -> Path | None:
        return None if self.root is None else self.root / "index.sqlite3"

    @contextmanager
    def _db(self):
        if self.root is None:
            raise OSError("cold vault sem diretorio")
        self.root.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(self.ledger, timeout=5, isolation_level="IMMEDIATE")
        db.row_factory = sqlite3.Row
        try:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA synchronous=FULL")
            db.execute("""CREATE TABLE IF NOT EXISTS generations (
                generation TEXT PRIMARY KEY, hot_name TEXT NOT NULL, sid TEXT NOT NULL,
                size INTEGER NOT NULL, sha256 TEXT NOT NULL DEFAULT '',
                state TEXT NOT NULL, reason TEXT NOT NULL DEFAULT '',
                created REAL NOT NULL, verified REAL NOT NULL DEFAULT 0,
                error TEXT NOT NULL DEFAULT '',
                tier INTEGER NOT NULL DEFAULT 0, score REAL NOT NULL DEFAULT 0,
                tokens INTEGER NOT NULL DEFAULT 0, last_active REAL NOT NULL DEFAULT 0,
                write_s REAL NOT NULL DEFAULT 0,
                stored INTEGER NOT NULL DEFAULT 0, codec TEXT NOT NULL DEFAULT '',
                codec_laps INTEGER NOT NULL DEFAULT 0)""")
            # t2728: migracao de ledger anterior (a coluna `tier` e' a que decide de onde
            # promover; `score` e' o valor da t2724 capturado no demote).
            # t2734: `stored` (bytes no disco do nivel) e `codec` (tag do envelope frio);
            # `stored = 0` em linha antiga significa "igual a `size`" (copia crua).
            colunas = {row[1] for row in db.execute("PRAGMA table_info(generations)")}
            for nome, ddl in (("tier", "INTEGER NOT NULL DEFAULT 0"),
                              ("score", "REAL NOT NULL DEFAULT 0"),
                              ("tokens", "INTEGER NOT NULL DEFAULT 0"),
                              ("last_active", "REAL NOT NULL DEFAULT 0"),
                              ("write_s", "REAL NOT NULL DEFAULT 0"),
                              ("stored", "INTEGER NOT NULL DEFAULT 0"),
                              ("codec", "TEXT NOT NULL DEFAULT ''"),
                              # t2741/t2738 #1: voltas de codec que os bytes DESTA geracao
                              # ja' pagaram (0 = copia crua ou corte sem codec).
                              ("codec_laps", "INTEGER NOT NULL DEFAULT 0")):
                if nome not in colunas:
                    db.execute("ALTER TABLE generations ADD COLUMN %s %s" % (nome, ddl))
            db.execute("CREATE INDEX IF NOT EXISTS generations_hot ON generations(hot_name)")
            db.execute("CREATE INDEX IF NOT EXISTS generations_tier ON generations(tier)")
            try:
                yield db
            except BaseException:
                db.rollback()
                raise
            else:
                db.commit()
        finally:
            db.close()

    def _fail(self, action: str, exc: BaseException) -> None:
        self.last_error = f"{action}: {type(exc).__name__}: {exc}"
        self.failures += 1
        log.warning("vaultcold: %s falhou (%s); cofre segue com o unlink()", action,
                    self.last_error)

    def _row(self, generation: str) -> dict | None:
        try:
            with self._db() as db:
                row = db.execute("SELECT * FROM generations WHERE generation=?",
                                 (str(generation),)).fetchone()
            return dict(row) if row else None
        except (sqlite3.Error, OSError) as exc:
            self._fail("read", exc)
            return None

    def _ledger_exists(self) -> bool:
        return bool(self.active() and self.ledger is not None and self.ledger.exists())

    def _row_for_hot(self, hot_name: str) -> dict | None:
        if not self._ledger_exists():
            return None
        try:
            with self._db() as db:
                row = db.execute(
                    "SELECT * FROM generations WHERE hot_name=? AND state IN (?,?) "
                    "ORDER BY created DESC LIMIT 1", (str(hot_name), COPYING, READY)).fetchone()
            return dict(row) if row else None
        except (sqlite3.Error, OSError) as exc:
            self._fail("read", exc)
            return None

    def _rows(self, state: str = READY) -> list[dict]:
        if not self._ledger_exists():
            return []
        try:
            with self._db() as db:
                return [dict(r) for r in db.execute(
                    "SELECT * FROM generations WHERE state=? ORDER BY created",
                    (state,)).fetchall()]
        except (sqlite3.Error, OSError) as exc:
            self._fail("read", exc)
            return []

    @staticmethod
    def _ref(row: dict) -> dict:
        return {"generation": row["generation"], "file": MEMBER, "size": int(row["size"]),
                "sha256": row["sha256"] or "", "hot": row["hot_name"],
                "sid": row["sid"], "state": row["state"],
                # t2734: bytes realmente gravados no nivel e a tag do codec do envelope.
                "stored": int(row.get("stored") or 0) or int(row["size"]),
                "codec": str(row.get("codec") or CODEC_NONE),
                # t2728: o nivel viaja no `v4_cold` — o score da t2724 usa o custo de volta
                # DAQUELE nivel (SSD e tank nao custam o mesmo) e o `/stats` fecha por nivel.
                "tier": int(row.get("tier") or 0),
                # t2741: voltas de codec da geracao (0 com `codec: none`, inclusive o corte
                # de checkpoints, que e' copia de bytes).
                "codec_laps": int(row.get("codec_laps") or 0)}

    # -- superficie consultada pelo cofre ------------------------------
    def owns(self, name: str) -> bool:
        """True se o nome quente pertence a uma geracao fria (viva ou em copia).

        `snapshots.missing_snapshot` consulta `owns` antes de olhar os diretorios quentes:
        um arquivo demovido **nao** esta' ausente, so' mudou de tier.
        """
        if not self.active() or not isinstance(name, str) or not name:
            return False
        return self._row_for_hot(name) is not None

    def missing(self, name: str) -> bool:
        """Contrato de `snapshots.missing_snapshot`: True = nao existe (nem quente, nem frio)."""
        return not self.owns(name)

    # -- demote --------------------------------------------------------
    def demote(self, rec: Any, path: Path | None, reason: str, *,
               keep_hot: bool = False) -> dict | str | None:
        """Reserva a copia do snapshot para o frio.

        * dict  -> geracao ja' pronta: o chamador pode liberar o tmpfs **agora**;
        * `DEFERRED` -> copia em voo: o chamador **nao** apaga o arquivo quente;
        * None  -> nao demove (flag off, privado, arquivo ausente, prioridade abaixo do
          limiar, sem teto/espaco): cai no `unlink()` de hoje.

        `keep_hot` (t2716, `write_through`): a copia nasce **antes** da pressao e o arquivo
        quente **fica** — a duplicata e' contabilizada em `protected_copy_fraction` e a
        eviccao que chegar depois acha a geracao `ready` (libera o tmpfs sem copiar).
        """
        if not self.active():
            return None
        sid = str(getattr(rec, "session_id", "") or "")
        if not sid or path is None:
            return None
        if bool(getattr(rec, "no_kv_persist", False)):
            return None                      # KV privado nunca vai para o disco
        if self.offload_min_priority > 0:
            prioridade = session_priority(rec, float(self.clock()))
            if prioridade < self.offload_min_priority:
                # t2716/P4: abaixo do limiar, `unlink()` (o frio guarda quem volta).
                self.priority_refusals += 1
                log.debug("vaultcold: %s com prioridade %d < %d nao vai ao frio",
                          sid, prioridade, self.offload_min_priority)
                return None
        hot_name = Path(path).name
        existing = self._row_for_hot(hot_name)
        if existing is not None:
            if existing["state"] == READY:
                return self._ref(existing)   # copia da varredura anterior: so' liberar
            return DEFERRED                  # copia em voo
        try:
            size = int(Path(path).stat().st_size)
        except OSError:
            return None
        if size <= 0:
            return None
        # t2728: uma sessao maior que o teto do nivel 0 ainda pode caber num nivel mais frio
        # (o SSD tem 20 GiB de quota e o tank 96 GiB); so' recusa se nenhum nivel a aceita.
        if self.levels and all(n.cap_bytes > 0 and size > n.cap_bytes for n in self.levels):
            return None
        # t2749: GATE DE FILA. O teto de reservas em voo e' o numero que impede a fila de
        # crescer contra o tmpfs: acima dele a eviccao cai no `unlink()` de hoje (perder a
        # sessao e' o comportamento nominal sob pressao; enfileirar sem limite nao e').
        if self.max_inflight > 0 and len(self._inflight) >= self.max_inflight:
            self.inflight_refusals += 1
            log.info("vaultcold: fila de escrita no teto (%d em voo, max_inflight=%d); "
                     "%s cai no unlink()", len(self._inflight), self.max_inflight, sid)
            return None
        # t2728: o nivel de destino e' decidido AQUI (piso/teto) e a copia vai para ele; se
        # ele estiver no teto e houver um nivel mais frio com espaco, a thread de I/O desce
        # a geracao de MENOR score antes de escrever (`descend`). A copia NOVA entra na
        # comparacao: se ela for a de menor valor, quem desce e' ela (vai direto ao nivel
        # mais frio) em vez de empurrar uma geracao que vale mais.
        score = self._score_of(rec, now=float(self.clock()))
        tier, descend = self._pick_write_level(size)
        if tier is not None and descend:
            pior = self._lowest_score(tier)
            if pior is None or score <= pior:
                mais_frio = self._deeper_with_room(tier, size)
                if mais_frio is not None:
                    tier, descend = mais_frio, False
        if tier is None:
            self.write_refusals += 1
            log.info("vaultcold: nenhum nivel com espaco para %d bytes; %s cai no unlink()",
                     size, sid)
            return None
        generation = "v1-%s" % uuid.uuid4().hex
        now = float(self.clock())
        try:
            with self._db() as db:
                db.execute("INSERT INTO generations(generation,hot_name,sid,size,sha256,state,"
                           "reason,created,tier,score,tokens,last_active) "
                           "VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                           (generation, hot_name, sid, size, "", COPYING, str(reason), now,
                            int(tier), float(score), int(_int_of(rec, "tokens")),
                            float(_float_of(rec, "last_active_at"))))
        except (sqlite3.Error, OSError) as exc:
            self._fail("claim", exc)
            return None
        with self._lock:
            self._inflight[generation] = {"sid": sid, "hot": hot_name, "size": size,
                                          "reason": str(reason), "keep_hot": bool(keep_hot),
                                          "tier": int(tier)}
            self._note_inflight()
            self._add_pending(tier, size)
            self._busy_gens.add(generation)
        self._submit("demote", {"generation": generation, "source": str(path), "sid": sid,
                                "hot": hot_name, "size": size, "reason": str(reason),
                                "keep_hot": bool(keep_hot), "tier": int(tier),
                                "descend": bool(descend),
                                # t2741: voltas de codec que ESTE estado ja' pagou (o
                                # `promote` grava o decodificado no quente com o numero da
                                # geracao). A nova geracao e' `laps + 1` se o codec rodar.
                                "laps": int(getattr(rec, "v4_codec_laps", 0) or 0)},
                     IO_WRITE)
        return DEFERRED

    def _score_of(self, rec: Any, now: float) -> float:
        """Valor da sessao para a **descida** entre niveis (t2728 + t2724).

        Com a politica de valor ligada, o numero e' o score da t2724 (prefill-segundos por
        byte); sem ela, cai na prioridade da t2716 (`session_priority`, 0-100). Nunca
        levanta: uma politica quebrada nao pode impedir o cofre de guardar o KV.
        """
        fn = self.score_fn
        if fn is not None:
            try:
                return float(fn(rec, now))
            except Exception:                 # noqa: BLE001 - score e' ganho, nao requisito
                log.debug("vaultcold: score_fn falhou (%s); usando a prioridade da t2716",
                          type(fn).__name__)
        try:
            return float(session_priority(rec, now))
        except Exception:                     # noqa: BLE001 - sem numero, valor minimo
            return 0.0

    def _room_for(self, size: int, tier: int | None = None) -> bool:
        """Ha' espaco para `size` no nivel (default 0), liberando **duplicatas** antes?

        `protected_copy_fraction` = quanto do teto as copias duplicadas (sessao tambem
        quente) podem ocupar a frente das copias unicas (t2716 #4). Sob pressao as
        duplicatas saem antes (a sessao continua quente); se ainda faltar, o chamador cai no
        `unlink()` — ou, com a cascata (t2728), a copia desce de nivel.
        """
        nivel = self._level(0 if tier is None else tier)
        if nivel is None:
            return False
        if self._cap_room(nivel, size):
            return True
        self.expire()
        if self._cap_room(nivel, size):
            return True
        if nivel.cap_bytes > 0:
            need = (self._bytes_used(nivel.index) + self._pending_of(nivel.index) + int(size)
                    - nivel.cap_bytes)
            self._reclaim_duplicates(need, tier=nivel.index)
        return self._cap_room(nivel, size)

    def _hot_bytes_by_name(self) -> dict[str, int]:
        """Bytes dos arquivos quentes que tem gemeo frio (`stat` no tmpfs, por geracao)."""
        out: dict[str, int] = {}
        if self.hot_dir is None:
            return out
        for row in self._rows(READY):
            hot = self.hot_dir / str(row["hot_name"])
            try:
                st = hot.stat()
            except OSError:
                continue
            if st.st_size > 0:
                out[str(row["generation"])] = int(st.st_size)
        return out

    def _dup_rows(self, tier: int | None = None) -> list[tuple[dict, int]]:
        """Geracoes que sao **duplicata** (o snapshot tambem esta' no tmpfs), antigas antes."""
        twins = self._hot_bytes_by_name()
        by_gen = {str(r["generation"]): r for r in self._rows(READY)
                  if tier is None or int(r.get("tier") or 0) == int(tier)}
        return [(by_gen[g], size) for g, size in twins.items() if g in by_gen]

    def _dup_bytes(self, tier: int | None = None) -> int:
        return sum(size for _row, size in self._dup_rows(tier))

    def _reclaim_duplicates(self, need: int, tier: int | None = None) -> int:
        """Apaga duplicatas ate' liberar `need` bytes (respeita `protected_copy_fraction`)."""
        nivel = self._level(0 if tier is None else tier)
        if need <= 0 or nivel is None or nivel.cap_bytes <= 0:
            return 0
        floor = int(self.protected_copy_fraction * nivel.cap_bytes)
        dup = self._dup_bytes(nivel.index)
        freed = 0
        for row, size in self._dup_rows(nivel.index):
            if freed >= need:
                break
            if dup - freed - size < floor:
                break                        # a fracao protegida fica
            self.drop({"generation": row["generation"]})
            freed += size
        if freed:
            self.dup_reclaimed += freed
            log.info("vaultcold: %d bytes de duplicata liberados para a copia nova",
                     freed)
        return freed

    # -- cascata (t2728) -----------------------------------------------
    def _lowest_score(self, tier: int) -> float | None:
        """Score da geracao de MENOR valor no nivel (`None` = nivel vazio)."""
        try:
            with self._db() as db:
                row = db.execute("SELECT MIN(score) AS s FROM generations WHERE state=? "
                                 "AND tier=?", (READY, int(tier))).fetchone()
        except (sqlite3.Error, OSError) as exc:
            self._fail("lowest_score", exc)
            return None
        valor = row["s"] if row is not None else None
        return None if valor is None else float(valor)

    def _deeper_with_room(self, tier: int, size: int) -> int | None:
        """Primeiro nivel mais frio que aceita `size` bytes (piso + teto)."""
        for nivel in self.levels[int(tier) + 1:]:
            if self._cap_room(nivel, size):
                return nivel.index
        return None

    def _busy_snapshot(self) -> set[str]:
        """Geracoes com I/O em voo: a descida nunca move uma delas."""
        with self._lock:
            return set(self._busy_gens) | set(self._inflight) | set(self._prefetching)

    def _locate(self, row: dict) -> tuple[int, Path] | None:
        """Onde a geracao esta' de verdade: `(nivel, diretorio)`.

        O ledger manda (`tier`); se o diretorio nao esta' la' (config mudou, descida
        interrompida por restart), varre os niveis antes de desistir. Devolve `None` quando
        a geracao nao existe em nivel nenhum (quem chama decide quarentena/descarte).
        """
        generation = str(row.get("generation") or "")
        if not generation:
            return None
        mandado = self._level(row.get("tier"))
        if mandado is not None and (mandado.dir / generation / MEMBER).exists():
            return mandado.index, mandado.dir / generation
        for nivel in self.levels:
            if (nivel.dir / generation / MEMBER).exists():
                if mandado is None or nivel.index != mandado.index:
                    try:
                        with self._db() as db:
                            db.execute("UPDATE generations SET tier=? WHERE generation=?",
                                       (int(nivel.index), generation))
                    except (sqlite3.Error, OSError) as exc:
                        self._fail("retier", exc)
                return nivel.index, nivel.dir / generation
        return None

    def _descend(self, from_tier: int, need: int) -> int:
        """Desce geracoes do nivel `from_tier` ao seguinte ate' liberar `need` bytes.

        Criterio do brief: a de **menor score** desce primeiro (score da t2724 capturado no
        `demote`; empate = mais antiga). A copia e' **crua** — `state.bin` + `manifest.json`
        byte a byte, sem decodificar e sem novo sha256 (a geracao e' imutavel) —, publicada
        por `os.replace` de um staging no filesystem de destino e so' entao o ledger troca o
        `tier` e a origem sai. Nenhuma geracao com I/O em voo e' movida.
        """
        origem = self._level(from_tier)
        destino = self._level(int(from_tier) + 1)
        if origem is None or destino is None or need <= 0:
            return 0
        if self._floor_blocks(destino, 0):
            self.floor_refusals += 1
            log.info("vaultcold: descida para o nivel %d recusada pelo piso (%d bytes livres)",
                     destino.index, destino.min_free_bytes)
            return 0
        ocupadas = self._busy_snapshot()
        candidatas = [row for row in self._rows(READY)
                      if int(row.get("tier") or 0) == int(from_tier)
                      and str(row["generation"]) not in ocupadas]
        candidatas.sort(key=lambda row: (float(row.get("score") or 0.0),
                                         float(row.get("created") or 0.0),
                                         str(row["generation"])))
        livre = 0
        for row in candidatas:
            if livre >= need:
                break
            size = int(row["size"])
            if not self._cap_room(destino, self._physical(row)):
                break                        # nivel mais frio cheio: nao ha' para onde descer
            iniciado = time.monotonic()
            if self._move_level(row, origem, destino):
                self.descent_time_s += max(0.0, time.monotonic() - iniciado)
                livre += size
                self.descents += 1
                self.descent_bytes += size
                self._descended_out[origem.index] = self._descended_out.get(origem.index, 0) + size
                self._descended_in[destino.index] = self._descended_in.get(destino.index, 0) + size
        if livre:
            log.info("vaultcold: %d bytes desceram do nivel %d ao %d (%d geracao(oes))",
                     livre, origem.index, destino.index, self.descents)
        return livre

    def _move_level(self, row: dict, origem: ColdLevel, destino: ColdLevel) -> bool:
        """Copia CRUA de uma geracao entre niveis (sem decodificar, sem novo digest)."""
        generation = str(row["generation"])
        size = self._physical(row)          # bytes no disco (envelope, se codado)
        src = origem.dir / generation
        stage = destino.dir / (".stage-" + generation)
        final = destino.dir / generation
        try:
            stage.mkdir(parents=True, exist_ok=True)
            _copy_raw(src / MEMBER, stage / MEMBER)
            copiado = int((stage / MEMBER).stat().st_size)
            if copiado != size:
                raise OSError("tamanho na descida %d != ledger %d" % (copiado, size))
            if (src / MANIFEST).exists():
                # Copia crua: o manifesto vai byte a byte (mesmo `created`/`format`).
                _copy_raw(src / MANIFEST, stage / MANIFEST)
            final.parent.mkdir(parents=True, exist_ok=True)
            if final.exists():
                _rmtree(final)               # resto de uma descida interrompida
            os.replace(stage, final)
            # Metadados por ULTIMO: o ledger so' aponta para o nivel novo depois de o
            # diretorio estar publicado la' (a invariante e' "nunca perder a geracao").
            with self._db() as db:
                db.execute("UPDATE generations SET tier=? WHERE generation=?",
                           (int(destino.index), generation))
            _rmtree(src)
            return True
        except Exception as exc:              # noqa: BLE001 - descida e' otimizacao
            self.descent_failures += 1
            self._fail("descend", exc)
            _rmtree(stage)
            return False

    def _encode(self, source, target) -> dict | None:
        """Grava o envelope `KVQC` em `target`; `None` = cai na copia crua (nunca levanta).

        A recusa e' **normal**: blob de engine que nao e' estado de sequencia v4, linha que
        nao e' q8_0, V transposto, geometria que nao fecha `dim`... O brief e' explicito em
        manter o caminho de hoje como rollback, entao qualquer uma dessas vira copia crua e
        o contador `codec_fallbacks` diz quantas vezes aconteceu.
        """
        try:
            info = _coldcodec.encode_file(
                source, target, codec=self.codec, dim=self.codec_dim,
                seed=self.codec_seed, purpose=0,
                first_n=self.codec_first_n, last_n=self.codec_last_n,
                recurrent=self.codec_recurrent, verbatim_blocks=self.codec_verbatim_blocks,
                keep_checkpoints=self.codec_checkpoints,
                log=log)
        except _coldcodec.CodecNoBackend as exc:
            # t2786: chave ligada sem backend neste host. A sessao nao se perde (copia crua),
            # mas o motivo tem contador e linha de ERROR proprios — antes era um WARNING do
            # `encode_file`, um `codec_fallbacks` generico e `/stats` dizendo `bf16`.
            self.codec_refusals += 1
            self.codec_fallbacks += 1
            self.codec_no_backend += 1
            log.error("vaultcold: codec %s/%s SEM BACKEND neste host (%s); copia crua de "
                      "%s — instale numpy ou leve o kernel nativo (t2786)",
                      self.codec, self.codec_recurrent, exc, Path(source).name)
            return None
        except (_coldcodec.CodecRefused, _blobv4.BlobError) as exc:
            self.codec_refusals += 1
            self.codec_fallbacks += 1
            log.info("vaultcold: codec %s recusou %s (%s); copia crua", self.codec,
                     Path(source).name, exc)
            return None
        except OSError as exc:
            self.codec_refusals += 1
            self.codec_fallbacks += 1
            self._fail("codec", exc)
            return None
        return info

    @property
    def envelope(self) -> bool:
        """True quando o membro frio e' um envelope `KVQC` (codado ou **cru**, t2759).

        `codec: none` sozinho continua copia crua (caminho de hoje). O envelope existe
        quando as linhas sao recomprimidas (`codec: tq*`) ou quando outra parte do estado
        pede codigo/corte: `codec_recurrent: bf16` (envelope cru, codec id 0) ou
        `codec_checkpoints` diferente de `all` com codec ligado.
        """
        return (self.codec != CODEC_NONE
                or self.codec_recurrent != _coldcodec.RECURRENT_NONE)

    def _trim(self, source, target) -> dict | None:
        """t2741: corta os checkpoints de contexto **sem codec** (`trim_checkpoints`).

        O apendice `SCKP` do estado v4 e' uma lista de bytes: reter o de maior `pos_max`
        reescreve o `count` e copia o resto literalmente (t2738 §2.2). E' o corte escolhido
        pelo dono quando `codec: none` (o `tq3` compoe erro a partir da 4a volta). Recusa =
        copia crua inteira (a sessao nunca se perde por causa do corte).
        """
        try:
            info = _coldcodec.trim_checkpoints(source, target,
                                               keep=self.codec_checkpoints)
        except (_coldcodec.CodecRefused, _blobv4.BlobError) as exc:
            self.trim_refusals += 1
            log.info("vaultcold: corte de checkpoints recusou %s (%s); copia crua",
                     Path(source).name, exc)
            return None
        except OSError as exc:
            self.trim_refusals += 1
            self._fail("trim", exc)
            return None
        self.trim_writes += 1
        self.codec_checkpoints_dropped += int(info.get("checkpoints_dropped") or 0)
        self.codec_checkpoint_bytes_dropped += int(info.get("checkpoint_bytes_dropped") or 0)
        return info

    @staticmethod
    def _physical(row: dict) -> int:
        """Bytes que a geracao ocupa **no frio**: o envelope quando ha' codec (`stored`).

        t2738: com o codec o arquivo do membro nao tem o tamanho do estado reconstruido;
        contabilidade de espaco e conferencia de copia tem de usar o que esta' no disco.
        """
        return int(row.get("stored") or 0) or int(row.get("size") or 0)

    def _codec_of_row(self, row: dict, src=None) -> tuple:
        """`(codec, stored, coded)` de uma linha do ledger (`stored=0` = copia crua antiga).

        t2759: o envelope **cru** tem tag `none` no ledger (nao ha' codec de linhas), entao a
        unica prova de que o membro e' envelope e' o magic no proprio arquivo. `src` e' o
        membro frio; sem ele vale so' a tag (compatibilidade com as linhas antigas).
        """
        size = int(row.get("size") or 0)
        codec = str(row.get("codec") or CODEC_NONE)
        stored = int(row.get("stored") or 0) or size
        coded = codec != CODEC_NONE
        if not coded and src is not None and _coldcodec.is_envelope(src):
            coded = True
        return codec, stored, coded

    def _copy(self, job: dict) -> None:
        generation, source = job["generation"], Path(job["source"])
        iniciado = time.monotonic()
        nivel = self._target_level(job)
        if nivel is None:
            self.write_refusals += 1
            self._finish(generation, ok=False, error="sem espaco no frio",
                         sid=job.get("sid"), hot=job.get("hot"),
                         reason=job.get("reason"), size=int(job.get("size") or 0))
            return
        stage = nivel.dir / (".stage-" + generation)
        try:
            stage.mkdir(parents=True, exist_ok=True)
            target = stage / MEMBER
            # t2720 (#2 do brief `t-pool-admissao-p3`): o sha256 nasce **durante** a copia,
            # como o `promote`/prefetch ja' faziam. A t2716 mediu a segunda leitura do
            # verify (`_sha256` depois do `os.replace`) em ~12 s dos 14 s de demote de um
            # blob de 3,4 GiB; hashear o stream que ja' esta' passando custa ~0 e deixa o
            # digest guardado para a promocao comparar. `verify_async: false` continua
            # desligando o digest (e, com ele, a comparacao na promocao).
            sha = ""
            stored = 0
            codec_info = None
            trim_info = None
            codec = CODEC_NONE
            if self.envelope:
                # t2734/P2: o frio guarda um envelope `KVQC` (linhas q8_0 recomprimidas,
                # resto byte a byte). Recusa do codec (blob que nao e' v4, tipo != q8_0, v
                # transposto, geometria que nao fecha) cai na copia crua: a sessao nunca se
                # perde por causa do codec, e o `codec_fallbacks` conta a ocorrencia.
                # t2759: com `codec: none` + `codec_recurrent: bf16` o envelope e' **cru**
                # (codec id 0): as linhas atravessam verbatim e so' o recorrente encolhe.
                codec_info = self._encode(source, target)
                if codec_info is not None:
                    codec = str(codec_info["codec"])
                    stored = int(target.stat().st_size)
                    sha = str(codec_info.get("src_sha256") or "")
                    self.codec_writes += 1
                    self.codec_bytes_in += int(codec_info.get("src_size") or 0)
                    self.codec_bytes_out += int(codec_info.get("dst_size") or 0)
                    self.codec_recurrent_bytes_in += int(codec_info.get("recurrent_bytes_in")
                                                         or 0)
                    self.codec_recurrent_bytes_out += int(codec_info.get("recurrent_bytes_out")
                                                          or 0)
                    self.codec_checkpoints_dropped += int(
                        codec_info.get("checkpoints_dropped") or 0)
                    self.codec_checkpoint_bytes_dropped += int(
                        codec_info.get("checkpoint_bytes_dropped") or 0)
            if codec_info is None and self.codec == CODEC_NONE and (
                    self.codec_checkpoints != _coldcodec.CKPT_KEEP_ALL):
                # t2741: corte de checkpoints na copia CRUA (sem envelope, sem codec):
                # 485,6 -> 340,0 MB no 35B sem mudar um byte do estado.
                trim_info = self._trim(source, target)
            if codec_info is None and trim_info is None:
                if self.verify_async:
                    sha = _copy_hashing(source, target)
                else:
                    with open(source, "rb") as src, open(target, "wb") as dst:
                        shutil.copyfileobj(src, dst, length=4 * 1024 * 1024)
                        dst.flush()
                        os.fsync(dst.fileno())
                stored = int(target.stat().st_size)
            if trim_info is not None:
                stored = int(target.stat().st_size)
            size = stored if (codec_info is not None or trim_info is not None) \
                else int(job["size"])
            # t2738: com `codec_checkpoints: last` o estado reconstruido e' **menor** que a
            # origem (as entradas `SCKP` descartadas nao viajam): o tamanho logico da geracao
            # (o que a promocao reconstroi no quente) e' o `restore_size` do envelope. Sem
            # ele, o `promote` recusaria por tamanho e mandaria a geracao para quarentena.
            logical = (int(codec_info.get("restore_size") or size)
                       if codec_info is not None else int(size))
            if trim_info is not None:
                # o digest e' o do ARQUIVO cortado (o que a promocao reconstroi): o da origem
                # nao serviria de invariante para um blob que sai menor.
                sha = str(trim_info.get("sha256") or "")
                logical = int(size)
            if int(target.stat().st_size) != int(size):
                raise OSError("tamanho copiado %d != esperado %d"
                              % (int(target.stat().st_size), int(size)))
            if self.verify_reread and sha and codec_info is None:
                # t2720: a verificacao INDEPENDENTE de antes, atras da flag (rollback de quem
                # nao aceita confiar no stream). Roda no arquivo de STAGING, depois do `fsync`
                # e antes da publicacao: divergencia nao vira geracao `ready`, e a falha cai no
                # mesmo desfecho de qualquer copia ruim (o quente fica, nada e' publicado).
                # Com codec a releitura nao compara nada: o digest do ledger e' o da
                # **origem** e o envelope e' lossy — a integridade do envelope e' conferida
                # pelo trailer do proprio codec na `decode_file` (promocao).
                relido = _sha256(target)
                if relido != sha:
                    self.reread_mismatches += 1
                    raise OSError("sha256 divergente na releitura do frio")
            manifest = {"generation": generation, "member": MEMBER, "stored": stored,
                        "size": int(logical), "codec": codec,
                        "sid": job["sid"], "hot": job["hot"], "reason": job["reason"],
                        "created": float(self.clock()), "format": "vault-v4/1"}
            if codec_info is not None:
                manifest["codec_laps"] = int(job.get("laps") or 0) + 1
                manifest["codec_info"] = {k: codec_info[k] for k in
                                          ("bits", "dim", "seed", "first_n", "last_n",
                                           "ends_rule", "coded_vectors", "vectors",
                                           "verbatim_rows", "ratio", "layout_hash",
                                           "recurrent", "recurrent_bytes_in",
                                           "recurrent_bytes_out", "recurrent_copies",
                                           "checkpoints", "draft_bytes", "verbatim_blocks",
                                           "checkpoints_source", "checkpoints_dropped",
                                           "checkpoint_bytes_dropped", "keep_checkpoints",
                                           "restore_size", "raw")
                                          if k in codec_info}
            if trim_info is not None:
                # t2741: o corte sem codec tambem viaja no manifesto (auditoria do frio sem
                # abrir o arquivo: quantos checkpoints a origem tinha e quantos ficaram).
                manifest["trim"] = {k: trim_info[k] for k in
                                    ("keep", "src_size", "dst_size", "checkpoints",
                                     "checkpoints_source", "checkpoints_dropped",
                                     "checkpoint_bytes_dropped", "checkpoint_pos_max")
                                    if k in trim_info}
            with open(stage / MANIFEST, "w", encoding="utf-8") as fh:
                json.dump(manifest, fh, sort_keys=True)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(stage, nivel.dir / generation)    # publicacao atomica do diretorio
            with self._db() as db:
                db.execute("UPDATE generations SET state=?, size=?, stored=?, codec=?, "
                           "tier=?, codec_laps=? WHERE generation=?",
                           (READY, int(logical), int(stored), codec, int(nivel.index),
                            int(job.get("laps") or 0) + (1 if codec_info is not None else 0),
                            generation))
            with self._db() as db:
                db.execute("UPDATE generations SET sha256=?, verified=? WHERE generation=?",
                           (sha, float(self.clock()), generation))
            decorrido = max(1e-6, time.monotonic() - iniciado)
            write_s = float(decorrido)
            self._observe_cost(self._write_mbps, nivel.index,
                               (size / decorrido) / (1024 * 1024))
            self._level_writes[nivel.index] = self._level_writes.get(nivel.index, 0) + 1
            with self._lock:
                info = self._inflight.pop(generation, None)
                self._add_pending(int((info or {}).get("tier", nivel.index)), -int(job["size"]))
                self._busy_gens.discard(generation)
            with self._db() as db:
                db.execute("UPDATE generations SET write_s=? WHERE generation=?",
                           (write_s, generation))
            self.demotions += 1
            ref = {"generation": generation, "file": MEMBER, "size": int(logical),
                   "sha256": sha, "hot": job["hot"], "sid": job["sid"], "state": READY,
                   "reason": job["reason"], "bytes": int(logical), "stored": stored,
                   "codec": codec, "tier": int(nivel.index),
                   # t2741: as voltas de codec viajam com a referencia (o `promote` devolve
                   # ao `rec.v4_codec_laps` para o proximo `demote` contar a volta certa).
                   "codec_laps": int(job.get("laps") or 0)
                                 + (1 if codec_info is not None else 0)}
            with self._lock:
                self._done.append({"ok": True, "ref": ref, "sid": job["sid"],
                                   "hot": job["hot"], "reason": job["reason"],
                                   "keep_hot": bool(job.get("keep_hot")),
                                   "size": int(job["size"])})
            log.info("vaultcold: %s demovida para %s no nivel %d (%d bytes, %s)%s",
                     job["sid"], generation, nivel.index, int(job["size"]), job["reason"],
                     " [write-through: quente fica]" if job.get("keep_hot") else "")
        except Exception as exc:                  # noqa: BLE001 - falha vira fallback
            self._fail("copy", exc)
            self._finish(job["generation"], ok=False, error=str(exc),
                         sid=job["sid"], hot=job["hot"], reason=job["reason"],
                         size=int(job["size"]))
            shutil.rmtree(stage, ignore_errors=True)

    def _target_level(self, job: dict) -> ColdLevel | None:
        """Nivel onde a copia vai ser publicada (descendo antes, se reservado assim).

        A reserva do `demote` e' otimista: aqui, na thread de I/O, o piso e o teto sao
        conferidos de novo. Se o nivel reservado nao aceita mais (free caiu, outra copia
        ocupou a vaga), tenta o resto da cascata e, no limite, recusa o job — o quente fica
        e o scheduler cai no `unlink()` da varredura seguinte (nunca "apagar o que nao esta'
        no frio").
        """
        size = int(job.get("size") or 0)
        reservado = self._level(job.get("tier"))
        if reservado is not None and job.get("descend"):
            self._descend(reservado.index, size)
        if reservado is not None and self._cap_room(reservado, size, extra_pending=-size):
            return reservado
        tier, descend = self._pick_write_level(size)
        if tier is None:
            return None
        if descend:
            self._descend(tier, size)
            if not self._cap_room(self.levels[tier], size):
                return None
        novo = self.levels[tier]
        if reservado is not None and novo.index != reservado.index:
            with self._lock:
                self._add_pending(reservado.index, -size)
                self._add_pending(novo.index, size)
                info = self._inflight.get(str(job.get("generation") or ""))
                if isinstance(info, dict):
                    info["tier"] = int(novo.index)
            try:
                with self._db() as db:
                    db.execute("UPDATE generations SET tier=? WHERE generation=?",
                               (int(novo.index), str(job.get("generation") or "")))
            except (sqlite3.Error, OSError) as exc:
                self._fail("retier", exc)
        return novo

    def _finish(self, generation: str, *, ok: bool, error: str = "", **extra) -> None:
        """Marca a geracao como falha e reporta (o quente continua onde estava)."""
        try:
            with self._db() as db:
                db.execute("UPDATE generations SET state=?, error=? WHERE generation=?",
                           (FAILED, error[:500], generation))
        except (sqlite3.Error, OSError) as exc:
            self._fail("mark_failed", exc)
        with self._lock:
            info = self._inflight.pop(generation, None)
            self._busy_gens.discard(generation)
        if info is not None:
            with self._lock:
                self._add_pending(int((info or {}).get("tier") or 0),
                                  -int(info.get("size") or 0))
        with self._lock:
            self._done.append({"ok": False, "ref": None, "error": error,
                               "generation": generation,
                               "keep_hot": bool((info or {}).get("keep_hot")),
                               "sid": extra.get("sid") or (info or {}).get("sid", ""),
                               "hot": extra.get("hot") or (info or {}).get("hot", ""),
                               "reason": extra.get("reason") or (info or {}).get("reason", ""),
                               "size": int(extra.get("size") or (info or {}).get("size") or 0)})

    def drain(self) -> list[dict]:
        """Conclusoes pendentes desde a ultima drenagem (chamado pelo `sweep_vault`)."""
        with self._lock:
            done, self._done = self._done, []
        return done

    # -- prefetch (t2716 #5) -------------------------------------------
    def prefetch(self, rec: Any, trigger: str = "enqueue") -> bool:
        """Enfileira a leitura da geracao fria (gatilho `enqueue` ou `wait`).

        O análogo do `disk_prefetch_num_reqs` do TRT-LLM: a copia (13 s para 3,4 GiB na
        t2501) cabe dentro da espera que a fila ja' impoe. Nada e' materializado como
        snapshot do cofre (`v4_snapshot` continua `None`): o arquivo adiantado e' consumido
        pelo `promote()` do despacho via `os.replace`.

        t2749: `trigger` separa os dois gatilhos. `enqueue` (default, t2716) dispara em TODO
        enfileiramento; `wait` e' o disparo por **espera real** (`prefetch_on_wait`), que so'
        acontece quando o pedido passou `prefetch_wait_s` na fila. O contador por gatilho vai
        no `/stats` (a pergunta "o adiantamento estava certo?" precisa dos dois numeros).
        """
        if not self.active() or self.hot_dir is None:
            return False
        ref = getattr(rec, "v4_cold", None)
        if not isinstance(ref, dict) or not ref.get("generation"):
            return False
        if getattr(rec, "v4_snapshot", None) is not None:
            return False                     # ja' esta' quente: nada a adiantar
        if bool(getattr(rec, "no_kv_persist", False)):
            return False
        generation = str(ref["generation"])
        with self._lock:
            if generation in self._prefetched or generation in self._prefetching:
                return False
            self._prefetching.add(generation)
        self.prefetch_requests += 1
        self.prefetch_by_trigger[str(trigger or "enqueue")] = (
            self.prefetch_by_trigger.get(str(trigger or "enqueue"), 0) + 1)
        self._submit("prefetch", {"generation": generation,
                                  "sid": str(getattr(rec, "session_id", "") or ""),
                                  "hot": str(ref.get("hot") or "")}, IO_READ)
        return True

    def _prefetch_job(self, job: dict) -> None:
        """Copia a geracao fria para `<hot>/.prefetch-<generation>` (fora do caminho do cliente)."""
        generation = str(job.get("generation") or "")
        staged: Path | None = None
        try:
            row = self._row(generation)
            if row is None or row["state"] != READY or self.hot_dir is None:
                self.prefetch_misses += 1
                return
            size = int(row["size"])
            achado = self._locate(row)
            if achado is None:
                self.prefetch_misses += 1
                return
            src = achado[1] / MEMBER
            # t2759: o `src` entra na conta — o envelope cru nao tem tag propria no ledger
            codec, stored, coded = self._codec_of_row(row, src)
            if int(src.stat().st_size) != stored:
                self.prefetch_misses += 1
                return                       # o `promote` faz a quarentena (e' ele que le)
            self.hot_dir.mkdir(parents=True, exist_ok=True)
            staged = self.hot_dir / (PREFETCH_PREFIX + generation)
            if coded:
                # t2734: com codec, adiantar a leitura **e' decodificar** — que e' o trabalho
                # caro. O `promote` do despacho so' renomeia, igual ao prefetch sem codec.
                _coldcodec.decode_file(src, staged, expect_codec=codec, verify=True)
                if int(staged.stat().st_size) != size:
                    raise OSError("tamanho do prefetch (decodificado) diverge do ledger")
                with self._lock:
                    self._prefetched[generation] = {"path": str(staged), "size": size,
                                                    "sha256": "",
                                                    "at": float(self.clock())}
                return
            digest = hashlib.sha256()
            with open(src, "rb") as fh, open(staged, "wb") as out:
                while True:
                    chunk = fh.read(4 * 1024 * 1024)
                    if not chunk:
                        break
                    digest.update(chunk)
                    out.write(chunk)
                out.flush()
                os.fsync(out.fileno())
            if int(staged.stat().st_size) != size:
                raise OSError("tamanho do prefetch diverge do ledger")
            sha = digest.hexdigest()
            expected = row["sha256"] or ""
            if expected and sha != expected:
                raise OSError("sha256 divergente no prefetch")
            with self._lock:
                self._prefetched[generation] = {"path": str(staged), "size": size,
                                                "sha256": sha,
                                                "at": float(self.clock())}
        except Exception as exc:                  # noqa: BLE001 - prefetch nunca derruba nada
            self._fail("prefetch", exc)
            if staged is not None:
                try:
                    staged.unlink()
                except OSError:
                    pass
        finally:
            with self._lock:
                self._prefetching.discard(generation)

    def _take_prefetched(self, generation: str, size: int) -> dict | None:
        """Consome (e valida) o arquivo adiantado; `None` = o `promote` copia do frio."""
        with self._lock:
            pre = self._prefetched.pop(generation, None)
        if not isinstance(pre, dict):
            return None
        path = Path(str(pre.get("path") or ""))
        try:
            if int(pre.get("size") or 0) != int(size) or int(path.stat().st_size) != int(size):
                raise OSError("prefetch com tamanho inesperado")
        except OSError as exc:
            log.info("vaultcold: prefetch de %s descartado (%s); copia no despacho",
                     generation, type(exc).__name__)
            try:
                path.unlink()
            except OSError:
                pass
            return None
        return pre

    def _forget_prefetch(self, generation: str) -> None:
        with self._lock:
            pre = self._prefetched.pop(generation, None)
            self._prefetching.discard(generation)
        if isinstance(pre, dict):
            try:
                Path(str(pre.get("path") or "")).unlink()
            except OSError:
                pass

    # -- promote -------------------------------------------------------
    def promote(self, rec: Any) -> dict | None:
        """Materializa a copia fria no tmpfs (leitura **prioritaria**, t2716 #1).

        Verify O(1) (`stat` de tamanho) antes da copia e sha256 durante a copia contra o
        digest assincrono. Divergencia = quarentena + `None` (a sessao cai no prefill, nunca
        restaura bytes errados). Roda fora do event loop (`asyncio.to_thread` no chamador) e,
        com o pool de I/O, na prioridade de **leitura** — um restore nunca espera atras de
        uma escrita de eviccao. `keep_after_promote` decide se a geracao fria fica.
        """
        if not self.active() or self.hot_dir is None:
            return None
        ref = getattr(rec, "v4_cold", None)
        if not isinstance(ref, dict) or not ref.get("generation"):
            return None
        job = {"ref": dict(ref), "rec": rec, "result": None, "event": threading.Event(),
               "sid": str(getattr(rec, "session_id", "") or "")}
        # t2749: o relogio que o portao F3 le comeca AQUI (submit), nao no job: e' a espera do
        # cliente na fila de I/O somada a copia — o numero que a mediana do `demote` nunca viu.
        inicio_espera = time.monotonic()
        if not self._can_queue():
            return self._after_promote(job, self._promote_job(job),
                                       espera_s=time.monotonic() - inicio_espera)
        self._submit("promote", job, IO_READ)
        if not job["event"].wait(self.promote_timeout_s):
            self.promote_timeouts += 1
            self.last_error = "promote: timeout de %.1fs" % self.promote_timeout_s
            log.warning("vaultcold: promocao de %s nao terminou em %.1fs; sessao segue no "
                        "frio", job["sid"], self.promote_timeout_s)
            return None
        return self._after_promote(job, job["result"],
                                   espera_s=time.monotonic() - inicio_espera)

    def _after_promote(self, job: dict, resultado: dict | None,
                       espera_s: float | None = None) -> dict | None:
        """t2741: devolve as voltas de codec da geracao ao `rec` da sessao.

        t2749: e' tambem onde a latencia do restore entra na janela do `/stats` —
        `promote_wait_*` e' a espera do cliente (submit -> arquivo pronto) e `promote_copy_*`
        e' a copia pura (o que o `demote` mede do outro lado). Resultado `None` (quarentena,
        timeout, geracao sumida) nao entra na serie: um restore que nao aconteceu nao e'
        amostra de latencia.

        O estado que voltou ao quente foi **decodificado**: se ele for demovido outra vez com
        codec, aquela e' a volta seguinte (t2738 §5). O numero mora no ledger por geracao; e'
        aqui que ele volta para a linhagem da sessao, sem depender de o chamador lembrar.
        """
        rec = job.get("rec")
        if isinstance(resultado, dict) and rec is not None:
            try:
                rec.v4_codec_laps = int(resultado.get("codec_laps") or 0)
            except (TypeError, ValueError):        # noqa: BLE001 - rec de terceiro
                pass
        if isinstance(resultado, dict) and espera_s is not None:
            self._promote_wait_samples.append(max(0.0, float(espera_s)))
        return resultado

    def _promote_job(self, job: dict) -> dict | None:
        rec = job.get("rec")
        ref = job.get("ref") if isinstance(job.get("ref"), dict) else {}
        generation = str(ref.get("generation") or "")
        row = self._row(generation)
        if row is None or row["state"] != READY:
            self._forget_prefetch(generation)
            return None
        achado = self._locate(row)
        if achado is None:
            self._forget_prefetch(generation)
            self._quarantine(generation, "geracao ausente em todos os niveis")
            return None
        nivel_idx, gen_dir = achado
        src = gen_dir / MEMBER
        size = int(row["size"])
        # t2759: o envelope cru (codec id 0) e' reconhecido pelo magic do membro frio
        codec, stored, coded = self._codec_of_row(row, src)
        iniciado = time.monotonic()
        try:
            if int(src.stat().st_size) != stored:
                raise OSError("tamanho frio diverge do ledger")
        except OSError as exc:
            self._forget_prefetch(generation)
            self._quarantine(generation, "stat: %s" % exc)
            return None
        self.hot_dir.mkdir(parents=True, exist_ok=True)
        target = self.hot_dir / snaps.cold_unit_filename(generation)
        expected = row["sha256"] or ""
        pre = self._take_prefetched(generation, size)
        try:
            if pre is not None:
                # t2716 #5: leitura adiantada no enfileiramento — so' renomeia.
                os.replace(str(pre["path"]), target)
                digest = str(pre.get("sha256") or "")
                self.prefetch_hits += 1
            elif coded:
                # t2734: o frio e' um envelope `KVQC` — decodificar e' o `restore`. A
                # `decode_file` recusa codec diferente do gravado no ledger **antes** de ler o
                # payload e confere o sha256 do payload contra o trailer; o digest do ledger e'
                # o da **origem** e nao vale como invariante (o miolo e' lossy).
                self.prefetch_misses += 1
                _coldcodec.decode_file(src, target, expect_codec=codec, verify=True)
                self.codec_promotes += 1
                digest = ""
            else:
                self.prefetch_misses += 1
                sha = hashlib.sha256()
                with open(src, "rb") as fh, open(target, "wb") as out:
                    while True:
                        chunk = fh.read(4 * 1024 * 1024)
                        if not chunk:
                            break
                        sha.update(chunk)
                        out.write(chunk)
                    out.flush()
                    os.fsync(out.fileno())
                digest = sha.hexdigest()
            if int(target.stat().st_size) != size:
                raise OSError("tamanho promovido diverge do ledger")
            if expected and digest and digest != expected:
                raise OSError("sha256 divergente na promocao")
            if not expected and digest:
                # t2720 (#2): geracao antiga sem digest no ledger (criada com
                # `verify_async: false`) — o `promote` MEDIU o sha256 no stream que acabou de
                # passar, entao grava: a proxima promocao desta geracao ja' tem contra o que
                # comparar. Verificar nunca e' opcional por heranca.
                with self._db() as db:
                    db.execute("UPDATE generations SET sha256=?, verified=? WHERE generation=?",
                               (digest, float(self.clock()), generation))
        except Exception as exc:                  # noqa: BLE001 - corrupcao vira quarentena
            self._quarantine(generation, "promote: %s" % exc)
            try:
                target.unlink()
            except OSError:
                pass
            return None
        if not self.keep_after_promote:
            # t2503 (comportamento antigo): o KV vive num lugar so', sem duplicar bytes.
            self.drop({"generation": generation})
        decorrido = max(1e-6, time.monotonic() - iniciado)
        # t2728: custo de VOLTA por nivel medido (o score da t2724 le este numero) — o SSD e
        # o HDD nao custam o mesmo para trazer uma sessao de volta.
        self._observe_cost(self._promote_mbps, nivel_idx, (size / decorrido) / (1024 * 1024))
        self._level_promotes[nivel_idx] = self._level_promotes.get(nivel_idx, 0) + 1
        self.promotions += 1
        # t2749: custo PURO da copia (job -> arquivo publicado), a metade que o demote tambem
        # mede; a espera de fila fica em `promote_wait_*` (medida em `promote()`).
        self._promote_copy_samples.append(float(decorrido))
        return {"filename": target.name, "session_id": str(job.get("sid") or ""),
                "bytes": size, "generation": generation,
                # t2728: nivel de origem da promocao (metricas e custo por nivel).
                "tier": int(nivel_idx),
                # t2716 #5: o despacho consumiu uma leitura adiantada? (metrica do pool)
                "prefetch": "hit" if pre is not None else "miss",
                # t2741: o estado que volta ao quente carrega as voltas de codec da geracao;
                # o proximo `demote` conta `+1` so' se o codec rodar de novo (e o
                # `keep_after_promote` nao inventa volta nenhuma ao manter a copia retida).
                "codec_laps": int(row.get("codec_laps") or 0),
                "tokens": int(getattr(rec, "tokens", 0) or 0)}

    def _quarantine(self, generation: str, why: str) -> None:
        """Move a geracao suspeita para `.quarantine/` **do nivel dela** (nunca restaura)."""
        self.quarantines += 1
        self.failures += 1
        self.last_error = "quarantine: %s" % why
        log.error("vaultcold: geracao %s em QUARENTENA (%s)", generation, why)
        try:
            row = self._row(generation) or {}
            achado = self._locate({"generation": generation, "tier": row.get("tier")})
            if achado is not None:
                nivel_idx, gen_dir = achado
                dest = self.levels[nivel_idx].dir / ".quarantine" / generation
                dest.parent.mkdir(parents=True, exist_ok=True)
                os.replace(gen_dir, dest)
            with self._db() as db:
                db.execute("UPDATE generations SET state=?, error=? WHERE generation=?",
                           (QUARANTINED, why[:500], generation))
        except (OSError, sqlite3.Error) as exc:
            self._fail("quarantine", exc)

    # -- expiracao / remocao -------------------------------------------
    def drop(self, ref: Any) -> None:
        """Remove a geracao fria (promocao concluida, expiracao, sessao descartada)."""
        if not isinstance(ref, dict) or not ref.get("generation"):
            return
        generation = str(ref["generation"])
        self._forget_prefetch(generation)
        row = self._row(generation) or {}
        achado = self._locate({"generation": generation, "tier": row.get("tier")})
        if achado is not None:
            shutil.rmtree(achado[1], ignore_errors=True)
        else:
            # nivel invalido/config nova: limpa o diretorio em todo nivel que o tiver.
            for nivel in self.levels:
                shutil.rmtree(nivel.dir / generation, ignore_errors=True)
        try:
            with self._db() as db:
                db.execute("DELETE FROM generations WHERE generation=?", (generation,))
        except (sqlite3.Error, OSError) as exc:
            self._fail("drop", exc)

    def drop_session(self, session_id: str) -> int:
        """Remove todas as geracoes de uma sessao (privacidade/TTL). Devolve quantas."""
        if not self.active():
            return 0
        try:
            with self._db() as db:
                rows = db.execute("SELECT generation FROM generations WHERE sid=?",
                                  (str(session_id),)).fetchall()
        except (sqlite3.Error, OSError) as exc:
            self._fail("drop_session", exc)
            return 0
        for row in rows:
            self.drop({"generation": row["generation"]})
        return len(rows)

    def expire(self, now: float | None = None) -> dict:
        """TTL do frio: apaga **so'** o expirado (nunca por pressao). Nunca levanta.

        t2716: com `keep_after_promote` a geracao promovida continua aqui — o TTL e' quem
        apaga a copia fria que ja' voltou para o tmpfs.

        t2741: a mesma varredura descarta as geracoes **superadas** da mesma sessao (ver
        `_drop_superseded`): e' o que mantem `keep_after_promote` coerente — no maximo uma
        geracao `ready` por sessao.
        """
        out = {"removed": 0, "bytes": 0}
        if not self.active():
            return out
        superadas = self._drop_superseded()
        if superadas["removed"]:
            out["superseded"] = superadas["removed"]
            out["superseded_bytes"] = superadas["bytes"]
        if self.ttl_s <= 0:
            return out
        now = float(self.clock()) if now is None else float(now)
        try:
            with self._db() as db:
                rows = db.execute("SELECT generation,size,created FROM generations "
                                  "WHERE state=?", (READY,)).fetchall()
        except (sqlite3.Error, OSError) as exc:
            self._fail("expire", exc)
            return out
        for row in rows:
            if now - float(row["created"]) < self.ttl_s:
                continue
            self.drop({"generation": row["generation"]})
            out["removed"] += 1
            out["bytes"] += int(row["size"])
        if out["removed"]:
            self.expired += out["removed"]
            log.info("vaultcold: TTL apagou %d geracao(oes) (%d bytes)", out["removed"],
                     out["bytes"])
        return out

    def _drop_superseded(self) -> dict:
        """t2741: descarta as geracoes superadas da mesma sessao (na varredura, nunca no caminho).

        `keep_after_promote: true` mantem a geracao que ja' voltou ao quente (duplicata
        contabilizada em `protected_copy_fraction`). Quando a sessao e' demovida de novo, a
        geracao nova e' a unica que algum `rec.v4_cold` aponta — a antiga nunca mais e'
        promovida e, com codec, guardaria um estado de **lap anterior** como se fosse o atual.
        A poda roda no `expire()` (varredura de 30 s), so' apaga o que tem uma geracao mais
        nova do MESMO `sid` e nunca toca em geracao em voo (copia/descida/prefetch).
        """
        out = {"removed": 0, "bytes": 0}
        if not self._ledger_exists():
            return out
        try:
            with self._db() as db:
                rows = db.execute("SELECT generation,sid,size,created FROM generations "
                                  "WHERE state=?", (READY,)).fetchall()
        except (sqlite3.Error, OSError) as exc:
            self._fail("supersede", exc)
            return out
        por_sessao: dict[str, list] = {}
        for row in rows:
            por_sessao.setdefault(str(row["sid"] or ""), []).append(row)
        with self._lock:
            em_voo = set(self._busy_gens) | set(self._prefetching) | set(self._prefetched)
        for sid, itens in por_sessao.items():
            if not sid or len(itens) < 2:
                continue
            itens.sort(key=lambda r: (float(r["created"] or 0.0), str(r["generation"])))
            for row in itens[:-1]:          # a mais nova fica
                generation = str(row["generation"])
                if generation in em_voo:
                    continue
                self.drop({"generation": generation})
                out["removed"] += 1
                out["bytes"] += int(row["size"] or 0)
        if out["removed"]:
            self.superseded += out["removed"]
            log.info("vaultcold: varredura descartou %d geracao(oes) superadas (%d bytes): "
                     "uma sessao tem no maximo uma geracao no frio", out["removed"],
                     out["bytes"])
        return out

    # -- reconciliacao do boot -----------------------------------------
    def recover(self) -> None:
        """Reconcilia ledger x filesystem **por nivel** antes de o cofre usar o frio.

        * staging `.stage-*` de copia interrompida sai em CADA nivel (a origem quente nunca
          foi apagada);
        * `.prefetch-*` do tmpfs sai (copia adiantada de um processo anterior: nunca virou
          snapshot do cofre e o `promote` sabe recopiar);
        * linha `copying` sem diretorio publicado volta a `failed`;
        * linha `ready` sem `state.bin` **em nivel nenhum** sai do ledger (a poda do indice do
          cofre limpa a sessao correspondente); a que esta' em outro nivel tem o `tier`
          corrigido (descida interrompida/config mudada);
        * a mesma geracao em dois niveis e' deduplicada (copia crua identica: so' uma fica,
          a do nivel mais quente) — "uma geracao, um nivel";
        * diretorio publicado sem linha no ledger NAO e' apagado (nao ha' prova de que
          deixou de ser KV de alguem) — so' e' reportado no log.
        """
        out = {"staged": 0, "failed": 0, "lost": 0, "orphan_dirs": 0, "prefetch": 0,
                "tier_fixed": 0, "duplicates": 0}
        if not self.active():
            self._recovered = True
            return
        try:
            for nivel in self.levels:
                nivel.dir.mkdir(parents=True, exist_ok=True)
                for stage in nivel.dir.glob(".stage-*"):
                    shutil.rmtree(stage, ignore_errors=True)
                    out["staged"] += 1
            if self.hot_dir is not None and self.hot_dir.exists():
                for stale in self.hot_dir.glob(PREFETCH_PREFIX + "*"):
                    try:
                        stale.unlink()
                        out["prefetch"] += 1
                    except OSError:
                        pass
            # t2728: uma passada so' de LEITURA e as escritas depois, em lotes — `_locate`
            # abre a propria conexao e um write aninhado na transacao IMMEDIATE de fora daria
            # `database is locked`.
            with self._db() as db:
                rows = [dict(r) for r in db.execute(
                    "SELECT generation,state,tier FROM generations").fetchall()]
            known = {str(row["generation"]) for row in rows}
            copiando = [str(r["generation"]) for r in rows if r["state"] == COPYING]
            perdidas: list[str] = []
            for row in rows:
                if row["state"] != READY:
                    continue
                generation = str(row["generation"])
                # t2728: a geracao pode estar em outro nivel (descida interrompida por
                # restart, config de niveis mudada) — o ledger segue o filesystem.
                achado = self._locate({"generation": generation, "tier": row["tier"]})
                if achado is None:
                    perdidas.append(generation)
                elif int(row["tier"] or 0) != int(achado[0]):
                    out["tier_fixed"] += 1
            if copiando or perdidas:
                with self._db() as db:
                    for generation in copiando:
                        db.execute("UPDATE generations SET state=?, error=? WHERE generation=?",
                                   (FAILED, "restart durante a copia", generation))
                    for generation in perdidas:
                        db.execute("DELETE FROM generations WHERE generation=?", (generation,))
            out["failed"] += len(copiando)
            out["lost"] += len(perdidas)
            for generation in perdidas:
                log.warning("vaultcold: geracao %s sem arquivo em nenhum nivel; linha do "
                            "ledger descartada (a sessao cai no prefill)", generation)
            # t2728: a MESMA geracao em dois niveis so' pode ser resto de uma descida
            # interrompida entre a publicacao no destino e a remocao da origem. A copia e'
            # identica (copia crua, geracao imutavel): apagar a duplicata NAO perde KV e
            # mantem a invariante "uma geracao, um nivel".
            for generation in sorted(known):
                presentes = [nivel.index for nivel in self.levels
                             if (nivel.dir / generation / MEMBER).exists()]
                if len(presentes) < 2:
                    continue
                manter = int(presentes[0])       # o nivel mais quente fica
                for indice in presentes[1:]:
                    shutil.rmtree(self.levels[indice].dir / generation, ignore_errors=True)
                out["duplicates"] += len(presentes) - 1
                try:
                    with self._db() as db:
                        db.execute("UPDATE generations SET tier=? WHERE generation=?",
                                   (manter, generation))
                except (sqlite3.Error, OSError) as exc:
                    self._fail("recover_dedupe", exc)
                log.warning("vaultcold: geracao %s em %d niveis; mantido o nivel %d (copia "
                            "crua identica), removidas as duplicatas", generation,
                            len(presentes), manter)
            for nivel in self.levels:
                for path in nivel.dir.iterdir():
                    if not path.is_dir() or path.name.startswith(".") or path.name in known:
                        continue
                    out["orphan_dirs"] += 1
                    log.warning("vaultcold: diretorio %s (nivel %d) sem linha no ledger; "
                                "preservado (sem prova de descarte)", path.name, nivel.index)
        except (OSError, sqlite3.Error) as exc:
            self._fail("recover", exc)
        self._recovered = True
        if any(out.values()):
            log.info("vaultcold: recover %s", out)

    # -- retrato -------------------------------------------------------
    def _bytes_used(self, tier: int | None = None) -> int:
        """Bytes `ready` no frio — por nivel (`tier=None` = todos, como antes)."""
        if not self._ledger_exists():
            return 0
        try:
            with self._db() as db:
                if tier is None:
                    row = db.execute("SELECT COALESCE(SUM(CASE WHEN stored>0 THEN stored "
                                     "ELSE size END),0) AS b FROM generations "
                                     "WHERE state=?", (READY,)).fetchone()
                else:
                    row = db.execute("SELECT COALESCE(SUM(CASE WHEN stored>0 THEN stored "
                                     "ELSE size END),0) AS b FROM generations "
                                     "WHERE state=? AND tier=?",
                                     (READY, int(tier))).fetchone()
            return int(row["b"] or 0)
        except (sqlite3.Error, OSError) as exc:
            self._fail("bytes_used", exc)
            return 0

    def _shape(self) -> dict:
        """Chaves comuns do `/stats` (com e sem ledger)."""
        return {
            "enabled": bool(self.enabled),
            "dir": str(self.root) if self.root is not None else "",
            "cap_bytes": int(self.cap_bytes),
            "ttl_s": float(self.ttl_s),
            # t2716: o tier frio operacional (fila com prioridade, duplicatas, prefetch).
            "io_threads": int(self.io_threads),
            "io_threads_alive": len([t for t in self._threads if t.is_alive()]),
            "write_through": bool(self.write_through),
            "keep_after_promote": bool(self.keep_after_promote),
            "protected_copy_fraction": float(self.protected_copy_fraction),
            "offload_min_priority": float(self.offload_min_priority),
            "queued": {kind: int(n) for kind, n in sorted(self._queued.items()) if n},
            "pending_bytes": int(self._pending_bytes),
            # t2749: o GATE DE FILA (substitui o G5 de mediana de `demote`). `max_inflight` e'
            # o teto declarado; `inflight`/`inflight_peak` sao as reservas de escrita em voo;
            # `pending_*` e' o mesmo para bytes; `promote_wait_*` e' a latencia que o CLIENTE
            # paga no restore (fila incluida) e `promote_copy_*` e' o custo puro da copia.
            # `inflight_refusals` conta as eviccoes que cairam no `unlink()` por teto de fila.
            "max_inflight": int(self.max_inflight),
            "inflight": len(self._inflight),
            "inflight_peak": int(self.inflight_peak),
            "inflight_refusals": int(self.inflight_refusals),
            "pending_peak_bytes": int(self.pending_peak_bytes),
            "promote_wait": _percentiles(self._promote_wait_samples),
            "promote_copy": _percentiles(self._promote_copy_samples),
            "prefetch_by_trigger": {str(k): int(v)
                                    for k, v in sorted(self.prefetch_by_trigger.items())},
            "prefetch_on_wait": bool(self.prefetch_on_wait),
            "prefetch_wait_s": float(self.prefetch_wait_s),
            "demotions": int(self.demotions),
            "promotions": int(self.promotions),
            "expired": int(self.expired),
            "failures": int(self.failures),
            "priority_refusals": int(self.priority_refusals),
            "dup_reclaimed_bytes": int(self.dup_reclaimed),
            "prefetch": {"requests": int(self.prefetch_requests),
                         "hits": int(self.prefetch_hits),
                         "misses": int(self.prefetch_misses)},
            "promote_timeouts": int(self.promote_timeouts),
            # t2728: a cascata (SSD -> tank). `levels` e' a lista completa (por nivel:
            # bytes, teto, piso, livre, descidas), `descents`/`floor_refusals` sao os
            # contadores do processo e `costs` o MB/s medido de escrita e de leitura por
            # nivel (o custo de volta que o score da t2724 le).
            "descent_enabled": bool(self.descent_enabled),
            "levels": [nivel.as_dict(
                used=self._bytes_used(nivel.index) if self._ledger_exists() else 0,
                pending=self._pending_of(nivel.index),
                generations=self._generations_in(nivel.index) if self._ledger_exists() else 0,
                free_bytes=self._free_bytes(nivel),
                descended_in_bytes=int(self._descended_in.get(nivel.index, 0)),
                descended_out_bytes=int(self._descended_out.get(nivel.index, 0)),
                writes=int(self._level_writes.get(nivel.index, 0)),
                promotes=int(self._level_promotes.get(nivel.index, 0)),
                demote_mbps=_mbps_publicado(self._write_mbps_of(nivel.index)),
                promote_mbps=_mbps_publicado(self.restore_mbps(nivel.index)),
            ) for nivel in self.levels],
            "descents": int(self.descents),
            "descent_bytes": int(self.descent_bytes),
            "descent_failures": int(self.descent_failures),
            "descent_time_s": round(float(self.descent_time_s), 3),
            "floor_refusals": int(self.floor_refusals),
            "floor_refused_bytes": int(self.floor_refused_bytes),
            "write_refusals": int(self.write_refusals),
            "costs": self.costs(),
            # t2728: bytes por nivel (o ramo com ledger sobrescreve com os numeros reais).
            "bytes_by_level": {},
            # t2720 (#2 do brief `t-pool-admissao-p3`): o digest sai da copia (uma passada);
            # `verify_reread` e' a releitura independente opcional e conta as divergencias
            # que ela pegou (0 = nunca houve divergencia entre stream e arquivo frio).
            "verify_digest": bool(self.verify_async),
            "verify_reread": bool(self.verify_reread),
            "reread_mismatches": int(self.reread_mismatches),
            # t2734/P2: o codec das linhas q8_0 do store. `codec` e' a tag configurada
            # (`none` = copia crua), `bytes_in`/`bytes_out` fecham a taxa de compressao
            # observada e `fallbacks` conta as recusas que cairam na copia crua.
            "codec": str(self.codec),
            "codec_writes": int(self.codec_writes),
            "codec_promotes": int(self.codec_promotes),
            "codec_refusals": int(self.codec_refusals),
            "codec_fallbacks": int(self.codec_fallbacks),
            "codec_bytes_in": int(self.codec_bytes_in),
            "codec_bytes_out": int(self.codec_bytes_out),
            # t2786: o backend do codec NESTE host e o que a config pede — `ok: false` aqui e'
            # a resposta a "o bf16 esta' mesmo sendo aplicado?" (antes: silencio) e
            # `codec_no_backend` conta as escritas que cairam na copia crua por isso.
            "codec_backend": dict(self.codec_backend),
            "codec_no_backend": int(self.codec_no_backend),
            # t2735/P2b: estado recorrente (GDN) recomprimido e blocos protegidos por bloco
            "codec_recurrent": str(self.codec_recurrent),
            "codec_recurrent_bytes_in": int(self.codec_recurrent_bytes_in),
            "codec_recurrent_bytes_out": int(self.codec_recurrent_bytes_out),
            "codec_verbatim_blocks": list(self.codec_verbatim_blocks),
            # t2738: retencao de checkpoints do apendice `SCKP` (o que de fato foi cortado)
            "codec_checkpoints": str(self.codec_checkpoints),
            "codec_checkpoints_dropped": int(self.codec_checkpoints_dropped),
            "codec_checkpoint_bytes_dropped": int(self.codec_checkpoint_bytes_dropped),
            # t2741: o corte de checkpoints **sem codec** (`codec: none` + `last`): copia de
            # bytes, nenhum byte do estado muda e nenhuma volta de codec e' paga. As recusas
            # caem na copia crua inteira (a sessao nunca se perde pelo corte).
            "trim_writes": int(self.trim_writes),
            "trim_refusals": int(self.trim_refusals),
            # t2741/t2738 #1: voltas de codec por sessao — o ledger guarda a linhagem e o
            # `/stats` publica o pior caso (`max`) e quantas geracoes passaram de 2. A 4a
            # volta ja' muda a continuacao gulosa em 128 tokens (t2738 §3.2).
            "codec_laps_max": int(self.codec_laps_max),
            "codec_laps_over_2": int(self.codec_laps_over_2),
            # t2741: geracoes antigas da mesma sessao descartadas na varredura (coerencia do
            # `keep_after_promote`: uma sessao tem no maximo UMA geracao `ready`).
            "superseded": int(self.superseded),
            "recovered": bool(self._recovered),
            "last_error": self.last_error,
        }

    def _generations_in(self, tier: int) -> int:
        if not self._ledger_exists():
            return 0
        try:
            with self._db() as db:
                row = db.execute("SELECT COUNT(*) AS n FROM generations WHERE state=? AND "
                                 "tier=?", (READY, int(tier))).fetchone()
            return int(row["n"] or 0)
        except (sqlite3.Error, OSError) as exc:
            self._fail("stats", exc)
            return 0

    def stats(self) -> dict:
        generations = quarantined = failed = 0
        out = self._shape()
        if not self._ledger_exists():
            out.update({"bytes": 0, "bytes_by_tier": {"hot": 0, "cold": 0, "dup": 0,
                                                     "unique": 0},
                        "generations": 0, "quarantined": 0, "failed": 0,
                        # t2749: sem ledger nao ha' geracao para medir (forma estavel).
                        "max_generation_bytes": 0})
            return out
        try:
            with self._db() as db:
                for row in db.execute("SELECT state, COUNT(*) AS n FROM generations "
                                      "GROUP BY state").fetchall():
                    if row["state"] == READY:
                        generations = int(row["n"])
                    elif row["state"] == QUARANTINED:
                        quarantined = int(row["n"])
                    elif row["state"] == FAILED:
                        failed = int(row["n"])
        except (sqlite3.Error, OSError) as exc:
            self._fail("stats", exc)
        if self.active():
            try:
                with self._db() as db:
                    row = db.execute(
                        "SELECT COALESCE(MAX(codec_laps),0) AS m, "
                        "COALESCE(SUM(CASE WHEN codec_laps>2 THEN 1 ELSE 0 END),0) AS o, "
                        "COALESCE(MAX(size),0) AS b "
                        "FROM generations WHERE state=?", (READY,)).fetchone()
                self.codec_laps_max = int(row["m"] or 0)
                self.codec_laps_over_2 = int(row["o"] or 0)
                # t2749: maior geracao `ready` — o fator da conta de bytes do gate de fila
                # (`pending_peak_bytes <= max_inflight * maior sessao`).
                self.max_generation_bytes = int(row["b"] or 0)
            except (sqlite3.Error, OSError) as exc:
                self._fail("stats", exc)
        cold = self._bytes_used() if self.active() else 0
        dup = self._dup_bytes() if self.active() else 0
        out.update({
            "bytes": int(cold),
            # t2716 #4: separa no teto o que e' **duplicata** (sessao tambem quente) do que
            # e' unica copia. `hot` = os mesmos bytes medidos do lado do tmpfs.
            "bytes_by_tier": {"hot": int(dup), "cold": int(cold), "dup": int(dup),
                              "unique": int(max(0, cold - dup))},
            # t2728: o mesmo numero **quebrado por nivel** (o `/stats` publica os dois: o
            # agregado de sempre e a cascata).
            "bytes_by_level": {str(nivel.index): self._bytes_used(nivel.index)
                               for nivel in self.levels},
            "generations": generations,
            "quarantined": quarantined,
            "failed": failed,
            # t2741: o resumo do ledger sai da leitura acima (a forma do nulo ja' publicou
            # zeros; aqui os numeros de verdade).
            "codec_laps_max": int(self.codec_laps_max),
            "codec_laps_over_2": int(self.codec_laps_over_2),
            # t2749: o fator da conta de bytes do gate de fila (0 = ledger vazio).
            "max_generation_bytes": int(self.max_generation_bytes),
        })
        return out


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(4 * 1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _int_of(rec: Any, campo: str) -> int:
    try:
        return max(0, int(getattr(rec, campo, 0) or 0))
    except (TypeError, ValueError):
        return 0


def _float_of(rec: Any, campo: str) -> float:
    try:
        return float(getattr(rec, campo, 0.0) or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _copy_raw(source: Path, target: Path) -> None:
    """Copia CRUA (byte a byte + `fsync`) — o que a descida entre niveis usa (t2728).

    Sem decodificar o `state.bin` e sem recalcular sha256: a geracao e' **imutavel** e o
    digest do ledger continua valendo no nivel novo. Uma passada de leitura e uma de escrita
    e' o custo minimo de mover 3,4 GiB.
    """
    with open(source, "rb") as src, open(target, "wb") as dst:
        shutil.copyfileobj(src, dst, length=4 * 1024 * 1024)
        dst.flush()
        os.fsync(dst.fileno())


def _rmtree(path: Path) -> None:
    shutil.rmtree(path, ignore_errors=True)


def _copy_hashing(source: Path, target: Path) -> str:
    """Copia `source` para `target` calculando o sha256 **no mesmo passo** (t2720).

    Uma passada de leitura e uma de escrita, como o `shutil.copyfileobj` de antes, mas o
    digest sai do buffer que ja' passou — a segunda leitura do verify assincrono da t2503
    (12 s de 14 s num blob de 3,4 GiB, medido na t2716 §3) deixa de existir.
    """
    digest = hashlib.sha256()
    with open(source, "rb") as src, open(target, "wb") as dst:
        while True:
            chunk = src.read(4 * 1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
            dst.write(chunk)
        dst.flush()
        os.fsync(dst.fileno())
    return digest.hexdigest()
