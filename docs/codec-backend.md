# Backend do codec do cofre frio (t2786)

O cofre frio (`units.scheduler.vault.cold`) tem duas chaves que **codificam** o estado antes de
gravar — `codec` (linhas q8_0 do store, `tq2`..`tq5`) e `codec_recurrent` (`bf16` no estado
recorrente/GDN). As duas dependem de um **backend** presente no host:

| backend | o que e' | velocidade | como aparece |
|---|---|---|---|
| `native` | `libtqkern.so` (kernel C do `pool_proxy/tqkern.c`) | ~139 MB/s | `/opt/pool-proxy/lib/libtqkern.so` (ou `POOL_PROXY_TQ_KERNEL`) |
| `numpy` | `pool_proxy/tqfast.py` | 25–55 MB/s | wheel declarada em `requirements.txt` |
| `pure` | Python puro (`turboquant.py`) | ~0,1 MB/s | **nao e' backend de producao** (a referencia dos testes) |

`pure` continua no codigo como referencia de correcao e ultimo recurso, mas nao cabe no
`demote` de um slot de 3,3 GiB — por isso uma chave de codec ligada exige `native` **ou**
`numpy`.

## O defeito que isto fecha (t2785 §2.4)

No control-host (`/opt/pool-proxy/.venv` **sem numpy**, host **sem** `libtqkern*.so`) ligar
`codec_recurrent: bf16` era um **no-op silencioso**: o `encode_file` detectava a ausencia,
rebaixava o codec para `none` com um WARNING no journal, o envelope saia do tamanho da copia
crua (301 370 919 B, o de hoje) e o `/stats` continuava publicando `codec_recurrent: bf16`.
O unico sinal era `codec_fallbacks`, que nenhum alerta lia.

Hoje a regra e' **falar alto**:

1. **subida** — `cli.main` chama `codec_backend.preflight(cfg)`; chave ligada sem backend →
   recusa com rc **4** e a mensagem diz o que falta e como consertar. Rollback sem trocar o
   binario: `POOL_CODEC_PREFLIGHT=0` (o pool sobe, o journal ganha ERROR e o `/stats` publica
   `enforced: false` + `ok: false` — degradar e' possivel, mudo nao);
2. **`/stats`** — `scheduler.vault.cold.codec_backend` traz `state` (`ok` | `falta-backend` |
   `sem-codec` | `desligado`), `backend` (`native` | `numpy` | `none`), `native_path`,
   `numpy_version`, `keys` (o que a config pede), `missing`, `requirement` e `enforced`. A
   chave `codec_no_backend` conta as escritas que cairam na copia crua por falta de backend
   (antes se diluiam em `codec_fallbacks`);
3. **pre-deploy** — `tools/codec_smoke.py` carrega a config real com o parser real e, se ha'
   chave ligada, exercita a conversao de verdade (F32 → BF16 → F32) no interpretador do
   deploy; `tools/predeploy_gate.py` reprova (rc 10, `PREDEPLOY-GATE VERMELHO`) numa config
   que exige backend num host sem ele, e `scripts/deploy/lib.sh` imprime a linha `codec=` no
   laudo do portao (`gate: REPROVOU` com `novas=0` deixa de ser mudo). `--sem-codec` desliga
   o smoke (uso: arvore sem o interpretador do pool).

## Ligar o bf16 no control-host — ordem

```bash
# 1. dependencia (declarada em requirements.txt; wheel de 15,7 MB, sem compilador)
ssh ... lab host 'pct exec CT-ID -- /opt/pool-proxy/.venv/bin/pip install "numpy>=1.26,<3"'
#    OU o caminho rapido (build em host com gcc, binario viaja no deploy):
#    bash containers/pool-proxy/tools/build_tqkern.sh --host llama
#    (deploy empacota em /opt/pool-proxy/lib/libtqkern.so + .sha256)

# 2. prova no host, antes de mexer na config
ssh ... lab host 'pct exec CT-ID -- bash -lc "cd /opt/pool-proxy && python tools/codec_smoke.py \
    --config deploy/config-t2318-combined.yaml"'      # rc 0 = nada exigido / backend ok

# 3. a chave (uma so'; o rollback e' a mesma linha)
#    settings.units.scheduler.vault.cold.codec_recurrent: bf16
#    (bloco pronto em deploy/cold-bf16.snippet.yaml)

# 4. depois do deploy, o que conferir no /stats
#    vault.cold.codec_backend.state = ok, backend = native|numpy
#    vault.cold.codec_no_backend = 0
#    vault.cold.codec_recurrent_bytes_out == codec_recurrent_bytes_in // 2
#    vault.cold.codec_fallbacks = 0 e stored/size de uma geracao de 2 checkpoints = 0,7584
```

Sem backend o pool **nao sobe** com a chave ligada — e' o comportamento desejado: foi
exatamente assim que a t2785 mediu 13 h de `bf16` sem um byte de diferenca.

## O kernel nativo no deploy

`tools/build_tqkern.sh` e' o unico caminho de compilacao (nada e' compilado em runtime):

```bash
bash tools/build_tqkern.sh                 # lib/libtqkern.so + .sha256 no repo
bash tools/build_tqkern.sh --host llama    # compila no host com gcc e traz o binario
bash tools/build_tqkern.sh --check         # rc 1 = o .so local esta' atrasado
```

O `-ffp-contract=off -fno-fast-math` sao obrigatorios (o byte gravado tem de ser o mesmo do
caminho puro) e o loader recusa `.so` com `tq_kernel_version() != 1`. Um `.so` quebrado no
pacote nao vira backend: `codec_backend.probe()` registra `native_error` e o numpy assume —
por isso o `native_error` aparece no `/stats` (`codec_backend.native: false`) mesmo quando o
veredito e' `ok`.
