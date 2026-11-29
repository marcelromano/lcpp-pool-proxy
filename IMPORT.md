# Importação da base instalada control-host

Fonte: `.wt/t301/original.tar`, extração prévia de `/opt/pool-proxy`; todos os arquivos verificados contra `.wt/t301/original.sha256`. Produção não acessada nem alterada nesta tarefa.

## SHA-256 instalados

- `pool_proxy/app.py`: `9dc37e51459126753ff7619b09b38398037c5e6a36f82442ff03649e965ee76d`
- `pool_proxy/metrics.py`: `7fe119086408c11954286d132c5d52db27e98991b8f23162f39832a3ddea2ac4`
- `pool_proxy/router.py`: `41d2216f8de2722a7bd3930952113da160789aa9a12d8fb61aa04b97bbebda09`

## Exclusões exatas

Backups e árvores históricas rejeitadas, fora da base ativa:

- `deploy/config-handoff-router.yaml.bak-20261009`
- `deploy/config-handoff-router.yaml.bak-20261011-iq3xxs`
- `pool_proxy.pre-p0-r2-20261013/__init__.py`
- `pool_proxy.pre-p0-r2-20261013/__main__.py`
- `pool_proxy.pre-p0-r2-20261013/app.py`
- `pool_proxy.pre-p0-r2-20261013/app.py.bak-json`
- `pool_proxy.pre-p0-r2-20261013/config.py`
- `pool_proxy.pre-p0-r2-20261013/handoff.py`
- `pool_proxy.pre-p0-r2-20261013/hooks.py`
- `pool_proxy.pre-p0-r2-20261013/metrics.py`
- `pool_proxy.pre-p0-r2-20261013/modes.py`
- `pool_proxy.pre-p0-r2-20261013/modes.py.bak-20261009`
- `pool_proxy.pre-p0-r2-20261013/probe.py`
- `pool_proxy.pre-p0-r2-20261013/router.py`
- `pool_proxy.pre-p0-r2-20261013/routerctl.py`
- `pool_proxy.pre-p0-r2-20261013/sessions.py`
- `pool_proxy.pre-p2-r5-20261015/__init__.py`
- `pool_proxy.pre-p2-r5-20261015/__main__.py`
- `pool_proxy.pre-p2-r5-20261015/app.py`
- `pool_proxy.pre-p2-r5-20261015/config.py`
- `pool_proxy.pre-p2-r5-20261015/handoff.py`
- `pool_proxy.pre-p2-r5-20261015/hooks.py`
- `pool_proxy.pre-p2-r5-20261015/metrics.py`
- `pool_proxy.pre-p2-r5-20261015/modes.py`
- `pool_proxy.pre-p2-r5-20261015/probe.py`
- `pool_proxy.pre-p2-r5-20261015/router.py`
- `pool_proxy.pre-p2-r5-20261015/routerctl.py`
- `pool_proxy.pre-p2-r5-20261015/sessions.py`
- `pool_proxy.pre-p2-r5-20261015/slotops.py`
- `pool_proxy.pre-t163-r3-20261013/__init__.py`
- `pool_proxy.pre-t163-r3-20261013/__main__.py`
- `pool_proxy.pre-t163-r3-20261013/app.py`
- `pool_proxy.pre-t163-r3-20261013/config.py`
- `pool_proxy.pre-t163-r3-20261013/handoff.py`
- `pool_proxy.pre-t163-r3-20261013/hooks.py`
- `pool_proxy.pre-t163-r3-20261013/metrics.py`
- `pool_proxy.pre-t163-r3-20261013/modes.py`
- `pool_proxy.pre-t163-r3-20261013/probe.py`
- `pool_proxy.pre-t163-r3-20261013/router.py`
- `pool_proxy.pre-t163-r3-20261013/routerctl.py`
- `pool_proxy.pre-t163-r3-20261013/sessions.py`
- `pool_proxy.pre-t163-r3-20261013/slotops.py`
- `pool_proxy.rejected-p0-20261013/__init__.py`
- `pool_proxy.rejected-p0-20261013/__main__.py`
- `pool_proxy.rejected-p0-20261013/app.py`
- `pool_proxy.rejected-p0-20261013/config.py`
- `pool_proxy.rejected-p0-20261013/handoff.py`
- `pool_proxy.rejected-p0-20261013/hooks.py`
- `pool_proxy.rejected-p0-20261013/metrics.py`
- `pool_proxy.rejected-p0-20261013/modes.py`
- `pool_proxy.rejected-p0-20261013/probe.py`
- `pool_proxy.rejected-p0-20261013/router.py`
- `pool_proxy.rejected-p0-20261013/routerctl.py`
- `pool_proxy.rejected-p0-20261013/sessions.py`
- `pool_proxy.rejected-p0-20261013/slotops.py`
- `pool_proxy.t163-rejected-20261013/__init__.py`
- `pool_proxy.t163-rejected-20261013/__main__.py`
- `pool_proxy.t163-rejected-20261013/app.py`
- `pool_proxy.t163-rejected-20261013/config.py`
- `pool_proxy.t163-rejected-20261013/handoff.py`
- `pool_proxy.t163-rejected-20261013/hooks.py`
- `pool_proxy.t163-rejected-20261013/metrics.py`
- `pool_proxy.t163-rejected-20261013/modes.py`
- `pool_proxy.t163-rejected-20261013/probe.py`
- `pool_proxy.t163-rejected-20261013/router.py`
- `pool_proxy.t163-rejected-20261013/routerctl.py`
- `pool_proxy.t163-rejected-20261013/sessions.py`
- `pool_proxy.t163-rejected-20261013/slotops.py`

Também excluídos por regra: `.venv`, `__pycache__`, `*.pyc`, `.pytest_cache`; nenhum arquivo dessas classes presente no tar.

## Varredura de segredos

36 arquivos examinados. Zero segredos literais detectados; zero arquivos secretos excluídos e zero exemplos sanitizados necessários. Busca por atribuições de chaves/tokens/senhas, URLs autenticadas, chaves privadas e formatos comuns de tokens. Três arquivos com candidatos revisados: `README.md` (api_key obtido de os.environ, não credencial literal), `pool_proxy/handoff.py` e `pool_proxy/slotops.py` (tokens de operação em variáveis). `key_env` e `client_key_env` são nomes de variáveis; contagens de tokens não são segredos.

Configs/scripts examinados:
- `config.example.yaml`
- `deploy/config-handoff-router.yaml`
- `deploy/config-mineru-mi50x2.yaml`
- `deploy/config-park.yaml`
- `deploy/pool-proxy.service`
- `pool_proxy/config/` (`schema.py` + `validate.py`; era `config.py` na importacao)
- `real/ckpt.sh` -> `bench/real/ckpt.sh` (t1938)
- `real/config-3090-router.yaml` -> `bench/real/config-3090-router.yaml` (t1938)
- `real/rt3090.sh` -> `bench/real/rt3090.sh` (t1938)
- `real/rtmi50.ini`, `real/drive-switch.py` -> `bench/real/` (t1938)

## Patch kv503 — já aplicado na base (arquivo removido na t1938)

> t1938/P-09: `patches/kv503.diff` saiu do pacote (era artefato historico de um patch ja aplicado);
> o texto abaixo fica como registro. O diff continua em `ai_docs/reports/data-diag/t1938/`.

`patches/kv503.diff` foi obtido por leitura de `control-host:/home/user/workspace/lcpp-study/_study/pool-proxy-kv503-20261019/kv503.diff`, sem reaplicar código. Os hunks de app.py/router.py coincidem exatamente com `.wt/results/pp-drift-cd61e7d7-vs-installed.diff` e passaram em `git apply --no-index --reverse --check` sobre cópias temporárias dos blobs Git, com diff normalizado para LF. A tentativa inicial com CRLF falhou; normalizar apenas a cópia temporária resolveu. O diff completo inclui a adição de `tests/test_kv_capacity.py`, ausente na instalação: portanto a reversão completa não é esperada; a verificação reversa foi apenas do código. Nenhum teste foi adicionado à base ou executado.

## Escopo e histórico

Base instalada preservada byte a byte; sem reconstruir cd61e7d7 ou reescrever história. Instrumentação não incluída; terceiro commit funcional somente após deploy. Testes dispensados pelo briefing.

Nota operacional: o primeiro commit da base foi publicado antes da geração deste documento, pois a triagem automática parou em três falsos positivos e a sequência shell prosseguiu. Este documento é acrescentado em commit corretivo separado, sem amend/rewrite do commit publicado.

## Commit 3 - instrumentacao de metricas (deployada em 2026-10-25 17:47Z)
`pool_proxy/app.py` be8cafaf4f67031657234254cf2c4d87fa200afad587e92f197ce7881d9f2f78 e `pool_proxy/metrics.py` 6de6ee9981c82b6485d7e33697ee64f083de17466cbef0050cb0d2a7f73cc13a (base: 9dc37e51 / 7fe11908; router.py inalterado). Contadores: `pool_http_requests_total{route,status}`, `pool_kv_admission_refusals_total` (EVENTOS de recusa upstream, nao requests 503 finais), `pool_request_duration_seconds` (1 cronometro por POST completions), `pool_request_n_total{n_bucket}`, `pool_metrics_errors_total`. Middleware nao le o corpo (auth-first preservada). Testes: tests/test_metrics*.py. Rollback no control-host: `.pre-canario-20261025`.
`deploy/pp-metrics-fetch.sh` (sha 81cb8f11…) = wrapper instalado em /usr/local/sbin do control-host (root 0750), le so POOL_CLIENT_KEY do env e imprime so metricas; `deploy/PP-METRICS-FETCH-SMOKE.md` = contrato e smoke.
Smoke 2026-10-25 18:14Z: rc=0, sem chave na saida, `pool_metrics_errors_total`=0, familias presentes, MAS sem series de trafego (nenhum request apos o deploy) => criterio n_bucket/histograma/count==soma INCONCLUSIVO POR TRAFEGO (nao reprovado nem aprovado).
