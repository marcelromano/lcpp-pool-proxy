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
- `deploy/config-mineru-backend-ab.yaml`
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

Nota: detalhes internos de proveniência e patches históricos foram omitidos desta edição pública.

## Escopo e histórico

Base instalada preservada byte a byte; sem reconstruir cd61e7d7 ou reescrever história. Instrumentação não incluída; terceiro commit funcional somente após deploy. Testes dispensados pelo briefing.

Nota operacional: o primeiro commit da base foi publicado antes da geração deste documento, pois a triagem automática parou em três falsos positivos e a sequência shell prosseguiu. Este documento é acrescentado em commit corretivo separado, sem amend/rewrite do commit publicado.

Nota: detalhes internos de proveniência e patches históricos foram omitidos desta edição pública.
