# PP-AUTH-V3 — candidato offline, sem deploy

Não houve acesso a the lab host/CT nem leitura de segredos reais. Cópias de t312/out e mon; monitor não alterado. Não iniciar nova rodada de review: evidência local é o harness existente adaptado, mais testes negativos.

## Contrato de configuração e segurança

`/etc/pool-proxy.env` é DADO: cada linha deve começar com nome ASCII válido `[A-Za-z_][A-Za-z0-9_]*=`. Exatamente uma ocorrência de `POOL_CLIENT_KEY`, valor literal não vazio `[A-Za-z0-9_./+=-]`; LF final opcional. Linhas vazias, comentários, export, espaços iniciais, nomes inválidos e ausência de `=` rejeitam TODO o arquivo. NUL/CR rejeitam globalmente, inclusive outras linhas. Valores dos outros nomes são ignorados byte a byte: não copiados para variáveis do parser, avaliados, expandidos, exportados ou emitidos. Aspas, espaços, crases, ponto-e-vírgula e `$()` nesses valores são dados opacos. Limite global 16 KiB (inclui nomes, valores e LF).

Verificação somente de nomes (não comprova o restante do contrato; executar somente com autorização, não executado aqui):
```sh
sudo awk 'match($0,/^[A-Za-z_][A-Za-z0-9_]*=/) {print substr($0,1,RLENGTH-1); next} {bad=1} END {exit bad}' /etc/pool-proxy.env
```
O comando imprime apenas nomes válidos, nunca valores ou linhas inválidas. Não usar cat/source/env para diagnóstico.

Arquivo regular, não symlink, uid 0, modo exatamente 0600; pai não symlink, uid 0, sem escrita grupo/outros. Produção pressupõe `/etc` e ancestrais confiáveis; root hostil/troca concorrente por root não é defendida. Não usar BASH_ENV/ENV hostil. Chave em variável não exportada, herdadas removidas; apenas stdin do curl. PATH fixo, curl env limpo, curlrc/proxy/redirect desativados. TMPDIR herdado ignorado: mktemp cria diretório 0700 sob /tmp, corpo 0600; traps EXIT e sinais com saída. SIGKILL/pane não garantem limpeza.

Config <=16384 bytes, corpo <=262144 bytes, linha <=4096 bytes. Curl max-filesize e ulimit conservador contêm escrita; verificação posterior valida bytes reais. NUL/CR em corpo rejeitados. Falha => stdout vazio, exit não-zero. Não executar com trace em produção.

## Gates locais

```sh
TMPDIR=.wt/t315/tmp python .wt/t315/out/test_fix.py
TMPDIR=.wt/t315/tmp python .wt/t315/out/test_auth.py
TMPDIR=.wt/t315/tmp python .wt/t315/mon/test_monitor.py
bash .wt/t315/review.sh
.wt/t314/venv/Scripts/shellcheck.exe -s sh .wt/t315/out/pp-metrics-fetch.sh
```

Windows Git Bash: uid/modos simulados por stub stat nos harnesses, inclusive casos negativos; tamanho real. Isso NÃO comprova metadados Linux: validar stat/ownership em ambiente Linux antes de instalar. Chaves aleatórias runtime, fixtures apagadas, grep em stdout/stderr/xtrace/argv/env dos filhos/tmp. Testes não fazem rede. ShellCheck instalado em venv via shellcheck-py; logs adjacentes. Harness reviewer mantém todos os payloads/casos; troca caminhos e stat simulado. Assertions atualizadas: linha de 1 MB agora deve falhar; os três marcadores agora devem estar AUSENTES (o original exigia execução e portanto não pode literalmente passar após a correção).

## Instalação somente pelo supervisor autorizado

Preservar backup/destino atual do monitor antes de qualquer mudança. Validar contrato por ferramenta segura, sem exibir/copiar chave. Instalar artefato como `/usr/local/sbin/pp-metrics-fetch`, root:root 0750, no control-host. Manter monitor/sandbox; único argv novo permitido `/usr/sbin/pct exec 223 -- /usr/local/sbin/pp-metrics-fetch`. Não ampliar capacidades/shell genérico. Nada disto foi executado.

## Smoke autenticado único, após autorização

Coletar UMA saída completa do wrapper em arquivo privado (umask 077), preservando exit do fetch; não usar grep/head como aceite. Falha: unavailable, não zero; não repetir automaticamente nem gerar carga. Analisar localmente todas as séries: n_bucket real em pool_request_n_total; duration bucket/count presentes; count igual à soma de pool_http_requests_total nas mesmas dimensões/rotas de completions (agregar status sem duplicar); pool_metrics_errors_total presente e todas as séries zero. Famílias ausentes/tráfego insuficiente: inconclusivo. Confirmar unavailable por amostra ordinária do monitor, sem segundo fetch manual. Apagar captura privada ao terminar.

Rollback pelo supervisor: remover wrapper e restaurar backup exato do monitor. Ausência do wrapper degrada para unavailable. Nenhum deploy/rollback neste trabalho.
