<!-- dono: pool-proxy · quando ler: só para entender o protótipo v1 (histórico) · revisado: 2026-11-30 -->
<!-- lint-pool-paths: legacy -->
> **Histórico (v1, protótipo).** Os caminhos de módulo citados aqui são os de antes do refactor
> F-233: `scheduler.py` virou `scheduler/`, `router.py`/`probe.py` viraram `routing/`,
> `metrics.py`/`request_log.py`/`counters.py`/`fences.py`/`canary.py` viraram `obs/`, e `app.py`
> hoje é só composição + rotas. O mapa atual é o
> [README do componente](../README.md#repository-layout) e as páginas
> [architecture](architecture.md) / [operations](operations.md); o estado do plano é
> [RESTRUCTURE](RESTRUCTURE.md). Nada aqui é verdade corrente sobre o código.

# pool-proxy v1 (prototipo)

Proxy HTTP assincrono (aiohttp) para a topologia A do doc `../20-arquitetura-v2.md`: um unico
`api_base` na frente das replicas do 27B, com afinidade de prefixo, custo estimado, fila por `np`,
spill para overflow, health check e cancelamento por desconexao.

## Rodar

```bash
C:/Users/user/anaconda3/python.exe -m venv .venv
.venv/Scripts/pip.exe install -r requirements.txt
cp config.example.yaml config.yaml          # ajustar urls/capacidades
export POOL_KEY_RTX3090=... POOL_KEY_MI50=... POOL_KEY_LITELLM=...   # chaves so no ambiente
.venv/Scripts/python.exe -m pool_proxy -c config.yaml                # porta 8100
```

Endpoints: `/v1/chat/completions` (stream e nao-stream, corpo repassado intacto), `/v1/models`,
`/health` (503 se nenhum backend), `/metrics` (Prometheus). Respostas trazem `X-Pool-Backend` e
`X-Pool-Reason` (affinity, vision, long_cold, cost, spill, spill_timeout).

**Layout do estado (t2405/F-055, t2597).** O engine publica `state_contract.state_layout`
(`ss-<16 hex>`, derivado do formato real de `llama_state_seq_*`) e o repete no sufixo de
`kv_layout`. Toda restore compara o identificador do **blob** com o do **engine** e recusa antes
de tentar: o turno segue em cold prefill declarado e a resposta traz
`X-Pool-Reason: <rota>+state_layout_mismatch` (motivo tambem no log e em
`pool_state_layout_refusals_total{backend,reason}`). A comparacao e' **simetrica** (t2597):
tags diferentes, blob com tag contra engine que declara o envelope v4 sem discriminante e blob
sem prova de layout contra engine marcado sao todos cold miss sem POST — o endpoint lacrado
limpa o slot antes de o leitor nativo recusar (t2595). O pool grava `state_layout` junto do blob
(metadado da sessao, do modo e do cofre) e, quando o metadado falta, le a identidade do
**cabecalho** do blob (`0x67677371` legado sem tag, `0x67677372` replay com o hash nas palavras
3/4); metadado "sem tag" com bytes replay e' descartado da selecao (blob do candidato anterior
ao discriminante). Blob legado (sem identificador) contra engine que publica identificador e
recusado como `state_layout_unknown`; `settings.state_layout_legacy_refuse: false` deixa tentar
uma vez (janela de rollout) — e nunca no sentido espelhado.

## Afinidade de slots do GlobalScheduler (t2232)

A chave de sessao vem de `x-session-id`, ou do hash do prefixo inicial de mensagens
(`LowSessions.sid`). Em `slot_pick: proxy`, o lease fixa o slot desde o primeiro turno.
Turnos/retries da mesma sessao e produto sao serializados entre destinos proxy,
inclusive durante restore/admissao. Em `slot_pick: engine`, pedidos com o mesmo
prefixo continuam concorrentes: slot proprio ocupado nao bloqueia outro slot livre.
Slot proprio ocupado significa **esperar**, nao procurar outro slot. Para uma sessao
nova: slot vazio primeiro; sem vazios, despejo **LRU de residente ocioso**, registrado
como `scheduler: idle LRU eviction`. Slots em voo nunca sao vitimas; com ambos em voo,
o pedido espera na fila ate o prazo existente (503 ao expirar). Nao ha promessa de
manter mais sessoes residentes que o `np`; snapshots seguem o contrato v4 existente.

Replay CPU, somente portas efemeras loopback, sem carregar modelos:

```bash
python bench/replay_t2228.py
python -m pytest tests/test_t2232_session_slots.py -q
```

O replay usa ordem/contagens do `turns.jsonl` da t2228 e prefixos sinteticos; nao mede
TTFT nem simula cache de RAM da engine. O teste adversarial adicional intercala um
retry de s1 ainda em voo com s3 ociosa: antes da correcao s1 roubava o slot de s3.

## Estrutura do pacote (reestruturacao, DESENHO §3)

| Modulo | O que e |
|---|---|
| `pool_proxy/app.py` | composicao do servico: ciclo de vida, admissao, faixa low, dirty/fence, forward |
| `pool_proxy/config/schema.py` | dataclasses (`Settings`, `BackendCfg`, `ModePolicy`, testjobs): defaults e contrato de chaves |
| `pool_proxy/config/validate.py` | `_build`/`_backend`/`_testjobs`/`from_dict`/`load`: toda a validacao (chave desconhecida reprova) |
| `pool_proxy/http/routes.py` | `RoutesMixin.build`: tabela de rotas (mesmas 7 de texto + as de testjobs) |
| `pool_proxy/http/endpoints.py` | `EndpointsMixin`: `/health`, `/v1/models`, `/stats`, `/metrics` e os middlewares de auth/metricas |
| `pool_proxy/cli.py` | entrada do servico (F2): `argparse` (`-c`, `--host`, `--port`) + `web.run_app` |
| `pool_proxy/paths.py` | diretorio de estado (`POOL_PROXY_STATE_DIR`): ledgers, testjobs e os dois kill switches (F4) |

O import historico continua valendo: `from pool_proxy.config import Settings, from_dict` (o pacote
reexporta os dois modulos). Fatias do DESENHO fechadas ate aqui: F0 (bancada, `bench/`), F1+F3+F5
(t1937), **F2** (`cli.py`), **F4** (`paths.py`) e P-09 (t1938: `kvtier_import.py` e `patches/`
removidos; a bancada manual `real/` virou `bench/real/`). As que faltam (F6/F7 cliente unico, F9
dirty, F10 proxy, …) seguem listadas em `coord/reestruturacao/DESENHO.md`.

## Roteamento (ordem)

1. Elegiveis: saudaveis, com `vision` se houver imagem, `ctx_max` >= prompt estimado + max_tokens.
2. Afinidade: hash em cadeia das mensagens (prefixo = todas menos a ultima) -> backend anterior, se a
   espera estimada <= `affinity_max_wait_s`.
3. Prompt frio longo (chars/3,5 >= `long_prompt_tokens`) -> maior `prefill_tps`.
4. Senao menor custo = espera (fila x tempo medio EMA / np) + prompt/prefill_tps + max_tokens/decode_tps, dividido por `weight`.
5. Concorrencia por backend = `np`; espera estimada > `spill_after_s` ou fila > `queue_timeout_s` -> backend com `overflow: true`.
6. Falha de conexao: backend sai do pool e a requisicao e refeita em outro; `/health` periodico o devolve.

`X-Conversation-Id` e o `Authorization` do cliente nao sao repassados (a engine usa a chave do backend,
lida de `key_env`; chaves nunca vao a log/metricas). Desconexao do cliente fecha a conexao a montante
(`handler_cancellation=True`).

## Afinidade por slot (SlotProbe, exp24)

`pool_proxy/probe.py` (`ServerSlotProbe`, ligado por `settings.probe_enabled`, default true). Usa a
telemetria do patch exp24 do llama-server (doc 21 sec. 10); engines sem ela (ex.: ik na 3090) seguem
no espelho local (hash de mensagens).

- **Capability**: detectada no start (e relida a cada `probe_recheck_s`) pela presenca de `prefix_hash`
  no `GET /slots`. Backend sem exp24 e marcado e nao e consultado. `overflow` nunca e sondado.
- **/slots**: cache de `probe_slots_ttl_s` (1,5 s), uma busca compartilhada entre pedidos concorrentes,
  timeout `probe_slots_timeout_s` (0,8 s; /slots passa pela fila do servidor). Estourou ou falhou =>
  backend ignorado naquele probe; o pedido nunca falha por causa do probe.
- **Tokens do prompt**: em UM backend exp24, `POST /v1/chat/completions/input_tokens` com
  `return_ids:true` (1 chamada); se nao devolver `prefix_hash`, `POST /apply-template` +
  `POST /tokenize` (`return_ids`, `add_special`/`parse_special` true, como o chat). O modo e lembrado
  por backend. LRU (`probe_cache_size`) por hash de messages/tools/tool_choice/chat_template_kwargs.
  O hash (FNV-1a 64 por bloco de 256) vem pronto do servidor e bate com o do slot.
- **Prefixo reaproveitavel por slot** (`usable_prefix`): `k` = blocos iniciais iguais, `base = k*256`.
  Se o pedido estende todo o cache do slot (todos os blocos completos do slot iguais, >= 1 bloco,
  `n_prompt >= n_cached_tokens`) vale `n_cached_tokens` (cauda parcial nao verificavel, assumida igual).
  Senao `base`, e com `n_checkpoints > 0` (hibrido) `min(base, ckpt_pos_max + 1)` (sem checkpoint
  valido = 0). Sempre `<= n_prompt - 1`. Com `has_media` so o texto e comparado. Backend = melhor slot
  (empate: o ocioso).
- **Custo**: `fila + (tokens_prompt - reuso_b)/prefill_tps_b + max_tokens/decode_tps_b`, dividido por
  `weight`; `tokens_prompt` e o exato do servidor quando ha probe. Com probe ativo a escolha e so por
  custo (razao `affinity` se o escolhido tem reuso > 0); backend sem exp24 entra com o reuso estimado
  pelo espelho local (tokens ~ chars/`chars_per_token` do prefixo conhecido). Sem nenhum backend
  exp24 o comportamento antigo (espelho, long_cold, custo) e mantido.
- **`id_slot`**: injetado no corpo repassado, com o slot de maior reuso do backend escolhido, so se
  reuso > 0 e o cliente nao fixou `id_slot`.

## request-log: conteúdo zero, origem e prefixo reaproveitável (t2369)

`pool_proxy/request_log.py` grava um JSON por request em `POOL_REQUEST_LOG` (default
`<estado>/request-log.jsonl`), em thread própria e best-effort (fila 2048; descarte contado). É
**content-free** por construção: nada de prompt, mensagem, hash reversível ou chave. Campos de
origem/prefixo, todos numéricos ou rótulos curtos validados por regex:

```json
{"timestamp":"...","model":"qwen3.8-27b","backend":"rtx3090-27b","status":200,
 "prompt_tokens":19686,"timings":{"prompt_n":7636,"cache_n":12050,"prompt_per_second":1150},
 "origin":{"model_group":"batch/27b","campaign":"t2369"},
 "prefix_reusable_tokens":{"backend":12050,"best_other":12050,"product":"27b","prompt_tokens":19686}}
```

- `origin.model_group` — alias que o cliente pediu no LiteLLM (o hook `reasoning_router` repassa em
  `x-pool-model-group`; sem ele o campo não existe). `origin.campaign` — id de campanha de bancada
  (`X-Park-Campaign`, enviado por todo bench do `parkpipe`); ausência = tráfego orgânico.
- `prefix_reusable_tokens.backend` — tokens do prompt que casavam com o prefixo residente no backend
  **escolhido** (SlotProbe/exp24, medido na admissão); `best_other` — o mesmo no melhor **outro** slot
  do **mesmo produto** (`board.product`, ou o conjunto que anuncia o mesmo modelo sem scheduler).
  `null`/ausente = backend sem exp24 (router, engine antiga); `0` = medido e sem prefixo.
- `x-park-campaign` e `x-pool-model-group` são consumidos aqui e **não** repassados à engine
  (`DROP_REQ`).
- `sid` / `slot_state` / `slot_state_after` (t2401/t2409) — rótulo opaco da sessão
  (`x-session-id` ou o hash em cadeia do pool) e a residência virtual do G4b
  (`vram|host|absent`) **na admissão** e **depois do despacho** (`_finalize_dispatch`). Na
  mesma linha, `host` → `vram` = o turno pagou restore e a sessão voltou à VRAM; `host` →
  `host` = o turno rodou frio; `slot_state_after: null` = a linha saiu antes de haver lease
  (503 de decisão, não medido). Com `virtual_slots.enabled: false` os dois campos são
  `absent`. É `content-free` como o resto do arquivo.
- `timings.draft_n` / `timings.draft_n_accepted` + `draft: {n, accepted, rounds, per_round}`
  (t2426/F-099) — spec-dec medido no **corpo da resposta** (sem `-lv 5`). `rounds` =
  `predicted_n - draft_n_accepted` e `per_round` = `draft_n / rounds` é o `draft/rodada`, a
  profundidade efetiva do draft (definição oficial e por que não usar `n_max`/taxa de aceite:
  `ai_docs/reference/engines.md`). Sem spec-dec (ou `timings` sem `draft_n_accepted`, como no
  llama.cpp mainline) o bloco **não existe** — ausência é ausência, não `0`.

Gate de tráfego real (0 GPU, só lê o arquivo):

```bash
python -m pool_proxy.request_log_gate /var/lib/pool-proxy/request-log.jsonl --days 7
python -m pool_proxy.request_log_gate /var/lib/pool-proxy/request-log.jsonl --days 0 --json --include-campaign
```

Ele separa `real` × `campaign`, calcula `evitável = max(0, min(prefixo_reaproveitável, prompt) -
cache_n)` com segundos pela taxa de prefill medida no request e publica a cobertura do campo
(registros sem `prefix_reusable_tokens` não entram na conta de evitável). Verde = ≥10 % dos tokens
ou ≥5 s/h — o mesmo critério do t2368.

Metricas novas em `/metrics`: `pool_prefix_reused_tokens_estimated_total{backend}` (previsto ao rotear),
`pool_prefix_reused_tokens_observed_total{backend}` (`timings.cache_n` da resposta, quando a engine o
envia), `pool_affinity_route_total{outcome=owner|skipped|cold}` (escolhido tinha o maior reuso / outro
backend tinha mais / ninguem tinha), `pool_affinity_result_total{backend,result=hit|miss}` (hit =
observado >= 50% do previsto), `pool_probe_seconds_{sum,count}{stage=slots|tokenize}`,
`pool_probe_errors_total{stage,backend}`.

E a profundidade do draft (`t2426/F-099`), por MODELO pedido × backend:
`pool_draft_per_round{model,backend}` (gauge: `draft_n / (predicted_n - draft_n_accepted)`
acumulado desde o start, dos `timings` de cada resposta) e os contadores
`pool_draft_tokens_total`, `pool_draft_accepted_total`, `pool_draft_rounds_total` — daí
`sum(rate(pool_draft_tokens_total[10m])) / sum(rate(pool_draft_rounds_total[10m]))` dá a mesma
métrica em qualquer janela, por modelo. Nunca há série sem draft medido.

## Ganchos

`pool_proxy/hooks.py`: `SlotProbe.analyze` (implementado acima; um probe legado so com `find_owner`
ainda funciona como dica de afinidade). A injecao e `App(cfg, probe=...)`: o gancho legado
`HandoffPlanner.before_forward` (no-op) foi removido na F1/t1937. O handoff frio integrado roda
antes do roteamento normal (`pool_proxy/__init__.py` do `App`, `pool_proxy/handoff.py`).

## Prefill 3090 -> decode MI50 (opt-in)

- 🟢 Desligado por padrao: `settings.handoff_enabled: false`. Somente os nomes em
  `handoff_models` (aliases do 27B) entram no caminho; o proxy nao deduz arquitetura pelo alias
  (`pool_proxy/config/schema.py` — dataclasses; `pool_proxy/handoff.py`).
- 🟢 Texto frio com >= `handoff_min_tokens` (8192): usa a estimativa do probe/caracteres para
  admissao e confirma o limiar com tokens reais. Imagem, `id_slot` explicito, afinidade conhecida,
  backend ocupado ou pedido de outro modelo do router conservam o roteamento normal
  (`pool_proxy/handoff.py`, `pool_proxy/config/schema.py`).
- 🟢 Reserva todos os permits das duas engines ociosas; verifica `/props`, SHA256 dos GGUFs,
  template e ids nas duas pontas; `/completion` com os primeiros **P-1 ids** e `n_predict:0`
  na 3090; save, transporte,
  restore integral na MI50; libera a 3090 e envia o chat original na MI50 com `id_slot` e
  `cache_prompt:true`. A reserva da MI50 dura ate o fim do JSON/SSE
  (`pool_proxy/handoff.py:75-126,142-203`).
- 🟢 O ultimo token do prompt fica para a MI50 avaliar: save/restore exigem `P-1`, mas
  o chat original preserva os `P` tokens e o criterio de reuso continua `cache_n >= P-1`
  (`pool_proxy/handoff.py:94-108,178-183`). O caso de prompt integral exige recuperar
  logits/recuar estado na engine (`../../../llama.cpp/tools/server/server-context.cpp:3271-3289,3379-3388`).
- 🟢 `shared` exige o mesmo arquivo visivel nos dois diretorios montados no proxy. `copy` copia
  entre diretorios montados distintos, incluindo `.bin.*` (`.dft`, `.ckpt`); apaga os temporarios
  nos dois lados. Nao inclui cliente SCP/HTTP; ambos os modos requerem acesso do proxy aos
  diretorios de slots (`pool_proxy/handoff.py:110-140`).
- 🟢 Falha de preparacao, conexao ou HTTP de decode antes de enviar resposta: libera reservas
  e retoma a rota normal. JSON com `cache_n < P-1` tambem refaz a rota. SSE ja iniciado segue
  ate o fim; cache miss vira metrica, sem repetir tokens ja entregues
  (`pool_proxy/handoff.py:167-203`, `pool_proxy/app.py:304-346`).
- 🟢 Headers: `X-Pool-Backend: <target>` / `X-Pool-Reason: handoff`.
  Metrica `pool_handoff_total{result="ok|fallback|cache_hit|cache_miss|cache_unknown|upstream_error"}`
  (`pool_proxy/app.py:315-316`, `pool_proxy/metrics.py:79-81`).

Exemplo (completar os campos dos dois backends existentes; caminhos sao do proxy, salvo
`handoff_model_path`, que e o caminho anunciado pela engine):

```yaml
settings:
  handoff_enabled: false            # habilitar apenas depois de validar os mounts e engines
  handoff_source: rtx3090
  handoff_target: mi50
  handoff_models: [qwen3.8-27b]
  handoff_min_tokens: 8192
  handoff_timeout_s: 180
  handoff_transport: shared         # ou copy, com diretorios distintos
  handoff_source_dir: /kvslots
  handoff_target_dir: /kvslots
  handoff_switch_overlap: true      # destino router: a troca de modo corre durante o prefill da origem (doc 28)
# Em CADA backend (rtx3090 e mi50), alem dos campos usuais:
# handoff_model_path: /data/models/qwen27/model.gguf
# handoff_gguf_path: /data/models/qwen27/model.gguf
# handoff_state_format: mainline-de699957-q8_0-q4_0-rot-auto-dft-v2-ckpt-v1
```

- 🟡 `handoff_state_format` e uma declaracao operacional de compatibilidade (ABI, K/V, rotacao,
  patches), nao uma atestacao do binario remoto. Os mounts de GGUF precisam representar os
  arquivos realmente carregados; `/props` confirma o caminho, nao o hash remoto
  (`pool_proxy/config/schema.py`, `pool_proxy/handoff.py`).
- 🔴 Validacao real do chat nas engines permanece pendente (E5); teste unitario nao prova
  reaproveitamento GDN nem numerica CUDA/HIP. Timeout de save pode deixar arquivo que o servidor
  termina de gravar depois da limpeza; crash do proxy tambem requer coleta de `pp-handoff-*`
  pelo operador. Todo trafego deve passar pelo proxy, sem controlador concorrente de slots.

Detalhes e evidencias: `24-handoff-pool-proxy.md`; destino router: `27-handoff-router.md` e `28-handoff-q4-shared-overlap.md` (documentos do repo de estudo, fora deste repo) (par q8_0/q4_0, `shared`, sobreposicao da troca, producao preparada em `deploy/router/`). Metricas extras: `pool_handoff_stage_seconds{stage=tokens|prefill_save|lease|lease_wait|transfer|restore}`.

- 🟢 Com handoff habilitado, SHA256 dos GGUFs aquece em segundo plano na subida.
  Cache por caminho absoluto, tamanho e `mtime_ns`; uma mudanca dispara recalculo.
  Enquanto o hash estiver pendente ou o arquivo inacessivel, o pedido segue a rota normal,
  sem reservar slots nem esperar a leitura do GGUF. Contador:
  `pool_handoff_total{result="hash_not_ready"}` (`pool_proxy/handoff.py:34-78,193-210`).

## LiteLLM

```yaml
model_list:
  - model_name: qwen3.8-27b
    litellm_params:
      model: openai/qwen3.8-27b
      api_base: http://<host-do-proxy>:8100/v1
      api_key: os.environ/POOL_PROXY_KEY   # o proxy nao valida; as chaves das engines ficam nele
```

Rollback: repontar o alias para o `api_base` de uma engine.

## Saude das placas: histerese da ponte e observabilidade (t2413/F-086)

O scheduler le a saude/termica das duas maquinas de GPU por ponte HTTP read-only (rx-host
`:8010`, rtx3090-host `:8011`; ver `health_bridges.py`). Tres mudancas desta tarefa:

- **Histerese do coletor** (`HttpHealthCollector`): amostra **sem prova** (timeout, HTTP !=
  200, JSON invalido, `schema`/`ts`/UUID errados, engine ausente) conta para um streak por
  backend; com `streak < absent_after` (default **2**) e a ultima amostra boa dentro de
  `absent_hold_s` (default **45 s**) o coletor devolve a **ultima amostra boa** e a placa
  continua `available` — restart/deploy/reboot da ponte nao derruba a placa numa amostra
  so. Streak fechado ou espera vencida => fail-closed (`absent`), com o motivo e o streak
  no log (`last_transition`) e a volta na **primeira** amostra boa. Prova **positiva**
  (`on_gpu=false` num payload valido) continua derrubando **na hora**: histerese e' para
  duvida, nunca para evidencia. Knobs: `units.scheduler.health_bridges[].absent_after` /
  `absent_hold_s` (`health_bridge_absent_after`/`health_bridge_absent_hold_s` na forma
  antiga de uma ponte); `absent_after: 1` restaura o fail-closed de uma amostra.
- **Pendencia de reconciliacao visivel**: a pendencia das sessoes virtuais (epoch, boot com
  `/slots` ilegivel) mora no `GlobalScheduler` e aparece em
  `/stats` -> `scheduler.snapshot()["virtual_slots"]["reconcile_pending"]` (lista de
  backends) e na gauge `pool_virtual_reconcile_pending{backend}` (1/0 por placa, sempre que
  o G4b esta ligado). 0 e' valor legitimo: o guard distingue "reconciliado" de "pool subiu e
  a engine nunca respondeu `/slots`".
- **Saude da propria ponte em metrica**: os contadores que as pontes publicam em `/health`
  (`journal_reads`, `journal_degraded_total`, `journal_failed_total`,
  `journal_bytes_last`) viram `pool_health_bridge_journal_{reads,degraded,failed}_total`
  `{backend}` e `pool_health_bridge_journal_bytes_last{backend}`. Sao contadores da ponte
  (reinicia com ela); ponte antiga sem os campos nao publica nada (nada e' inventado).

Contrato ponte<->pool testado com o **payload real** das duas pontes:
`tests/fixtures/bridge-health/` (gerado por `gen_fixtures.py` a partir do codigo de producao
servido pelo handler real) consumido por `tests/test_t2413_bridge_contract.py`. Testes:
`tests/test_t2413_health_hysteresis.py` e `tests/test_t2413_reconcile_gauge.py`.

## Saude sem ponte: a mesma histerese no caminho direto (t2416/F-088)

Com `units.scheduler.health_bridges` vazio o pool nao le a placa pela ponte: ele bate no
`/health` da propria engine (`App.check_all` -> `Pool.mark_failure`). Esse caminho estava
meio passo atras do coletor da t2413 — tinha o streak (`health_failures`, default 2), mas
nenhum teto de tempo da ultima amostra boa e nenhum dos estados que o journal/metrica ja
usavam. Agora os dois caminhos falam a mesma lingua:

| situacao | `state` | o que acontece |
|---|---|---|
| amostra boa | `ok` | `fails=0`, `last_ok_at` renovado, volta na **primeira** |
| amostra ruim com `fails < health_failures` **e** ultima boa dentro de `health_absent_hold_s` (default **45 s**) | `held` | a placa **continua elegivel** (prova de 1 amostra atras); `WARNING` com motivo/streak |
| streak fechado, espera vencida **ou** nenhuma amostra boa ainda | `absent` | fail-closed de sempre (some da elegibilidade, limpa `slot_sid`/`slot_tokens`, fence de KV sujo) |
| `hard=True` (`UpstreamDown`, modem quebrado, `/pool/drain`) | `absent` na hora | e' **evidencia**, nao duvida — e **invalida** a ultima amostra boa |

Knobs em `settings`: `health_failures` (= `absent_after` da ponte; `1` = fail-closed na 1a
amostra) e `health_absent_hold_s` (= `absent_hold_s` da ponte; `0` desliga a histerese) —
os dois validados (`>= 1` / `>= 0`) e com o **mesmo default** do coletor da ponte
(`DEFAULT_BRIDGE_ABSENT_AFTER`/`_HOLD_S`). Observabilidade aditiva em `/stats`:
`health[backend]` = `{state, reason, streak, absent_after, absent_hold_s, last_ok_s,
healthy}` — o mesmo vocabulario do `last_transition` da ponte, sem chave de conteudo.
Motivos que chegam ali: `http_<codigo>`, `timeout`, `<Excecao>`, `upstream_down`,
`mode_broken`. Testes: `tests/test_t2416_health_direct_hysteresis.py` (17).

## Testes

```bash
.venv/Scripts/pip.exe install -r requirements-dev.txt
.venv/Scripts/python.exe -m pytest -q
```

Limites: sem exp24 no backend o prompt e estimado por caracteres, sem prioridade interativo/lote, o proxy
nao valida chave de entrada, sem TLS.

## Faixa low (workers em lote)

- Header `x-pool-priority: low` (aliases `batch/*` do LiteLLM). So ocupa vaos: backend sem primeiro plano em curso nem
  fila, sem handoff, sem primeiro plano ha `low_idle_s`; low seguido de low nao espera (`c99a0bb`). Ate
  `low_max_inflight` por backend (limitado a `np`); espera ate `low_wait_s` (`pool_proxy/router.py:low_candidate`,
  `pool_proxy/app.py:_chat_low`).
- Nao faz handoff. Demanda de modo: so com `mode_policy.low_switch: true` (opt-in; ligado em producao desde
  2026-10-10). Pedido low por modelo fora do modo atual registra demanda low (`modes.py:record_low`) e espera em vez
  do 409; `decide()` so troca por ela sem nenhuma demanda de primeiro plano do modo atual na janela, nada em voo e
  com a demanda low esperando ha `low_switch_dwell_s` (`modes.py:_decide_low`). Demanda de primeiro plano sempre
  vence. Metrica: `pool_mode_switch_total`, log `troca ... (low)`. Sem `low_switch`, pedido low pelo modelo parado
  recebe 409 na hora.
- Visao de operacao do parque (todos os fluxos juntos): `llama-coordinator/ai_docs/reference/pool-proxy-fluxos.md`.

## Router mode e troca de modo (`routerctl.py`, `modes.py`)

Backend com `router: true` e um llama-server mainline sem `--model` (fork/exec de um filho por modelo,
doc `../23-router-hot-swap.md`). Rode-o com `--no-models-autoload`, `metrics = true` e `stop-timeout >= 120`
nas MI50. Um **modo** e um conjunto de modelos carregados ao mesmo tempo (`modes: {m27: [...], m35: [...]}`);
so um modo fica ativo. Backends sem `router: true` nao mudam em nada. Config em `config.example.yaml`.

**Roteamento.** O pedido e roteado ao backend router pelo campo `model` (nome canonico, `model_aliases` ou
`default_model`); se o router nao serve o modelo, o backend nao e elegivel. O corpo repassado leva o nome
canonico. Modelo fora do modo atual entra no custo com a penalidade `swap_s` (EMA das trocas medidas, inicia em
`swap_estimate_s`), de modo que outro backend pode vencer. Depois da escolha e da fila por `np`, o pedido passa
pelo portao do ModeManager: espera ate `switch_timeout_s` o modelo ficar servivel; estourou => backend excluido
e o laco normal refaz a rota (outro backend ou `overflow`, senao 503). O probe exp24 nao consulta backends
router (afinidade segue pelo espelho local).

**Decisao (histerese).** Demanda estrangeira = pedidos **esperando no portao** (`enter()`), por modelo, na janela
deslizante (`demand_window_s`); pedido atendido, expirado ou cancelado deixa de contar, e ao fim de uma troca a
demanda dos modelos que sairam e descartada (evita `mineru1 -> m27 -> m35` por demanda velha). Empate entre
candidatos vai para quem espera ha mais tempo, nao para a ordem da lista. Troca
para o modo M (maior demanda "estrangeira", isto e, de modelos que M tem e o modo atual nao) somente se: (a) ha
>= `switch_min_requests` pedidos dele esperando e eles se estendem por >= `switch_min_dwell_s` entre o primeiro
e o ultimo (rajada curta nao troca); (b) passou `min_mode_s` no modo atual; (c) o modo atual esta ocioso
(nenhum pedido em voo) ou tem menos de `busy_threshold_requests` pedidos na janela; (d) passou o backoff de
falha; (e) opcional, `switch_margin_requests` > 0: com pedido em voo no modo atual, a demanda esperando deve ser
>= a demanda recente do modo atual + margem (1 = empate favorece o modo atual; default 0 = desligado). Avaliacao a cada `eval_interval_s` e a cada pedido novo.

**Sequencia.** Fecha o portao e espera os pedidos em voo (`drain_timeout_s`; estourou => troca abortada, nada
descarregado, backoff) -> `GET /slots` dos modelos que saem (so se `loaded`) e `save` dos slots com cache >=
`save_min_tokens` em `pp-<modelo>-slot<N>.bin` -> `unload` dos modelos que saem e espera `unloaded` -> `load`
dos que entram, um por vez, espera `loaded` -> `restore` dos arquivos desse modelo (se houver) -> reabre. Modelos
presentes nos dois modos nao sao tocados. Falha em unload/load: descarrega o que entrou, recarrega o modo anterior
e restaura seus slots (`rolled_back`); se o retorno tambem falhar o backend fica **unhealthy** (o `/health` do
router, que e do processo pai, nao o devolve ao pool) e uma tarefa tenta recarregar o modo a cada
`recover_interval_s`. Save/restore falhos so contam (`pool_mode_slot_ops_total{result="error"}`): cache frio e
aceitavel, modelo ausente nao. **Modelo sem `--slot-save-path`** (MinerU): `no_slot_save: [modelos]` no backend pula
/slots, save e restore deles; sem a opcao, o 1o 501 de save/restore marca o modelo como "sem estado" (para de
tentar, loga uma vez, conta `result="unsupported"` em vez de `error`). Backoff apos falha dobra a cada falha seguida (ate x64) e exige demanda nova.

**Metricas.** `pool_mode_switch_total{backend,from,to,result=ok|failed|rolled_back|unhealthy}`,
`pool_mode_switch_seconds_{sum,count}`, `pool_mode_switch_failures_total{backend,step=drain|save|unload|load|rollback}`,
`pool_mode_slot_ops_total{backend,op,result=ok|error|unsupported}`, `pool_backend_mode{backend,mode}`, `pool_mode_switching{backend}`.

**Fonte (llama.cpp mainline, `tools/server`).**
- `GET /models` (`id`, `status.value` unloaded|loading|loaded|sleeping, `status.failed`, `status.exit_code`):
  `server-models.cpp:1623-1695`, rota em `server.cpp:238`. `GET /props` sem `model` -> `role:"router"`:
  `server-models.cpp:1535-1556`.
- `POST /models/load` e `/models/unload` `{model}`, assincronos; 400 se ja roda / nao roda:
  `server-models.cpp:1605-1621, 1696-1712`; rotas `server.cpp:227-228`. Nao ha espera de load no servidor:
  `routerctl.wait_state` faz poll de `/models` (o SSE `GET /models/sse`, `server-models.cpp:1714-1730`, nao e usado).
- `GET /slots?model=X&autoload=false`: `proxy_get` autocarrega X sem `autoload=false` e com ele devolve 400
  `model is not loaded` (`server-models.cpp:1560-1575, 1475-1478, 1482-1488`); por isso o save/list so roda com
  o modelo `loaded` (estado lido em `/models`). Campos do slot: `id`, `is_processing`, `n_prompt_tokens` =
  tamanho do cache do slot, so se ja houve tarefa (`server-context.cpp:679-700`; lacuna em doc 21 sec. 2).
- `POST /slots/N?action=save|restore` com `{"filename","model"}`: o router roteia POST por `body.model` e
  responde 400 `model name is missing` sem ele (`server-models.cpp:1463-1467, 1577-1583`; rota
  `server.cpp:273`); o filho le so `filename` (`server-context.cpp:5144-5150`); exige `--slot-save-path` por modelo
  (`server-context.cpp:4538`). `autoload=false` tambem na query para nunca carregar por acidente.

**Limites.** Um nome de modelo por pedido: um modo com dois 27B (`-sm none` por placa) nao balanceia entre eles
(um backend `router` por instancia seria necessario, o que quebra a exclusao entre modos). Restore nao confere a
identidade do GGUF (`kvhandoff.py` grava sha256 em sidecar; aqui a garantia e um `slot-save-path` por modelo);
em modelo hibrido o restore so rende se o proximo pedido repetir os mesmos tokens. Slot com midia nao salva.
Contadores `/metrics` dos filhos zeram a cada troca. Sem aquecimento pos-load, sem SSE, sem `?reload=1`.
O ModeManager assume ser o unico controlador do router (nao conviver com `park apply` durante a troca).

### Destino em router mode (doc 27)

- O destino do handoff pode ser um backend `router: true`; a origem continua engine direta. No backend
  router: `handoff_model` (secao do preset que recebe o estado, nome canonico), `handoff_model_path`/
  `handoff_gguf_path` do **modelo** e `handoff_preset` (opcoes que `GET /models` -> `status.preset`
  deve declarar: `cache-type-k`, `cache-type-v`, `kv-unified: "true"`; o arquivo de slot carrega
  `n_stream`, entao origem `-np 1` exige `kv-unified` no filho). `handoff_target_dir` = `slot-save-path` desse modelo.
- Antes do restore o handoff exige o modelo carregado: lease do ModeManager (`acquire_for_handoff`);
  se outro modo esta ativo, a troca so e pedida se `allow_handoff_switch` (backoff, `min_mode_s`,
  nada em voo, demanda do modo atual abaixo de `busy_threshold_requests`). Senao, rota normal e
  `pool_handoff_total{result="model_unavailable|wrong_model|fallback"}`.
- Exemplo de producao: `deploy/config-handoff-router.yaml`. Resultados e permissoes: `27-handoff-router.md` (repo de estudo).

## Router de unidade — parque heterogeneo (`units.py`, opt-in, t2098/R7)

Modelo do arranjo final **3090 + RX 7900 XT + 1 MI50** (`ai_docs/design/heterogeneo-20261120.md` §1/§3.4).
Ligado **somente** por `settings.units.enabled: true`; desligado, nada existe (sem task, sem filtro, sem
leitura de host) e o pool se comporta exatamente como antes.

- **Unidade** = placa com pilha propria (`u-3090`/cuda, `u-rx`/hip gfx1100, `u-mi50`/hip gfx906). Unidade
  `shared: true` roda **um produto por vez** (o `mi50-router` de hoje: `m27`/`m35`) com troca por demanda.
- **Modo do parque** = conjunto fechado de *placements* que rodam juntos: `M-sep` (3 processos),
  `M-HIP` (RX+MI50 num processo multi-arch), `M-RPC` (bloco AMD + 3090 como estagio `ggml-rpc`).
  `block: true` = processo unico sobre varias unidades; essas unidades ficam **exclusivas**.
- **Placement** = `{product, backend, units, model, ctx, offload, working_set_mib}` — o produto (`27b`, `35b`,
  `flash`, …) e o que o pool roteia; `products.<p>.prefer` da a ordem de unidade.
- **Troca de modo/bloco**: drena os pedidos em voo (`drain_timeout_s`) e o backend (`ParkOps.drain`), **salva
  o KV residente** (`SlotStateStore`, slot-operations do pool), desliga o que sai e liga o que entra; unidade
  ausente e pulada (a falta fica isolada, nao derruba o modo); falha => rollback com restauracao do estado.
- **Troca de produto na unidade compartilhada**: mesma histerese do `ModeManager` (`policy.*`: janela de
  demanda, `min_mode_s`, dwell, limiar de uso, backoff de falha) e o mesmo protocolo acima.
- **Admissao por RAM/CPU** (`settings.units.admission`): placements de offload exigem `MemAvailable` >=
  `working_set_mib + mem_floor_mib` e `load1/ncpu <= cpu_load_max`; sem amostra do host e **fail-closed**
  (`fail_open: true` inverte, explicito). Placement residente nunca paga esse portao.
- **Handoff v4 entre unidades**: `plan_handoff`/`execute_handoff` exigem mesmo GGUF (SHA256), contrato
  `state_version 4` (`family`/`kv_layout` do t2041) e cache-type iguais nas duas pontas, unidades distintas,
  destino com slot livre e no produto ativo (unidade compartilhada no outro produto recusa
  `unidade_em_outro_produto`).
- **Filtro do `Pool`** (`Pool.unit_filter`): backend de unidade com outro dono nao e oferecido; durante a
  troca o portao de `enter()` segura o pedido em vez de tirar o backend (o 503 vem no fim do
  `mode_switch_timeout_s`, com o motivo da unidade/admissao no texto).
- **Fronteira**: o pool nao sobe/desce processo de engine (cada placa e um LXC). `activate`/`deactivate` sao
  fence de admissao (`st.drain_until`); em backend router a ativacao garante o modelo pelo `ModeManager`.
  Quem carrega processo e o park/`amd-engine`/`prefill35-ctl`. Rollback = `POST /pool/resume`.
- **Metricas**: `pool_unit_mode{mode,switching}`, `pool_unit_broken`, `pool_unit_switch_total{from,to,result}`,
  `pool_unit_switch_seconds_{sum,count}`, `pool_unit_switch_failures_total{to,step}`,
  `pool_unit_admission_total{backend,result,reason}`, `pool_unit_handoff_total{result}`,
  `pool_unit_state_ops_total{backend,op,result}`. `/stats` ganha `units` (modo, produto ativo por unidade,
  drenos, demanda esperando).
- **Testes de fluxo**: `tests/test_t2098_units.py` (M-sep↔M-HIP e M-RPC sem perder sessao, unidade ausente,
  troca de produto da unidade compartilhada, admissao RAM/CPU, handoff v4, config e filtro do pool).
  Exemplo de config e plano de rollout: `work/t2098/` do repositorio coordenador.

## Troca automatica de setup por demanda (`ondemand.py`, opt-in, t2198/P1)

O `POST /pool/setup` (t2160) troca o parque inteiro sem perder sessao, mas sempre a pedido do operador.
Este bloco deixa o parque reagir a **demanda**: um pedido ao modelo do `S-FN` (`qwen3.8-flashnext`,
produto `flashnext`) chega, o scheduler troca `S-MIX` -> `S-FN`, atende, e volta ao `S-MIX` depois de
`idle_s` sem uso. Ligado **somente** por `settings.units.on_demand.enabled: true`; desligado, o pool
recusa na hora produto fora do setup ativo (o 503 com `Retry-After` da t2160), como antes.

```yaml
settings:
  units:
    on_demand:
      enabled: true
      product: flashnext     # produto cuja demanda dispara a troca
      setup: S-FN            # setup de destino
      back_setup: S-MIX      # setup de volta (vazio = units.default_mode)
      wait_s: 900            # prazo do pedido na fila global (> troca de ~300 s, < request_timeout 1200 s)
      dwell_s: 0             # a demanda espera isto antes de pedir a troca
      defer_max_s: 120       # teto da espera por turno em voo no produto que o setup atual perde
      min_dwell_s: 60        # tempo minimo no setup de destino antes de voltar
      idle_s: 600            # volta apos esta ociosidade do produto do setup novo
```

- **Nada de 503 para o par**: pedido de produto do par (os produtos que trocam de lado entre `setup` e
  `back_setup`; `27b` fica de fora porque os dois servem) entra na fila global com `wait_s` de prazo e e
  despachado quando a troca termina. Pedido de produto fora do par continua levando o 503 imediato.
- **Troca = a mesma do `/pool/setup`** (`GlobalScheduler.switch_setup`, via `_run_setup_switch` com
  `pin=False`): drena o que sai, salva/estaciona o KV no cofre v4, para a engine antiga, sobe a nova pelo
  atuador e readmite. `pin` manual (`POST /pool/setup`) continua mandando — com setup fixado a mao, a
  troca automatica nao age.
- **Sem perder sessao**: o 27B nao sai da 3090 (placement mantido nos dois setups); a sessao do 35B vai
  para o cofre no dreno e **volta montada** quando um setup que serve o produto entra (o `restore` do
  `switch_setup` readmite as sessoes que uma troca anterior estacionou, `_parked_by_switch`), sem esperar
  o proximo turno.
- **Volta**: `idle_s` sem uso do produto do setup novo (`note_use` so conta o produto que os dois setups
  nao tem em comum) **ou** demanda de um produto que o setup atual perdeu e o de volta tem (ex.: um turno
  de 35B chegando em `S-FN`) — este caso respeita `min_dwell_s`.
- **Falha da troca**: a primeira falha so arma o backoff do `switch_setup` (tenta de novo); da segunda em
  diante os pedidos que esperavam levam 503 com `troca automatica falhou` no texto em vez de esperar
  `wait_s` inteiro.
- **Observabilidade**: `/stats` ganha `scheduler.on_demand` (`members`, `waiting`, `fails`, `last_error`,
  `last_use_age_s`), e `scheduler.last_switch.reason` registra `on-demand`/`on-demand-back`/
  `on-demand-idle`.
- **Testes**: `tests/test_t2198_on_demand.py` — config (opt-in, recusas, contrato do
  `deploy/config-r1-candidate.yaml`), politica (quem espera, prazo, dwell/defer/`idle_s`/`pin`,
  falha) e **simulacao do ciclo completo** com o scheduler real: `S-MIX` -> `S-FN` -> `S-MIX`, 0 sessao
  perdida (27B intocado, 35B restaurado do cofre) e o turno de 35B que chega com o `S-FN` no ar.

## Boot do pool: `/slots` de placa ausente nao segura a subida (t2446/F-148)

A reconciliacao de `virtual_slots` no boot (`App._start` -> `GlobalScheduler.
reconcile_virtual_sessions` -> `slot_view` -> `GET /slots`) roda **antes** de o pool ficar
pronto e nao tinha prazo. Um backend que aceita a conexao TCP e nunca responde (engine
carregando de verdade, LXC parado sem RST) prendia o `await` para sempre: a instancia nao
bindava, o log parava depois de `units: modo …` e o kill deixava `Unclosed connector` com as
conexoes em voo — reproduzido em staging no control-host (`work/t2446/evidence/boot-hang-base.txt`)
e ja' visto na t2441 (`work/t2441/evidence/control-host-boot-hang.log`, que resolveu desligando a
flag no staging). Dois prazos, os dois em `units.scheduler.virtual_slots`:

```yaml
settings:
  units:
    scheduler:
      virtual_slots:
        enabled: true
        reconcile_timeout_s: 5     # uma leitura de /slots; 0 desliga
        boot_timeout_s: 20         # a reconciliacao do boot inteira; 0 desliga
```

- **Estourar `reconcile_timeout_s` = "nao sei"**: `slot_view` devolve `None` (nunca uma
  leitura inventada), a placa entra em `slots_view_timeouts` e a pendencia de reconciliacao
  segue a regra da t2409 (o laco de saude refaz no primeiro sample bom).
- **Estourar `boot_timeout_s`**: encerra a reconciliacao do boot e deixa **todas** as placas
  do escopo pendentes (`virt_reconcile_scope()`), porque nenhuma foi conferida. Nada e' dado
  como "conferido" sem leitura; o `finally` do boot continua igual (falha nunca impede a
  subida) e a troca de epoch segue reconciliando placa por placa.
- **Observabilidade**: `/stats` -> `scheduler.virtual_slots.slots_view_timeouts`
  (`{backend: n}`, quantas leituras estouraram) e o journal
  `scheduler: /slots de <placa> nao respondeu em Ns na reconciliacao (t2446); a placa fica
  pendente` / `reconciliacao das sessoes virtuais no boot estourou Ns; seguindo sem ela e
  deixando <placas> pendente(s) para a saude`.
- **Testes**: `tests/test_t2446_boot_stt_stats.py` (engine que aceita e nunca responde:
  boot sobe, placa pendente, `slots_view_timeouts`, saude retoma e fecha a pendencia;
  prazo por leitura x prazo total; `reconcile_timeout_s: 0` = comportamento anterior;
  validacao dos dois knobs) e `bench/engine.py` `fail="slots_hang"`.

## Reconciliacao em paralelo e o contador da causa (`t2460/F-151`, `t2460/F-152`)

O laco de `reconcile_virtual_sessions` era **sequencial**: com N placas mudas o tempo era
`N x reconcile_timeout_s` (t2446) e a soma estourava o `boot_timeout_s` — a ultima placa do
parque virava pendente **sem ter sido tentada**, exatamente o defeito que a t2446 fechou para
uma placa. Agora cada placa tem a sua leitura de `/slots` em paralelo (`asyncio.gather`), entao
o tempo e' ~`1 x reconcile_timeout_s` qualquer que seja N:

```yaml
settings:
  units:
    scheduler:
      virtual_slots:
        reconcile_parallel: true    # t2460; false = laco sequencial (rollback)
```

- **Semantica**: uma corrotina por placa; cada uma mexe so' nas **suas** sessoes
  (`VirtualSlots.reconcile` filtra por `backend`), a tabela compartilhada nao e' disputada.
  Placa que levanta excecao **nao cancela** as outras: `return_exceptions=True` deixa todas
  terminar, loga `scheduler: reconciliacao das sessoes virtuais falhou em <placa> (<tipo>)`
  e relanca a primeira falha — o `App` segue no caminho de sempre (escopo pendente, saude
  retoma), nunca "meio-conferido".
- **`reconcile_parallel: false`** volta ao laco antigo: rollback de deploy sem mexer em codigo.
- **Observabilidade (F-152)**: `pool_virtual_slots_view_timeout_total{backend}` — a causa que
  o `/stats` ja' mostrava em `slots_view_timeouts`, agora contador Prometheus **persistido**
  (`<estado>/counters.json`, t2401). Um restart do pool nao zera a serie e o guard ve a subida
  sem abrir o `/stats`. Com `Metrics` presente o `/stats` le o contador; sem ele (bancada/stub)
  vale o dicionario local.
- **Testes**: `tests/test_t2460_pool_batch.py` (3 placas mudas cabem em 1 x o prazo por
  leitura e todas sao tentadas; 3 placas de 0,4 s com `boot_timeout_s` 0,9 s no laco
  sequencial cortam a terceira; o gather corrige o fantasma de cada placa; uma placa com erro
  nao cancela as outras; `backend=` continua isolando; default/validacao do knob; contador
  persistido no retrato e no `/metrics`; `/stats` lendo o `Metrics`).

## Produto STT: espera curta pela GPU antes do fallback CPU (`stt.py`, t2441)

O produto STT (`/v1/audio/transcriptions` e `/inference`) prefere o sidecar CUDA na 3090
(`settings.stt.on_demand`, t2428/t2437) e cai para o `ggml-small` da CPU quando a placa está
ocupada. Duas dessas recusas são **transitórias** e valem espera: `window` (janela `gpu-run`
na unidade, ou medida fina em qualquer CT pelo `fine_active`) e `busy` (turno do 27B em voo).
O fallback CPU custa ~5x de WER e 20-40x de latência (t2432/t2437), então a partir da t2441 o
pool espera até `settings.stt.on_demand.wait_s` (default **10 s**, `0` desliga = comportamento
da t2437) antes de responder pelo CPU.

```yaml
settings:
  stt:
    on_demand:
      enabled: true
      wait_s: 10        # 0 desliga; teto do schema = 120 s (timeout do LiteLLM = 380 s)
```

- **Só ocupação transitória**: `setup`/`disabled`/`stop_failed`/`start_failed`/`backoff`/
  `upstream` não esperam — ali a GPU não volta sozinha.
- **Passo de poll de 1 s**; a ETA da fila (`GpuWindows.remaining_s`) só **encurta** a soneca
  quando já é menor que o passo. Ela nunca alonga a espera: `max_s` é teto, não duração
  (usá-la como duração fez o pedido dormir o orçamento inteiro com a janela fechando em 4 s —
  A/B da t2441 §2).
- **Custo declarado**: se a janela durar mais que o orçamento, o pedido paga `wait_s` e ainda
  cai no CPU (medido: 15,5 s contra 5,5 s com `wait_s: 0`). Se a janela fechar dentro do
  orçamento, a resposta é da GPU e chega em ~5,2 s — mais rápido e com o texto certo.
- **Observabilidade**: `pool_stt_total{backend="wait",result="gpu"|"cpu"}` conta os desfechos
  da espera e o journal registra `STT: GPU indisponivel (<sequência de motivos>)[ depois de
  esperar N s]; respondendo pelo CPU` — o motivo agregado aparecia só em métrica.
- **`/stats` -> `stt` (t2446/F-147)**: `on_demand` **em vigor** (`enabled`, `url`, `unit`,
  `companion`, `service`, `setups`, `wait_s`, `ready_s`, `idle_s`, `inference_s`), `warm`,
  `requests`, `gpu_busy`/`cpu_busy`, `need_stop`, `gpu_refusal` (o motivo que o **próximo**
  pedido ouviria agora; `null` = a GPU aceitaria) e `counters` por backend/desfecho. É a
  verificação única do deploy: antes só o `/metrics` mostrava o `wait_s` rodando e o estado
  do sidecar tinha de ser cruzado com a config viva. Nada de áudio nem de caminho de arquivo.
- **Testes**: `tests/test_t2441_stt_wait.py` (janela curta/longa, `busy`, recusa operacional,
  `wait_s: 0`, contadores, ETA como teto, validação do `wait_s`) e
  `GpuWindows.remaining_s` em `tests/test_t2272_gpu_windows.py`; `/stats.stt` em
  `tests/test_t2446_boot_stt_stats.py`.

## Produto STT: hedge CPU × GPU em paralelo (`stt.py`, t2447)

A espera da t2441 resolvia o texto (a GPU entrega WER 0,0243 contra 0,1298 do CPU, t2432) mas
**somava** o CPU ao prazo: janela que não fecha custava `wait_s` + a transcrição da CPU. A partir
da t2447, na recusa transitória (`window`/`busy`) o pool dispara **já** a transcrição no
`ggml-small` e, em paralelo, espera a GPU:

```yaml
settings:
  stt:
    on_demand:
      enabled: true
      wait_s: 10            # orçamento da espera pela GPU (t2441)
      hedge: true           # t2447: CPU em paralelo; false = comportamento da t2441
      hedge_gpu_eta_s: 0    # 0 = sem limite; teto da ETA declarada pela fila
```

- **Regra do dono**: a GPU que libera **dentro** do prazo ganha — a resposta é a dela, mesmo que
  a CPU já tenha terminado (o texto do CPU é ~5x pior). Ao contrário do hedge clássico ("o
  primeiro que chegar vence"), o CPU que termina antes **não** é entregue: ele fica pronto de
  reserva. Se a placa não liberar até o prazo, a resposta da CPU sai no instante em que o prazo
  estoura (sem somar o tempo do CPU) — e, se a CPU ainda estiver transcrevendo, sai assim que ela
  termina.
- **Custo declarado**: a perna da CPU roda e pode ser descartada. A transcrição descartada
  continua ocupando o `:8098` até o fim (não há cancelamento no backend) e o slot `cpu_busy`
  fica reservado durante o hedge — uma nota concorrente vê o `429`/a espera de sempre.
- **`hedge_gpu_eta_s`** é o freio para o caso "GPU libera perto do fim": se a CPU já tem a
  resposta e a janela declara fechar longe demais, o CPU é entregue na hora em vez de segurar o
  usuário até o prazo. Com a janela declarando ETA dentro do teto, o hedge vale normalmente. ETA
  desconhecida (`None`) conta como "cabe" — o limite é economia de latência, não uma cerca.
  `0` (default) mantém a regra do dono sem limite: medir antes de ligar (t2447 §3).
- **Observabilidade**: `pool_stt_total{backend="hedge",result="gpu"|"cpu"}` (`cpu` = a nota saiu
  pelo CPU depois do hedge; `gpu` = a placa liberou e a CPU foi descartada), o contador
  `hedge/eta_skip` (hedge pulado pelo teto de ETA) e os gauges `pool_stt_hedge_enabled` /
  `pool_stt_hedge_eta_limit_s`; journal `STT: GPU liberou em Ns dentro do hedge; entregando a
  GPU (CPU ja' pronta em Ms)` / `STT: GPU indisponivel (...) em Ns; respondendo pelo CPU
  (hedge, Ms)`. `pool_stt_total{backend="fallback",result="<motivo>"}` continua contando toda
  nota respondida pelo CPU por recusa da GPU, com ou sem hedge (compatibilidade dos painéis).
  A t2460 acrescentou o custo ao longo do tempo: `pool_stt_discarded_cpu_seconds_total` (soma
  da perna da CPU **jogada fora** — a GPU venceu ou a perna falhou) e `pool_stt_hedges_1h`
  (hedges que terminaram na última hora, janela deslizante; `eta_skip` não conta).
- **`/stats` -> `stt.hedge`**: `enabled` (sidecar ligado + `hedge` + `wait_s > 0`),
  `eta_limit_s` e `last` (`{backend, reason, cpu_s, waited_s}` do último pedido; `backend` é
  `gpu`/`cpu` quando o hedge correu e `eta_skip` quando o freio de ETA o pulou; `cpu_s` é quanto
  custou a perna da CPU, inclusive quando descartada). A t2460 acrescentou `discarded_cpu_s`
  (acumulado do processo — não sobrevive a restart) e `hedges_1h` (janela deslizante de 1 h,
  `Stt.HEDGE_WINDOW_S`), o denominador de "quanto de CPU por hedge" no `/stats`.
- **Testes**: `tests/test_t2447_stt_hedge.py` (CPU em paralelo com a GPU ganhando, CPU entregue
  sem somar o tempo, CPU mais lenta que o prazo, recusa operacional sem hedge, CPU ocupada,
  `hedge: false`, `wait_s: 0`, teto de ETA nos três momentos, contadores, `/stats`, validação),
  `tests/test_t2460_pool_batch.py` (CPU descartada acumulada, CPU que entrega não conta como
  descarte, janela de 1 h do `hedges_1h`, as duas métricas no exporter) e a fixture `only_t2441`
  de `tests/test_t2441_stt_wait.py` (o caminho da t2441 segue testado).
