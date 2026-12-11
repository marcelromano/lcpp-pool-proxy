# Changelog

## Public refresh

- Add modular scheduler shadow and active modes, including declared setup reconciliation
  after GPU windows and an explainable pool plan endpoint.
- Extend portable handoff and cold KV storage, in-stream admission waiting, and media
  and embedding routing.
- Expand deterministic scheduler tests and update configuration and operations guides.
Human-readable summary of what changed for someone **using** the pool proxy. One section
per **release**, not per commit: a commit message explains a change to the person reviewing
the diff, a release section explains it to the person running the service.

Releases are tags (`vX.Y.Z`) on `master`, and the section for a version is written **before**
the tag (the version in `pool_proxy/__init__.py` and the top section here must agree — a test
enforces it). While a version is untagged, its section says `(unreleased)`.

The public surface (config keys, routes, status codes, headers, metric names, `/stats` keys,
log lines used by runbooks, state directory layout, systemd `ExecStart`) is a contract: every
change to it is listed under **Changed** or **Removed**, never snuck in under **Fixed**.

---

## [0.3.0] — (unreleased)

Robustness of the setup switch and honesty of the vault's byte accounting. Nothing here
changes what a healthy park does; the changes are about the pool refusing to repeat the
29/11 incident (4 setup switches in 9 min, 19 production vault snapshots deleted by a
staging instance).

### Added

- **O perfil do parque passa a seguir o TRAFEGO — sem `default_mode` como conceito de
  produto** (t2941, decisão do dono de 09/12). Até aqui a troca automática tinha dois
  gatilhos parciais e nenhum conceito de "para onde ir": `units.on_demand` (chegou pedido de
  um produto que o setup ativo **não tem**) e `units.load_switch` (o produto presente está
  **sobrecarregado** e o outro ocioso). O caso mais comum não era nenhum dos dois: tráfego
  **exclusivo** de Qwen4 num parque montado em `S-MIX` não está sobrecarregado — está no
  perfil errado. `settings.units.scheduler.policy: traffic` liga a terceira política
  (`pool_proxy/traffic.py`), **dono único** da troca automática (com `on_demand`/`load_switch`
  ligados junto a validação recusa: dois donos da mesma troca — regra que a **t2942** limitou
  a `mode: active`, ver **Changed**): ela mede a **mistura de
  demanda** por produto numa janela deslizante (requisições, tokens prometidos, sessões e
  recusas `503 setup_unavailable`) e escolhe um **perfil declarado** em
  `settings.units.traffic.profiles[]` (`{setup, products, priority}`) — um produto dominante
  (`share_min`, default 0,9) vai para o perfil **solo-máximo** dele (`{setup: S-Q4, products:
  [qwen4]}`, `S-AG` para o 27B, `S-MIX` para o 35B); dois ou mais ativos vão para o
  **compartilhado** que contém todos eles com o menor número de produtos a despejar
  (`S-MIX`, `S-INK-35`); mistura que não cabe em nenhum perfil (`qwen4` + `35b` disputam a
  mesma GPU) **não troca** e publica `conflict:<a+b>`. Tráfego zero por `idle_s` devolve o
  parque ao `rest_setup` — o único papel que sobra para o `default_mode`. Histerese pelo
  **custo medido** da troca: `cooldown_s` 900 s (3× o pior ciclo medido sem gate térmico,
  92,5 s na t2932 §7), `min_dwell_s` 300 s (cobre o prefill de 250k da t2934 §1), `settle_s`
  120 s, trio anti-flap da guarda do incidente de 29/11 (`flap_max_swaps`/`flap_window_s`/
  `flap_cooldown_s`) e `max_hold_s`. **Prioridade para a sessão viva**: sessão de produto que
  o alvo perde, usada há menos de `live_grace_s` (600 s), **bloqueia** a troca
  (`live_session:<produto>`), e sessão maior que o slot do destino bloqueia com
  `session_too_big:<produto>:<tokens>` em vez de voltar a frio (200 000 tokens cabem em
  262 144; 300 000 não). A execução é a **mesma** `GlobalScheduler.switch_setup` (dreno →
  save → stop → start → restore) — a política é mais um dono da troca, não um caminho novo.
  Superfície nova: `/stats.scheduler.traffic` (`demand{produto}`, `active`, `target`,
  `reason`, `blocked_by`, `blocked_by_counts`, `cooldown_left_s`, `flap_until_s`, `ticks`),
  métricas `pool_traffic_share{product}`, `pool_traffic_requests{product}`,
  `pool_traffic_unserved{product}`, `pool_traffic_profile{setup}`, `pool_traffic_target`,
  `pool_traffic_blocked{reason}`, `pool_traffic_shadow` e
  `pool_traffic_decisions_total{from,target,reason,result}`. **`mode: shadow` é o default**:
  decide, registra e **não troca** nada — a ativação é uma chave, e o rollback de 1 passo é
  `traffic.mode: shadow` (ou `scheduler.policy: mode`). Desenho completo, matriz de todos os
  setups atuais, custo de troca e plano de ativação em etapas (`docs/politica-trafego.md`).
  42 testes novos (`tests/test_t2941_traffic_policy.py`): matriz pura, janela, cada guarda e
  os cinco traços pedidos (só Qwen4, só 35B, misto, alternância rápida com o contraste
  guardas × sem guardas, sessão longa migrando). No dia da entrega **nada foi implantado**;
  a ativação em sombra na config do deploy é a t2946 (ver **Changed**).

- **A sombra da política por tráfego passou a conviver com o dono atual** (t2942/F-803).
  A t2941 exigia `policy: traffic` como **dono único**: ligar a sombra (`traffic.mode:
  shadow`) recusava `on_demand`/`load_switch` ligados junto, ou seja, a produção perdia as
  trocas automáticas que servem `flashnext` e `inkling` (e o `load_switch`) só para observar —
  exatamente o oposto da etapa 1 do desenho, que quer medir a política **contra a troca
  real**. Agora `mode: shadow` convive: a validação de dono único vale só em `mode: active`
  (lá os dois seguem recusados), `on_demand`/`load_switch` continuam donos, o `unit_router`
  não é silenciado, e a sombra decide, publica e registra o que **faria** — incluindo a
  **concordância** com a troca que o dono fez de fato: `agree` (a mesma), `disagree` (outra)
  e `no_decision` (a sombra ainda não tinha opinião), por origem da troca (`on_demand`,
  `load_switch`, `other`). Superfície nova: `pool_traffic_shadow_agreement_total{origin,
  result}`, `/stats.scheduler.traffic.owner` (quem manda agora) e `.agreement{agree,
  disagree,no_decision,agree_ratio,by_origin,last}`. A decisão da sombra passa a contar
  **por borda** (alvo/motivo novos) em vez de por ciclo de 0,25 s — sem isso o critério
  "200 decisões" da etapa 1 veria ~345 mil por dia; `shadow_holds` mostra há quanto tempo a
  mesma opinião se sustenta. Junto vai o bloco de produção em sombra (perfis = os 12 setups
  atuais da viva, `docs/politica-trafego.md` §2/§3): `deploy/t2942-traffic-shadow.yaml` e o
  diff exato contra a viva em `deploy/t2942-traffic-shadow.diff`. A **ativação** desse bloco na
  config do deploy é a t2946 (ver **Changed**); a viva do control-host só muda no deploy. 18 testes
  novos (`tests/test_t2942_traffic_shadow.py`).

- **Espera in-band: `200` + SSE de posicao antes da admissao** (t2877, alavanca L1 da t2866).
  Enquanto o pedido espera (fila global ate' `interactive_timeout_s`; troca de setup medida
  em 62,6 s e 16,6 s na t2862) o cliente recebia **zero bytes** e quem desistia era ele —
  timeout do LiteLLM, `proxy_read_timeout` de um nginx, cliente HTTP de um agente. Com
  `settings.wait_stream_s > 0` **e** `stream: true` em `/v1/chat/completions`, o pool abre
  `200 text/event-stream` depois de `wait_stream_after_s` sem admissao e escreve, a cada
  `wait_stream_every_s`, um `chat.completion.chunk` OpenAI-vA'lido com o estado em
  `delta.reasoning_content` (`fila #N`, `setup <de>→<to>`, `on_demand <produto>`). Ao admitir,
  o **mesmo writer** recebe os chunks do engine e o `[DONE]` — sem segundo `prepare`, sem
  reescrever status. Se a admissao falhar **depois** do 200 (recusa, timeout,
  `dispatch_failed`), o stream fecha com frame de erro SSE (`type: pool_error_after_200`) +
  `data: [DONE]`, porque o status ja' estava no fio. `stream: false` intacto; `wait_stream_s:
  0` (**default**) nao acrescenta um byte, um cabecalho ou uma serie. Series novas
  `pool_wait_stream_total{resultado=servido|erro_apos_200|cliente_saiu}` e
  `pool_wait_stream_seconds` (sobrevivem ao restart pelo retrato de contadores), cabecalho
  aditivo `X-Pool-Wait-Stream: 1` e `GlobalScheduler.queue_position()` (leitura pura) como
  fonte da posicao. Medido com **LiteLLM 1.98** na frente (`work/t2877/`): troca simulada de
  60 s com `timeout` de 15 s no LiteLLM = stream morto 1/1 sem a flag e **completo** 1/1 com
  ela, a custo zero de TTFT quando a admissao e' imediata. Nada aqui muda `hold`/`wait_s` de
  perfil (t2317 fica como esta) nem timeout algum; a decisao de ligar e' do dono.

  **Ligada na config do deploy pela t2880 (08/12)**: `settings.wait_stream_s: 900` (a maior
  espera `hold: true` declarada, `flashnext`; abaixo do `request_timeout: 1200` do LiteLLM),
  `wait_stream_after_s: 2` e `wait_stream_every_s: 1.5`. Medida com a **config real do
  LiteLLM** do parque (55 aliases + os cinco callbacks, copia local) em `work/t2880/`: fila
  curta, troca de 60 s e de 300 s e `on_demand` de 70 s terminam com conteudo no instante da
  admissao e **1** pedido ao pool; sem a flag um cliente de 15 s (OpenAI SDK `max_retries=2`)
  faz **3** pedidos ao pool para 1 chamada e morre sem conteudo. O texto da espera sai so' em
  `reasoning_content` (nunca em `content`, inclusive em alias sem `supports_reasoning`). Efeito
  colateral declarado: com o 200 antecipado o `Retry-After`/`X-Pool-Reason` do pool nao cabe
  mais na resposta de quem esperou, e uma recusa tardia vira frame de erro no stream.
  **Rollback de uma linha: `wait_stream_s: 0`.**
- **`GET /pool/plan`: a decisao do pool como contrato de leitura** (t2876, alavanca L3 da
  t2866). Responde "o que aconteceria se eu pedisse X agora" sem **nada** mudar de estado:
  por produto, as placas candidatas com a chave de ranking do despacho (`_rank_board`),
  `slots_free`/`ctx_max`, as vitimas ordenadas pelo custo de despejo (`eviction_rank`) e o
  `park_s_est` da que sairia; as recusas por placa do setup ativo (`refusal` + `ticket:
  held|none|unknown`); a admissao prevista (`lease` em qual placa/slot, `queue`, `hold` da
  troca ou `refuse` com o motivo do 503) e a troca prevista (`plan.action` em
  `switch_setup`/`failover_on_demand`/`idle_return`/`none`, com o `reason` do journal).
  `?setup=` preve o aceite de uma troca com o MESMO preflight do `POST /pool/setup`
  (`gpu_window`, `switching`, setup desconhecido) — o caso do t2862 (`ok:false` mudo, ~2 h
  de plantao) sai numa tela. O endpoint e' read-only por construcao: chama so' as funcoes
  puras do caminho quente (`_rank_board`, `_victim_rank`, `board_accepts`,
  `GpuWindows.plan_pure`, `_idle_return_scan`, `restore_due`, `_preflight_refusal`) e nunca
  `tick`/`note_demand`/`switch_setup`/contador/escrita; o teste de nao mutacao compara
  contadores, fila, placas, cofre e `gpu_windows` antes/depois e o de equivalencia prova
  que a previsao e' a decisao que o `submit` toma (tudo elegivel / janela bloqueando /
  engine fora). Auth = a do `/stats` (`client_key_env`); erro como dado (`404` produto
  desconhecido, `409` + `computed_at: null` com estado nao reconciliado). Kill switch de
  uma linha: `settings.plan_endpoint: false` (404, nenhuma outra rota depende disto).
- **Um alias, dois presets de contexto (degrau por tamanho do pedido)** (t2839). O pool passou
  a poder escolher o perfil pelo **tamanho** do pedido: `units.products.<p>.preset_overflow`
  (`{above_tokens: N, product: <alvo>}`) resolve, na admissao, o produto do **preset longo**
  quando `prompt + max_tokens` passa de `N`. O cliente pede o nome de sempre (`inkling-2-mini`)
  e um pedido de 200k tokens deixa de levar `503 ctx_insufficient` na hora: vira pedido do
  produto do preset longo, com o `hold` e a troca do perfil `on_demand` **dele**. Duas folhas
  novas no perfil completam a cadeia do MESMO produto: `extra_setups` (o perfil pode ser
  acordado tambem a partir do preset padrao montado, ex. `S-INK-35` — antes so' o
  `back_setup`) e `back_prev` (a volta devolve o parque ao setup de **origem**, ex. `S-INK-35`,
  em vez de sempre ao `back_setup`, senao cada turno pequeno depois de um longo pagaria duas
  trocas). Contador novo `pool_scheduler_preset_overflows_total{product,preset}` (no retrato
  do `/metrics`, sobrevive ao restart) e a linha de journal da escalada. Nada muda sem as
  folhas declaradas (config antiga = comportamento da t2811) e a validacao recusa degrau que
  nao pode funcionar (alvo inexistente, alvo sem ctx para o limiar, cadeia de degraus,
  `extra_setup` que ja' serve o produto). Ver o runbook `t2811-inkling-long.md` §7.
  **O deploy e' do coordenador** — o pacote nao esta' no ar.

- **A recusa passou a dizer POR QUE no registro do pedido** (t2827). O `X-Pool-Reason`
  (janela `gpu-run`, `setup_unavailable`, `host_cap`, `victim_busy`, `queue_timeout`, fila
  cheia...) ja' era calculado desde a t2395/t2523 e viajava so' no cabecalho da resposta: o
  `request-log.jsonl` gravava `status: 503` sem o motivo. Nas 104,5 h de 03-07/12 isso custou
  uma classificacao manual (journal x codigo) de 2 654 503 = 55 % dos pedidos. Agora toda
  resposta >= 400 que traz o cabecalho ganha o campo **`refusal`** no registro (rotulo
  normalizado: `[A-Za-z0-9._/:+-]`, truncado em 64; `absent (engine_not_on_gpu)` vira
  `absent_engine_not_on_gpu`). O campo `reason` de 200 (motivo da rota) continua separado.

- **A codec key can no longer be a silent no-op** (t2786). The cold vault can encode the
  recurrent state in bf16 (`codec_recurrent: bf16`) and the store rows in TurboQuant
  (`codec: tq2..tq5`), and both need a backend in the host: the native kernel
  (`libtqkern.so`, `tools/build_tqkern.sh`) or numpy. On a host with neither, enabling the
  key used to change **nothing**: `coldcodec.encode_file` downgraded the codec to `none`,
  logged a WARNING, the stored envelope kept the raw-copy size and `/stats` kept publishing
  `codec_recurrent: bf16`. Now: (1) `numpy` is a declared dependency in `requirements.txt`
  (wheel, no compiler); (2) the pool **refuses to start** with a codec key enabled and no
  backend — new exit code **4**, `POOL_CODEC_PREFLIGHT=0` starts anyway and says so;
  (3) new `/stats` block `scheduler.vault.cold.codec_backend` (`state`: `ok` |
  `falta-backend` | `sem-codec` | `desligado`, `backend`, `native_path`, `numpy_version`,
  `keys`, `missing`, `requirement`, `enforced`) plus the counter `codec_no_backend`, which
  separates "fell back to a raw copy because the host cannot encode" from the generic
  `codec_fallbacks`; (4) `tools/codec_smoke.py` proves the real F32 -> BF16 -> F32 path with
  the deploy's own interpreter and `tools/predeploy_gate.py` turns a config that needs a
  backend on a host without one into `PREDEPLOY-GATE VERMELHO` (rc 10) before any restart.
  `coldcodec.CodecNoBackend` (a `CodecRefused`) is what the encoder raises now, and nothing
  in the production config is enabled: `codec: none` + `codec_checkpoints: last` stays as is,
  and `codec_checkpoints` never needs a backend (it is a literal byte cut). See
  `docs/codec-backend.md`.

- **A setup also switches on capacity, not only on demand** (F-416/t2578, ADR 7):
  `units.load_switch` is a second automatic policy, independent of `units.on_demand`. When the
  product that is *present* is out of capacity — mean slot occupancy, oldest queue wait and
  LRU evictions of its KV measured over a `window_s` and held for `confirm_s` — and the
  product the target setup would drop is idle (`lost_idle_s`), the park moves to the overload
  setup (`S-MIX` -> `S-AG`: the 27B wins the second board) and comes back on calm
  (`return_calm_s`), on demand for the dropped product (`return_demand_hits` of the 503s it
  answers while absent) or on `max_hold_s`. It reuses `switch_setup` (drain -> save -> stop ->
  start -> restore), refuses to touch a `gpu-run`-fenced board, postpones itself while a
  request it cannot serve is waiting and honours `floor_ctx`/`floor_np` for the dropped
  product. **It ships in `mode: shadow`**: it decides, logs and counts and moves nothing;
  `mode: active` is the activation. New metrics `pool_load_switch_active`,
  `pool_load_switch_shadow`, `pool_load_switch_signal{signal}` and
  `pool_load_switch_decisions_total{reason,result}`; new `/stats` block
  `scheduler.load_switch`; new per-board counter `BoardState.evicted_lru` (the eviction
  signal). The block is in the combined deploy config
  (`deploy/config-t2318-combined.yaml`, in `mode: shadow`) and also kept as a reference
  fragment in `deploy/load-switch-shadow.yaml`.

- **The vault's retention policy scores what it would lose, in SHADOW** (t2591): today the
  vault evicts by pure LRU (`sweep_vault` sorts by `last_active_at`) and the D2 ledger by
  `atime`, so neither looks at snapshot size, measured cold-prefill cost or the chance the
  session comes back. `settings.kv_value_shadow` (default **off**) turns on a shadow that,
  for the same candidate list and the same byte cap, computes
  `P(continue|turns,idle,pattern) x E[remaining turns] x cold_cost(s) / bytes` per session
  (priors fitted on the park's real request log, 3 396 requests with `sid`, 28/11–02/12),
  picks the victim the new policy would pick, compares it with the LRU victim and logs one
  `kv_value_shadow` line per sweep plus `scheduler.vault.value_shadow` in `/stats`
  (`protect_s`/`sacrifice_s`/`net_s`). It evicts, promotes and demotes **nothing**: with
  the flag off no module is even imported, and with it on the vault's file set and eviction
  counter are identical. New `Settings` keys `kv_value_shadow`, `kv_value_horizon_s`,
  `kv_value_admit_floor`, `kv_value_prefill_tps`, `kv_value_log_every_s`,
  `kv_value_max_candidates`; the offline replay that produced the priors, with the table of
  LRU x new policy over 2–20 GiB, is `tools/kvvalue_replay.py` (needs the control-host request log;
  read-only, nothing is versioned from the log itself).
- **`pool_gpu_*` — the board in `/metrics`** (L5/t2875, the lever from the t2866/F-727
  study): `pool_gpu_vram_free_bytes{backend,unit}`, `pool_gpu_vram_total_bytes`,
  `pool_gpu_temp_celsius`, `pool_gpu_power_watts`, `pool_gpu_engine_on_gpu{backend}` and
  `pool_gpu_sample_age_seconds`. Until now every card number (free/total VRAM,
  temperature, power, "engine on the GPU") existed only inside `/stats.health` and the
  health bridges, so **no automatic alert could look at a board** — `tools/pp_alert.py`
  reads `/metrics` only. The gauges are a mirror of the sample the health loop already
  takes (`_build_board`, the STT gate): the scrape never triggers a collection, so the
  gauge cadence is the sample's. `vram_free` is `total - used` in bytes; temperature is the
  hottest sensor in the payload; power is **absent** when the bridge does not publish it
  (`0` is a legitimate reading). A sample older than the bridge's `absent_hold_s` publishes
  **only the age** — the other gauges disappear, because a stale number becoming an alert
  is the lever's declared risk, and `0` would be a false reading. The stable identity is
  `unit` (the same card appears under more than one backend during a setup switch), so
  aggregate by `unit`, never by board index. Config kill switch:
  `settings.metrics_gpu_gauges` (default `true`). Per-scrape cost: O(boards), no I/O.
- **`tools/pp_alert.py` alerts on low board VRAM** (L5/t2875):
  `pool_gpu_vram_free_bytes < --min-gpu-vram-gib` (default **0.5 GiB** — the RX with the 27B
  mounted runs at ~1 GiB free, so a 1 GiB floor would alarm in normal operation) **and** a
  fresh `pool_gpu_sample_age_seconds` (`<= --gpu-max-age-s`, default 60 s). One item per
  **card** (`unit`) carrying its worst reading: a setup switch puts the same card under two
  backends. A stale sample (or an exporter without the age series) does not alert.

- **The KV tiering is a plugin with a narrow interface** (`pool_proxy/kvtier_api.py`,
  F-274): the core (`app.py`, `scheduler/`) imports only `kvtier_api` — `TierBox`,
  `build_tiers`, `contract_bound`, `build_cold`, the flags and the null implementations. The
  implementations (`kvtiers`, `kvtier_ledger`, `kvtier_worker`, `kvtier_prefetch`,
  `kvtier_plugin`, `vaultcold`, `vaultindex`, `vaultplugin`) are imported lazily by that one
  module. With every plugin flag off, booting the pool leaves **no plugin module in
  `sys.modules`** (no `fcntl`, no sqlite, no thread) and a plugin that cannot load on the
  platform cannot take the pool down; an `ast` guard rejects a core module importing the
  plugin, and the plugin's tests carry their own `plugin` marker (POSIX/CT only, skipped
  with the reason elsewhere). Live behaviour is unchanged: the live config has the flags
  off.
- **The cold tier directory has one owner too** (F-399): the boot now takes the OS lock on
  `units.scheduler.vault.cold.dir` when the cold plugin is enabled, alongside
  `handoff_source_dir`/`handoff_target_dir`. A second live instance in the same cold root
  (whose TTL would delete the other's generations) exits `3` naming the directory, the owner
  and the fix. Disabled, the guard does not create or touch the path.
- **`tests/baseline-windows.txt` / `tests/baseline-posix.txt`** (F-398): the pre-deploy gate's
  environment baseline is versioned data (one nodeid per line, with comments and provenance)
  instead of a tuple inside `tools/predeploy_gate.py`; `--baseline FILE` still wins and a
  guard test rejects dead or overlapping entries.
- **`tests/cortados.json` + `tools/revisar_lentos.py`** (F-401): the `-m fast` cut is data
  with reason, measured seconds, platform and a **review date** (the suite fails when the
  review expires), derived into `SLOW_FILES` by `tests/conftest.py`. The runner measures the
  slow front per file, compares with the declared numbers (drift) and rewrites them on the
  CT with `--atualizar` (it refuses on a red suite or outside Linux).
- **The vault directory's owner lock lives inside the directory and reports its state**
  (F-422/t2522). The F-238 lock (`flock`/`msvcrt.locking`, one live owner per vault directory)
  used to sit in the vault's **parent** directory; in production the parent is `/kvslots`
  (`root:root 755`, outside the unit's `ReadWritePaths`) while `/kvslots/handoff` is
  `root:kvslots 2770`, so the deploy e5c0c99 (01/12) logged `vault_guard: nao abri
  /kvslots/handoff-<hash>.pool-owner.lock (OSError); diretorio fica sem trava` and the
  protection stayed **inactive on the host it protects**. The lock is now the dotfile
  `<dir>/.pool-owner.lock` **inside** the vault directory (and inside `vault.cold.dir` when
  the cold plugin is on), where the unit can write. A pool whose directory is still not
  writable keeps serving (degradation is by design) but now says so: the journal has a
  `WARNING` with the errno in words (`sem permissao de escrita (PermissionError)`) and
  `/stats.scheduler.vault.guard` exposes `state` (`ativo`/`inativo`), `reason`, a one-line
  `line` (`guard: inativo (…)`) and `dirs[]` (lock path, held, error) — the operator no
  longer needs the journal to know that F-238 is off. `POOL_VAULT_OWNER=0` shows up there as
  the reason instead of a silent "active", and a pool without a vault reports `inativo (sem
  cofre configurado)`.
- **One live owner per vault directory** (`pool_proxy/vault_guard.py`): the process takes an
  OS lock on `settings.handoff_{source,target}_dir` before serving. A second live instance
  (staging, measurement, canary) makes the boot fail with exit code `3` and a message naming
  the directory, the owner pid/`state_dir` and the fix (give it its own dirs) instead of
  silently becoming a second owner that prunes the other's snapshots. `POOL_VAULT_OWNER=0`
  disables it for a pool without a vault.
- **`pool_setup_switch_seconds{from,to,result}`** histogram: the measured wall time of a
  setup switch (drain → migrate → stop/start → re-admit). `last_switch.seconds` in `/stats`
  keeps carrying the last one; this exposes the distribution for sizing `wait_s` and
  `min_switch_interval_s` with the measured cost (74–118 s on 29/11).
- **`/stats.scheduler.on_demand.profiles[].last_decision`**: the reason of the last switch of
  that profile (`setup`, `reason`, `age_s`, `outcome`) — the *why* of a return is visible
  over HTTP, not only in the journal.
- **`tools/pp_alert.py` + `deploy/pp-alert.{service,timer}`**: `pool_setup_switches_15m > 2`
  becomes a `fila-ingest/1` item in the owner's channel (`/var/lib/alertas-fila/dropbox`,
  the same durable channel as `restart-loop-alert.sh`), with a cooldown and no secrets.
  t2523/F-419/F-423 added two more rules to the **same** script (same item/cooldown
  machinery, one key per rule): `sum(pool_scheduler_dispatch_failures_total) > 2` in 10 min
  and `pool_scheduler_vault_guard_active == 0`.
- **`pool_scheduler_dispatch_failures_total{backend,type}` + the alert rule** (F-419/t2523).
  A dispatch that fails after reserving the slot (park/save, v4 migration, transport — the
  path t2520 turned into a 503) is counted with its **board** and the **exception class**;
  `pool_scheduler_backpressure_total{action="reject"}` only said "refused". The counter
  survives a restart (`counters.json`) so a burst is not erased by a redeploy, and
  `tools/pp_alert.py` turns `> 2` failures in 10 min into an owner item (the 10 min window
  comes from a 10 min sample history the script keeps, `<estado>/dispatch-failures.json`:
  the counter is monotonic and the timer runs every 2 min, so a delta between two reads
  would miss a 1-per-2-min trickle).
- **`pool_scheduler_vault_guard_active` gauge + the `== 0` alert** (F-423/t2523): `1` when
  every configured vault directory is locked by this process, `0` when any of them is not,
  **absent** when the pool has no vault (nothing to protect, nothing to alarm). The rule
  closes the hole that let F-422 survive a whole deploy: the degradation was already in
  `/stats.scheduler.vault.guard`, but only for whoever opened the panel.
- **`pool_scheduler_vault_guard_dir_active{dir}` — the guard per directory** (F-427/t2529):
  the aggregate only said *that* a directory lost the lock; this says *which* (`1` locked
  here, `0` without the lock or guard disabled by `POOL_VAULT_OWNER=0`). Same source and
  same absence rule as the aggregate (no vault = neither series), and the `pp_alert` guard
  item now names the degraded directories instead of sending the operator to `/stats`.
- **`tools/pp_alert.py` monitors itself** (F-428/t2529): rc 3 (could not read `/metrics`)
  and rc 4 (could not publish) used to be invisible — `oneshot` +
  `SuccessExitStatus=0 10` + a timer that keeps saying `active (waiting)`. Every run now
  writes `<estado>/pp-alert.prom` (textfile for the expositor: `pp_alert_last_ok`,
  `pp_alert_last_run`, `pp_alert_last_rc`, `pp_alert_runs_total{result}`,
  `pp_alert_items_total{rule}`) and rc 3/4 also tries to publish its own
  `pool:alert:pp_alert` item (best-effort, cooldown, no recursion on rc 4). The alert that
  catches a dead watchdog is external: `time() - pp_alert_last_ok > 900`.
- **The guard's state is a boot line too** (F-424/t2523): the first boot stage logs
  `guard: ativo (2 dirs)` / `guard: inativo (<motivo>)` and publishes the same fact as
  `/stats.startup.guard` + `/stats.startup.guard_line`, so `journalctl | grep 'guard:'` and a
  jq one-liner answer "is F-238 on?" without JSON or a second endpoint.
- **`tools/guard_smoke.py` + the pre-deploy gate check** (F-424/t2523): the smoke loads the
  repo's live config with the real parser, asks it whether it requires a vault, **remaps**
  the vault directories to a `mkdtemp` (the production vault may be locked by the running
  pool — the smoke never touches it), boots the real `vault_guard.acquire` and prints the
  boot line. `tools/predeploy_gate.py` runs it after the fast suite and returns **red (10)**
  on `guard: inativo` when the config requires a vault, `12` when the smoke cannot run; the
  suite result still wins when it is red. The fast suite alone could never catch F-422: it
  runs in `tmp_path`, where everything is writable. `--sem-guard` and `--config` exist for a
  tree without a vault and for pointing at another config.
- **Alias with a product fallback** (F-421/t2523): `units.products.<p>.fallback_products`
  lists the products that may serve a call whose product is not in the active setup. It is
  consulted in admission **before** the `setup_unavailable` 503, for one hop only: no setup
  switch, no session/np change, and `pool_scheduler_product_fallbacks_total{product,
  fallback}` + an INFO log record it. Empty list (every product today) = the previous 503.
  The delivered config diff (`docs/proposta-auxiliar-35b.md`) exposes `local/aux` on the 35B
  with `fallback_products: [27b]` and is **not** applied to the live config.
- **Log-redaction contract for the other two parser errors** (F-420/t2523):
  `tests/test_t2523_logredact_contrato.py` fixes `LineTooLong` (the message carries the raw
  header line — a long `Authorization` would leak the value) and `Duplicate 'X' header`
  (the name is the diagnostic and must not be redacted; no value appears today), besides the
  `Missing expected CR` case from t2520, with pure, `LogRecord` and raw-socket end-to-end
  coverage.
- **`tools/predeploy_gate.py`**: the fast suite as a pre-deploy gate (`rc 0/10/11/12`,
  `--json` with `schema predeploy-gate/1`, `--fatia` for a narrower run). On Windows it
  separates the documented environment failures from a real regression.
- **`pool_proxy/obs/logredact.py` — no authorization header value in the journal** (t2520).
  A `logging.Filter` installed by `App.build()` on `aiohttp.server`/`aiohttp.access` (and the
  root/`asyncio` loggers) redacts `Authorization`/`proxy-authorization`/`x-api-key`/`api-key`/
  `x-pool-*-key` values, `Bearer …`, `sk-…` and `?api_key=…` from the message, the args **and
  the formatted traceback**, before any handler formats the record. The case that motivated
  it: a malformed `Authorization` (newline inside the value) made aiohttp log
  `BadHttpMessage: Missing expected CR after header value:` followed by the whole header line
  — the secret, in the journal. No configuration: a false positive costs one `<redacted>`.
- **`/stats.scheduler.virtual_slots.stats.discarded_empty`** (t2520) and
  `pool_scheduler_virtual_eviction{reason="empty",result="discarded"}`: victims whose slot the
  engine had already emptied (`kv_vazio`) were released without a save.
- **The snapshot's shape and park ceiling are declared per product** (t2616/C7):
  `units.scheduler.virtual_slots.kv_bytes_products.<produto>` (`base_bytes`, `bytes_per_token`,
  optional `draft_bytes`) and `max_park_bytes_products.<produto>`. Until now `kv_bytes()` knew
  only the 35B (`188,5 MiB + 12 980 B/token`) and the 27B (`34 816 B/token`), so any other
  model was estimated by the WRONG shape: the admission freed tmpfs the real file would not fit
  into (the 30/11 ENOSPC) and the 3,5 GiB ceiling — the 35B's worst case — refused to park a
  full 131k slot with `too_large`. `max_park_bytes` stays as the global ceiling; a product that
  does not fit it declares its own.
- **The post-turn checkpoint has a ceiling and an interval per product** (t2616/C8):
  `units.scheduler.checkpoint_limits.<produto> = {max_bytes, min_interval_s}`. With
  `checkpoint_on_turn: true` a full save ran every turn; on a 131k slot of a 2,4–4,6 GiB blob
  that fills the shared 32 GiB `/kvslots` in a handful of turns. Over the ceiling (or inside the
  interval) the checkpoint is skipped, logged and counted as
  `pool_scheduler_vault_saves_total{result="refused",reason="precheck"}` — the KV stays in VRAM
  and the next eviction/setup switch saves again, exactly as before the turn.
- **`units.modes.<modo>` placements can pin the ctx of the product** (t2616/C13):
  `units.products.<produto>.ctx_presets` lists the per-slot ctx the presets may declare; a
  placement with a ctx outside that list now fails at boot. It is what keeps the "ctx por slot"
  promise when `ctx_min` has to be low for a product with more than one preset.
- **`pool_kv_lost_total{reason}` — one series for the KV the pool lost** (F-415/t2519#8):
  until now the same loss was spread over three series (`scheduler_vault_saves_total
  {result="refused",reason="engine"}` for `save_recusado`, `scheduler_virtual_refusals_total
  {reason="host_cap"}` and `{reason="park_failed"}`) and every dashboard/alert re-added them
  by hand. The `reason` label has a closed vocabulary (`save_recusado`, `host_cap`,
  `park_failed`, `no_victim`, `no_kv_persist`, `no_space`, `too_large`, `victim_busy`,
  `other`) and the counter survives a restart (`counters.json`). One slot can produce two
  reasons (`save_recusado` and then `park_failed`), so the sum is **not** the number of lost
  sessions — read it per reason.
- **An hourly "KV lost" alert in `pp_alert`** (F-415/t2519#8):
  `increase(pool_kv_lost_total{reason=~"save_recusado|host_cap|park_failed"}[1h]) > 0` becomes
  an item in the owner's channel. The 1 h window is measured by the script itself
  (`<estado>/kv-lost.json`, one column per reason) with a cooldown equal to the window. The
  default limit is `0` (`--max-kv-lost` to raise) because none of the three reasons is normal
  operation noise: each one means prefill paid again (`cold_s_paid` measures those seconds).
  An absent series (pool older than this release) never alerts.
- **`cold_s_paid{backend,product,reason}`** (t2616/C12):
  `pool_scheduler_cold_s_paid_seconds_total` and `pool_scheduler_cold_s_paid_total`, plus
  `/stats.scheduler.cold_paid`. The seconds are measured (`timings.prompt_ms`) on the turn that
  actually re-prefilled a session whose KV was lost in a cold migration. `cold_fallbacks` counted
  the event; this measures the clock, which is what a retention/migration decision needs.
- **A placement/migration planner in SHADOW** (t2616/C14): `settings.placement_shadow` (default
  `false`) publishes, for every dispatch that moved a session, the movement's explicit cost —
  `migraria`, `motivo`, `blob_mib`, `prefill_s_evitado`, `tmpfs_apos` — in
  `/stats.scheduler.shadow_plan` and one structured log line per window. With the flag off the
  object is not even built; it never changes what the pool does.
- **`POST /pool/vault/purge` — discard vault snapshots by backend/product/family/engine
  identity** (F-523/t2653). The vault could only lose a snapshot through the TTL, the LRU under
  the byte ceiling or the orphan sweep, so promoting an engine left the old build's blobs to be
  tried (and refused, wiping the destination slot) or to occupy the tmpfs until the 6 h TTL.
  The new route takes `backend`, `product`, `family` (scope, equality) and `state_layout` /
  `state_version` (the identity that is *current*: what does not match is stale), is
  **dry-run by default** (per-session list plus `matched: {sessions, bytes}`), never touches
  sessions in flight and refuses during a setup switch (`409 refused: switching`). A blob whose
  identity cannot be proven is only discarded with `include_unknown: true`. It drops the whole
  family (`.bin` + sidecars) and the cold generation — it never *demotes*, since copying the
  blob to the cold tier would not have discarded it. Auth is the maintenance key
  (`POOL_DRAIN_KEY`, like `/pool/drain`). Recorded as `vault_history.reason='purge'`
  (`/stats.scheduler.vault.evictions_history.purge`, `pool_scheduler_vault_evictions_total
  {reason="purge"}`); new counter `pool_scheduler_vault_purge_bytes_total`, new `/stats` block
  `scheduler.vault.purge`. `SessionRecord.v4_origin` (backend/product/family/state_version) is
  now saved next to the blob and persisted in the durable index, which is what lets the filter
  work after a restart. Wrapper for the promotion runbook: `scripts/deploy/vault-purge.sh`.

- **The cold tier has a QUEUE gate instead of a demote-latency gate** (t2749). t2720 asked for
  "median `demote` <= 6 s for 3.4 GiB"; t2741 measured 16.85 s on the SSD and 23.85 s on the
  tank with incompressible data (the 2.4 s were page cache) — and it does not matter, because
  the `demote` is asynchronous and that latency never reaches the client. The criterion is now
  about the queue and about what the client pays: **F1** the write queue has a ceiling,
  **F2** the reserved bytes fit in `max_inflight * largest generation`, **F3** the `promote`
  (restore) p95 stays within 30 s with zero timeouts. New config keys
  `units.scheduler.vault.cold.max_inflight` (default **8**; `0` = no ceiling, the t2741
  behaviour — above it the eviction falls back to today's `unlink()`, counted in
  `inflight_refusals`), `prefetch_on_wait` (default `false`) and `prefetch_wait_s`
  (default `5.0`). New `/stats.scheduler.vault.cold` keys: `max_inflight`, `inflight`,
  `inflight_peak`, `inflight_refusals`, `pending_peak_bytes`, `max_generation_bytes`,
  `promote_wait` / `promote_copy` (`n`, `p50_s`, `p95_s`, `p99_s`, `max_s` over the last 256
  restores — the wait **includes the queue**, the copy does not) and `prefetch_by_trigger`
  (`{enqueue, wait}`). The rule lives in one pure function, `tools/coldgate.py::g5_queue_gate`,
  shared by `tools/coldreplay.py` (gate `G5_fila`), the live `/stats` and
  `tools/cold_observe.py` (production table + verdict, `rc 1` on anomaly). "No `promote`
  sampled yet" is **inconclusive**, never green.
- **`prefetch` can be triggered by the real queue wait** (t2749; suggestion #4 of t2741). With
  `units.scheduler.vault.cold.prefetch_on_wait: true` the enqueue does not start the cold read:
  it starts once the request has actually waited `prefetch_wait_s` seconds in the global queue,
  measured on the request's own clock. The default (`false`) is the t2716 behaviour (read at
  enqueue), and `/stats` splits the two triggers so they can be compared first.
- **The unit's drop-ins are installed by a scripted installer** (t2749):
  `scripts/deploy/install-pool-proxy-units.sh` ships `deploy/pool-proxy.service` plus the
  drop-ins declared in `deploy/pool-proxy.service.d/INSTALL.list`, and **refuses** (rc 2) when
  the directory has a `*.conf` the list does not mention (the `d3-cold-ssd.conf` of t2741 was
  copied by hand and the SSD level stayed read-only until the next restart: `vaultcold: expire
  falhou (Read-only file system: '/kvslots-cold-ssd/vault')` every 30 s). `!arquivo` declares
  a drop-in as *not* installed (the handoff one changes `ExecStart`). It only runs
  `systemctl daemon-reload`: a drop-in takes effect on the next restart, which is a drain
  window. The pool gate (`scripts/deploy/pool-proxy.sh check`) also gained a preflight that
  proves **write access for the service user** in every level of the live cascade (`setpriv`
  with the live process UID/GID plus its supplementary groups, a 0-byte probe created and
  removed); a level without write access is a gate failure, a stopped service is an announced
  inconclusive.

- **`units.scheduler.virtual_slots.victim_wait_s` / `victim_wait_retry_s`** (F-687/t2835):
  `victim_busy` (the victim of the eviction is in a turn of its own, so the slot cannot be
  parked) stops being an immediate 503. The request goes **back to the global queue** and is
  re-dispatched until the victim frees the slot, bounded by `victim_wait_s` seconds
  (default `30`; `0` restores the old immediate 503) and spaced by `victim_wait_retry_s`
  (default `2`, so the queue loop does not try to park the victim 100 times a second).
  `host_cap`/`too_large`/`park_failed` remain immediate: they are byte limits and do not
  change in seconds. The wait lives in its own scheduler module (`scheduler/victimwait.py`),
  so `scheduler/queue.py` stays inside the package's 900-line criterion.

- **`POST /pool/vault/purge` ganhou o eixo de IDADE e a expiracao automatica por troca de
  contrato** (F-523/t2921, depois da troca 27B→Qwen4 na 3090). O verbo da t2653 so' sabia
  filtrar por backend/produto/familia/identidade; faltava o que a operacao faz a mao no fim de
  uma janela — "descarta o que esta' parado ha' mais de X". `older_than` aceita segundos
  (`3600`) ou unidade (`"90s"`, `"30m"`, `"6h"`, `"2d"`), usa a MESMA grandeza do `vault.ttl_s`
  (`clock()` x ultimo acesso) e cada sessao do relatorio traz `idle_s`; sozinho ou combinado
  com `backend`/`state_layout` (AND). Wrapper: `scripts/deploy/vault-purge.sh --older-than 6h`.
  E, para o caso que motivou a tarefa: `units.scheduler.vault.expire_on_contract_change`
  (**default `false`**) faz a varredura do cofre descartar sozinha o snapshot cujo
  `state_layout` **provado** nao casa com o que a engine do backend anuncia — o blob do build
  antigo deixa de esperar o TTL de 6 h ocupando o tmpfs que o handoff do Qwen4 (2 GB por blob
  de 130k) precisa. Desligada, o pool ainda mede e loga
  (`pool_scheduler_vault_stale_snapshots`, `/stats.scheduler.vault.purge.auto`); ligada,
  registra o motivo proprio `purge_contract` (separado do `purge` do operador) e nunca toca o
  blob cuja identidade nao pode ser provada. Sessoes em voo e troca de setup continuam
  protegidas.

### Changed

- **A config do deploy passa a rodar o scheduler modular por PLACA em `shadow`**
  (t2991/F-870t, ativando a entrega da F-870). `deploy/config-t2318-combined.yaml` ganha
  `units.scheduler.modular: shadow` e o bloco de dados `units.modular` com o que a derivação
  de `units.modes` não sabe sozinha: `exclude_named: [S-INK-3]` (preset de MEDIÇÃO) e o
  override `gguf` dos dois presets de 35B (identidade de migração quente 3090<->par, t2172).
  **Nada muda no que o parque faz**: em `shadow` o planner roda a cada 5 s com o estado real
  e apenas decide, publica (`/stats.scheduler.modular`) e loga `modular: divergencia`
  quando o alvo difere do setup montado; nenhuma troca é executada, nenhum atuador é
  instanciado e `on_demand`/`load_switch`/`traffic` continuam donos. Rollback de 1 passo:
  `units.scheduler.modular: off` e `pool-proxy.sh deploy` (o planner nem é instanciado).
  `ModularShadow.tick()` nunca levanta: exceção no planner (estado inesperado de fila/placa)
  vira `modular: erro no ciclo da sombra` no journal e o ciclo do dono segue — o tick da
  sombra roda no mesmo `try` de `on_demand`/`load_switch` e antes deles.
  Resumo da sombra para a decisão do `active`: `scripts/coord/modular-sombra.sh`.

- **A config do deploy passa a declarar a política por tráfego em `shadow`** (t2946/F-807,
  ativando a entrega da t2942/F-803). `deploy/config-t2318-combined.yaml` ganha
  `units.scheduler.policy: traffic` e o bloco `units.traffic` com `mode: shadow`, a matriz de
  10 perfis (os setups que existem na viva), a janela de demanda e a histerese — o conteúdo
  de `deploy/t2942-traffic-shadow.yaml`, folha a folha, e o `.diff` da t2942 é o registro da
  ativação. **Nada muda no que o parque faz**: em `shadow` a política não executa troca
  nenhuma (nenhum dreno, nenhum KV, nenhuma sessão), `on_demand`/`load_switch` seguem donos e
  a sombra apenas decide, publica (`/stats.scheduler.traffic`, `pool_traffic_*`) e mede a
  concordância. A superfície nova é de **leitura**: `/stats.scheduler.traffic` passa a
  publicar `owner`, `mode`, `shadow`, `demand{product}`, `target`, `blocked_by`,
  `blocked_by_counts`, `ticks`, `shadow_decisions`, `shadow_holds`,
  `agreement{agree,disagree,no_decision,agree_ratio,by_origin,last}`, `window` e `limits`, e
  o `/metrics` ganha `pool_traffic_*` e `pool_traffic_shadow_agreement_total{origin,result}`.
  Rollback de 1 passo: remover o bloco `units.traffic` e a chave `policy` (ou `policy: mode`)
  e `pool-proxy.sh deploy` — nenhuma engine, nenhum KV, nenhuma sessão. Os pins de contrato
  (`tests/fixtures/contract/config-live-keys.json`, `stats-tree-live.json`) e o registro de
  entregas (`tests/fixtures/contract/entregas/t2942.json`) foram regerados/atualizados no
  mesmo passo.

- **`units.traffic.mode: shadow` deixou de exigir `on_demand`/`load_switch` desligados**
  (t2942/F-803). A regra de **dono único** de `units.scheduler.policy: traffic` passou a
  valer só em `mode: active`; em `shadow` a política é observadora e convive com os dois
  donos (que continuam trocando), publicando `/stats.scheduler.traffic.owner` e a
  concordância com a troca real. Config que antes era recusada agora é aceita; a recusa em
  `active` mantém a mensagem, agora com a dica `use units.traffic.mode: shadow para
  observar`. Detalhe em **Added** (mesma release).

- **Troca de setup recusada deixou de ser muda, e a volta pos-janela vai para o DECLARADO**
  (F-719/t2862, incidente de 08/12). Duas coisas erraram juntas no mesmo dia. (a) O
  `POST /pool/setup S-MIX` respondia 202 e a troca morria em 2-6 ms com
  `last_switch {"ok": false, "error": null}` — nenhuma linha de journal: a placa do par
  estava cercada por um ticket `gpu-run` e o `return False` do `blocked_starts` era mudo.
  Agora toda recusa tem motivo nomeado (`gpu_window`, `sidecar_fence`, `drain_timeout`,
  `drain_failed`, `reload_failed`): o aceite do endpoint devolve **4xx + `Retry-After`**
  (`error.reason`, `error.retry_after_s`) quando a recusa e' sabida antes do 202, e o
  `last_switch` do `/stats` carrega `refused` — `error` nunca mais e' `null` com `ok:false`.
  (b) O restore pos-janela (`gpu-window-restore`) usava o setup **efetivo** de antes da
  janela; com o parque preso em `S-Q4` ele restaurou `S-35N -> S-Q4` e o 35B de producao
  ficou parado ate' alguem repetir o POST a mao. A volta passa a ter como alvo o setup
  **declarado** (ou o `back_setup` do perfil `on_demand` que montou o setup interrompido),
  e uma troca recusada PARA o declarado deixa divida anotada: `GET /pool/setup` e
  `/stats.scheduler` publicam `setup_pending` e o worker reconcilia sozinho
  (`reconcile-declared`) assim que nao houver ticket e a histerese `gpu_window_restore_s`
  passar, com linha de journal. Setup sob demanda nao e' tocado: a divida so' nasce de uma
  tentativa recusada de voltar ao declarado, nunca da simples desigualdade
  `setup != declared`.

- **A `victim_busy` refusal that already waited says so** (F-687/t2835): when the wait
  ceiling is exhausted the 503 keeps the same `X-Pool-Reason` (`virtual_slots:victim_busy`)
  — alerts and runbooks do not change — but the `Retry-After` is now the `victim_wait_s`
  that was actually waited (was `5`), and
  `pool_scheduler_backpressure_total{action}` gains the values `victim_wait` (request put
  back in the queue) and `victim_wait_timeout` (ceiling exhausted). A retry is **not**
  counted in `pool_scheduler_dispatch_failure_total`: that series counts refusals, not
  attempts.

- **O embedder espera a janela `gpu-run` em vez de recusar na hora** (t2828).
  `settings.embed.on_demand.wait_window_s` vai de `0` para **`20`** na config do deploy: a
  recusa por janela e' de 0,2 ms e olha `fine_active`, isto e', **qualquer** ticket `gpu-run`
  `fine` vivo em **qualquer** CT — nao a placa do embedder. Nas 104,5 h medidas pela t2827
  isso respondeu 869 dos 961 503 de `/v1/embeddings` (90,4 %: 798 com ticket no rx-host, 80 no
  rtx3090-host) para um produto de 0,9 GiB que **nao desloca** o 27B. Com o orcamento, quem chega
  na janela espera o caminho `WAITABLE` que ja' existia e so' leva 503 se o orcamento
  esgotar (o `Retry-After` continua sendo a ETA do ticket). A espera aparece em
  `pool_embed_wait_seconds{reason="window"}` e em `/stats.embed.on_demand.wait_window_s`.
  Cabe no `timeout_s: 60` do produto (20 de espera + 15 de `inference_s`). Rollback = `0`.

- **`pool_http_requests_total{route,status}` sobrevive ao restart** (t2827). Era o unico
  contador de saida do pool e o unico fora do retrato do `CounterStore`: os 36 restarts dos
  dias 02-07/12 (todos deploy, nenhum crash) zeravam a serie e sobrava o request-log, sem
  motivo. Agora entra no retrato (`counters.json`) e volta somado na subida, como
  `virtual_slots`/`unit_state_ops`/`draft_*`.

- **`codec_recurrent: bf16` deixou de exigir um codec de linha** (t2759). `codec: none` +
  `codec_recurrent: bf16` e' o **envelope cru** (`KVQC`, tag 0): as linhas q8_0 do store
  atravessam verbatim e so' o estado recorrente (GDN) vai em metade dos bytes. No blob real do
  35B (t2753) isso da' 2,491x contra 1,664x do corte de checkpoints, com `Δlp(top-1)` -0,073
  nat, KLD truncada p1 0,0121, top-1 8/8 em 8 posicoes e ponto fixo em 1/4/16 voltas. A
  mudanca de deploy e' **uma chave** (`deploy/cold-bf16.snippet.yaml`) e **nao esta ligada**:
  a config viva continua `codec_recurrent: none`. Rollback = a mesma chave. Honestidade de
  tamanho: o envelope gasta um segmento de cabecalho por tensor (o blob do 35B tem 300
  regioes F32 -> 601 segmentos, ~31 KB), entao a taxa realizada fica 2,490x, e nao o 2,491x
  do payload puro calculado na t2753.
- **O gate do codec no harness passou a julgar por margem e KLD** (t2759,
  `tools/coldmargin.py`): aprova so' com **1o token igual**, **top-1 igual em todas as N
  posicoes**, **|`Δlp(top-1)`| < 0,2 nat** e **KLD truncada do 1o passo <= 0,02**. O criterio
  antigo (identidade "128/128 tokens") aprovava os bracos `tq3` de 4/16 voltas, cuja
  continuacao gulosa diverge dentro de 8 tokens; codec de linha (`tq2`..`tq5`) continua
  recusado por decisao (t2741/t2753). A identidade da continuacao fica como informacao de
  horizonte, nao como faca.
- **The state-layout check is symmetric and reaches the blob's bytes** (F-055/t2597). A restore
  now needs the *same* layout identity on both ends, in both directions: a tagged blob against
  an engine that declares the v4 envelope without a discriminator is a declared cold turn
  instead of a POST (the sealed endpoint wipes the slot *before* its native reader refuses,
  t2595), and so is a blob whose layout cannot be proven against a tagged engine. Every blob
  now stores `state_layout` next to it (low-band session metadata, router mode metadata and the
  vault's durable index, recovered on boot); when the metadata is missing the pool reads the
  blob header (`0x67677371` v4 legacy, `0x67677372` v4 replay / `version >= 5` with the FNV hash
  in words 3-4) and the header wins over metadata that omits the discriminator. Those
  pre-discriminator replay snapshots are discarded from selection instead of being retried
  every turn. `state_layout_legacy_refuse: false` still opens only the rollout direction (blob
  without an ID against a tagged engine). Reason strings are unchanged (`state_layout_mismatch`,
  `state_layout_unknown`) plus `state_layout_unproven` for the discarded snapshot; all are in
  `pool_state_layout_refusals_total{backend,reason}` and the journal.
- **"Loading model" stopped being reported as an engine failure** (t2869). The health loop
  asked `/health` and turned **any** non-200 into `pool.mark_failure`, without reading the
  body: while an engine loads a model it answers `503 {"error":{"message":"Loading model"}}`,
  which is legitimate load, and each such sample raised the failure streak — with a dirty KV
  slot it ended in `absent` **plus** `dirty_fenced`/`operation_blocked` (the park's worst state,
  which needs an epoch proof to leave). Now the `/health` sample is classified by body into a
  new minimal vocabulary, `ok` | `loading` | `fail` (`engine.Health.state`), with the body read
  up to 64 KiB: `loading` = 503 **and** a `Loading model` message, keeps the previous state
  (`ok`/`held`), does not touch the failure streak and never arms the dirty fence. It is still
  **not** `ok` — a loading engine never serves traffic. The episode is visible as
  `/stats.health[backend].loading_s` and counted in `pool_engine_loading_total{backend}`, and it
  expires: past `settings.loading_max_s` (default 900 s) without turning `ok`, samples count as
  failures again (`pool_engine_loading_expired_total{backend}`), so a genuinely broken engine
  that answers with a loading body cannot hide. Kill switch: `settings.engine_loading_hold:
  false` restores the old behaviour exactly (any non-200 is a failure).
- **The wait for a starting engine stretches with progress instead of dying on a fixed
  deadline** (t2869). `units._wait_backend` (setup switch/activation) polled `/health` with a
  blind deadline: an engine that was loading and slower than `start_timeout_s` was aborted
  mid-way, and one that was stuck burned the whole timeout. Now each **new** progress value in
  the sample pushes the deadline by one more interval, capped by the new
  `settings.start_timeout_max_s` (`-1` = 3x that interval, `0` = no cap). Progress comes from
  the router-mode source that already exists (`GET /models` → `data[].status.progress`); for a
  plain llama-server there is no source, so a `loading` sample counts as progress **once** — the
  same rule llama-swap uses. Without progress or loading, the previous fixed deadline is
  unchanged.
- **`tools/pp_alert.py` evaluates eight rules instead of seven** (L5/t2875): the item
  schema, the cooldown per key and the rc contract (`0/10/2/3/4`) are unchanged; the JSON
  output gains `gpu_low`, `gpu_min_free_bytes`, `gpu_max_age_s` and the `gpu` rule in
  `alerts`, and `--min-gpu-vram-gib` / `--gpu-max-age-s` tune the new rule.
  `pp_alert_items_total{rule}` gains `gpu`.
- **`/stats.scheduler.vault.guard` gained `disabled`** (F-427/t2529) and the same key is in
  `/stats.startup.guard`: `true` = the guard was turned off by env (`POOL_VAULT_OWNER=0`,
  the kill switch), which the aggregate already reported only as a reason. The per-directory
  gauge needs it: a held lock with the guard disabled protects nothing.
- **The `inkling` on-demand profile holds the turn and no longer points at the AMD pair**
  (t2689, deploy of 04/12). Two properties of the profile in `deploy/config-t2318-combined.yaml`
  changed: `hold: true` (it was `false`, i.e. `503 + Retry-After: 300`) and `setup: S-INK-35`
  instead of `S-INK-AMD`. The reason for `hold` is the client behaviour measured on 04/12:
  Hermes/LiteLLM sent nine retries in 77 s during a 118 s switch, so the advertised
  `Retry-After` never helped — the turn that triggers the switch is now queued for `wait_s:
  360` and served when the engine is up. The reason for `S-INK-35` is context: the AMD pair
  has 16 384 tokens per slot, and the turn that has to be served has 17 317. `S-INK-AMD` stays
  declared and is reachable with `POST /pool/setup`. Hysteresis of the return also moved
  (chat, not batch): `back_min_idle_s` 120 → 600 and `min_switch_interval_s` 300 → 600, so an
  idle Inkling session is not torn down 131 s after its last turn (04/12 21:33). Rollback:
  `hold: false`, `setup: S-INK-AMD`, `wait_s: 900`, `back_min_idle_s: 120`,
  `min_switch_interval_s: 300`.
- **`tools/pp_alert.py` evaluates three rules instead of one** (t2523): the item schema, the
  cooldown per key and the rc contract (`0/10/2/3/4`) are unchanged; the JSON output gains
  `dispatch_failures`, `dispatch_delta`, `dispatch_max`, `guard_active` and `alerts`, and
  `--max-dispatch` tunes the F-419 limit. `--dry-run` still writes nothing (not even the
  dispatch sample history).
- **`tools/pp_alert.py` writes a self-monitoring textfile and reports its own failures**
  (F-428/t2529): `--self-metrics` (default `<estado>/pp-alert.prom`) is new, the JSON gains
  `guard_dirs` and `self_metrics`, and a run that cannot evaluate or publish now records
  `runs_total{result="read_error|no_metrics|publish_error"}` and emits a
  `pool:alert:pp_alert` item when the dropbox is writable. The rc contract is unchanged.
- **The engine-wrapper tests are one parametrized contract instead of two copies**
  (F-448/t2529): `tests/test_t2143_u_hip_35b.py` + `tests/test_t2179_hip27b.py` kept the same
  wrapper contract (argv, pins, Tensile, VRAM, thermal gate) twice; the shared data and
  doubles live in `tests/hip_pacotes.py` and the contract runs once per product in
  `tests/test_t2529_u_hip_contrato.py`, with each product's differences declared as data
  (kv-unified, derived vs fixed `-ts`, refused mutations, `Conflicts=`). 45 cases -> 39, and
  the slow front drops ~37 s on Windows (100.4 s -> 63.4 s); what is genuinely per product
  (the pool's `S-MIX`, the `S-AG` proposal, slot-ops, `U_HIP_PP_OFF`) stayed in its file.
- **The KV plugin's tests stop their auditor threads** (F-449/t2529): `TierStore` starts a
  daemon `kvtier-audit` thread on the first audit submit and only `stop_audit()` ends it;
  the plugin tests never did, so up to two dozen sweepers outlived their test and slowed the
  rest of the suite (the three plugin files cost ~2x more inside the full suite). The fix is
  in the tests (`tests/threads_probe.py`: register in `make_store`, `stop_audit()` at the end
  of every test, `POOL_TEST_THREADS=1` for the per-file thread report), with
  `tests/test_t2529_audit_threads.py` pinning the thread lifecycle. In the full run the three
  files went from 53.3 s to 35.4 s of test time and the leaked-thread count from 24 to 0.
  No production code changed: the boot already calls `stop_audit()`.
- **The pre-deploy gate runs the guard smoke by default** (F-424/t2523): a green fast suite
  with `guard: inativo` on a vault config now returns `10` (red) instead of shipping. The
  `--json` output gains `suite_rc` and `guard`.
- **A slot the engine reports empty is data, not a refusal** (t2520). `kv_capacity.used_cells: 0`
  from `/slots` used to fall into the "no reliable reading" path: the park floor compared the
  registry estimate, the eviction asked the engine to save an empty slot and the journal filled
  with `units: save de <board> slot <n> recusado: sem_tokens (kv_vazio: …)` on every slot
  rotation of the 27B (01/12, every 10–20 s). The eviction path turned that into
  `park_failed` → **503** for the request that was arriving, for a KV that did not exist.
  Now: the slot is released without a save, `discarded_empty` counts it, the request proceeds
  cold. The save path logs it as `ignored` (`pool_unit_state_ops_total{op="save",result="empty"}`)
  instead of a `refused:sem_tokens` warning. With `min_park_tokens: 0` (rollback) the park
  path still does not read `/slots`; the save path keeps the new classification in both cases.
- **The eviction victim is the cheapest one before LRU** (t2520): empty slot → one-shot below
  `min_park_tokens` (discarded, 0 bytes) → smallest measured snapshot → save to estimate, with
  LRU as the tie-break. A short one-shot arriving on a busy board no longer parks the oldest
  **long** session (~280 MB on the 27B, ~1 GiB on the 35B): measured on the bench, 1 park of
  ~570 MB → 0 parks, long session kept resident (`tests/test_t2520_pool_contention.py`). With
  `virtual_slots.enabled: false` the choice is exactly the previous LRU (no new `/slots` read).
- **A restored session returns to its snapshot's origin slot** (t2520) when that slot is free:
  moving it to another slot of the same board is a migration with no gain.
- **The cold/index plugin is only loaded when it has work to do**: with
  `vault.index.enabled: false`, `vault.index.history: false` and `vault.cold.enabled: false`,
  `/stats.scheduler.vault.index|cold` is served by the interface's null objects — same shape
  and zeros, but the sqlite file path is not resolved (`index.path` is `""`) and a leftover
  cold ledger is not read. The live config keeps `history` on, so its numbers do not change.
- **`back_demand_persist_s`, `back_min_idle_s` and `min_switch_interval_s` default to
  `AUTO` (`-1`)** in `units.on_demand.profiles[]`. A `hold: false` profile resolves them to
  `2 * min_dwell_s`, `min_dwell_s` and `retry_after_s` respectively (a profile that already
  answers `503 + Retry-After` must not pay two switches inside the deadline it promises);
  `hold: true` resolves to `0` (unchanged). Any written value wins, including `0`.
- The vault's byte accounting now measures the **whole snapshot family**
  (`<file>.bin` + `.dft` + `.ckpt`), the same rule the low-band sessions already used.
- **The handoff identity can now be proven by the engine** (t2616/C10):
  `backends[].handoff_engine_identity: off|prefer|require` (default `off`, the previous
  behaviour). With `require`, `endpoint_facts` only answers when `/props.model_path` is the same
  FILE the config declares (basename — the directory may differ between CTs) and the real
  ctx/slot is not smaller than `ctx_max`; otherwise it returns `None` and migration/restore is
  refused with a reason. Two copies of the same GGUF, or two quants of identical shape, used to
  pass the gate and the restore carried someone else's KV.
- **A drained session is only offered to a board that accepts it** (t2616/C9): the setup switch
  now picks the surviving board with `board_accepts` (product + real ctx/slot + health + free
  slot) and `_rank_board`, the same criteria as admission, and parks the session in the vault
  when the destination cannot prove compatibility instead of letting `plan_migration` fall back
  to `cold_fallback`. Re-admission after the switch uses the same gate.
- **`MigrationTrigger.CTX_OUTGROWN`** (t2616/C11): a request whose `prompt + max_tokens` does not
  fit the affinity board's ctx migrates warm immediately and reports `ctx_outgrown` instead of
  waiting `migration_saturation_wait_s` and showing up as `saturation`.
- **O descarte automatico do cofre tem motivo proprio** (F-523/t2921): a expiracao por troca de
  contrato escreve `purge_contract` no `vault_history` e em
  `pool_scheduler_vault_evictions_total{reason="purge_contract"}`, e o ultimo pedido MANUAL
  continua em `/stats.scheduler.vault.purge.last` (as passadas automaticas vao para
  `vault.purge.auto`) — quem le o journal depois de uma promocao nao confunde os dois.

### Fixed

- **A measured restore rate is never published as "not measured"** (t2889). `costs()` and
  `levels[].demote_mbps`/`promote_mbps` rounded MB/s to one decimal, and `0.0` in those keys
  is the sentinel for "nothing measured from this level yet" (`tools/coldreplay.py` reads
  `demote_mbps or None`). A small copy is dominated by fsync/scheduling, not by bandwidth: 4
  KiB promoted in 100 ms on the control-host under load is 0.04 MB/s, published as `0.0` — the same
  number as "never promoted from this level". Measurements below 0.1 MB/s now keep 3
  significant digits (the policy that decides, `ColdVault.restore_mbps()`, was and remains
  unrounded); `0.0` keeps meaning "not measured". This is what made
  `test_promote_le_do_nivel_onde_a_geracao_esta` fail 4 of 50 isolated runs on the control-host —
  all of them in the window where a 4 KiB copy took longer than ~78 ms (fsync/scheduling of
  the host, not the code) — and 1 of 2 rounds of the CT pre-deploy gate.
- **A request that fits in no board is refused at once, with the reason** (t2689). When the
  active setup does serve the product but every one of its boards rejects the request for
  context (`prompt + max_tokens > ctx_max`), `scheduler.submit` raised nothing special: the
  request sat in the global queue for the whole `interactive_timeout_s` and came back as
  `timeout na fila global` **without a reason**. On 04/12 the first Hermes turn against the
  AMD Inkling (58 819 characters of system prompt plus 23 tools = 16 805 estimated tokens,
  `+512` of `max_tokens`) spent 240 s in the queue three times over and never reached an
  engine. It is now a `503` in the same millisecond, with the numbers in the body and
  `X-Pool-Reason: ctx_insufficient`; `/stats.scheduler.ctx_unreachable_rejects` counts them.
  The refusal is disarmed while a setup switch is in progress and for products the active
  setup does not serve at all (there the queue wait is what lets `on_demand` move the park).
- **A busy slot during readmission no longer aborts the whole setup switch** (t2689). The
  post-switch readmission picked a destination slot without the admission's victim judge and
  let `VirtualSlotRefused: victim_busy` escape; on 04/12 21:34 that killed the switch *after*
  the recarga (engines already stopped and started), left `scheduler.switching` set forever —
  blocking every later switch, automatic or `POST /pool/setup`, with `409` — and only came
  back with a pool restart. The readmission now uses `_victim_rank` to choose the slot, keeps
  a session that cannot be restored in the vault (it comes back on its next turn) instead of
  failing the switch, and `switch_setup` clears `switching` in a `finally` for every exit
  path. The drain phase also parks the KV in the vault when its destination slot is taken.
- **The vault lock opens where the unit can write** (F-422/t2522): the owner file moved from
  the vault's parent directory to `<dir>/.pool-owner.lock`, and `dir_has_foreign_owner` no
  longer **creates** it while probing (a read-only scan of a directory with no owner left a
  stray file behind). Nothing else about the guard changed: the OS still releases the lock on
  death, a stale file is evidence and not authority, and a second live instance still exits
  `3` naming the directory and the owner.
- **The vault's own scans never touch the owner file** (F-422/t2522). Orphan pruning
  (`prune_orphan_snapshots`), byte accounting (`vault_bytes`), the durable index and the
  cold-tier reconciliation (`ColdVault.recover`) treat `<dir>/.pool-owner.lock` as not-a-
  snapshot (`vault_guard.is_owner_file`); removing it would not release the open lock, it
  would only let the next instance create a fresh file and become a second owner.
- **Contention never becomes a 500** (t2520). A park/migration that fails inside the dispatch
  (`RuntimeError`/`TimeoutError`/`OSError` — e.g. the source save of a migration refused) used
  to surface through the admission future as **500** after minutes of waiting (the 01/12 case:
  3.5 min then 500). It is now `503 + Retry-After` with `X-Pool-Reason: dispatch_failed`, the
  same contract as the rest of the pool; the reason stays in the journal and real programming
  errors still propagate.
- The vault ceiling (`max_bytes`) was measured on the `.bin` only: `pool_scheduler_vault_bytes`
  under-reported the tmpfs, the sidescars of an evicted snapshot were never deleted and the
  reclaim estimate (model bytes, no reserve) could free space a real snapshot did not fit in.
  Eviction and orphan pruning now remove the whole family (including sidecars whose `.bin`
  is already gone), the estimate carries a documented reserve when it comes from the model
  (`KV_RECLAIM_RESERVE`/`KV_RECLAIM_SIDECAR_BYTES`) and, after a park, the ceiling is closed
  on the **measured** size (LRU of idle snapshots, never the one just parked;
  `pool_scheduler_vault_evictions_total{reason="over_cap"}` when it still does not fit).
- `prune_orphan_snapshots` refuses to run when another live process owns the vault directory
  (defence in depth for the staging case above).
- `VaultGuard.close()` left the guard's own view populated, so `holds(dir)` kept saying `True`
  after the guard was closed (found by the t2518 tests).
- **Orphan pruning with zero grace no longer reads the wall clock** (F-741/t2879).
  `remove_orphan_family` compared `time.time() - st_mtime` with the grace even when the grace
  was zero, so a `mtime` in the future relative to the clock (host clock adjusted, file written
  by another clock) silently turned the whole sweep into `0 removidos` — indistinguishable from
  "nothing to prune", with no line in the journal. Grace `0` now means *no grace* and does not
  consult the clock (production grace is 60 s / 300 s, unchanged); a positive grace keeps the
  conservative behaviour, and a vault directory that cannot be listed now logs a warning
  instead of failing quietly. The same change removed the vault test's other environment
  dependency: the vault used by `test_t2514_vault_cap` is its own subdirectory, so residue in
  the test's `tmp_path` (another guard's `.pool-owner.lock`, a `unit-*.bin` from another sweep)
  no longer changes the count or the file set — the pre-deploy gate on control-host refused a deploy on
  08/12 because of exactly that and passed on the retry.
- **Contention never becomes a 500** (t2520). A park/migration that fails inside the dispatch
  (`RuntimeError`/`TimeoutError`/`OSError` — e.g. the source save of a migration refused) used
  to surface through the admission future as **500** after minutes of waiting (the 01/12 case:
  3.5 min then 500). It is now `503 + Retry-After` with `X-Pool-Reason: dispatch_failed`, the
  same contract as the rest of the pool; the reason stays in the journal and real programming
  errors still propagate.

### Testing / dev tooling (t2527, sem mudanca de comportamento do pool)

Nada aqui muda o que o pool faz; muda **quanto custa provar** que ele faz.

- **A suite rapida (`-m fast`) roda em paralelo quando ha' `pytest-xdist`**:
  `tools/predeploy_gate.py` e `tools/revisar_lentos.py` passam `-n min(4, cpu) --dist loadfile`
  (o default deixa 2 nucleos para a producao que divide o CT; `--workers 0` ou
  `POOL_PYTEST_WORKERS=0` volta ao sequencial). `--dist loadfile` e' o modo certo para esta
  suite: as fixtures `scope="module"` caras (o export do espelho publico, o `App` da config
  viva) rodam **uma vez por arquivo**, nao uma vez por worker. Medido na janela: control-host
  197-242 s -> 65-75 s (`-n 4`, host com loadavg 2-5); Windows 92,5 s -> 82,9 s sequencial
  (o proprio t2527 tirou 10%) e 34-38 s com `-n 5..6`. `pytest-xdist` entrou em
  `requirements-dev.txt`; sem ele os dois runners continuam sequenciais.
- **`tools/revisar_lentos.py` recusa gravar numero de execucao contaminada**: `--max-load`
  (default `cpu/2`) compara o `loadavg` de 1 min; acima do teto o `--atualizar` recusa (o
  numero nao entra na tabela), o estouro de limiar vira **aviso** em vez de reprovacao e o
  `loadavg` medido passa a ser gravado em `cortados.json.medicao`. Antes, a tabela oficial
  era regravada em qualquer janela e o limiar reprovava por carga do host, nao por codigo.

Os casos abaixo reprovavam por ambiente ou divida (nenhum por regressao do pool):

- `test_fixture_e_o_que_a_ponte_publica_hoje` (contrato ponte -> pool, t2413) reprovava em
  **todo POSIX**: o fixture carregava `host` vazio (gerado no Windows, onde `os.uname` nao
  existe) e a ponte publica `os.uname().nodename`. O gerador agora injeta um host de
  laboratorio fixo (`bridge-amd`/`bridge-nvidia`), como ja' fazia com sysfs/proc/journal.
- `test_smoke_reprova_guard_inativo_com_o_eacces_de_producao` (t2523) reprovava no CT: o
  `PermissionError` injetado em `os.open` vivia ate' o teardown e quebrava o `tempfile` do
  pytest (traceback recursivo de 11 mil linhas). O pino agora dura so' o smoke.
- `test_estrutura_f1` (guarda de forma do pacote) estava atrasada: `Settings` conta 106
  campos desde o t2428 (`stt`) e a tabela de rotas nao tinha as duas rotas do STT.
- Casos que dependiam de dado fora do pacote leve (`ai_docs/reports/`, t2232) e de
  `parkpipe` fora do `sys.path` (t2143/t2179) agora **pulam com motivo** ou acham o modulo
  pelo conftest — reprovavam por ambiente na medicao oficial.
- `test_r0_fix2` criava o diretorio FALSO da sysfs da RX com o nome PCI real
  (`0000:85:00.0`): `:` e' proibido no Windows e as 3 configs R1 reprovavam por isso (sairam
  da `baseline-windows.txt`).

---

## [0.2.0] — 2026-11-30

The release that makes the codebase legible: the two biggest files are decomposed, the rules
that used to live in two places have one owner each, and the external surface is pinned by
tests so a refactor can no longer change a dashboard silently. No behaviour was meant to
change; the exceptions are listed below.

### Added

- **Documentation set** (`docs/`): architecture (C4 views, request lifecycle, scheduler,
  virtual slots, STT chain, health, fences, state), concepts/glossary, configuration
  reference, operations runbook (deploy, drain, rollback, failure playbook), six ADRs and
  editable diagrams.
- **Generated configuration reference**: `tools/gen_config_docs.py` extracts every dataclass
  field with its default into `docs/configuration.md`, and a test fails when a key exists in
  the schema and is not documented. The prose stays hand-written.
- **Contract tests** for the surface consumers read: route table, `X-Pool-Reason`
  vocabulary, `/stats` key tree (names, never values), `/metrics` name set, and the full set
  of config keys with defaults — including the *live* deploy config and an `/stats` mounted
  from it.
- **Fast test subset** (`pytest -m fast`): everything that does not wait on a real clock,
  with the slow files listed (and justified) in one place. The full suite is a few minutes;
  the fast subset is about a minute, so a refactor step is verifiable in a coffee break.
- **Import-boundary test**: an AST check of the layered rules (scheduler does not import the
  HTTP layer, only the engine client opens sockets to engines, the test doubles live in
  `bench/` and are never imported by runtime code).
- **Vault observability**: save results by result/reason (`/stats.scheduler.vault.saves`
  plus a persisted Prometheus series), the single tmpfs floor with the key that decided it
  (`vault.floor`), the vault index orphan grace (`vault.index.orphan_grace_s`) and a
  durable eviction history that survives a restart.
- **Slot selection** has one owner (`routing/slotselect.py`) — the rule *and* the evidence
  gathering — used by both the foreground and the low-priority path.
- **Snapshot files** have one owner (`kv/snapshot.py`): filename, sidecars, size/usage, free
  space and privacy predicate; an AST test rejects a snapshot name built anywhere else.
- **Shutdown module** (`pool_proxy/shutdown.py`): the order of the shutdown steps, each
  step isolated, and the HTTP session closed in every case.

### Changed

- `scheduler.py` (4 100 lines) is now the `scheduler/` package (boards, collectors, queue,
  leases, migration, setups, session vault, facade); no module in the package is above 900
  lines.
- `app.py` went from 2 400 to about 1 000 lines: the composition and the route table stay,
  the rest moved to `http/proxy.py` (forwarding and SSE), `kv/dirty.py` (dirty-KV fence and
  backpressure), `routing/admission.py` (foreground loop), `routing/lowband.py` (low band),
  `routing/handoff_chain.py` (the explicit contention → cold → swap order) and
  `pool_proxy/shutdown.py`.
- `obs/` and `routing/` are packages (`metrics`, `request_log`, `counters`, `fences`,
  `canary`, `paths`; `request_info`, `pool`, `probe`, `admission`, `lowband`,
  `handoff_chain`, `slotselect`), and the duplicated test doubles were consolidated into
  `bench/`.
- **`/slots` of the park floor is cached for `probe_slots_ttl_s` (default 1.5 s) per board.**
  A burst of evictions used to cost one engine round trip each; the reading now serves the
  whole batch, and it is dropped as soon as the pool writes to that slot.
- **`/stats.scheduler.vault.budget` includes the live tmpfs floor** (`min_free_bytes` and
  `min_free_source`, same number and key as `vault.floor`). The report used to omit the
  headroom the save requires, so it could claim "fits" for a budget the first large save
  refused. Config validation keeps checking the declared caps only.
- The `/stats` blocks for the vault keep a **stable shape**: the list of refusal reasons is
  the declared vocabulary, zeros included.

### Fixed

- **`ERROR asyncio Unclosed client session` at shutdown.** The shutdown was a chain of
  `await`s: a step that raised — or was cancelled mid-shutdown — skipped the following ones,
  including the HTTP session close. Each step is now isolated, the failing step is named in
  the log, and the session is closed even when a step fails or the shutdown is cancelled.
- **The park floor measured only the first slot of `/slots`.** A victim in any other slot
  fell back to the estimated token count, so small one-shot sessions kept paying the fixed
  snapshot overhead they were supposed to avoid. The measurement now finds the victim's slot
  wherever it is in the list; a slot with a task in flight still means "unknown" and falls
  back to the previous behaviour.
- **An unknown save-refusal reason could add a key to `/stats`**, rewriting the shape that
  dashboards group by. It now stays in the Prometheus series (raw label) and in a warning,
  and the `/stats` vocabulary is fixed and tested.
- A snapshot that was demoted to the cold tier no longer counts against the hot budget while
  its copy is in flight, and the orphan pruning grace is 300 s (instead of 60 s) when the
  durable index is enabled, so a slow save is not mistaken for an orphan.

### Removed

- `slot_affinity.py` (the previous owner of the slot-selection rule) — replaced by
  `routing/slotselect.py`, with no compatibility shim.
- Dead code and duplicated helpers found while moving (unused methods, `hooks.NullHandoff`,
  literals duplicated in three gates).

---

## [0.1.0] — 2026-11-21

Initial public mirror of the service: scheduler with a global queue and leases, virtual slots
above `np` (session vault with TTL/LRU), cold handoff between boards, the STT product with a
CPU floor and hedge, health bridges for remote boards, the test-jobs runner and the KV tier
plugin (off by default). Untagged snapshot; the code shape predates the decomposition above.
