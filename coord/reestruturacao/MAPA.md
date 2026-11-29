# MAPA — pool-proxy, etapa 1

Inventário de responsabilidades, fluxos, estado, dependências, duplicações e código
morto. **Somente leitura do código**: nenhuma alteração funcional, nenhum acesso a
produção (control-host) nem a engine. Escrita restrita a este diretório.

## 0. Escopo, fontes e medições

- Repo alvo: `D:/work/llama-coordinator`, árvore `containers/pool-proxy/`.
  HEAD da coleta: `67c9fc1b t1856` (snapshot t1844 + t1856 já na árvore).
- Medições (contagem de linhas, 2026-11-13): **14 096 linhas em 32 módulos**
  (`pool_proxy/*.py`), **8 000 linhas em 29 arquivos de teste** (`tests/`),
  **992 linhas** em `deploy/prefill35_ctl.py` (componente externo copiado para cá).
  Total ~23,1 mil linhas com testes.
- Suíte, medida uma vez no Windows (CPython 3.12, aiohttp 3.14):
  **334 passed, 32 failed, 4 erros de coleta, 211,78 s** (§TESTES). As 32 falhas são
  POSIX-only (`test_testjobs_*`, `test_state_dir`, `test_t1754_tier_isolation`); os 4
  erros são `import fcntl`. Em Linux a suíte está verde (423 testes em 2026-11-12,
  `ai_docs/decisions/log.md` §t1848).
- Fora de escopo: `park/`, `containers/litellm/`, engines. `deploy/`, `real/`,
  `patches/` só foram lidos como inventário.
- Documentos usados como referência de fluxo (não de código):
  `ai_docs/reference/pool-proxy-fluxos.md`, `ai_docs/reference/mapa-codigo.md`,
  `ai_docs/decisions/log.md`.

## 1. Visão de 30 segundos

```
LiteLLM :4000 ──► pool-proxy :8100 (aiohttp, 1 processo, 1 event loop)
                     │
   App (app.py:77) ──┼── Pool (router.py:122)           frota + admissão + fila np
                     ├── ColdHandoff (handoff.py:69)    prefill 3090 → restore MI50
                     ├── ContentionHandoff (contention.py:21)  handoff "quente" + postsave
                     ├── Swap35 (swap35.py:86)          janela 35B na 3090 via prefill35-ctl
                     ├── ModeManager (modes.py:54)      m35/m27/mineru1/embed no mi50-router
                     ├── LowSessions (sessions.py:31)   sess-*.bin (save/restore de slot)
                     ├── TierStore (kvtiers.py:395)     hot/cold + ledger sqlite
                     ├── SlotOperations (slotops.py:210) contrato /slot-operations com a engine
                     ├── TestJobsRuntime (testjobs_runtime.py:227)  jobs F1/F2 pela placa ociosa
                     └── ServerSlotProbe (probe.py:70)  /slots (exp24) → afinidade exata

Estado: memória do processo (BackendState/slot_sid/slot_dirty/epoch) + arquivos em
/kvslots{,‑cold}/…, /var/lib/pool-proxy/… (sqlite, jsonl, ledgers) e a config YAML.
```

Três "surpresas" que custam tempo a quem chega:

1. **`App` é um god-object de fato**: ~56 métodos, 1 605 linhas, e ele *injeta
   comportamento nos colaboradores por atributo* (`manager.block_switch = lambda …`,
   `manager.before_unload = …`, `tiers.worker = …`, `tier_worker = …`). Não há
   fronteira de contrato: o acoplamento é por `getattr`/lambda (MAPA §5, D-01).
2. **Quatro caminhos de save/restore de slot** coexistem (`handoff`, `contention`,
   `sessions`, `kvtier_ledger`) com regras próprias de "quando o slot está sujo".
3. **O caminho quente (`_chat_ready`) chama em sequência** `contention.attempt` →
   `cold_handoff.attempt` → `swap35.attempt` (app.py:679–686); a ordem é código, não
   política.

## 2. Responsabilidades por módulo

### 2.1 Núcleo de requisição e roteamento

| Arquivo (linhas) | Responsabilidade | Âncoras |
|---|---|---|
| `app.py` (1 605) | composição do serviço + loop de requisição + faixa low + dirty/fence + forward | ver §2.2 |
| `router.py` (326) | `RequestInfo` (estimativa de tokens, hash em cadeia), `BackendState` (slots, sessão, dirty, epoch, contadores), `Pool` (elegibilidade, custo, afinidade, fila, saúde) | `RequestInfo` 33–64; `BackendState` 65–103; `mark_dirty`/`forget_dirty` 105–120; `Pool` 122; `route` 174; `_decide` 189; `_decide_probed` 210; `spill_target` 230; `dirty_blocked` 237; `acquire` 243; `release` 263; `low_reuse` 274; `low_candidate` 291; `mark_failure` 313 |
| `probe.py` (228) | `ServerSlotProbe` (exp24: `/slots`, `/tokenize`), afinidade real por backend, cache LRU | `usable_prefix` 52; `ServerSlotProbe` 70–228 |
| `schemas.py` (264) | normaliza JSON Schema de tools/response_format antes do forward (t1526) | `normalize_body` 221 |
| `hooks.py` (31) | `Protocol` de probe/handoff | `NullSlotProbe` 23; `NullHandoff` 29 (morto, §6) |

### 2.2 `app.py` por faixa de linhas

| Linhas | Responsabilidade |
|---|---|
| 1–76 | constantes, `_cache_n`, exceções (`UpstreamDown`, `DirtySnapshotUnavailable`, `KvCapacity`), `_json_object_to_schema`, `_auth` |
| 77–183 | `App.__init__` (monta os 9 colaboradores + injeta lambdas) e `build()` (rotas) |
| 184–499 | ciclo de vida: `_start`/`_stop`, ativação do D2/tiers por backend (`_start_tiers` 323, `_reconcile_tiers` 415), handshake e retry |
| 500–612 | saúde (`check_all` 501, `_check` 504, `_health_loop` 532) e endpoints `health`/`models`/`stats`/`metrics` |
| 613–650 | `chat()`: 503 de startup, parse, rota não-texto, bloqueio de modo não-texto, `request_log`, normalização de schema, `RequestInfo`, quarentena de KV privado, ticket de prioridade |
| 651–815 | `_chat_ready`: faixa baixa, probe, gate de testjobs, espera da janela 35B, **cadeia de handoff**, e o laço de admissão (route → modes.enter → acquire → forward → retry/spill) |
| 816–999 | faixa low: `_chat_low`, `_note_low_demand`, `_chat_low_loop` (vãos, retry, deadline), `_low_release` |
| 1000–1172 | `_low_session_slot` (qual slot guarda a sessão), `_low_handoff` (prefill na 3090 + restore no destino) |
| 1173–1258 | `_need_tokens`, `_fit_unified` (KV unificado), `_flush_dirty` (save adiado com teto) |
| 1259–1403 | t1856: `_dirty_wait`, `_dirty_poll_s`, `_wait_writer`, `_wait_free_slot`, `_engine_epoch`, `_release_lost_dirty`, `_release_dirty_fences`, `_route_dirty_backpressure` |
| 1404–1502 | `_low_session_save`, `_low_model_parked`, `_normalize_schemas`, `_probe`, `_note_affinity`, `_with_slot`, `_with_model` |
| 1503–1583 | `_forward` (repasse cru + headers `X-Pool-*`, SSE, `cache_n`, 503/502, kv_capacity) |
| 1584–1605 | `_LowRetry`, `run_app_kwargs`, `main` (argparse + `web.run_app`) — **movidos na t1938/F2** para `cli.py` |

### 2.3 Handoff e slot operations

| Arquivo (linhas) | Responsabilidade | Âncoras |
|---|---|---|
| `handoff.py` (1 143) | `ColdHandoff`: hashes GGUF, contrato de estado, `/props`, `/apply-template`, save na origem, transferência, restore no destino, quarentena de operação pendente, `attempt()` (gate + política) | base 69–288 (`hash_key`, `_warm_hashes`, `reconcile_startup` 184, `operations_for` 171); HTTP 289–506 (`req` 289, `_raw_req` 351, `tokens` 383, `contract` 396, `slot` 416, `source_slot` 429, `quiesce` 480); `prepare` 507–608; `transfer` 609; quarentena 635–1006; `attempt` 1007 |
| `swap35.py` (645) | janela do 35B: gate, `prefill35-ctl` (:8017), abrir/fechar janela, espera curta do 27B, reconcile no boot | `CtlClient` 51; `Swap35` 86; `reconcile` 136; `wait_free` 227; `blocking_switch` 112; resto 249–645 |
| `slotops.py` (1 090) | contrato `/slot-operations` com a engine: capability/epoch, ledger sqlite, execute save/restore/erase, ack/reject, reconcile de órfãos, índice de snapshots | envelope 36–209 (`validate_terminal_envelope`, `persisted_operation_identity`, `pending_filenames`); `SlotOperations` 210 (`execute` 599, `_execute` 632, `_ack` 794, `reconcile_startup` 843, `_commit_index` 977) |
| `modes.py` (736) | `ModeManager`: demanda (foreground/low), histerese, drain, save/unload/load/restore, alive-check, epoch, `block_switch`, `before_unload` | `Lease` 43; `ModeManager` 54 (`decide` 149, `_decide_low` 183, `enter` 263, `tick` 336, `sync` 383, `switch` 444, `_save` 595, `_restore` 674) |
| `routerctl.py` (232) | cliente do `mi50-router` (`/models/load|unload`, `/slots`), `slot_filename`, `RUNNING` | `RouterCtl` 55–232 |
| `sessions.py` (820) | `LowSessions`: índice de sessões, save/restore de `sess-*.bin`, TTL/LRU, privacidade, cross-restore por contrato de estado | `sid` 162; `lookup` 165; `_cross_restore_allowed` 189; `expire_ttl` 471; `save` 578; `restore_into` 733 |
| `contention.py` (267) | handoff "quente": reserva de slot por conversa (`slot_hint`), defer do save pós-resposta, `retain_pending`, kill switch por arquivo | `ContentionHandoff` 21 (`defer_owned` 31, `enabled` 57, `reserve_slot` 71, `slot_hint` 91) |
| `postsave.py` (162) | escritor pós-resposta: 1 job por backend, ticket de prioridade do próximo turno, `PRIORITY_KEY` | `Job` 20; `PriorityTicket` 28; `PostResponseSaves` 53 |

### 2.4 KV tiers (D2)

| Arquivo (linhas) | Responsabilidade | Âncoras |
|---|---|---|
| `kvtiers.py` (1 559) | `TierStore`: hot/cold, polìtica em sqlite, inflight/budget, publish/pin/verify, demotion, TTL, prefetch hooks, auditoria assíncrona | helpers 1–120 (`syncdir`, `digest`, `stat_snapshot`, `usage`); `AsyncVerifier` 121–394; `TierStore` 395 (`reserve` 619, `budget_locked` 711, `publish` 943, `pin` 994, `demote_one` 1177, `expire_hot_locked` 1333, `recover` 1461, `stats` 1546) |
| `kvtier_ledger.py` (420) | adaptador ledger (por operação) sobre o store | `LedgerTierAdapter` 18–420 |
| `kvtier_adapter.py` (76) | interface `TierAdapter` + `drain_cancelled` | 12–76 |
| `kvtier_worker.py` (115) | `TierWorker`: thread de demanda/expiração do tier | `TierWorker` 11 |
| `kvtier_phase.py` (239) | relógio de fases, `PhaseRecorder`, percentis, `engine_timings` | `phase` 70; `PhaseRecorder` 151; `engine_timings` 214 |
| `kvtier_prefetch.py` (337) | `TrioPrefetcher` (page cache/tmpfs antes do restore) | `PrefetchJob` 42; `TrioPrefetcher` 165 |
| `kvtier_import.py` (236) | CLI offline: inventariar/importar snapshots frios para o tier | `main` 196 (não é importado por ninguém) |
| `snapshots.py` (73) | `missing_snapshot`, `prune_missing_indexes` | 16, 33 |
| `kvprivacy.py` (119) | quarentena de KV privado (`x-no-kv-persist`) por slot/sessão (sqlite) | `KVPrivacy` 17 |

### 2.5 Jobs de teste (D5/D7) e não-texto

| Arquivo (linhas) | Responsabilidade | Âncoras |
|---|---|---|
| `testjobs.py` (978) | **puro** (sem I/O): `Kind`, `Claim`, `JobSpec`, `Policy`, `Hold`, `LeaseLedger`, `TicketLedger`, `Scheduler`, `admission_blockers`, `decide_fallback`, `JobMetrics` | 58–978 |
| `testjobs_runtime.py` (1 074) | runtime: auth por credencial, kill switch, sinais de placa, tick/execute/spawn (local e remoto), preempção, rotas `/pool/testjobs`, `_Budget` diário | `board_signals` 118; `TestJobsRuntime` 227; `add_routes` 828; `ep_*` 836+ |
| `gpu_executor_client.py` (109) | cliente HTTP do executor (`/submit`, `/status`, `/log`, `/abort`) | `ExecutorClient` 27 |
| `nontext.py` (87) | repasse de `/v1/embeddings` e `/v1/ocr` com fila própria | `NonText` 14 |

### 2.6 Observabilidade e infraestrutura

| Arquivo (linhas) | Responsabilidade | Âncoras |
|---|---|---|
| `metrics.py` (263) | métricas de texto do Prometheus (decisions, request, handoff, mode, probe, affinity, ttft, dirty) | `Metrics` 13; `render` 156 |
| `request_log.py` (305) | `request-log.jsonl` por pedido (knobs de thinking, backend/handoff, timings, schema events), `SSE` | `begin` 167; `body` 177; `backend` 194; `schema` 221; `response` 231; `finish` 295 |
| `config.py` (536) | 99 chaves de `Settings` + `BackendCfg`/`ModePolicy`/`Handoff35`/`TestJobs*` e **toda a validação** (`from_dict`) | `Settings` 184–327; `_build` 336; `_backend` 344; `_executor_url` 378; `_testjobs` 399; `from_dict` 461; `load` 534 |
| `paths.py` (17) | `POOL_PROXY_STATE_DIR` → `/var/lib/pool-proxy` (F4/t1938: único dono do literal) | 12–17 |
| `__main__.py` (3) + `cli.py` (35) | `python -m pool_proxy` → `cli.main` (t1938/F2) | 1–3 |

## 3. Fluxos

### 3.1 Requisição de primeiro plano (caminho comum)

`chat` (app.py:614) → parse/normalização (615–645) → `RequestInfo.from_body`
(router.py:33) → ticket de prioridade (postsave.py:71) → `_chat_ready` (651) →
`_probe` (1462, opcional) → gate de testjobs (657–668) → espera da janela 35B
(669–672) → cadeia de handoff (679–686) → laço de admissão (688–800):
`Pool.route` (174) → `ModeManager.enter` (se router) → `Pool.acquire` (243) →
**reserva de slot por conversa** (`ContentionHandoff.reserve_slot`, 71) →
`_forward` (1503) → `_foreground_release` (801) → `defer_owned`/`_low_session_save`
(postsave/contention).

Decisão de rota (`Pool._decide`, 189), nesta ordem: probe exp24 → afinidade
(espelho local, `affinity_max_wait_s` 30) → visão → prompt longo frio
(`long_prompt_tokens`) → menor `cost()` (`BackendState.cost`, router.py:96, com
`prefill_tps`/`decode_tps`/`weight`/penalidade de modo). `wait_est() >
spill_after_s` (60) manda para o backend `overflow`, se existir.

### 3.2 Admissão, fila e saturação

- Semáforo por backend com `np` permisos (`BackendState.sem`), `queued` como reserva
  atômica entre `route()` e `acquire()` (sem `await` entre a decisão e a reserva:
  router.py:174–187).
- `acquire` espera `snapshot_done` (writer pós-resposta) **antes** do semáforo
  (router.py:243–262) e converte estouro em `QueueTimeout` → `spill_target` → retry.
- `spill_after_s`, `queue_timeout_s`, `max_attempts`, `dirty_wait_s`, `low_wait_s` e
  `switch_timeout_s` são os cinco tetos que compõem a latência de borda (ver
  `pool-proxy-fluxos.md` §2 para o orçamento de 180 s da troca de modo).

### 3.3 Fence de KV sujo (t1628 → t1856)

1. Turno termina com save adiado (`low_session_save_every_tokens`) ⇒
   `mark_dirty(st, slot, info)` (router.py:105) grava `slot_dirty` + `dirty_epoch[slot]`
   (epoch da engine vista ao sujar).
2. Qualquer sobreposição futura (outra sessão, primeiro plano, unload, handoff) passa
   por `_flush_dirty` (1201): salva, e se o save for recusado mantém a obrigação.
3. Falha de saúde com slot sujo ⇒ `dirty_fenced` + `operation_blocked`
   (`Pool.mark_failure`, 313) ⇒ backend sai do roteamento.
4. t1856: (a) `_route_dirty_backpressure` (1384) **espera** até `dirty_wait_s` antes
   do 503; (b) `_wait_free_slot` (1285) espera slot exclusivo sair; (c)
   `_release_lost_dirty` (1324) libera o fence **só** com prova de reinício
   (`_engine_epoch`, 1294, via `/slot-operations`), com WARNING e sem tocar no
   snapshot em disco. Sem epoch conhecida ou engine inacessível: fail-closed.

### 3.4 Handoff 27B (3090 → MI50), `handoff.py`

`ColdHandoff.attempt` (1007) — gate: modelo em `handoff_models`, prompt estimado ≥
`handoff_min_tokens`, sem imagem, `x-no-kv-persist` ausente, não é low.
`prepare` (507): `/props` + contrato de estado nas duas pontas → sha256 do GGUF
(`_warm_hashes`) → `/tokenize` (tokens **exatos**) → capacidade de ctx →
`source_slot` → orçamento de prefill derivado dos tokens
(`Settings.handoff_prefill_budget_s`, config.py:307, piso = `handoff_stage_overhead_s`
60 s) → perna de origem **em paralelo** com a lease do modo de destino
(`handoff_switch_overlap`) → `transfer` (shared/copy/tier) → `restore` no slot do
destino → valida `n_restored == len(prefix)`. Quarentena (635–1006) sobrevive a
restart e é reconciliada no boot (184).

### 3.5 Handoff "quente"/contention, `contention.py`

`reserve_slot` escolhe o slot que provavelmente tem o prefixo da conversa
(`slot_hint`: probe → `slot_sid` → índice de sessões; t1843) e o marca em
`slot_busy`; ao fim do turno, `defer_owned` agenda o save pós-resposta e mantém
**um** permit (o do slot salvo) até o writer terminar. `retain_pending` transfere a
posse para a quarentena do tier quando o save é publicado.

### 3.6 Faixa low (workers em lote/Pi)

`_chat_low` (816): registra demanda low, e `_chat_low_loop` (861) só aceita vão
(`Pool.low_candidate`, 291: sem primeiro plano em voo/fila, sem handoff, ocioso há
`low_idle_s`, vaga `min(low_max_inflight, np)`, afinidade sticky
`low_sticky_tokens`/`low_sticky_wait_s`). Erros antes de responder voltam ao laço
(`_LowRetry`), com `low_wait_s` como teto. `low_switch` no `ModeManager` (183) troca
o modo do router só sem demanda de primeiro plano.

### 3.7 Save/restore de slot

| Caminho | Quem chama | O que salva | Onde |
|---|---|---|---|
| sessão low | `_low_session_save` (1404) → `LowSessions.save` (578) | `sess-*.bin` por sid | `/kvslots/handoff` (tmpfs) |
| save adiado | `_flush_dirty` (1201) | o mesmo, forçado, antes de sobrescrever | idem |
| handoff 27B | `handoff.prepare` (`_source_leg` 457) | `pp-handoff-*.bin` (+`.ckpt`) | `handoff_source_dir` |
| tier | `SlotOperations.execute` (599) / `LedgerTierAdapter` | snapshot no tier hot | `/kvslots/handoff/tiers` |

Restore: `sessions.restore_into` (733) para sessão; `handoff.req(..., restore)`
(289) para handoff (com `pin/verify` do tier quando `kv_tiers_handoff`).

### 3.8 KV tiers (D2)

Ativação por backend no boot: `_tier_clients` (255) → `_tier_handshake` (274)
(capability `save_budget_v1`/`snapshot_namespace_v1`) → `_adopt_tier_backend` (297) →
`_finish_tier_activation` (308). Sem o contrato da engine: `kv_tiers_enabled` não
ativa, e a ausência de *qualquer* backend no tier bloqueia o serviço
(`kv_tiers_blocker`). `TierStore` mantém política (hot/cold, bytes) em sqlite com
veredito fail-closed (`Refused`, `HotBudgetRefused`).

### 3.9 Testjobs

`TestJobsRuntime` (227): `signals()` (332) lê saúde/ocio/VRAM; `views()` (370) dá a
visão por placa; `tick()` (493) chama o `Scheduler` puro (`testjobs.py:655`), que
decide admitir/preemptar/hold; `_spawn` (574) local ou `_spawn_remote` (642) via
`ExecutorClient`; `preempt_now` (816) cede a placa quando chega tráfego de produção
(`prod_gate` em `_chat_ready`).

### 3.10 Troca de modo (router MI50)

`ModeManager.tick` (336) a cada `poll`: `decide()` (149) por demanda/histerese →
`switch()` (444): drena (518) → `_save` (595) → `_unload`/`_load` (574/581) →
`_restore` (674), com `block_switch` (injetado pelo App) e `before_unload`
(`_flush_dirty(wait=0)`). `sync()` (383) só na subida; `_check_alive` (349) a cada
`alive_check_s`.

## 4. Estado e dependências

### 4.1 Estado em memória (não sobrevive a restart — exceto o que vira arquivo)

`App`: `tiers`/`tier_backends`/`tier_worker`/`kv_tiers_blocker`, `modes` (1 por
backend router), `cold_handoff`, `contention`/`postsave`, `sessions`, `swap35`,
`testjobs`, `kv_privacy`, `probe`, `metrics`, `session` (aiohttp).

`BackendState` (router.py:65–103): `sem`, `inflight`, `queued`, `healthy`, `fails`,
`avg_s`, `modes`, `handoff_busy`, `operation_blocked`, `dirty_fenced`,
`snapshot_done`, `idle_since`, `low_inflight`, `slot_sid`, `slot_used`, `slot_seq`,
`slot_epoch`, `slot_tokens`, `slot_dirty`, `dirty_epoch`, `engine_epoch`, `slot_busy`
— **22 campos mutáveis**, todos escritos por 3+ módulos. É a estrutura mais acoplada do
serviço.

### 4.2 Estado em disco

| Caminho | Conteúdo | Dono |
|---|---|---|
| `/var/lib/pool-proxy/slot-operations/*.sqlite3` | ledger do contrato de slot-ops (epoch, sequência, índice de snapshots) | `slotops.py` |
| `/var/lib/pool-proxy/request-log.jsonl` (ou `POOL_REQUEST_LOG`) | um registro por requisição | `request_log.py` |
| `/var/lib/pool-proxy/kv-privacy.sqlite3` | quarentena de KV privado | `kvprivacy.py` |
| `/var/lib/pool-proxy/{tiers.sqlite3,…}` | política/generations/pins do tier | `kvtiers.py` |
| `/var/lib/pool-proxy/testjobs/` (+`holds/`), `.disable` | estado dos jobs, lease, kill switch | `testjobs_runtime.py` |
| `/var/lib/pool-proxy/contention.disabled` | kill switch do handoff quente | `contention.py` |
| `/kvslots/handoff/` (tmpfs) e `/kvslots-cold/` | snapshots (`sess-*`, `pp-handoff-*`, trio do tier) | `sessions.py`, `handoff.py`, `kvtiers.py` |
| `/var/lib/prefill35/ledger.jsonl`, `RESTORE_FAILED` | janela 35B (fora deste repo: `deploy/prefill35_ctl.py`) | `swap35.py` |

### 4.3 Configuração (contrato externo de fato)

`deploy/config-handoff-router.yaml` é o arquivo vivo. 99 chaves em `Settings` +
campos de `BackendCfg` (np, models, aliases, router/modes/mode_policy, prefill_tps,
decode_tps, weight, ctx_max, kv_unified_ctx, slotops_ledger_dir, engine_id/owner,
handoff_*). `_build` rejeita **chave desconhecida** — renomear qualquer campo é
quebra de compatibilidade imediata.

### 4.4 Dependências entre módulos (aresta = import)

```
app ──► router, config, hooks, probe, metrics, postsave, modes, handoff, sessions,
        contention, swap35, nontext, schemas, request_log, kvtier_worker, kvprivacy
handoff ──► modes, slotops
contention ──► router, request_log, postsave
postsave ──► router
modes ──► routerctl, slotops, config
routerctl ──► slotops, paths
swap35 ──► handoff, routerctl, slotops
sessions ──► handoff, slotops, snapshots
kvtier_ledger ──► kvtier_adapter, kvtiers, slotops, kvtier_phase
kvtiers ──► kvtier_phase, (kvtier_prefetch por import tardio)
slotops ──► kvtier_phase
testjobs_runtime ──► testjobs, gpu_executor_client
```

Dois ciclos "de conveniência" existem hoje via `import` tardio/`getattr`:
`contention → postsave` (import dentro do método, contention.py:23) e
`kvtiers → kvtier_prefetch` (kvtiers.py:441). Não são erros; são sintoma de que a
divisão atual não é a final.

## 5. Duplicações e regras em dois lugares

| id | Regra | Onde aparece 1 | Onde aparece 2 | Risco |
|---|---|---|---|---|
| D-01 | **Composição por injeção de atributo** (não por contrato) | `app._make_modes` (123–143): `manager.block_switch`, `manager.before_unload`, `manager.nontext_enabled` | `app._start_tiers` (323): `tiers.worker = …`, `tier_worker = …` | qualquer mudança de política exige saber quem escreve o atributo |
| D-02 | **Escolha de slot por conversa** | `ContentionHandoff.slot_hint` (contention.py:91–159): probe → `slot_sid` → índice | `App._low_session_slot` (app.py:1000–1086): mesma ordem, feita de novo | duas implementações da mesma heurística; t1843 corrigiu só a primeira |
| D-03 | **Escrita de snapshot de slot** | `handoff._source_leg` (457) + `transfer` (609) | `sessions.save` (578) + `_low_session_save` (1404) | regras de nome, `.ckpt`, folga de disco e privacidade duplicadas |
| D-04 | **Espera por writer/save pendente** | `postsave.PriorityTicket.wait` (postsave.py:42) | `App._wait_writer` (1271) e `_flush_dirty` (1201) | dois mecanismos de espera sobre o mesmo `snapshot_done` |
| D-05 | **Cliente HTTP da engine** | `handoff._raw_req` (351) | `swap35._engine_request` (339), `probe` (92), `routerctl` (171), `nontext` (68), `gpu_executor_client` (32) | 6 clientes, timeouts e cabeçalhos diferentes |
| D-06 | **Prova de epoch/capability** | `App._engine_epoch` (1294) | `slotops._get_capability` (389) via `handoff.operations_for` e `routerctl.slot_operations_for` | 3 caminhos para a mesma capability |
| D-07 | **Gate de "é handoff"** | `contention.eligible_request` (60) | `handoff.attempt` (1007) e `swap35.attempt` (345+) | limiares 8192 repetidos como literal em 3 lugares |
| D-08 | **Métricas** | `metrics.py` | `kvtiers.prometheus` (app.py:604) e `testjobs.JobMetrics` | formato/prefixo inconsistente (`pool_*` vs nomes próprios) |
| D-09 | **Caminhos de estado** | `paths.state_path` | literais `/var/lib/pool-proxy` em `config-handoff-router.yaml`, `swap35` (ledger_dir) e `testjobs` (job_root) | `POOL_PROXY_STATE_DIR` não cobre todos |
| D-10 | **Estimativa de tokens** | `RequestInfo.from_body` (chars/3.5, router.py:33) | `low_handoff_est_factor` (1,35) e `_need_tokens` (1173) | três estimativas, nenhuma tokenização real fora do handoff |
| D-11 | **Kill switch** | `contention_disable_file` | `testjobs.disable_file` | padrão repetido, sem utilidade compartilhada |
| D-12 | **Ordem de tentativa de handoff** | `_chat_ready` (679–686) hardcoded | `reconcile_startup`/`cleanup` assumem a mesma ordem | política de degradação invisível |

## 6. Código morto, resíduos e dívidas pontuais

| Item | Evidência | Comentário |
|---|---|---|
| `hooks.HandoffPlanner` + `NullHandoff` | só usados em `app.py:98` (default) e `tests/test_pool.py:238–247` | a abstração foi substituída por `ColdHandoff`; o gancho ficou |
| Métodos sem chamador (9) | `kvprivacy.mark_slot` (77), `kvprivacy.get_created_at` (101), `kvtier_prefetch.cancel_now` (140), `kvtiers.pending_reclaim` (661), `kvtiers.release_prefetch` (827), `kvtiers.record_stats` (849), `kvtiers.mark_private` (1076), `modes.models_now` (108), `testjobs.slots_used` (239) | nenhum é usado por código nem por teste (varredura AST + grep) |
| `kvtier_import.py` | nunca importado pelo runtime; só `python -m pool_proxy.kvtier_import` | ferramenta offline vivendo dentro do pacote de produção — **removida na t1938/P-09** (o único teste que a exercitava, `test_t1782::test_import_records_cold_snapshot_for_the_stat_path`, saiu junto; o caminho `stat` do tier frio segue coberto por `test_demote_outside_lock_commits_atomically`) |
| `patches/kv503.diff` | diff de 2026-10-19 já aplicado (`KvCapacity` está em app.py:53) | artefato histórico; **removido na t1938/P-09**, cópia no relatório `data-diag/t1938/` |
| `real/` (`ckpt.sh`, `drive-switch.py`, `rt3090.sh`, `config-3090-router.yaml`, `rtmi50.ini`) | scripts de bancada manual | não entram em deploy; risco de serem copiados como código — **movidos na t1938/P-09** para `bench/real/` |
| `deploy/prefill35_ctl.py` (992) | componente do rtx3090-host copiado para dentro de `pool-proxy/deploy/` | não é deploy do pool; fonte canônica ausente (mapa-codigo) |
| `README.md` (261) vs `IMPORT.md` (114) | README descreve rotas e fluxo; IMPORT descreve a importação do lcpp-study | README é a única especificação de comportamento; desatualiza a cada tarefa |
| `_low_session_slot` com `dirty_wait` inline (1012–1020) | laço de espera próprio | duplica `_wait_free_slot`/`_wait_writer` |

## 7. Superfície externa (o que **não** pode mudar)

Rotas: `POST /v1/chat/completions`, `POST /v1/embeddings`, `POST /v1/ocr`,
`GET /v1/models`, `GET /health`, `GET /metrics`, `GET /stats`, e (com testjobs)
`GET|POST /pool/testjobs`, `DELETE /pool/testjobs/{job_id}`.

Headers: requisição `x-pool-priority: low`, `x-no-kv-persist: 1`,
`x-pool-test-token`; resposta `X-Pool-Backend`, `X-Pool-Reason`, `Retry-After`;
`POOL_CLIENT_KEY` como autenticação de cliente.

Contratos: config YAML (99+ chaves, chave desconhecida reprova), env
(`POOL_PROXY_STATE_DIR`, `POOL_REQUEST_LOG`, `POOL_KEY_*`), paths de estado (§4.2),
nomes de métrica consumidos por `scripts/deploy/pp-metrics-fetch.sh`, e o contrato
`/slot-operations` com as engines (`engine_epoch`, `save_budget_v1`,
`snapshot_namespace_v1`). Ver DESENHO §4.
