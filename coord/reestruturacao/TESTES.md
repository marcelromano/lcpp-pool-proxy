# TESTES — classificação, cortes, suíte rápida e bancada simulada

Base medida: **366 testes coletados** em 29 arquivos (`tests/`), **8 000 linhas**.
Medição única, Windows/Git Bash, CPython 3.12, aiohttp 3.14, `pytest 9.2`,
`pytest-asyncio` em modo `auto`:

```
cd containers/pool-proxy && python -m pytest -q --continue-on-collection-errors \
    --durations=0 -p no:cacheprovider .
→ 32 failed, 334 passed, 4 errors, 5 warnings in 211.78s (3m31s)
```

- 32 falhas = **só POSIX** (`test_testjobs_*` 24, `test_t1754_tier_isolation` 7,
  `test_state_dir` 1); 4 erros de coleta = `import fcntl`
  (`test_t1690_privacy_kvtier`, `test_t1780_tier_phases`,
  `test_t1782_stat_verify_demote_lock`, `test_t1784_handoff_tier_prefetch`).
  Em Linux a suíte está verde (423 testes, `decisions/log.md` §t1848).
- **Achado de instalação:** a suíte não *coleta* com `aiohttp 3.10.5`
  (`AttributeError: module 'aiohttp.web' has no attribute 'RequestKey'` em
  `request_log.py:17`), mas `requirements.txt` declara `aiohttp>=3.9,<4`. O piso real
  é 3.11. Ambiente novo com 3.9/3.10 morre no import — FILA P-02.

## 1. Tempo medido por arquivo

Ordenado por custo (soma de `call`+`setup`+`teardown` da execução única):

| Arquivo | Testes | Medido | Observação |
|---|---:|---:|---|
| `test_handoff.py` | 37 | **85,33 s** | 60,57 s em **um** teste (`test_timeout_releases_reservations`) + ~0,7 s/teste |
| `test_handoff_router.py` | 18 | **21,62 s** | sobreposição prefill×troca com esperas reais (1,4–2,3 s cada) |
| `test_modes.py` | 31 | **20,57 s** | `FakeRouter` dorme `load_delay`/`unload_delay` de verdade |
| `test_pool.py` | 24 | **19,09 s** | 4,35 s + 4,28 s em dois testes de indisponibilidade |
| `test_contention.py` | 18 | **17,50 s** | 1,4–1,7 s/teste (leases + snapshots HTTP) |
| `test_postsave.py` | 17 | **16,37 s** | writer pós-resposta com sleeps de 30 ms × concorrência |
| `test_low_priority.py` | 13 | 6,56 s | esperas de vão (`low_poll`) |
| `test_probe.py` | 8 | 2,99 s | `/slots` com `slots_delay` |
| `test_t1856_repro.py` | 8 | 2,87 s | reprodução do incidente 503 |
| `test_t1843_foreground_slot_stickiness.py` | 5 | 2,10 s | |
| `test_snapshot_reboot.py` | 7 | 1,96 s | |
| `test_mi50_modes.py` | 2 | 1,75 s | |
| `test_t1856_dirty_fence.py` | 6 | 1,31 s | |
| `test_schemas.py` | 27 | 1,29 s | 48 ms/teste — unidade pura |
| `test_metrics_integration.py` | 7 | 0,83 s | |
| `test_t1754_tier_isolation.py` | 7 | 0,64 s | falha rápido no Windows (POSIX) |
| `test_testjobs.py` | 43 | 0,38 s | puro, clock falso já embutido (`Clock`) |
| `test_testjobs_wiring.py` | 40 | 0,19 s | 14 falhas POSIX (curto-circuito) |
| `test_metrics_gates.py` | 8 | 0,17 s | |
| `test_request_log.py` | 12 | 0,10 s | |
| `test_metrics.py` | 8 | 0,06 s | |
| `test_state_dir.py` | 4 | 0,06 s | 1 falha POSIX |
| `test_testjobs_executor.py` | 14 | 0,04 s | 10 falhas POSIX |
| `test_json_object.py` | 2 | 0,01 s | |
| 4 arquivos com `fcntl` | ~57 (423 no Linux − 366 aqui) | **não coletam no Windows** | medir no Linux |

**Conclusão dura:** 6 arquivos concentram **180,5 s de 211,8 s (85 %)**. O piso de
qualquer teste que sobe `App` + `Proxy` + engine falsa é ~1,3–1,5 s — vem de esperas
reais (`health_interval_s`, `queue_timeout_s`/connect, `load_delay`, `low_poll_s`,
polls de 200 ms). Não é lógica lenta: é **relógio real**.

### 1.1 O teste de 60 s

`tests/test_handoff.py::test_timeout_releases_reservations` fixa
`handoff_timeout_s = 0.05`, mas o orçamento real do prefill é
`max(handoff_timeout_s, tokens/prefill_tps*margin + handoff_stage_overhead_s)`
(`config.py:307`), e `handoff_stage_overhead_s` default é **60 s**. Ou seja: o teste
espera 60,05 s para provar um timeout de 0,05 s. Reproduzido isolado: `1 passed in
60.21s`. Correção barata (fatia T-1): `handoff_stage_overhead_s: 0.05` no `make_cfg`
do teste, ou relógio virtual (T-0).

## 2. Classificação

Legenda: **K** manter · **M** fundir/reescrever no alvo · **A** apagar (redundante,
testa implementação ou já coberto pelo banco de cenários).

| Arquivo | Classe | Motivo / destino |
|---|---|---|
| `test_schemas.py` (27) | **K** | unidade pura, 48 ms; fica em `tests/unit/` |
| `test_json_object.py` (2) | **K** | idem, fundir em `test_schemas.py` |
| `test_metrics.py` (8) + `test_metrics_gates.py` (8) | **M** | fundir em `tests/unit/test_metrics.py`; os 8 de gates são asserções sobre o mesmo `render()` |
| `test_request_log.py` (12) | **K** | unidade com arquivo temporário; rápido |
| `test_testjobs.py` (43) | **K** | já é o modelo a copiar: `Scheduler` puro + `Clock` falso; mover para `tests/unit/testjobs/` |
| `test_testjobs_executor.py` (14) | **M** | 10 falham só por path POSIX; separar o que é contrato HTTP do que é `chmod`/`realpath` |
| `test_testjobs_wiring.py` (40) | **M** | integração real (subprocess/ledger): dividir em `wiring` (K) e `posix` (marcar `posix` e rodar só no Linux) |
| `test_t1754_tier_isolation.py` (7) | **M** | idem `posix`; é integração de tier com sockets — candidato a bancada |
| `test_t1780_tier_phases.py`, `test_t1782_stat_verify_demote_lock.py`, `test_t1784_handoff_tier_prefetch.py` | **K** (Linux) / **M** | hoje não coletam no Windows: marcar `posix` explicitamente em vez de morrer no import (skip visível, não `ImportError`) |
| `test_t1690_privacy_kvtier.py` | **K** (Linux) | idem |
| `test_state_dir.py` (4) | **M** | o caso que falha é permissão POSIX; separar em `posix` |
| `test_probe.py` (8) | **M** | 1 teste de contrato exp24 + 1 de fallback bastam na suíte rápida; os 6 de detalhe viram bancada |
| `test_pool.py` (24) | **M** | 6 de unidade de `RequestInfo`/`cost` (K, rápidos); 18 de fluxo (roteamento, 503, SSE, headers) migram para bancada; os dois de 4 s viram cenário com relógio virtual |
| `test_modes.py` (31) | **M** | separar `decide()` puro (K, relógio virtual) de `switch()` (bancada); hoje 31 testes × espera real |
| `test_handoff.py` (37) | **M** | 8 de unidade (gate, validações de contrato, `from_dict`) K; 29 de fluxo → bancada (fail stages, timeout, cancelamento, quarentena) |
| `test_handoff_router.py` (18) | **M** | sobreposição prefill×lease: 4 casos na bancada com clock virtual cobrem os 18 (parametrização idêntica) |
| `test_contention.py` (18) | **M** | 1 caso de unidade (`slot_hint` ordem de prova) + 3 na bancada |
| `test_postsave.py` (17) | **M** | writer/prioridade: 4 na bancada; os 17 hoje custam 16 s |
| `test_low_priority.py` (13) | **M** | 2 de unidade (vão, sticky) + 3 na bancada (trace low) |
| `test_snapshot_reboot.py` (7) | **M** | cenário "restart de engine" da bancada |
| `test_t1856_repro.py` (8) | **K** | é a reprodução do incidente 12/11: manter como regressão nomeada, com tempo real (2,9 s é aceitável) |
| `test_t1856_dirty_fence.py` (6) | **K** | unidade da liberação por epoch |
| `test_t1843_foreground_slot_stickiness.py` (5) | **K** | regressão de retrabalho real (10,7k tokens/turno) |
| `test_mi50_modes.py` (2) | **K** | config de produção (m35/m27) |

### 2.1 O que apagar (com motivo)

| Item | Motivo |
|---|---|
| `test_metrics_gates.py` duplicado de `test_metrics.py` | mesmas asserções sobre `Metrics.render()` |
| 6 dos 8 `test_probe.py` | verificam o mesmo `usable_prefix` com fixtures diferentes; um caso por regra basta |
| ~10 dos 31 `test_modes.py` | repetem `decide()` com a mesma matriz de demanda (a matriz vira tabela de casos na bancada) |
| ~12 dos 37 `test_handoff.py` | cada `fail=` de `test_...` reexecuta o caminho inteiro (≈0,7 s cada) para checar mensagem de erro — parametrizar em 1 caso por estágio |
| os 2 testes de 4 s de `test_pool.py` | o comportamento ("backend caiu → 503") é 1 cenário da bancada; hoje pagam connect timeout real |
| `tests/__pycache__/` | artefato |

## 3. Suíte rápida alvo (< 60 s) e comando único

```
cd containers/pool-proxy && python -m pytest -q -m fast
```

`pytest.ini` ganha (aditivo, não muda a suíte completa):

```ini
[pytest]
asyncio_mode = auto
testpaths = tests
addopts = --strict-markers --durations=10
markers =
    fast: unidade ou fluxo com relógio virtual (alvo < 60 s no total)
    slow: integração com tempo real/socket (bancada ou regressão nomeada)
    posix: exige Linux (fcntl, permissão, path)
```

Composição alvo do `-m fast` (todos já medidos ou na bancada):

| Bloco | Arquivos | Estimativa |
|---|---|---|
| unidade pura | `test_schemas`+`test_json_object`, `test_testjobs`, `test_metrics*`, `test_request_log`, `test_metrics` | ~3 s |
| políticas puras (pós-fatiamento) | `decide()`, `cost()`, `usable_prefix`, `slotselect`, gates de handoff | ~5 s |
| bancada | 5 cenários (TESTES §4.6) | ~10–20 s |
| regressões nomeadas | `test_t1856_repro`, `test_t1856_dirty_fence`, `test_t1843` | ~7 s |
| config/validação | `test_mi50_modes`, `from_dict` (12 erros) | ~2 s |
| **total** | | **~30–40 s** |

O `pytest -q` completo continua existindo (é o gate Linux/CI); a diferença é que a
suíte rápida passa a caber no ciclo de edição.

## 4. PROPOSTA — bancada simulada (engine falsa + relógio virtual + custo)

Objetivo: testar **algoritmos** (roteamento, admissão, fence, handoff, save/restore,
troca de modo) sem engine real, sem socket real de produção, em segundos e de forma
reproduzível. Hoje o `conftest.Fake` só tem `/health` + `/v1/chat/completions`, e cada
arquivo inventa a sua (`SlotEngine` em `test_handoff.py:16`, `FakeRouter` em
`test_modes.py:22`, `Exp24Fake` em `test_probe.py:30`, `Engine` em
`test_t1754_tier_isolation.py:45`, `FakeEngine` em `test_testjobs.py:16`).

### 4.1 Estrutura

```
pool_proxy/bench/            # importado só por tests/ (checagem no CI local)
  clock.py        # VirtualClock: now(), sleep(), advance(dt), run(), pending()
  engine.py       # FakeEngine: contrato completo do llama-server (abaixo)
  router.py       # FakeRouter: /models, /models/load|unload, /slots/{n} save|restore
  cost.py         # CostModel: prefill/decode/save/restore/slots/cache_n
  harness.py      # Harness.env(...) -> (proxy, engines, clock); sem sleep real
  traces/         # *.jsonl: cada linha = {t_ms, tokens, max_tokens, prio, model, turn}
  scenarios/      # test_latency.py, test_queue.py, test_fence.py, test_restart.py, test_handoff.py
```

### 4.2 Engine falsa (contrato completo)

`FakeEngine` responde, com latência **agendada no relógio virtual** (nunca `sleep`):

| Rota | Comportamento |
|---|---|
| `GET /health` | `{"status":"ok"}` ou o status configurado (200/500/503, "Loading model") |
| `GET /props` | `model_path`, `chat_template`, `total_slots`, `n_ctx` (contrato do handoff) |
| `GET /slots` | lista com `id`, `id_task`, `n_ctx`, `is_processing`, `prompt_n`/`cache_n`, `prefix_hash` (exp24) |
| `POST /tokenize` | tokeniza por `chars/token` determinístico (hash do texto → nº fixo por linha) |
| `POST /apply-template` | devolve os mesmos tokens (prova de que o template foi respeitado) |
| `POST /completion`, `POST /v1/chat/completions` | JSON ou SSE; `timings: {prompt_n, cache_n, prompt_ms, predicted_ms}` coerentes com o `CostModel` |
| `POST /slots/{n}?action=save` | grava arquivo de tamanho `bytes_por_token × n`; pode falhar (`n_written 0`, `busy`, `refused`) |
| `POST /slots/{n}?action=restore` | valida o arquivo (tamanho/hash), devolve `n_restored`; pode falhar (`partial`) |
| `POST /slots/{n}?action=erase` | libera o slot |
| `GET /slot-operations` | `{"engine_epoch":…, "save_budget_v1":…, "snapshot_namespace_v1":…}`; epoch muda quando "reinicia" |
| `GET /slot-operations/{op}` / `POST …/ack` | terminal envelope + ack, como `slotops.py` exige |
| `GET /metrics` | texto Prometheus com `prompt_tokens_total`, `n_busy_slots` etc. |
| `GET /models`, `POST /models/load`, `POST /models/unload` (router) | estados `m35`/`m27` com delay de carga do `CostModel` |

Falhas injetáveis por nome (já é o padrão atual de `SlotEngine.fail`): `prefill`,
`save`, `restore`, `partial`, `busy`, `gguf`, `tokens`, `hash`, `decode`, `decode_body`,
`cache`, `refuse`, `oom`, `restart`.

### 4.3 Relógio virtual

- `VirtualClock.now()` devolve o instante lógico (ms), `sleep(s)` agenda no heap.
- `advance(dt)` move para o próximo evento e resolve `sleep`s vencidos **antes** de
  avançar de novo (sem starvation: `sleep(0)` roda primeiro).
- `run_until_idle()` executa até não haver tarefas/eventos pendentes.
- O `App` recebe `clock` (DESENHO §4.3); `EngineClient` usa o mesmo relógio para
  timeouts. Nenhuma espera real dentro da bancada: os 60 s do §1.1 viram 60 ms de CPU.
- Rede: ainda um servidor local em `127.0.0.1:0` (o código é aiohttp e não se quer
  mentir no transporte), mas **as latências não existem** — o `FakeEngine` responde
  no instante agendado.

### 4.4 Modelo de custo

```python
prefill_ms  = (n_tokens - cache_n) / prefill_tps * 1000
decode_ms   = n_predict / decode_tps * 1000
save_ms     = bytes / save_mbps * 1000      # default 400 MB/s (3090) / 180 MB/s (MI50)
restore_ms  = bytes / restore_mbps * 1000   # default 250 / 60 (split tensor via PCIe)
cache_n     = LCP(tokens, slot.tokens)      # por slot, com n_ctx compartilhado quando kv-unified
slot_busy   = np simultâneos; resto entra na fila do próprio motor
```

Cada perfil (`3090-27b`, `mi50-27b`, `mi50-35b`) é uma linha de configuração com
`prefill_tps`, `decode_tps`, `np`, `n_ctx`, `kv_bytes_per_token`, `save_mbps`,
`restore_mbps` e `load_s` (troca de modo) — os números de produção já existem na
config do proxy (`prefill_tps: 630/220`, `decode_tps: 65/30`) e no runbook
(`35B→27B ~9 s`, restore MI50 20–38 s).

### 4.5 Cenários reproduzíveis (arquivos `.jsonl` versionados)

| Cenário | Trace | O que mede |
|---|---|---|
| `latency` | 200 requisições, prompts 1k–120k, 1 modelo | p50/p95 de admissão, escolha `reason`, tokens re-prefillados |
| `queue` | np=2, 8 clientes concorrentes + 2 low | ordem de admissão, spill, `low_wait`, 503 |
| `fence` | turno low com save adiado + engine `busy` no save | 503 vs espera (`dirty_wait_s`), estado de `slot_dirty` |
| `restart` | engine morre com slot sujo e volta com epoch nova | liberação do fence, WARNING, snapshot preservado |
| `handoff` | prompt 40k/79k/127k, 3090→MI50 (e 35B com janela) | fail stages, `lease_wait`, `n_restored`, fallback |
| `switch` | demanda m35→m27→m35 com low no meio | drenagem, save/restore, demanda que espera sobrevive (t1523) |
| `trace-pi` | trace real de um turno de agente (60–130k) | custo total vs medição de produção |

Cada cenário fixa a **seed** e assere sobre um resumo determinístico
(`{"decisions": {...}, "p50_ms": …, "saved_bytes": …, "restored": …, "s503": …}`),
não sobre tempo de parede. Rodam em < 2 s cada (hoje: 6 arquivos, 180 s).

### 4.6 Quais testes atuais a bancada substitui

| Hoje | Testes | Depois |
|---|---|---|
| `test_handoff.py` (fluxo) | 29 | 1 cenário `handoff` + 8 unidades mantidas |
| `test_handoff_router.py` | 18 | 4 casos do mesmo cenário (parametrizados) |
| `test_contention.py` (fluxo) | 17 | 3 casos do cenário `fence`/`handoff` |
| `test_postsave.py` (fluxo) | 13 | 4 casos do cenário `fence` |
| `test_modes.py` (switch) | ~20 | 5 casos do cenário `switch` |
| `test_pool.py` (fluxo) | 18 | 6 casos dos cenários `latency`/`queue` |
| `test_low_priority.py` (fluxo) | 11 | 3 casos de `trace-pi`/`queue` |
| `test_snapshot_reboot.py` | 7 | 1 caso do cenário `restart` |
| `test_probe.py` (detalhe) | 6 | 2 casos de `latency` (afinidade exata) |

**Não** substituídos (continuam unidade): `test_schemas`, `test_json_object`,
`test_request_log`, `test_metrics*`, `test_testjobs`, `test_t1856_dirty_fence`,
`test_t1843_*`, `test_t1856_repro` (regressão nomeada, tempo real).

### 4.7 Ordem de adoção (casa com DESENHO §6)

1. **F0a**: `bench/clock.py` + `bench/engine.py` movendo `SlotEngine` (hoje em
   `test_handoff.py:16`) para lá — sem mudar nenhum teste (import apenas).
2. **F0b**: `bench/cost.py` + `harness.py`; migrar `test_handoff.py::test_timeout…`
   para o relógio virtual (mata o teste de 60 s; suíte cai ~60 s).
3. **F0c**: cenários `fence` e `restart` (substituem 11 testes de fluxo).
4. **F0d**: cenários `queue`/`latency` com traces reais do Pi.
5. Marcar `fast`/`slow`/`posix`; publicar `python -m pytest -q -m fast` como o
   comando do ciclo de edição e `pytest -q` (Linux) como gate de deploy.
