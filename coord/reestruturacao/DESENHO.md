# DESENHO — arquitetura modular alvo do pool-proxy

Objetivo: tornar uma mudança pequena (uma política de admissão, um limiar, um caminho
de save) uma edição **local e testável em segundos**, sem mudar nada do que o
LiteLLM, as engines, os scripts de deploy e o operador veem.

Referências de forma: `coord/reestruturacao/{MAPA,TESTES,FILA}.md` (este diretório) e
o precedente do walkietalkie (`D:/work/herdr-walkietalkie/coord/reestruturacao/`).
Este documento é desenho: nenhuma linha de produção foi alterada.

## 1. Diagnóstico em cinco frases

1. `App` (1 605 linhas, 58 métodos) concentra **composição, HTTP, admissão,
   faixa low, dirty/fence, epoch, handoff e forward**; as seções de comentário do
   arquivo são 4, mas as responsabilidades são 11 (MAPA §2.2).
2. O acoplamento entre `App` e os colaboradores é por **atributo injetado**
   (`manager.block_switch = lambda…`, `tiers.worker = …`), não por contrato: um teste
   de `ModeManager` não sabe o que o `App` impõe a ele (MAPA D-01).
3. Quatro caminhos de snapshot (handoff, contention, sessão, tier) repetem as mesmas
   regras de "slot sujo", nome de arquivo, `.ckpt` e folga de disco (MAPA D-03).
4. A escolha de slot por conversa existe **duas vezes** (t1843 corrigiu uma), o que
   já custou 10,7k tokens de prefill repetido por turno.
5. A suíte leva **212 s** no Windows/WSL e 423 testes no Linux; um único teste custa
   **60 s** por causa de um piso de orçamento (`handoff_stage_overhead_s`).

## 2. Princípios

1. **Uma regra, um dono.** Slot sujo, epoch, afinidade, save, restore, gate de
   handoff, admissão e faixa low têm cada um exatamente um módulo.
2. **Contrato, não atributo.** Quem precisa de política recebe uma função/objeto
   tipado na construção (protocolo em `hooks.py`), nunca `setattr` de fora.
3. **Adaptador de engine único.** Toda conversa com llama-server/router passa por um
   cliente (`EngineClient`) com o mesmo timeout, autenticação e tratamento de erro.
4. **Relógio e custo injetados.** `now()` e `sleep()` vêm de um objeto `Clock`;
   benchmarks de decisão rodam com relógio virtual (TESTES §4).
5. **Estado é contrato.** `BackendState` pode ser reorganizado por composição
   (`slots`, `dirty`, `traffic`) mas os nomes usados por código/testes de fora
   (`slot_dirty`, `slot_sid`, `operation_blocked`, …) ficam como *properties* até a
   última fatia.
6. **Fatias de ≤1 h**, cada uma verde sozinha, publicável sozinha (o deploy reinicia
   o proxy: drenar antes, ver FILA P-13).
7. **Nada novo em produção sem kill switch** quando a fatia muda um caminho quente
   (padrão já usado: `contention_disable_file`, `dirty_wait_s: 0`, `schema_normalize`).

## 3. Árvore alvo

```
pool_proxy/
  __main__.py / cli.py          # entrada: argparse + web.run_app (hoje app.py:1588–1605)
  app.py  (~150)                # só composição: monta serviços, registra rotas, start/stop
  config/
    schema.py                   # dataclasses Settings/BackendCfg/ModePolicy/… (config.py:1–330)
    validate.py                 # _build/_backend/_testjobs/from_dict/load (config.py:330–536)
  http/
    routes.py                   # build(): tabela de rotas e middlewares (app.py:184–198)
    endpoints.py                # health, models, stats, metrics, auth, request-metrics (app.py:149–183, 544–612)
    proxy.py                    # _forward + streaming + X-Pool-* + cache_n (app.py:1503–1583)
  lifecycle.py                  # _start/_stop, ativação por backend do tier, health loop (app.py:199–543)
  routing/
    request_info.py             # RequestInfo.from_body (router.py:33–64)
    pool.py                     # BackendState/Pool/route/_decide/acquire/release/saúde (router.py)
    admission.py                # laço de primeiro plano (app.py:651–815)
    lowband.py                  # _chat_low/_chat_low_loop/_low_release (app.py:816–999)
    slotselect.py               # escolha de slot por conversa (MAPA D-02) — dono único
  kv/
    dirty.py                    # slot_dirty, fence, epoch, backpressure (app.py:1173–1403)
    sessions.py                 # (arquivo atual)
    handoff.py                  # planner (gate/política) | transport (só I/O)
    swap35.py
    tier/                       # kvtiers.py, kvtier_{ledger,adapter,worker,phase,prefetch,import}.py
  modes/                        # modes.py + routerctl.py
  testjobs/                     # testjobs.py (puro) + runtime.py + executor_client.py
  obs/                          # metrics.py, request_log.py, paths.py
  privacy.py                    # kvprivacy.py
  engine.py                     # EngineClient (novo; unifica MAPA D-05/D-06)
  bench/                        # engine falsa + clock virtual (TESTES §4) — fora do runtime
```

`bench/` é código de teste de primeira classe, importado só por `tests/`; nunca entra
no caminho de produção (checagem: `grep -r "pool_proxy.bench" pool_proxy/` = 0 fora de
`bench/`).

## 4. Contratos internos

### 4.1 `EngineClient` (novo, `engine.py`)

```python
class EngineClient(Protocol):
    async def props(self) -> dict                       # GET /props
    async def slots(self) -> list[dict]                 # GET /slots
    async def tokenize(self, body: dict) -> list[int]   # POST /tokenize
    async def apply_template(self, body: dict) -> list[int]
    async def chat(self, raw: bytes, *, slot: int | None, model: str | None) -> Upstream
    async def slot_op(self, op: str, slot: int, filename: str | None = None) -> dict  # save/restore/erase
    async def capability(self) -> dict                  # GET /slot-operations
    def model_of(self) -> str | None
```

Implementações: `DirectEngine` (3090) e `RouterEngine` (MI50, delega ao `RouterCtl` e
resolve alias→modelo). **Toda** chamada HTTP do serviço passa por aqui; `handoff`,
`swap35`, `probe`, `routerctl`, `nontext` e `testjobs` deixam de ter `session.post`
próprio. Timeout, `handler_cancellation`, `auth` e reconexão ficam num só lugar.

### 4.2 Políticas (funções puras, testáveis sem I/O)

| Protocolo | Entrada | Saída | Substitui |
|---|---|---|---|
| `RoutePolicy` | `RequestInfo`, `list[BackendState]` | `(backend, reason)` | `Pool.route/_decide/_decide_probed` |
| `AdmissionPolicy` | estado da frota | `(backend, slot_hint, lease)` | app.py:688–800 |
| `LowPolicy` | estado + demanda low | `backend\|None` | `Pool.low_candidate` + `_chat_low_loop` |
| `SlotSelectPolicy` | `st`, `info`, índice de sessões | `slot\|None` | `contention.slot_hint` **e** `_low_session_slot` |
| `DirtyPolicy` | `st`, `slot`, deadline | `settled\|timeout\|lost` | `_flush_dirty`/`_route_dirty_backpressure` |
| `HandoffPlanner` | `info`, frota | `attempt\|None` | cadeia hardcoded app.py:679–686 |
| `ModePolicy` | existente (`config.ModePolicy`) | mantém | — |

### 4.3 `Clock` (novo, `pool_proxy/clock.py`)

```python
class Clock(Protocol):
    def now(self) -> float
    async def sleep(self, s: float) -> None
```

`SystemClock` = `time.monotonic`/`asyncio.sleep`. `VirtualClock` (em `bench/`) avança
por `advance(dt)` e resolve `sleep` na ordem. Regra: **nenhum** `time.monotonic()` ou
`asyncio.sleep()` cru dentro de `routing/`, `kv/dirty.py`, `modes/` e `testjobs/`
(checagem por grep no CI local, como o teste `test_sem_relogio_real`). `kvtiers` e
`slotops` ficam fora nesta etapa (thread + sqlite, relógio de parede é correto).

### 4.4 Estados compostos

`BackendState` passa a ser composição rasa, com os mesmos nomes expostos:

```python
class BackendState:
    cfg; traffic            # sem, inflight, queued, avg_s, idle_since, low_inflight
    health                  # healthy, fails, operation_blocked, dirty_fenced, handoff_busy
    slots                   # slot_sid, slot_used, slot_seq, slot_epoch, slot_tokens, slot_busy
    dirty                   # slot_dirty, dirty_epoch, engine_epoch, snapshot_done
    modes                   # ModeManager (router)
```

`traffic`/`health`/`slots`/`dirty` expõem os campos antigos como `@property` (ida e
volta) durante duas fatias; a remoção dos aliases é uma fatia própria e só depois de
`grep -rn 'slot_dirty' tests/` = 0.

## 5. O que fica **igual** (compatibilidade)

| Superfície | Garantia |
|---|---|
| Rotas HTTP | as 7 de texto + 3 de testjobs, mesmos métodos e códigos (200/400/401/404/409/503) com os mesmos corpos JSON de erro (`{"error":{"message":…}}`) |
| Headers | requisição `x-pool-priority`, `x-no-kv-persist`, `x-pool-test-token`; resposta `X-Pool-Backend`, `X-Pool-Reason`, `Retry-After` (503 de KV sujo e de fila) |
| Config YAML | **todas** as 99 chaves de `settings`, todos os campos de backend, `mode_policy`, `handoff_35b`, `testjobs`; chave desconhecida continua reprovando (`_build`) |
| Env | `POOL_PROXY_STATE_DIR`, `POOL_REQUEST_LOG`, `POOL_CLIENT_KEY`, `POOL_KEY_RTX3090`, `POOL_KEY_MI50`, `POOL_KEY_PREFILL35`, `POOL_REQUEST_LOG_*` |
| Paths | `/var/lib/pool-proxy/…`, `/kvslots/handoff/…`, `/kvslots-cold/…`, `/var/lib/prefill35/…` (nomes de arquivo `sess-*.bin`, `pp-handoff-*.bin`, `.ckpt`, índices) |
| Métricas | nomes e labels atuais (consumidos por `scripts/deploy/pp-metrics-fetch.sh` e pelo `pool_backend_mode`/`pool_handoff_total` citados no runbook) |
| Contrato com a engine | `/slot-operations` (capability `engine_epoch`, `save_budget_v1`, `snapshot_namespace_v1`), envelope terminal, ack — **não muda nesta etapa** |
| Unit systemd | `ExecStart` (`python -m pool_proxy -c …`), `DynamicUser`, drop-ins (`handoff.conf`, `p2/p0`, `d2-cold`, `testjobs`) |
| Log | linhas usadas na operação: `pedido: backend=… motivo=…`, `decisao_low …`, `sessao: save em …`, `handoff low: …`, `sessao: KV residente perdido …`, `backend …: fence de KV sujo liberado` |
| Deploy | `scripts/deploy/pool-proxy.sh` (apply exige árvore limpa + commit; health com `HEALTH_WAIT=180`, aceita 200/503 vivo) — nenhuma mudança de mecanismo |

Regra de ouro: se uma fatia precisa mudar qualquer linha da tabela acima, ela é
**anunciada** e vem com kill switch + rollback literal no resultado.

## 6. Plano em fatias (≤1 h cada, ordenadas por risco)

"Risco" = chance de afetar tráfego/estado de produção. Ordem crescente.

| id | fatia | o que muda | teste direcionado | critério de pronto | risco |
|---|---|---|---|---|---|
| F0 | **bancada simulada** (`bench/`): engine falsa + clock virtual + custo | nada em produção | `pytest -q tests/bench` (novo) | 5 cenários (trace de carga, concorrência, fence, restart de engine, handoff) rodando < 10 s no total | nenhum (só teste) |
| F1 | remover código morto | 9 métodos + `hooks.NullHandoff`/`HandoffPlanner` | suíte inteira | `grep` = 0 e suíte verde | nenhum |
| F2 | `cli.py` + `app.main` movidos | 15 linhas | `python -m pool_proxy --help`; `test_health.sh` do deploy (dry-run local) | mesma assinatura de linha de comando (`-c`, `--host`, `--port`) | nenhum |
| F3 | `config/` (schema + validate) | só movimentação | `pytest -q tests/test_schemas.py tests/test_mi50_modes.py`; `poetry`-free import check | `from_dict` idêntico: config viva parseia e as 12 validações de erro continuam reprovando | baixo |
| F4 | `paths.py` cobre todos os caminhos de estado | `swap35` ledger, `testjobs` dirs, kill switches | `tests/test_state_dir.py` + novo teste de `POOL_PROXY_STATE_DIR` | nenhum literal restante de `/var/lib/pool-proxy` em `pool_proxy/` (grep) | baixo |
| F5 | `http/routes.py` + `http/endpoints.py` | move `build`, `health`, `models`, `stats`, `metrics`, middlewares | `test_metrics_integration.py`, `test_pool.py::test_health_*` | mesmas rotas, mesmos códigos; `curl` local do `deploy/` ainda 200 | baixo |
| F6 | `engine.py` (cliente único) — **fase 1: leitura** (`props`, `slots`, `tokenize`, `capability`) | substitui `_raw_req` GET, `probe`, `routerctl` GET | `test_probe.py`, `test_handoff.py::test_contract*`, `bench/` | todas as chamadas GET passam pelo `EngineClient`; nenhum `session.get` fora de `engine.py` | baixo/médio |
| F7 | `engine.py` fase 2: `slot_op` + `chat` | save/restore/erase e forward | `test_handoff.py` (37), `test_contention.py` | `grep -c 'session.post' pool_proxy/` = 1 (só `engine.py`) | médio |
| F8 | `routing/slotselect.py`: unifica `slot_hint` + `_low_session_slot` | uma heurística, dois chamadores | `test_t1843_foreground_slot_stickiness.py` + novo caso low | as duas rotas concordam no slot para o mesmo `info` (teste de propriedade) | médio |
| F9 | `kv/dirty.py`: `DirtyGuard` (mark/forget/flush/wait_writer/epoch/release) | move app.py:1201–1403, sem mudar regra | `test_t1856_repro.py`, `test_t1856_dirty_fence.py`, `test_postsave.py` | 0 chamada a `st.slot_dirty` fora de `kv/dirty.py` e `router.py` | médio |
| F10 | `http/proxy.py`: `_forward` isolado | move 80 linhas, extrai `Upstream` | `test_pool.py` (header/SSE/cache_n), `test_metrics_integration.py` | mesmo corpo/headers/códigos nos 4 caminhos (json, SSE, 503 kv, 502 retry) | médio |
| F11 | `HandoffPlanner` + ordem configurável (`contention → cold → swap35`) | sai do hardcode | `bench/` cenário handoff + `test_handoff_router.py` | ordem padrão idêntica; trocar a ordem por config não muda o resultado dos testes que a fixam | médio |
| F12 | `routing/admission.py` (laço de primeiro plano) | move app.py:651–815 | `test_pool.py`, `test_metrics_gates.py`, `bench/concorrencia` | mesmos `pool_route_decisions_total` por motivo no cenário de bancada | alto |
| F13 | `routing/lowband.py` | move app.py:816–999 | `test_low_priority.py`, `test_mi50_modes.py`, `bench/trace-low` | mesmas decisões (`decisao_low`) nos traces | alto |
| F14 | `kv/handoff.py` = `planner` + `transport` | separa gate/política de I/O | `test_handoff.py` inteiro + `bench/handoff` | `planner` sem `session`; `transport` sem regra de limiar | alto |
| F15 | `lifecycle.py` + ativação de tier por backend | move `_start/_stop/_start_tiers` | `test_t1754_tier_isolation.py` (Linux) | boot com 0/1/2 backends no tier reproduz os 3 comportamentos atuais | alto |
| F16 | `app.py` vira composição (~150 linhas) + aliases de `BackendState` | nada de comportamento | suíte completa + `bench/` | `app.py` < 200 linhas; `wc -l` de cada módulo novo ≤ 500 | alto |

Dependências: F0 antes de F8/F11–F16 (precisa da bancada); F6 antes de F7; F9 antes
de F12/F13 (o laço usa `DirtyGuard`); F1–F5 podem correr em paralelo com F0.

**Estado (14/11):** F0 fechada (t1888); **F1+F3+F5 fechadas juntas na t1937**
(`pool_proxy/config/{schema,validate}.py`, `pool_proxy/http/{routes,endpoints}.py` com
`App(RoutesMixin, EndpointsMixin)`, `app.py` 1 623 → 1 504 linhas, guarda de regressão em
`tests/test_estrutura_f1.py`); F8 fechada na prática pelo P-05 (t1890/t1891, `slot_affinity.py`);
**F2+F4 fechadas na t1938** (`pool_proxy/cli.py` com `main`/`run_app_kwargs`, `app.py` 1 504 →
1 485 linhas; `paths.py` único dono do literal do diretório de estado, os dois kill switches
incluídos; guarda em `tests/test_estrutura_t1938.py`) junto com o **P-09** (resíduos:
`kvtier_import.py`, `patches/kv503.diff` e `real/` → `bench/real/`).
Restam F6, F7, F9–F16.

### 6.1 Como medir a fatia (definição de pronto comum)

1. `python -m pytest -q -m fast` < 60 s (TESTES §3) e o teste direcionado citado.
2. `git diff --stat` da fatia ≤ ~300 linhas (se passou, fatiar mais).
3. Nenhuma linha da tabela do §5 alterada — ou o item marcado como **⚠ anunciado**
   no resultado, com rollback literal.
4. Deploy: só por `scripts/deploy/pool-proxy.sh apply` (commit no remoto, árvore
   limpa, `--yes`), drenando antes (`inflight=0`) — o restart derruba pedidos em voo
   (FILA P-13).
5. Rollback: `rollback` do script (guarda 2 gerações) + kill switch quando existir.

## 7. Ordem de execução sugerida (duas ondas)

- **Onda 1 (baixo risco, destrava o resto):** F0, F1, F2, F3, F4, F5, F6, F7.
  Entrega: base modular de config/HTTP/engine + bancada, ~7 h de worker.
- **Onda 2 (caminho quente):** F8, F9, F10, F11, F12, F13, F14, F15, F16.
  Entrega: `app.py` fino, políticas puras, slot selection única, dirty isolado.
- Fora desta etapa (FILA): portar o mesmo desenho para `mi50-router`/`prefill35_ctl`
  e remover `deploy/prefill35_ctl.py` daqui.
