# FILA — backlog de longo prazo do pool-proxy

Formato: `id | tipo | descrição | evidência | custo | prioridade | maturidade`.
Custo: **S** ≤1 h de worker · **M** 1–3 h · **L** >3 h (fatiar antes).
Prioridade: **P0** bloqueia ou engana agora · **P1** próximo ciclo · **P2** melhoria
planejada · **P3** quando sobrar.
Maturidade: **ideia** · **triado** · **em desenvolvimento** · **qualificado**
(medido/provado) · **em produção**.
**⚠** = muda contrato observável (rota, header, config, path, métrica, log) e exige
anúncio + rollback literal.

Fontes mineradas: `git log` de `containers/pool-proxy/` e do repo,
`ai_docs/reference/pool-proxy-fluxos.md`, `ai_docs/backlog.md` (itens de pool-proxy),
`ai_docs/decisions/log.md` (2026-10-08 → 13/11).

## Fila

| id | tipo | descrição | evidência | custo | prioridade | maturidade |
|---|---|---|---|---|---|---|
| P-01 | gargalo | `App` concentra 11 responsabilidades (1 605 linhas, 58 métodos); composição por `setattr` de política nos colaboradores | MAPA §2.2, D-01; `app.py:123–143`, `:323–414`; DESENHO §6 (F9–F16) | L (16 fatias S/M) | P0 | triado |
| P-02 | bug | `requirements.txt` declara `aiohttp>=3.9,<4`, mas o código usa `web.RequestKey` (3.11+): ambiente novo com 3.10 morre **no import** e a suíte não coleta | medido: aiohttp 3.10.5 → `AttributeError` em `request_log.py:17`; com 3.14.5 coleta 366 testes | S | P0 | qualificado |
| P-03 | bug | `test_timeout_releases_reservations` espera **60 s** para provar timeout de 0,05 s: o orçamento de prefill tem piso `handoff_stage_overhead_s` (60 s) | reproduzido isolado: `1 passed in 60.21s`; `config.py:307`; TESTES §1.1 | S | P0 | qualificado |
| P-04 | gargalo | suíte completa leva **211,8 s** e 85 % disso está em 6 arquivos (handoff 85 s, handoff_router 22, modes 21, pool 19, contention 18, postsave 16); piso de ~1,4 s por teste de `App` por espera real | medição única 13/11 (§TESTES 1); `tests/test_modes.py:22` (`FakeRouter` dorme), `conftest.py:19` | M | P0 | qualificado |
| P-05 | gargalo | escolha de slot por conversa existe **duas vezes** (`ContentionHandoff.slot_hint` e `App._low_session_slot`); a correção t1843 mexeu só na primeira | `contention.py:91–159` vs `app.py:1000–1086`; MAPA D-02; impacto medido no t1843 (`selected slot by id 0,1,0,1,0`, ~10,7k tokens/turno) | M | P1 | triado |
| P-06 | gargalo | quatro caminhos de snapshot (handoff, contention, sessão low, tier) repetem nome/`.ckpt`/folga de disco/privacidade | MAPA D-03/D-04; `handoff.py:457/609`, `sessions.py:578`, `app.py:1201/1404` | L | P1 | triado |
| P-07 | evolução | cliente HTTP da engine único (`EngineClient`): hoje 6 clientes com timeouts e cabeçalhos diferentes | MAPA D-05/D-06; `handoff._raw_req:351`, `swap35._engine_request:339`, `probe.py:92`, `routerctl.py:171`, `nontext.py:68`, `gpu_executor_client.py:32` | M | P1 | triado |
| P-08 | feature | bancada simulada: engine falsa com contrato completo (`/completion`, `/slots save|restore|erase`, `/health`, `/metrics`, `/slot-operations`) + relógio virtual + modelo de custo; cenários `latency/queue/fence/restart/handoff/switch/trace-pi` em segundos | TESTES §4; hoje `SlotEngine` vive dentro de `test_handoff.py:16` e cada arquivo inventa a sua fake (6 classes: `Fake`, `SlotEngine`, `FakeRouter`, `Exp24Fake`, `Engine`, `FakeEngine`) | M | P1 | ideia |
| P-09 | melhoria | código morto e resíduos no pacote: 9 métodos sem chamador, `hooks.NullHandoff`/`HandoffPlanner`, `kvtier_import.py` (CLI offline, nunca importado), `real/` (scripts de bancada), `patches/kv503.diff` (já aplicado) | MAPA §6; varredura AST+grep 13/11 | S | P1 | **fechado em t1938** (9 métodos + hooks na t1937/F1; `kvtier_import.py` e `patches/` removidos, `real/` → `bench/real/`; branch `pp-f2`, deploy pendente) |
| P-10 | evolução | `deploy/prefill35_ctl.py` (992 linhas) mora aqui, mas roda no rtx3090-host e **não tem fonte canônica** no repo (entrou como cópia na t1522) | `mapa-codigo.md` §rtx3090-host "prefill 35B: sem fonte"; `deploy/prefill35_ctl.py`; `swap35.py` fala com `ctl_url` | M | P1 | triado |
| P-11 | bug | `POOL_PROXY_STATE_DIR` não cobre todos os paths de estado (ledger do 35B, dirs de testjobs, kill switches) — a suíte já leu sqlite **de produção** uma vez | `decisions/log.md` §"08/11 — t1729 fixtures do pool"; MAPA D-09; `paths.py:12`; `config-handoff-router.yaml` (ledger_dir/job_root literais) | S | P1 | **fechado em t1938/F4** (ledgers, dirs de testjobs e os dois kill switches via `state_path()`; só `paths.py` tem o literal; `tests/test_estrutura_t1938.py` + `test_state_dir.py`; branch `pp-f2`, deploy pendente) |
| P-12 | gargalo | D2 (KV tiers) está em produção, mas as melhorias t1780/t1782/t1784 ficaram **OFF** por falta de contrato na engine (t1795): ~2,9k linhas de `kvtier_*` dormentes, sem teste rápido | `decisions/log.md` §t1795, §t1782, §t1784; `config.py:184–238` (flags default OFF); `kv_tiers_enabled: true` na config viva | M | P2 | triado |
| P-13 | gargalo | todo restart do pool-proxy derruba pedidos em voo e a subida leva ~75 s (probe da MI50 + handshake de tier + sync de modos) | `decisions/log.md` §t1843 ("restart ok … subida ~75 s por probe da MI50"); `app.py:199–242` | M | P2 | triado |
| P-14 | bug | deploy por script já deu 2 falsos negativos de health (503 legítimo "sem backend"/"vivo com JSON") — risco de rollback em deploy correto | `decisions/log.md` §t1848 ("health falhou … rollback automático OK; lib.sh ganhou HEALTH_WAIT=180") e §t1856 ("health=503 porque as DUAS engines estavam em janela … `HEALTH_OK_CODES`") | S | P2 | em produção (mitigado) |
| P-15 | melhoria | limiares como literal repetido (`8192` em 3 gates de handoff, 1 000 tokens de imagem, `4096` de folga) — mudar um exige lembrar dos outros | MAPA D-07; `contention.py:60`, `handoff.py:1007+`, `app.py:1173` | S | P2 | triado |
| P-16 | melhoria | métricas em três formatos (`pool_*` em `metrics.py`, nomes próprios em `kvtiers.prometheus`, `testjobs.JobMetrics`); sem `_total` consistente | MAPA D-08; `app.py:601–612`; `metrics.py:156` | S | P2 | triado |
| P-17 | feature | pool-proxy gerindo modelos **não-texto** (STT/TTS/Whisper/MinerU/embeddings/visão) com a mesma admissão/carga sob demanda — hoje só há repasse (`nontext.py`) e o modo `embed` | `ai_docs/backlog.md:220`; `nontext.py`; `modes.py` (`nontext_modes`) | L | P2 | ideia |
| P-18 | melhoria | contrato `/slot-operations` (1 090 linhas de `slotops.py`) não tem especificação no repo: quem lê o código descobre `engine_epoch`, `save_budget_v1`, envelope terminal | `slotops.py:36–209`; ausência em `README.md`; `pool-proxy-fluxos.md` só cita "protocolo de operação de slot" | M | P2 | triado |
| P-19 | evolução | remover caminho legado de handoff "frio" quando `contention_handoff` está ligado (hoje `cold_handoff.attempt` roda como 2ª tentativa sempre) ⚠ | `app.py:679–686`; `contention.py:57`; config viva `contention_handoff: true` | M | P3 | ideia |
| P-20 | melhoria | observabilidade de decisão: `request-log.jsonl` já registra muito, mas não há `GET /stats` explicável por regra (por que este pedido foi para aquele backend, quanto esperou em cada portão) | `request_log.py:167–305`; `app.py:557` (`stats_ep`) | M | P3 | ideia |
| P-21 | evolução | documentação: `README.md` (261 linhas) é a única especificação e desatualiza a cada tarefa; `IMPORT.md` descreve a importação do lcpp-study | MAPA §6; `README.md`; após as fatias do DESENHO o README precisa de `docs/` por módulo | M | P3 | triado |
| P-22 | melhoria | `App` injeta `before_unload = _flush_dirty(wait=0.0)` e `block_switch` por lambda: qualquer refatoração de `ModeManager` exige conhecer o `App` (contrato implícito) | `app.py:123–143`; `modes.py:509` (`_hold_lifecycle_target`), `:708` | S | P3 | triado |

> Nenhum item desta fila propõe mudança do contrato com a engine ou do LiteLLM.
> Só **P-19** muda superfície observável (e é o único com ⚠).

## Causas de retrabalho (mineradas) e práticas

### 1. A produção era a fonte, não o repo
**Causa:** durante meses o código foi editado em `/opt/pool-proxy` (sem git): 21
módulos e 9 testes existiam **só** lá; o clone do control-host estava parado na t1522 com 14
arquivos modificados à mão; ~60 backups manuais / ~300 MB.
**Evidência:** `mapa-codigo.md` (t1844), commits `4a1a6f14`, `509a94eb`;
`decisions/log.md` §t1844, §t1848.
**Prática adotada:** repo é a fonte, `scripts/deploy/pool-proxy.sh` (`adopt` →
`diff` → `apply`/`rollback`, registro em `/var/lib/deploy`, backup único rotativo).
**Prática nova:** nenhuma fatia do DESENHO pode ser aplicada por `scp`/`sed`.

### 2. Base de testes divergente e não portátil
**Causa:** a suíte nasceu com 146 testes (t1431), passou a 308 (t1628), 423 (t1848),
mas cada tarefa trouxe o seu arquivo `test_tNNNN_*.py`; 4 dependem de `fcntl` e 32
falham no Windows; `aiohttp` mudou de API e o piso do `requirements` ficou errado.
**Evidência:** `decisions/log.md` §t1431/§t1628/§t1848; medição TESTES §1; P-02/P-04.
**Prática nova:** suíte rápida `< 60 s` (`-m fast`), marcadores `posix`/`slow`,
bancada simulada, e o gate completo só no Linux (deploy).

### 3. Cadeia D2 dependente de contrato da engine
**Causa:** o tier de KV exigiu capability na engine (`save_budget_v1`,
`snapshot_namespace_v1`) e foi fatiado em t1625 → t1627 → t1628 → t1655…t1673 →
t1754 → t1780 → t1782 → t1784 → t1795, cada uma com flags próprias; no fim várias
ficaram **OFF**.
**Evidência:** `decisions/log.md` §t1628, §t1754, §t1780, §t1782, §t1784, §t1795;
`config.py:184–238`.
**Prática nova:** especificar o contrato (P-18) e cobri-lo na bancada (§4.2) antes de
mais uma rodada de flags.

### 4. Handoff reescrito quatro vezes
**Causa:** 27B (t1520), janela 35B na 3090 (t1522), handoff "quente"/contention
(t1558), tier no restore (t1784) e troca de GGUF para Swift 1.5 (t1846) — cada rodada
mexeu em `handoff.py` inteiro (gate + transporte + quarentena no mesmo arquivo).
**Evidência:** commits `c69db331` (Swift 1.5), `66c73e01` (slot fixo), `a5ffbac8`
(handoff tier); `decisions/log.md` §t1520/t1522 (35B), §t1558 (quente), §t1784,
§t1846; `handoff.py` 1 143 linhas.
**Prática nova:** separar **planner** (gate/política) de **transport** (I/O) — fatia
F14 do DESENHO — e parametrizar os estágios de falha em 1 caso por estágio.

### 5. Decisão fail-closed sem válvula de saída
**Causa:** a decisão t1628 ("prioridade do cliente nunca autoriza descartar KV sujo")
não previa saída; após restart do `mi50-router` em janela, o fence ficou preso e o
cliente levou **503 em 0,3–0,5 s** por 5 minutos, até reiniciar o pool-proxy.
**Evidência:** `pool-proxy-fluxos.md` §"Saída do fence de KV sujo (t1856)";
`decisions/log.md` §"Incidente 15:36–15:41"; commit `67c9fc1b`.
**Prática nova:** toda decisão fail-closed precisa de (a) prova de saída (epoch da
engine), (b) teto de espera (`dirty_wait_s`), (c) métrica
(`pool_dirty_wait_total`, `pool_dirty_fence_release_total`) e (d) teste que reproduz o
incidente (`test_t1856_repro.py`).

### 6. Uma regra, dois donos (escolha de slot)
**Causa:** a heurística "qual slot tem o prefixo desta conversa" foi implementada na
faixa low e, meses depois, de novo no handoff quente; a correção t1843 corrigiu só a
segunda — o LRU voltou a alternar slots (`0,1,0,1,0`) e repetir ~10,7k tokens de
prefill por turno.
**Evidência:** `decisions/log.md` §t1843; `contention.py:91` vs `app.py:1000`.
**Prática nova:** `SlotSelectPolicy` único (F8) + teste de propriedade ("as duas
rotas concordam no slot para o mesmo `info`").

### 7. Deploy com verificação frágil
**Causa:** dois `apply` foram revertidos por health "errado" (startup lento; 503
legítimo com JSON vivo). Cada episódio custou uma janela.
**Evidência:** `decisions/log.md` §t1848, §t1856 (`HEALTH_OK_CODES="200 503"`).
**Prática nova:** health de deploy avalia **status + corpo** (`HEALTH_JSON_ALIVE`) e o
health do proxy distingue 503 "vivo sem backend" de 503 "erro" (P-14).

### 8. Esperas reais em teste
**Causa:** os testes usam `asyncio.sleep`, `load_delay` e timeouts reais porque o
código lê `time.monotonic()` direto; um teste custou 60 s por causa de um piso de
orçamento.
**Evidência:** TESTES §1/§1.1; `tests/test_modes.py:22`; `app.py` (12 `asyncio.sleep`
+ `time.monotonic`).
**Prática nova:** `Clock` injetado (DESENHO §4.3) + bancada (P-08); proibição de
`sleep` cru em `routing/`, `kv/dirty.py`, `modes/`, `testjobs/`.

### 9. Herança de default por omissão de variável
**Causa:** o 27B abortava no primeiro decode real porque `graph_cache2` **ausente**
herdava default ligado do código (`LLAMA_GRAPH_CACHE2`), e um redeploy que regerasse
o `.env` reintroduziria o defeito.
**Evidência:** `pool-proxy-fluxos.md` §"mi50-27b aborta no 1º decode real (t1786)".
**Prática nova (vale para o pool-proxy):** variável que muda comportamento tem default
explícito na config versionada (`config-handoff-router.yaml`), não só no dataclass —
e ganha kill switch quando é caminho quente.

### 10. Resíduo e acoplamento de bancada
**Causa:** `real/` (5 scripts), `patches/kv503.diff`, `deploy/prefill35_ctl.py` e o
`SlotEngine` dentro de um arquivo de teste indicam que bancada e produção ocuparam o
mesmo diretório.
**Evidência:** MAPA §6; árvore do pacote.
**Prática nova:** `bench/` como pacote de teste explícito (P-08), fonte canônica para
o `prefill35_ctl` (P-10) e artefato histórico em relatório, não no pacote (P-09).

## Regra de manutenção desta fila

- Item só entra em "em desenvolvimento" quando tiver fatia do DESENHO ou tarefa aberta.
- Item "qualificado" precisa de medição datada na evidência (não de impressão).
- Fechado o item, a linha vira "em produção (fechado em tNNNN)" com o commit.
- Revisão de impacto (regra do parque, 11/11): qualquer item que mude custo de um
  caminho comum (admissão, save/restore, fence, handoff) dispara auditoria barata de
  leitura dos candidatos reprovados antes de abrir alavanca nova.
