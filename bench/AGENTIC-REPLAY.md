# Replay agêntico offline (F-998/F-1000)

Bancada CPU, sem GPU, sem SSH e sem produção. Partes:

- `agentic_export.py` — projeta o `request-log.jsonl` já coletado do control-host em
  duas janelas redigidas (`primary`, `validation`). Não grava prompt, token
  bruto, chave ou hash de conteúdo. `sid` vira HMAC truncado com seed local.
  F-1000: os campos do F-999 (`request_id`, `attempt`, epoch/slot, reserva,
  `failed_reason`, `prefix_share_tokens`, `cache_reuse_tokens`) passam a ser
  lidos da fonte e publicados com cobertura real; ausência é `None` explícito,
  `0` medido conta como cobertura. Traço antigo sem esses campos continua com
  cobertura 0 e sentinel — `reason`/`refusal`/`slot` antigos não são promovidos.
- `agentic_replay.py` — eventos com `VirtualClock(auto_advance=False)`,
  chegadas fixas ou agentes fechados (próximo turno só após o fim do anterior +
  pausa medida). RR e F-937/F-943 usam o mesmo `GlobalScheduler` e as mesmas
  chaves da config viva; a admissão é fixa no instante da chegada para não
  deadlockar o relógio manual.
- `agentic_scorecard.py` — placares por janela com A/A. F-1000: publica por
  braço a baseline registrada `%turnos_frios` e
  `tokens_reutilizados/tokens_entrada`; `--manifest` anexa a cobertura real do
  export. É descrição do replay offline, sem meta de desempenho, janela ou
  evidência de paridade; denominador ausente gera `None` explícito.
- F-1018: o scorecard publica `epoch_observado.trocas_de_epoch_observadas` (o
  mesmo número aparece em `baseline_registrada` e no `baseline` de cada braço).
  A contagem é determinística, feita das próprias linhas do traço: pares
  consecutivos de turnos **com epoch observado**, por sessão, na ordem de
  `turn_order` (desempate `arrival_s`, ordem do arquivo). `board_epoch` e/ou
  `slot_epoch` reais formam a chave opaca; `slot` sozinho troca o dono da célula,
  não conta troca. Turno sem epoch é ignorado — não cria troca artificial e não
  interrompe a comparação com o último epoch observado da sessão, a mesma regra
  de `observed_epoch` que dispara `epoch_restart` no replay. Sessão com um único
  turno observado contribui 0; se nenhum turno do traço tem epoch, o total é
  `None` (não medido), nunca zero inventado. Na cópia local do traço de
  validação P1 (101 eventos/32 sessões) a contagem é 7, igual aos
  `restart_sources.trace` do A/A — continua sendo hipótese/replay, não medição
  de engine nem `EVIDENCE tipo=real`.
- Braços `prefix`/`share_off` (F-1004): **hipótese, não medição**. O braço
  `prefix` simula um bloco compartilhado por sessão (célula por `(backend,
  epoch)`, dono = último slot que escreveu; hit cross-slot só com dono == dono do
  turno e piso só nesse caso). O braço `share_off` é o gêmeo `aa` sem
  compartilhamento; os dois são gêmeos do `aa` na config do scheduler. Restart
  troca o epoch e invalida as células — nada de hit sobrevivendo a restart/handoff.
  A engine com `--prefix-share` só existe na linhagem nomeada
  `exp/f854-p906k-vstride` (produção `/opt/fork-unif-g6-t2781-f854`); o replay não
  afirma comportamento do fork. Cobertura 0 dos campos F-999 nos traços antigos
  (`work/f1000/traces/`) é declarada, não imputada. Critérios pré-registrados para
  a futura janela pareada: `work/f1004/criterios-pre-registrados.md` (documento
  para o dono; sem promessa de número, sem autorização de janela).

Limites: custo é calibrado pela mediana do próprio traço; o prefixo sintético
usa `cache_n` observado como piso e intervalo do probe quando medido; nenhum
número aqui é medição de GPU nem promessa de ganho. Um hit nunca é imputado a
outra engine: o LCP é por `(backend, slot)`.

Comandos (de `containers/pool-proxy`, Python do `.venv`):

```
python -m bench.agentic_export --source <request-log.jsonl> \
  --primary '2026-12-09T16:00:00+00:00/2026-12-09T17:00:00+00:00' \
  --validation '2026-12-07T12:00:00+00:00/2026-12-07T13:00:00+00:00' \
  --out <dir>/traces --seed 998

python -m bench.agentic_scorecard --trace <dir>/traces/primary.jsonl \
  --out <dir>/scorecards/primary-taskmoe.json --group task/moe --sessions 12 \
  --manifest <dir>/traces/primary.manifest.json

python -m pytest -q tests/bench/test_agentic_replay_f998.py \
  tests/bench/test_f1000_agentic_coverage.py
```

## Capacidade KV admitível por simulação (F-1003)

`bench/capacity_sim.py` liga o replay (np=4, ctx do setup preservado) à conta de VRAM
`parkpipe/capacity.py` (`max_streams`/`plan_cell`/`refuse_unless_fits`) e publica capacidade
admitível **rotulada como simulação** (`llama-coordinator/capacity-sim/1`,
`kind: simulacao`, `evidence_parity: false`, `zero_oom_claim: null`). `ctx_slot` no spec é o
ctx **por slot** (padrão `replay.RESERVE_TOKENS` = 262144); o teto do setup vem de fora do
spec (`setup_ctx_per_slot`, mesmo padrão) e o artefato publica `ctx_declared = ctx_slot × np`.
Ctx reduzido abaixo do teto é recusado (`CtxReductionError`) ou marcado
(`ctx_reducao_marcada`) com `allow_ctx_reduction: true` explícito — nunca é alavanca de
encaixe. O miss frio sob np=4 conta OOM **simulado** quando `refuse_unless_fits` recusa — zero
OOM segue critério proposto, não resultado.

```
python -m bench.capacity_sim --spec <spec.json> --out <capacity.json> [--cold]
python -m pytest -q tests/bench/test_f1003_capacity_sim.py
```

Use `python -m`; o arquivo `bench/capacity_sim.py` não é entrypoint direto.

`run_arm(..., np=4)` declara slots por placa no replay (ctx por placa = np × ctx_slot);
nenhum número do simulador vale como evidência de paridade nem como medição de VRAM
(sem preflight `mem_info_vram_used`).
