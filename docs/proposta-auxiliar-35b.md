# Proposta (código entregue, config NÃO aplicada): canal "auxiliar" no 35B para chamadas curtas

**t2520, item 4; código implementado na t2523 (F-421).** Estado: **o código e o teste estão
na árvore; nenhuma config foi alterada e nenhum alias novo está no parque.** O que segue é o
desenho, o diff pronto para o dono aplicar, o número esperado e como medir a aceitação.

> Resumo do que a t2523 entregou (F-421): `units.products.<p>.fallback_products` (lista de
> produtos que podem servir uma chamada quando o produto pedido **não** está no setup ativo),
> consultado em `AdmissionMixin._chat_scheduled` **antes** do 503 `setup_unavailable`, um
> passo só (sem troca de setup, sem mexer em sessão/`np`/`ctx`), com
> `pool_scheduler_product_fallbacks_total{product,fallback}`, linha INFO no journal e
> validação na carga da config (produto inexistente/auto-referência reprovam). O alias em si
> continua sendo **dado** (`products.35b.models: [..., local/aux]`), como a t2098 já
> resolvia. Testes: `tests/test_t2523_alias_aux.py` (7 itens, um deles prova que a config
> **viva** não foi ativada).

## Problema medido (01/12, 05:03–05:35Z, control-host)

O pool estava em **S-MIX** (27B na 3090, `rtx3090-27b` `np=2`; 35B no par AMD,
`amd-block-35b` `np=3`) com 2 workers no 27B, 2 no 35B e a coordenação do Hermes fazendo
**chamadas de aprovação "smart"** (curtas, ~560–2 000 tokens) **no 27B**:

- 27B: `idle LRU eviction backend=rtx3090-27b` a cada 10–20 s, 14 `scheduler_migrated` e
  80 `scheduler_affinity` em 90 min, save de ~280 MB por troca (KV 34 816 B/token);
- 35B: 4–5 sessões trocando entre os 3 slots (despejo para o cofre a cada 10–40 s);
- `POST /v1/chat/completions` de 05:05:17 terminando **500 às 05:08:47** (3,5 min) — o
  caminho de contenção do 27B documentado em `tests/test_t2520_pool_contention.py`.

A chamada auxiliar não precisa do 27B: ela é curta, sem KV de valor (nenhuma continuação de
sessão), e é exatamente o tipo de carga que **compete por slot com os dois workers**.

## Proposta

Expor um **alias de auxiliar** que resolve para o produto `35b` e mandar as chamadas de
aprovação para ele. No S-MIX o 35B já está montado (par AMD, 3 slots), com 2 slots livres na
maior parte do tempo do incidente; no 27B os 2 slots ficam inteiros para os workers.

### Configuração (diff proposto — **não aplicado**)

```yaml
# topo da config (o alias precisa aparecer em GET /v1/models)
models:
- local/pool
- qwen3.8-27b
- qwen3.6-35b
- local/aux            # t2520: canal de chamadas curtas (aprovação smart)

settings:
  units:
    products:
      "35b":
        ctx_min: 262144
        prefer: [u-hip-35b]
        models: [qwen3.6-35b-mhip, local/aux]   # t2523/F-421: alias -> produto 35b
        # t2523/F-421: fora do S-MIX (S-AG/S-35N) o alias é servido no 27B em vez de 503.
        # Um passo só: não troca setup, não mexe em sessão — e o cliente não precisa repetir.
        fallback_products: ["27b"]
```

`UnitsRouter._build_model_products` (`pool_proxy/units.py`) resolve
`products.<p>.models` → produto (nada de código novo para isso) e o fallback é lido por
`UnitRouter.fallback_products`/`route_chain` na admissão. O cliente
(`estudio-voz`/Hermes) troca **só** o campo `model` das chamadas de aprovação para
`local/aux`. **Nada disto está aplicado na config viva** (`deploy/config-t2318-combined.yaml`
não tem `local/aux` nem `fallback_products`; o teste `test_a_config_viva_nao_foi_ativada`
cobra isso).

### Como ativar (decisão do dono, duas linhas e um deploy)

1. aplicar o diff acima na config viva (o alias no `models` do produto também costuma entrar
   na lista `models:` do topo, para aparecer em `GET /v1/models`);
2. trocar `model` das chamadas auxiliares no cliente;
3. medir com os itens abaixo na **mesma janela de 2 h** antes/depois.

Rollback: remover `local/aux` de `models`/`products.35b.models` (o fallback sem alias fica
inerte). Nada de binário nem de setup muda.

### Segundo passo (implementado na t2523, não era necessário para o ganho)

Um alias de **fallback** (`local/aux` → 35B; se o 35B não existir no setup ativo, servir no
27B) exigia código: a escolha de produto era única (`UnitsRouter.product_of`) e um produto
ausente respondia `503 setup_unavailable` (t2160). A t2523 implementou exatamente o desenho
mínimo proposto aqui — `products.<p>.fallback_products: [27b]` consultada no
`AdmissionMixin._chat_scheduled` **antes** do 503 —, com uma diferença de escopo: o fallback
vale **só** para o `503 setup_unavailable` (não para a janela `gpu-run`, que é outra máquina
de estados e continua respondendo o 503 com o ETA da janela; um produto da janela se
configura em `units.scheduler.gpu_window_products`).

## Ganho esperado (medido no que já existe)

| | Hoje (auxiliar no 27B) | Proposta (auxiliar no 35B) |
|---|---|---|
| Slots do 27B para os workers | 2 slots − N auxiliares | 2 slots, inteiros |
| Despejos por chamada auxiliar | 0–1 (park de ~280 MB quando ela é a 3ª) | 0 (2 slots livres no 35B) |
| Latência de admissão da auxiliar | fila do 27B; no incidente **3,5 min** | fila do 35B (~0,1 s de dispatch) |
| Custo de KV no 27B | ~34,8 kB/token × 600 = ~21 MB por chamada, competindo com 2 sessões longas | ~1 GiB de snapshot fica no cofre do 35B, que já é o dono do `virtual_slots` |
| Prefill/decode da auxiliar | 630 / 65 tok/s (27B na 3090) | 1 256 / 108 tok/s (35B M-HIP medido, t2118) → **2× mais rápido** |

Ordem de grandeza: o Hermes faz ~100 chamadas auxiliares em 2 h (`virtual_slots.min_park_tokens`
documenta o mesmo número). Cada uma que hoje cai no LRU do 27B custa 1 park de ~280 MB
(~0,7 s de save + ~0,8 s de restore, medidos para o 27B na 3090) e **desloca um worker**.
Transferir as 100 tira ~100 eventos de contenção do 27B por janela de 2 h — o mesmo efeito
que o item 2a desta tarefa (vítima mais barata) tem dentro do 27B, sem precisar de slot.

## Como medir a aceitação (quando/se for aplicado)

1. `pool_scheduler_virtual_evictions_total{backend="rtx3090-27b",result!="discarded"}` e
   `/stats.scheduler.virtual_slots.stats.parks` **antes/depois** na mesma janela de 2 h:
   esperado cair para perto de 0 com 2 sessões de worker residentes.
2. `pool_route_decisions_total` por backend: `rtx3090-27b` deixa de receber as auxiliares;
   `amd-block-35b` ganha a fatia (é o rótulo que o painel já agrega).
3. `pool_scheduler_product_fallbacks_total{product="35b",fallback="27b"}`: com a config
   aplicada, deve ficar **0 no example-setup-a** (35B montado) e contar 1 por chamada auxiliar nos
   setups onde o 35B não está (o 503 que o cliente antes via). É o número que diz se o
   fallback foi exercitado por indisponibilidade real e não por config errada.
4. Latência p95 das auxiliares (`pool_request_duration_seconds{route="/v1/chat/completions"}`)
   e taxa de requisições (`pool_http_requests_total{route="/v1/chat/completions"}`)
   e `X-Pool-Backend` da resposta: 35B na maioria, sem 503.
5. `/stats.scheduler.vault.saves` do 35B não deve crescer na mesma proporção: as auxiliares
   são one-shots (`min_park_tokens`) e o 35B tem slot livre.

## Riscos e mitigação

- **35B fora do setup** (S-AG/S-35N): sem `fallback_products`, `local/aux` responde 503
  `setup_unavailable` com `Retry-After`; com o diff aplicado, a chamada é servida no 27B (um
  passo, sem troca de setup) e o evento aparece em
  `pool_scheduler_product_fallbacks_total`. Não propor troca automática de setup por uma
  chamada auxiliar: uma troca custa 74–118 s medidos (t2514) e é a decisão do dono, não do
  cliente.
- **Privacidade**: a auxiliar carrega texto de aprovação (não o contexto do worker). Se um
  cliente mandar conteúdo sensível, `x-no-kv-persist` continua valendo por requisição
  (`mark_session_private`), e o 35B usa o mesmo caminho de cofre.
- **Concorrência no 35B**: 3 slots; 2 workers do 35B no incidente → 1 slot para auxiliares
  já melhora o 27B. Se o 35B saturar, o pool responde 503 `queue_timeout` (nunca 500, t2520)
  e o cliente repete.

## O que NÃO está nesta entrega

Nada de `np`/`ctx` (trava do parque), nada de deploy, nada de alias **aplicado** na config
viva. O código do fallback está pronto e testado; a ativação é uma edição de config (diff
acima) e uma medição — decisão do dono, não de um worker.
