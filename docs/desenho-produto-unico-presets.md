# Desenho: UM produto com dois presets (o alias único do Inkling sem trocar de produto)

**t2841, item 4 — documento + estimativa. Nada disto está implementado nem aplicado.**
Base: t2839 §5 (protótipo do alias único por tamanho, atrás de flag) e Sugestão 1 da t2839.
Hoje existe o degrau de contexto: `inkling` (S-INK-35, 131 072/slot) e `inkling-long`
(S-INK-LONG, 2×262 144/slot com `--kvq`) são **dois produtos** e a admissão troca o produto
 quando `prompt + max_tokens > 131 072`. Este documento mede o que isso custa e o que muda se
 o preset virar atributo do **mesmo** produto.

## 1. O que o degrau já resolve e o que ele deixa em aberto (medido)

| situação | degrau (t2839, em produção) | um produto com dois presets |
|---|---|---|
| pedido > 131 072 tokens no alias padrão | resolvido na admissão para `inkling-long`, monta `S-INK-LONG` (inclusive a partir do `S-INK-35`) | igual |
| volta depois do turno longo | `back_prev: true` devolve ao `S-INK-35` (sem isso cada turno pequeno pagaria **duas** trocas) | igual, sem depender de onde veio |
| pedido **pequeno** com o `S-INK-LONG` montado | **`503 setup_unavailable`** até a volta por ociosidade (`idle_s`) | servido no próprio `S-INK-LONG` (o preset longo é um superconjunto do curto) |
| sessão atravessa a troca de preset | não (a engine não expõe `/slot-operations`: 501 nos dois payloads, t2839 §4) | não — mas, no dia em que expuser, o cofre funciona **sem mudar de produto** |
| `/stats`, métrica, journal | contador `pool_scheduler_preset_overflows_total{product,preset}` | idem, com `{product, preset}` em vez de produto sintético |
| alias do cliente | 1 (`inkling-2-mini`); `inkling-2-mini-long` fica como escape hatch | 1 e o escape hatch pode virar alias interno |

O 503 é o único item que **hoje** o cliente percebe: um worker que manda um turno de 8k
logo depois de um turno de 140k leva 503 (ou espera a volta por `idle_s`, 900 s no perfil).
É a diferença entre "o produto escolhe a placa/preset" e "o cliente precisa saber o nome".

## 2. O que muda no código (estimativa por ponto de contato)

O degrau já provou que **a decisão de preset cabe na admissão** (`preset_overflow_product()`
em `units.py`, chamada em `routing/admission._chat_scheduled` antes de setup/placa). Um
produto com dois presets é a mesma decisão com outro resultado: em vez de trocar de produto,
escolhe o **setup** do mesmo produto.

| peça | hoje (`preset_overflow`) | com `presets` | custo |
|---|---|---|---|
| `ProductCfg` | `preset_overflow: {above_tokens, product}` | `presets: [{ctx, setup}]` (ordem = crescente) | **S**: dataclass + validação (ctx crescente, setups existentes e que servem o produto, último preset == `ctx_min`/`ctx_presets`, nenhum setup em dois perfis) |
| admissão (`_chat_scheduled`) | resolve produto pelo tamanho | resolve **setup** pelo tamanho → `UnitRouter.preset_for(product, tokens)`; a demanda entra na fila com o `wait_s` do produto | **S**: troca de uma chamada; a fila/`hold` não muda |
| `serves_product` / `serves(setup, product)` | por placement do modo | idem (o preset é um atributo do modo, não do produto) | **0**: já é por modo |
| `switch_setup` | escolhe o par de setups pelo `on_demand` do produto | **não muda**: o alvo continua sendo um setup; a "escada" é só a lista de degraus que o perfil aceita como entrada | **S**: `extra_setups` passa a ser derivado dos `presets` (uma fonte só) |
| `OnDemandSetup` | `setup` + `extra_setups` + `back_prev` + `fallback_setup` | `serving()` = todos os setups dos `presets`; `back` = o preset de onde veio ou o `back_setup`; `fallback_setup` continua por produto | **M**: é o arquivo mais sensível (`_decide`, `accepts`, `members`, `note_switch`); ~200 linhas tocadas, 2–3 dias de CPU |
| recusa de pedido grande | `503 ctx_insufficient` se o produto não tem preset suficiente | idem, com o teto do maior preset | **0** |
| contrato de config (`test_t2318`, `test_t2487`, `test_t2839`, `test_t2840`, doc gerado, `predeploy_gate`) | 4 folhas aditivas | ~6 folhas novas + 4 removidas; os retratos do `test_contract_surface` são regravados | **M**: foi ~40 min na t2839 só de cascata |
| migração da config viva | `preset_overflow` + `extra_setups`/`back_prev` | reescrever o bloco `on_demand` do `inkling`/`inkling-long` em `presets` | **S** (config), mas exige uma janela de aceite |

Estimativa total: **M (2–3 dias de CPU, 0 h de GPU)** para implementar e fechar os
contratos, mais **1 janela curta** de aceite (a mesma do item 5 desta tarefa). Não é um
refactor da matriz de modos: `modes`/`placements` ficam intactos — o que muda é **quem
escolhe o setup** (a admissão passa a poder escolher por tamanho, dentro do mesmo produto).

## 3. Por que NÃO implementar agora (recomendação)

1. **Dois produtos funcionam e já estão em produção** (t2839 §5, 21 testes, gate verde,
   `back_prev` evitando a troca dupla). O ganho do produto único é *um* caso: pedido
   pequeno com o preset longo montado.
2. **A janela de ociosidade já cobre esse caso em 15 min** (`idle_s: 900`); o cliente que
   precisa de imediatismo usa o alias `inkling-2-mini-long` (escape hatch declarado).
3. **O ganho maior desta tarefa é outro**: 12,5 s (router imediato) + ~15 s (page cache) por
   troca, medidos e implementados aqui — o produto único não muda esses números.
4. O desenho só vira urgente quando a engine do Inkling expuser `/slot-operations` (Sugestão
   4 da t2839): aí o cofre precisa que o **mesmo produto** atravesse o preset, senão o blob
   salvo no `S-INK-35` não é restaurável no `S-INK-LONG`.

## 4. Sequência sugerida (quando entrar)

1. `products.<p>.presets: [{ctx, setup}]` + validação + `UnitRouter.preset_for()` (puro,
   testável sem scheduler) — espelhar `preset_overflow_product()`, que já nasceu puro.
2. Admissão: escolher o setup do preset em vez do produto sintético; manter o contador
   `preset_overflows` (mesmo nome, label `preset` = ctx).
3. `OnDemandSetup`: `serving()`/`_entry_setups()` derivados de `presets`; `back_prev`
   vira o default (a volta sempre ao preset de origem) e `extra_setups` desaparece.
4. `fallback_setup` (t2840) fica onde está: é escolha de **placa** quando o preset principal
   está cercado — ortogonal ao tamanho. A ordem de decisão é: tamanho → preset → placa
   (fallback) → troca.
5. Aceite: `POST /pool/setup` S-INK-35 ↔ S-INK-LONG com `last_switch.seconds`, um pedido
   pequeno **durante** o preset longo (o caso que hoje leva 503) e a volta pelo `idle_s`.

Rollback em qualquer passo: as folhas `presets` voltam a `preset_overflow` + `extra_setups`
(as quatro folhas da t2839 continuam válidas e são a config atual).
