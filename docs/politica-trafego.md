# Política por TRÁFEGO: o perfil segue quem está usando o parque

**t2941 — decisão do dono de 09/12. Item 1 é ESTE documento; o item 2 (implementação atrás de
flag, `units.scheduler.policy: traffic`) está em `pool_proxy/traffic.py`. A etapa 1 do plano
(§8) está **ativada na config do deploy** desde a t2946/F-807 (`policy: traffic` +
`traffic.mode: shadow`, sem autoridade nenhuma sobre o parque); `mode: active` **não** foi
ligado em lugar nenhum, e o que falta é o deploy no control-host e a janela de observação.**

Base: `containers/pool-proxy/deploy/config-t2318-combined.yaml` (config viva, lida em 09/12),
`docs/adr/0003-demand-driven-mode-switching.md`, `docs/adr/0007-load-driven-setup-switching.md`,
`.wt/results/t2932.md` §7 (o pool não sustenta S-Q4 sob demanda concorrente) e
`.wt/results/t2934.md` (handoff de 200 057 tokens nas duas direções, ctx 262 144 na 3090).

---

## 0. A visão do dono, em uma tabela

O que existe hoje são **dois gatilhos parciais** e nenhum conceito de "para onde o parque deve
ir":

| gatilho | pergunta que responde | o que ele NÃO vê |
|---|---|---|
| `units.on_demand` (ADR 3) | "chegou pedido de um produto que o setup ativo não tem?" | que o produto **presente** está saturado, e que o outro produto do parque está ocioso |
| `units.load_switch` (ADR 7) | "o produto presente está sobrecarregado **e** o outro está ocioso?" | tráfego **exclusivo** de um produto (nada a despejar para ganhar capacidade), e a mistura de três ou mais produtos |
| `units.default_mode` | "qual setup o parque monta no boot e ao qual volta por ociosidade?" | que **não existe setup de repouso como conceito de produto** |

A política por tráfego fecha a lacuna que os dois deixam: ela olha **a mistura de demanda dos
produtos** e escolhe o **perfil** que serve essa mistura com a maior capacidade possível — sem
setup "padrão" nenhum no meio do caminho.

| demanda | onde o parque deve estar | por que |
|---|---|---|
| só `qwen4` | `S-Q4` (curto na 3090 + longo no par) | é o **máximo** que o parque tem para o Qwen4: 131 072/slot na ponta de prefill e 262 144/slot no par, com o mesmo GGUF/contrato de estado |
| só `35b` | `S-MIX` **e** o 35B na 3090 quando o tráfego justifica duas réplicas | o par sozinho já é o `S-MIX`; a segunda réplica (`S-35N`) é o degrau de capacidade — **hoje não existe setup com as duas**, ver §2.3 |
| só `27b` | `S-AG` (27B na 3090 + 27B na RX solo) | duas réplicas do mesmo 27B, migração v4 provada nas duas direções (t2152) |
| só `inkling` | `S-INK-AMD` (RX 4×65 536 + backend-e 3×32 768), `S-INK-3` se o custo da 3090 se pagar | é o único arranjo com **muitos slots** e migração entre placas no mesmo produto |
| `27b` + `35b` | `S-MIX` | o preset compartilhado que mantém os dois produtos vivos |
| `inkling` + `35b` | `S-INK-35` | menos caro que `S-MIX`→`S-INK`→volta: o par AMD fica **intacto** (`kept_backends`: não drena, não para, não restaura) |
| `qwen4` + `35b` | **não existe perfil** — é a colisão de placa do §2.3 | a `backend-ci` e a `backend-ch` declaram `Conflicts=` na mesma GPU |
| tráfego zero | o perfil de repouso declarado (`rest_setup`) | é o **único** papel que sobra para o que hoje se chama `default_mode` |

---

## 1. Sinal de demanda por produto

### 1.1 O que se mede

Uma **janela deslizante por produto** (`window_s`, amostra a cada `sample_s`), com três
contadores monotônicos e um de sessões. Nada de média de CPU, nada de "taxa instantânea": o
sinal é o mesmo vocabulário que o `loadswitch` já usa (`_measure`), com dois contadores a mais.

| sinal | de onde vem (código vivo) | para que serve |
|---|---|---|
| **requisições** | `queued_at` dos pedidos admitidos/na fila por produto + `note_use` do despacho (`scheduler/queue.py`) | mede **chegada** de trabalho — é o sinal primário |
| **tokens** | `prompt_tokens + max_tokens` do pedido admitido (`QueuedRequest`) | separa um cliente de chat (2k) de um lote de 200k; é o que decide se a ponta longa importa |
| **sessões ativas** | `vault.records[*].last_active_at` (presença; não é contador de chegada) | é o sinal de **presença**: uma sessão viva é o que um perfil precisa preservar (§5) |
| **recusas** | `503 setup_unavailable` (`note_demand`), que já existe no `loadswitch` e no `on_demand` | é a demanda que a política **não conseguiu servir** — a mais forte de todas |

### 1.2 Como se resume a um escalar

Para cada produto `p` na janela:

```
share(p) = media_movel( req_p / max(1, Σ_q req_q ) )     # fração de requisições
tokens_share(p) = media_movel( tok_p / max(1, Σ_q tok_q ) )
unserved(p)  = nº de 503 setup_unavailable na janela
```

`req` é um contador por amostra (não acumulado), então `share` é média de frações — comparável
entre janelas de tamanhos diferentes e imune a picos de um único ciclo. `unserved(p) > 0` entra
como demanda **mesmo com `req_p = 0`**: um cliente que levou 503 está pedindo o produto, e é
exatamente o caso do §7 da t2932 (o pool saiu de `S-Q4` em 44 s e 4,5 s por demanda de 35B).

**Produto "ativo"** = `share(p) >= share_min` **e** `req_p >= solo_min_requests` na janela, ou
`unserved(p) >= 1`. `share_min` é o parâmetro que separa "só Qwen4" de "Qwen4 e um resto de 27B":
com `0,9` um único pedido de 27B em 50 não muda o perfil; com `0,75` muda. O default do bloco é
`0,9` e o valor é calibrável no shadow (§8).

### 1.3 O que o sinal NÃO é

- **Não é uso de GPU.** VRAM e temperatura são saúde (`boards.py`), não demanda. Um parque
  ocioso com a GPU quente não "quer" trocar de perfil.
- **Não é fila isolada.** `queue_depth` sozinho já foi rejeitado no ADR 7 (uma tempestade de
  retry trocaria o parque); aqui ele só entra como **desempate** quando dois produtos disputam o
  mesmo perfil.
- **Não é o último pedido.** A janela é o que impede o perfil de seguir um turno isolado — a
  lição do incidente de 29/11 (4 trocas em 9 min) está escrita em `ondemand.py` e vale igual aqui.

---

## 2. Inventário: todo setup atual, classificado

Lido de `deploy/config-t2318-combined.yaml` (`settings.units.modes`), capacidade = `np × ctx`
por backend (`settings.backends[].np`, `ctx_max`).

### 2.1 Solo-máximo por produto

"Sem compartilhar com ninguém, o máximo do parque para este produto."

| produto | perfil solo-máximo | placements (placa, np × ctx/slot = total) | capacidade | estado |
|---|---|---|---|---|
| `qwen4` | **`S-Q4`** | `backend-cd` 1×131 072 · `backend-d` 2×262 144 | 131 072 + 524 288 | **já é** solo-máximo: as duas pontas servem o mesmo GGUF e o mesmo contrato v4, com migração quente |
| `27b` | **`S-AG`** | `backend-au` 2×131 072 · `rx-27b` 2×131 072 | 262 144 + 262 144 | pronto (migração v4 provada, t2152) |
| `35b` | **`S-MIX`** (par) → degrau `S-35N` (3090) | `backend-b` 3×262 144 · `backend-bx` 2×262 144 | 786 432 **ou** 524 288 | **não existe** setup com as duas réplicas — §2.3 |
| `inkling` | **`S-INK-AMD`** | `rx-inkling` 4×65 536 · `backend-t` 3×32 768 | 262 144 + 98 304 | pronto e ativo por `on_demand`; `S-INK-3` acrescenta a 3090 (2×131 072) e é preset de **medição** |
| `inkling-long` | **`S-INK-LONG`** | `backend-cb` 2×262 144 (`--kvq`) | 524 288 | pronto; é o caso de ctx longo com menos VRAM que o §6.3 usa |
| `flashnext` | **`S-FN`** | `rx-flashnext` 2×49 152 | 98 304 | produto sob demanda, uma placa só — não há segundo perfil |

### 2.2 Compartilhados (mais de um produto no mesmo setup)

| setup | produtos | o que ele custa |
|---|---|---|
| `S-MIX` | `27b` + `35b` | é o repouso de hoje (`default_mode`); não perde nenhum dos dois |
| `S-AG` | `27b` + `27b` | um produto, duas réplicas — na prática solo-máximo do 27B |
| `S-INK` | `inkling` + `27b` | o 35B sai; `rx-27b` conflita com `backend-ch` |
| `S-INK-35` | `inkling` + `35b` | o 27B sai; o par AMD fica **intacto** (troca barata: nenhum engine do par para) |
| `S-INK-LONG` | `inkling-long` + `35b` | idem, com o perfil longo do Inkling (2×262 144, `--kvq`) |
| `S-INK-AMD` | `inkling` (2 réplicas) + `27b` | o 35B sai (a backend-e é o par dele) |
| `S-INK-backend-o` | `inkling` + `27b` | auxiliar barato: RX livre para voz/imagem |
| `S-INK-3` | `inkling` (3 réplicas) | preset de medição, com o 35B fora |
| `S-FN` | `27b` + `flashnext` | backend-e ociosa (`Conflicts=` na RX) |
| `S-35N` | `35b` + `27b` | 35B na 3090 (sem offload) + 27B na RX solo |
| `S-Q4` | `qwen4` (curto + longo) | 27B e 35B saem: as duas pontas são do Qwen4 |

### 2.3 As três lacunas que a matriz expõe (e que a política NÃO resolve sozinha)

1. **`35b` solo-máximo com duas réplicas não existe.** `S-MIX` (par) e `S-35N` (3090) são
   alternativas, não soma. Um `S-35X` (35B no par **+** 35B na 3090) é declarável — os dois
   backends já existem com o mesmo IQ3_S e o mesmo `handoff_model_path` — mas nunca foi medido
   (VRAM, aceitação de MTP e prefill com duas réplicas vivas). A política só pode escolher um
   setup que exista: **enquanto ele não for declarado e medido, "só 35B" escolhe `S-MIX` e o
   degrau para `S-35N` fica fora do escopo.**
2. **`qwen4` + `35b` não cabem juntos.** `backend-ci` e `backend-ch` declaram `Conflicts=` sobre a
   mesma GPU. Não é escolha de política: é topologia. A política trata como **conflito
   declarado** — o produto que perde recebe `503 + Retry-After`, e o §5 diz como não perder a
   sessão dele.
3. **`inkling` + `qwen4`, `flashnext` + qualquer coisa** também não coexistem (3090 única para
   Inkling a 21,4 GB; backend-e é par do 35B). O conjunto de perfis possíveis é **finito e pequeno**:
   a matriz demanda → perfil do §3 é uma tabela de 12 linhas, não um espaço de busca.

---

## 3. Matriz demanda → perfil

A política recebe o vetor de demanda ativa (§1) e escolhe um **perfil declarado**. Sem perfil que
sirva a mistura, ela **não troca** — declara `blocked_by` e o operador vê o motivo no `/stats`.

| demanda ativa | perfil alvo | motivo publicado | o que sai do parque |
|---|---|---|---|
| `{qwen4}` | `S-Q4` | `solo:qwen4` | 27B, 35B |
| `{35b}` | `S-MIX` | `solo:35b` | nada (já é o par) |
| `{27b}` | `S-AG` | `solo:27b` | 35B |
| `{inkling}` | `S-INK-AMD` | `solo:inkling` | 35B |
| `{inkling-long}` | `S-INK-LONG` | `solo:inkling-long` | 27B |
| `{flashnext}` | `S-FN` | `solo:flashnext` | nada (27B fica) |
| `{27b, 35b}` | `S-MIX` | `shared:mix` | nada |
| `{inkling, 35b}` | `S-INK-35` | `shared:ink35` | 27B |
| `{inkling-long, 35b}` | `S-INK-LONG` | `shared:inklong` | 27B |
| `{27b, flashnext}` | `S-FN` | `shared:fn` | nada |
| `{qwen4, 35b}` | **nenhum** | `conflict:qwen4+35b` | — (topologia, §2.3) |
| `{}` (zero) | `rest_setup` | `rest` | o que estiver montado |

### 3.1 Regra de escolha (pura, testável sem scheduler)

```
1. ativos = produtos com share >= active_min_share (ou unserved >= unserved_min)
2. se |ativos| == 0:
       se now - ultimo_trafego >= idle_s e rest_setup:  alvo = rest_setup, motivo = rest
       senão:                                           nenhum alvo
3. se |ativos| >= 2 e UM deles tem share >= share_min:
       ativos = {esse produto}            # dominante: o resto é ruído (§1.2)
4. se |ativos| == 1:  alvo = perfil_solo(produto)
                      (sem perfil solo declarado: o compartilhado que o contém)
5. se |ativos| >= 2:  alvo = perfil cujo conjunto de produtos CONTÉM ativos
                      e cujo número de produtos que ele NÃO serve é o menor
                      (empate: maior `priority`; depois ordem de declaração)
6. se nenhum perfil contém todos os ativos:  nenhum alvo, motivo = conflict:<p1+p2>
```

A ordem de desempate é **custo**, não preferência estética: entre dois perfis que servem a mesma
mistura, ganha o que **para menos engines** (`kept_backends` do `switch_setup`), porque o custo
medido é quase todo parada/partida (§4). `S-INK-35` existe exatamente por isso: ele serve
`inkling` + `35b` parando **um** engine (o 27B), enquanto `S-MIX → S-INK → volta` pararia o par
inteiro.

### 3.2 O que a política NÃO faz

- **Não declara setup.** Perfil é referência a `settings.units.modes`: setup inexistente é erro
  de config (`units.traffic.profiles[].setup` desconhecido), nunca um alvo inventado.
- **Não escolhe modo de router** (`modes.py`, `S-…`×`M-…`): a política de bloco (`unit_router`)
  continua dona disso; em `mode: active` (`policy: traffic` como dono único) o `unit_router` fica
  silenciado, e em `mode: shadow` (t2942) ele continua decidindo, como antes.
- **Não desfaz pin.** `POST /pool/setup` marca `pinned`; com pin manual a política só mede e
  registra (`blocked_by: pinned`) — igual ao `load_switch`.

---

## 4. Histerese e custo de troca (números medidos)

O custo não é estimativa: é o que o parque já pagou em janelas medidas.

| troca | custo medido | fonte |
|---|---|---|
| `S-MIX → S-Q4` (só a 3090 muda; par já tinha o Qwen4) | **17,2 s** | t2932 §7 |
| `S-MIX → S-Q4` com as **duas** pernas subindo | **92,5 s** | t2932 §7 |
| `S-Q4 → S-35N` pelo failover de janela | **44 s** e **4,5 s** (a placa já livre) | t2932 §7 |
| `S-MIX → S-INK-AMD` (dois engines HIP) | ~**40 s** de ciclo; **gate térmico da RX até 5m50s** é o pior caso | comentário do `S-INK-AMD` na config viva |
| boot da célula de 262 144 na 3090 | **17 s** (19 521 MiB) | t2934 §1 |
| save/restore do KV de 200 057 tokens | **2 333 ms** / **2 218 ms** (2,96 GB) | t2934 §2 |

Duas consequências de desenho:

1. **O custo é da PLACA que muda, não do setup.** `kept_backends` já não para o que os dois
   setups compartilham; é por isso que `S-INK-35` (par intacto) é o alvo de `{inkling, 35b}` e
   que a ordem de desempate do §3.1 é "menos engines tocados".
2. **O gate térmico é o pior caso e não é previsível.** A RX pode levar **5m50s** para liberar
   uma troca por temperatura. Uma política que decide a cada ciclo com `cooldown_s` curto oscila
   durante exatamente o período em que a placa está travada. Por isso:

| trava | default | por que esse número |
|---|---|---|
| `sample_s` | 5 s | o ciclo do scheduler é 0,25 s; amostrar a cada ciclo enche a janela de pontos correlacionados (mesma escolha do `loadswitch`) |
| `active_min_share` | 0,1 | piso de «tráfego de verdade»: 1 pedido em 10 já é demanda |
| `share_min` | 0,9 | acima disso um produto **domina** e o resto é ruído (§1.2) |
| `window_s` | 300 s | 5 min = a menor janela em que um turno de 200k (85 s de prefill na 3090) cabe inteiro |
| `min_samples` | 12 | janela recém-aberta não decide |
| `settle_s` | 120 s | a mistura tem de valer sem interrupção por 2 min antes de pedir a troca |
| `cooldown_s` | 900 s | **3× o pior ciclo medido sem gate térmico** (92,5 s × 3 ≈ 278 s; 900 s cobre uma troca com gate térmico parcial) e ~1,5× o pior caso com gate (350 s) |
| `min_dwell_s` | 300 s | o parque não desmonta um perfil antes de 5 min: cobre o prefill de 250k na ponta curta |
| `flap_max_swaps` / `flap_window_s` | 4 / 3600 s | **a mesma guarda do incidente de 29/11** (4 trocas em 9 min); acima disso a política declara flapping e só aceita `rest_setup` até `flap_cooldown_s` |
| `max_hold_s` | 1800 s | teto: um perfil solo não pode deixar outro produto fora do parque indefinidamente |

O cooldown é cobrado **do fim** da troca anterior (o parque paga dreno + save + stop + load +
restore antes de ficar disponível) e vale nas duas direções — a mesma construção do
`loadswitch._last_switch_at`.

---

## 5. Prioridade para sessões vivas

O dono foi explícito: *"indisponibilidade pontual de um modelo numa tarefa é aceitável; troca
cara repetida não"* — mas **perder uma sessão viva não é aceitável em nenhum caso gratuito**. A
política ordena o que ela pode cortar:

| nível | quem é | regra da política |
|---|---|---|
| 0 | **turno em voo** (`inflight > 0` na placa que sairia) | **nunca** cortado: a troca espera o dreno (`units.drain_timeout_s`, 180 s) e, se o dreno não esvaziar, a troca é **recusada** (`drain_timeout`) — comportamento atual do `switch_setup`, que a política não contorna |
| 1 | **sessão com produto presente no alvo** | preservada pelo `switch_setup` sem trabalho da política: placement em comum → nada acontece; backend diferente com o mesmo contrato → migração v4 quente |
| 2 | **sessão de produto que o alvo NÃO tem, ativa há menos de `live_grace_s`** (default 600 s) | **bloqueia** a troca (`blocked_by: live_session:<produto>`). É a tradução da regra do ADR 7 ("dropping a live session is how a policy wins an argument with the owner") para o eixo de tráfego |
| 3 | sessão de produto que o alvo perde, ociosa além de `live_grace_s` | vai para o **cofre** no dreno (`park_v4`) e volta no `restore` da troca que remontar o produto — custo: `cold_fallback` no próximo turno se o tamanho não couber (§6.2) |
| 4 | nada vivo | troca livre |

`live_grace_s` é o parâmetro que o operador gira: 600 s é o default porque cobre uma pausa de
leitura humana entre dois turnos de chat sem congelar a política por sessões abandonadas (o cofre
já expira em `vault.ttl_s` = 6 h).

### 5.1 O handoff é o que permite trocar SEM esperar a sessão morrer

O `handoff v4` (`handoff.py`, `scheduler/migration.py`) move **estado**, não requisição: a sessão
de 200 057 tokens da t2934 atravessou 3090 → par e par → 3090 com estado exato (restore 2,2 s) e
o turno seguinte pagou `prompt_n` de reuso. É esse mecanismo que faz "prioridade para sessão
viva" ser compatível com "o perfil segue o tráfego": a sessão não precisa sobreviver à troca *no
lugar*, precisa sobreviver **em algum lugar**.

---

## 6. O que acontece com cada sessão durante a troca

### 6.1 Sessão que o perfil alvo serve na MESMA placa

Placement em comum (`kept_backends`): o engine não para, o KV não sai da VRAM, a sessão não
percebe. É o caso de `S-MIX ↔ S-INK-35` para o 35B do par (backend, units, modelo e ctx
idênticos) e de `S-Q4 ↔ S-35N` para o 27B/35B da 3090 quando o produto coincide.

### 6.2 Sessão que o alvo serve em OUTRA placa

1. `check_v4_compatibility` compara contrato (`family`, `kv_layout`, `state_version`) e **o ctx
   do slot de destino**. Compatível → `parked_v4`/`warm_v4` (migração quente, token-idêntica nas
   combinações provadas).
2. **Sessão maior que o slot de destino** (o caso que a t2934 §3 deixou declarado: 262 144 na
   3090 não cabe em slot de 131 072; 200 057 cabe em 262 144 e não em 131 072): o destino é
   recusado com `ctx_insufficient` — **nunca em silêncio**. A sessão fica no cofre (`host
   resident`) e o próximo turno paga **prefill frio**: 85 s para 200k na 3090, 256 s no par
   (t2934 §2.5). A política trata isso como **custo**, não como perda: se o produto tem
   `ctx_presets` que caibam (`products.qwen4.ctx_presets: [262144, 131072]`), o alvo é escolhido
   pelo preset que **não degrada** a sessão viva mais longa da janela.
3. Se **nenhum** slot do alvo comporta a sessão viva e ela é nível 2 do §5, a troca é recusada
   com `session_too_big:<ctx>` — a política prefere não trocar a trocar e destruir 200k de
   contexto.

### 6.3 Sessão de produto que o alvo NÃO tem

- O `switch_setup` a estaciona no cofre (`_parked_by_switch`) antes de parar o engine.
- Enquanto o perfil estiver montado, o pedido dela leva `503 + Retry-After`
  (`X-Pool-Reason: setup_unavailable`) e **cada recusa conta como demanda** (§1.1) — é o sinal
  que traz o parque de volta pelo `max_hold_s`/`rest_` ou por `unserved`.
- Na remontagem do produto, o `restore` a readmite **sem esperar o próximo turno** (o
  `_parked_by_switch` é reavaliado no fim da troca, `setup.py` passo 4).

### 6.4 KV longo com menos VRAM (`kvq`)

O perfil `S-INK-LONG` (2×262 144/slot com `--kvq`, 21 609 MiB de pico) é o que permite a política
mandar um tráfego de ctx longo para um perfil **solo** sem pagar 2×262 144 de KV convencional. A
política não escolhe `kvq`: ela escolhe o **perfil** (`inkling-long`), e o `kvq` é atributo do
setup. O que a política garante é que a sessão longa não seja movida para um slot menor (§6.2).

---

## 7. Sem `default_mode` como conceito de produto

Hoje `units.default_mode` responde três perguntas ao mesmo tempo:

| pergunta | quem responde hoje | quem responde com `policy: traffic` |
|---|---|---|
| em que setup o parque sobe no boot | `default_mode` | **`default_mode`** (é um fato do boot, não uma política) |
| para onde voltar quando não há tráfego | `default_mode` + `idle_return`/`idle_s` | **`traffic.rest_setup`** — o único "repouso" declarado |
| para onde voltar depois de uma troca por demanda | `back_setup` de cada perfil | a **matriz** (§3): o repouso é uma linha da tabela, não um default |

Regras do bloco:

- `rest_setup` é **opcional**. Vazio = "sem tráfego, fica onde está" — um parque que ninguém usa
  não gasta duas trocas para voltar e depois sair de novo.
- `default_mode` continua obrigatório para o boot e como baseline do `POST /pool/setup`
  (`declared`), mas **nenhuma política com `policy: traffic` volta para ele por default**: a volta
  é `rest` (tráfego zero) ou a linha da matriz.
- Zero tráfego **não troca imediatamente**: `idle_s` (default 900 s, o mesmo número que o perfil
  de ociosidade do Inkling já usa) e o cooldown do §4 valem também para o repouso.

---

## 8. Ativação em etapas (etapa 1 ativada no arquivo do deploy pela t2946; deploy pendente)

### Etapa 0 — hoje (produção no control-host)

`units.scheduler.policy: mode` (default) **no control-host**: a config do CT só muda no deploy, então
até ele o parque roda como sempre. A partir da t2946 o **arquivo do deploy**
(`deploy/config-t2318-combined.yaml`) já declara `policy: traffic` + `traffic.mode: shadow` — a
sombra **não tem autoridade nenhuma** e desde a t2942 **convive** com os dois donos ligados
(antes a validação exigia `policy: traffic` como dono único, então ligar a sombra obrigava a
produção a desligar as trocas automáticas do `on_demand` que servem `flashnext`/`inkling` só
para observar).

### Etapa 1 — shadow (`policy: traffic` + `traffic.mode: shadow`, ao lado do dono atual)

A política decide, publica e **não executa**; `on_demand`/`load_switch` continuam donos e
seguem trocando o parque normalmente. O que se mede é a opinião dela **contra a troca que o
dono fez de fato**:

- `/stats.scheduler.traffic`: `owner` (quem manda agora: `on_demand`, `load_switch`,
  `traffic`), `demand{produto: {requests, tokens, share, unserved}}`, `active`, `target`,
  `reason`, `blocked_by`, `blocked_by_counts`, `cooldown_left_s`, `flaps`, `ticks`,
  `shadow_decisions` (decisões **por borda**, não por ciclo de 0,25 s) e
  `agreement{agree, disagree, no_decision, agree_ratio, by_origin, last}`.
- métricas: `pool_traffic_share{product}`, `pool_traffic_requests{product}`,
  `pool_traffic_unserved{product}`, `pool_traffic_profile{setup}` (1 no setup atual),
  `pool_traffic_target{setup}`, `pool_traffic_blocked{reason}`, `pool_traffic_shadow`,
  `pool_traffic_decisions_total{from,target,reason,result}` com `result="shadow"` e
  `pool_traffic_shadow_agreement_total{origin,result}` — a lista completa está em
  `docs/operations.md` (tabela de métricas).

**Critérios para passar de etapa (7 dias de shadow ou 200 decisões):**

1. `result="shadow"` crescendo e `applied` = 0 (a política está viva, não cega);
   `ticks` e `last_tick_age_s` em `/stats.scheduler.traffic` provam que o tick roda.
2. Nenhum par `(setup atual, alvo)` com mais de **6 decisões/dia** — acima disso é oscilação de
   sinal, não de tráfego: subir `settle_s`/`share_min` antes de qualquer outra coisa.
3. `blocked_by` modal **conhecido**: `cooldown`, `min_dwell`, `flap`, `live_session:*`,
   `pinned`, `gpu_window` — um `blocked_by` novo é um guarda que ninguém previu.
4. Nenhuma decisão que tire um produto com `unserved > 0` da matriz: medir no shadow que a
   matriz não "esquece" um produto.
5. **Concordância** (o critério que a convivência com o dono torna possível):
   `pool_traffic_shadow_agreement_total{origin="on_demand"}` com `agree` em pelo menos
   **9 de 10** trocas do dono (`agree_ratio >= 0,9`) e nenhum `disagree` que tire da matriz um
   produto com `unserved > 0` na janela. `no_decision` alto (> 20%) não é discordância: é a
   sombra chegando atrasada — investigar `min_samples`/`sample_s` antes de concluir qualquer
   coisa sobre a matriz.

### Etapa 2 — ativo, com dois guardas extras

`traffic.mode: active` **e** `rest_setup` ainda vazio (sem troca por ociosidade): a política só
troca quando há demanda clara. Nesta etapa a validação volta a exigir **dono único**:
`on_demand`/`load_switch` ligados junto são recusados (as trocas de `flashnext`/`inkling`
passam a ser responsabilidade da matriz de perfis — `S-FN`, `S-INK-AMD`/`S-INK-35` já estão lá).
Observar 48 h: `pool_traffic_decisions_total{result="applied"}`,
`/stats.scheduler.switch_cost` (`p50_s`/`p95_s`), os 503 `setup_unavailable` por produto e a
concordância histórica das últimas trocas do `on_demand` (o que a matriz teria feito).

### Etapa 3 — repouso declarado

`traffic.rest_setup: <setup>` e a política passa a devolver o parque ao repouso depois de
`idle_s`. Ganho: o parque não fica num perfil solo caro (ex.: `S-Q4` com as duas pontas) parado
sem tráfego. Custo: uma troca a mais por período ocioso — medir com `switch_cost`.

### Rollback em 1 passo (as três etapas)

| de | para | efeito |
|---|---|---|
| `active` | `traffic.mode: shadow` | decide e não troca; o parque fica onde está (mas `on_demand`/`load_switch` ligados junto passam a ser recusados — desligá-los é parte da volta) |
| `shadow` | `units.scheduler.policy: mode` | o bloco `traffic` fica inerte; `on_demand`/`load_switch` seguem donos, como já estavam |
| shadow em produção (t2946) | remover o bloco `traffic` + `policy` | volta ao arquivo de antes da t2946, folha a folha (o preimage é a viva menos as linhas que `deploy/t2942-traffic-shadow.diff` acrescenta — `tests/test_t2942_traffic_shadow.py` prova isso) |

Nenhum dos dois exige restart de código além do `pool-proxy.sh deploy` que relê a config; nenhum
deles chama `POST /pool/setup` (que fixaria `pinned` e silenciaria as políticas). Se o parque
estiver montado num perfil que o operador não quer mais, o passo manual explícito é
`POST /pool/setup {"setup": "<alvo>"}` — e o preço é `pinned` (§3.2).

### Etapa 1 em produção — procedimento da janela quieta (t2946: ativado no repo, deploy pendente)

O bloco está **no arquivo do deploy** desde a t2946: `deploy/config-t2318-combined.yaml`
declara `units.scheduler.policy: traffic` e o bloco `units.traffic` com `mode: shadow`. A
referência legível é `deploy/t2942-traffic-shadow.yaml` (comparada folha a folha com a viva em
`tests/test_t2942_traffic_shadow.py`) e `deploy/t2942-traffic-shadow.diff` é o **registro da
ativação** (só inserções: `policy`, o comentário ao lado e o bloco `traffic`; nada é
removido) — cada linha `+` dele tem de estar na viva na linha que ele diz, e a viva menos
essas linhas é o rollback.

Escolha da janela: **nenhuma GPU é tocada em `shadow`** (nenhuma troca de setup, nenhum
dreno). O que a janela precisa cobrir é o **restart do pool-proxy** que relê a config (~2–5 s
de indisponibilidade do `/stats`, sem parar engine): por isso ela é "quieta" — fora de janela
de voz/imagem, com a fila `gpu-run` sem ticket e sem `POST /pool/setup` em voo.

```bash
# 0. estado e fila (da raiz do repo llama-coordinator)
bash scripts/coord/fila.sh retomar                 # nenhum ticket gpu-run vivo
ssh control-host 'systemctl show pool-proxy -p ExecMainStartTimestamp -p NRestarts'
bash scripts/deploy/pool-proxy.sh config             # config do commit x producao (rc 0)

# 1. gate local antes do CT (suite fast; ~80 s no Windows)
.venv/Scripts/python.exe containers/pool-proxy/tools/predeploy_gate.py

# 2. prova de que o bloco + a viva passam no parser real (sem tocar no CT)
.venv/Scripts/python.exe -m pytest -q containers/pool-proxy/tests/test_t2942_traffic_shadow.py

# 3. deploy (o bloco JA' esta' no arquivo): check -> apply --restart --yes -> check
#    `--yes` e' explicito desde a t2506; `--ref <sha>` implanta um commit especifico
bash scripts/deploy/pool-proxy.sh deploy --yes
```

Aceite do deploy (o que tem de ser verdade 30 min depois, sem ninguém tocar em nada):

1. `/stats.scheduler.traffic.mode == "shadow"`, `.owner` = `on_demand+load_switch` (ou
   `on_demand`/`load_switch` se um deles estiver desligado) e `.ticks` **crescendo** —
   `last_tick_age_s` abaixo de ~1 s. Sombra ligada e sem tick é sombra cega.
2. `pool_traffic_decisions_total{result="shadow"}` crescendo e
   `{result="applied"}` **ausente** (a sombra não executa troca), com
   `pool_setup_switches_total` e `pool_route_decisions_total` sem degrau em relação à
   baseline de 30 min antes.
3. `journalctl -u pool-proxy | grep 'traffic(shadow)'` com linhas de decisão bloqueada
   (`cooldown`, `min_dwell`, `settling`, `amostrando`) e **nenhuma** linha de troca da
   política; `pool_traffic_shadow_agreement_total{origin="on_demand"}` começa a contar
   quando o `on_demand` trocar de verdade (o critério 5 da etapa 1).

Observação (baseline de 30 min antes × depois): nada muda em `pool_route_decisions_total`,
`pool_setup_switches_total` nem na latência — em `shadow` o parque não é tocado. O que passa a
existir:

```bash
curl -s localhost:8100/stats | jq '.scheduler.traffic | {mode, owner, shadow, demand, active,
  target, blocked_by, blocked_by_counts, ticks, shadow_decisions, shadow_holds, agreement}'
curl -s localhost:8100/metrics | grep -E '^pool_traffic_(share|requests|unserved|profile|target|blocked|shadow|decisions|shadow_agreement)'
journalctl -u pool-proxy -S -1h | grep 'traffic(shadow)'
```

Rollback: apagar o bloco `units.traffic` e a chave `policy` (ou `policy: mode`), `pool-proxy.sh
deploy`. Nenhuma engine, nenhum KV, nenhuma sessão.

---

## 9. Contrato de implementação (o que o item 2 entrega)

| peça | onde |
|---|---|
| política (pura, testável) | `pool_proxy/traffic.py`: `TrafficPolicy`, `DemandWindow`, `choose_profile()` |
| flag | `settings.units.scheduler.policy: mode \| traffic` (default `mode`) |
| bloco | `settings.units.traffic` (`mode`, janela, histerese, `profiles[]`, `rest_setup`, `live_grace_s`) |
| tick | `scheduler/policies.py:_traffic_tick` (o dono de TODOS os ticks de política; sai do `queue.py` para não estourar o teto de 900 linhas do pacote). Em `active` roda sozinho (dono único); em `shadow` (t2942) roda ao lado dos ticks de `on_demand`/`load_switch`, que continuam donos |
| execução | `GlobalScheduler.switch_setup` — dreno, save, stop, start, restore e rollback são os mesmos (`origin` diz quem pediu a troca, para a sombra comparar) |
| observação | `/stats.scheduler.traffic` (incl. `owner` e `agreement`), `pool_traffic_*`, `pool_traffic_shadow_agreement_total` |
| testes | `tests/test_t2941_traffic_policy.py` (unitários + 5 traços com fakes: só Qwen4, só 35B, misto, alternância rápida, sessão longa migrando) e `tests/test_t2942_traffic_shadow.py` (convivência com o dono, concordância, bloco de produção em sombra) |
| deploy em sombra (t2942, ativado pela t2946) | `deploy/t2942-traffic-shadow.yaml` (referência, comparada folha a folha com a viva) + `deploy/t2942-traffic-shadow.diff` (registro da ativação e do rollback, que é a viva menos as linhas dele); plano na §8 daqui e no `.wt/results/t2942.md` |

O que **não** muda: `on_demand`, `load_switch`, `gpu_windows`, `switch_setup`, o cofre e o
contrato de estado. A política é mais um **dono** possível da mesma troca, não um caminho novo.
