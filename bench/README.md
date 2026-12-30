# bench — bancada simulada do pool-proxy (F0)

Bancada de **algoritmos**: engine falsa com o contrato do `llama-server`, relógio
virtual e modelo de custo. Roda o `App` de produção contra `127.0.0.1` (transporte
real, latência nenhuma) e mede decisões, não segundos de parede.

Referências: `coord/reestruturacao/DESENHO.md` (§3 árvore, §4.3 `Clock`, §6 F0) e
`coord/reestruturacao/TESTES.md` (§1 medições, §4 proposta).

```
bench/
  clock.py    VirtualClock: now()/sleep() + advance(dt)
  cost.py     CostModel: prefill/decode/save/restore e perfis 3090/backend-h/backend-l
  engine.py   FakeEngine: llama-server falso (KV por slot + protocolo de slot)
  harness.py  make_rig(...): N engines falsas + App real + cliente HTTP
  real/       bancada MANUAL (fora do pytest): ckpt.sh, drive-switch.py, rt3090.sh,
              config-3090-router.yaml, rtmi50.ini (preset das backend-e lido por test_mi50_modes)
tests/bench/
  test_trace_affinity.py       trace de carga com afinidade de slot (np=2)
  test_low_slot_affinity.py    conversa batch/low multi-turno: mesmo slot, sem prefill repetido (t1890)
  test_concurrency_c2.py       dois clientes simultâneos, duas engines
  test_fence_dirty.py          fence de KV sujo: epoch muda libera, mesma epoch 503
  test_engine_restart.py       engine cai/volta, fence liberado, snapshot preservado
  test_handoff_3090_mi50.py    prefill na 3090, save/transfer/restore, decode na backend-e
```

Rodar (de `containers/pool-proxy`, com `aiohttp>=3.11` — ver P-02):

```
python -m pytest -q tests/bench          # alvo: verde em < 10 s no Windows
```

Import: o pacote é `bench` (topo de `containers/pool-proxy`), importado só por
`tests/`; nada em `pool_proxy/` importa `bench`. `python -m pytest` põe o cwd no
`sys.path`, por isso o comando acima funciona sem `conftest` próprio.

## Como escrever um cenário

```python
from bench import PROFILE_3090_27B, PROFILE_MI50_27B, make_rig

async def test_meu_cenario(tmp_path):
    rig = await make_rig(
        tmp_path,
        [                                   # cada spec = 1 engine falsa
            {"name": "3090", "np": 1, "profile": PROFILE_3090_27B},
            {"name": "backend-e", "np": 1, "profile": PROFILE_MI50_27B},
        ],
        settings={"queue_timeout_s": 0.1,   # qualquer campo de settings da config
                  "dirty_wait_s": 0.05},
    )
    try:
        status, headers, body = await rig.chat([{"role": "user", "content": "oi"}])
        assert status == 200
        assert headers["X-Pool-Backend"] in {"3090", "backend-e"}
        assert rig.engines["3090"].chats        # o que a engine recebeu/devolveu
        assert rig.clock.now() > 0              # instante lógico avançou pelo custo
    finally:
        await rig.stop()                        # sempre: fecha cliente, App e engines
```

Regras (o que mantém a bancada determinística e rápida):

1. **Nunca** `asyncio.sleep` para esperar comportamento — a engine já gasta o custo no
   `VirtualClock` (auto-avanço) e devolve `timings` coerentes. Esperas condicionais
   reais só existem onde o código de produção ainda usa relógio de parede (ex.: o
   laço de fence, que a fatia F9 migra); nesses casos use um `wait_for(predicado)`
   com teto curto e assere o efeito, não o tempo exato.
2. **Asserte sobre estado determinístico**: `X-Pool-Backend`, `X-Pool-Reason`,
   `engine.events`/`engine.chats`/`engine.saves`/`engine.restores`, métricas do
   `rig.app.metrics`, e o resumo do custo (`prompt_n`, `cache_n`, `prompt_ms`).
3. `engine.fail = "<nome>"` injeta falha: `prefill`, `save`, `restore`, `partial`,
   `busy`, `decode`, `decode_body`, `refuse`, `health`. `engine.restart()` troca a
   epoch e apaga o KV residente (prova de reinício para o fence).
4. Um cenário por arquivo, um `make_rig` por teste, `try/finally: await rig.stop()`.
5. Nada de rede externa, nada de GPU, nada de produção: diretórios sempre sob
   `tmp_path` (o `make_rig` já isola `POOL_PROXY_STATE_DIR`/`POOL_REQUEST_LOG`).

### O que a engine falsa responde

| rota | comportamento |
|---|---|
| `GET /health` | 200 `{"status":"ok"}` (500 com `fail="health"`) |
| `GET /props` | `model_path` (=`handoff_model_path`), `total_slots`, `n_ctx` |
| `GET /slots` | KV por slot: `prompt_n`, `cache_n`, `prefix_hash`, `is_processing`; com `exp24=True`, `prefix_hash` em blocos de 256 + `n_cached_tokens`/`n_checkpoints`/`ckpt_pos_max` |
| `POST /v1/chat/completions/input_tokens` | só com `exp24=True`: ids + `prefix_hash` (+ bloco) do prompt — o que o `SlotProbe` prefere |
| `POST /tokenize` | lista determinística (hash de blocos de 4 chars, ou `engine.tokens`) |
| `POST /apply-template` | registra no `events` e devolve o prompt templatizado |
| `POST /completion` | prefill sem decode do handoff, cobra prefill no `CostModel` |
| `POST /v1/chat/completions` | JSON ou SSE mínimo; `timings` = `CostModel`; slot por maior prefixo |
| `POST /slots/{n}?action=save\|restore\|erase` | grava `.bin`/`.dft`/`.ckpt`, valida epoch/sequência, cobra MB/s |
| `GET /slot-operations` (+`/{op}`, ack) | capability `engine_epoch` + envelope terminal |
| `GET /metrics` | `prompt_tokens_total`, `tokens_predicted_total`, `n_busy_slots`, `kv_save_bytes_total` |

O protocolo de operação de slot é o do `slotops.py` real (wire shape exato,
`owner_seq`, envelope terminal e ack) — foi movido de `tests/test_handoff.py:16`
(`SlotEngine`), que agora importa `bench.engine.FakeEngine` como alias.

A engine falsa ganha o contrato exp24 do probe com `exp24=True` na spec do `make_rig`
(`{"name": "3090", "np": 2, "exp24": True}`): `/slots` passa a devolver `prefix_hash`
em blocos de 256, `n_cached_tokens` e `/v1/chat/completions/input_tokens`. Sem a flag o
probe só tokeniza (é o caso de produção hoje, t1393). Em cenários com probe, zere
`probe_slots_ttl_s`: os turnos correm em milissegundos de parede e o cache de `/slots`
congelaria o estado de um turno anterior.

### Modelo de custo

`CostModel(prefill_tps, decode_tps, save_mbps, restore_mbps, kv_bytes_per_token, load_s)`:

```
prefill_ms = (tokens - cache_n) / prefill_tps * 1000      # só tokens não cacheados
decode_ms  = n_predict / decode_tps * 1000
save_ms    = bytes / save_mbps * 1000                     # 400 MB/s (3090), 180 (backend-e)
restore_ms = bytes / restore_mbps * 1000                  # 250 MB/s (3090), 60 (backend-e)
```

Perfis prontos: `PROFILE_3090_27B`, `PROFILE_MI50_27B`, `PROFILE_MI50_35B` (taxas de
produção: `prefill_tps` 630/220, `decode_tps` 65/30, `35B->27B ~9 s`).

### Relógio

`VirtualClock()` (default) soma o custo ao instante lógico e devolve o controle ao
loop — zero espera de parede, ordem determinística. `VirtualClock(auto_advance=False)`
deixa os `sleep` pendentes para `clock.advance(dt)` (testes do próprio relógio).
`App(cfg, clock=...)` é opt-in: sem injeção, `SystemClock` = comportamento atual.
