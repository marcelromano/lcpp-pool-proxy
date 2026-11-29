# Fixtures do contrato ponte -> pool (t2413 / F-086 item 4)

`rx-amd.json` e `rtx3090-nvidia.json` sao o **corpo do `GET /health`** de cada ponte, gerado
pelo codigo de producao (`health_bridge.build_snapshot`) servido pelo **mesmo handler HTTP**
da ponte (`make_handler`). O hardware entra falso (sysfs da RX, `/proc`, `systemd`,
`nvidia-smi`, journal), como nos testes das pontes: nada aqui toca GPU, CT, ssh ou rede.

Regenerar (de `containers/pool-proxy`, com o `.venv` do repo):

```bash
../../.venv/Scripts/python.exe tests/fixtures/bridge-health/gen_fixtures.py
```

O gerador e' deterministico (`ts` fixo em `1700000500.0`, `journal_last_ok_at` carimbado com
o mesmo relogio): rodar duas vezes produz bytes identicos. `MANIFEST.json` guarda o sha256 de
cada fixture — o teste `tests/test_t2413_bridge_contract.py` reprova se o JSON e o manifesto
divergirem, e imprime o comando acima quando isso acontecer.

O que o fixture prova (e o payload escrito a mao nao provava):

* o `schema`/`source`/`ts`/`gpu`/`engines`/`backends` sao o que a ponte publica de verdade,
  incluindo `uuid` no formato `GPU-...` e `engines` mapeado por **unit**;
* os campos novos do t2410 (`journal_state`, `journal_fail_streak`, `journal_reason`, ...) e
  os do t2413 (`journal_reads`, `journal_degraded_total`, `journal_failed_total`,
  `journal_bytes_last`) chegam ao `/health` com os tipos que o pool consome;
* o estado "engine provada" (journal truncado no orcamento, `on_gpu=true`) e o estado "engine
  parada" (`journal_reason="unit_inactive"`, `on_gpu=false`) aparecem no **mesmo** payload,
  que e' como as duas pontes se parecem em producao (uma engine ativa, as outras nao).
