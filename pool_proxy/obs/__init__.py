"""Observabilidade do pool-proxy (RESTRUCTURE §4 S1) — a camada **folha**.

Seis modulos que moravam na raiz do pacote e somam ~1.9k linhas de um assunto so' (o que o
pool conta, grava e publica) passaram a viver aqui sem uma linha de logica alterada:

===========================  =====================================================
`paths.py`                   diretorio de estado e caminho derivado (resolvido na chamada)
`metrics.py`                 `Metrics`: contadores/gauges/histogramas e o render Prometheus
`request_log.py`             escritor JSONL assincrono do registro de requisicao
`counters.py`                `CounterStore`: retrato periodico dos contadores que sobrevive
`fences.py`                  `FenceTracker`: tempo por tipo de fence (dirty/drain/gpu_window)
`canary.py`                  `CanaryExposure`: canario "verde por vacuidade" vira numero
`logredact.py`               **t2520**: filtro de `logging` que tira valor de cabecalho de
                             autenticacao (e traceback de parse error) do journal
===========================  =====================================================

Regra da camada (verificada por `tests/test_import_boundaries.py`): `obs/` pode ser
importado por qualquer camada e **nao importa** nenhuma outra do pool — e' folha. Assim
`config/schema.py` pode usar `obs.paths` sem que configuracao passe a depender de servico.

Os nomes antigos (`pool_proxy.metrics`, `pool_proxy.paths`, ...) **nao** existem mais: no
mesmo movimento, cada um virou um shim de alias de modulo e, quando os chamadores foram
migrados (42 arquivos, `grep` = 0), os shims saíram. Quem importava o nome antigo agora
importa `pool_proxy.obs.<x>` — os objetos sao os mesmos de sempre.
"""
