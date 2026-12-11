"""Histograma de espera por MOTIVO e RESULTADO — instrumento compartilhado (t2480/F-217).

Vive em `obs/` desde a t2654: o STT o estreou (espera pela GPU do whisper, com resultado
`gpu`/`cpu`/`timeout`) e o embedder sob demanda usa o mesmo desenho (espera pela CARGA da
unit e pelo turno do 27B). A forma e' a mesma de proposito — as duas leituras se comparam.

Series `(reason, result)`:

* `reason` = o motivo que ABRIU a espera (`window` = janela `gpu-run`/fila; `busy` = um
  turno do companheiro em voo; `loading` = a unit esta' carregando; `unknown` = nenhum
  motivo esperavel, so' observacao);
* `result` = quem fechou a espera, exclusivo: `gpu`/`embedder` (a placa liberou ou a unit
  ficou quente dentro do prazo), `cpu` (o piso respondeu sem o prazo esgotar) ou `timeout`
  (o orcamento do motivo acabou).

Baldes fixos (segundos), grosseiros de proposito: a decisao do `wait_s` compara
0,5 x 1 x 3 x 10 s, e baldes fixos sao o que o `/metrics` expoe sem custo por pedido.
`+Inf` fecha a contagem, entao `<prefix>_count{...}` = pedidos que passaram pela espera (a
soma dos resultados nao conta o mesmo pedido duas vezes).

O retrato e' do PROCESSO (como os contadores de recusa de cada produto).
"""
from __future__ import annotations


class WaitHistogram:
    """Histograma da espera por MOTIVO e RESULTADO, no formato do Prometheus."""

    #: Limites superiores dos baldes (s). `le` sai igual ao numero do balde.
    BUCKETS = (0.1, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 30.0)

    def __init__(self):
        #: (reason, result) -> {'buckets': [int] (nao cumulativo), 'count': int, 'sum': float}
        self.series: dict[tuple[str, str], dict] = {}

    def observe(self, reason, result, seconds) -> None:
        """Uma espera: motivo que a abriu, quem a fechou e quanto durou (nunca levanta)."""
        try:
            valor = max(0.0, float(seconds))
        except (TypeError, ValueError):
            return
        serie = self.series.setdefault(
            (str(reason or 'unknown'), str(result or 'unknown')),
            {'buckets': [0] * len(self.BUCKETS), 'count': 0, 'sum': 0.0})
        for pos, limite in enumerate(self.BUCKETS):
            if valor <= limite:
                serie['buckets'][pos] += 1
                break
        serie['count'] += 1
        serie['sum'] += valor

    def lines(self, prefix: str = 'pool_stt_wait_seconds') -> list[str]:
        """Linhas no formato do Prometheus (vazio = nenhum pedido passou pela espera)."""
        if not self.series:
            return []
        out = [f'# TYPE {prefix} histogram']
        for (reason, result), serie in sorted(self.series.items()):
            labels = f'reason="{reason}",result="{result}"'
            acumulado = 0
            for limite, contagem in zip(self.BUCKETS, serie['buckets']):
                acumulado += contagem
                out.append(f'{prefix}_bucket{{{labels},le="{limite:g}"}} {acumulado}')
            out.append(f'{prefix}_bucket{{{labels},le="+Inf"}} {serie["count"]}')
            out.append(f'{prefix}_sum{{{labels}}} {serie["sum"]:.3f}')
            out.append(f'{prefix}_count{{{labels}}} {serie["count"]}')
        return out

    def series_payload(self) -> list[dict]:
        """Visao por serie para o `/stats` (contagem e media; o `/metrics` tem os baldes)."""
        out = []
        for (reason, result), serie in sorted(self.series.items()):
            contagem = int(serie['count'])
            total = float(serie['sum'])
            out.append({'reason': reason, 'result': result, 'count': contagem,
                        'sum_s': round(total, 3),
                        'mean_s': round(total / contagem, 3) if contagem else 0.0})
        return out
