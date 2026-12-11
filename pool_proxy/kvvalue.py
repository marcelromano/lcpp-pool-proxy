"""t2591 — politica de retencao de KV por **valor esperado**, em modo SHADOW.

O que existe hoje (politica VIVA, `scheduler/vault.py`): TTL + teto em bytes, despejo **LRU puro**
(`candidates.sort(key=(last_active_at, session_id))`). `TierStore`/`demote_one` (D2, `kvtiers.py`)
usa `atime` do ledger e tambem ignora tamanho, custo de prefill e chance de retorno. Ou seja: as
duas politicas respondem "'quando foi usado'?", nunca "'quanto custa perder isso por byte'?".

Esta politica responde a segunda pergunta com a formula do dono (03/12):

    score = P(continuar | turnos, ociosidade, padrao) x E[turnos restantes] x custo_frio(s) / bytes

* `P(continuar)` e `E[turnos restantes]` saem de tabelas empiricas por celula
  `(faixa de turnos x padrao de sessao)`, ajustadas no request-log REAL do control-host (28/11–02/12,
  3 396 requests com `sid`, 889 sessoes) — `work/t2591/replay_kv_policy.py` reproduz o ajuste.
* `P(volta | ja' ociosa t)` sai da sobrevivencia empirica dos intervalos entre turnos
  (`p_return`), nao de um decaimento exponencial inventado.
* `custo_frio` = segundos de prefill que a retencao evita = `prefix_tokens / prefill_tps`.

**Modo SHADOW**: este modulo NUNCA despeja, promove, demove ou apaga nada. A cada varredura do
cofre ele calcula, para a MESMA lista de candidatos e o MESMO orcamento, qual seria a vitima da
politica nova, compara com a vitima do LRU e registra (log estruturado + `/stats`). A flag
`settings.kv_value_shadow` desligada (default) significa: o objeto nem e' construido.

t2638 — cobertura e observabilidade (F-516b), depois de a t2637 medir **0 avaliacoes em 48 h**:

* o shadow passou a ser chamado nos QUATRO caminhos de despejo (`vault_lru_bytes`,
  `vault_make_room`, `vault_ttl` e o sintetico `vault_probe`). Antes so' o caminho do teto
  o chamava, e 40 de 40 despejos da janela passaram pelos outros tres — cobertura 0%;
* `settings.kv_value_probe_bytes` (>0) avalia tambem contra um orcamento SINTETICO a cada
  varredura: e' o que produz decisao diaria sem tocar no cofre nem esperar pressao real;
* `settings.kv_value_prefill_tps` aceita **mapa produto->tok/s** (escalar continua valendo):
  um escalar unico errava ~2,3x para baixo no 27B e ~1,4x para cima no 35B;
* o `/stats` separa `configured` (lido de `settings`) de `evaluations`/`calls` — "flag
  desligada" e "ligada mas nunca disparou" deixaram de ser indistinguiveis.

Por que shadow e nao ativo: o replay offline (`work/t2591/B-replay.md`) mostra que o ganho esta'
em **segundos de prefill por byte**, nao em contagem de hits — e que a politica erra quando a
probabilidade empirica erra. Medir a decisao contra o LRU em producao, sem alterar comportamento,
e' o passo que falta antes de qualquer flag ativa.

t2824 — a **selecao de vitima** deixou de ser gulosa por densidade (valor/byte). O objetivo e'
minimizar `sum value_s` despejado sujeito a `sum bytes >= need`, com o teto de sessoes do LRU
como restricao de cardinalidade: mochila 0/1 resolvida por DP sobre bytes quantizados
(`knapsack_victims`), fallback de aproximacao 2x (`greedy_cover_victims`) e piso no proprio LRU
(`select_victims`). A densidade ficou so' como `greedy_value_density_victims`, o algoritmo
APOSENTADO, para o replay e os testes medirem o ganho contra ele. Medido na t2823 §3.3: a
densidade despejou as mesmas 4 sessoes do LRU **mais duas** para liberar os mesmos bytes, o que
custou 39 425 s de prefill esperado em 7 varreduras de 05/12 (net -38 452 s).
"""
from __future__ import annotations

import json
import logging
import math
import time

log = logging.getLogger("pool_proxy.kvvalue")

#: P(continuar) por (faixa de turnos x padrao), ajustada no log real do control-host (treino = 60%
#: mais antigo da janela de 28/11 17:56 a 02/12 23:30; ver `replay_kv_policy.py --json`).
#: As celulas com n pequeno ja' vem suavizadas (Laplace puxado a media global de 0,736).
RETAIN_PRIOR = {
    ("1", "oneshot"): 0.031,
    ("1", "burst"): 0.792,
    ("2", "oneshot"): 0.733,     # n=15: sessao pequena que voltou uma vez e' outra coisa
    ("2", "burst"): 0.578,
    ("3-5", "iterative"): 0.924,
    ("3-5", "growing"): 0.859,
    ("6-9", "iterative"): 0.935,
    ("6-9", "growing"): 0.872,
    ("10-19", "iterative"): 0.947,
    ("10-19", "growing"): 0.861,
    ("20+", "iterative"): 0.964,
    ("20+", "growing"): 1.0,
}
#: E[turnos restantes dentro do horizonte] pelas mesmas celulas.
REMAIN_PRIOR = {
    ("1", "oneshot"): 1.0,
    ("1", "burst"): 2.0,
    ("2", "oneshot"): 1.2,
    ("2", "burst"): 2.6,
    ("3-5", "iterative"): 5.0,
    ("3-5", "growing"): 2.2,
    ("6-9", "iterative"): 8.5,
    ("6-9", "growing"): 3.0,
    ("10-19", "iterative"): 14.0,
    ("10-19", "growing"): 4.0,
    ("20+", "iterative"): 26.0,
    ("20+", "growing"): 5.0,
}
#: P(volta dentro do horizonte | ja' ociosa `t` s) — sobrevivencia empirica dos intervalos entre
#: turnos do mesmo log (2 507 gaps, p50 9,6 s, p90 53 s, p99 1 730 s). Interpolado em log-t.
IDLE_POINTS = ((0.0, 0.998), (60.0, 0.984), (300.0, 0.933), (600.0, 0.893),
               (3600.0, 0.846), (21600.0, 0.333))
#: Media global de P(continuar) — usada quando a celula nao existe.
GLOBAL_P = 0.736
#: Prefixo abaixo disto + <=2 turnos = sessao de pergunta unica (medido: 3% continuam).
ONESHOT_TOKENS = 8192
#: Delta medio por turno acima disto = a sessao reescreve o prompt, nao cresce incremental.
ITERATIVE_DELTA = 4096


def turns_bucket(turns: int) -> str:
    if turns <= 1:
        return "1"
    if turns == 2:
        return "2"
    if turns <= 5:
        return "3-5"
    if turns <= 9:
        return "6-9"
    if turns <= 19:
        return "10-19"
    return "20+"


def classify(turns: int, prefix_tokens: int, delta_tokens: float | None) -> str:
    """`oneshot` x `burst` x `iterative` x `growing` — a classificacao do dono, calibrada.

    Sem `delta_tokens` (sessao vista pela primeira vez) o defaults e' `iterative` para >=3
    turnos: no log real 78% das sessoes de >=3 turnos sao iterativas (delta mediano 858
    tokens/turno contra prefixo de 20–40k).
    """
    if turns <= 2:
        return "oneshot" if int(prefix_tokens or 0) < ONESHOT_TOKENS else "burst"
    if int(prefix_tokens or 0) < ONESHOT_TOKENS:
        return "oneshot"
    if delta_tokens is None:
        return "iterative"
    return "iterative" if float(delta_tokens) <= ITERATIVE_DELTA else "growing"


def p_return(idle_s: float) -> float:
    """P(volta dentro do horizonte | ja' ociosa `idle_s`), interpolado em log(1+t).

    Fora da tabela: antes do primeiro ponto vale o primeiro; depois do ultimo, o ultimo
    (a cauda longa do log tem 889 sessoes e nao sustenta extrapolacao).
    """
    idle = max(0.0, float(idle_s or 0.0))
    pts = IDLE_POINTS
    if idle <= pts[0][0]:
        return pts[0][1]
    if idle >= pts[-1][0]:
        return pts[-1][1]
    for (t0, p0), (t1, p1) in zip(pts, pts[1:]):
        if t0 <= idle <= t1:
            f = (math.log1p(idle) - math.log1p(t0)) / (math.log1p(t1) - math.log1p(t0))
            return p0 + f * (p1 - p0)
    return pts[-1][1]


class Config:
    """Parametros da politica, lidos de `Settings` (todas as chaves `kv_value_*`)."""

    __slots__ = ("enabled", "horizon_s", "admit_floor", "prefill_tps", "log_every_s",
                 "max_candidates", "probe_bytes")

    def __init__(self, settings=None) -> None:
        g = (lambda k, d: getattr(settings, k, d)) if settings is not None else (lambda k, d: d)
        self.enabled = bool(g("kv_value_shadow", False))
        self.horizon_s = float(g("kv_value_horizon_s", 21600) or 0.0)
        self.admit_floor = float(g("kv_value_admit_floor", 0.25) or 0.0)
        #: Escalar (tok/s unico) OU mapa `produto -> tok/s` (t2638: medido 27b 654 / 35b 2106).
        #: 0/vazio = default medido do parque (`DEFAULT_PREFILL_TPS`).
        self.prefill_tps = g("kv_value_prefill_tps", 0.0) or 0.0
        self.log_every_s = float(g("kv_value_log_every_s", 300.0) or 0.0)
        self.max_candidates = int(g("kv_value_max_candidates", 64) or 0)
        #: t2638: orcamento SINTETICO (bytes) para o shadow avaliar a cada varredura quando o
        #: cofre nao tem pressao real. 0 (default) = desligado. Nunca toca no cofre.
        try:
            self.probe_bytes = max(0, int(g("kv_value_probe_bytes", 0) or 0))
        except (TypeError, ValueError):
            self.probe_bytes = 0

    def tps_for(self, product: str = "") -> float:
        """tok/s de prefill do PRODUTO (mapa) ou o escalar unico; 0/ausente = default.

        t2638: o parque mede 654 tok/s no 27B (3090) e 2 106 no 35B (bloco AMD). Com um
        escalar de 1 500 o score do 27B subestimava o custo frio ~2,3x (e o do 35B
        superestimava ~1,4x): dois produtos com o mesmo erro em direcoes opostas.
        """
        raw = self.prefill_tps
        chave = str(product or "")
        if isinstance(raw, dict):
            for candidata in (chave, chave.lower(), chave.split("/")[-1]):
                valor = raw.get(candidata) if candidata else None
                if isinstance(valor, (int, float)) and float(valor) > 0:
                    return float(valor)
            return DEFAULT_PREFILL_TPS
        try:
            valor = float(raw or 0.0)
        except (TypeError, ValueError):
            return DEFAULT_PREFILL_TPS
        return valor if valor > 0 else DEFAULT_PREFILL_TPS


#: Prefill frio de referencia quando ninguem informa a taxa do produto. Mediana medida por
#: (modelo, backend) no log do control-host (t2637, 01/11–04/12): 27B na 3090 654 tok/s; 35B no bloco
#: AMD 2 106 tok/s. Um escalar unico continua aceito, mas o mapa por produto (t2638) e' o que
#: evita errar 2,3x para baixo no 27B e 1,4x para cima no 35B.
DEFAULT_PREFILL_TPS = 1500.0


class Scored:
    """Um candidato a despejo com o score calculado (nada aqui toca o cofre)."""

    __slots__ = ("session_id", "last_active_at", "bytes", "tokens", "turns", "pattern",
                 "cold_s", "p_cont", "p_return", "e_remaining", "score", "product")

    def __init__(self, session_id, last_active_at, bytes_, tokens, turns, pattern,
                 cold_s, p_cont, p_ret, e_rem, score, product=""):
        self.session_id = session_id
        self.product = product
        self.last_active_at = last_active_at
        self.bytes = bytes_
        self.tokens = tokens
        self.turns = turns
        self.pattern = pattern
        self.cold_s = cold_s
        self.p_cont = p_cont
        self.p_return = p_ret
        self.e_remaining = e_rem
        self.score = score

    def as_dict(self) -> dict:
        return {
            "session": self.session_id,
            "bytes": int(self.bytes),
            "tokens": int(self.tokens),
            "turns": int(self.turns),
            "pattern": self.pattern,
            "product": self.product,
            "cold_s": round(self.cold_s, 2),
            "p_cont": round(self.p_cont, 4),
            "p_return": round(self.p_return, 4),
            "e_remaining": round(self.e_remaining, 2),
            "score": float("%.6g" % self.score),
            #: segundos de prefill que a retencao vale, ponderados pela chance de volta.
            "value_s": round(value_s(self), 2),
        }


def value_s(scored) -> float:
    """Segundos de prefill que a retencao deste candidato vale (o objetivo do despejo)."""
    return float(scored.p_cont) * float(scored.p_return) * float(scored.e_remaining) \
        * float(scored.cold_s)


def _modal(hist: dict) -> str:
    """Motivo mais frequente de um histograma (empate: maior contagem, depois o nome)."""
    if not hist:
        return ""
    return min(hist.items(), key=lambda kv: (-int(kv[1]), str(kv[0])))[0]


# ----------------------------------------------------------------------------
# t2824 — SELECAO DE VITIMA: o defeito que a t2823 mediu (net -38 452 s em 7 varreduras)
#
# A politica anterior escolhia por `score = valor/byte` (densidade) em ordem crescente e
# acumulava ate' `freed >= need`. Densidade nao e' o objetivo: o objetivo e' **minimizar o
# valor perdido** sujeito a liberar `need` bytes. Com arquivos de tamanhos muito diferentes
# (668 MiB-2 GiB no cofre real) a densidade pega varias sessoes pequenas e valiosas para nao
# tirar uma grande e barata — na janela de 05/12 18:18-19:03 isso custou 39 425 s de prefill
# esperado contra 973 s preservados (net -38 452 s).
#
# O que passa a valer: mochila 0/1 de COBERTURA (minimizar `sum value_s` com
# `sum bytes >= need`), resolvida por programacao dinamica sobre bytes quantizados, com tres
# garantias estruturais:
#
#   1. `value <= value(LRU)` — o conjunto do LRU e' sempre uma solucao viavel do problema;
#   2. `len(vitimas) <= len(vitimas do LRU)` — o teto de sessoes do LRU entra como restricao
#      de cardinalidade (criterio 1 da t2823 §3.6);
#   3. custo limitado: a unidade de quantizacao cresce ate' `n * (K+1) * (U+1) <= OP_BUDGET`
#      (varredura do cofre e' caminho quente; o teto de operacoes e' explicito).
#
# Quando o orcamento de operacoes nao cabe (n e K grandes e `need` grande), cai na
# aproximacao classica de cobertura por razao (greedy + melhor item unico, garantia 2x) e,
# no pior caso, no proprio LRU — nunca pior que a politica viva.
# ----------------------------------------------------------------------------

#: Granularidade minima da mochila (bytes por bucket) — 1 MiB.
DP_UNIT_BYTES = 1 << 20
#: Teto de operacoes do DP por avaliacao (`n * (K+1) * (U+1)`); ~60 ms em CPython.
DP_OP_BUDGET = 120_000
#: Resolucao desejada em buckets: a unidade nunca e' mais grossa que `ceil(need/64)` — com
#: `need` pequeno (teste, cofre quase vazio) um bucket de 1 MiB colapsaria tudo em um item.
DP_RESOLUTION = 64
#: Teto de sessoes no DP. O cofre de 8 GiB com snapshots de 200 MiB-2 GiB nao despeja mais
#: que isto por varredura; acima disso a cardinalidade entra na funcao de custo sem mudar a
#: decisao (e a aproximacao/LRU continuam como comparacao).
DP_MAX_ITEMS = 16


def lru_victims(scored, need: int) -> list:
    """Vitimas do LRU vivo: ordem por `last_active_at` ate' cobrir `need` (referencia)."""
    return _prefix_cover(sorted(scored, key=lambda s: (s.last_active_at, s.session_id)), need)


def greedy_value_density_victims(scored, need: int) -> list:
    """ALGORITMO APOSENTADO (t2591, defeito medido na t2823 §3.3) — so' para medicao.

    Ordena por `score` = valor/byte crescente (pior valor por byte primeiro) e acumula ate'
    cobrir `need`. Nao e' o objetivo (minimizar valor absoluto perdido) e despeja mais sessoes
    que o necessario quando os tamanhos sao heterogeneos. Fica aqui porque o replay e os
    testes precisam do numero ANTIGO para provar o ganho do novo.
    """
    return _prefix_cover(sorted(scored, key=lambda s: (s.score, s.last_active_at, s.session_id)),
                         need)


def greedy_cover_victims(scored, need: int):
    """Aproximacao 2x de cobertura (razao valor/byte + melhor item unico).

    Devolve `(vitimas, valor, bytes)`: a melhor das duas (menor valor perdido; empate pelo
    menor numero de sessoes). Vale o pior caso 2x do otimo — e' o fallback quando o DP nao
    cabe no orcamento de operacoes.
    """
    if need <= 0:
        return [], 0.0, 0
    por_razao = _prefix_cover(
        sorted(scored, key=lambda s: (s.score, s.last_active_at, s.session_id)), need)
    sozinho = None
    for s in scored:
        if int(s.bytes) >= int(need) and (sozinho is None or value_s(s) < value_s(sozinho)):
            sozinho = s
    opcoes = [v for v in (por_razao, [sozinho] if sozinho is not None else None) if v]
    if not opcoes:
        return [], 0.0, 0
    melhor = min(opcoes, key=lambda v: (round(sum(value_s(s) for s in v), 9), len(v)))
    return melhor, sum(value_s(s) for s in melhor), sum(int(s.bytes) for s in melhor)


def _prefix_cover(ordem, need: int) -> list:
    """Acumula `ordem` ate' cobrir `need` bytes (a decisao 'gulosa' que as duas usam)."""
    out, freed = [], 0
    for s in ordem:
        if freed >= need:
            break
        out.append(s)
        freed += int(s.bytes)
    return out


def _bucket_plan(n: int, k: int, need: int, unit: int, op_budget: int):
    """Unidade e numero de buckets do DP para caber em `op_budget` operacoes.

    Duas travas na unidade: nunca mais grossa que `ceil(need / DP_RESOLUTION)` (senao
    `need` pequeno colapsa em um bucket e a mochila degenera em "item mais barato") e
    nunca mais fina que `unit` (1 MiB por default — abaixo disso a quantizacao nao agrega).
    """
    unidade = max(1, int(unit))
    if need > 0:
        unidade = max(1, min(unidade, -(-int(need) // DP_RESOLUTION)))
    k = max(1, min(n, k))
    unidades = max(1, -(-int(need) // unidade))
    while unidades > 1 and n * (k + 1) * (unidades + 1) > op_budget:
        unidade *= 2
        unidades = max(1, -(-int(need) // unidade))
    return unidade, unidades, k


def _reparar(escolhidos, need: int, itens, limite: int) -> list:
    """Ajusta o conjunto do DP à cobertura EXATA de `need` (a mochila é quantizada).

    1. **Sobra**: tira a sessão de maior valor cuja saída mantém `sum bytes >= need` (o
       piso da unidade faz o conjunto cobrir mais que o necessário — devolver o excedente
       economiza valor para nada);
    2. **Falta**: se o conjunto ainda não cobre (unidade grossa com sessoes pequenas),
       acrescenta os candidatos restantes de menor valor/byte até cobrir.

    O passo 2 só dispara no canto da quantizacao (unidade nao cabe no orcamento); sem ele
    o DP poderia devolver cobertura insuficiente — o que seria pior que o LRU.
    """
    need = max(0, int(need))
    conjunto = list(escolhidos)
    total = sum(int(s.bytes) for s in conjunto)
    for _ in range(len(conjunto)):
        candidato = None
        for s in conjunto:
            if total - int(s.bytes) < need:
                continue
            if candidato is None or value_s(s) > value_s(candidato):
                candidato = s
        if candidato is None:
            break
        conjunto.remove(candidato)
        total -= int(candidato.bytes)
    if total < need:
        dentro = {id(s) for s in conjunto}
        resto = [s for s in itens if id(s) not in dentro and int(s.bytes) > 0]
        for s in sorted(resto, key=lambda x: (x.score, -int(x.bytes))):
            if total >= need or len(conjunto) >= limite:
                break
            conjunto.append(s)
            total += int(s.bytes)
    return conjunto


def knapsack_victims(scored, need: int, max_items: int | None = None, *,
                     unit: int = DP_UNIT_BYTES, op_budget: int = DP_OP_BUDGET) -> dict:
    """Mochila 0/1 de cobertura: minimiza `sum value_s` com `sum bytes >= need`.

    UM passe de DP sobre bytes quantizados (`floor(bytes/unit)` por item, teto em
    `U = ceil(need/unit)`) e sobre a cardinalidade (`0..min(n, DP_MAX_ITEMS)`), com mascara
    de bits para reconstruir o conjunto. O passe guarda a linha de TODA cardinalidade, entao o mesmo
    resultado entrega:

    * o otimo **com teto** (`<= max_items`, default: sem teto) — `items`/`value_s`;
    * o otimo **sem teto** — `uncapped` — para o `/stats`/log mostrarem o preco de manter
      "nunca mais sessoes que o LRU" (criterio 1 da t2823 §3.6).

    Exata ate' a quantizacao (o peso arredonda PARA BAIXO e o conjunto passa pelo reparo:
    a cobertura nunca e' superestimada); `method: "inviavel"` quando nem o reparo cobre
    `need` dentro do teto pedido.
    """
    need = max(0, int(need))
    if need <= 0 or not scored:
        return {"ids": [], "items": [], "value_s": 0.0, "bytes": 0, "method": "vazio",
                "unit": int(unit), "buckets": 0, "ops": 0, "uncapped": None}
    itens = [s for s in scored if int(s.bytes) > 0]
    n = len(itens)
    if not n:
        return {"ids": [], "items": [], "value_s": 0.0, "bytes": 0,
                "method": "inviavel", "unit": int(unit), "buckets": 0, "ops": 0,
                "uncapped": None}
    #: o DP roda com a cardinalidade MAXIMA (`min(n, DP_MAX_ITEMS)`) e o teto entra na leitura
    #: do resultado — assim um unico passe responde as duas perguntas (com e sem teto).
    unidade, U, k = _bucket_plan(n, min(n, DP_MAX_ITEMS), need, unit, op_budget)
    #: peso = PISO(bytes/unidade): a cobertura nunca e' superestimada (com teto arredondado
    #: PARA CIMA o DP "cobria" 144 bytes de um `need` de 147 — falso viavel). O piso pode
    #: sobrar cobertura; o passo de reparo abaixo devolve o excedente.
    pesos = [max(0, int(s.bytes) // unidade) for s in itens]
    vals = [value_s(s) for s in itens]
    INF = float("inf")
    dpv = [[INF] * (U + 1) for _ in range(k + 1)]
    dpm = [[0] * (U + 1) for _ in range(k + 1)]
    dpv[0][0] = 0.0
    for i in range(n):
        w, v, bit = pesos[i], vals[i], (1 << i)
        for j in range(k - 1, -1, -1):
            row, nrow = dpv[j], dpv[j + 1]
            nmask, rmask = dpm[j + 1], dpm[j]
            for u in range(U, -1, -1):
                cur = row[u]
                if cur == INF:
                    continue
                nu = u + w
                if nu > U:
                    nu = U
                cand = cur + v
                if cand < nrow[nu] - 1e-12:
                    nrow[nu] = cand
                    nmask[nu] = rmask[u] | bit

    def _melhor(limite):
        achado = (INF, 0, 0)
        for j in range(0, min(int(limite), k) + 1):
            if dpv[j][U] < achado[0] - 1e-12:
                achado = (dpv[j][U], j, dpm[j][U])
        if achado[0] == INF:
            return None
        escolhidos = [itens[i] for i in range(n) if achado[2] >> i & 1]
        escolhidos = _reparar(escolhidos, need, itens, int(limite))
        if sum(int(s.bytes) for s in escolhidos) < need:
            # nem o reparo cobriu dentro do teto: o conjunto do DP nao serve (quem chamou
            # compara com a aproximacao/LRU antes de usar)
            return None
        return {"ids": [s.session_id for s in escolhidos], "items": escolhidos,
                "value_s": sum(value_s(s) for s in escolhidos),
                "bytes": sum(int(s.bytes) for s in escolhidos)}

    teto = int(max_items) if max_items else n
    sem_teto = _melhor(k)
    com_teto = _melhor(teto)
    base = com_teto or {"ids": [], "items": [], "value_s": 0.0, "bytes": 0}
    return {
        "ids": base["ids"],
        "items": base["items"],
        "value_s": base["value_s"],
        "bytes": base["bytes"],
        "method": "dp" if com_teto else "inviavel",
        "unit": int(unidade),
        "buckets": int(U),
        "ops": int(n * (k + 1) * (U + 1)),
        "uncapped": sem_teto,
    }


def select_victims(scored, need: int, max_items: int | None = None, *,
                   unit: int = DP_UNIT_BYTES, op_budget: int = DP_OP_BUDGET) -> dict:
    """Vitimas da politica nova para o MESMO `need`: mochila, com as garantias do modulo.

    Compara tres candidatos sob a restricao `len(vitimas) <= max_items` (default: o numero de
    vitimas do LRU, criterio 1 da t2823 §3.6) e devolve o de menor valor perdido:

        `dp`      mochila exata (quantizada) — `method: "dp"`
        `greedy`  aproximacao 2x (razao + item unico) — `method: "greedy2"`
        `lru`     o proprio LRU — `method: "lru"` (piso: nunca pior que a politica viva)

    A comparacao final e' lexicografica `(valor_perdido, numero_de_vitimas)`, entao um
    conjunto com mais sessoes so' ganha se perder MENOS valor — e ele nunca tem mais sessoes
    que o teto.
    """
    need = max(0, int(need))
    if need <= 0 or not scored:
        return {"ids": [], "items": [], "value_s": 0.0, "bytes": 0, "method": "vazio",
                "cap": 0, "value_lru_s": 0.0, "count_lru": 0, "unit": int(unit),
                "buckets": 0, "ops": 0, "guarantee": "vazio",
                "value_nocap_s": 0.0, "count_nocap": 0}
    lru = lru_victims(scored, need)
    cap = int(max_items) if max_items else len(lru)
    cap = max(1, min(cap, len(scored)))
    valor_lru = sum(value_s(s) for s in lru)
    opcoes = []
    dp = knapsack_victims(scored, need, cap, unit=unit, op_budget=op_budget)
    if dp["method"] == "dp" and len(dp["items"]) <= cap:
        opcoes.append(dp)
    g_itens, g_valor, g_bytes = greedy_cover_victims(scored, need)
    if g_itens and len(g_itens) <= cap:
        opcoes.append({"ids": [s.session_id for s in g_itens], "items": g_itens,
                       "value_s": g_valor, "bytes": g_bytes, "method": "greedy2"})
    opcoes.append({"ids": [s.session_id for s in lru], "items": list(lru),
                   "value_s": valor_lru, "bytes": sum(int(s.bytes) for s in lru),
                   "method": "lru"})
    melhor = min(opcoes, key=lambda o: (round(float(o["value_s"]), 9), len(o["items"]),
                                        int(o["bytes"])))
    melhor = dict(melhor)
    sem_teto = dp.get("uncapped") or {}
    melhor.update({"cap": cap, "value_lru_s": valor_lru, "count_lru": len(lru),
                   "unit": int(dp.get("unit") or unit), "buckets": int(dp.get("buckets") or 0),
                   "ops": int(dp.get("ops") or 0),
                   # t2824: o que o otimo SEM teto de sessoes custaria — o preco de manter
                   # "nunca mais sessoes que o LRU" (criterio 1 da t2823 §3.6) fica visivel.
                   "value_nocap_s": float(sem_teto.get("value_s") or 0.0),
                   "count_nocap": len(sem_teto.get("items") or ()),
                   "guarantee": ("dp_exato_quantizado" if melhor["method"] == "dp"
                                 else "greedy_2x" if melhor["method"] == "greedy2"
                                 else "lru_piso")})
    return melhor


class RetainValueShadow:
    """Calcula o score e a decisao que a politica NOVA tomaria; nunca a aplica."""

    def __init__(self, cfg: Config, clock=None) -> None:
        self.cfg = cfg
        self.clock = clock or time.time
        #: sid -> (ultimo prefixo em tokens, delta medio observado). Alimenta o `pattern`
        #: nas varreduras seguintes: o `SessionRecord` nao guarda o delta por turno.
        self._seen: dict[str, tuple[int, float]] = {}
        self._last_log_ts = 0.0
        #: t2638: prova de vida. `calls` conta TODA avaliacao pedida (inclusive a que nao
        #: achou candidato) e `created_ts`/`last_call_ts` alimentam o `quiet_s` do
        #: `/stats`/`/metrics` — sem isso, "flag ligada e nenhuma avaliacao" era invisivel.
        self._created_ts = float(self.clock())
        self._last_call_ts = 0.0
        self._kinds: dict[str, int] = {}
        #: t2824: histograma de POR QUE a varredura nao foi despejo real (`blocked_by` modal do
        #: `exposure()`). `so_probe` = o teto sintetico gerou a unica pressao vista.
        self._blocked_by: dict[str, int] = {}
        self.counters = {
            "evaluations": 0,
            "calls": 0,
            "agree": 0,
            "differ": 0,
            "victims_value": 0,
            "victims_lru": 0,
            "protect_s": 0.0,      # segundos que a politica NOVA preservaria
            "sacrifice_s": 0.0,    # segundos que ela aceitaria pagar
            #: t2824: decisoes sobre despejo REAL (pressao de espaco em caminho vivo) —
            #: separado de `calls` (prova de vida) e de `differ` (calibragem).
            "decisions": 0,
            #: t2824 (t2823 sug. 5): quantas sessoes a admissao recusaria (`admit_floor`).
            "would_refuse": 0,
        }
        self.last = None

    # ------------------------------------------------------------------ leitura
    def _delta_of(self, sid: str, tokens: int) -> float | None:
        prev = self._seen.get(sid)
        if prev is None:
            return None
        prev_tokens, prev_mean = prev
        delta = max(0, int(tokens) - int(prev_tokens))
        n = 1 if prev_mean <= 0 else 2
        return delta if prev_mean <= 0 else (prev_mean + delta) / n

    def score_one(self, cand, now: float, *, prefill_tps: float | None = None) -> Scored:
        """Score de um candidato. `cand` e' duck-typed: `SessionRecord` serve."""
        sid = str(getattr(cand, "session_id", ""))
        product = str(getattr(cand, "product", "") or "")
        bytes_ = int(getattr(cand, "v4_bytes", 0) or 0)
        tokens = int(getattr(cand, "prefix_tokens", 0) or getattr(cand, "tokens", 0) or 0)
        turns = int(getattr(cand, "dispatch_count", 0) or 0)
        last = float(getattr(cand, "last_active_at", 0.0) or 0.0)
        delta = self._delta_of(sid, tokens)
        pattern = classify(turns, tokens, delta)
        #: t2638: taxa do PRODUTO (mapa) quando o chamador nao informa a do backend.
        tps = (prefill_tps or self.cfg.tps_for(product) or DEFAULT_PREFILL_TPS) or DEFAULT_PREFILL_TPS
        cold_s = tokens / tps if tps > 0 else 0.0
        cell = (turns_bucket(turns), pattern)
        p_cont = RETAIN_PRIOR.get(cell, GLOBAL_P)
        e_rem = REMAIN_PRIOR.get(cell, 1.0)
        p_ret = p_return(now - last)
        score = (p_cont * p_ret * e_rem * cold_s) / max(1, bytes_)
        return Scored(sid, last, bytes_, tokens, turns, pattern, cold_s, p_cont, p_ret,
                      e_rem, score, product)

    def observe(self, cands, now: float) -> list[Scored]:
        """Pontua a lista inteira e atualiza o rastreio de delta. Leitura pura do cofre."""
        out = [self.score_one(c, now) for c in cands]
        for s in out:
            prev = self._seen.get(s.session_id)
            mean = s.tokens if prev is None else None
            if prev is not None:
                prev_tokens, prev_mean = prev
                delta = max(0, s.tokens - prev_tokens)
                mean = delta if prev_mean <= 0 else (prev_mean + delta) / 2.0
            self._seen[s.session_id] = (s.tokens, float(mean or 0.0))
        return out

    # ------------------------------------------------------------------ decisao
    def evaluate(self, kind: str, cands, now: float, budget_bytes: int) -> dict | None:
        """Compara a vitima do LRU com a da politica nova. **Nao altera nada.**

        `kind` rotula a chamada (`vault_lru_bytes`, `vault_make_room`, `vault_ttl`,
        `vault_probe`); `cands` sao os candidatos ja' filtrados (protegidos/privados fora) e
        `budget_bytes` o teto vigente (real ou sintetico).
        Devolve o relatorio (tambem guardado em `self.last`) ou `None` se nao ha' candidato.
        """
        c = self.counters
        # t2638: prova de vida ANTES do filtro — uma varredura sem candidato tambem e'
        # avaliacao (o `quiet_s` do alerta "shadow vivo e cego" mede isto).
        c["calls"] += 1
        self._last_call_ts = float(now)
        if not cands:
            self._blocked("sem_candidato")
            return None
        c["evaluations"] += 1
        self._kinds[kind] = self._kinds.get(kind, 0) + 1
        scored = self.observe(cands, now)
        total = sum(s.bytes for s in scored)
        if budget_bytes > 0 and total <= budget_bytes:
            need = 0
        else:
            need = max(0, total - max(0, budget_bytes))
        by_lru = sorted(scored, key=lambda s: (s.last_active_at, s.session_id))
        by_value = sorted(scored, key=lambda s: (s.score, s.last_active_at, s.session_id))
        v_lru = _prefix_cover(by_lru, need)
        # t2824: a vitima NAO e' mais a gulosa por densidade (valor/byte) — e' a mochila de
        # cobertura sob o teto de sessoes do LRU (ver `select_victims`).
        sel = select_victims(scored, need, len(v_lru) if v_lru else None)
        v_value = sel["items"]
        ids_lru = {s.session_id for s in v_lru}
        ids_value = {s.session_id for s in v_value}
        protect = [s for s in v_lru if s.session_id not in ids_value]      # LRU despeja, nova guarda
        sacrifice = [s for s in v_value if s.session_id not in ids_lru]    # nova despeja, LRU guarda
        protect_s = sum(value_s(s) for s in protect)
        sacrifice_s = sum(value_s(s) for s in sacrifice)
        agree = ids_lru == ids_value
        # t2824: cobertura conta DECISAO (despejo REAL sob pressao) separada de prova de vida
        # (`calls`) — e' o insumo do alerta "sinal sem exposicao" (configured, ticks>0,
        # decisions==0 por 72 h). Avaliacao do teto SINTETICO nao e' exposicao a despejo real.
        if need <= 0:
            self._blocked("sem_pressao")
        elif kind == "vault_probe":
            self._blocked("so_probe")
        else:
            c["decisions"] += 1
            self._blocked("decidido")
        would_refuse = [s.session_id for s in by_value
                        if s.p_cont * s.p_return < self.cfg.admit_floor]
        report = {
            "kind": kind,
            "ts": round(float(now), 3),
            "candidates": len(scored),
            "bytes_total": int(total),
            "budget_bytes": int(budget_bytes),
            "need_bytes": int(need),
            "agree": agree,
            "victims_lru": [s.session_id for s in v_lru][: self.cfg.max_candidates],
            "victims_value": [s.session_id for s in v_value][: self.cfg.max_candidates],
            "protect_s": round(protect_s, 2),
            "sacrifice_s": round(sacrifice_s, 2),
            "net_s": round(protect_s - sacrifice_s, 2),
            # t2824: o objetivo novo, auditavel por varredura — valor perdido pelo LRU x pela
            # politica, metodo que decidiu e o custo do DP (garantia explicita no relatorio).
            "value_lru_s": round(float(sel["value_lru_s"]), 2),
            "value_value_s": round(float(sel["value_s"]), 2),
            "victims_value_count": len(v_value),
            "victims_lru_count": len(v_lru),
            "victims_value_bytes": int(sel["bytes"]),
            "selection": str(sel["method"]),
            "guarantee": str(sel["guarantee"]),
            # t2824: o otimo SEM o teto de sessoes do LRU — mostra o preco do criterio 1
            # ("nunca mais sessoes que o LRU") em segundos de prefill, sem mudar a decisao.
            "value_nocap_s": round(float(sel["value_nocap_s"]), 2),
            "victims_nocap_count": int(sel["count_nocap"]),
            "dp": {"unit": int(sel["unit"]), "buckets": int(sel["buckets"]),
                   "ops": int(sel["ops"]), "cap": int(sel["cap"])},
            "admit_floor": self.cfg.admit_floor,
            "would_refuse": would_refuse[:8],
            "would_refuse_n": len(would_refuse),
            "worst": by_value[0].as_dict() if by_value else None,
        }
        c["agree" if agree else "differ"] += 1
        c["victims_value"] += len(v_value)
        c["victims_lru"] += len(v_lru)
        c["protect_s"] += protect_s
        c["sacrifice_s"] += sacrifice_s
        c["would_refuse"] += len(would_refuse)
        c["sel_" + str(sel["method"])] = int(c.get("sel_" + str(sel["method"]), 0)) + 1
        self.last = report
        self._log(report, now)
        return report

    def _blocked(self, motivo: str) -> None:
        """Histograma de POR QUE a varredura nao foi um despejo real (o `blocked_by` modal)."""
        self._blocked_by[motivo] = self._blocked_by.get(motivo, 0) + 1

    def _log(self, report: dict, now: float) -> None:
        """Uma linha estruturada por varredura (rate-limited): a prova para decidir a ativacao."""
        every = self.cfg.log_every_s
        if every > 0 and (float(now) - self._last_log_ts) < every:
            return
        self._last_log_ts = float(now)
        payload = dict(report)
        payload["counters"] = {k: (round(v, 2) if isinstance(v, float) else v)
                               for k, v in self.counters.items()}
        log.info("kv_value_shadow %s", json.dumps(payload, sort_keys=True))

    # ------------------------------------------------------------------ /stats
    def quiet_s(self, now: float | None = None) -> float:
        """Segundos desde a ultima avaliacao pedida (0 avaliacoes = desde a construcao)."""
        agora = float(self.clock() if now is None else now)
        marco = self._last_call_ts or self._created_ts
        return round(max(0.0, agora - float(marco)), 1)

    def health(self) -> dict:
        """Prova de vida para o `/stats` e para as gauges `pool_shadow_*` (t2638)."""
        return {
            "enabled": True,
            "evaluations": int(self.counters["evaluations"]),
            "calls": int(self.counters["calls"]),
            "last_call_ts": float(self._last_call_ts or 0.0),
            "quiet_s": self.quiet_s(),
        }

    def exposure(self) -> dict:
        """t2824: `ticks` x `decisions` x `blocked_by` modal — o insumo do alerta
        "sinal sem exposição" (`configured=1`, `ticks>0`, `decisions==0`).

        `ticks` = varreduras PEDIDAS (`calls`, prova de vida); `decisions` = varreduras com
        pressao de espaco em caminho VIVO (o teto sintetico nao conta: nao e' exposicao real).
        """
        return {
            "ticks": int(self.counters["calls"]),
            "decisions": int(self.counters["decisions"]),
            "blocked_by": {k: int(v) for k, v in sorted(self._blocked_by.items())},
            "blocked_by_modal": _modal(self._blocked_by),
        }

    def exposure_extra(self) -> dict:
        """t2824: contadores que so' o `kv_value` tem (recusas do `admit_floor`)."""
        return {"would_refuse": int(self.counters["would_refuse"])}

    def snapshot(self) -> dict:
        c = self.counters
        return {
            "enabled": True,
            "mode": "shadow",
            "configured": True,
            "horizon_s": self.cfg.horizon_s,
            "admit_floor": self.cfg.admit_floor,
            "probe_bytes": int(self.cfg.probe_bytes),
            "evaluations": c["evaluations"],
            "calls": c["calls"],
            "kinds": dict(sorted(self._kinds.items())),
            "quiet_s": self.quiet_s(),
            "agree": c["agree"],
            "differ": c["differ"],
            "victims_lru": c["victims_lru"],
            "victims_value": c["victims_value"],
            "protect_s": round(c["protect_s"], 1),
            "sacrifice_s": round(c["sacrifice_s"], 1),
            "net_s": round(c["protect_s"] - c["sacrifice_s"], 1),
            "tracked": len(self._seen),
            # t2824: decisao sobre despejo real, recusas do `admit_floor` e o metodo de selecao
            # de vitima (o DP e' auditavel no `/stats`, nao so' no log).
            "decisions": c["decisions"],
            "would_refuse_total": c["would_refuse"],
            "selection": {k[4:]: int(v) for k, v in sorted(c.items())
                          if k.startswith("sel_" )},
            "blocked_by": {k: int(v) for k, v in sorted(self._blocked_by.items())},
            "blocked_by_modal": _modal(self._blocked_by),
            "last": self.last,
        }


def build(settings=None, clock=None) -> RetainValueShadow | None:
    """Fabrica: devolve `None` com a flag desligada (o caminho do pool nao paga nada)."""
    cfg = Config(settings)
    if not cfg.enabled:
        return None
    return RetainValueShadow(cfg, clock=clock)


def disabled_snapshot(configured: bool = False, probe_bytes: int = 0) -> dict:
    """Bloco do `/stats` com a flag OFF (ou ligada e nunca executada) — forma estavel.

    t2638: `configured` vem de `settings` (o scheduler le), NAO do objeto. Era o defeito de
    observabilidade do F-516: `{"enabled": false}` significava "nunca disparou" e a revisao
    quase concluiu "flag ausente". `probe_bytes` idem: o teto sintetico e' uma folha de
    config, existe mesmo com o objeto ainda nao construido.
    """
    return {"enabled": False, "mode": "off", "configured": bool(configured),
            "probe_bytes": max(0, int(probe_bytes or 0)), "evaluations": 0, "calls": 0,
            "kinds": {}, "quiet_s": None, "decisions": 0, "would_refuse_total": 0,
            "selection": {}, "blocked_by": {}, "blocked_by_modal": ""}
