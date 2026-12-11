"""t2724 #2 — retencao do cofre por **valor**: prefill-segundos evitados por byte.

O que a politica viva responde (t2155 + t2716): "'quando foi usado'?" (LRU) e "'esta' ativo ou
tem chance de hit?" (banda x teto de longas). O que ela **nao** responde: "quanto custa perder
este blob por byte que ele ocupa?" — um one-shot de 560 tokens e uma sessao de 500k tokens
tem o mesmo `last_active_at` e custos de perda que diferem ~900x.

A formula do dono (05/12), implementada aqui:

    score = P(volta) x (prefill_s evitado - custo de trazer de volta) / bytes

* **P(volta)** — decaimento duplo ajustado no request-log REAL do control-host (18 066 requests,
  6 049 com `sid`, 1 290 sessoes, 01/11–05/12), por banda de sessao (a mesma da prioridade da
  t2716: slot vivo / turno recente / lote) e com **meia-vida ajustada ao ritmo da propria
  sessao** (mediana dos intervalos entre turnos dela), nao uma constante global;
* **prefill_s evitado** — `tokens / prefill_tps(produto)`: a taxa e' a **medida** do produto
  (t2637: 654 tok/s no 27B da 3090, 2 106 tok/s no 35B do bloco AMD), nao um escalar unico;
* **custo de trazer de volta** — `bytes / restore_mbps` quando o frio ja' tem uma copia
  `ready` (write-through da t2716) e o `unlink` do quente e' barato; senao **prefill
  completo**. E' o que faz a sessao com copia fria pronta **perder prioridade no quente**:
  sair custa so' o promote;
* **abaixo do score minimo** (`vault.value.min_score`): `unlink` em vez de frio — o blob nao
  paga nem a copia. Substitui o limiar fixo `cold.offload_min_priority` (30 no TRT-LLM), que
  era um numero por sessao e nao olhava bytes nem taxa de prefill.

Tudo inerte com a flag desligada (`vault.value.enabled: false`, default): sem ela o cofre
continua exatamente na politica da t2716 (e essa, sem `retention`, e' o LRU da t2155).
"""
from __future__ import annotations

import math

from dataclasses import dataclass
from typing import Any

from ..kvtier_api import ACTIVE_WINDOW_S

#: Taxa de prefill medida por produto (t2637 §2, request-log do control-host, 01/11–04/12). Mapa
#: vazio/escalar 0 na config = este default. Um escalar unico erra ~2,3x para baixo no 27B e
#: ~1,4x para cima no 35B (o motivo do mapa na t2638).
DEFAULT_PREFILL_TPS: dict[str, float] = {"27b": 654.0, "35b": 2106.0}
#: Restore do snapshot v4 medido no par AMD (t2311/J1, `virtual_slots.restore_mbps`). E' o
#: custo de trazer a copia fria de volta: `bytes / (950 MB/s)`.
DEFAULT_RESTORE_MBPS = 950.0
#: P(volta) = `w_slow * 0.5**(idle/h_slow) + (1-w_slow) * 0.5**(idle/h_fast)`: **peso da
#: cauda lenta por banda**. Ajuste no request-log real do control-host (18 066 requests, 6 049 com
#: `sid`, 1 290 sessoes, 01/11–05/12; `tools/orcamento_replay.py --fit` reproduz):
#:
#: * banda 2 (**turno recente**): 0,20 — o agente que esta' trabalhando volta em segundos
#:   (p50 do intervalo 7,5 s), entao quase nao sobra cauda;
#: * banda 3 (**lote/one-shot/frio**): 0,50 — a maioria nunca volta, mas a que volta volta
#:   **depois** (cauda pesada). O replay mede isto e nao a intuicao: com ociosidade longa a
#:   banda 3 supera a 2 na probabilidade de retorno;
#: * banda 1 (**slot vivo**): 0,75 — nao e' observavel no log (o log nao tem o slot), entao
#:   recebe o maior peso de cauda por desenho: slot vivo e' conversa em uso. E' o unico
#:   discriminante de banda que o replay sustenta.
BAND_W_SLOW: dict[int, float] = {1: 0.75, 2: 0.20, 3: 0.50}
#: Meia-vida do componente rapido, em segundos, quando a sessao ainda nao tem ritmo medido
#: (primeiro turno). Com ritmo medido vale `RHYTHM_FACTOR x mediana dos intervalos dela`.
DEFAULT_HALF_FAST_S = 20.0
DEFAULT_HALF_SLOW_S = 6 * 3600.0
#: Quanto a meia-vida rapida acompanha o ritmo DA SESSAO (medido: 20 s ~ 2x a mediana global
#: de 7–10 s). Clamps: um agente que chama a cada 2 s nao vale 200 ms e um lote de hora em
#: hora nao vale 2 h.
RHYTHM_FACTOR = 2.0
HALF_FAST_MIN_S = 10.0
HALF_FAST_MAX_S = 1800.0
#: Janela em que a mediana do ritmo e' medida (ultimos N intervalos da sessao).
RHYTHM_WINDOW = 8
#: Abaixo disto o blob nao paga nem a copia fria: `unlink` em vez de demover (default 0 =
#: desligado; a config viva escolhe o numero em `vault.value.min_score`). A unidade do score
#: e' prefill-segundos esperados por BYTE: `1e-9` = **1 s de prefill por GiB** ocupado — a
#: escala util (o piso proposto em `work/t2724/config-proposta.md` sai do replay).
DEFAULT_MIN_SCORE = 0.0


def _tokens(rec: Any) -> int:
    try:
        return max(0, int(getattr(rec, "tokens", 0) or 0))
    except (TypeError, ValueError):
        return 0


def _bytes(rec: Any) -> int:
    for attr in ("v4_bytes", "tokens"):
        try:
            valor = int(getattr(rec, attr, 0) or 0)
        except (TypeError, ValueError):
            continue
        if attr == "tokens":
            return 0                     # sem tamanho medido nao ha' score por byte
        if valor > 0:
            return valor
    return 0


def cold_ready(rec: Any) -> bool:
    """A sessao ja' tem copia fria `ready`? (write-through da t2716, `vaultcold.READY`)."""
    ref = getattr(rec, "v4_cold", None)
    return isinstance(ref, dict) and str(ref.get("state") or "") == "ready"


def cold_size(rec: Any) -> int:
    ref = getattr(rec, "v4_cold", None)
    if not isinstance(ref, dict):
        return 0
    try:
        return max(0, int(ref.get("size") or ref.get("bytes") or 0))
    except (TypeError, ValueError):
        return 0


def cold_tier(rec: Any) -> int | None:
    """t2728: nivel do cofre onde a copia fria esta' (`None` = sem `tier` no ref)."""
    ref = getattr(rec, "v4_cold", None)
    if not isinstance(ref, dict) or ref.get("tier") is None:
        return None
    try:
        return int(ref["tier"])
    except (TypeError, ValueError):
        return None


def band_of(rec: Any, now: float, active_window_s: float = ACTIVE_WINDOW_S) -> int:
    """Banda da prioridade da t2716: 1 = slot vivo, 2 = turno recente, 3 = lote/one-shot."""
    if getattr(rec, "board", None) and getattr(rec, "slot", None) is not None:
        return 1
    try:
        turnos = int(getattr(rec, "dispatch_count", 0) or 0)
        ultimo = float(getattr(rec, "last_active_at", 0.0) or 0.0)
    except (TypeError, ValueError):
        return 3
    return 2 if (turnos > 0 and float(now) - ultimo <= active_window_s) else 3


def tps_for(product: str, table: dict | float | None) -> float:
    """tok/s de prefill do produto: mapa medido > escalar > default medido."""
    if isinstance(table, dict) and table:
        chave = str(product or "")
        for candidata in (chave, chave.lower(), chave.split("/")[-1]):
            valor = table.get(candidata) if candidata else None
            if isinstance(valor, (int, float)) and float(valor) > 0:
                return float(valor)
        for nome, valor in table.items():
            if nome and nome.lower() in chave.lower() and float(valor) > 0:
                return float(valor)
        return 0.0
    try:
        valor = float(table or 0.0)
    except (TypeError, ValueError):
        return 0.0
    return valor if valor > 0 else 0.0


def default_tps(product: str) -> float:
    """Taxa medida do produto no default (mapa de `DEFAULT_PREFILL_TPS`)."""
    chave = str(product or "").lower()
    for nome, valor in DEFAULT_PREFILL_TPS.items():
        if nome in chave:
            return valor
    # produto sem medida: usa o do 27B (o menor) — subestimar o custo frio e' o lado seguro
    # para a retencao (o erro oposto guardaria blob que nao se paga).
    return DEFAULT_PREFILL_TPS["27b"]


def p_return(idle_s: float, w_slow: float, half_fast_s: float,
             half_slow_s: float = DEFAULT_HALF_SLOW_S) -> float:
    """P(volta | ja' ociosa `idle_s`): mistura de dois decaimentos (rapido + cauda lenta)."""
    idle = max(0.0, float(idle_s or 0.0))
    rapido = 0.5 ** (idle / max(1e-6, float(half_fast_s)))
    lento = 0.5 ** (idle / max(1.0, float(half_slow_s)))
    peso = max(0.0, min(1.0, float(w_slow)))
    return max(0.0, min(1.0, (1.0 - peso) * rapido + peso * lento))


@dataclass
class Score:
    """Score de uma sessao candidata a sair do quente (nada aqui toca no cofre)."""
    session_id: str
    bytes: int
    tokens: int
    band: int
    prefill_s: float
    return_s: float
    benefit_s: float
    p_return: float
    half_fast_s: float
    score: float
    cold_ready: bool
    decision: str
    #: t2728: custo de **escrita** da copia fria (bytes / write_mbps do nivel) e se a
    #: demote se paga; `0.0`/True quando o custo de escrita nao esta' configurado.
    cold_write_s: float = 0.0
    cold_pays: bool = True

    def as_dict(self) -> dict:
        return {
            "session": self.session_id,
            "bytes": int(self.bytes),
            "tokens": int(self.tokens),
            "band": int(self.band),
            "prefill_s": round(self.prefill_s, 3),
            "return_s": round(self.return_s, 3),
            "benefit_s": round(self.benefit_s, 3),
            "p_return": round(self.p_return, 4),
            "half_fast_s": round(self.half_fast_s, 1),
            #: prefill-segundos esperados que a retencao compra, por byte ocupado.
            "score": float("%.9g" % self.score),
            "cold_ready": bool(self.cold_ready),
            "decision": self.decision,
            "cold_write_s": round(self.cold_write_s, 3),
            "cold_pays": bool(self.cold_pays),
        }


class ValuePolicy:
    """Calcula o valor de manter a sessao no quente e decide `keep`/`cold`/`unlink`.

    `observe(sid, now)` alimenta o **ritmo** da sessao (intervalos entre turnos); sem nenhuma
    observacao (sessao restaurada de um restart, por exemplo) a meia-vida e' a da banda.
    Nao guarda estado no cofre: quem despeja e' o `VaultMixin`, com `_evict_snapshot`.
    """

    def __init__(self, cfg: Any = None, clock=None) -> None:
        self.cfg = cfg
        self.clock = clock
        #: sid -> lista (curta) dos intervalos observados entre turnos, em segundos.
        self._gaps: dict[str, list[float]] = {}
        #: sid -> ultimo turno observado (base do proximo intervalo).
        self._last: dict[str, float] = {}
        #: t2728: ritmo recuperado do **indice duravel** (sobrevive ao restart). E' a mediana
        #: x `rhythm_factor` da sessao; vale enquanto nao houver intervalo novo medido.
        self._rhythm: dict[str, float] = {}
        #: t2728: MB/s de escrita do frio (custo da copia) e de leitura (custo de volta).
        #: Opcionais: sem provedor vale a config/medido global.
        self.write_mbps_fn = None
        self.restore_mbps_fn = None

    # -- configuracao ---------------------------------------------------
    def _get(self, nome: str, default):
        cfg = self.cfg
        if cfg is None:
            return default
        valor = getattr(cfg, nome, None)
        return default if valor is None else valor

    @property
    def enabled(self) -> bool:
        return bool(self._get("enabled", False))

    @property
    def min_score(self) -> float:
        try:
            return max(0.0, float(self._get("min_score", DEFAULT_MIN_SCORE) or 0.0))
        except (TypeError, ValueError):
            return DEFAULT_MIN_SCORE

    @property
    def restore_mbps(self) -> float:
        try:
            valor = float(self._get("restore_mbps", DEFAULT_RESTORE_MBPS) or 0.0)
        except (TypeError, ValueError):
            valor = 0.0
        return valor if valor > 0 else DEFAULT_RESTORE_MBPS

    def restore_mbps_of(self, tier: Any = None) -> float:
        """MB/s do promote **daquele nivel** (t2728): medido > config > default global.

        Voltar do SSD e voltar do tank nao custam o mesmo; o provedor e' o `ColdVault`
        (`restore_mbps(tier)`), que mede cada promocao. Sem provedor (flag off, teste) cai no
        `restore_mbps` configurado — o comportamento da t2724.
        """
        fn = self.restore_mbps_fn
        if fn is not None and tier is not None:
            try:
                medido = float(fn(int(tier)))
            except Exception:                 # noqa: BLE001 - medicao e' ganho, nao requisito
                medido = 0.0
            if medido > 0:
                return medido
        return self.restore_mbps

    @property
    def write_mbps(self) -> float:
        """MB/s da copia fria (item 4 da t2724: **custo de escrita no score**).

        `0` (default) desliga o custo de escrita: o comportamento da t2724 fica intacto.
        Com um numero (medido: SSD ~300 MB/s, tank com dados incompressiveis ~? — ver
        `ai_docs/reports/t2728/`) uma sessao cujo prefill evitado nao paga a copia sai com
        `unlink` em vez de virar copia fria.
        """
        try:
            return max(0.0, float(self._get("write_mbps", 0.0) or 0.0))
        except (TypeError, ValueError):
            return 0.0

    def cold_write_s(self, nbytes: int, tier: Any = None) -> float:
        """Segundos de escrita da copia fria de `nbytes` (0 = custo de escrita desligado)."""
        mbps = 0.0
        fn = self.write_mbps_fn
        if fn is not None and tier is not None:
            try:
                mbps = float(fn(int(tier)))
            except Exception:                 # noqa: BLE001 - medicao e' ganho
                mbps = 0.0
        if mbps <= 0:
            mbps = self.write_mbps
        if mbps <= 0 or int(nbytes) <= 0:
            return 0.0
        return int(nbytes) / (mbps * 1024 * 1024)

    @property
    def rhythm_factor(self) -> float:
        try:
            valor = float(self._get("rhythm_factor", RHYTHM_FACTOR) or 0.0)
        except (TypeError, ValueError):
            valor = 0.0
        return valor if valor > 0 else RHYTHM_FACTOR

    @property
    def half_slow_s(self) -> float:
        try:
            valor = float(self._get("half_slow_s", DEFAULT_HALF_SLOW_S) or 0.0)
        except (TypeError, ValueError):
            valor = 0.0
        return valor if valor > 0 else DEFAULT_HALF_SLOW_S

    def tps(self, product: str) -> float:
        """tok/s de prefill do produto: config (`vault.value.prefill_tps`) > default medido."""
        valor = tps_for(product, self._get("prefill_tps", None))
        return valor if valor > 0 else default_tps(product)

    # -- ritmo da sessao ------------------------------------------------
    def observe(self, session_id: str, now: float) -> float | None:
        """Registra um turno e devolve o intervalo desde o anterior (None no primeiro)."""
        sid = str(session_id or "")
        if not sid:
            return None
        agora = float(now)
        anterior = self._last.get(sid)
        self._last[sid] = agora
        if anterior is None:
            return None
        gap = max(0.0, agora - float(anterior))
        fila = self._gaps.setdefault(sid, [])
        fila.append(gap)
        if len(fila) > RHYTHM_WINDOW:
            del fila[0:len(fila) - RHYTHM_WINDOW]
        return gap

    def forget(self, session_id: str) -> None:
        """A sessao saiu do cofre: o ritmo dela nao serve mais."""
        sid = str(session_id or "")
        self._gaps.pop(sid, None)
        self._last.pop(sid, None)

    def half_fast_s(self, session_id: str) -> float:
        """Meia-vida do componente rapido: `factor x` a mediana dos intervalos DA sessao."""
        sid = str(session_id or "")
        gaps = self._gaps.get(sid) or []
        if not gaps:
            # t2728: ritmo recuperado do indice duravel (o restart nao zera a cadencia).
            guardado = self._rhythm.get(sid)
            if guardado and guardado > 0:
                return min(HALF_FAST_MAX_S, max(HALF_FAST_MIN_S, float(guardado)))
            return DEFAULT_HALF_FAST_S
        ordenado = sorted(gaps)
        n = len(ordenado)
        mediana = ordenado[n // 2] if n % 2 else 0.5 * (ordenado[n // 2 - 1] + ordenado[n // 2])
        return min(HALF_FAST_MAX_S, max(HALF_FAST_MIN_S, self.rhythm_factor * mediana))

    def adopt(self, session_id: str, half_fast_s: Any) -> bool:
        """t2728: adota o ritmo guardado no indice para uma sessao recuperada no boot.

        Nao sobrescreve um ritmo ja' medido nesta execucao (intervalos reais valem mais que
        o que veio do disco). Nunca levanta: indice e' otimizacao.
        """
        sid = str(session_id or "")
        try:
            valor = float(half_fast_s or 0.0)
        except (TypeError, ValueError):
            return False
        if not sid or valor <= 0 or self._gaps.get(sid):
            return False
        self._rhythm[sid] = min(HALF_FAST_MAX_S, max(HALF_FAST_MIN_S, valor))
        return True

    def rhythm_of(self, session_id: str) -> float:
        """Meia-vida rapida a PERSISTIR no indice (0 = nada medido ainda)."""
        sid = str(session_id or "")
        if not self._gaps.get(sid):
            return float(self._rhythm.get(sid, 0.0) or 0.0)
        return float(self.half_fast_s(sid))

    # -- score ----------------------------------------------------------
    def score(self, rec: Any, now: float, *, cold_cfg: Any = None) -> Score:
        """Score de uma sessao. `rec` e' duck-typed: `SessionRecord` serve."""
        sid = str(getattr(rec, "session_id", "") or "")
        produto = str(getattr(rec, "product", "") or "")
        tokens = _tokens(rec)
        nbytes = _bytes(rec)
        pronto = cold_ready(rec)
        tamanho_frio = cold_size(rec) if pronto else 0
        if nbytes <= 0 and tamanho_frio > 0:
            nbytes = tamanho_frio
        if not pronto and nbytes <= 0 and tokens <= 0:
            # nada medido: sem byte nao ha' score por byte; trata como valor minimo.
            return Score(sid, max(0, nbytes), tokens, band_of(rec, now), 0.0, 0.0, 0.0,
                         0.0, DEFAULT_HALF_FAST_S, 0.0, pronto, "unlink")
        tps = self.tps(produto)
        prefill_s = (tokens / tps) if (tokens > 0 and tps > 0) else 0.0
        banda = band_of(rec, now)
        # Custo de trazer a sessao de volta **da copia fria**. Sem copia pronta nao ha' o que
        # trazer: a volta custa o prefill inteiro, que e' exatamente o que a retencao evita —
        # por isso o desconto e' ZERO (e o score e' o prefill cheio). Com a copia `ready`
        # (write-through) sair e' barato: so' o promote, e o score cai na proporcao.
        # t2728: a taxa e' a do **nivel** onde a copia esta' (SSD x tank), medida pelo cofre.
        tier = cold_tier(rec) if pronto else None
        restore = self.restore_mbps_of(tier)
        volta_s = (max(0, nbytes) / (restore * 1024 * 1024)) if (pronto and nbytes) else 0.0
        beneficio = max(0.0, prefill_s - volta_s)
        meia = self.half_fast_s(sid)
        ociosa = float(now) - float(getattr(rec, "last_active_at", 0.0) or 0.0)
        p_volta = p_return(max(0.0, ociosa), BAND_W_SLOW.get(banda, BAND_W_SLOW[3]),
                           meia, self.half_slow_s)
        score = (p_volta * beneficio) / float(max(1, nbytes)) if nbytes > 0 else 0.0
        # t2728 (sugestao #1 da t2724): o custo de ESCREVER a copia fria entra na decisao.
        # Demover so' se paga quando o prefill que a copia evita cobre a propria copia (e o
        # retorno). Com `write_mbps: 0` (default) o custo e' zero e a decisao e' a da t2724.
        escrita_s = self.cold_write_s(nbytes, tier)
        paga = True if escrita_s <= 0 else bool(beneficio > escrita_s)
        # Duas recusas levam ao `unlink`: abaixo do `min_score` (t2724) e "a copia fria nao se
        # paga" (t2728). Fora delas a sessao e' `keep` no quente e, quando o teto aperta,
        # desce ao frio (`_vault_value_evict`).
        decisao = "keep" if (score >= self.min_score and paga) else "unlink"
        return Score(sid, max(0, nbytes), tokens, banda, prefill_s, volta_s, beneficio,
                     p_volta, meia, score, pronto, decisao, escrita_s, paga)

    def order_key(self, rec: Any, now: float) -> tuple:
        """Chave de despejo: **primeiro quem vale menos**; a recencia e' so' desempate.

        Substitui `(last_active_at, session_id)` do LRU e a chave por banda da t2716 quando
        `vault.value.enabled`. Sessao sem snapshot medido cai no fim da fila (nada a liberar
        em bytes) e a protegida ja' foi filtrada pelo chamador.
        """
        c = self.score(rec, now)
        return (c.score, c.p_return, float(getattr(rec, "last_active_at", 0.0) or 0.0),
                str(getattr(rec, "session_id", "") or ""))

    def snapshot(self, now: float | None = None) -> dict:
        """Bloco do `/stats` (`vault.value`): a politica e o que ela decidiria agora."""
        agora = float(self.clock() if (now is None and self.clock is not None) else
                      (now if now is not None else 0.0))
        return {
            "enabled": bool(self.enabled),
            "min_score": self.min_score,
            "rhythm_factor": self.rhythm_factor,
            "half_slow_s": self.half_slow_s,
            "restore_mbps": self.restore_mbps,
            "prefill_tps": dict(DEFAULT_PREFILL_TPS),
            "band_w_slow": {str(k): v for k, v in sorted(BAND_W_SLOW.items())},
            "tracked": len(self._gaps),
            # t2728: custo de escrita no score e ritmo persistido no indice duravel.
            "write_mbps": round(self.write_mbps, 1),
            "rhythm_persisted": len(self._rhythm),
            "ts": round(agora, 3),
        }


def build(cfg: Any = None, clock=None) -> ValuePolicy | None:
    """Fabrica: `None` com a flag desligada (o caminho do cofre nao paga nada)."""
    policy = ValuePolicy(cfg, clock=clock)
    return policy if policy.enabled else None


def disabled_snapshot(configured: bool = False) -> dict:
    """Bloco do `/stats` com a flag OFF — forma estavel (`enabled` falso, resto zerado)."""
    return {"enabled": False, "configured": bool(configured), "min_score": 0.0,
            "tracked": 0, "prefill_tps": {}, "band_w_slow": {},
            # t2728: custo de escrita/ritmo persistido (forma estavel com a flag OFF).
            "write_mbps": 0.0, "rhythm_persisted": 0}


def score_fn(policy: "ValuePolicy | None"):
    """t2728: `score_fn(rec, now) -> float` para a **descida entre niveis** da cascata.

    `None` quando a politica esta' desligada (o `ColdVault` cai na prioridade da t2716).
    """
    if policy is None:
        return None

    def _fn(rec: Any, now: float) -> float:
        return float(policy.score(rec, now).score)

    return _fn


def isfinite_positive(valor: Any) -> bool:
    """Utilidade da validacao de config: numero finito > 0."""
    return (isinstance(valor, (int, float)) and not isinstance(valor, bool)
            and math.isfinite(float(valor)) and float(valor) > 0)
