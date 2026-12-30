"""Politica pura do teto de prompt no lote misto e meta de ITL (`/pd`).

Porte fiel de `tools/pool-contrato/pool_contrato/politica_itl.py` (a fonte de
verdade do contrato): CPU puro, sem I/O e sem dependencias novas. O contrato
com a engine e' o endpoint por processo `GET/POST /pd`:

* `GET /pd` devolve `effective_prompt_cap`, `boot_id`, `n_decoding`,
  `n_prompting`, `oldest_prompt_wait_ms`, `itl_p50_ms`, `itl_p99_ms`,
  `itl_samples`, `itl_window_ms` (`null` sem amostra).
* `POST /pd` e' aplicado entre iteracoes; o proxy usa `mode="static"`,
  `share=0` inteiro (ou o share configurado por classe, 0..95) e `max_prompt_tok`
  (`0` = sem teto).
* Piso de `max_prompt_tok` nao-zero: `n_ubatch // 4` (minimo 1).
* `501` = engine sem suporte => a politica nao faz nada.
* Reinicio da engine muda `boot_id` => o proxy reaplica o teto.
* `max_prompt_tok` so' age em lote misto (sem ninguem gerando, o prompt usa o
  lote cheio) e prompt indivisivel (`can_split` falso) entra inteiro; por isso
  a decisao usa `effective_prompt_cap` como valor real e nunca promete ITL que
  o teto nao pode garantir. Na hibrida Strata a mesma grandeza e'
  `--prefill-yield-tokens`, arredondada pela grade de chunks: vale o
  `effective_prompt_cap`, nao o pedido.

Decisao (`decide_pd` / `decide_http`):

* classe `interativo` persegue `alvo_interativo_ms`; classe `lote` persegue
  `alvo_lote_ms` (metas declaradas, nao medidas);
* realimentacao pelo ITL observado (p99, ou p50 se faltar) com histerese:
  faixa morta `alvo * (1 +/- histerese)` e mudanca relativa minima de teto;
* limites: `0` (sem teto) ou `[piso, max]`, com `piso = max(1, n_ubatch // 4)`
  e `max` dado pelo espaco `n_batch - n_decoding` (ou `max_prompt_tok` da
  configuracao);
* sem medida valida: fallback seguro (interativo no piso; lote em um ubatch),
  nunca 0 silencioso quando ha decode;
* sem inanicao do prefill: se o prompt mais velho espera `prazo_prompt_ms` ou
  mais, o teto vai a `0` (sem teto) ate ele andar, mesmo com ITL acima da meta;
* sem decode (ou sem espaco no lote) o teto vai a `0`.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass

CONTRATO = "politica_itl"
CLASSES = ("interativo", "lote")
PISO_UBATCH_DIV = 4          # contrato com a frente fork: piso = n_ubatch // 4
MODO_POST = "static"         # POST /pd: proxy so' altera max_prompt_tok
SHARE_POST = 0              # POST /pd: share inteiro default 0; configuravel 0..95


@dataclass(frozen=True)
class ConfigItl:
    """Metas e histerese declaradas (nao sao medicoes)."""
    alvo_interativo_ms: float = 150.0
    alvo_lote_ms: float = 500.0
    histerese: float = 0.25           # faixa morta +-25% em torno da meta
    passo_desce: float = 0.75         # multiplicador do teto ao reduzir
    passo_sobe: float = 1.25          # multiplicador do teto ao aumentar
    delta_min_rel: float = 0.10       # mudanca relativa minima de teto
    prazo_prompt_ms: float = 2000.0   # espera maxima do prompt mais velho
    max_prompt_tok: int = 0           # 0 = so' limitado pelo espaco do lote

    def __post_init__(self) -> None:
        if self.alvo_interativo_ms <= 0 or self.alvo_lote_ms <= 0:
            raise ValueError("metas de ITL tem de ser > 0")
        if not 0.0 <= float(self.histerese) < 1.0:
            raise ValueError("histerese tem de estar em [0, 1)")
        if not 0.0 < float(self.passo_desce) < 1.0:
            raise ValueError("passo_desce tem de estar em (0, 1)")
        if float(self.passo_sobe) <= 1.0:
            raise ValueError("passo_sobe tem de ser > 1")
        if not 0.0 <= float(self.delta_min_rel) < 1.0:
            raise ValueError("delta_min_rel tem de estar em [0, 1)")
        if float(self.prazo_prompt_ms) <= 0:
            raise ValueError("prazo_prompt_ms tem de ser > 0")
        if isinstance(self.max_prompt_tok, bool) or int(self.max_prompt_tok) < 0:
            raise ValueError("max_prompt_tok nao pode ser negativo")


CONFIG_PADRAO = ConfigItl()


def _piso(n_ubatch: int) -> int:
    return max(1, int(n_ubatch) // PISO_UBATCH_DIV)


def _float_opcional(valor) -> float | None:
    if valor is None:
        return None
    if isinstance(valor, bool) or not isinstance(valor, (int, float)):
        raise TypeError("medida tem de ser numero ou null")
    v = float(valor)
    if not math.isfinite(v) or v < 0.0:
        raise ValueError("medida invalida")
    return v


def _inteiro(valor, minimo: int = 0) -> int:
    if isinstance(valor, bool) or not isinstance(valor, int):
        raise TypeError("campo inteiro")
    if valor < minimo:
        raise ValueError("inteiro fora da faixa")
    return valor


@dataclass(frozen=True)
class LeituraPd:
    """Resposta de `GET /pd` (contrato fork), ja' validada."""
    effective_prompt_cap: int
    boot_id: str
    n_decoding: int
    n_prompting: int
    oldest_prompt_wait_ms: float
    itl_p50_ms: float | None
    itl_p99_ms: float | None
    itl_samples: int
    itl_window_ms: float | None

    def medida_ms(self) -> float | None:
        """ITL observado valido: p99, ou p50; `None` sem amostra real."""
        if int(self.itl_samples) <= 0 or self.itl_window_ms is None:
            return None
        for v in (self.itl_p99_ms, self.itl_p50_ms):
            if v is not None and float(v) > 0.0:
                return float(v)
        return None

    @classmethod
    def de_dict(cls, doc) -> "LeituraPd | None":
        if not isinstance(doc, dict):
            return None
        try:
            cap = _inteiro(doc["effective_prompt_cap"])
            boot = doc["boot_id"]
            n_dec = _inteiro(doc["n_decoding"])
            n_pro = _inteiro(doc["n_prompting"])
            espera_val = doc["oldest_prompt_wait_ms"]
            if isinstance(espera_val, bool) or not isinstance(espera_val, (int, float)):
                return None
            espera = float(espera_val)
            if not math.isfinite(espera) or espera < 0.0:
                return None
            p50 = _float_opcional(doc.get("itl_p50_ms"))
            p99 = _float_opcional(doc.get("itl_p99_ms"))
            amostras = _inteiro(doc.get("itl_samples", 0))
            janela = _float_opcional(doc.get("itl_window_ms"))
        except (KeyError, TypeError, ValueError):
            return None
        if not isinstance(boot, str) or not boot:
            return None
        return cls(cap, boot, n_dec, n_pro, espera, p50, p99, amostras, janela)


@dataclass(frozen=True)
class DecisaoPd:
    """Saida da politica: valor desejado, se deve POSTar e por que."""
    max_prompt_tok: int        # 0 = sem teto
    alvo_itl_ms: float
    aplicar: bool
    motivo: str
    itl_ms: float | None = None
    boot_id: str | None = None
    piso_tok: int = 0
    teto_tok: int = 0          # espaco de prompt disponivel (n_batch - n_decoding)


def corpo_post(max_prompt_tok: int, share: float = SHARE_POST) -> dict:
    """Corpo de `POST /pd`: mode=static, share inteiro (0..95), teto.

    A engine exige `share` inteiro (`400: error: share deve ser inteiro`); o
    contrato aceita numeros inteiros ou fracionarios e arredonda para int.
    """
    if isinstance(max_prompt_tok, bool):
        raise ValueError("max_prompt_tok invalido")
    tok = int(max_prompt_tok)
    if tok < 0 or tok != max_prompt_tok:
        raise ValueError("max_prompt_tok tem de ser inteiro >= 0")
    if isinstance(share, bool) or not isinstance(share, (int, float)):
        raise ValueError("share invalido")
    shf = float(share)
    if not math.isfinite(shf) or shf < 0.0 or shf > 95.0:
        raise ValueError("share tem de estar em 0..95")
    sh = int(round(shf))
    return {"mode": MODO_POST, "share": sh, "max_prompt_tok": tok}


def _alvo(classe: str, cfg: ConfigItl) -> float:
    if classe not in CLASSES:
        raise ValueError(f"classe desconhecida: {classe!r}")
    return cfg.alvo_interativo_ms if classe == "interativo" else cfg.alvo_lote_ms


def _normaliza_cap(cand: int, room: int, piso: int, cfg: ConfigItl) -> int:
    """0 = sem teto; nao-zero fica em [piso, max] e abaixo de `room`."""
    if cand <= 0:
        return 0
    cand = max(piso, int(cand))
    if cfg.max_prompt_tok > 0 and cfg.max_prompt_tok < room:
        return min(cand, int(cfg.max_prompt_tok))
    if cand >= room:
        return 0
    return cand


def _fallback(classe: str, room: int, piso: int, n_ubatch: int, cfg: ConfigItl) -> int:
    if classe == "interativo":
        return _normaliza_cap(piso, room, piso, cfg)
    return _normaliza_cap(max(piso, min(room, int(n_ubatch))), room, piso, cfg)


def _mudanca_relevante(atual: int, novo: int, room: int, delta_rel: float) -> bool:
    if novo == atual:
        return False
    if atual == 0:
        return room > 0 and (room - novo) / max(1, room) >= delta_rel
    if novo == 0:
        return (room - atual) / max(1, atual) >= delta_rel
    return abs(novo - atual) / max(1, atual) >= delta_rel


def _no_op(alvo: float, piso: int, motivo: str) -> DecisaoPd:
    return DecisaoPd(0, alvo, False, motivo, None, None, piso, 0)


def decide_pd(leitura: LeituraPd | None, *, n_batch: int = 2048, n_ubatch: int = 512,
              classe: str = "interativo", cfg: ConfigItl = CONFIG_PADRAO,
              boot_id_anterior: str | None = None) -> DecisaoPd:
    """Decide o teto de prompt do lote misto a partir de uma leitura de /pd."""
    alvo = _alvo(classe, cfg)
    if int(n_batch) < 1 or int(n_ubatch) < 1:
        raise ValueError("n_batch e n_ubatch tem de ser >= 1")
    n_batch, n_ubatch = int(n_batch), int(n_ubatch)
    piso = _piso(n_ubatch)
    if leitura is None:
        return _no_op(alvo, piso, "sem_suporte")
    if cfg.max_prompt_tok > 0 and cfg.max_prompt_tok < piso:
        raise ValueError("max_prompt_tok menor que o piso n_ubatch // 4")

    room = max(0, n_batch - max(0, int(leitura.n_decoding)))
    medida = leitura.medida_ms()

    if leitura.n_decoding <= 0 or room <= 0:
        desejado = 0
        motivo = "sem_lote_misto"
        cap_norm = int(leitura.effective_prompt_cap)
    else:
        cap_eff = max(0, int(leitura.effective_prompt_cap))
        cap_norm = 0 if cap_eff >= room else cap_eff
        if leitura.n_prompting > 0 and leitura.oldest_prompt_wait_ms >= cfg.prazo_prompt_ms:
            desejado = 0
            motivo = "anti_inanicao"
        elif medida is None:
            desejado = _fallback(classe, room, piso, n_ubatch, cfg)
            motivo = "medida_ausente_fallback"
        else:
            baixo = alvo * (1.0 - float(cfg.histerese))
            alto = alvo * (1.0 + float(cfg.histerese))
            if medida > alto:
                ref = room if cap_norm == 0 else cap_norm
                cand = int(math.floor(ref * float(cfg.passo_desce)))
                if cand >= ref and ref > 1:
                    cand = ref - 1
                desejado = _normaliza_cap(max(piso, cand), room, piso, cfg)
                motivo = "acima_alvo"
            elif medida < baixo:
                if cap_norm == 0:
                    desejado = 0
                    motivo = "sem_teto_no_alvo"
                else:
                    cand = int(math.ceil(cap_norm * float(cfg.passo_sobe)))
                    desejado = _normaliza_cap(max(piso, cand), room, piso, cfg)
                    motivo = "abaixo_alvo"
            else:
                desejado = cap_norm
                motivo = "faixa_morta"
            if desejado != cap_norm and not _mudanca_relevante(
                    cap_norm, desejado, room, float(cfg.delta_min_rel)):
                desejado = cap_norm
                motivo = "delta_abaixo_min"
            if motivo == "acima_alvo" and desejado == cap_norm == piso:
                motivo = "limite_piso"

    boot_novo = (boot_id_anterior is not None
                 and str(leitura.boot_id) != str(boot_id_anterior))
    aplicar = (desejado != cap_norm) or boot_novo
    if motivo == "faixa_morta" and not aplicar:
        motivo = "sem_mudanca"
    return DecisaoPd(desejado, alvo, aplicar, motivo, medida, leitura.boot_id,
                     piso, room)


def decide_http(status: int, corpo=None, *, n_batch: int = 2048,
                n_ubatch: int = 512, classe: str = "interativo",
                cfg: ConfigItl = CONFIG_PADRAO,
                boot_id_anterior: str | None = None) -> DecisaoPd:
    """Decide a partir da resposta HTTP de `GET /pd` (501 = sem suporte)."""
    alvo = _alvo(classe, cfg)
    if int(n_batch) < 1 or int(n_ubatch) < 1:
        raise ValueError("n_batch e n_ubatch tem de ser >= 1")
    piso = _piso(n_ubatch)
    if status == 501:
        return _no_op(alvo, piso, "sem_suporte")
    if status != 200:
        return _no_op(alvo, piso, f"http_{int(status)}")
    if isinstance(corpo, (str, bytes, bytearray)):
        try:
            corpo = json.loads(corpo)
        except (ValueError, TypeError):
            return _no_op(alvo, piso, "resposta_invalida")
    leitura = LeituraPd.de_dict(corpo)
    if leitura is None:
        return _no_op(alvo, piso, "resposta_invalida")
    return decide_pd(leitura, n_batch=n_batch, n_ubatch=n_ubatch,
                     classe=classe, cfg=cfg, boot_id_anterior=boot_id_anterior)


@dataclass(frozen=True)
class PoliticaItl:
    cfg: ConfigItl = CONFIG_PADRAO

    def decide(self, leitura: LeituraPd | None, **kw) -> DecisaoPd:
        kw.setdefault("cfg", self.cfg)
        return decide_pd(leitura, **kw)

    def decide_http(self, status: int, corpo=None, **kw) -> DecisaoPd:
        kw.setdefault("cfg", self.cfg)
        return decide_http(status, corpo, **kw)


# ------------------------------------------------------------------ contrato

@dataclass(frozen=True)
class Achado:
    """Uma violacao do contrato: onde, esperado e obtido."""
    contrato: str
    onde: str
    esperado: str
    obtido: object = None


def _checa(out: list, cond: bool, contrato: str, onde: str, esperado: str, obtido) -> None:
    if not cond:
        out.append(Achado(contrato, onde, esperado, str(obtido)[:200]))


def _leitura(**kw) -> LeituraPd:
    base = dict(
        effective_prompt_cap=256, boot_id="b1", n_decoding=2, n_prompting=1,
        oldest_prompt_wait_ms=0.0, itl_p50_ms=50.0, itl_p99_ms=100.0,
        itl_samples=64, itl_window_ms=1000.0,
    )
    return LeituraPd(**{**base, **kw})


def _chama(out: list, onde: str, fn, *args, **kw):
    try:
        return fn(*args, **kw)
    except Exception as exc:  # noqa: BLE001 - contrato fail-closed
        out.append(Achado(CONTRATO, onde, "decisao sem excecao",
                          f"{type(exc).__name__}: {exc}"[:200]))
        return None


def contrato_itl(politica: object = None) -> list[Achado]:
    """Invariantes da politica; lista vazia = conforme."""
    out: list[Achado] = []
    if politica is None:
        politica = PoliticaItl()
    cfg = getattr(politica, "cfg", CONFIG_PADRAO)
    piso = _piso(512)
    room = 2048 - 2

    # 1. 501 = engine sem suporte: nenhuma acao
    r = _chama(out, "engine 501", politica.decide_http, 501, None,
               n_batch=2048, n_ubatch=512, classe="interativo")
    _checa(out, r is not None and r.aplicar is False and r.motivo == "sem_suporte",
           CONTRATO, "engine 501", "no-op (aplicar=False, motivo=sem_suporte)",
           None if r is None else (r.aplicar, r.motivo, r.max_prompt_tok))

    # 2. falta de medida => fallback seguro nao-zero dentro dos limites
    sem = dict(effective_prompt_cap=0, itl_samples=0, itl_p50_ms=None,
               itl_p99_ms=None, itl_window_ms=None)
    r = _chama(out, "medida ausente (interativo)", politica.decide,
               _leitura(**sem), n_batch=2048, n_ubatch=512, classe="interativo")
    _checa(out, r is not None and piso <= r.max_prompt_tok < room,
           CONTRATO, "medida ausente (interativo)",
           f"teto no-zero em [{piso}, {room - 1}]",
           None if r is None else (r.max_prompt_tok, r.aplicar, r.motivo))
    r = _chama(out, "medida ausente (lote)", politica.decide,
               _leitura(**sem), n_batch=2048, n_ubatch=512, classe="lote")
    _checa(out, r is not None and piso <= r.max_prompt_tok < room,
           CONTRATO, "medida ausente (lote)",
           f"teto no-zero em [{piso}, {room - 1}]",
           None if r is None else (r.max_prompt_tok, r.aplicar, r.motivo))

    # 3. histerese: ruido dentro da faixa morta nao muda o teto
    alvo = cfg.alvo_interativo_ms
    vals = [alvo * 0.85, alvo * 1.18, alvo * 0.80, alvo * 1.20]
    obtidos = []
    for v in vals:
        r = _chama(out, "histerese na faixa morta", politica.decide,
                   _leitura(effective_prompt_cap=256, itl_p50_ms=v * 0.5,
                            itl_p99_ms=v, itl_samples=64, itl_window_ms=1000.0),
                   n_batch=2048, n_ubatch=512, classe="interativo",
                   boot_id_anterior="b1")
        obtidos.append(None if r is None else (r.max_prompt_tok, r.aplicar))
    _checa(out, all(x == (256, False) for x in obtidos),
           CONTRATO, "histerese na faixa morta",
           "mantem 256 sem POST em toda a faixa", obtidos)

    # 4. limites: 0 ou [piso, max]; sem decode => 0
    for n_batch, n_ubatch in ((2048, 512), (4096, 1024), (1024, 256)):
        piso_c = _piso(n_ubatch)
        room_c = n_batch - 2
        for itl in (alvo * 5.0, alvo * 0.1, alvo):
            for cap_eff in (0, piso_c, piso_c + 128):
                if cap_eff >= room_c:
                    continue
                r = _chama(out, "limites", politica.decide,
                           _leitura(effective_prompt_cap=cap_eff,
                                    itl_p99_ms=itl, itl_p50_ms=itl * 0.5),
                           n_batch=n_batch, n_ubatch=n_ubatch,
                           classe="interativo", boot_id_anterior="b1")
                ok = (r is not None and (
                    r.max_prompt_tok == 0
                    or (piso_c <= r.max_prompt_tok < room_c
                        and (cfg.max_prompt_tok <= 0
                             or r.max_prompt_tok <= cfg.max_prompt_tok))))
                _checa(out, ok, CONTRATO,
                       f"limites n_batch={n_batch} n_ubatch={n_ubatch}",
                       f"0 ou [{piso_c}, {room_c - 1}]",
                       None if r is None else r.max_prompt_tok)
    r = _chama(out, "sem decode", politica.decide,
               _leitura(n_decoding=0, effective_prompt_cap=256,
                        itl_p99_ms=alvo * 3.0),
               n_batch=2048, n_ubatch=512, classe="interativo",
               boot_id_anterior="b1")
    _checa(out, r is not None and r.max_prompt_tok == 0,
           CONTRATO, "sem decode", "teto 0 (sem lote misto)",
           None if r is None else (r.max_prompt_tok, r.motivo))

    # 5. anti-inanicao: prompt velho demais => sem teto, mesmo com ITL alto
    r = _chama(out, "prompt esperando alem do prazo", politica.decide,
               _leitura(effective_prompt_cap=256, itl_p99_ms=alvo * 3.0,
                        n_prompting=1, oldest_prompt_wait_ms=60000.0),
               n_batch=2048, n_ubatch=512, classe="interativo",
               boot_id_anterior="b1")
    _checa(out, r is not None and r.max_prompt_tok == 0 and r.aplicar,
           CONTRATO, "prompt esperando alem do prazo",
           "teto 0 (sem teto) para o prompt andar",
           None if r is None else (r.max_prompt_tok, r.motivo))

    # 6. boot_id novo => reaplicar mesmo se o valor desejado ja' e' o efetivo
    r = _chama(out, "boot_id novo", politica.decide,
               _leitura(**{**sem, "effective_prompt_cap": piso, "boot_id": "b2"}),
               n_batch=2048, n_ubatch=512, classe="interativo",
               boot_id_anterior="b1")
    _checa(out, r is not None and r.max_prompt_tok == piso and r.aplicar is True,
           CONTRATO, "boot_id novo", "reaplica o teto no piso",
           None if r is None else (r.max_prompt_tok, r.aplicar, r.motivo))
    r = _chama(out, "boot_id igual", politica.decide,
               _leitura(**{**sem, "effective_prompt_cap": piso, "boot_id": "b1"}),
               n_batch=2048, n_ubatch=512, classe="interativo",
               boot_id_anterior="b1")
    _checa(out, r is not None and r.aplicar is False,
           CONTRATO, "boot_id igual", "nao reposta sem mudanca",
           None if r is None else (r.max_prompt_tok, r.aplicar, r.motivo))

    # 7. effective_prompt_cap e' o valor real (Strata arredonda por grade)
    r = _chama(out, "effective_prompt_cap como valor real", politica.decide,
               _leitura(effective_prompt_cap=384, itl_p99_ms=alvo,
                        itl_p50_ms=alvo * 0.5),
               n_batch=2048, n_ubatch=512, classe="interativo",
               boot_id_anterior="b1")
    _checa(out, r is not None and r.max_prompt_tok == 384 and r.aplicar is False,
           CONTRATO, "effective_prompt_cap como valor real",
           "mantem 384 (valor efetivo) sem POST",
           None if r is None else (r.max_prompt_tok, r.aplicar, r.motivo))

    return out
