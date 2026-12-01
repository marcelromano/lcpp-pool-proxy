"""t2401 item 3 — detector de canario G4b **sem exposicao**.

O problema medido na t2383: o canario `virtual_slots` (G4b) ficou 27 h ligado, 16 h 37 min
fora da janela excluida, e **0 sessoes** passaram por ele — os criterios de aceitacao
("0 regressao de KV na 4a sessao") estavam satisfeitos por vacuidade e o `/metrics` nao
dizia isso em lugar nenhum. Operar assim e' caro: o canario pode ficar semanas "verde" sem
nunca ter sido exercitado.

Este modulo transforma "verde por vacuidade" em **numero**: com a flag ligada, ele conta os
segundos desde a ultima vez que a politica virtual **agiu** (park, restore, recusa ou
falha de park) e, ao cruzar o limiar (`POOL_CANARY_UNEXPOSED_S`, default 15 min), pede um
`WARNING` no journal (uma vez por hora, para nao inundar) + a gauge
`pool_canary_unexposed_seconds` no `/metrics`.

Puro e com relogio injetado (`now`), sem I/O e sem task propria: quem amostra e' o laco de
saude do `App` (`_tick_canary`), que ja roda a cada `health_interval_s`.

Definicao de "sessao exercitada" (deliberadamente estreita): a politica virtual executou
algo — `parks`, `restores`, `park_failures` ou `refused` mudaram. Um turno servido no
caminho normal (sessao residente, nenhum despejo) **nao** conta: e' justamente o regime em
que o canario fica verde sem testar nada. Tambem nao conta `mark_resident`: toda sessao que
entra no escopo vira residente, inclusive a primeira, com `np` slots ociosos.
"""
from __future__ import annotations

import os

#: Segundos sem exercicio que disparam o aviso (15 min: um turno do 35B pode levar minutos).
DEFAULT_THRESHOLD_S = 900.0
#: Intervalo minimo entre dois avisos do MESMO jejum (nao inunda o journal).
DEFAULT_WARN_INTERVAL_S = 3600.0
THRESHOLD_ENV = "POOL_CANARY_UNEXPOSED_S"
#: Contadores da politica que significam "o canario trabalhou" (ver docstring).
EXERCISE_KEYS = ("parks", "restores", "park_failures", "refused")


def threshold_from_env(default: float = DEFAULT_THRESHOLD_S) -> float:
    raw = os.environ.get(THRESHOLD_ENV, "").strip()
    try:
        value = float(raw)
    except ValueError:
        return default
    return value if value > 0 else default


class CanaryExposure:
    """Mede o jejum de exercicio do canario. Uma instancia por processo."""

    def __init__(self, threshold_s: float = DEFAULT_THRESHOLD_S,
                 warn_interval_s: float = DEFAULT_WARN_INTERVAL_S) -> None:
        self.threshold_s = max(1.0, float(threshold_s))
        self.warn_interval_s = max(1.0, float(warn_interval_s))
        self._enabled = False
        self._started_at: float | None = None
        self._last_exercise: float | None = None
        self._last_warn: float | None = None
        self._total = 0
        self._counters: dict[str, int] = {}
        self.warnings = 0

    # -- estado --------------------------------------------------------
    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def exercises(self) -> int:
        return self._total

    def unexposed_s(self, now: float) -> float:
        """Segundos sem exercicio (conta do inicio da janela quando nunca houve exercicio)."""
        if not self._enabled:
            return 0.0
        ref = self._last_exercise if self._last_exercise is not None else self._started_at
        if ref is None:
            return 0.0
        return max(0.0, float(now) - ref)

    # -- amostragem ----------------------------------------------------
    def sample(self, now: float, *, enabled: bool, counters: dict[str, int] | None = None) -> dict:
        """Atualiza o jejum. Devolve o retrato da amostra (para gauge/log do chamador).

        `counters` = contadores da politica (`parks`/`restores`/`park_failures`/`refused`,
        opcionalmente com chaves extras — so as de `EXERCISE_KEYS` contam).
        """
        now = float(now)
        counters = {k: int(counters.get(k, 0) or 0) for k in EXERCISE_KEYS} if counters else {}
        total = sum(counters.values())
        if not enabled:
            if self._enabled:
                # Transicao ligado->desligado: zera o jejum (o relogio da proxima janela
                # comeca quando a flag voltar, nao em cima do tempo desligado).
                self._enabled = False
            self._started_at = None
            self._last_exercise = None
            self._last_warn = None
            self._total = 0
            self._counters = {}
            return {"enabled": False, "unexposed_s": 0.0, "exercises": 0,
                    "threshold_s": self.threshold_s, "warn": False, "since_s": 0.0}
        if not self._enabled:
            # Transicao desligado->ligado: o jejum comeca AGORA (um canario que acabou de
            # subir nao nasce "sem exposicao ha 3 dias").
            self._enabled = True
            self._started_at = now
            self._last_exercise = None
            self._last_warn = None
            self._total = 0
            self._counters = dict(counters)
        delta = total - sum(self._counters.get(k, 0) for k in EXERCISE_KEYS)
        if delta > 0:
            self._total += delta
            self._last_exercise = now
            self._last_warn = None      # novo jejum: o proximo aviso pode sair na hora
        self._counters = dict(counters)
        unexposed = self.unexposed_s(now)
        warn = (unexposed >= self.threshold_s
                and (self._last_warn is None or now - self._last_warn >= self.warn_interval_s))
        if warn:
            self._last_warn = now
            self.warnings += 1
        return {"enabled": True, "unexposed_s": round(unexposed, 3), "exercises": self._total,
                "threshold_s": self.threshold_s, "warn": bool(warn),
                "since_s": round(max(0.0, now - (self._started_at or now)), 3)}
