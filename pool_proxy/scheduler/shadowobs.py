"""t2638/F-516b — observabilidade dos shadows: "vivo e cego" vira metrica, nao revisao manual.

O problema que isto fecha (t2637 §3.1/§9.3): o parque passou 48 h com `kv_value_shadow: true`
produzindo **zero** avaliacoes e nada avisava. O `/stats` dizia `{"enabled": false}` (que
significava "o objeto nunca foi construido", nao "flag desligada"), o journal nao tinha uma
linha e so' uma sessao de revisao — abrindo `/stats`, o sqlite do cofre e o log — descobriu.

O que este modulo publica, por shadow (`kv_value`, `placement`, `load_switch`):

* `configured`            — a flag esta' ligada na config? (lido de `settings`, nao do objeto)
* `evaluations`           — quantas decisoes o shadow registrou desde a subida
* `quiet_s`               — segundos desde a ultima **avaliacao pedida** (prova de vida). Sem
                            nenhuma avaliacao, conta desde a subida do processo.

E o que o `tools/pp_alert.py` faz com isso (regra `shadow`): `configured == 1` **e**
`quiet_s >= 24 h` = "shadow vivo e cego" — ligado e sem avaliar ha' um dia, ou seja o caminho
de codigo morreu (foi o defeito do F-516) ou o experimento nao esta' sendo chamado.

Por que a prova de vida e' a AVALIACAO e nao a decisao: um shadow pode avaliar e concordar
sempre com a politica viva (`agree`), ou nao ter candidato naquela varredura — isso e' dado,
nao cegueira. Cegueira e' o shadow nao ser executado. As `evaluations`/`shadow_decisions`
continuam publicadas em separado porque "0 decisoes em 48 h" (o outro achado da t2637) e' um
sinal de CALIBRAGEM, com prazo proprio (a data de reavaliacao do runbook), nao de incidente.

t2824 — **sinal sem exposicao**: "0 decisoes em 48 h" deixou de ser so' calibragem. O parque
passou 98,7 h de S-MIX com o `load_switch` avaliando 1 070 ticks e **0 decisoes** porque o
contador de despejo conta o caminho errado (t2823 §4.2), e 194 turnos de `placement` com
`migraria = 0` (t2823 §5). Isso e' um terceiro estado, entre "nao roda" e "roda e decide":

* `ticks`               — ciclos AVALIADOS desde a subida (varreduras/turnos/ticks);
* `decisions_since_boot`— decisoes que mudariam algo (despejo real, migracao, troca);
* `blocked_by`          — histograma do motivo que impediu a decisao + o modal.

`configured == 1`, `ticks > 0` e `decisions == 0` por 72 h e' item no `pool-proxy-gate`
(scripts/deploy/pool-proxy-gate.sh), com o `blocked_by` modal no contexto — o numero que diz
se o limiar e' alto demais ou se o sinal morreu por construcao.

Sem custo com as flags desligadas: os tres objetos sao `None` (ou ausentes) e a leitura devolve
`configured: false`, `quiet_s` desde a subida. Nada aqui toca em despejo, despacho ou switch.
"""
from __future__ import annotations

import logging

log = logging.getLogger("pool_proxy.scheduler.shadowobs")

#: Nomes publicados nas gauges (`pool_shadow_*{shadow=...}`). Ordem estavel: o conjunto de
#: series nao depende de qual flag esta' ligada (dashboard/alerta existem desde a subida).
SHADOWS = ("kv_value", "placement", "load_switch")


class ShadowObsMixin:
    """Dono da saude dos shadows: `shadow_health()` (leitura) e `publish_shadow_metrics()`."""

    # ------------------------------------------------------------------ leitura
    def _shadow_since(self, now: float) -> float:
        """Marco zero da prova de vida (subida do scheduler; criado na 1a leitura)."""
        marco = getattr(self, "_shadow_since_ts", None)
        if marco is None:
            marco = float(now)
            self._shadow_since_ts = marco
        return float(marco)

    def _shadow_state(self, configured, evaluations, ultima_ts, now, marco, exposure=None,
                      decisions_extra=0, extra=None) -> dict:
        """Bloco de um shadow: `{configured, evaluations, quiet_s}` + exposicao (t2824).

        `exposure` e' o `exposure()` do proprio shadow (`{ticks, decisions, blocked_by,
        blocked_by_modal}`); ausente = objeto nao construido (flag OFF): `ticks=0`,
        `decisions=0`, histograma vazio — forma estavel, o gate ignora (`ticks` exige > 0).
        `extra` sao contadores proprios do shadow (o `would_refuse` do `kv_value`).
        """
        ultima = float(ultima_ts or 0.0)
        quiet = max(0.0, float(now) - (ultima if ultima > 0 else marco))
        exp = dict(exposure or {})
        try:
            ticks = max(0, int(exp.get("ticks") or 0))
            decisoes = max(0, int(exp.get("decisions") or 0)) + max(0, int(decisions_extra or 0))
            hist = {str(k): max(0, int(v)) for k, v in dict(exp.get("blocked_by") or {}).items()}
        except (TypeError, ValueError):
            ticks = decisoes = 0
            hist = {}
        modal = ""
        if hist:
            modal = min(hist.items(), key=lambda kv: (-kv[1], kv[0]))[0]
        bloco = {"configured": bool(configured),
                 "evaluations": max(0, int(evaluations or 0)),
                 "quiet_s": round(quiet, 1),
                 "ticks": ticks,
                 "decisions_since_boot": decisoes,
                 "blocked_by": dict(sorted(hist.items())),
                 "blocked_by_modal": modal}
        for chave, valor in dict(extra or {}).items():
            try:
                bloco[str(chave)] = max(0, int(valor or 0))
            except (TypeError, ValueError):
                continue
        return bloco

    @staticmethod
    def _exposure_of(obj) -> dict | None:
        """`exposure()` do shadow (t2824) — `None` quando o objeto nao existe/nao publica."""
        fn = getattr(obj, "exposure", None)
        if fn is None:
            return None
        try:
            return fn()
        except Exception:                                    # noqa: BLE001
            log.exception("shadow_health: exposure")
            return None

    @staticmethod
    def _extra_of(obj) -> dict:
        """Contadores proprios do shadow (t2824) — `{}` quando nao publica."""
        fn = getattr(obj, "exposure_extra", None)
        if fn is None:
            return {}
        try:
            return dict(fn() or {})
        except Exception:                                    # noqa: BLE001
            log.exception("shadow_health: exposure_extra")
            return {}

    def shadow_health(self) -> dict[str, dict]:
        """Saude dos tres shadows (t2638). Nunca levanta: e' leitura para `/stats`/`/metrics`."""
        out: dict[str, dict] = {}
        try:
            now = float(self.clock())
        except Exception:                                    # noqa: BLE001
            return out
        marco = self._shadow_since(now)

        # --- kv_value (t2591): objeto lazy; `configured` vem de `settings`.
        try:
            configured = bool(self.kv_value_configured())
            shadow = getattr(self, "_kv_value", None)
            saude = shadow.health() if shadow else {}
            out["kv_value"] = self._shadow_state(
                configured, (saude or {}).get("evaluations", 0),
                (saude or {}).get("last_call_ts", 0.0), now, marco,
                exposure=self._exposure_of(shadow),
                # `would_refuse` sempre publicado (0 enquanto o objeto nao existe): o bloco do
                # `/stats` e a serie nao podem aparecer so' depois da primeira varredura.
                extra=self._extra_of(shadow) or {"would_refuse": 0})
        except Exception:                                    # noqa: BLE001
            log.exception("shadow_health: kv_value")
            out["kv_value"] = self._shadow_state(False, 0, 0.0, now, marco)

        # --- placement (t2616/C14): `turnos` = comparacoes feitas.
        try:
            settings = getattr(self, "settings", None)
            configured = bool(getattr(settings, "placement_shadow", False)) \
                if settings is not None else False
            planner = self._shadow_planner()
            turnos = int(getattr(planner, "turnos", 0) or 0) if planner is not None else 0
            ultimo = float(((getattr(planner, "last", None) or {}).get("ts") or 0.0)
                           if planner is not None else 0.0)
            out["placement"] = self._shadow_state(configured, turnos, ultimo, now, marco,
                                                 exposure=self._exposure_of(planner))
        except Exception:                                    # noqa: BLE001
            log.exception("shadow_health: placement")
            out["placement"] = self._shadow_state(False, 0, 0.0, now, marco)

        # --- load_switch (F-416/t2578): prova de vida = ciclo avaliado (`ticks`); as decisoes
        # em shadow (`shadow_decisions`) seguem no `/stats` como sinal de calibragem.
        try:
            ls = getattr(self, "load_switch", None)
            cfg = getattr(self, "units_cfg", None)
            cfg_ls = getattr(cfg, "load_switch", None)
            configured = bool(getattr(cfg_ls, "enabled", False))
            ticks = int(getattr(ls, "ticks", 0) or 0) if ls is not None else 0
            ultimo = float(getattr(ls, "last_tick_at", 0.0) or 0.0) if ls is not None else 0.0
            out["load_switch"] = self._shadow_state(configured, ticks, ultimo, now, marco,
                                                   exposure=self._exposure_of(ls))
        except Exception:                                    # noqa: BLE001
            log.exception("shadow_health: load_switch")
            out["load_switch"] = self._shadow_state(False, 0, 0.0, now, marco)
        return out

    # ------------------------------------------------------------------ publicacao
    def shadow_stats_snapshot(self) -> dict:
        """Bloco `scheduler.shadows` do `/stats` (t2824): saude + exposicao dos tres shadows.

        Forma estavel (as tres chaves existem com as flags desligadas):
        `{shadow: {configured, evaluations, quiet_s, ticks, decisions_since_boot,
        blocked_by, blocked_by_modal}}`. Nunca levanta: e' leitura de `/stats`.
        """
        try:
            return self.shadow_health()
        except Exception:                                    # noqa: BLE001
            log.exception("shadow_stats_snapshot")
            return {}

    def publish_shadow_metrics(self) -> None:
        """Empurra `shadow_health()` para as gauges `pool_shadow_*` (idempotente, barato).

        Chamado na subida do scheduler (as series existem desde a primeira leitura do
        `/metrics`) e a cada leitura do `/metrics`: `quiet_s` e' um relogio, envelhece entre
        publicacoes, entao o valor tem de ser refeito quando o `pp_alert` le.
        """
        metrics = getattr(self, "metrics", None)
        if metrics is None or not hasattr(metrics, "set_shadow_health"):
            return
        try:
            metrics._safe(metrics.set_shadow_health, self.shadow_health())
        except Exception:                                    # noqa: BLE001
            log.exception("publish_shadow_metrics")
