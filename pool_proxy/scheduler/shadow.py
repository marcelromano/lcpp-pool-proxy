"""t2616/C14 — planner de PLACEMENT/MIGRACAO em modo SHADOW (desligado por padrao).

O que existe hoje (politica VIVA, `scheduler/queue.py` + `scheduler/migration.py`): afinidade
primeiro, despejo local antes de migrar, ctx/slot como gate, e `est_service_s` como desempate. O
que **nao** existe e' saber quanto essa politica custa e o que a alternativa teria custado: o
`/stats` conta migracoes e `cold_fallbacks`, mas ninguem responde "quantos turnos migrariam com a
regra nova, quanto prefill frio isso evita e quanto tmpfs isso consome" antes de ligar a regra.

Este modulo responde isso **sem executar nada**. A cada despacho em que o pool moveu a sessao
(ou deixou de move-la), ele calcula o plano alternativo com os mesmos numeros que o pool usaria e
grava uma linha estruturada + um retrato em `/stats.scheduler.shadow_plan`:

    migraria        — a regra em avaliacao teria migrado a sessao?
    motivo          — o gatilho (`ctx_outgrown`, `saturation`, `drain`, `board_down`, `setup_switch`)
    blob_mib        — tamanho estimado do snapshot v4 que a migracao escreve (`virt.kv_bytes`)
    prefill_s_evitado — `tokens / prefill_tps` do destino: o prefill que o KV quente poupa
    tmpfs_apos      — bytes do cofre depois do save (o orcamento que a decisao consome)

Molde: `pool_proxy/kvvalue.py` (t2591) — flag OFF = o objeto nem e' construido (`build` devolve
`None`) e o `/stats` publica uma forma **estavel** com `enabled: false`. Qualquer erro aqui e'
engolido: observacao nunca pode mudar nem derrubar o despacho.

Por que shadow e nao ativo: a decisao de migrar quente e' sempre lucrativa neste parque
(`custo_quente ~ 1,1 s/GiB` contra `frio = tokens/prefill_tps`, break-even ~500 tokens na 3090;
t2608 §4.4), mas o custo REAL e' tmpfs e janela de incompatibilidade — e o tmpfs e' um so' para o
parque inteiro. Medir a decisao contra a politica viva, com trafego real, e' o passo que falta
antes de qualquer flag ativa.
"""
from __future__ import annotations

import json
import logging
import time
from typing import TYPE_CHECKING

log = logging.getLogger("pool_proxy.scheduler.shadow")

if TYPE_CHECKING:                     # pragma: no cover - so' para o verificador estatico
    from .boards import BoardState
    from .migration import MigrationTrigger
    from .queue import QueuedRequest

#: Orcamento de tmpfs considerado "sem folga" quando o chamador nao informa o teto.
DEFAULT_TMPFS_BYTES = 32 * 1024 ** 3


def enabled(settings) -> bool:
    """A flag do shadow esta' ligada? (`settings.placement_shadow`, default `false`)."""
    return bool(getattr(settings, "placement_shadow", False)) if settings is not None else False


def build(settings, *, clock=None) -> "ShadowPlanner | None":
    """Constroi o planner — ou `None` quando a flag esta' desligada (custo zero)."""
    if not enabled(settings):
        return None
    try:
        return ShadowPlanner(settings, clock=clock or time.monotonic)
    except Exception:                     # noqa: BLE001 - observacao nunca derruba o boot
        log.exception("shadow_plan: falha ao construir; seguindo sem ele")
        return None


def disabled_snapshot() -> dict:
    """Bloco do `/stats` com a flag OFF — forma **estavel** (o `/stats` e' contrato)."""
    return {
        "enabled": False, "mode": "off", "turnos": 0, "migraria": 0, "ficaria": 0,
        "blob_mib": 0.0, "prefill_s_evitado": 0.0, "tmpfs_apos_mib": 0.0,
        "por_motivo": {}, "last": None,
    }


class ShadowPlanner:
    """Calcula (nunca aplica) o plano alternativo de placement/migracao do turno."""

    def __init__(self, settings, *, clock=time.monotonic) -> None:
        self.clock = clock
        self.log_every_s = float(getattr(settings, "placement_shadow_log_every_s", 300.0) or 0.0)
        self.max_log = max(1, int(getattr(settings, "placement_shadow_max_log", 200) or 200))
        self.turnos = 0
        self.migraria = 0
        self.ficaria = 0
        self.blob_bytes = 0
        self.prefill_s = 0.0
        self.tmpfs_apos = 0
        self.por_motivo: dict[str, int] = {}
        self.last: dict | None = None
        self._last_log = 0.0

    # -- avaliacao ------------------------------------------------------
    def compare(
        self,
        *,
        product: str = "",
        tokens: int = 0,
        origin: str = "",
        target: str = "",
        reason: str = "",
        chosen: bool = False,
        blob_bytes: int = 0,
        prefill_tps: float = 0.0,
        tmpfs_now: int = 0,
        tmpfs_cap: int = DEFAULT_TMPFS_BYTES,
    ) -> dict:
        """Registra a comparacao do turno e devolve a linha publicada.

        `chosen` = a politica VIVA moveu a sessao neste despacho; o plano alternativo que este
        shadow avalia e' o **mesmo movimento** com os numeros explicitos (blob, prefill poupado,
        tmpfs depois) — nao uma segunda politica inventada aqui. Comparar com o que a politica
        fez e' o que permite dizer "isto migraria N vezes por hora e consumiria X GiB".
        """
        tokens = max(0, int(tokens or 0))
        blob = max(0, int(blob_bytes or 0))
        cap = max(0, int(tmpfs_cap or 0))
        depois = max(0, int(tmpfs_now or 0)) + blob
        taxa = float(prefill_tps or 0.0)
        evitado = (tokens / taxa) if (taxa > 0 and tokens > 0) else 0.0
        row = {
            "ts": round(float(self.clock()), 3),
            "product": str(product or ""),
            "tokens": tokens,
            "origem": str(origin or ""),
            "destino": str(target or ""),
            "motivo": str(reason or "affinity"),
            "migraria": bool(chosen),
            "blob_mib": round(blob / 1024 ** 2, 1),
            "prefill_s_evitado": round(evitado, 2),
            "tmpfs_apos": depois,
            "tmpfs_apos_mib": round(depois / 1024 ** 2, 1),
            # `cabe_no_tmpfs` e' o numero que decide: a migracao quente sempre vale no relogio,
            # o que a barra e' o orcamento do cofre (t2608 §4.4/§4.6).
            "cabe_no_tmpfs": bool(cap <= 0 or depois <= cap),
            "tmpfs_cap": cap,
        }
        self.turnos += 1
        if row["migraria"]:
            self.migraria += 1
        else:
            self.ficaria += 1
        self.blob_bytes += blob
        self.prefill_s += evitado
        self.tmpfs_apos = max(self.tmpfs_apos, depois)
        self.por_motivo[row["motivo"]] = self.por_motivo.get(row["motivo"], 0) + 1
        self.last = row
        self._maybe_log(row)
        return row

    def _maybe_log(self, row: dict) -> None:
        """Uma linha JSON por janela (`placement_shadow_log_every_s`), nunca por turno."""
        agora = float(self.clock())
        if self.log_every_s > 0 and (agora - self._last_log) < self.log_every_s:
            return
        self._last_log = agora
        log.info("placement_shadow %s", json.dumps(row, sort_keys=True))

    # -- publicacao -----------------------------------------------------
    def exposure(self) -> dict:
        """t2824: `ticks` x `decisions` x `blocked_by` modal (alerta "sinal sem exposicao").

        `turnos` = ticks avaliados; `migraria` = decisoes que moveriam a sessao (o que a
        politica viva nao fez); `por_motivo` = o gatilho de cada comparacao — na janela da
        t2823 §5 ele foi `affinity` em 194/194 turnos, ou seja o sinal nunca teve exposicao.
        """
        return {
            "ticks": int(self.turnos),
            "decisions": int(self.migraria),
            "blocked_by": {str(k): int(v) for k, v in sorted(self.por_motivo.items())},
            "blocked_by_modal": (min(self.por_motivo.items(),
                                     key=lambda kv: (-int(kv[1]), str(kv[0])))[0]
                                 if self.por_motivo else ""),
        }

    def snapshot(self) -> dict:
        """Bloco `scheduler.shadow_plan` do `/stats` (mesma forma com a flag ON ou OFF)."""
        return {
            "enabled": True,
            "mode": "shadow",
            "turnos": self.turnos,
            "migraria": self.migraria,
            "ficaria": self.ficaria,
            "blob_mib": round(self.blob_bytes / 1024 ** 2, 1),
            "prefill_s_evitado": round(self.prefill_s, 2),
            "tmpfs_apos_mib": round(self.tmpfs_apos / 1024 ** 2, 1),
            "por_motivo": dict(sorted(self.por_motivo.items())),
            "last": self.last,
        }


class ShadowMixin:
    """Parte de `GlobalScheduler` dona do **shadow** de placement/migracao (t2616/C14).

    Tres metodos: construir (uma vez, `None` com a flag OFF), comparar o despacho do turno e
    publicar o bloco do `/stats`. Nada aqui muda o despacho: `_shadow_observe` so' LE os mesmos
    numeros que a politica usou (`virt.kv_bytes`, `prefill_tps` do destino, `vault_bytes`).
    """

    # -- t2616/C14: shadow do placement/migracao -------------------------------
    def _shadow_planner(self):
        """Instancia unica do planner de shadow — `None` com a flag desligada."""
        planner = getattr(self, "_shadow", False)
        if planner is not False:
            return planner
        planner = None
        try:
            planner = build(getattr(self, "settings", None), clock=self.clock)
        except Exception:                            # noqa: BLE001
            log.exception("shadow_plan: falha ao construir; seguindo sem ele")
            planner = None
        self._shadow = planner
        return planner

    def _shadow_observe(self, q: QueuedRequest, board: BoardState, migrated: bool,
                        trigger: MigrationTrigger | None) -> None:
        """Compara o movimento tomado com o custo explicito (t2616/C14). Nunca levanta."""
        planner = self._shadow_planner()
        if planner is None:
            return
        try:
            blob = int(self.virt.kv_bytes(int(q.prompt_tokens or 0), q.product)) if migrated else 0
            planner.compare(
                product=q.product,
                tokens=int(getattr(q, "prompt_tokens", 0) or 0),
                origin=str(getattr(self.vault.get(q.session_id), "board", "") or ""),
                target=board.backend,
                reason=(trigger.value if trigger is not None else "affinity"),
                chosen=bool(migrated),
                blob_bytes=blob,
                prefill_tps=float(getattr(board, "prefill_tps", 0.0) or 0.0),
                tmpfs_now=int(self.vault_bytes()),
                tmpfs_cap=int(getattr(getattr(self.cfg, "vault", None), "max_bytes", 0) or 0),
            )
        except Exception:                            # noqa: BLE001 - observacao nao derruba
            log.exception("shadow_plan: falha ao comparar o despacho")

    def shadow_plan_snapshot(self) -> dict:
        """Bloco `scheduler.shadow_plan` do `/stats` (t2616/C14) — forma estavel."""
        planner = self._shadow_planner()
        if planner is None:
            return disabled_snapshot()
        try:
            return planner.snapshot()
        except Exception:                            # noqa: BLE001
            return disabled_snapshot()
