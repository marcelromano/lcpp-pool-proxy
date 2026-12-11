"""t2716 — politica do cofre: prioridade, `write_through`, prefetch e retencao quente.

O `VaultMixin` (`vault.py`) tem o ciclo de vida do cofre e o `VaultTierMixin`
(`vaulttier.py`) tem o indice duravel e o plugin do tier frio; os dois estao no teto de 900
linhas da onda 2 do RESTRUCTURE (`tests/test_t2497_scheduler_package.py`). Este modulo
existe para a **politica** que a t2716 acrescenta nao empurrar nenhum dos dois para cima
do teto, e para ela ter um dono so':

* **prioridade de sessao** (`session_priority`, importada de `kvtier_api` — o nucleo nao
  importa o plugin, F-274): banda (slot vivo / turno recente / lote) x prefill economizado.
  Ela ordena o LRU **dentro** da banda (nunca entre bandas) e alimenta o limiar
  `offload_min_priority` do plugin;
* **retencao quente kvq-ready** (#4 do brief): "ativa ou alta probabilidade de hit" com
  teto de N sessoes longas no tmpfs — o criterio do dono (05/12: tmpfs guarda 2-3 sessoes
  longas, o resto ao frio, acima do teto prefill frio);
* **`write_through`** (#2/#3): a copia fria nasce na varredura com o tmpfs folgado, e o
  arquivo quente **fica** (duplicata) ate' a eviccao de verdade — quando ela chega, a
  geracao ja' esta' `ready` e o tmpfs e' liberado sem pagar a copia;
* **prefetch no enfileiramento** (#5): a leitura da geracao fria comeca quando o pedido
  entra na fila, nao no despacho.

Tudo com a flag OFF por padrao (`cold.enabled: false`): sem o plugin, `_vault_policy_stage`
e `_vault_prefetch` sao no-op e o cofre mantem exatamente o TTL/LRU de hoje.
"""
from __future__ import annotations

import logging
from typing import Any

from ..kvtier_api import DEFERRED, session_priority, ACTIVE_WINDOW_S, TOKENS_REF
from ..config import vaultpool as budget
from . import vaultvalue as valor

log = logging.getLogger("pool_proxy.scheduler")


class VaultPolicyMixin:
    """Prioridade, retencao quente, write-through e prefetch do cofre (t2716)."""

    # -- prioridade ----------------------------------------------------
    def vault_session_priority(self, rec: Any, now: float | None = None) -> int:
        """Prioridade 0-100 da sessao (banda x prefill economizado). Ver `kvtier_api`."""
        now = float(self.clock()) if now is None else float(now)
        return session_priority(rec, now, active_window_s=self._vault_retention_cfg_window(),
                                tokens_ref=TOKENS_REF)

    def _vault_retention_cfg_window(self) -> float:
        retention = getattr(self.cfg.vault, "retention", None)
        janela = float(getattr(retention, "hit_window_s", 0.0) or 0.0) if retention else 0.0
        return janela if janela > 0 else ACTIVE_WINDOW_S

    def _vault_policy_on(self) -> bool:
        """A politica nova esta' em jogo? (retencao ligada ou limiar de prioridade ligado)"""
        retention = getattr(self.cfg.vault, "retention", None)
        cold = getattr(self, "vault_cold", None)
        limiar = float(getattr(cold, "offload_min_priority", 0.0) or 0.0)
        return bool(getattr(retention, "enabled", False) or limiar > 0)

    def _vault_lru_key(self, rec: Any) -> tuple:
        """Chave do despejo por teto. Sem a politica, e' o LRU puro de sempre (t2155).

        Com a politica: **prioridade primeiro** (LRU dentro da banda, nunca entre bandas —
        §4.2 da auditoria) e o ultimo acesso como desempate. A sessao "retida" pela
        `retention` e' a ultima da fila mesmo dentro da banda.

        t2724 #2: com `vault.value.enabled` a chave passa a ser o **score por valor**
        (`prefill_s evitado x P(volta) / bytes`) — a banda, o tamanho e o custo de trazer a
        copia fria de volta entram na conta em vez de virarem buckets.
        """
        politica = getattr(self, "vault_value", None)
        if politica is not None:
            return politica.order_key(rec, float(self.clock()))
        if not self._vault_policy_on():
            return (float(rec.last_active_at or 0.0), rec.session_id)
        now = float(self.clock())
        retention = getattr(self.cfg.vault, "retention", None)
        retida = 1 if self._vault_retained(rec, now, retention) else 0
        return (retida, self.vault_session_priority(rec, now),
                float(rec.last_active_at or 0.0), rec.session_id)

    # -- t2724 #1: orcamento unico do tmpfs ---------------------------------
    def vault_pool(self, usage: dict | None = None) -> budget.Plan | None:
        """O pool de classes (`poolbudget.Plan`) ou `None` com a flag desligada.

        `None` = o cofre segue exatamente a conta da t2720 (`vault.max_bytes` proprio) e o
        caminho nao paga nem a montagem do plano.
        """
        pool_cfg = getattr(self.cfg.vault, "pool", None)
        if pool_cfg is None or not bool(getattr(pool_cfg, "enabled", False)):
            return None
        virt = getattr(self, "virt", None)
        host_cap = int(virt.host_cap_bytes(int(self.cfg.vault.max_bytes))) if virt else 0
        return budget.plan_from_cfg(
            self.cfg.vault, getattr(self, "settings", None), host_cap_bytes=host_cap,
            checkpoint_limits=getattr(self.cfg, "checkpoint_limits", None),
            low_session_max_bytes=int(getattr(self, "_low_session_max_bytes", 0) or 0))

    def vault_pool_usage(self) -> dict:
        """Uso por classe, como o scheduler o enxerga.

        `vault` = todos os snapshots indexados; `parks` = a fatia deles que esta'
        estacionada (`virt.residency == "host"`); `checkpoints` nao tem contador proprio
        (o blob do turno mora no mesmo namespace e aparece dentro de `vault`);
        `low_session` vem da faixa low via `low_session_usage_bytes()` (0 quando ela nao
        expoe o numero — o efeito e' so' dar mais folga elastica ao cofre, nunca menos)."""
        parques = 0
        virt = getattr(self, "virt", None)
        for sid, rec in getattr(getattr(self, "vault", None), "records", {}).items():
            try:
                nbytes = int(self._snapshot_size_of(rec))
            except Exception:                 # noqa: BLE001 - uso e' observacao
                continue
            if virt is not None and virt.enabled and virt.residency(sid) == "host":
                parques += max(0, nbytes)
        baixa = 0
        medidor = getattr(self, "low_session_usage_bytes", None)
        if callable(medidor):
            try:
                baixa = max(0, int(medidor() or 0))
            except Exception:                 # noqa: BLE001 - idem
                baixa = 0
        return {budget.VAULT: self.vault_bytes(), budget.LOW: baixa,
                budget.PARKS: parques, budget.CKPT: 0}

    def vault_pool_pressure(self) -> bool:
        """O mount do cofre esta' sem a folga viva? (None = nao sei -> assume pressao).

        E' o que decide se o teto das classes e' o **mole** (sob pressao) ou se a classe pode
        crescer na area elastica (com folga no mount). Nao mede = conservador.
        """
        livre = None
        medidor = getattr(self, "_vault_free_bytes", None)
        if callable(medidor):
            try:
                livre = medidor()
            except Exception:                 # noqa: BLE001 - leitura de mount
                livre = None
        if livre is None:
            return True
        try:
            folga = int(self.vault_floor()["bytes"])
        except Exception:                     # noqa: BLE001 - scheduler de teste
            folga = int(getattr(self.cfg.vault, "min_free_bytes", 0) or 0)
        return int(livre) < folga

    def vault_pool_ceiling(self, name: str, usage: dict | None = None,
                           pressure: bool | None = None) -> int | None:
        """Teto efetivo de uma classe do pool (None = pool desligado).

        E' o numero que os outros donos usam no lugar do teto proprio: a faixa low no `_gc`
        (`settings.low_session_max_bytes` -> `allowance("low_session")`) e o cofre no teto
        do `sweep_vault`/`_vault_make_room` (`vault.max_bytes` -> `allowance("vault")`).
        """
        plano = self.vault_pool()
        if plano is None:
            return None
        sob_pressao = self.vault_pool_pressure() if pressure is None else bool(pressure)
        return int(plano.allowance(name, usage if usage is not None
                                   else self.vault_pool_usage(), pressure=sob_pressao))

    def vault_cap_bytes(self) -> int:
        """Teto do quente com a conta vigente: `allowance("vault")` no pool, senao o cfg."""
        teto = self.vault_pool_ceiling(budget.VAULT)
        return int(self.cfg.vault.max_bytes) if teto is None else teto

    def vault_pool_report(self) -> dict | None:
        """Bloco `pool` do `/stats` (`vault.budget.pool`); `None` com a flag desligada."""
        plano = self.vault_pool()
        if plano is None:
            return None
        return plano.report(self.vault_pool_usage(), pressure=self.vault_pool_pressure())


    # -- retencao quente kvq-ready (#4) --------------------------------
    def _vault_session_active(self, rec: Any, now: float) -> bool:
        """A sessao esta' ativa: KV residente no slot ou turno dentro da janela curta."""
        if self._session_resident(rec):
            return True
        ultimo = float(getattr(rec, "last_active_at", 0.0) or 0.0)
        return (now - ultimo) <= min(ACTIVE_WINDOW_S, self._vault_retention_cfg_window())

    def _vault_hit_probability(self, rec: Any, now: float, retention: Any) -> float:
        """0-1: "alta probabilidade de hit" = voltou (turnos) e nao esfriou (janela)."""
        janela = float(getattr(retention, "hit_window_s", 0.0) or 0.0)
        minimo = int(getattr(retention, "min_turns", 1) or 0)
        if janela <= 0:
            return 0.0
        ociosa = now - float(getattr(rec, "last_active_at", 0.0) or 0.0)
        if ociosa < 0 or ociosa > janela:
            return 0.0
        try:
            turnos = int(getattr(rec, "dispatch_count", 0) or 0)
        except (TypeError, ValueError):
            turnos = 0
        if turnos < max(1, minimo):
            return 0.0
        recencia = 1.0 - (ociosa / janela)
        volta = min(1.0, turnos / float(max(1, minimo * 2)))
        return round(0.5 * recencia + 0.5 * volta, 4)

    def _vault_retained(self, rec: Any, now: float, retention: Any) -> bool:
        """Criterio do dono: fica no tmpfs se esta' ativa **ou** tem alta chance de hit."""
        if retention is None or not getattr(retention, "enabled", False):
            return False
        if self._vault_session_active(rec, now):
            return True
        return self._vault_hit_probability(rec, now, retention) >= 0.5

    def _vault_retention_rank(self, rec: Any, now: float, retention: Any) -> tuple:
        """Ordem de saida do excedente: sai primeiro quem **nao** e' ativo nem tem hit.

        t2724 #2: com a politica por valor ligada, o excedente sai **pela ordem de score**
        (o criterio do dono para o teto de 2-3 longas: ordenar por valor, nao por idade).
        """
        politica = getattr(self, "vault_value", None)
        if politica is not None:
            return politica.order_key(rec, now)
        ativa = 1 if self._vault_session_active(rec, now) else 0
        chance = self._vault_hit_probability(rec, now, retention)
        return (ativa, chance, float(getattr(rec, "last_active_at", 0.0) or 0.0),
                rec.session_id)

    # -- t2724 #2: valor (score) --------------------------------------------
    def vault_turn_tick(self, rec: Any, now: float | None = None) -> None:
        """Um turno concluido: conta o turno e alimenta o ritmo da sessao (t2724).

        `dispatch_count` era LIDO pela banda da prioridade (t2716) e pela `retention` e nunca
        incrementado — a banda 2 (turno recente) ficava inalcancavel em producao. Um turno
        concluido e' o evento honesto.
        """
        if rec is None:
            return
        try:
            rec.dispatch_count = int(getattr(rec, "dispatch_count", 0) or 0) + 1
        except (TypeError, ValueError):
            rec.dispatch_count = 1
        self.vault_value_observe(getattr(rec, "session_id", ""), now)

    def vault_value_observe(self, session_id: str, now: float | None = None) -> None:
        """Registra um turno para o ritmo da sessao (meia-vida de P(volta)).

        Chamado no `complete_turn`; no-op com a flag desligada (nada e' medido).
        """
        politica = getattr(self, "vault_value", None)
        if politica is None:
            return
        politica.observe(session_id, float(self.clock() if now is None else now))

    def vault_value_decision(self, rec: Any, now: float | None = None) -> str:
        """`keep` / `unlink` / `cold` para uma sessao que vai sair do quente.

        Sem a politica (`vault.value.enabled: false`), devolve sempre `cold` = o caminho da
        t2503/t2716 (demove se o plugin existe, senao `unlink`). Abaixo do `min_score` a
        sessao sai com `unlink` — nao paga a copia fria.
        """
        politica = getattr(self, "vault_value", None)
        if politica is None:
            return "cold"
        agora = float(self.clock() if now is None else now)
        return politica.score(rec, agora).decision

    def _vault_value_evict(self, rec: Any, now: float, out: dict) -> int:
        """Despeja uma vitima do teto de bytes: `unlink` abaixo do `min_score` (t2724 #2).

        Devolve os bytes liberados (ou `-2` quando a copia fria esta' em voo). O motivo e'
        `lru_bytes` para o historico/contadores continuarem comparaveis com a t2155.
        """
        decisao = self.vault_value_decision(rec, now)
        liberado = self._evict_snapshot(rec, "lru_bytes", allow_cold=(decisao != "unlink"))
        if decisao == "unlink":
            out["value_unlinked"] = int(out.get("value_unlinked", 0)) + 1
        return liberado

    def _vault_value_snapshot(self) -> dict:
        """Bloco `vault.value` do `/stats` (forma estavel com a flag desligada)."""
        politica = getattr(self, "vault_value", None)
        if politica is None:
            configurado = bool(getattr(getattr(self.cfg.vault, "value", None), "enabled", False))
            return valor.disabled_snapshot(configured=configurado)
        snap = politica.snapshot(float(self.clock()))
        snap["configured"] = True
        return snap

    def _vault_cap_long_sessions(self, now: float, retention: Any) -> tuple[int, int]:
        """Despeja o excedente de sessoes **longas** acima de `max_long_sessions` (#4).

        Devolve `(despejadas, diferidas)`: diferida = a copia fria esta' em voo e o tmpfs
        so' e' liberado na varredura seguinte (a invariante "nunca apagar o que nao esta' no
        frio" nao muda).

        E' o teto que impede o kvq de transformar o cofre em um slot so': um slot de 500k em
        KVQS ocupa ~8,5 GiB (t2704 §4.1) contra ~1,2 GB do v4. Sessao ativa (slot vivo ou
        turno recente) **nao** e' despejada aqui — ela e' o que a retencao existe para
        guardar; se sobrarem mais longas do que o teto, o excedente sai mesmo assim (o
        limite e' do dono, nao do algoritmo).
        """
        limite = int(getattr(retention, "max_long_sessions", 0) or 0)
        longa = int(getattr(retention, "long_session_tokens", 0) or 0)
        if limite <= 0 or longa <= 0:
            return 0, 0
        protected = self._vault_protected()
        candidatas = [
            rec for sid, rec in self.vault.records.items()
            if sid not in protected and self._snapshot_file_of(rec) is not None
            and int(rec.tokens or 0) >= longa
        ]
        excesso = len(candidatas) - limite
        if excesso <= 0:
            return 0, 0
        candidatas.sort(key=lambda rec: self._vault_retention_rank(rec, now, retention))
        despejadas = diferidas = 0
        for rec in candidatas:
            if despejadas + diferidas >= excesso:
                break
            if self._vault_session_active(rec, now):
                continue                     # ativa fica: o teto vale para as ociosas
            liberado = self._evict_snapshot(rec, "long_cap")
            if liberado == -2:
                diferidas += 1               # copia fria em voo: o quente fica por ora
                continue
            despejadas += 1
            log.info("scheduler: cofre despejou %s por teto de sessoes longas (%d/%d, "
                     "%d tokens)", rec.session_id, despejadas, excesso, int(rec.tokens or 0))
        return despejadas, diferidas

    def _vault_policy_apply(self, out: dict, now: float) -> None:
        """Roda a politica e escreve os contadores no `out` do `sweep_vault`."""
        politica = self._vault_policy_stage(now)
        out["write_through"] = politica["write_through"]
        out["retention_evicted"] = politica["retention_evicted"]
        out["deferred"] += int(politica.get("retention_deferred") or 0)
        # t2921/F-523: expiracao por TROCA DE CONTRATO do backend (flag OFF = so' mede).
        # Mora neste passo porque e' o `sweep_vault` que ja' paga a varredura; o `vault.py`
        # esta' no teto de 900 linhas e o gatilho nao precisa de estado novo.
        out["purged_stale_contract"] = self._vault_expire_stale_contracts()

    # -- write_through (#2/#3) -----------------------------------------
    def _vault_write_through(self, now: float) -> int:
        """Copia proativamente as sessoes ociosas (o tmpfs ainda tem folga).

        `disk_write_through` do TRT-LLM: a copia mais cara (13 s para 3,4 GiB, t2501) deixa
        de acontecer sempre no pior momento. A geracao nasce `ready` com o arquivo quente
        **intacto**; a eviccao que chegar depois acha a copia pronta e libera o tmpfs sem
        copiar. Frio cheio = a copia e' pulada (o plugin devolve `None` e a escrita acontece
        na eviccao, a regra do TRT-LLM).
        """
        cold = getattr(self, "vault_cold", None)
        if cold is None or not cold.active():
            return 0
        cold_cfg = getattr(self.cfg.vault, "cold", None)
        # O horizonte vem do PLUGIN (e' ele que copia); a config e' o fallback do nulo.
        horizonte = float(getattr(cold, "write_through_idle_s",
                                  getattr(cold_cfg, "write_through_idle_s", 900.0)) or 0.0)
        if horizonte <= 0:
            return 0
        protected = self._vault_protected()
        copiadas = 0
        for sid, rec in list(self.vault.records.items()):
            if sid in protected or bool(getattr(rec, "no_kv_persist", False)):
                continue
            path = self._snapshot_file_of(rec)
            if path is None or isinstance(rec.v4_cold, dict):
                continue
            if now - float(rec.last_active_at or 0.0) < horizonte:
                continue
            if cold.demote(rec, path, "write_through", keep_hot=True) == DEFERRED:
                copiadas += 1
        return copiadas

    def _publish_cold_codec_laps(self) -> None:
        """t2741/t2738 #1: publica as **voltas de codec por sessao** do tier frio.

        Gauge (e nao so' `/stats`) porque e' o alerta `> 2` que enxerga a sessao longa
        recompondo erro de codec sem ninguem abrir o painel: a 4a volta ja' muda a continuacao
        gulosa em 128 tokens (t2738 §3.2). O `_publish_vault_metrics` (vault.py) chama daqui
        para nao estourar o teto de 900 linhas do pacote.
        """
        cold = getattr(self, "vault_cold", None)
        metrics = getattr(self, "metrics", None)
        if metrics is None or cold is None or not cold.active():
            return
        try:
            numeros = cold.stats()
            metrics._safe(metrics.set_scheduler_vault_codec_laps,
                          int(numeros.get("codec_laps_max") or 0),
                          int(numeros.get("codec_laps_over_2") or 0))
        except Exception:                        # noqa: BLE001 - metrica nao derruba sweep
            pass

    def _vault_apply_copy(self, rec: Any, ref: dict, reason: str = "write_through") -> bool:
        """Aplica uma copia **write-through** concluida: quente e frio convivem.

        Diferente do `_vault_apply_demotion`: o arquivo quente e o `v4_snapshot` **ficam**.
        A sessao passa a ter duas copias (a duplicata que o `protected_copy_fraction`
        contabiliza) e a eviccao futura acha a geracao `ready` — o `unlink` do tmpfs passa a
        ser instantaneo. Devolve True quando o registro aponta para as duas.
        """
        cold = getattr(self, "vault_cold", None)
        path = self._snapshot_file_of(rec)
        hot = str(ref.get("hot") or "")
        if (cold is None or path is None or path.name != hot
                or not isinstance(rec.v4_snapshot, dict)):
            if cold is not None:
                cold.drop(ref)               # obsoleto: o snapshot quente mudou
            return False
        rec.v4_cold = ref
        self._vault_index_put(rec)
        log.info("scheduler: %s tem copia fria adiantada (%s, %d bytes)", rec.session_id,
                 reason, int(ref.get("size") or 0))
        return True

    # -- prefetch (#5) -------------------------------------------------
    def _vault_prefetch_deferred(self) -> bool:
        """t2749: o `prefetch` espera a fila provar a espera (`prefetch_on_wait`)?

        Flag OFF (default) = `False`: o disparo e' o do enfileiramento da t2716. Com a flag
        ON o enfileiramento NAO adianta nada e quem dispara e' o laco de espera do
        `admit`/`enqueue`, com a espera medida no relogio do pedido.
        """
        cold = getattr(self, "vault_cold", None)
        return bool(cold is not None and cold.active()
                    and getattr(cold, "prefetch_on_wait", False))

    def _vault_prefetch(self, rec: Any, trigger: str = "enqueue",
                        wait_s: float | None = None) -> bool:
        """Dispara a leitura da geracao fria (no enfileiramento ou na espera real).

        Nunca levanta e nunca bloqueia: sem o plugin (ou sem copia fria) e' um `False`
        silencioso, e o despacho continua chamando o `promote()` de sempre. Com
        `prefetch_on_wait` o gatilho `wait` ainda exige `wait_s >= prefetch_wait_s` (o
        limiar e' do plugin, para o numero morar num lugar so').
        """
        cold = getattr(self, "vault_cold", None)
        if cold is None or not cold.active():
            return False
        if trigger == "wait":
            limiar = float(getattr(cold, "prefetch_wait_s", 0.0) or 0.0)
            if limiar > 0 and float(wait_s or 0.0) < limiar:
                return False
        try:
            return bool(cold.prefetch(rec, trigger=trigger))
        except Exception as exc:             # noqa: BLE001 - prefetch e' ganho, nao requisito
            log.warning("scheduler: prefetch do frio falhou (%s); o despacho promove",
                        type(exc).__name__)
            return False

    # -- etapa da varredura --------------------------------------------
    def _vault_policy_stage(self, now: float) -> dict:
        """Etapa da politica dentro do `sweep_vault` (write-through e teto de longas)."""
        out = {"write_through": 0, "retention_evicted": 0, "retention_deferred": 0}
        cold = getattr(self, "vault_cold", None)
        if cold is None or not cold.active() or self.switching is not None:
            return out
        try:
            if bool(getattr(cold, "write_through", False)):
                out["write_through"] = self._vault_write_through(now)
            retention = getattr(self.cfg.vault, "retention", None)
            if retention is not None and getattr(retention, "enabled", False):
                despejadas, diferidas = self._vault_cap_long_sessions(now, retention)
                out["retention_evicted"] = despejadas
                out["retention_deferred"] = diferidas
        except Exception as exc:             # noqa: BLE001 - a varredura nunca levanta
            log.warning("scheduler: politica do cofre falhou (%s: %s)", type(exc).__name__, exc)
        return out


def check_vault_budget(app) -> dict | None:
    """Confere o orcamento do tmpfs contra o mount real na subida (t2503/F-298).

    Com `vault.tmpfs_bytes` declarado a soma ja' foi validada na config
    (`config.validate._vault_budget`); aqui ela e' conferida contra o **mount real** do
    diretorio do cofre e/ou apenas reportada (0 declarado = o mount manda). Nunca derruba
    o boot: o sintoma que este check evita (ENOSPC no save, t2154) e' caro demais para
    depender de alguem lembrar da conta. O relatorio sai no `/stats` (`vault.budget`).
    """
    scheduler = getattr(app, "scheduler", None)
    if scheduler is None or not hasattr(scheduler, "vault_budget"):
        return None
    try:
        report = scheduler.vault_budget()
    except Exception:                     # noqa: BLE001 - observacao nunca derruba o boot
        return None
    settings = getattr(getattr(app, "cfg", None), "settings", None)
    directory = str(getattr(settings, "handoff_target_dir", "") or "")
    if directory:
        try:
            import shutil

            usage = shutil.disk_usage(directory)
            report["mount_bytes"] = int(usage.total)
            report["mount_free_bytes"] = int(usage.free)
            report["mount_fits"] = bool(report["budget_bytes"] <= int(usage.total))
        except OSError as exc:
            report["mount_error"] = type(exc).__name__
    app.vault_budget = report
    if report.get("mount_fits") is not None:
        fits = report["mount_fits"]
    else:
        fits = report.get("fits")
    if fits is False:
        log.error("cofre: orcamento do tmpfs estourado (cofre %d + low_session %d + folga do "
                  "handoff %d + folga do save %d = %d > %s); o save pode cair em ENOSPC "
                  "(t2154)",
                  report["vault_max_bytes"], report["low_session_max_bytes"],
                  report["handoff_slack_bytes"], report.get("min_free_bytes", 0),
                  report["budget_bytes"],
                  report.get("mount_bytes") or report.get("tmpfs_bytes"))
    elif fits is None:
        log.warning("cofre: orcamento do tmpfs sem tamanho de mount conhecido "
                    "(handoff_target_dir vazio); declare `units.scheduler.vault.tmpfs_bytes`")
    if report.get("host_cap_ok") is False:
        # t2716 #2: orcamento unico. O teto das sessoes virtuais mora DENTRO do cofre; acima
        # dele o numero promete espaco que o cofre nao tem e o `/stats` deixa de significar
        # "quantas sessoes cabem". Avisa (nao derruba): a config viva de hoje esta' assim.
        log.warning("cofre: `virtual_slots.host_cap_bytes` (%d) passa de "
                    "`vault.max_bytes` (%d); o teto efetivo das sessoes virtuais e' %d "
                    "(orcamento unico, t2716)",
                    report.get("virtual_host_cap_declared"), report["vault_max_bytes"],
                    report.get("virtual_host_cap_bytes"))
    return report
