from __future__ import annotations

import math
import time
from collections import defaultdict, deque

from .fences import FenceTracker

BUCKETS = (0.5, 1, 2, 5, 10, 20, 30, 60, 120, 300, float("inf"))

#: t2487: definicao OPERACIONAL de flapping de setup (a mesma do alerta): mais de
#: `SETUP_FLAP_MAX` trocas concluidas em `SETUP_FLAP_WINDOW_S` = o parque esta' pagando troca
#: cara repetida. 2 em 15 min e' um par de ida e volta (aceitavel); a 3a e' flapping.
SETUP_FLAP_WINDOW_S = 900.0
SETUP_FLAP_MAX = 2


def _lbl(**kw) -> str:
    return "{" + ",".join(f'{k}="{v}"' for k, v in kw.items()) + "}"


def _label_value(value) -> str:
    """Valor de label seguro para o expositor (sem aspas/quebra de linha; ``unknown`` vazio)."""
    text = "" if value is None else str(value).strip()
    safe = "".join(ch if (ch.isalnum() or ch in "._:-") else "_" for ch in text)
    return safe[:64] or "unknown"


#: t2509 #1: motivos de recusa de save de snapshot residente (rotulos **estaveis** do
#: `/stats.scheduler.vault.saves` e de `pool_scheduler_vault_saves_total{reason=...}`).
#: `engine` e' o `save_recusado` da engine (o caso de 30/11 18:21); `no_space` e' a guarda
#: do tmpfs da t2503; os demais sao recusas do pool (`precheck`), envelope sem `completed`
#: (`envelope`) e erro de transporte (`transport`).
SAVE_REFUSED_REASONS = ("engine", "envelope", "precheck", "no_space", "transport")

class Metrics:
    def __init__(self) -> None:
        self.requests: dict[tuple[str, str], int] = defaultdict(int)
        self.decisions: dict[tuple[str, str], int] = defaultdict(int)
        self.lat_sum: dict[str, float] = defaultdict(float)
        self.lat_count: dict[str, int] = defaultdict(int)
        self.lat_bucket: dict[tuple[str, float], int] = defaultdict(int)
        self.probe_sum: dict[str, float] = defaultdict(float)
        self.probe_count: dict[str, int] = defaultdict(int)
        self.probe_err: dict[tuple[str, str], int] = defaultdict(int)
        self.reused_est: dict[str, int] = defaultdict(int)      # tokens previstos ao rotear
        self.reused_obs: dict[str, int] = defaultdict(int)      # timings.cache_n observado
        # t2426/F-099: profundidade EFETIVA do draft por (modelo pedido, backend), acumulada
        # dos `timings` da resposta. `draft_rounds` = predicted_n - draft_n_accepted (rodadas
        # de verificacao); a razao `draft_tokens / draft_rounds` e' a metrica `draft/rodada`
        # (t2423 §3). Guarda os aditivos para o Prometheus poder re-agregar (rate/sum) — a
        # gauge pronta e' conveniencia.
        self.draft_tokens: dict[tuple[str, str], int] = defaultdict(int)
        self.draft_accepted: dict[tuple[str, str], int] = defaultdict(int)
        self.draft_rounds: dict[tuple[str, str], int] = defaultdict(int)
        # t2377 item 6 (t2369 sug. 2): prefixo reaproveitavel medido no request-log tambem no
        # expositor. `prefix_reusable` = (origem, produto, slot) -> tokens; `slot` e' `backend`
        # (o escolhido) ou `best_other` (teto do parque). Contagem de requests medidos junto:
        # sem ela, um total pequeno parece pouco prefixo e e' so pouca cobertura.
        self.prefix_reusable: dict[tuple[str, str, str], int] = defaultdict(int)
        self.prefix_reusable_requests: dict[tuple[str, str], int] = defaultdict(int)
        self.aff_route: dict[str, int] = defaultdict(int)       # owner | skipped | cold
        self.aff_result: dict[tuple[str, str], int] = defaultdict(int)  # hit | miss por backend
        self.modes: dict[str, tuple[str, bool, bool]] = {}       # backend -> (modo, trocando, quebrado)
        self.switch_total: dict[tuple[str, str, str, str], int] = defaultdict(int)
        self.switch_sum: dict[str, float] = defaultdict(float)
        self.switch_count: dict[str, int] = defaultdict(int)
        self.switch_fail: dict[tuple[str, str], int] = defaultdict(int)
        self.slot_ops: dict[tuple[str, str, str], int] = defaultdict(int)
        self.handoffs: dict[str, int] = defaultdict(int)
        self.stage_sum: dict[str, float] = defaultdict(float)
        self.stage_count: dict[str, int] = defaultdict(int)
        self.http_requests: dict[tuple[str, str], int] = defaultdict(int)
        self.kv_refusals: dict[str, int] = defaultdict(int)
        self.duration_sum: dict[str, float] = defaultdict(float)
        self.duration_count: dict[str, int] = defaultdict(int)
        self.duration_bucket: dict[tuple[str, float], int] = defaultdict(int)
        self.request_n: dict[tuple[str, str], int] = defaultdict(int)
        self.schema_events: dict[tuple[str, str], int] = defaultdict(int)   # t1526: (acao, motivo)
        # t1856: backpressure de KV sujo (espera em vez de 503 imediato) e saida do fence por epoch.
        self.dirty_waits: dict[tuple[str, str], int] = defaultdict(int)      # (backend, settled|timeout)
        self.dirty_fences: dict[tuple[str, str], int] = defaultdict(int)     # (backend, motivo)
        # t2098/R7: router de unidade (modo do parque, troca, admissao, handoff v4).
        self.unit_mode: tuple[str, str | None, bool] = ("", None, False)     # (modo, alvo, quebrado)
        self.unit_switches: dict[tuple[str, str, str], int] = defaultdict(int)   # (from, to, result)
        self.unit_switch_sum: float = 0.0
        self.unit_switch_count: int = 0
        self.unit_switch_fails: dict[tuple[str, str], int] = defaultdict(int)    # (to, step)
        self.unit_admissions: dict[tuple[str, str, str], int] = defaultdict(int)  # (backend, result, motivo)
        self.unit_handoffs: dict[str, int] = defaultdict(int)                    # ok|failed|rejected
        self.unit_states: dict[tuple[str, str, str], int] = defaultdict(int)     # (backend, op, result)
        # t2401 (t2395 sug. 1): `pool_unit_save_total{result}` separa o save que derivou os
        # tokens do `kv_capacity` (o caminho do BUG-1 da t2393) do save normal. Antes so o
        # journal dizia "derivou N tokens" — agora o canario detecta a volta sem varrer log.
        self.unit_save: dict[str, int] = defaultdict(int)                        # derived_kv_capacity|task|…
        # t2405/F-055: recusas de restore por layout de estado (blob x engine), por motivo.
        # `state_layout_mismatch` = os dois lados anunciam ids diferentes;
        # `state_layout_unknown` = blob legado sem id contra engine que publica id.
        self.state_layout_refusals: dict[tuple[str, str], int] = defaultdict(int)  # (backend, motivo)
        # R0: scheduler global por sessao, estado das placas e migracao any-to-any.
        self.scheduler_boards: dict[str, tuple[str, str, str, bool | None]] = {}  # backend -> (setup, product, status, thermal_ok|None)
        self.scheduler_queue_depth: int = 0
        self.scheduler_admissions: dict[tuple[str, str, str], int] = defaultdict(int)
        self.scheduler_migrations: dict[tuple[str, str], int] = defaultdict(int)
        self.scheduler_migration_sum: float = 0.0
        self.scheduler_migration_count: int = 0
        self.scheduler_tokens_saved: int = 0
        self.scheduler_cold_fallbacks: dict[str, int] = defaultdict(int)
        self.scheduler_setup_switches: dict[tuple[str, str, str], int] = defaultdict(int)
        # t2487: MOTIVO da troca ("on-demand", "on-demand-back", "on-demand-idle", "manual",
        # "demand", ...) separado do RESULTADO (ok/drain_timeout/failed). O label `reason`
        # entra no mesmo contador; `result` fica (dashboards e guards da t2160 ja' o leem).
        self.scheduler_setup_switch_reasons: dict[tuple[str, str, str], int] = defaultdict(int)
        # t2487: flapping — trocas concluidas dentro de `SETUP_FLAP_WINDOW_S`. A definicao e'
        # a do alerta (mais de `SETUP_FLAP_MAX` trocas em 15 min); a gauge e o contador sao
        # publicados SEMPRE que o scheduler publica, para o alerta existir antes do 1o caso.
        self.scheduler_setup_switch_at: deque[float] = deque()
        self.scheduler_setup_flaps: dict[str, int] = defaultdict(int)
        self.scheduler_backpressures: dict[str, int] = defaultdict(int)
        # t2155/R1d: cofre de snapshots v4 (TTL/LRU) — gauge de bytes e despejos por motivo.
        self.scheduler_vault_bytes: int = 0
        self.scheduler_vault_evictions: dict[str, int] = defaultdict(int)
        # t2503/F-298: transferencias do cofre para o tier frio (demote/promote) e a copia
        # de volta. Nome proprio: mudar o label de `scheduler_vault_evictions` quebraria o
        # contrato/dashboards da t2155.
        self.scheduler_vault_transfers: dict[tuple[str, str], int] = defaultdict(int)
        # t2509 #1 (sugestao #1 da t2501): cada TENTATIVA de save de snapshot residente,
        # por resultado e motivo: `ok`, `refused` com o motivo (`engine` = a engine recusou
        # o POST de save — o `save_recusado` do journal —, `no_space` = a guarda do tmpfs,
        # `envelope` = operacao terminal sem `completed`, `transport` = erro de transporte,
        # `precheck` = recusa antes de chamar a engine). Em 30/11 18:21 o 503 so' era
        # diagnosticavel pelo journal do 27B/35B; agora a recusa tem serie propria e o
        # `/stats.scheduler.vault.saves` mostra a mesma contagem por motivo.
        self.scheduler_vault_saves: dict[tuple[str, str], int] = defaultdict(int)
        # G4b/t2299: sessoes virtuais acima de np (flag OFF; nada e publicado desligado).
        self.scheduler_virtual_evictions: dict[tuple[str, str, str], int] = defaultdict(int)
        self.scheduler_virtual_restores: dict[tuple[str, str], int] = defaultdict(int)
        # t2395: sessoes `vram` fantasmas corrigidas contra o `/slots` (epoch/setup).
        self.scheduler_virtual_reconciled: dict[str, int] = defaultdict(int)
        # t2413 item 2: gauge `pool_virtual_reconcile_pending{backend}` (None = nunca
        # publicado: scheduler sem G4b). 0 e' valor legitimo (nada pendente).
        self.scheduler_virtual_pending: dict[str, int] | None = None
        # t2460/F-152: leituras de `/slots` que estouraram `reconcile_timeout_s` na
        # reconciliacao, por placa. O `/stats` ja' mostrava a causa
        # (`slots_view_timeouts`), mas num dict do processo: o contador Prometheus
        # persistido (t2401) deixa o guard ver a subida sem abrir o `/stats`.
        self.virtual_view_timeouts: dict[str, int] = defaultdict(int)
        # t2413 item 3: contadores da prova de journal de cada ponte, por backend
        # (backend -> (reads, degraded_total, failed_total, bytes_last)).
        self.health_bridge_journal: dict[str, tuple[int, int, int, int]] = {}
        self.scheduler_virtual_resident: tuple[int, int, int] | None = None  # (vram, host, bytes)
        # t2314: recusas da admissao por motivo (`host_cap`/`too_large`/`victim_busy`/
        # `park_failed`/`no_victim`/`no_kv_persist`) — o que o alerta do canario le.
        self.scheduler_virtual_refused: dict[str, int] = {}
        # t2401: tempo sob fence por backend (t1856 dirty / t2154 dreno / t2275 gpu_window).
        self.fences = FenceTracker()
        # t2401 item 3: retrato do detector de canario sem exposicao (None = nunca amostrado).
        self.canary_exposure: dict | None = None
        self.metrics_errors: int = 0
        # t1762: TTFT (timings.prompt_ms do engine) por backend, janela curta para o p95 do
        # escalonador de testes. So amostra de resposta real; nunca conteudo.
        self.ttft_ms: dict[str, deque] = defaultdict(lambda: deque(maxlen=50))

    def _safe(self, fn, *args) -> None:
        try:
            fn(*args)
        except Exception:
            try:
                self.metrics_errors += 1
            except Exception:
                pass

    def http_request(self, route: str, status: str) -> None:
        self.http_requests[(route, status)] += 1

    def kv_refusal(self, route: str) -> None:
        self.kv_refusals[route] += 1

    def schema_event(self, action: str, reason: str, n: int = 1) -> None:
        """Reparo de JSON Schema antes do forward (t1526). Só contagem: nunca o texto do pattern."""
        self.schema_events[(action, reason)] += n

    def duration(self, route: str, seconds: float) -> None:
        self.duration_sum[route] += seconds
        self.duration_count[route] += 1
        for b in BUCKETS:
            if seconds <= b:
                self.duration_bucket[(route, b)] += 1

    def request_n_observe(self, route: str, value) -> None:
        bucket = "missing" if value is None else ("n=1" if type(value) is int and value == 1 else
                                                    "n>1" if type(value) is int and value > 1 else None)
        if bucket is not None:
            self.request_n[(route, bucket)] += 1

    def handoff_stages(self, stages: dict[str, float]) -> None:
        for k, v in stages.items():
            self.stage_sum[k] += v
            self.stage_count[k] += 1

    def set_mode(self, backend: str, mode: str, switching: bool, broken: bool) -> None:
        self.modes[backend] = (mode, switching, broken)

    def mode_switch(self, backend: str, frm: str, to: str, result: str, seconds: float, step: str = "") -> None:
        self.switch_total[(backend, frm, to, result)] += 1
        if result in ("ok", "failed"):
            self.switch_sum[backend] += seconds
            self.switch_count[backend] += 1
        if step:
            self.switch_fail[(backend, step)] += 1

    def slot_op(self, backend: str, op: str, result: str) -> None:
        self.slot_ops[(backend, op, result)] += 1

    def decision(self, backend: str, reason: str) -> None:
        self.decisions[(backend, reason)] += 1

    def probe(self, stage: str, seconds: float, backend: str = "", err: bool = False) -> None:
        self.probe_sum[stage] += seconds
        self.probe_count[stage] += 1
        if err:
            self.probe_err[(stage, backend)] += 1

    def affinity_route(self, outcome: str, backend: str, predicted: int) -> None:
        self.aff_route[outcome] += 1
        if predicted > 0:
            self.reused_est[backend] += predicted

    def affinity_result(self, backend: str, predicted: int, observed: int | None) -> None:
        """Acerto = servidor reaproveitou >= 50% do previsto (cache_n do timings da resposta)."""
        if observed is None or predicted <= 0:
            return
        self.reused_obs[backend] += observed
        self.aff_result[(backend, "hit" if observed >= 0.5 * predicted else "miss")] += 1

    def draft_observe(self, record: dict) -> None:
        """t2426/F-099: acumula a profundidade efetiva do draft de um request (`request_log`).

        Le o `draft` derivado por `request_log.draft_depth` (`n`, `accepted`, `rounds`) e o
        par (modelo pedido, backend). Registro sem `draft` (engine sem spec-dec, ou `timings`
        sem `draft_n_accepted`) nao conta — cobertura parcial aparece como ausencia de serie.
        """
        if not isinstance(record, dict):
            return
        draft = record.get("draft")
        if not isinstance(draft, dict):
            return
        values = []
        for field in ("n", "accepted", "rounds"):
            value = draft.get(field)
            if type(value) is not int or value < 0:
                return
            values.append(value)
        n, accepted, rounds = values
        # Sem rodada ou sem proposta nao existe "por rodada" — nao cria serie (nem chave zerada).
        if n <= 0 or rounds <= 0:
            return
        key = (_label_value(record.get("model")), _label_value(record.get("backend")))
        self.draft_tokens[key] += n
        self.draft_accepted[key] += accepted
        self.draft_rounds[key] += rounds

    def prefix_reusable_observe(self, origin, product, backend=None, best_other=None) -> None:
        """t2377 item 6: contadores de `prefix_reusable_tokens` (t2369) por origem.

        `origin` = ``campaign`` quando o registro declara `origin.campaign`; qualquer outro
        caso (inclusive trafego antigo sem cabecalho) = ``real`` — a MESMA classificacao do
        `request_log_gate`, para metrica e gate contarem o mesmo conjunto. `product` = rotulo
        do produto do board (``unknown`` quando o parque nao declara). Publica os tokens do
        backend escolhido (``slot=backend``) e do melhor OUTRO slot (``slot=best_other``, o
        teto do parque) e a contagem de requests medidos (`None` = nao medido, nao conta).
        """
        def _count(value):
            return value if type(value) is int and value >= 0 else None

        chosen, ceiling = _count(backend), _count(best_other)
        if chosen is None and ceiling is None:
            return
        origin_lbl, product_lbl = _label_value(origin), _label_value(product)
        self.prefix_reusable_requests[(origin_lbl, product_lbl)] += 1
        if chosen is not None:
            self.prefix_reusable[(origin_lbl, product_lbl, "backend")] += chosen
        if ceiling is not None:
            self.prefix_reusable[(origin_lbl, product_lbl, "best_other")] += ceiling

    def ttft(self, backend: str, seconds: float, window: int = 0) -> None:
        """Amostra de TTFT (s) de uma resposta real; janela limitada (p95 do escalonador)."""
        if not backend or seconds is None or seconds < 0:
            return
        d = self.ttft_ms[backend]
        if window and window != d.maxlen:
            self.ttft_ms[backend] = d = deque(d, maxlen=int(window))
        d.append(float(seconds))

    def ttft_p95(self, backend: str) -> float | None:
        d = self.ttft_ms.get(backend)
        if not d:
            return None
        vals = sorted(d)
        idx = max(0, min(len(vals) - 1, int(math.ceil(0.95 * len(vals))) - 1))
        return float(vals[idx])

    def dirty_wait(self, backend: str, outcome: str) -> None:
        """t1856: outcome=settled (writer/save terminou dentro do teto) | timeout (503 depois do teto)."""
        self.dirty_waits[(backend, outcome)] += 1

    def dirty_fence_release(self, backend: str, reason: str) -> None:
        """t1856: fence de KV sujo liberado com prova de perda (engine/epoch mudou)."""
        self.dirty_fences[(backend, reason)] += 1

    def fence_sample(self, now: float, states: dict[str, set[str]]) -> None:
        """t2401 item 4: amostra do tempo sob fence (`dirty`/`drain`/`gpu_window`)."""
        self.fences.sample(now, states)

    def set_canary_exposure(self, sample: dict | None) -> None:
        """t2401 item 3: publica o jejum do canario G4b (`pool_canary_unexposed_seconds`)."""
        if isinstance(sample, dict):
            self.canary_exposure = dict(sample)

    # -- t2401 item 2: retrato persistido (sobrevive ao restart) ---------
    def counters_payload(self) -> dict:
        """Contadores monotonos deste processo no formato do `CounterStore`.

        t2429 (F-102): o trio do draft (`pool_draft_tokens_total`/`_accepted_total`/
        `_rounds_total`, t2426/F-099) entra no retrato. Sem ele um restart do pool zerava a
        profundidade efetiva (`draft/rodada`) e a serie recomeçava do zero no meio do dia —
        exatamente o defeito que a t2401 fechou para `unit_state_ops`/`virtual_slots`.
        """
        return {
            "unit_state_ops": [[b, op, r, n] for (b, op, r), n in sorted(self.unit_states.items())],
            "unit_save": dict(sorted(self.unit_save.items())),
            "state_layout_refusals": [[b, why, n]
                                      for (b, why), n in sorted(self.state_layout_refusals.items())],
            "virtual_evictions": [[b, why, r, n]
                                  for (b, why, r), n in sorted(self.scheduler_virtual_evictions.items())],
            "virtual_restores": [[b, r, n] for (b, r), n in sorted(self.scheduler_virtual_restores.items())],
            "virtual_refused": dict(sorted(self.scheduler_virtual_refused.items())),
            "virtual_reconciled": dict(sorted(self.scheduler_virtual_reconciled.items())),
            # t2460/F-152: `pool_virtual_slots_view_timeout_total{backend}` — sem entrar no
            # retrato, um restart do pool apagava a causa (e o guard so' veria o `/stats`).
            "virtual_view_timeouts": dict(sorted(self.virtual_view_timeouts.items())),
            # t2509 #1: save/recusa de snapshot sobrevive ao restart (o alerta ve a serie
            # continua; sem isso um restart apagava a recusa da engine).
            "vault_saves": [[r, why, n] for (r, why), n in sorted(self.scheduler_vault_saves.items())],
            # t2429 (F-102): draft por (modelo pedido, backend) — aditivos do `draft/rodada`.
            "draft_tokens": [[m, b, n] for (m, b), n in sorted(self.draft_tokens.items())],
            "draft_accepted": [[m, b, n] for (m, b), n in sorted(self.draft_accepted.items())],
            "draft_rounds": [[m, b, n] for (m, b), n in sorted(self.draft_rounds.items())],
        }

    def restore_counters(self, data: dict | None) -> int:
        """Reaplica o retrato do processo anterior (soma — o restart conta de onde parou)."""
        if not isinstance(data, dict):
            return 0
        restored = 0
        for row in data.get("unit_state_ops") or ():
            try:
                backend, op, result, n = row
                n = int(n)
            except (TypeError, ValueError):
                continue
            if n <= 0:
                continue
            self.unit_states[(str(backend), str(op), str(result))] += n
            restored += 1
        for result, n in dict(data.get("unit_save") or {}).items():
            n = int(n or 0)
            if n > 0:
                self.unit_save[str(result)] += n
                restored += 1
        for row in data.get("state_layout_refusals") or ():
            try:
                backend, why, n = row
                n = int(n)
            except (TypeError, ValueError):
                continue
            if n > 0:
                self.state_layout_refusals[(str(backend), str(why))] += n
                restored += 1
        for row in data.get("virtual_evictions") or ():
            try:
                backend, why, result, n = row
                n = int(n)
            except (TypeError, ValueError):
                continue
            if n > 0:
                self.scheduler_virtual_evictions[(str(backend), str(why), str(result))] += n
                restored += 1
        for row in data.get("virtual_restores") or ():
            try:
                backend, result, n = row
                n = int(n)
            except (TypeError, ValueError):
                continue
            if n > 0:
                self.scheduler_virtual_restores[(str(backend), str(result))] += n
                restored += 1
        for reason, n in dict(data.get("virtual_refused") or {}).items():
            n = int(n or 0)
            if n > 0:
                self.scheduler_virtual_refused[str(reason)] = (
                    self.scheduler_virtual_refused.get(str(reason), 0) + n)
                restored += 1
        for backend, n in dict(data.get("virtual_reconciled") or {}).items():
            n = int(n or 0)
            if n > 0:
                self.scheduler_virtual_reconciled[str(backend)] += n
                restored += 1
        # t2460/F-152: o contador de estouro de `/slots` volta somado (monotonico).
        for row in data.get("vault_saves") or ():
            try:
                result, reason, n = row
                n = int(n)
            except (TypeError, ValueError):
                continue
            if n > 0:
                self.scheduler_vault_saves[(str(result), str(reason))] += n
                restored += 1
        for backend, n in dict(data.get("virtual_view_timeouts") or {}).items():
            try:
                n = int(n or 0)
            except (TypeError, ValueError):
                continue
            if n > 0:
                self.virtual_view_timeouts[str(backend)] += n
                restored += 1
        # t2429 (F-102): o trio do draft volta somado (contador monotonico por processo).
        for campo, alvo in (("draft_tokens", self.draft_tokens),
                            ("draft_accepted", self.draft_accepted),
                            ("draft_rounds", self.draft_rounds)):
            for row in data.get(campo) or ():
                try:
                    model, backend, n = row
                    n = int(n)
                except (TypeError, ValueError):
                    continue
                if n > 0:
                    alvo[(str(model), str(backend))] += n
                    restored += 1
        return restored

    # -- t2098/R7: router de unidade ----------------------------------
    def set_unit_mode(self, mode: str, switching: str | None, broken: bool) -> None:
        self.unit_mode = (mode, switching, broken)

    def unit_switch(self, frm: str, to: str, result: str, seconds: float = 0.0) -> None:
        self.unit_switches[(frm, to, result)] += 1
        if result in ("ok", "failed"):
            self.unit_switch_sum += seconds
            self.unit_switch_count += 1

    def unit_switch_fail(self, to: str, step: str) -> None:
        self.unit_switch_fails[(to, step)] += 1

    def unit_admission(self, backend: str, result: str, reason: str) -> None:
        self.unit_admissions[(backend, result, reason)] += 1

    def unit_handoff(self, result: str) -> None:
        self.unit_handoffs[result] += 1

    def unit_state(self, backend: str, op: str, result: str) -> None:
        self.unit_states[(backend, op, result)] += 1

    def unit_save_result(self, result: str, n: int = 1) -> None:
        """t2401 (t2395 sug. 1): como o `save()` chegou aos tokens (`derived_kv_capacity`, ...)."""
        self.unit_save[str(result)] += max(0, int(n))

    def state_layout_refusal(self, backend: str, reason: str) -> None:
        """t2405/F-055: restore recusada antes de tentar por layout de estado."""
        self.state_layout_refusals[(str(backend or ""), str(reason or "unknown"))] += 1

    # -- R0: scheduler global -----------------------------------------
    def set_scheduler_board(self, backend: str, setup: str, product: str, status: str,
                            thermal_ok: bool | None = None) -> None:
        self.scheduler_boards[backend] = (
            setup, product, status, None if thermal_ok is None else bool(thermal_ok),
        )

    def set_scheduler_queue_depth(self, depth: int) -> None:
        self.scheduler_queue_depth = int(depth)

    def scheduler_admission(self, backend: str, priority: str, outcome: str) -> None:
        self.scheduler_admissions[(backend, priority, outcome)] += 1

    def scheduler_migration(self, trigger: str, outcome: str, seconds: float,
                            tokens_saved: int = 0, cold_reason: str = "") -> None:
        self.scheduler_migrations[(trigger, outcome)] += 1
        self.scheduler_migration_sum += float(seconds)
        self.scheduler_migration_count += 1
        self.scheduler_tokens_saved += max(0, int(tokens_saved))
        if cold_reason:
            self.scheduler_cold_fallbacks[cold_reason] += 1

    def scheduler_setup_switch(self, frm: str, to: str, result: str,
                               reason: str = "manual", now: float | None = None) -> None:
        """Conta a troca por (from, to, result) E por motivo; alimenta o detector de flap."""
        self.scheduler_setup_switches[(frm, to, result)] += 1
        self.scheduler_setup_switch_reasons[(frm, to, reason)] += 1
        if result != "ok":
            return                      # tentativa falha nao e' "troca" (nao pagou o custo)
        at = time.monotonic() if now is None else float(now)
        self.scheduler_setup_switch_at.append(at)
        self._prune_setup_switches(at)
        if len(self.scheduler_setup_switch_at) > SETUP_FLAP_MAX:
            self.scheduler_setup_flaps[f"{frm}->{to}"] += 1

    def _prune_setup_switches(self, now: float) -> None:
        horizon = now - SETUP_FLAP_WINDOW_S
        while self.scheduler_setup_switch_at and self.scheduler_setup_switch_at[0] < horizon:
            self.scheduler_setup_switch_at.popleft()

    def scheduler_setup_switches_in_window(self, now: float | None = None) -> int:
        at = time.monotonic() if now is None else float(now)
        self._prune_setup_switches(at)
        return len(self.scheduler_setup_switch_at)

    def setup_flap(self, product: str) -> None:
        """Registra um EPISODIO de flapping (a politica detectou; ver `ondemand`)."""
        self.scheduler_setup_flaps[product] += 1

    def scheduler_backpressure(self, action: str) -> None:
        self.scheduler_backpressures[action] += 1

    # -- R1d: cofre de snapshots v4 (t2155) ---------------------------
    def set_scheduler_vault(self, nbytes: int) -> None:
        self.scheduler_vault_bytes = max(0, int(nbytes))

    def scheduler_vault_eviction(self, reason: str) -> None:
        self.scheduler_vault_evictions[reason] += 1

    def scheduler_vault_transfer(self, direction: str, result: str) -> None:
        """t2503/F-298: transferencia cofre <-> tier frio (`direction`=demote|promote)."""
        self.scheduler_vault_transfers[(str(direction), str(result))] += 1

    def scheduler_vault_save(self, result: str, reason: str = "ok") -> None:
        """t2509 #1: tentativa de save de snapshot residente (`result`=ok|refused)."""
        self.scheduler_vault_saves[(str(result), str(reason))] += 1

    # -- G4b/t2299: sessoes virtuais (flag OFF por padrao) --------------
    def scheduler_virtual_eviction(self, backend: str, reason: str, result: str) -> None:
        self.scheduler_virtual_evictions[(backend, reason, result)] += 1

    def scheduler_virtual_restore(self, backend: str, result: str) -> None:
        self.scheduler_virtual_restores[(backend, result)] += 1

    def scheduler_virtual_reconcile(self, backend: str, n: int) -> None:
        """Quantas sessoes `vram` a reconciliacao marcou `absent` (t2395)."""
        if int(n) > 0:
            self.scheduler_virtual_reconciled[backend] += int(n)

    def set_scheduler_virtual(self, resident: int, host: int, host_bytes: int,
                              refused: dict[str, int] | None = None) -> None:
        self.scheduler_virtual_resident = (max(0, int(resident)), max(0, int(host)),
                                           max(0, int(host_bytes)))
        if refused is not None:
            self.scheduler_virtual_refused = {str(k): max(0, int(v))
                                              for k, v in refused.items() if v}

    def virtual_view_timeout(self, backend: str) -> None:
        """t2460/F-152: uma leitura de `/slots` estourou o prazo na reconciliacao."""
        self.virtual_view_timeouts[str(backend)] += 1

    def set_virtual_reconcile_pending(self, pending: dict[str, int] | None) -> None:
        """t2413 item 2: pendencia de reconciliacao por backend (0/1) no `/metrics`."""
        if pending is None:
            self.scheduler_virtual_pending = None
            return
        self.scheduler_virtual_pending = {str(b): (1 if int(v) else 0)
                                          for b, v in sorted(pending.items())}

    def set_health_bridge_journal(self, backend: str, *, reads: int = 0, degraded: int = 0,
                                  failed: int = 0, bytes_last: int = 0) -> None:
        """t2413 item 3: contadores da prova de journal da PONTE, por backend.

        Sao os numeros que o `/health` da ponte publica (`journal_reads`,
        `journal_degraded_total`, `journal_failed_total`, `journal_bytes_last`). O pool
        so espelha: contador reinicia se a ponte reiniciar (e' o sinal de restart).
        """
        self.health_bridge_journal[str(backend)] = (
            max(0, int(reads)), max(0, int(degraded)), max(0, int(failed)),
            max(0, int(bytes_last)),
        )

    def request(self, backend: str, status: str, seconds: float) -> None:
        self.requests[(backend, status)] += 1
        self.lat_sum[backend] += seconds
        self.lat_count[backend] += 1
        for b in BUCKETS:
            if seconds <= b:
                self.lat_bucket[(backend, b)] += 1

    def render(self, states) -> str:
        o: list[str] = []
        o.append("# TYPE pool_http_requests_total counter")
        for (route, status), value in sorted(self.http_requests.items()):
            o.append(f"pool_http_requests_total{_lbl(route=route, status=status)} {value}")
        o.append("# HELP pool_kv_admission_refusals_total Upstream refusal events; retries may produce multiple events per HTTP request.")
        o.append("# TYPE pool_kv_admission_refusals_total counter")
        for route, value in sorted(self.kv_refusals.items()):
            o.append(f"pool_kv_admission_refusals_total{_lbl(route=route)} {value}")
        o.append("# TYPE pool_request_duration_seconds histogram")
        for route in sorted(self.duration_count):
            for b in BUCKETS:
                le = "+Inf" if b == float("inf") else str(b)
                o.append(f"pool_request_duration_seconds_bucket{_lbl(route=route, le=le)} {self.duration_bucket[(route, b)]}")
            o.append(f"pool_request_duration_seconds_sum{_lbl(route=route)} {self.duration_sum[route]:.6f}")
            o.append(f"pool_request_duration_seconds_count{_lbl(route=route)} {self.duration_count[route]}")
        o.append("# TYPE pool_schema_normalizations_total counter")
        for (action, reason), value in sorted(self.schema_events.items()):
            o.append(f"pool_schema_normalizations_total{_lbl(action=action, reason=reason)} {value}")
        if self.dirty_waits or self.dirty_fences:
            o.append("# TYPE pool_dirty_wait_total counter")
            for (backend, outcome), value in sorted(self.dirty_waits.items()):
                o.append(f"pool_dirty_wait_total{_lbl(backend=backend, result=outcome)} {value}")
            o.append("# TYPE pool_dirty_fence_release_total counter")
            for (backend, reason), value in sorted(self.dirty_fences.items()):
                o.append(f"pool_dirty_fence_release_total{_lbl(backend=backend, reason=reason)} {value}")
        o.append("# TYPE pool_request_n_total counter")
        for (route, bucket), value in sorted(self.request_n.items()):
            o.append(f"pool_request_n_total{_lbl(route=route, n_bucket=bucket)} {value}")
        o.append(f"# TYPE pool_metrics_errors_total counter")
        o.append(f"pool_metrics_errors_total {self.metrics_errors}")
        o.append("# TYPE pool_handoff_total counter")
        for result, count in sorted(self.handoffs.items()):
            o.append(f"pool_handoff_total{_lbl(result=result)} {count}")
        o.append("# TYPE pool_handoff_stage_seconds summary")
        for k in sorted(self.stage_count):
            o.append(f"pool_handoff_stage_seconds_sum{_lbl(stage=k)} {self.stage_sum[k]:.6f}")
            o.append(f"pool_handoff_stage_seconds_count{_lbl(stage=k)} {self.stage_count[k]}")
        o.append("# TYPE pool_requests_total counter")
        for (b, s), v in sorted(self.requests.items()):
            o.append(f"pool_requests_total{_lbl(backend=b, status=s)} {v}")
        o.append("# TYPE pool_route_decisions_total counter")
        for (b, r), v in sorted(self.decisions.items()):
            o.append(f"pool_route_decisions_total{_lbl(backend=b, reason=r)} {v}")
        o.append("# TYPE pool_request_seconds histogram")
        for b in sorted(self.lat_count):
            for le in BUCKETS:
                les = "+Inf" if le == float("inf") else str(le)
                o.append(f"pool_request_seconds_bucket{_lbl(backend=b, le=les)} {self.lat_bucket[(b, le)]}")
            o.append(f"pool_request_seconds_sum{_lbl(backend=b)} {self.lat_sum[b]:.6f}")
            o.append(f"pool_request_seconds_count{_lbl(backend=b)} {self.lat_count[b]}")
        o.append("# TYPE pool_prefix_reused_tokens_estimated_total counter")
        for b, v in sorted(self.reused_est.items()):
            o.append(f"pool_prefix_reused_tokens_estimated_total{_lbl(backend=b)} {v}")
        o.append("# TYPE pool_prefix_reused_tokens_observed_total counter")
        for b, v in sorted(self.reused_obs.items()):
            o.append(f"pool_prefix_reused_tokens_observed_total{_lbl(backend=b)} {v}")
        o.append("# TYPE pool_affinity_route_total counter")
        for k, v in sorted(self.aff_route.items()):
            o.append(f"pool_affinity_route_total{_lbl(outcome=k)} {v}")
        o.append("# TYPE pool_affinity_result_total counter")
        for (b, k), v in sorted(self.aff_result.items()):
            o.append(f"pool_affinity_result_total{_lbl(backend=b, result=k)} {v}")
        # t2426/F-099: profundidade efetiva do draft (`draft/rodada`) por modelo pedido.
        if self.draft_rounds:
            o.append("# HELP pool_draft_per_round Profundidade efetiva do draft (tokens propostos "
                     "por rodada de verificacao): draft_n / (predicted_n - draft_n_accepted), "
                     "acumulado desde o start do processo, dos `timings` da propria resposta "
                     "(sem -lv 5).")
            o.append("# TYPE pool_draft_per_round gauge")
            for key, rounds in sorted(self.draft_rounds.items()):
                if rounds <= 0:
                    continue
                model, backend = key
                o.append(f"pool_draft_per_round{_lbl(model=model, backend=backend)} "
                         f"{self.draft_tokens[key] / rounds:.4f}")
            o.append("# TYPE pool_draft_tokens_total counter")
            for (model, backend), v in sorted(self.draft_tokens.items()):
                o.append(f"pool_draft_tokens_total{_lbl(model=model, backend=backend)} {v}")
            o.append("# TYPE pool_draft_accepted_total counter")
            for (model, backend), v in sorted(self.draft_accepted.items()):
                o.append(f"pool_draft_accepted_total{_lbl(model=model, backend=backend)} {v}")
            o.append("# TYPE pool_draft_rounds_total counter")
            for (model, backend), v in sorted(self.draft_rounds.items()):
                o.append(f"pool_draft_rounds_total{_lbl(model=model, backend=backend)} {v}")
        # t2377 item 6 (t2369 sug. 2): prefixo reaproveitavel medido pelo probe exp24.
        if self.prefix_reusable or self.prefix_reusable_requests:
            o.append("# HELP pool_prefix_reusable_tokens_total Tokens do prompt que ja casavam com "
                     "prefixo residente (probe exp24), por origem e slot (backend escolhido | "
                     "best_other = teto do parque).")
            o.append("# TYPE pool_prefix_reusable_tokens_total counter")
            for (origin, product, slot), v in sorted(self.prefix_reusable.items()):
                o.append(f"pool_prefix_reusable_tokens_total"
                         f"{_lbl(origin=origin, product=product, slot=slot)} {v}")
            o.append("# TYPE pool_prefix_reusable_requests_total counter")
            for (origin, product), v in sorted(self.prefix_reusable_requests.items()):
                o.append(f"pool_prefix_reusable_requests_total"
                         f"{_lbl(origin=origin, product=product)} {v}")
        o.append("# TYPE pool_probe_seconds summary")
        for st_ in sorted(self.probe_count):
            o.append(f"pool_probe_seconds_sum{_lbl(stage=st_)} {self.probe_sum[st_]:.6f}")
            o.append(f"pool_probe_seconds_count{_lbl(stage=st_)} {self.probe_count[st_]}")
        o.append("# TYPE pool_probe_errors_total counter")
        for (st_, b), v in sorted(self.probe_err.items()):
            o.append(f"pool_probe_errors_total{_lbl(stage=st_, backend=b)} {v}")
        o.append("# TYPE pool_queue_depth gauge")
        for st in states:
            o.append(f"pool_queue_depth{_lbl(backend=st.cfg.name)} {st.queued}")
        o.append("# TYPE pool_inflight gauge")
        for st in states:
            o.append(f"pool_inflight{_lbl(backend=st.cfg.name)} {st.inflight}")
        o.append("# TYPE pool_backend_up gauge")
        for st in states:
            o.append(f"pool_backend_up{_lbl(backend=st.cfg.name)} {1 if st.healthy else 0}")
        o.append("# TYPE pool_service_seconds_avg gauge")
        for st in states:
            o.append(f"pool_service_seconds_avg{_lbl(backend=st.cfg.name)} {st.avg_s:.3f}")
        o.append("# TYPE pool_ttft_p95_seconds gauge")
        for b in sorted(self.ttft_ms):
            p95 = self.ttft_p95(b)
            o.append(f"pool_ttft_p95_seconds{_lbl(backend=b)} {p95 if p95 is not None else 'NaN'}")
            o.append(f"pool_ttft_samples{_lbl(backend=b)} {len(self.ttft_ms[b])}")
        if self.modes or self.switch_total:
            o.append("# TYPE pool_mode_switch_total counter")
            for (b, f, t, r), v in sorted(self.switch_total.items()):
                o.append(f"pool_mode_switch_total{_lbl(backend=b, **{'from': f}, to=t, result=r)} {v}")
            o.append("# TYPE pool_mode_switch_seconds summary")
            for b in sorted(self.switch_count):
                o.append(f"pool_mode_switch_seconds_sum{_lbl(backend=b)} {self.switch_sum[b]:.6f}")
                o.append(f"pool_mode_switch_seconds_count{_lbl(backend=b)} {self.switch_count[b]}")
            o.append("# TYPE pool_mode_switch_failures_total counter")
            for (b, step), v in sorted(self.switch_fail.items()):
                o.append(f"pool_mode_switch_failures_total{_lbl(backend=b, step=step)} {v}")
            o.append("# TYPE pool_mode_slot_ops_total counter")
            for (b, op, r), v in sorted(self.slot_ops.items()):
                o.append(f"pool_mode_slot_ops_total{_lbl(backend=b, op=op, result=r)} {v}")
            o.append("# TYPE pool_backend_mode gauge")
            for b, (m, _sw, _br) in sorted(self.modes.items()):
                o.append(f"pool_backend_mode{_lbl(backend=b, mode=m)} 1")
            o.append("# TYPE pool_mode_switching gauge")
            for b, (_m, sw, _br) in sorted(self.modes.items()):
                o.append(f"pool_mode_switching{_lbl(backend=b)} {1 if sw else 0}")
        if self.unit_save:
            o.append("# HELP pool_unit_save_total Como o `save()` da unidade chegou aos tokens "
                     "(derived_kv_capacity = slot restaurado sem tarefa; t2395/t2401).")
            o.append("# TYPE pool_unit_save_total counter")
            for result, v in sorted(self.unit_save.items()):
                o.append(f"pool_unit_save_total{_lbl(result=result)} {v}")
        if self.state_layout_refusals:
            o.append("# HELP pool_state_layout_refusals_total Restores recusadas ANTES de tentar "
                     "por layout de estado do blob != engine (F-055/t2405).")
            o.append("# TYPE pool_state_layout_refusals_total counter")
            for (b, why), v in sorted(self.state_layout_refusals.items()):
                o.append(f"pool_state_layout_refusals_total{_lbl(backend=b, reason=why)} {v}")
        if self.unit_switches or self.unit_mode[0] or self.unit_admissions or self.unit_states:
            # t2401: `unit_states` restaurado do processo anterior tambem publica a serie
            # `pool_unit_state_ops_total` antes do primeiro save/restore desta subida.
            mode, switching, broken = self.unit_mode
            o.append("# TYPE pool_unit_mode gauge")
            o.append(f"pool_unit_mode{_lbl(mode=mode or 'none', switching=switching or '')} 1")
            o.append("# TYPE pool_unit_broken gauge")
            o.append(f"pool_unit_broken {1 if broken else 0}")
            o.append("# TYPE pool_unit_switch_total counter")
            for (f, t, r), v in sorted(self.unit_switches.items()):
                o.append(f"pool_unit_switch_total{_lbl(**{'from': f}, to=t, result=r)} {v}")
            o.append("# TYPE pool_unit_switch_seconds summary")
            o.append(f"pool_unit_switch_seconds_sum {self.unit_switch_sum:.6f}")
            o.append(f"pool_unit_switch_seconds_count {self.unit_switch_count}")
            for (t, step), v in sorted(self.unit_switch_fails.items()):
                o.append(f"pool_unit_switch_failures_total{_lbl(to=t, step=step)} {v}")
            if self.unit_admissions:
                o.append("# TYPE pool_unit_admission_total counter")
                for (b, r, why), v in sorted(self.unit_admissions.items()):
                    o.append(f"pool_unit_admission_total{_lbl(backend=b, result=r, reason=why)} {v}")
            if self.unit_handoffs:
                o.append("# TYPE pool_unit_handoff_total counter")
                for r, v in sorted(self.unit_handoffs.items()):
                    o.append(f"pool_unit_handoff_total{_lbl(result=r)} {v}")
            if self.unit_states:
                o.append("# TYPE pool_unit_state_ops_total counter")
                for (b, op, r), v in sorted(self.unit_states.items()):
                    o.append(f"pool_unit_state_ops_total{_lbl(backend=b, op=op, result=r)} {v}")
        if (self.scheduler_boards or self.scheduler_admissions or self.scheduler_migrations
                or self.scheduler_setup_switches or self.scheduler_backpressures
                or self.scheduler_vault_evictions or self.scheduler_vault_bytes
                or self.scheduler_vault_transfers or self.scheduler_vault_saves
                # t2401: os contadores de sessoes virtuais restaurados do processo anterior
                # aparecem antes do primeiro sample de saude (o canario le na subida).
                or self.scheduler_virtual_restores or self.scheduler_virtual_evictions
                or self.scheduler_virtual_refused or self.scheduler_virtual_reconciled
                or self.scheduler_virtual_pending is not None
                or self.virtual_view_timeouts):
            o.append("# TYPE pool_scheduler_queue_depth gauge")
            o.append(f"pool_scheduler_queue_depth {self.scheduler_queue_depth}")
            # t2155: o gauge do cofre aparece SEMPRE que o scheduler publica (0 e um valor
            # legitimo: cofre vazio). Sem isso o scrape/guard nao ve a metrica na subida.
            o.append("# TYPE pool_scheduler_vault_bytes gauge")
            o.append(f"pool_scheduler_vault_bytes {self.scheduler_vault_bytes}")
            if self.scheduler_vault_evictions:
                o.append("# TYPE pool_scheduler_vault_evictions_total counter")
                for reason, v in sorted(self.scheduler_vault_evictions.items()):
                    o.append(f"pool_scheduler_vault_evictions_total{_lbl(reason=reason)} {v}")
            if self.scheduler_vault_saves:
                # t2509 #1: `increase(...{result="refused",reason="engine"}[10m]) > 0` e' a
                # regra de alerta da recusa de save da engine (o `save_recusado` de 30/11).
                o.append("# TYPE pool_scheduler_vault_saves_total counter")
                for (result, reason), v in sorted(self.scheduler_vault_saves.items()):
                    o.append("pool_scheduler_vault_saves_total"
                             f"{_lbl(result=result, reason=reason)} {v}")
            if self.scheduler_vault_transfers:
                o.append("# TYPE pool_scheduler_vault_transfers_total counter")
                for (direction, result), v in sorted(self.scheduler_vault_transfers.items()):
                    o.append("pool_scheduler_vault_transfers_total"
                             f"{_lbl(direction=direction, result=result)} {v}")
            if self.scheduler_virtual_resident is not None:
                vram, host, host_bytes = self.scheduler_virtual_resident
                o.append("# TYPE pool_scheduler_virtual_sessions gauge")
                o.append(f'pool_scheduler_virtual_sessions{_lbl(where="vram")} {vram}')
                o.append(f'pool_scheduler_virtual_sessions{_lbl(where="host")} {host}')
                o.append("# TYPE pool_scheduler_virtual_host_bytes gauge")
                o.append(f"pool_scheduler_virtual_host_bytes {host_bytes}")
            if self.scheduler_virtual_evictions:
                o.append("# TYPE pool_scheduler_virtual_evictions_total counter")
                for (b, reason, result), v in sorted(self.scheduler_virtual_evictions.items()):
                    o.append(f"pool_scheduler_virtual_evictions_total"
                             f"{_lbl(backend=b, reason=reason, result=result)} {v}")
            if self.scheduler_virtual_restores:
                o.append("# TYPE pool_scheduler_virtual_restores_total counter")
                for (b, result), v in sorted(self.scheduler_virtual_restores.items()):
                    o.append(f"pool_scheduler_virtual_restores_total"
                             f"{_lbl(backend=b, result=result)} {v}")
            if self.scheduler_virtual_refused:
                o.append("# TYPE pool_scheduler_virtual_refusals_total counter")
                for reason, v in sorted(self.scheduler_virtual_refused.items()):
                    o.append(f"pool_scheduler_virtual_refusals_total{_lbl(reason=reason)} {v}")
            if self.scheduler_virtual_reconciled:
                o.append("# TYPE pool_scheduler_virtual_reconciled_total counter")
                for b, v in sorted(self.scheduler_virtual_reconciled.items()):
                    o.append(f"pool_scheduler_virtual_reconciled_total{_lbl(backend=b)} {v}")
            if self.virtual_view_timeouts:
                # t2460/F-152: a CAUSA da pendencia, por placa, num contador persistido —
                # `/slots` que aceitou a conexao e nao respondeu em `reconcile_timeout_s`.
                o.append("# HELP pool_virtual_slots_view_timeout_total Leituras de /slots que "
                         "estouraram `virtual_slots.reconcile_timeout_s` na reconciliacao "
                         "(a placa fica pendente, nunca 'conferida'; contador persistido).")
                o.append("# TYPE pool_virtual_slots_view_timeout_total counter")
                for b, v in sorted(self.virtual_view_timeouts.items()):
                    o.append(f"pool_virtual_slots_view_timeout_total{_lbl(backend=b)} {v}")
            if self.scheduler_virtual_pending is not None:
                # t2413 item 2: pendencia de reconciliacao da tabela de sessoes virtuais.
                o.append("# HELP pool_virtual_reconcile_pending Placas cuja tabela de sessoes "
                         "virtuais ainda nao foi conferida contra o /slots (boot, epoch ou "
                         "/slots ilegivel).")
                o.append("# TYPE pool_virtual_reconcile_pending gauge")
                for b, v in sorted(self.scheduler_virtual_pending.items()):
                    o.append(f"pool_virtual_reconcile_pending{_lbl(backend=b)} {v}")
            if self.scheduler_boards:
                o.append("# TYPE pool_scheduler_board_available gauge")
                thermal_rows = [(b, therm) for b, (_s, _p, _st, therm) in sorted(self.scheduler_boards.items())
                                if therm is not None]
                if thermal_rows:
                    o.append("# TYPE pool_scheduler_rx_thermal_ok gauge")
                for b, (setup, prod, st_val, _therm) in sorted(self.scheduler_boards.items()):
                    o.append(
                        f"pool_scheduler_board_available{_lbl(backend=b, setup=setup, product=prod, status=st_val)} "
                        f"{1 if st_val == 'available' else 0}"
                    )
                for b, therm in thermal_rows:
                    o.append(f"pool_scheduler_rx_thermal_ok{_lbl(backend=b)} {1 if therm else 0}")
            if self.scheduler_admissions:
                o.append("# TYPE pool_scheduler_admissions_total counter")
                for (b, prio, out), v in sorted(self.scheduler_admissions.items()):
                    o.append(f"pool_scheduler_admissions_total{_lbl(backend=b, priority=prio, outcome=out)} {v}")
            if self.scheduler_migrations:
                o.append("# TYPE pool_scheduler_migrations_total counter")
                for (trig, out), v in sorted(self.scheduler_migrations.items()):
                    o.append(f"pool_scheduler_migrations_total{_lbl(trigger=trig, outcome=out)} {v}")
                o.append("# TYPE pool_scheduler_migration_seconds summary")
                o.append(f"pool_scheduler_migration_seconds_sum {self.scheduler_migration_sum:.6f}")
                o.append(f"pool_scheduler_migration_seconds_count {self.scheduler_migration_count}")
                o.append("# TYPE pool_scheduler_migration_tokens_saved_total counter")
                o.append(f"pool_scheduler_migration_tokens_saved_total {self.scheduler_tokens_saved}")
            if self.scheduler_cold_fallbacks:
                o.append("# TYPE pool_scheduler_cold_fallbacks_total counter")
                for reason, v in sorted(self.scheduler_cold_fallbacks.items()):
                    o.append(f"pool_scheduler_cold_fallbacks_total{_lbl(reason=reason)} {v}")
            if self.scheduler_setup_switches or self.scheduler_setup_switch_reasons:
                o.append("# TYPE pool_scheduler_setup_switches_total counter")
                for (f, t, r), v in sorted(self.scheduler_setup_switches.items()):
                    o.append(f"pool_scheduler_setup_switches_total{_lbl(**{'from': f}, to=t, result=r)} {v}")
                # t2487: o MESMO evento por motivo. `from,to,reason` responde "por que o
                # parque trocou" sem procurar no journal; `result` responde "a troca valeu".
                o.append("# TYPE pool_setup_switches_total counter")
                for (f, t, r), v in sorted(self.scheduler_setup_switch_reasons.items()):
                    o.append(f"pool_setup_switches_total{_lbl(**{'from': f}, to=t, reason=r)} {v}")
            # t2487: alerta de flapping — >2 trocas em 15 min. Publicados sempre (0 e' valor
            # legitimo) para a regra existir desde a subida, nao so' depois do incidente.
            o.append("# HELP pool_setup_switches_15m Trocas de setup concluidas nos ultimos "
                     "15 min (flapping acima de 2).")
            o.append("# TYPE pool_setup_switches_15m gauge")
            o.append(f"pool_setup_switches_15m {self.scheduler_setup_switches_in_window()}")
            o.append("# HELP pool_setup_flap_total Episodios de flapping de setup "
                     "(>2 trocas em 15 min) detectados.")
            if self.scheduler_setup_flaps:
                o.append("# TYPE pool_setup_flap_total counter")
                for who, v in sorted(self.scheduler_setup_flaps.items()):
                    o.append(f"pool_setup_flap_total{_lbl(profile=who)} {v}")
            if self.scheduler_backpressures:
                o.append("# TYPE pool_scheduler_backpressure_total counter")
                for action, v in sorted(self.scheduler_backpressures.items()):
                    o.append(f"pool_scheduler_backpressure_total{_lbl(action=action)} {v}")
        # t2401 item 4: tempo sob fence por backend (dirty|drain|gpu_window).
        o.extend(self.fences.render())
        # t2413 item 3: contadores da prova de journal da propria ponte (por backend).
        if self.health_bridge_journal:
            o.append("# HELP pool_health_bridge_journal_reads_total Tentativas de leitura do "
                     "journal feitas pela ponte (contador da ponte; reinicia com ela).")
            o.append("# TYPE pool_health_bridge_journal_reads_total counter")
            for b, (reads, _deg, _fail, _bytes) in sorted(self.health_bridge_journal.items()):
                o.append(f"pool_health_bridge_journal_reads_total{_lbl(backend=b)} {reads}")
            o.append("# TYPE pool_health_bridge_journal_degraded_total counter")
            for b, (_reads, deg, _fail, _bytes) in sorted(self.health_bridge_journal.items()):
                o.append(f"pool_health_bridge_journal_degraded_total{_lbl(backend=b)} {deg}")
            o.append("# TYPE pool_health_bridge_journal_failed_total counter")
            for b, (_reads, _deg, fail, _bytes) in sorted(self.health_bridge_journal.items()):
                o.append(f"pool_health_bridge_journal_failed_total{_lbl(backend=b)} {fail}")
            o.append("# TYPE pool_health_bridge_journal_bytes_last gauge")
            for b, (_reads, _deg, _fail, nbytes) in sorted(self.health_bridge_journal.items()):
                o.append(f"pool_health_bridge_journal_bytes_last{_lbl(backend=b)} {nbytes}")
        # t2401 item 3: canario G4b sem exposicao. A gauge existe sempre que o laco de saude
        # amostrou (enabled="false" = flag desligada); sem isso o jejum nao tem numero.
        if self.canary_exposure is not None:
            exp = self.canary_exposure
            state = "true" if exp.get("enabled") else "false"
            try:
                unexposed = float(exp.get("unexposed_s") or 0.0)
            except (TypeError, ValueError):
                unexposed = 0.0
            o.append("# HELP pool_canary_unexposed_seconds Segundos desde a ultima sessao "
                     "virtual exercitada (parks/restores/recusas do G4b); flag desligada = 0.")
            o.append("# TYPE pool_canary_unexposed_seconds gauge")
            o.append(f"pool_canary_unexposed_seconds{_lbl(enabled=state)} {unexposed:.3f}")
            o.append("# TYPE pool_canary_exercises_total counter")
            o.append(f"pool_canary_exercises_total {int(exp.get('exercises') or 0)}")
            o.append("# TYPE pool_canary_threshold_seconds gauge")
            o.append(f"pool_canary_threshold_seconds {float(exp.get('threshold_s') or 0.0):.3f}")
        return "\n".join(o) + "\n"
