from __future__ import annotations

import math
import time
from collections import defaultdict, deque
from dataclasses import dataclass

from .fences import FenceTracker

BUCKETS = (0.5, 1, 2, 5, 10, 20, 30, 60, 120, 300, float("inf"))

#: t2487: definicao OPERACIONAL de flapping de setup (a mesma do alerta): mais de
#: `SETUP_FLAP_MAX` trocas concluidas em `SETUP_FLAP_WINDOW_S` = o parque esta' pagando troca
#: cara repetida. 2 em 15 min e' um par de ida e volta (aceitavel); a 3a e' flapping.
SETUP_FLAP_WINDOW_S = 900.0
SETUP_FLAP_MAX = 2
#: F-240/t2514: baldes do custo da troca de setup (segundos). A troca medida em 29/11 levou
#: 74-118 s (t2487 §1.1) e os `wait_s`/`min_dwell_s` da config sao escritos nessas ordens de
#: grandeza: os baldes cobrem desde a troca trivial (~1 s, so' a 3090 muda) ate a patologica.
SETUP_SWITCH_SECONDS_BUCKETS = (1.0, 5.0, 15.0, 30.0, 60.0, 120.0, 300.0, 600.0)

#: L5/t2875: teto de idade de uma amostra de PLACA (ponte de saude) antes dos gauges
#: `pool_gpu_*` sumirem do expositor. Zero e' um valor LEGITIMO de potencia e de VRAM livre:
#: amostra vencida e' AUSENCIA, nunca `0`. O valor espelha `DEFAULT_BRIDGE_ABSENT_HOLD_S`
#: (45 s, `config/schema.py`) e so' vale quando o coletor nao declara o proprio teto (ponte
#: com `absent_hold_s = 0`, histerese desligada).
GPU_SAMPLE_MAX_AGE_S = 45.0

#: L1/t2877: baldes da espera in-band (segundos com o cliente recebendo chunks antes da
#: admissao). Cobrem desde o caso trivial (2 s) ate' a troca de setup medida (`t2862`: 62,6 s) e
#: o pior caso do `interactive_timeout_s` (240 s). `+Inf` fecha a contagem.
WAIT_STREAM_BUCKETS = (2.0, 5.0, 10.0, 20.0, 30.0, 60.0, 120.0, 300.0)

GIB = 1024 ** 3


def _fmt_le(bucket: float) -> str:
    """`le` do histograma como o Prometheus escreve (`120` e nao `120.0`)."""
    if bucket == float("inf"):
        return "+Inf"
    return str(int(bucket)) if float(bucket).is_integer() else str(bucket)


def _lbl(**kw) -> str:
    return "{" + ",".join(f'{k}="{v}"' for k, v in kw.items()) + "}"


def _lbl_livre(**kw) -> str:
    """Label com valor LIVRE (caminho de diretorio): escapa `\\`, `"` e quebra de linha.

    F-427/t2529: `dir=` e' um caminho (barras, hifens e ate' aspas se alguem configurar);
    o `_lbl` simples nao escaparia e um caminho com `"` corromperia o expositor.
    """
    def esc(valor) -> str:
        return (str(valor).replace("\\", "\\\\").replace('"', '\\"')
                .replace("\n", " ").replace("\r", " "))
    return "{" + ",".join(f'{k}="{esc(v)}"' for k, v in kw.items()) + "}"


def _finito(valor) -> float | None:
    """Numero FINITO ou `None`: `NaN`/`Inf` nunca entram no texto do expositor."""
    if valor is None:
        return None
    try:
        numero = float(valor)
    except (TypeError, ValueError):
        return None
    return numero if math.isfinite(numero) else None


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

#: F-415/t2519#8: motivos **estaveis** do `pool_kv_lost_total{reason}` — a serie UNICA que
#: responde "quanto KV o pool perdeu, e por que" (o `kv_lost_total{reason}` da fila). Antes
#: o operador somava `pool_scheduler_vault_saves_total{result="refused",reason="engine"}`
#: (`save_recusado`) + `pool_scheduler_virtual_refusals_total{reason="host_cap"}` +
#: `...{reason="park_failed"}` em cada painel/alerta, e cada serie nova mudava a conta.
#:
#: * `save_recusado` — a engine recusou o POST `action=save` (o ENOSPC de 30/11 18:21);
#: * `host_cap`      — a admissao recusou a vitima pelo teto do cofre (o pedido que chega
#:                    nao tem slot: 503);
#: * `park_failed`  — o park falhou depois do POST e a sessao perdeu o KV residente;
#: * e a MESMA taxonomia do resto das recusas de sessao virtual (`no_victim`,
#:   `no_kv_persist`, `no_space`, `too_large`, `victim_busy`), para a serie fechar a conta.
#:
#: Um mesmo slot pode produzir DOIS motivos (`save_recusado` e, em seguida, `park_failed`):
#: a soma NAO e' o numero de sessoes perdidas — leia por motivo.
KV_LOST_REASONS = ("save_recusado", "host_cap", "park_failed", "no_victim", "no_kv_persist",
                   "no_space", "too_large", "victim_busy", "other")

#: Recusa registrada pela `VirtualSlots.note_refused` -> motivo estavel do `kv_lost`. Recusa
#: fora deste mapa conta como `other` (o rotulo nunca vira cardinalidade aberta).
KV_LOST_FROM_REFUSAL = {reason: reason for reason in KV_LOST_REASONS if reason != "other"}


@dataclass(frozen=True)
class GpuSample:
    """Retrato de PLACA/energia da ultima amostra BOA de um backend (L5/t2875).

    Nada e' coletado aqui: `set_gpu_sample` recebe o que o coletor de saude ja' leu (a mesma
    amostra do gate de STT e do `_build_board`) e o `render()` so' le este retrato — o scrap
    do Prometheus nao abre leitura nova, entao a cadencia do gauge e' a da amostra.

    `at` e' o instante da medicao no relogio do coletor; `max_age_s` e' o teto de validade
    (o `absent_hold_s` da ponte). Amostra mais velha que o teto nao publica numero nenhum
    alem de `pool_gpu_sample_age_seconds`.
    """
    unit: str
    at: float
    max_age_s: float
    engine_on_gpu: bool
    vram_used_bytes: float | None
    vram_total_bytes: float | None
    temp_c: float | None = None
    power_w: float | None = None


class Metrics:
    def __init__(self, *, clock=None, gpu_gauges: bool = True) -> None:
        # L5/t2875: gauges de placa/energia no `/metrics`. Kill switch
        # `settings.metrics_gpu_gauges` (default ON depois do gate); desligado, o coletor nao
        # guarda retrato e o `render()` nao publica familia nenhuma `pool_gpu_*`.
        self.gpu_gauges = bool(gpu_gauges)
        self.clock = clock or time.time
        #: backend -> retrato da ultima amostra BOA de placa (bounded por numero de placas).
        self.gpu_samples: dict[str, GpuSample] = {}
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
        #: t2824 (t2823 sug. 2): DESPEJOS DE KV acumulados por placa. Ate' aqui o
        #: `BoardState.evicted_lru` (o terceiro sinal do detector de carga, F-416/t2578) so'
        #: existia como DELTA de janela: um zero estrutural de 4 dias ficou invisivel.
        self.board_kv_evictions: dict[str, int] = {}
        self.scheduler_queue_depth: int = 0
        self.scheduler_admissions: dict[tuple[str, str, str], int] = defaultdict(int)
        self.scheduler_migrations: dict[tuple[str, str], int] = defaultdict(int)
        self.scheduler_migration_sum: float = 0.0
        self.scheduler_migration_count: int = 0
        self.scheduler_tokens_saved: int = 0
        self.scheduler_cold_fallbacks: dict[str, int] = defaultdict(int)
        #: t2616/C12: SEGUNDOS de prefill frio PAGOS, por (backend, produto, motivo). O hit
        #: rate premiava trocar um hit caro por varios baratos (t2591 §sug.3) porque nenhuma
        #: serie media o custo: `cold_fallbacks` conta o EVENTO, este mede o RELOGIO. A fonte e'
        #: o `timings.prompt_ms` medido do turno que pagou (`request_log`), nao estimativa.
        self.scheduler_cold_s_paid: dict[tuple[str, str, str], float] = defaultdict(float)
        self.scheduler_cold_s_paid_count: dict[tuple[str, str, str], int] = defaultdict(int)
        #: t2616/C14: planner de placement/migracao em SHADOW — estado da ultima leitura
        #: (None = flag OFF, nada publicado alem do bloco vazio de forma estavel).
        self.scheduler_shadow_plan: dict | None = None
        self.scheduler_setup_switches: dict[tuple[str, str, str], int] = defaultdict(int)
        # F-416/t2578: troca de setup dirigida por CARGA. `load_switch_state` e' a ultima
        # leitura da politica (produto, modo, em-sobrecarga e sinais); o contador separa
        # DECISAO (reason) de DESFECHO (result: decided|shadow|applied|failed).
        self.load_switch_state: dict | None = None
        self.load_switch_decisions: dict[tuple[str, str, str, str], int] = defaultdict(int)
        # t2941: politica por TRAFEGO. `traffic_state` e' a ultima leitura (modo, setup
        # atual, alvo, bloqueio e a demanda por produto); o contador separa DECISAO (reason)
        # de DESFECHO (result: decided|shadow|applied|failed) — em shadow, `result="shadow"`
        # subindo com `applied` em zero e' a leitura sadia da etapa 1.
        self.traffic_state: dict | None = None
        self.traffic_decisions: dict[tuple[str, str, str, str], int] = defaultdict(int)
        # t2942: trocas do DONO atual comparadas com o que a sombra queria,
        # `(origem, resultado) -> n` com resultado `agree|disagree|no_decision`.
        self.traffic_agreements: dict[tuple[str, str], int] = defaultdict(int)
        #: t2638/F-516b: SAUDE dos shadows (`kv_value`, `placement`, `load_switch`) — flag
        #: ligada, quantas avaliacoes e ha' quanto tempo nao avaliam. `{}` = processo
        #: anterior a t2638 (as series ausentes NAO alertam: pool antigo).
        self.shadow_health: dict[str, dict] = {}
        # t2487: MOTIVO da troca ("on-demand", "on-demand-back", "on-demand-idle", "manual",
        # "demand", ...) separado do RESULTADO (ok/drain_timeout/failed). O label `reason`
        # entra no mesmo contador; `result` fica (dashboards e guards da t2160 ja' o leem).
        self.scheduler_setup_switch_reasons: dict[tuple[str, str, str], int] = defaultdict(int)
        # t2487: flapping — trocas concluidas dentro de `SETUP_FLAP_WINDOW_S`. A definicao e'
        # a do alerta (mais de `SETUP_FLAP_MAX` trocas em 15 min); a gauge e o contador sao
        # publicados SEMPRE que o scheduler publica, para o alerta existir antes do 1o caso.
        self.scheduler_setup_switch_at: deque[float] = deque()
        self.scheduler_setup_flaps: dict[str, int] = defaultdict(int)
        # F-240/t2514: CUSTO medido da troca (`switch_setup`), por (from, to, result), no
        # formato histograma do Prometheus (`_bucket`/`_sum`/`_count`). O `last_switch.seconds`
        # ja' existia no `/stats`, mas so' da ULTIMA troca e so' para quem abre o `/stats`;
        # aqui o operador responde "quanto custa a troca" e decide `min_switch_interval_s`/
        # `wait_s` com o numero medido (medido em 29/11: 74-118 s por troca).
        self.setup_switch_seconds: dict[tuple[str, str, str], float] = defaultdict(float)
        self.setup_switch_seconds_count: dict[tuple[str, str, str], int] = defaultdict(int)
        self.setup_switch_seconds_bucket: dict[tuple[str, str, str, float], int] = defaultdict(int)
        self.scheduler_backpressures: dict[str, int] = defaultdict(int)
        # F-419/t2523: falha de DESPACHO (o caminho que a t2520 #1 converteu em 503). Antes
        # ela so' existia como `pool_scheduler_backpressure_total{action="reject"}` — que
        # nao distingue "recusou por fila" de "quebrou no meio do despejo/migracao" nem diz
        # QUAL placa/quebrou. `type` e' o tipo da excecao (transporte/save/migracao).
        self.scheduler_dispatch_failures: dict[tuple[str, str], int] = defaultdict(int)
        # F-423/t2523: gauge do guard de dono unico do cofre (1 = todos os diretorios
        # travados, 0 = algum sem trava). `None` = nada a travar (sem cofre configurado):
        # publicar 0 ali seria alarme falso (a regra `== 0` do `pp_alert`).
        self.scheduler_vault_guard: dict | None = None
        # F-427/t2529: o MESMO estado por diretorio (`pool_scheduler_vault_guard_dir_active`).
        # O agregado diz que degradou; este diz QUAL diretorio do cofre ficou sem trava.
        # `None` = sem cofre (as duas series somem juntas, nunca uma sem a outra).
        self.scheduler_vault_guard_dirs: dict[str, int] | None = None
        # F-421/t2523: alias com fallback de produto (`local/aux`: 35b -> 27b fora do S-MIX).
        self.scheduler_product_fallbacks: dict[tuple[str, str], int] = defaultdict(int)
        # t2839: degrau de contexto do MESMO alias (`inkling-2-mini` > 131 072 tokens servido
        # pelo preset longo). Contador por (produto pedido, produto do preset longo).
        self.scheduler_preset_overflows: dict[tuple[str, str], int] = defaultdict(int)
        # t2155/R1d: cofre de snapshots v4 (TTL/LRU) — gauge de bytes e despejos por motivo.
        self.scheduler_vault_bytes: int = 0
        self.scheduler_vault_evictions: dict[str, int] = defaultdict(int)
        #: t2741/t2738 #1: voltas de codec por sessao no tier frio (pior caso do ledger e
        #: quantas geracoes passaram de 2). Gauge que so' deixa de existir sem cofre frio
        #: ligado — o alerta trata serie ausente como "nao aplicavel", nunca como zero.
        self.scheduler_vault_codec_laps_max: int = 0
        self.scheduler_vault_codec_laps_over_2: int = 0
        #: True depois da primeira publicacao com o frio ativo: e' quem faz as duas series
        #: ACIMA existirem no expositor (serie ausente = frio desligado, nao zero).
        self.scheduler_vault_codec_laps_seen: bool = False
        #: t2653/F-523: bytes que o descarte manual do cofre (`/pool/vault/purge`) liberou.
        self.scheduler_vault_purge: int = 0
        #: t2921: snapshots do cofre cujo `state_layout` NAO casa com o contrato que a engine
        #: do backend anuncia. `None` = nenhum contrato lido ainda (serie ausente, nunca um 0
        #: falso: sem observacao nao ha' o que afirmar). Com a expiracao automatica ligada
        #: (`vault.expire_on_contract_change`) o numero vai a 0 quando o descarte roda.
        self.scheduler_vault_stale: int | None = None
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
        #: F-415/t2519#8: `pool_kv_lost_total{reason}` — o KV PERDIDO (nao a tentativa) por
        #: motivo, numa serie so'. Alimentado em dois pontos, os dois de perda real: a recusa
        #: de save da engine (`scheduler_vault_save`, o `save_recusado`) e o DELTA das recusas
        #: de sessao virtual (`set_scheduler_virtual`: host_cap, park_failed, no_victim, ...).
        #: Entra no retrato do t2401: um restart do pool nao pode zerar o KV que ja' se perdeu.
        self.kv_lost: dict[str, int] = defaultdict(int)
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
        # t2869: amostras de `/health` classificadas como CARGA legitima (`503 Loading
        # model`), por backend — a serie que prova que a placa deixou de ser derrubada por
        # estar carregando — e quantas vezes o teto `loading_max_s` venceu sem virar `ok`
        # (dali em diante a amostra volta a contar falha).
        self.engine_loading: dict[str, int] = defaultdict(int)
        self.engine_loading_expired: dict[str, int] = defaultdict(int)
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
        #: L1/t2877: espera in-band (200 + SSE de posicao antes da admissao). `resultado`
        #: fecha a espera — `servido` (a admissao saiu e o engine escreveu no mesmo writer),
        #: `erro_apos_200` (a admissao falhou DEPOIS do 200: frame de erro + `[DONE]`, para
        #: auditoria: o cliente recebeu um stream sem resposta) ou `cliente_saiu` (transporte
        #: caiu durante a espera). As duas familias SO' existem com `wait_stream_s > 0`.
        self.wait_streams: dict[str, int] = defaultdict(int)
        self.wait_stream_seconds: dict[str, float] = defaultdict(float)
        self.wait_stream_count: dict[str, int] = defaultdict(int)
        self.wait_stream_bucket: dict[tuple[str, float], int] = defaultdict(int)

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

    def loading_sample(self, backend: str, expired: bool = False) -> None:
        """Uma amostra de saude lida como CARGA (`503 Loading model`, t2869).

        `expired=True` so' na transicao do teto (`loading_max_s`): o episodio de carga
        venceu e a placa volta a ser tratada como sem saude pelo caminho de sempre.
        """
        self.engine_loading[backend] += 1
        if expired:
            self.engine_loading_expired[backend] += 1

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
            # t2616/C12: segundos de prefill frio pagos sobrevivem ao restart (sem isso uma
            # rajada de migracoes frias sumia do guard no proximo deploy).
            "cold_s_paid": [[b, p, why, round(v, 3), self.scheduler_cold_s_paid_count[(b, p, why)]]
                            for (b, p, why), v in sorted(self.scheduler_cold_s_paid.items())],
            "virtual_reconciled": dict(sorted(self.scheduler_virtual_reconciled.items())),
            # t2460/F-152: `pool_virtual_slots_view_timeout_total{backend}` — sem entrar no
            # retrato, um restart do pool apagava a causa (e o guard so' veria o `/stats`).
            "virtual_view_timeouts": dict(sorted(self.virtual_view_timeouts.items())),
            # t2869: carga legitima sobrevive ao restart (sem isso um deploy no meio de uma
            # carga apagava a serie e o guard nao veria a placa sendo derrubada).
            "engine_loading": dict(sorted(self.engine_loading.items())),
            "engine_loading_expired": dict(sorted(self.engine_loading_expired.items())),
            # F-419/t2523: falhas de despacho sobrevivem ao restart (o alerta `>2 em 10 min`
            # do `pp_alert` le a serie continua; zerar no restart esconderia a rajada).
            "dispatch_failures": [[b, kind, n] for (b, kind), n in
                                   sorted(self.scheduler_dispatch_failures.items())],
            # F-421/t2523: o fallback de produto e' evento raro e caro de reconstruir — o
            # contador vai no retrato como os outros.
            "product_fallbacks": [[frm, to, n] for (frm, to), n in
                                   sorted(self.scheduler_product_fallbacks.items())],
            # t2839: a escalada de preset e' a decisao que substitui o alias de contexto longo
            # na fachada — vai no retrato como o fallback (evento raro e caro de reconstruir).
            "preset_overflows": [[frm, to, n] for (frm, to), n in
                                 sorted(self.scheduler_preset_overflows.items())],
            # t2509 #1: save/recusa de snapshot sobrevive ao restart (o alerta ve a serie
            # continua; sem isso um restart apagava a recusa da engine).
            "vault_saves": [[r, why, n] for (r, why), n in sorted(self.scheduler_vault_saves.items())],
            # F-415/t2519#8: o KV perdido por motivo e' contador monotonico do parque — sem
            # o retrato, um restart zerava a janela de 1 h do alerta `kv_lost`.
            "kv_lost": dict(sorted(self.kv_lost.items())),
            # t2429 (F-102): draft por (modelo pedido, backend) — aditivos do `draft/rodada`.
            "draft_tokens": [[m, b, n] for (m, b), n in sorted(self.draft_tokens.items())],
            "draft_accepted": [[m, b, n] for (m, b), n in sorted(self.draft_accepted.items())],
            "draft_rounds": [[m, b, n] for (m, b), n in sorted(self.draft_rounds.items())],
            # t2827: `pool_http_requests_total{route,status}` era o UNICO contador de saida do
            # pool e o unico fora do retrato: 36 restarts em 5 dias (todos deploy) apagavam a
            # serie de 503/502 e sobrava o request-log (sem motivo). Entra como os outros.
            "http_requests": [[r, s, n] for (r, s), n in sorted(self.http_requests.items())],
            # L1/t2877: as esperas in-band fechadas por resultado sobrevivem ao restart (o
            # `erro_apos_200` e' auditoria: um deploy no meio nao pode zerar a contagem).
            "wait_stream": dict(sorted(self.wait_streams.items())),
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
        # t2616/C12: segundos de prefill frio pagos voltam somados (monotonico).
        for row in data.get("cold_s_paid") or ():
            try:
                backend, product, reason, segundos, n = row
                segundos, n = float(segundos), int(n)
            except (TypeError, ValueError):
                continue
            if segundos <= 0:
                continue
            key = (str(backend), str(product), str(reason))
            self.scheduler_cold_s_paid[key] += segundos
            self.scheduler_cold_s_paid_count[key] += max(0, n)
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
        for reason, n in dict(data.get("kv_lost") or {}).items():
            try:
                n = int(n or 0)
            except (TypeError, ValueError):
                continue
            if n > 0:
                self.kv_lost[str(reason) if str(reason) in KV_LOST_REASONS else "other"] += n
                restored += 1
        # L1/t2877: espera in-band (so' o contador; a duracao e' do processo).
        for result, n in dict(data.get("wait_stream") or {}).items():
            try:
                n = int(n or 0)
            except (TypeError, ValueError):
                continue
            if n > 0:
                self.wait_streams[str(result)] += n
                restored += 1
        for backend, n in dict(data.get("virtual_view_timeouts") or {}).items():
            try:
                n = int(n or 0)
            except (TypeError, ValueError):
                continue
            if n > 0:
                self.virtual_view_timeouts[str(backend)] += n
                restored += 1
        # t2869: carga legitima voltou somada (serie do guard continua no restart).
        for campo, alvo in (("engine_loading", self.engine_loading),
                            ("engine_loading_expired", self.engine_loading_expired)):
            for backend, n in dict(data.get(campo) or {}).items():
                try:
                    n = int(n or 0)
                except (TypeError, ValueError):
                    continue
                if n > 0:
                    alvo[str(backend)] += n
                    restored += 1
        for row in data.get("dispatch_failures") or ():
            try:
                backend, kind, n = row
                n = int(n)
            except (TypeError, ValueError):
                continue
            if n > 0:
                self.scheduler_dispatch_failures[(str(backend), str(kind))] += n
                restored += 1
        for row in data.get("product_fallbacks") or ():
            try:
                frm, to, n = row
                n = int(n)
            except (TypeError, ValueError):
                continue
            if n > 0:
                self.scheduler_product_fallbacks[(str(frm), str(to))] += n
                restored += 1
        for row in data.get("preset_overflows") or ():
            try:
                frm, to, n = row
                n = int(n)
            except (TypeError, ValueError):
                continue
            if n > 0:
                self.scheduler_preset_overflows[(str(frm), str(to))] += n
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
        # t2827: a serie de status HTTP volta somada (o restart conta de onde parou).
        for row in data.get("http_requests") or ():
            try:
                route, status, n = row
                n = int(n)
            except (TypeError, ValueError):
                continue
            if n > 0:
                self.http_requests[(str(route), str(status))] += n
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

    def set_board_kv_evictions(self, backend: str, evictions: int) -> None:
        """t2824: despejos de KV ACUMULADOS da placa (`BoardState.evicted_lru`).

        Publicado como `pool_board_kv_evictions_total{backend}`. O contador e' monotonico por
        placa enquanto o processo vive (restart zera, como todo contador); o que faltava era
        a serie: `evicted_lru` so' aparecia como delta da janela de 300 s e o "sinal de
        despejo" do `load_switch` nunca pode ser auditado em painel (t2823 §4.2).
        """
        self.board_kv_evictions[str(backend)] = max(0, int(evictions or 0))

    def scheduler_admission(self, backend: str, priority: str, outcome: str) -> None:
        self.scheduler_admissions[(backend, priority, outcome)] += 1

    # ---- F-416/t2578: troca de setup dirigida por carga ----------------
    def set_load_switch(self, product: str, mode: str, active: bool, shadow: bool,
                        signals: dict) -> None:
        """Publica a ultima leitura do `LoadSwitch` (gauges `pool_load_switch_*`).

        `active` = o parque esta' no setup de sobrecarga agora; `shadow` = `mode: shadow`
        (decide e nao executa). Os sinais da janela (`busy_ratio`, `queue_depth`,
        `queue_wait_s`, `evictions`) sao o numero que se olha para calibrar os limiares no
        shadow — sem eles a decisao nao e' auditavel por dashboard.
        """
        self.load_switch_state = {
            "product": str(product or ""),
            "mode": str(mode or ""),
            "active": bool(active),
            "shadow": bool(shadow),
            "signals": {str(k): v for k, v in dict(signals or {}).items()},
        }

    def load_switch_decision(self, product: str, setup: str, reason: str,
                             result: str) -> None:
        """Uma decisao do `LoadSwitch` e o que aconteceu com ela (`decided|shadow|applied|failed`)."""
        self.load_switch_decisions[(str(product or ""), str(setup or ""),
                                    str(reason or ""), str(result or ""))] += 1

    def set_traffic(self, shadow: bool, setup: str, target: str, blocked_by: str,
                    demand: dict) -> None:
        """Publica a ultima leitura do `TrafficPolicy` (gauges `pool_traffic_*`).

        `share` e' a fracao de requisicoes do produto na janela — o numero que se olha no
        shadow para calibrar `share_min`; `blocked_by` diz o que falta para a troca. Sem os
        dois, uma decisao por trafego nao e' auditavel por dashboard.
        """
        self.traffic_state = {
            "shadow": bool(shadow),
            "setup": str(setup or ""),
            "target": str(target or ""),
            "blocked_by": str(blocked_by or ""),
            "demand": {str(p): {"share": float(d.get("share", 0.0) or 0.0),
                                "requests": int(d.get("requests", 0) or 0),
                                "tokens": int(d.get("tokens", 0) or 0),
                                "unserved": int(d.get("unserved", 0) or 0)}
                       for p, d in dict(demand or {}).items()},
        }

    def traffic_decision(self, target: str, reason: str, result: str) -> None:
        """Uma decisao do `TrafficPolicy` e o desfecho (`decided|shadow|applied|failed`)."""
        self.traffic_decisions[(str(target or ""), str(reason or ""),
                                str(self.traffic_state.get("setup", "") if self.traffic_state
                                    else ""), str(result or ""))] += 1

    def traffic_shadow_agreement(self, origin: str, result: str) -> None:
        """Uma troca do dono atual vista pela sombra (t2942).

        `result` = `agree` (a sombra queria o mesmo setup), `disagree` (queria outro) ou
        `no_decision` (nao tinha decisao); `origin` = quem trocou (`on_demand`,
        `load_switch`; `other` para `/pool/setup`, janela gpu-run e reconciliacao). E' o
        numero que a etapa 1 do desenho usa para decidir se a politica pode virar dona.
        """
        self.traffic_agreements[(str(origin or ""), str(result or ""))] += 1

    def set_shadow_health(self, shadows: dict | None) -> None:
        """t2638: saude dos shadows para as gauges `pool_shadow_*` (ver `scheduler/shadowobs.py`).

        `configured` = a flag esta' ligada na config; `evaluations` = decisoes registradas;
        `quiet_s` = segundos desde a ultima avaliacao pedida. Refeito a cada leitura do
        `/metrics` (e' um relogio): `{"shadow": {"configured": bool, "evaluations": int,
        "quiet_s": float}}`.
        """
        self.shadow_health = {str(nome): dict(estado or {})
                              for nome, estado in dict(shadows or {}).items()}

    def scheduler_migration(self, trigger: str, outcome: str, seconds: float,
                            tokens_saved: int = 0, cold_reason: str = "") -> None:
        self.scheduler_migrations[(trigger, outcome)] += 1
        self.scheduler_migration_sum += float(seconds)
        self.scheduler_migration_count += 1
        self.scheduler_tokens_saved += max(0, int(tokens_saved))
        if cold_reason:
            self.scheduler_cold_fallbacks[cold_reason] += 1

    def cold_s_paid(self, backend: str, product: str, reason: str, seconds: float) -> None:
        """t2616/C12: segundos de prefill frio pagos neste turno (medidos, nao estimados).

        Chamado pelo `request_log` quando o turno que pagou o prefill termina. `seconds` vem de
        `timings.prompt_ms` do proprio turno; sem medicao nao ha serie (nao inventar zero).
        """
        if seconds is None or seconds < 0:
            return
        key = (_label_value(backend), _label_value(product), _label_value(reason or "cold"))
        self.scheduler_cold_s_paid[key] += float(seconds)
        self.scheduler_cold_s_paid_count[key] += 1

    def cold_paid_observe(self, record: dict) -> None:
        """t2616/C12: o registro FINAL de um turno marcado como frio vira segundos pagos.

        Fonte medida: `timings.prompt_ms` do proprio turno (nao estimativa de `tokens/prefill_tps`).
        Sem `cold_kv` no registro, o turno era quente: nada a contar.
        """
        if not isinstance(record, dict):
            return
        marca = record.get("cold_kv")
        if not isinstance(marca, dict):
            return
        timings = record.get("timings") if isinstance(record.get("timings"), dict) else {}
        ms = timings.get("prompt_ms")
        if type(ms) not in (int, float) or not math.isfinite(float(ms)) or float(ms) < 0:
            return
        backend = record.get("backend") or marca.get("backend")
        self.cold_s_paid(str(backend or "unknown"), str(marca.get("product") or "unknown"),
                         str(marca.get("reason") or "cold"), float(ms) / 1000.0)

    def scheduler_setup_switch(self, frm: str, to: str, result: str,
                               reason: str = "manual", now: float | None = None,
                               seconds: float | None = None) -> None:
        """Conta a troca por (from, to, result) E por motivo; alimenta o detector de flap.

        `seconds` e' o tempo de PAREDE medido pelo `switch_setup` (do pedido ao fim da
        readmissao) e alimenta `pool_setup_switch_seconds` (F-240/t2514). `None` = chamador
        que nao mede (registro antigo/teste): o histograma nao ganha amostra — melhor
        ausente do que zero falso no percentil. Um `0.0` medido e' amostra legitima.
        """
        self.scheduler_setup_switches[(frm, to, result)] += 1
        self.scheduler_setup_switch_reasons[(frm, to, reason)] += 1
        if seconds is not None:
            key = (frm, to, result)
            self.setup_switch_seconds[key] += float(seconds)
            self.setup_switch_seconds_count[key] += 1
            for bucket in SETUP_SWITCH_SECONDS_BUCKETS:
                if seconds <= bucket:
                    self.setup_switch_seconds_bucket[(frm, to, result, bucket)] += 1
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

    def wait_stream(self, result: str, seconds: float) -> None:
        """L1/t2877: uma espera in-band FECHADA (o resultado e a duracao do 200 antecipado).

        Fonte unica de `pool_wait_stream_total{resultado}` e `pool_wait_stream_seconds`; quem
        chama e' o writer (`http/wait_stream.py`), uma vez por pedido. Nunca levanta.
        """
        resultado = str(result or "unknown")
        try:
            valor = max(0.0, float(seconds))
        except (TypeError, ValueError):
            valor = 0.0
        self.wait_streams[resultado] += 1
        self.wait_stream_seconds[resultado] += valor
        self.wait_stream_count[resultado] += 1
        for limite in WAIT_STREAM_BUCKETS:
            if valor <= limite:
                self.wait_stream_bucket[(resultado, limite)] += 1
                break

    def scheduler_dispatch_failure(self, backend: str, kind: str) -> None:
        """F-419/t2523: falha de despacho por (`backend`, tipo da excecao).

        `type` e' o nome da classe (`RuntimeError`, `TimeoutError`, `OSError`, ...): o
        alerta `>2 em 10 min` (`tools/pp_alert.py`) soma as series e o operador ve' qual
        falha domina. Nada de mensagem: o texto pode carregar caminho/sessao.
        """
        self.scheduler_dispatch_failures[(str(backend or ""), str(kind or "unknown"))] += 1

    def set_vault_guard(self, estado: dict | None) -> None:
        """F-423/t2523: publica o gauge `pool_scheduler_vault_guard_active` (0/1).

        `estado` e' o `vault_guard.status()` do processo. Sem cofre configurado
        (`dirs` vazio) o gauge NAO e' publicado: a regra `== 0` do `pp_alert` nao pode
        disparar num pool que nunca teve cofre a proteger.
        """
        if not isinstance(estado, dict) or not estado.get("dirs"):
            self.scheduler_vault_guard = None
            self.scheduler_vault_guard_dirs = None
            return
        self.scheduler_vault_guard = {
            "active": 1 if estado.get("state") == "ativo" else 0,
            "reason": str(estado.get("reason") or ""),
            "dirs": len(estado.get("dirs") or ()),
        }
        # F-427/t2529: 1 por diretorio TRAVADO neste processo. Guard desligado por env
        # (`disabled`) zera TODOS: o lock pode continuar held e mesmo assim nao proteger
        # nada — publicar 1 ali mentiria na direcao perigosa.
        desligado = bool(estado.get("disabled"))
        por_dir: dict[str, int] = {}
        for item in estado.get("dirs") or ():
            if not isinstance(item, dict) or not item.get("dir"):
                continue
            por_dir[str(item["dir"])] = 0 if desligado or not item.get("held") else 1
        self.scheduler_vault_guard_dirs = por_dir or None

    def scheduler_product_fallback(self, frm: str, to: str) -> None:
        """F-421/t2523: quantas chamadas do alias caíram no produto de fallback."""
        self.scheduler_product_fallbacks[(str(frm or ""), str(to or ""))] += 1

    def preset_overflow(self, frm: str, to: str) -> None:
        """t2839: quantas chamadas passaram do preset padrao e foram ao preset longo."""
        self.scheduler_preset_overflows[(str(frm or ""), str(to or ""))] += 1

    # -- R1d: cofre de snapshots v4 (t2155) ---------------------------
    def set_scheduler_vault(self, nbytes: int) -> None:
        self.scheduler_vault_bytes = max(0, int(nbytes))

    def set_scheduler_vault_codec_laps(self, max_laps: int, over_2: int) -> None:
        """t2741/t2738 #1: voltas de codec por sessao no cofre frio.

        `max_laps` e' o pior caso do ledger (`codec_laps` da geracao) e `over_2` quantas
        geracoes passaram de 2 voltas. A t2738 mediu que a 4a volta ja' muda a continuacao
        gulosa em 128 tokens: e' o unico sinal que enxerga a sessao longa compondo erro de
        codec sem ninguem abrir o painel. Duas series (e nao uma com label) porque o alerta
        compara `> 2` no gauge e conta quantas sessoes estao acima.
        """
        self.scheduler_vault_codec_laps_max = max(0, int(max_laps or 0))
        self.scheduler_vault_codec_laps_over_2 = max(0, int(over_2 or 0))
        self.scheduler_vault_codec_laps_seen = True

    def scheduler_vault_eviction(self, reason: str) -> None:
        self.scheduler_vault_evictions[reason] += 1

    def set_scheduler_vault_stale(self, sessions: int) -> None:
        """t2921: snapshots fora do contrato vigente (o estoque obsoleto do cofre)."""
        self.scheduler_vault_stale = max(0, int(sessions or 0))

    def scheduler_vault_purge_bytes(self, nbytes: int) -> None:
        """t2653/F-523: bytes liberados por um `POST /pool/vault/purge` aplicado.

        Serie propria (e nao um `reason` de `scheduler_vault_evictions`) porque a pergunta que
        o operador faz antes/depois de promover uma engine e' "quanto o cofre devolveu" — o
        numero que decide se o tmpfs precisa de mais folga.
        """
        self.scheduler_vault_purge += max(0, int(nbytes or 0))

    def scheduler_vault_transfer(self, direction: str, result: str) -> None:
        """t2503/F-298: transferencia cofre <-> tier frio (`direction`=demote|promote)."""
        self.scheduler_vault_transfers[(str(direction), str(result))] += 1

    def scheduler_vault_save(self, result: str, reason: str = "ok") -> None:
        """t2509 #1: tentativa de save de snapshot residente (`result`=ok|refused).

        F-415/t2519#8: `refused/engine` e' o `save_recusado` — a engine recusou o POST e o KV
        residente daquele slot nao foi gravado. E' um dos motivos do `kv_lost`; ficar aqui
        (e nao em `units._refuse_save`) garante **um** ponto de incremento para a recusa.
        """
        self.scheduler_vault_saves[(str(result), str(reason))] += 1
        if str(result) == "refused" and str(reason) == "engine":
            self.note_kv_lost("save_recusado")

    def note_kv_lost(self, reason: str, n: int = 1) -> None:
        """F-415/t2519#8: conta KV perdido no motivo ESTAVEL (`KV_LOST_REASONS`).

        Motivo desconhecido cai em `other`: o rotulo `reason` e' serie de Prometheus e nao
        pode ganhar cardinalidade aberta (mensagem de erro de transporte, por exemplo).
        """
        chave = str(reason) if str(reason) in KV_LOST_REASONS else "other"
        passo = int(n)
        if passo <= 0:
            return
        self.kv_lost[chave] += passo

    def _kv_lost_from_refusals(self, novo: dict[str, int]) -> None:
        """F-415/t2519#8: DELTA das recusas de sessao virtual -> `kv_lost_total{reason}`.

        `scheduler_virtual_refused` e' o acumulado do PROCESSO (a `VirtualSlots` nao tem
        metricas; quem publica e' este objeto), entao a perda e' `novo - anterior`. Contar
        aqui, e nao em cada `note_refused`, cobre as quatro chamadas (admissao, cofre,
        tier) num lugar so' e sem depender de quem levantou. Contador que DIMINUIU e'
        processo novo (a `VirtualSlots` nao restaura `stats.refused`): a base e' descartada
        e nada e' contado — o retrato do t2401 ja' guardou o `kv_lost` do processo anterior.
        """
        for motivo, n in novo.items():
            delta = int(n) - self.scheduler_virtual_refused.get(motivo, 0)
            if delta > 0:
                self.note_kv_lost(KV_LOST_FROM_REFUSAL.get(motivo, "other"), delta)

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
            novo = {str(k): max(0, int(v)) for k, v in refused.items() if v}
            self._kv_lost_from_refusals(novo)
            self.scheduler_virtual_refused = novo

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

    def set_gpu_sample(self, backend: str, *, unit: str, at: float, engine_on_gpu: bool,
                       vram_used_gib: float, vram_total_gib: float,
                       temp_c=None, power_w=None, max_age_s=None) -> None:
        """L5/t2875: guarda/mostra o retrato de PLACA de um backend (nunca coleta).

        Chamado uma vez por amostra BOA do coletor de saude: e' o mesmo numero que o gate de
        STT e o `_build_board` usam. Valores nao finitos viram ausencia (gauge nao sai) e a
        identidade estavel e' o `unit` — a mesma placa aparece em mais de um backend durante
        uma troca de setup, e o consumidor agrega por `unit` (`max`/`min`), nunca por indice.
        """
        if not self.gpu_gauges:
            return
        instante = _finito(at)
        if instante is None:
            return
        # LEITURA NAO FINITA E' AUSENCIA (nunca `0`, nunca `max(0, nan)`): uma VRAM usada
        # ilegivel nao pode virar "a placa esta' vazia".
        usado = _finito(vram_used_gib)
        total = _finito(vram_total_gib)
        teto = _finito(max_age_s)
        self.gpu_samples[str(backend)] = GpuSample(
            unit=_label_value(unit), at=instante,
            max_age_s=teto if (teto is not None and teto > 0) else GPU_SAMPLE_MAX_AGE_S,
            engine_on_gpu=bool(engine_on_gpu),
            vram_used_bytes=None if usado is None else max(0.0, usado) * GIB,
            vram_total_bytes=None if total is None else max(0.0, total) * GIB,
            temp_c=_finito(temp_c), power_w=_finito(power_w),
        )

    def _render_gpu_gauges(self) -> list[str]:
        """L5/t2875: as familias `pool_gpu_*` a partir do ultimo retrato de cada backend.

        Custo O(placas): 3 dicionarios pequenos, nenhuma leitura de rede/disco. Amostra mais
        velha que o proprio teto publica SO' `pool_gpu_sample_age_seconds` (a idade e' o que
        o alerta le para decidir; os demais numeros seriam fantasma).
        """
        agora = self.clock()
        livres: list[str] = []
        totais: list[str] = []
        temps: list[str] = []
        potencias: list[str] = []
        no_gpu: list[str] = []
        idades: list[str] = []
        for backend in sorted(self.gpu_samples):
            amostra = self.gpu_samples[backend]
            idade = max(0.0, float(agora) - amostra.at)
            idades.append(f"pool_gpu_sample_age_seconds"
                          f"{_lbl(backend=backend, unit=amostra.unit)} {idade:.3f}")
            if not math.isfinite(idade) or idade > amostra.max_age_s:
                continue
            no_gpu.append(f"pool_gpu_engine_on_gpu{_lbl(backend=backend)} "
                          f"{1 if amostra.engine_on_gpu else 0}")
            if (amostra.vram_total_bytes is not None
                    and amostra.vram_used_bytes is not None
                    and amostra.vram_total_bytes > 0):
                livre = max(0.0, amostra.vram_total_bytes - amostra.vram_used_bytes)
                livres.append(f"pool_gpu_vram_free_bytes"
                              f"{_lbl(backend=backend, unit=amostra.unit)} {livre:.0f}")
            if amostra.vram_total_bytes is not None and amostra.vram_total_bytes > 0:
                totais.append(f"pool_gpu_vram_total_bytes"
                              f"{_lbl(backend=backend, unit=amostra.unit)} "
                              f"{amostra.vram_total_bytes:.0f}")
            if amostra.temp_c is not None:
                temps.append(f"pool_gpu_temp_celsius"
                             f"{_lbl(backend=backend, unit=amostra.unit)} "
                             f"{amostra.temp_c:.1f}")
            if amostra.power_w is not None:
                potencias.append(f"pool_gpu_power_watts"
                                 f"{_lbl(backend=backend, unit=amostra.unit)} "
                                 f"{amostra.power_w:.2f}")
        linhas: list[str] = []
        if livres:
            linhas += [
                "# HELP pool_gpu_vram_free_bytes VRAM livre da placa (total - usada) na "
                "ultima amostra boa da ponte de saude. Amostra vencida ou leitura nao "
                "finita NAO publica (idade em pool_gpu_sample_age_seconds): zero seria "
                "leitura falsa.",
                "# TYPE pool_gpu_vram_free_bytes gauge",
                *livres,
            ]
        if totais:
            linhas += [
                "# HELP pool_gpu_vram_total_bytes VRAM total da placa na ultima amostra "
                "boa da ponte de saude.",
                "# TYPE pool_gpu_vram_total_bytes gauge",
                *totais,
            ]
        if temps:
            linhas += [
                "# HELP pool_gpu_temp_celsius Maior sensor de temperatura da placa "
                "(`temp_max_c`; senao o maximo de `temps_c`) na ultima amostra boa.",
                "# TYPE pool_gpu_temp_celsius gauge",
                *temps,
            ]
        if potencias:
            linhas += [
                "# HELP pool_gpu_power_watts Potencia media/instantanea da placa na ultima "
                "amostra boa (ausente quando a ponte nao publica potencia).",
                "# TYPE pool_gpu_power_watts gauge",
                *potencias,
            ]
        if no_gpu:
            linhas += [
                "# HELP pool_gpu_engine_on_gpu Prova de que a engine do backend esta' na "
                "GPU (1) ou nao (0), da ultima amostra boa da ponte.",
                "# TYPE pool_gpu_engine_on_gpu gauge",
                *no_gpu,
            ]
        linhas += [
            "# HELP pool_gpu_sample_age_seconds Idade do retrato de placa do backend. "
            "Acima do teto da ponte (`absent_hold_s`) os demais gauges `pool_gpu_*` "
            "desaparecem: amostra vencida e' ausencia, nunca zero.",
            "# TYPE pool_gpu_sample_age_seconds gauge",
            *idades,
        ]
        return linhas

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
        if self.engine_loading or self.engine_loading_expired:
            # t2869: amostras de `/health` lidas como carga legitima (`503 Loading model`).
            # A placa NAO entra em `absent`/`dirty_fenced` por elas; a serie expirada diz
            # que o teto `loading_max_s` venceu sem virar `ok` (dali em diante conta falha).
            o.append("# HELP pool_engine_loading_total Amostras de /health classificadas como "
                     "carga legitima (503 + corpo 'Loading model'); a placa mantem o estado "
                     "anterior e nao conta falha.")
            o.append("# TYPE pool_engine_loading_total counter")
            for b, v in sorted(self.engine_loading.items()):
                o.append(f"pool_engine_loading_total{_lbl(backend=b)} {v}")
            o.append("# HELP pool_engine_loading_expired_total Episodios de carga que passaram "
                     "de `loading_max_s` sem virar `ok` (a placa volta a contar falha).")
            o.append("# TYPE pool_engine_loading_expired_total counter")
            for b, v in sorted(self.engine_loading_expired.items()):
                o.append(f"pool_engine_loading_expired_total{_lbl(backend=b)} {v}")
        if (self.scheduler_boards or self.scheduler_admissions or self.scheduler_migrations
                or self.scheduler_setup_switches or self.scheduler_backpressures
                or self.scheduler_vault_evictions or self.scheduler_vault_bytes
                or self.scheduler_vault_purge
                or self.scheduler_vault_stale is not None
                or self.scheduler_vault_transfers or self.scheduler_vault_saves
                # t2741: as voltas de codec do frio podem ser o unico sinal do scheduler (o
                # alerta `> 2` precisa das duas series antes da primeira placa).
                or self.scheduler_vault_codec_laps_seen
                # t2401: os contadores de sessoes virtuais restaurados do processo anterior
                # aparecem antes do primeiro sample de saude (o canario le na subida).
                or self.scheduler_virtual_restores or self.scheduler_virtual_evictions
                or self.scheduler_virtual_refused or self.scheduler_virtual_reconciled
                # F-415/t2519#8: o KV perdido restaurado do processo anterior tem de
                # aparecer ANTES da primeira recusa desta subida (o alerta le na subida).
                or self.kv_lost
                or self.scheduler_virtual_pending is not None
                or self.scheduler_dispatch_failures
                or self.scheduler_product_fallbacks
                # t2839: a escalada de preset pode ser o unico sinal do scheduler (pool que
                # ainda nao publicou placa): sem esta linha a serie nova sumia do expositor.
                or self.scheduler_preset_overflows
                or self.scheduler_vault_guard is not None
                or self.scheduler_vault_guard_dirs
                or self.virtual_view_timeouts
                # F-416/t2578: a politica de carga pode ser a unica coisa publicada num
                # pool sem admissao ainda (as gauges dela nao podem sumir do expositor).
                or self.load_switch_state is not None
                # t2941: o mesmo vale para a politica por TRAFEGO (shadow que so' publica
                # gauges num pool ainda sem placa nao pode sumir do expositor).
                or self.traffic_state is not None
                or self.traffic_decisions
                or self.traffic_agreements
                # t2616/C12: o custo medido do frio pode ser o unico sinal do scheduler num
                # processo que ainda nao publicou placa (nao pode sumir do expositor).
                or self.scheduler_cold_s_paid
                or self.load_switch_decisions):
            o.append("# TYPE pool_scheduler_queue_depth gauge")
            o.append(f"pool_scheduler_queue_depth {self.scheduler_queue_depth}")
            # t2155: o gauge do cofre aparece SEMPRE que o scheduler publica (0 e um valor
            # legitimo: cofre vazio). Sem isso o scrape/guard nao ve a metrica na subida.
            o.append("# TYPE pool_scheduler_vault_bytes gauge")
            o.append(f"pool_scheduler_vault_bytes {self.scheduler_vault_bytes}")
            if self.scheduler_vault_codec_laps_seen:
                # t2741/t2738 #1: voltas de codec por sessao no tier frio. As duas series so'
                # existem com o plugin do frio ATIVO (o alerta trata serie ausente como "nao
                # aplicavel"; um 0 sem frio ligado esconderia a regra).
                o.append("# TYPE pool_scheduler_vault_codec_laps_max gauge")
                o.append(f"pool_scheduler_vault_codec_laps_max "
                         f"{self.scheduler_vault_codec_laps_max}")
                o.append("# TYPE pool_scheduler_vault_codec_laps_over_2 gauge")
                o.append(f"pool_scheduler_vault_codec_laps_over_2 "
                         f"{self.scheduler_vault_codec_laps_over_2}")
            if self.scheduler_vault_evictions:
                o.append("# TYPE pool_scheduler_vault_evictions_total counter")
                for reason, v in sorted(self.scheduler_vault_evictions.items()):
                    o.append(f"pool_scheduler_vault_evictions_total{_lbl(reason=reason)} {v}")
            if self.scheduler_vault_purge:
                # t2653/F-523: bytes devolvidos pelo descarte manual do cofre. O contador de
                # SESSOES descartadas fica em `evictions_total{reason="purge"}`; este e' o
                # numero que decide se o tmpfs do cofre precisa de mais folga.
                o.append("# TYPE pool_scheduler_vault_purge_bytes_total counter")
                o.append(f"pool_scheduler_vault_purge_bytes_total {self.scheduler_vault_purge}")
            if self.scheduler_vault_stale is not None:
                # t2921: o estoque obsoleto por troca de contrato. Com a expiracao automatica
                # DESLIGADA (default) e' o numero que diz se vale ligar/purgar na mao; com ela
                # ligada, e' a prova de que o cofre ficou limpo (volta a 0).
                o.append("# TYPE pool_scheduler_vault_stale_snapshots gauge")
                o.append(f"pool_scheduler_vault_stale_snapshots {self.scheduler_vault_stale}")
            if self.scheduler_vault_saves:
                # t2509 #1: `increase(...{result="refused",reason="engine"}[10m]) > 0` e' a
                # regra de alerta da recusa de save da engine (o `save_recusado` de 30/11).
                o.append("# TYPE pool_scheduler_vault_saves_total counter")
                for (result, reason), v in sorted(self.scheduler_vault_saves.items()):
                    o.append("pool_scheduler_vault_saves_total"
                             f"{_lbl(result=result, reason=reason)} {v}")
            if self.kv_lost:
                # F-415/t2519#8: a serie UNICA do KV perdido. `increase(pool_kv_lost_total
                # {reason=~"save_recusado|host_cap|park_failed"}[1h]) > 0` e' a regra do
                # `tools/pp_alert.py` (job horario); os outros motivos ficam para diagnostico.
                o.append("# HELP pool_kv_lost_total KV que o pool PERDEU (nao a tentativa), por "
                         "motivo: `save_recusado` = a engine recusou o save; `host_cap` = a "
                         "admissao recusou a vitima pelo teto do cofre; `park_failed` = o park "
                         "nao completou depois do POST (F-415/t2519#8).")
                o.append("# TYPE pool_kv_lost_total counter")
                for reason, v in sorted(self.kv_lost.items()):
                    o.append(f"pool_kv_lost_total{_lbl(reason=reason)} {v}")
            if self.scheduler_vault_transfers:
                o.append("# TYPE pool_scheduler_vault_transfers_total counter")
                for (direction, result), v in sorted(self.scheduler_vault_transfers.items()):
                    o.append("pool_scheduler_vault_transfers_total"
                             f"{_lbl(direction=direction, result=result)} {v}")
            if self.scheduler_cold_s_paid:
                o.append("# HELP pool_scheduler_cold_s_paid_seconds_total Segundos de prefill "
                         "frio PAGOS por turno, medidos em `timings.prompt_ms` (t2616/C12): "
                         "quanto o pool gastou por ter perdido o KV, por placa/produto/motivo.")
                o.append("# TYPE pool_scheduler_cold_s_paid_seconds_total counter")
                for (b, product, reason), v in sorted(self.scheduler_cold_s_paid.items()):
                    o.append("pool_scheduler_cold_s_paid_seconds_total"
                             f"{_lbl(backend=b, product=product, reason=reason)} {v:.3f}")
                o.append("# TYPE pool_scheduler_cold_s_paid_total counter")
                for (b, product, reason), n in sorted(self.scheduler_cold_s_paid_count.items()):
                    o.append("pool_scheduler_cold_s_paid_total"
                             f"{_lbl(backend=b, product=product, reason=reason)} {n}")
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
            if self.board_kv_evictions:
                # t2824: despejos de KV acumulados por placa — a serie que faltava para o
                # terceiro sinal do detector de carga (F-416/t2578).
                o.append("# HELP pool_board_kv_evictions_total Despejos de KV acumulados por "
                         "placa (BoardState.evicted_lru): despejo unificado da engine e reuso "
                         "de slot. Monotonico enquanto o processo vive.")
                o.append("# TYPE pool_board_kv_evictions_total counter")
                for b, v in sorted(self.board_kv_evictions.items()):
                    o.append(f"pool_board_kv_evictions_total{_lbl(backend=b)} {int(v)}")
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
            # F-416/t2578: troca de setup dirigida por CARGA. As gauges sao a leitura do
            # `LoadSwitch` (o sinal que justifica a troca e onde o parque esta'), e o
            # contador separa a decisao do desfecho — em `shadow` o `result` e' `shadow`,
            # entao "decidiu e nao executou" e' visivel sem abrir o journal.
            if self.load_switch_state is not None:
                est = self.load_switch_state
                prod = est["product"]
                o.append("# HELP pool_load_switch_active 1 = parque no setup de sobrecarga")
                o.append("# TYPE pool_load_switch_active gauge")
                o.append(f"pool_load_switch_active"
                         f"{_lbl(product=prod, mode=est['mode'])} {1 if est['active'] else 0}")
                o.append("# TYPE pool_load_switch_shadow gauge")
                o.append(f"pool_load_switch_shadow{_lbl(product=prod)} "
                         f"{1 if est['shadow'] else 0}")
                sinais = est.get("signals") or {}
                if sinais:
                    o.append("# HELP pool_load_switch_signal Janela de sobrecarga do produto "
                             "(ocupacao media, fila, espera e despejos LRU).")
                    o.append("# TYPE pool_load_switch_signal gauge")
                    for nome, valor in sorted(sinais.items()):
                        o.append(f"pool_load_switch_signal"
                                 f"{_lbl(product=prod, signal=nome)} {valor}")
            if self.load_switch_decisions:
                o.append("# TYPE pool_load_switch_decisions_total counter")
                for (prod, setup, reason, result), v in sorted(self.load_switch_decisions.items()):
                    o.append("pool_load_switch_decisions_total"
                             f"{_lbl(product=prod, setup=setup, reason=reason, result=result)} {v}")
            # t2941: politica por TRAFEGO. A gauge `profile` diz em qual setup o parque esta'
            # e qual a politica quer (`target`); `share` e' o sinal por produto (a fracao de
            # requisicoes na janela) — e' com ele que se calibra `share_min` no shadow.
            if self.traffic_state is not None:
                est = self.traffic_state
                o.append("# HELP pool_traffic_shadow 1 = a politica por trafego decide e nao "
                         "executa (`units.traffic.mode: shadow`).")
                o.append("# TYPE pool_traffic_shadow gauge")
                o.append(f"pool_traffic_shadow {1 if est['shadow'] else 0}")
                o.append("# HELP pool_traffic_profile 1 = setup em que o parque esta' agora.")
                o.append("# TYPE pool_traffic_profile gauge")
                o.append(f"pool_traffic_profile{_lbl(setup=est['setup'])} 1")
                if est["target"]:
                    o.append("# HELP pool_traffic_target 1 = perfil que a politica quer "
                             "montar (igual ao atual quando nao ha' decisao pendente).")
                    o.append("# TYPE pool_traffic_target gauge")
                    o.append(f"pool_traffic_target{_lbl(setup=est['target'])} 1")
                if est["blocked_by"]:
                    o.append("# HELP pool_traffic_blocked 1 = guarda que esta' segurando a "
                             "troca neste ciclo (o motivo, como label).")
                    o.append("# TYPE pool_traffic_blocked gauge")
                    o.append(f"pool_traffic_blocked{_lbl(reason=est['blocked_by'])} 1")
                demandas = est.get("demand") or {}
                if demandas:
                    o.append("# HELP pool_traffic_share Fracao de requisicoes do produto na "
                             "janela de demanda (0..1).")
                    o.append("# TYPE pool_traffic_share gauge")
                    for produto, dado in sorted(demandas.items()):
                        o.append(f"pool_traffic_share{_lbl(product=produto)} "
                                 f"{float(dado.get('share') or 0.0)}")
                    o.append("# HELP pool_traffic_requests Requisicoes do produto na janela.")
                    o.append("# TYPE pool_traffic_requests gauge")
                    for produto, dado in sorted(demandas.items()):
                        o.append(f"pool_traffic_requests{_lbl(product=produto)} "
                                 f"{int(dado.get('requests') or 0)}")
                    o.append("# HELP pool_traffic_unserved Recusas (`503 setup_unavailable`) "
                             "do produto na janela.")
                    o.append("# TYPE pool_traffic_unserved gauge")
                    for produto, dado in sorted(demandas.items()):
                        o.append(f"pool_traffic_unserved{_lbl(product=produto)} "
                                 f"{int(dado.get('unserved') or 0)}")
            if self.traffic_decisions:
                o.append("# TYPE pool_traffic_decisions_total counter")
                for (target, reason, frm, result), v in sorted(self.traffic_decisions.items()):
                    o.append("pool_traffic_decisions_total"
                             f"{_lbl(**{'from': frm}, target=target, reason=reason, result=result)} {v}")
            if self.traffic_agreements:
                o.append("# HELP pool_traffic_shadow_agreement_total Trocas do dono atual "
                         "comparadas com a decisao da sombra (`agree|disagree|no_decision`), "
                         "por origem da troca.")
                o.append("# TYPE pool_traffic_shadow_agreement_total counter")
                for (origin, result), v in sorted(self.traffic_agreements.items()):
                    o.append("pool_traffic_shadow_agreement_total"
                             f"{_lbl(origin=origin, result=result)} {v}")
            # t2638/F-516b: saude dos shadows. `configured` e' a flag da config, `quiet_s` o
            # relogio desde a ultima avaliacao e `evaluations` as decisoes registradas — a
            # regra `shadow` do `pp_alert` dispara com `configured == 1` e `quiet_s >= 24 h`
            # ("shadow vivo e cego": ligado e sem avaliar). Publicadas sempre que o
            # scheduler existe, com 0 quando a flag esta' desligada, para a serie existir
            # antes do 1o incidente (mesmo criterio do flapping).
            if self.shadow_health:
                o.append("# HELP pool_shadow_configured 1 = a flag do shadow esta' ligada na "
                         "config (leitura de `settings`, nao do objeto).")
                o.append("# TYPE pool_shadow_configured gauge")
                for nome, est in sorted(self.shadow_health.items()):
                    o.append(f"pool_shadow_configured{_lbl(shadow=nome)} "
                             f"{1 if est.get('configured') else 0}")
                o.append("# HELP pool_shadow_quiet_s Segundos desde a ultima avaliacao pedida "
                         "ao shadow (nenhuma = desde a subida do processo).")
                o.append("# TYPE pool_shadow_quiet_s gauge")
                for nome, est in sorted(self.shadow_health.items()):
                    o.append(f"pool_shadow_quiet_s{_lbl(shadow=nome)} "
                             f"{float(est.get('quiet_s') or 0.0):.1f}")
                o.append("# HELP pool_shadow_evaluations_total Decisoes registradas pelo "
                         "shadow desde a subida (0 com o shadow avaliando = calibragem).")
                o.append("# TYPE pool_shadow_evaluations_total counter")
                for nome, est in sorted(self.shadow_health.items()):
                    o.append(f"pool_shadow_evaluations_total{_lbl(shadow=nome)} "
                             f"{int(est.get('evaluations') or 0)}")
                # t2824: `ticks` x `decisions_since_boot` x `blocked_by` por shadow. E' o que
                # separa "nao roda" (quiet_s) de "roda e nunca poderia decidir" (o sinal do
                # F-508, zerado por construcao em 98,7 h).
                o.append("# HELP pool_shadow_ticks_total Ciclos AVALIADOS pelo shadow desde a "
                         "subida (varredura pedida, turno comparado, tick do load_switch).")
                o.append("# TYPE pool_shadow_ticks_total counter")
                for nome, est in sorted(self.shadow_health.items()):
                    o.append(f"pool_shadow_ticks_total{_lbl(shadow=nome)} "
                             f"{int(est.get('ticks') or 0)}")
                o.append("# HELP pool_shadow_decisions_total Decisoes que MUDARIAM algo "
                         "(despejo real, migracao, troca) desde a subida.")
                o.append("# TYPE pool_shadow_decisions_total counter")
                for nome, est in sorted(self.shadow_health.items()):
                    o.append(f"pool_shadow_decisions_total{_lbl(shadow=nome)} "
                             f"{int(est.get('decisions_since_boot') or 0)}")
                motivos = [(nome, motivo, int(n))
                           for nome, est in sorted(self.shadow_health.items())
                           for motivo, n in sorted(dict(est.get('blocked_by') or {}).items())]
                if motivos:
                    o.append("# HELP pool_shadow_blocked_by_total Ciclos do shadow bloqueados "
                             "por motivo (o modal do /stats e' o argmax).")
                    o.append("# TYPE pool_shadow_blocked_by_total counter")
                    for nome, motivo, n in motivos:
                        o.append("pool_shadow_blocked_by_total"
                                 f"{_lbl(shadow=nome, reason=motivo)} {n}")
                recusas = [(nome, int(est.get('would_refuse') or 0))
                           for nome, est in sorted(self.shadow_health.items())
                           if 'would_refuse' in est]
                if recusas:
                    o.append("# HELP pool_shadow_would_refuse_total Sessoes que o "
                             "`admit_floor` recusaria (P(continuar) x P(volta) abaixo do "
                             "limiar) — a folha mais barata da politica por valor.")
                    o.append("# TYPE pool_shadow_would_refuse_total counter")
                    for nome, n in recusas:
                        o.append(f"pool_shadow_would_refuse_total{_lbl(shadow=nome)} {n}")
            if self.setup_switch_seconds_count:
                # F-240/t2514: custo medido da troca. Mesmo formato do
                # `pool_request_duration_seconds` (histograma com `le` cumulativo).
                o.append("# HELP pool_setup_switch_seconds Tempo de parede de uma troca de "
                         "setup (drain -> migra -> para/sobe -> readmite).")
                o.append("# TYPE pool_setup_switch_seconds histogram")
                for (f, t, r), _total in sorted(self.setup_switch_seconds_count.items()):
                    labels = {'from': f, 'to': t, 'result': r}
                    for bucket in SETUP_SWITCH_SECONDS_BUCKETS:
                        n = self.setup_switch_seconds_bucket.get((f, t, r, bucket), 0)
                        o.append("pool_setup_switch_seconds_bucket"
                                 f"{_lbl(le=_fmt_le(bucket), **labels)} {n}")
                    n_all = self.setup_switch_seconds_count[(f, t, r)]
                    o.append("pool_setup_switch_seconds_bucket"
                             f"{_lbl(le='+Inf', **labels)} {n_all}")
                    o.append(f"pool_setup_switch_seconds_sum{_lbl(**labels)} "
                             f"{self.setup_switch_seconds[(f, t, r)]:.6f}")
                    o.append(f"pool_setup_switch_seconds_count{_lbl(**labels)} {n_all}")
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
            if self.scheduler_dispatch_failures:
                # F-419/t2523: a recusa de despacho tem serie propria (placa + tipo).
                # `sum(increase(pool_scheduler_dispatch_failures_total[10m])) > 2` e' a
                # regra do `tools/pp_alert.py`.
                o.append("# HELP pool_scheduler_dispatch_failures_total Despachos que "
                         "falharam DEPOIS de reservar o slot (contencao: save/restore, "
                         "migracao v4, transporte); cada falha vira 503 no cliente.")
                o.append("# TYPE pool_scheduler_dispatch_failures_total counter")
                for (b, kind), v in sorted(self.scheduler_dispatch_failures.items()):
                    o.append(f"pool_scheduler_dispatch_failures_total"
                             f"{_lbl(backend=b, type=kind)} {v}")
            if self.scheduler_product_fallbacks:
                # F-421/t2523: `local/aux` servido fora do produto pedido (35b -> 27b).
                o.append("# HELP pool_scheduler_product_fallbacks_total Chamadas de um "
                         "alias servidas no produto de fallback (produto pedido fora do "
                         "setup ativo).")
                o.append("# TYPE pool_scheduler_product_fallbacks_total counter")
                for (frm, to), v in sorted(self.scheduler_product_fallbacks.items()):
                    o.append(f"pool_scheduler_product_fallbacks_total"
                             f"{_lbl(product=frm, fallback=to)} {v}")
            if self.scheduler_preset_overflows:
                # t2839: pedido acima do preset padrao servido pelo preset LONGO do mesmo
                # alias (decisao de admissao, antes de qualquer troca de setup).
                o.append("# HELP pool_scheduler_preset_overflows_total Pedidos que passaram "
                         "do preset padrao do produto e foram servidos pelo preset longo do "
                         "mesmo alias (`products.<p>.preset_overflow`).")
                o.append("# TYPE pool_scheduler_preset_overflows_total counter")
                for (frm, to), v in sorted(self.scheduler_preset_overflows.items()):
                    o.append(f"pool_scheduler_preset_overflows_total"
                             f"{_lbl(product=frm, preset=to)} {v}")
            if self.scheduler_vault_guard is not None:
                # F-423/t2523: 1 = F-238 ativo (todos os dirs travados), 0 = degradado.
                # Publicado SEMPRE (quando ha' cofre): o alerta existe desde a subida.
                o.append("# HELP pool_scheduler_vault_guard_active Guard de dono unico do "
                         "cofre ativo (1) ou degradado/inativo (0), F-238/F-422.")
                o.append("# TYPE pool_scheduler_vault_guard_active gauge")
                o.append(f"pool_scheduler_vault_guard_active "
                         f"{self.scheduler_vault_guard.get('active', 0)}")
                if self.scheduler_vault_guard_dirs:
                    # F-427/t2529: QUAL diretorio degradou (o agregado so' diz que algum).
                    # Mesma semantica: 1 = travado aqui, 0 = sem trava/desligado.
                    o.append("# HELP pool_scheduler_vault_guard_dir_active Guard de dono "
                             "unico do cofre ativo (1) ou degradado (0) POR diretorio, "
                             "F-238/F-422/F-427.")
                    o.append("# TYPE pool_scheduler_vault_guard_dir_active gauge")
                    for diretorio, valor in sorted(self.scheduler_vault_guard_dirs.items()):
                        o.append(f"pool_scheduler_vault_guard_dir_active"
                                 f"{_lbl_livre(dir=diretorio)} {valor}")
        # L5/t2875: gauges de PLACA e energia (VRAM livre/total, temperatura, potencia,
        # engine na GPU e idade da amostra). Ate' aqui esses numeros so' existiam no JSON do
        # `/stats.health` — nenhum alerta automatico (`tools/pp_alert.py` le so' `/metrics`)
        # conseguia olhar placa. Semantica de amostra: ver `_render_gpu_gauges`.
        if self.wait_streams or self.wait_stream_count:
            # L1/t2877: espera in-band. Series NOVAS (aditivas): so' aparecem com a flag
            # `wait_stream_s > 0` e depois do primeiro pedido que passou pela espera.
            o.append("# HELP pool_wait_stream_total Esperas in-band (200 + SSE de posicao "
                     "antes da admissao) por resultado.")
            o.append("# TYPE pool_wait_stream_total counter")
            for resultado, valor in sorted(self.wait_streams.items()):
                o.append(f"pool_wait_stream_total{_lbl(resultado=resultado)} {valor}")
            if self.wait_stream_count:
                o.append("# HELP pool_wait_stream_seconds Segundos com o cliente em espera "
                         "in-band (do 200 antecipado ate a admissao, o erro ou a saida).")
                o.append("# TYPE pool_wait_stream_seconds histogram")
                for resultado in sorted(self.wait_stream_count):
                    acumulado = 0
                    for limite in WAIT_STREAM_BUCKETS:
                        acumulado += self.wait_stream_bucket[(resultado, limite)]
                        o.append(f"pool_wait_stream_seconds_bucket"
                                 f"{_lbl(resultado=resultado, le=_fmt_le(limite))} {acumulado}")
                    total = self.wait_stream_count[resultado]
                    o.append(f"pool_wait_stream_seconds_bucket"
                             f"{_lbl(resultado=resultado, le='+Inf')} {total}")
                    o.append(f"pool_wait_stream_seconds_sum{_lbl(resultado=resultado)} "
                             f"{self.wait_stream_seconds[resultado]:.3f}")
                    o.append(f"pool_wait_stream_seconds_count{_lbl(resultado=resultado)} "
                             f"{total}")
        if self.gpu_gauges and self.gpu_samples:
            o.extend(self._render_gpu_gauges())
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
