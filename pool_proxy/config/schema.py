"""Configuracao do pool-proxy: modelo de dados (DESENHO F3).

Somente dataclasses: os defaults e o contrato de chaves. A validacao e a
leitura do YAML ficam em `validate.py` (importadas pelo `__init__` do pacote,
que e o ponto de import historico: `from pool_proxy.config import ...`).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..paths import state_path


@dataclass
class ModePolicy:
    """Politica de troca de modo de um backend em router mode (tempos em segundos)."""
    demand_window_s: float = 300.0       # janela deslizante de demanda por modelo pedido
    switch_min_dwell_s: float = 60.0     # demanda do outro modo tem de se estender por este intervalo
    switch_min_requests: int = 1         # minimo de pedidos do outro modo na janela
    min_mode_s: float = 600.0            # tempo minimo no modo atual
    switch_margin_requests: int = 0      # >0: com o modo atual em uso (pedido em voo), a demanda esperando deve ser >= demanda dele + margem (1 = empate nao troca)
    busy_threshold_requests: int = 2     # modo atual com menos pedidos que isto na janela conta como "abaixo do limiar"
    drain_timeout_s: float = 120.0       # espera pelos pedidos em voo antes de abortar a troca
    switch_timeout_s: float = 120.0      # espera maxima de um pedido por modelo indisponivel
    load_timeout_s: float = 300.0
    unload_timeout_s: float = 180.0      # MI50: stop-timeout do preset = 120
    op_timeout_s: float = 60.0           # timeout HTTP das chamadas de gerencia e de slot save/restore
    poll_s: float = 0.5
    eval_interval_s: float = 5.0
    fail_backoff_s: float = 30.0         # pausa apos troca que falhou/abortou
    recover_interval_s: float = 30.0     # tentativas de recuperar backend marcado unhealthy
    save_slots: bool = True
    save_min_tokens: int = 256           # so salva slot com cache >= isto
    swap_estimate_s: float = 30.0        # penalidade inicial de custo para modelo nao carregado
    alive_check_s: float = 15.0          # confere no router se os modelos do modo atual seguem rodando (0 = nunca)
    low_switch: bool = False             # demanda da faixa low pode trocar o modo (so com o router sem uso de primeiro plano)
    low_switch_dwell_s: float = 60.0     # a demanda low tem de esperar pelo menos isto antes de trocar
    low_switch_min_requests: int = 1     # minimo de pedidos low esperando pelo outro modo


@dataclass
class BackendCfg:
    name: str
    url: str
    engine_id: str = ""  # stable configured ID for a direct engine endpoint
    engine_owner: str = ""  # expected authenticated proxy principal at a direct endpoint
    model_engine_ids: dict[str, str] = field(default_factory=dict)  # exact child IDs in router mode
    model_engine_owners: dict[str, str] = field(default_factory=dict)  # authenticated proxy principal per child
    model_state_formats: dict[str, str] = field(default_factory=dict)
    model_gguf_paths: dict[str, str] = field(default_factory=dict)  # proxy read-only paths, per canonical model
    slotops_ledger_dir: str = field(default_factory=lambda: state_path("slot-operations"))
    key_env: str = ""          # nome da variavel de ambiente com a chave (nunca a chave)
    vision: bool = False
    ctx_max: int = 0           # 0 = sem limite conhecido
    kv_unified_ctx: int = 0    # >0: KV unificado compartilhado pelos slots (tokens); a faixa low libera slots para caber
    np: int = 1                # slots = concorrencia maxima
    weight: float = 1.0        # >1 favorece o backend no custo
    prefill_tps: float = 500.0
    decode_tps: float = 30.0
    overflow: bool = False     # destino de spill; fora do roteamento normal
    models: list[str] = field(default_factory=list)  # backend direto: modelos do cliente que ele serve (vazio = todos)
    router: bool = False       # llama-server em router mode (varios modelos, um arranjo ativo por vez)
    modes: dict[str, list[str]] = field(default_factory=dict)   # modo -> modelos carregados nele
    default_mode: str = ""
    nontext_idle_s: float = 0.0  # opt-in: return from nontext modes to default after idle
    nontext_modes: list[str] = field(default_factory=list)
    default_model: str = ""    # modelo usado quando o pedido nao nomeia um modelo conhecido do router
    model_aliases: dict[str, str] = field(default_factory=dict)  # alias do cliente -> nome canonico
    no_slot_save: list[str] = field(default_factory=list)  # modelos sem --slot-save-path: nao salvar/restaurar slots
    mode_policy: ModePolicy = field(default_factory=ModePolicy)
    handoff_model_path: str = ""  # caminho exato anunciado em /props
    handoff_gguf_path: str = ""   # mesmo GGUF, montado read-only no proxy para SHA256
    handoff_state_format: str = ""  # contrato verificado: build/ABI, K/V, rotacao e patches
    handoff_model: str = ""         # destino router: modelo canonico (secao do preset) que recebe o handoff
    handoff_preset: dict[str, str] = field(default_factory=dict)  # destino router: opcoes que o preset do modelo deve declarar (cache-type-k, cache-type-v, kv-unified...)


@dataclass
class Handoff35:
    """Handoff do 35B: prefill na 3090 (engine de troca) -> decode no mi50-35b."""
    enabled: bool = False
    # aliases do cliente que disparam o handoff (o gate exige o modelo 35B)
    models: list[str] = field(default_factory=lambda: ["qwen3.6-35b", "batch/35b"])
    router_model: str = "mi50-35b"       # nome canonico do destino no router
    min_tokens: int = 64000              # gate: prompt estimado/exato
    max_cached_tokens: int = 8192        # cache util no MI50: acima disto nao vale a troca
    source: str = "rtx3090-27b"          # backend que cede a placa (parado com dreno)
    target: str = "mi50-router"          # backend que decodifica
    ctl_url: str = "http://rtx3090-host:8017"    # prefill35-ctl no rtx3090-host
    ctl_key_env: str = "POOL_KEY_PREFILL35"
    ctl_timeout_s: float = 120.0
    open_timeout_s: float = 300.0        # stop 27B + load 35B (~13 s medidos; folga p/ VRAM fria)
    close_timeout_s: float = 300.0       # stop 35B + volta do 27B + prova POST
    lease_timeout_s: float = 150.0       # troca de modo m27->m35 no router
    reconcile_timeout_s: float = 20.0
    tokens_timeout_s: float = 120.0
    stage_timeout_s: float = 180.0       # chamadas de slot/capacidade
    open_ttl_s: float = 900.0            # TTL da janela no ctl (sem heartbeat => 27B volta)
    hold_wait_s: float = 90.0            # fila curta dos pedidos 27B durante a janela
    health_interval_s: float = 30.0      # /state do ctl (janela orfa, readiness)
    engine_id: str = "prefill35-3090"    # --slot-operation-engine-id do engine de prefill
    engine_owner: str = "proxy"
    source_np: int = 2
    target_np: int = 2
    source_ctx_slot: int = 131072        # ctx/slot do engine de prefill (-c 262144 -np 2)
    expected_preset: dict[str, str] = field(
        default_factory=lambda: {"cache-type-k": "q8_0", "cache-type-v": "q8_0"})
    prefills_tps: float = 1800.0         # prefill medido do 35B na 3090 (: 1797-2426 t/s)
    prefill_margin: float = 1.6
    stage_overhead_s: float = 90.0
    ledger_dir: str = field(default_factory=lambda: state_path("slot-operations"))

    def prefill_budget_s(self, tokens: int) -> float:
        if tokens <= 0 or self.prefills_tps <= 0:
            return self.stage_timeout_s
        return max(self.stage_timeout_s,
                   tokens / self.prefills_tps * self.prefill_margin + self.stage_overhead_s)


@dataclass
class TestJobsPolicy:
    """Limiares do escalonador de jobs de teste (/prototipo, decisoes D1-D7).

    ``require_engine_stopped`` e o que fecha D1 sem inventar controle remoto: a placa so e
    cedida para um job de GPU quando a engine de producao esta PARADA (``engine_up`` falso).
    No pool-host o pool nao consegue parar/usar a engine de outro container, entao com ``true`` um job de
    GPU nunca e admitido por acidente: ele fica na fila com motivo ``engine-up``.
    """
    min_idle_s: float = 300.0
    ttft_p95_ceiling_s: float = 30.0
    cpu_min_idle_s: float = 15.0
    queue_short_s: float = 20.0
    retry_after_s: float = 15.0
    retry_after_max_s: float = 60.0
    drain_s: float = 20.0
    kill_grace_s: float = 10.0
    settle_s: float = 10.0
    tick_s: float = 2.0                 # ciclo do escalonador
    ttft_window_n: int = 50             # amostras de TTFT (prompt_ms) para o p95
    require_engine_stopped: bool = False
    cpu_requires_healthy: bool = True   # CPU nao depende da engine (job roda no host do pool)


@dataclass
class TestJobsBoard:
    """Placa vista pelo escalonador: quais backends a compoem e como o lease e guardado."""
    backends: list[str] = field(default_factory=list)
    holds: str = "file"                 # file (pool-local) | ticket (formato nativo do gpu-run)
    holds_dir: str = field(default_factory=lambda: state_path("testjobs", "holds"))
    max_daily_s: float = 3600.0         # orcamento diario da placa (soma dos budget_s)
    vram_cmd: list[str] = field(default_factory=list)  # sonda local opcional: primeiro inteiro = MiB livres
    vram_timeout_s: float = 3.0
    vram_cache_s: float = 30.0
    cpu_weight: int = 0                 # D6: >0 tenta systemd-run --scope -p CPUWeight=N; senao nice
    cpu_max_inflight: int = 1           # 1 job de CPU por placa (nao roubar prefill de varios)
    #: executor co-localizado com a placa (mi50-host/rtx3090-host). Sem ele o pool no pool-host nao tem
    # como rodar um job de GPU (§5.1): `allow_gpu_jobs` so pode ser true com executor.
    allow_gpu_jobs: bool = False
    executor_url: str = ""              # ex.: http://mi50-host:8110 (so IP interno)
    executor_job_root: str = ""         # allowlist do comando NO CT da placa (mesma regra do job_root)
    executor_timeout_s: float = 10.0    # teto por chamada HTTP ao executor
    executor_probe_s: float = 3.0       # cache do /health do executor (sinal de admissao)


@dataclass
class TestJobsCfg:
    """Bloco ``settings.testjobs`` (D5: escalonador in-process no pool-proxy)."""
    enabled: bool = False
    # D7: kill switch em runtime; sob `settings.testjobs`, mas o arquivo mora no diretorio de estado
    # (F4: `POOL_PROXY_STATE_DIR` manda, como nos ledgers).
    disable_file: str = field(default_factory=lambda: state_path("testjobs.disable"))
    header: str = "x-pool-test-token"                            # D7: chave propria, nunca a do pool
    token_env: str = ""                 # nome da variavel (nunca a chave)
    token_file: str = ""                # arquivo da chave (chmod 600), alternativa ao env
    # systemd LoadCredential=<nome>: o arquivo da chave fica 600 root e so o servico le
    token_credential: str = ""
    job_root: str = field(default_factory=lambda: state_path("testjobs"))  # comandos so daqui para baixo
    max_jobs: int = 32                  # teto de jobs simultaneos na fila (memoria)
    policy: TestJobsPolicy = field(default_factory=TestJobsPolicy)
    boards: dict[str, TestJobsBoard] = field(default_factory=dict)

    def board(self, name: str) -> TestJobsBoard | None:
        return self.boards.get(name)


# ---- router de unidade / parque heterogeneo (, R7) ------------------
# Chaves novas, todas inertes sem `settings.units.enabled`. Ver `pool_proxy/units.py`
# para o modelo de execucao (unidade, modo do parque, placement de produto).


@dataclass
class UnitCfg:
    """Unidade fisica do parque (uma placa, com o que ela hospeda).

    Uma unidade com `shared: true` roda **um** produto por vez: a troca e por modo (mesma
    histerese do `mi50-router` de hoje) e drena os pedidos em voo antes de trocar.
    """
    arch: str = "cuda"              # cuda | hip
    vram_gib: float = 0.0
    shared: bool = False            # produtos alternam por modo nesta unidade (troca + drain)
    rpc: str = ""                   # "" | server | client (bloco M-RPC: estagio por ggml-rpc)
    host: str = ""                  # node/NUMA ou container da unidade (rotulo; nao decide rota)


@dataclass
class PlacementCfg:
    """Um produto servido por um backend do pool usando um conjunto de unidades."""
    product: str
    backend: str
    units: list[str] = field(default_factory=list)
    model: str = ""                 # modelo canonico/anunciado pelo backend (vazio = slot do router)
    ctx: int = 0                    # contrato de contexto do produto neste backend (tokens)
    offload: bool = False           # engine com experts em RAM: passa pela admissao RAM/CPU
    working_set_mib: float = 0.0    # RAM propria da engine de offload (hospedado + cache)


@dataclass
class ParkModeCfg:
    """Modo de operacao do parque: o conjunto de placements que rodam juntos.

    `block: true` = um processo sobre varias unidades (M-HIP, M-RPC). As unidades do bloco
    ficam **exclusivas**: nada mais nelas, e a troca de modo drena os produtos anteriores.
    """
    placements: list[PlacementCfg] = field(default_factory=list)
    block: bool = False
    description: str = ""


@dataclass
class ProductCfg:
    """Contrato minimo e preferencia de unidade por produto."""
    ctx_min: int = 0
    prefer: list[str] = field(default_factory=list)   # ordem de preferencia das unidades


@dataclass
class UnitModePolicy:
    """Histerese da troca de produto na unidade compartilhada (S2: 'router de unidade').

    Nomes identicos aos de `ModePolicy` de proposito: e o mesmo mecanismo que ja opera o
    par MI50 hoje, so que por unidade. Tempos em segundos.
    """
    demand_window_s: float = 300.0
    switch_min_dwell_s: float = 10.0
    switch_min_requests: int = 1
    min_mode_s: float = 120.0
    busy_threshold_requests: int = 4
    drain_timeout_s: float = 180.0
    switch_timeout_s: float = 180.0
    fail_backoff_s: float = 120.0
    eval_interval_s: float = 5.0


@dataclass
class AdmissionCfg:
    """Admissao por RAM/CPU para backends com offload (experts/weights fora da VRAM).

    Fail-closed: sem amostra do host, um placement de offload nao e admitido
    (`fail_open: true` inverte isso, explicitamente).
    """
    enabled: bool = False
    mem_floor_mib: float = 4096.0   # RAM livre exigida DEPOIS do `working_set_mib` do placement
    cpu_load_max: float = 0.85      # load1/ncpu maximo no node da unidade
    sample_ttl_s: float = 1.0       # validade da amostra do host
    fail_open: bool = False
    offload_backends: list[str] = field(default_factory=list)  # backends marcados sem `offload` no placement


@dataclass
class HandoffV4Cfg:
    """Contrato de estado v4 e gate do handoff entre unidades.

    Os nomes espelham o `state_contract` anunciado pela engine promovida em 2026-11-18
 (`family`/`kv_layout`/`state_version`,) e o transporte de estado continua o do
    `handoff.py`: save na origem, restore no destino, estado de draft nao viaja.
    """
    enabled: bool = False
    min_tokens: int = 8192
    family: str = "mainline-v1.0.0+fork"
    kv_layout: str = "upstream-v1.0.0-rotation"
    state_version: int = 4
    cache_type_k: str = "q8_0"
    cache_type_v: str = "q4_0"
    allow_same_unit: bool = False   # por padrao o handoff e **entre** unidades
    timeout_s: float = 180.0


@dataclass
class UnitsCfg:
    """Router de unidade (R7): unidades, modos de bloco, produtos, admissao e handoff v4."""
    enabled: bool = False
    default_mode: str = "M-sep"
    units: dict[str, UnitCfg] = field(default_factory=dict)
    modes: dict[str, ParkModeCfg] = field(default_factory=dict)
    products: dict[str, ProductCfg] = field(default_factory=dict)
    policy: UnitModePolicy = field(default_factory=UnitModePolicy)
    admission: AdmissionCfg = field(default_factory=AdmissionCfg)
    handoff: HandoffV4Cfg = field(default_factory=HandoffV4Cfg)
    mode_min_s: float = 120.0        # tempo minimo no modo do parque antes de outro bloco
    mode_dwell_s: float = 10.0       # demanda esperando pelo bloco alvo ha quanto tempo
    mode_switch_timeout_s: float = 180.0  # espera maxima de um pedido por produto indisponivel
    drain_timeout_s: float = 180.0   # espera pelos pedidos em voo antes de tomar o bloco
    mode_fail_backoff_s: float = 120.0
    eval_interval_s: float = 5.0


@dataclass
class Settings:
    kv_tiers_enabled: bool = False
    kv_tiers_hot: str = '/kvslots/handoff/tiers'
    kv_tiers_cold: str = '/kvslots-cold'
    kv_tiers_hot_bytes: int = 8 * 1024**3
    kv_tiers_cold_bytes: int = 256 * 1024**3
    kv_tiers_margin_bytes: int = 256 * 1024**2
    kv_tiers_low_water_bytes: int = 6 * 1024**3
    kv_tiers_save_bytes: int = 4 * 1024**3
    kv_tiers_require_mounts: bool = True
    kv_tiers_migrate_policy: bool = False
    kv_tiers_retry_s: float = 120.0     #: intervalo de nova tentativa de ativacao do D2 (backend que voltou)
    kv_tiers_handshake_timeout_s: float = 15.0  #: prazo do handshake D2 por backend (estourar = fora do D2)
    #/P1: 'copia em voo' entra na demanda (nunca no veredito duro). Default OFF.
    kv_tiers_inflight_accounting: bool = False
    #/P3: primeiro passo da demotion poupa o prefixo quente. Default OFF.
    kv_tiers_prefix_protect: bool = False
    kv_tiers_prefix_spare_age_s: int = 3600
    #/P5: instrumentacao de fases (log estruturado + /stats). Nao muda comportamento.
    kv_tiers_phase_log: bool = True
    kv_tiers_phase_samples: int = 400
    #: caminho quente do restore checa tamanho/inode/mtime contra o snapshot
    # imutavel e manda o sha256 completo para auditoria assincrona, fora do flock.
    # Default OFF: o hash completo continua no caminho quente, como antes.
    kv_tiers_stat_verify: bool = False
    #: copia+fsync da demotion fora do flock global (commit atomico no ledger).
    # Default OFF: a demotion mantem o lock global durante a copia, como antes.
    kv_tiers_demote_outside_lock: bool = False
    # Tamanho da fila da auditoria assincrona (melhor-esforco; nunca bloqueia restore).
    kv_tiers_audit_queue: int = 64
    #: a fila de auditoria ganhou retry com backoff e varredura periodica
    # (divida da: job descartado/erro ficava so com a prova de identidade).
    kv_tiers_audit_retry_s: float = 30.0
    kv_tiers_audit_sweep_s: float = 3600.0
    #/P2: pre-busca do trio (page cache/tmpfs) enquanto a requisicao espera.
    # Default OFF. 'pagecache' le o trio e aquece as paginas; 'tmpfs' materializa
    # tambem uma copia residente em tmpfs (verificavel) para o mesmo job.
    kv_tiers_prefetch: bool = False
    kv_tiers_prefetch_mode: str = 'pagecache'
    kv_tiers_prefetch_wait_s: float = 0.0   # 0 = nao bloqueia o restore (so aquece)
    kv_tiers_prefetch_chunk_bytes: int = 4 * 1024**2
    kv_tiers_prefetch_max_bytes: int = 4 * 1024**3
    kv_tiers_prefetch_queue: int = 8
    kv_tiers_prefetch_tmpfs: str = ''       # vazio = raiz quente do tier
    #/P2(a): o handoff de texto do 27B passa a usar o TIER tambem no restore
    # (pin+verify+commit), em vez do caminho flat legado. Exige os DOIS backends
    # (origem e destino) com o contrato snapshot_namespace_v1. Default OFF.
    kv_tiers_handoff: bool = False
    hot_ttl_s: int = 7200
    cold_ttl_s: int = 172800
    nontext_enabled: bool = False
    affinity_max_wait_s: float = 30.0   # afinidade so se a espera estimada couber
    spill_after_s: float = 60.0         # espera estimada acima disto -> overflow
    queue_timeout_s: float = 120.0      # espera real maxima por slot
    long_prompt_tokens: int = 3000      # prompt frio acima disto -> maior prefill_tps
    chars_per_token: float = 3.5
    image_tokens: int = 1000
    default_max_tokens: int = 512
    default_service_s: float = 10.0     # tempo medio inicial por requisicao
    ema_alpha: float = 0.2
    health_interval_s: float = 10.0
    health_timeout_s: float = 5.0
    health_failures: int = 2            # falhas consecutivas para marcar down
    connect_timeout_s: float = 5.0
    max_attempts: int = 3
    affinity_capacity: int = 50000
    probe_enabled: bool = True          # SlotProbe exp24 (sem exp24 cai no espelho local)
    probe_slots_timeout_s: float = 0.8  # /slots passa pela fila do servidor: timeout baixo
    probe_slots_ttl_s: float = 1.5
    probe_tokenize_timeout_s: float = 3.0
    probe_cache_size: int = 256         # LRU de tokenizacao por hash do corpo
    probe_recheck_s: float = 300.0      # reteste de backend marcado sem exp24
    low_priority_header: str = "x-pool-priority"   # valor "low" -> faixa de baixa prioridade
    low_idle_s: float = 15.0            # sem pedido de PRIMEIRO PLANO ha pelo menos isto para aceitar um pedido low
    low_max_inflight: int = 1           # pedidos low simultaneos por backend (limitado a np); low seguido de low nao espera
    low_sticky_tokens: int = 8192       # dono do cache com pelo menos isto reaproveitavel: esperar por ele
    low_sticky_wait_s: float = 30.0     # ... ate isto; depois a migracao de KV (sessao) cobre a troca de backend
    low_session: bool = False           # KV de sessao dos workers low persiste entre turnos (sessions.py)
    low_session_min_tokens: int = 8192  # so salva/restaura estados com pelo menos isto
    low_session_max_bytes: int = 6 * 1024**3   # teto do uso REAL dos sess-* (inclui .ckpt) no tmpfs; despejo LRU
    low_session_ttl_s: int = 7200       # expiracao por idade dos sess-* (segundos); <=0 desliga
    low_session_save_every_tokens: int = 0   # >0: so salva quando o arquivo da sessao esta >= N tokens atras; o slot
                                             # fica "sujo" e e salvo antes de ser sobrescrito (outra sessao, 1o plano)
    low_handoff: bool = False            # faixa low: prefill do que falta na origem do handoff (3090), decode no destino
    low_handoff_min_tokens: int = 8192
    low_handoff_est_factor: float = 1.0  # estimativa sem tokenizar sai 30-40% abaixo do real em contexto de agente
    low_handoff_wait_s: float = 0.0       # espera a origem ociosa (turnos low na 3090 duram segundos; prefill frio nas MI50, minutos)   # tokens a prefillar no destino (estimativa - estado restauravel) para valer
    low_session_min_free_bytes: int = 2 * 1024**3  # folga minima no tmpfs antes de salvar (handoff usa o mesmo)
    low_session_save_from: list[str] = field(default_factory=list)  # backends cujo save e seguro (MI50 split tensor: assert t43)
    low_wait_s: float = 1800.0          # espera maxima de um pedido low por um vao (inclui janelas de GPU)
    low_poll_s: float = 2.0
    #: backpressure de KV sujo. Em vez de 503 imediato ("dirty snapshot unavailable; resident KV
    # preserved"), o pedido espera o writer/save terminar e o slot exclusivo sair, ate `dirty_wait_s`.
    # 0 = comportamento antigo (503 imediato). Vale para: `no exclusively owned low slot`, save em
    # andamento (postsave/writer pos-resposta) e writer pendente/fence de slot sujo.
    dirty_wait_s: float = 120.0
    dirty_poll_s: float = 0.5           # intervalo de re-checagem da espera acima
    #: saida do fence quando a engine/epoch provou reinicio (o KV residente ja foi perdido).
    # Registra a perda (WARNING com sid/slot/tokens), preserva snapshot anterior em disco e devolve o
    # backend ao roteamento. false = fence ate reconciliacao explicita (comportamento puro).
    fence_epoch_exit: bool = True
    #: reparo dos JSON Schemas de tools/response_format antes do forward (caminho unico).
    # `schema_normalize: false` desliga tudo (rollback de 1 linha, sem trocar codigo).
    schema_normalize: bool = True
    schema_minmax_cap: int = 1000       # teto medido: maxItems 1000 ok, 2000 = 400 do conversor
    client_key_env: str = ""          # variavel com a chave exigida dos clientes (vazio = sem auth)
    nontext_routes: dict[str, dict[str, str]] = field(default_factory=dict)
    nontext_wait_s: float = 600.0
    nontext_max_queue: int = 32
    contention_handoff: bool = False  # opt-in; runtime kill switch is a local file
    # F4: kill switch do handoff quente no diretorio de estado (respeita POOL_PROXY_STATE_DIR)
    contention_disable_file: str = field(default_factory=lambda: state_path("contention.disabled"))
    contention_slot_sticky: bool = True  #: turno seguinte herda o slot da conversa (nao o LRU)
    handoff_enabled: bool = False
    handoff_source: str = ""
    handoff_target: str = ""
    handoff_models: list[str] = field(default_factory=list)
    handoff_min_tokens: int = 8192
    handoff_timeout_s: float = 180.0
    handoff_prefill_margin: float = 1.6  # orcamento do prefill da origem = tokens/prefill_tps * isto + folga;
                                         # o timeout NAO pode ser menor que o prefill real do prompt ()
    handoff_stage_overhead_s: float = 60.0  # folga no mesmo orcamento para template/lease/transfer/restore
    handoff_quiesce_s: float = 5.0      # apos falha: espera o slot da origem sair de is_processing (reuso LCP do caminho normal)
    handoff_transport: str = "shared"  # shared ou copy (diretorios montados no proxy)
    handoff_source_dir: str = ""
    handoff_target_dir: str = ""
    handoff_switch_overlap: bool = True  # destino router: troca/carga do modelo durante o prefill da origem
    handoff_35b: Handoff35 = field(default_factory=Handoff35)
    testjobs: TestJobsCfg = field(default_factory=TestJobsCfg)
    #/R7: router de unidade do arranjo 3090 + RX + 1 MI50. Inerte sem `enabled`.
    units: UnitsCfg = field(default_factory=UnitsCfg)

    def handoff_prefill_budget_s(self, tokens: int, prefill_tps: float) -> float:
        """Orcamento de tempo do prefill+save da origem do handoff.

        handoff_timeout_s continua sendo o limite POR chamada HTTP (e o piso deste orcamento);
        o prefill de um prompt grande (~130k tokens) nao cabe nele: 130k a 629 t/s = 207 s e a
 240 s o orcamento ja era 86% consumido (). O orcamento cresce com o numero
        EXATO de tokens e com a taxa de prefill medida do backend, com margem configuravel.
        """
        if tokens <= 0 or prefill_tps <= 0:
            return self.handoff_timeout_s
        need = tokens / prefill_tps * self.handoff_prefill_margin + self.handoff_stage_overhead_s
        return max(self.handoff_timeout_s, need)


@dataclass
class Config:
    backends: list[BackendCfg]
    settings: Settings = field(default_factory=Settings)
    models: list[str] = field(default_factory=lambda: ["pool"])
    host: str = "0.0.0.0"
    port: int = 8100
