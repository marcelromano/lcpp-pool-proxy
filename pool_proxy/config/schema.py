"""Configuracao do pool-proxy: modelo de dados (DESENHO F3).

Somente dataclasses: os defaults e o contrato de chaves. A validacao e a
leitura do YAML ficam em `validate.py` (importadas pelo `__init__` do pacote,
que e o ponto de import historico: `from pool_proxy.config import ...`).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..obs.paths import state_path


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
    # t2196/FN8b: quem escolhe o slot do turno.
    #   "proxy"  (default, contrato historico): o proxy fixa `id_slot` no pedido e forca
    #            `cache_prompt: true`; e' o que os backends do S-MIX/handoff precisam (slot-ops,
    #            save/restore e cofre v4 dependem do slot que o proxy reservou).
    #   "engine": SEM prova de prefixo nesta sessao (lease.cache_reuse_tokens == 0) o proxy NAO
    #            manda `id_slot` e preserva o `cache_prompt` do cliente — o engine escolhe o slot
    #            por LCP ("selected slot by LCP similarity"), que e o que o bench direto faz e o
    #            que sustenta o reuso com `--cache-ram`. Com prova de prefixo o slot e' fixado
    #            como sempre. So para backend sem slot-ops/cofre (ex.: rx-flashnext).
    slot_pick: str = "proxy"
    # t2196/FN8b: espera pelo permit do backend (`np`) depois que o scheduler JA deu o lease.
    #   "legacy" (default): `queue_timeout_s` proprio (120 s) — um pedido que esperou na fila
    #             global pode morrer aqui antes do prazo dele (medido na t2195: 503 em 153 s).
    #   "deadline": a espera e' limitada pelo prazo restante do pedido na fila global
    #            (`interactive_timeout_s`/`batch_timeout_s`) — um unico teto de admissao.
    permit_wait: str = "legacy"
    mode_policy: ModePolicy = field(default_factory=ModePolicy)
    handoff_model_path: str = ""  # caminho exato anunciado em /props
    handoff_gguf_path: str = ""   # mesmo GGUF, montado read-only no proxy para SHA256
    handoff_state_format: str = ""  # contrato verificado: build/ABI, K/V, rotacao e patches
    handoff_model: str = ""         # destino router: modelo canonico (secao do preset) que recebe o handoff
    handoff_preset: dict[str, str] = field(default_factory=dict)  # destino router: opcoes que o preset do modelo deve declarar (cache-type-k, cache-type-v, kv-unified...)
    #: t2916: exige que as DUAS pontas do handoff publiquem `state_layout_descriptor` em
    #: `/props.state_contract` e que os campos de geometria/preset batam (`arch`, `kv_unified`,
    #: `n_seq_max`, `rs_seq`, `rs_replay` e o par de tipos de KV por camada). Comparado ANTES do
    #: save/POST: divergir da' `state_layout_descriptor_mismatch(<campo>)` em `X-Pool-Reason` em
    #: vez de um restore que o engine recusa depois do prefill pago.
    #: `True` SO' onde as duas pontas declaram o MESMO perfil especulativo (`draft-mtp`): sem MTP
    #: o descritor nao tem `rs_*` (o `state_layout` cai em LEGACY) e a comparacao recusaria um par
    #: que hoje funciona (o caso do 27B/35B). Default `False` = comportamento anterior.
    handoff_require_descriptor: bool = False
    #: t2616/C10: a identidade do handoff (`model_path`, `ctx_slot`/`np` e o sha256 do GGUF)
    #: sai da CONFIG hoje (`units.endpoint_facts`). Duas copias do mesmo arquivo em paths
    #: diferentes — ou dois quants de forma identica — passam no gate e o restore carrega KV
    #: alheio. Valores:
    #:   `off`     — comportamento anterior (identidade so' da config);
    #:   `prefer`  — usa o que a engine PROVA em `/props` quando ela publica `model_path` e o
    #:               ctx/slot real; sem prova, cai na config;
    #:   `require` — fail-closed: sem `model_path` do engine igual ao da config e sem ctx/slot
    #:               real >= o configurado, `endpoint_facts` devolve `None` (migracao/restore
    #:               recusados com motivo, em vez de restaurar KV no modelo errado).
    handoff_engine_identity: str = "off"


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
    ctl_url: str = "http://192.0.2.1:8017"    # prefill35-ctl no LXC rtx3090-host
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
    prefills_tps: float = 1800.0         # prefill medido do 35B na 3090 (t1520: 1797-2426 t/s)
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
    """Limiares do escalonador de jobs de teste (t1761/prototipo, decisoes D1-D7).

    ``require_engine_stopped`` e o que fecha D1 sem inventar controle remoto: a placa so e
    cedida para um job de GPU quando a engine de producao esta PARADA (``engine_up`` falso).
    No control-host o pool nao consegue parar/usar a engine de outro LXC, entao com ``true`` um job de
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
    # t1767: executor co-localizado com a placa (mi50-host/rtx3090-host). Sem ele o pool no control-host nao tem
    # como rodar um job de GPU (t1762 §5.1): `allow_gpu_jobs` so pode ser true com executor.
    allow_gpu_jobs: bool = False
    executor_url: str = ""              # ex.: http://192.0.2.1:8110 (so IP interno)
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


# ---- router de unidade / parque heterogeneo (t2098, R7) ------------------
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
    host: str = ""                  # node/NUMA ou LXC da unidade (rotulo; nao decide rota)
    thermal_gate: bool = False      # gate termico obrigatorio (RX 7900 XT: 238 W / 2075 MHz)
    thermal_power_cap_w: float = 238.0
    thermal_sclk_mhz: int = 2075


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
    models: list[str] = field(default_factory=list)   # aliases publicos mapeados a este produto
    #: F-421/t2523: produtos que podem SERVIR uma chamada deste quando o produto pedido nao
    #: esta no setup ativo (ex.: alias `local/aux` do 35b caindo no 27b fora do S-MIX). So'
    #: entra na rota de admissao (`_chat_scheduled`), **antes** do 503 `setup_unavailable`:
    #: nao troca setup, nao muda produto de sessao em voo. Vazio = comportamento anterior.
    fallback_products: list[str] = field(default_factory=list)
    #: t2616/C13: ctx POR SLOT que este produto declara nos presets (ex.: `[131072]` no Inkling,
    #: `[16384, 131072]` num produto multi-placa). Com a lista preenchida, `config.validate`
    #: exige que **todo** `placement.ctx` do modo esteja nela: e' o que impede um preset de
    #: prometer ctx que a engine nao entrega quando o `ctx_min` do produto precisa ser baixo
    #: (o piso unico sozinho nao cobre produto com mais de um preset). Vazio = sem assercao.
    ctx_presets: list[int] = field(default_factory=list)
    #: t2689: produto PSEUDO — nao tem placa: `models` dele (ex.: `local/quick`) e' resolvido na
    #: admissao para o produto da plACA MAIS OCIOSA que JA ESTEJA CARREGADA no setup ativo
    #: (`GlobalScheduler.least_busy_loaded`). E' o auxiliar de aprovacao do Hermes: nunca espera
    #: troca de setup, nunca registra demanda de `on_demand` e nunca enfileira produto ausente —
    #: se nada esta' carregado, 503 na hora com `X-Pool-Reason: no_loaded_board`.
    any_loaded: bool = False
    #: t2839: DEGRAU DE CONTEXTO do MESMO alias — um pedido que **nao cabe** no preset padrao
    #: do produto e' servido pelo preset LONGO, resolvido na admissao `{above_tokens: N,
    #: product: <outro produto>}` (ex.: `inkling` -> `inkling-long` acima de 131 072 tokens).
    #: E' o que dispensa um SEGUNDO alias de contexto longo na fachada: o cliente pede o nome
    #: de sempre e o pool escolhe o perfil pelo tamanho do pedido. O produto alvo tem de
    #: declarar um preset >= `above_tokens` e ter perfil `on_demand` (e' ele quem faz a troca
    #: e quem devolve o parque pela ociosidade). Ausente = comportamento anterior (o pedido
    #: grande leva o `503 ctx_insufficient` da t2689, na hora).
    preset_overflow: dict[str, Any] | None = None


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
class ProductContractCfg:
    """Contrato de estado v4 por produto (ex.: 27b usa q8_0/q4_0; 35b usa q8_0/q8_0).

    `state_versions_aceitos` (t2415): lista de versoes nativas aceitas nesta ponta; vazia, vale
    so `state_version` (comportamento anterior). Na janela de transicao de um fork que passou a
    publicar `state_version 5`, `[4, 5]` deixa as duas engines da frota conviverem.
    """
    family: str = "mainline-v1.0.0+fork"
    kv_layout: str = "upstream-v1.0.0-rotation"
    state_version: int = 4
    state_versions_aceitos: list[int] = field(default_factory=list)
    cache_type_k: str = "q8_0"
    cache_type_v: str = "q4_0"
    allow_cold_fallback: bool = True
    handoff_max_tokens: int = 0  # teto inclusivo do prefixo salvo; 0 = sem teto adicional


@dataclass
class HandoffV4Cfg:
    """Contrato de estado v4 e gate do handoff entre unidades.

    Os nomes espelham o `state_contract` anunciado pela engine promovida em 2026-11-18
    (`family`/`kv_layout`/`state_version`, t2041) e o transporte de estado continua o do
    `handoff.py`: save na origem, restore no destino, estado de draft nao viaja.

    `state_versions_aceitos` (t2415) e a lista de versoes nativas aceitas nas pontas; vazia, vale
    so `state_version`. A versao do BLOB continua tendo de bater com a do engine (o loader do
    engine compara o cabecalho): ver `state_contract.check_version()`.
    """
    enabled: bool = False
    min_tokens: int = 8192
    family: str = "mainline-v1.0.0+fork"
    kv_layout: str = "upstream-v1.0.0-rotation"
    state_version: int = 4
    state_versions_aceitos: list[int] = field(default_factory=list)
    cache_type_k: str = "q8_0"
    cache_type_v: str = "q4_0"
    allow_same_unit: bool = False   # por padrao o handoff e **entre** unidades
    timeout_s: float = 180.0
    per_product: dict[str, ProductContractCfg] = field(default_factory=dict)


@dataclass
class VaultIndexCfg:
    """t2503/F-298: indice **duravel** do cofre, reusando a tabela `snapshot_index`.

    O indice do cofre (`SessionVault`) e' em memoria: todo restart do pool esquece as
    sessoes e o `prune_orphan_snapshots` apaga os `unit-*.bin` 60 s depois (88 snapshots
    em 7 dias, medido na t2501 §1.2). Com `enabled`, cada snapshot indexado e' gravado em
    `snapshot_index` (`kind='session'`) num sqlite proprio dentro do diretorio do cofre e o
    boot **recupera** as sessoes antes de qualquer poda.

    Flag OFF por padrao: recuperar sessoes muda o comportamento do restart (deixa de
    apagar KV bom), o que nao e' inerte; o criterio de ligar esta' no RESULT da t2503.
    Qualquer erro de leitura/escrita cai no comportamento anterior (nada de novo e'
    apagado por causa do indice).

    `dir` vazio = `<estado do processo>/vault-index` (disco, nao o tmpfs do cofre): o
    indice tem de sobreviver ao restart do processo **e** ao remount do `/kvslots`, e o
    tmpfs de 32 GiB e' o recurso escasso que a feature existe para aliviar.

    `history` (independente de `enabled`) grava o historico de despejos por motivo no
    mesmo sqlite: `vault.evictions` zera a cada restart e a t2501 §1 precisou de `grep` no
    journal para agregar 7 dias.
    """
    enabled: bool = False
    history: bool = True
    dir: str = ""                    # vazio = `<estado>/vault-index`
    max_rows: int = 20000             # teto de linhas do historico (poda as mais velhas)
    #: t2509 #4: carencia da poda de orfaos (`prune_orphan_snapshots`) quando o indice
    #: esta' ligado. `0` = automatico: **300 s** com o indice (o padrao de 60 s continua
    #: com ele desligado). Com o indice, a posse e' decidida pela lista gravada no sqlite,
    #: mas o arquivo existe no tmpfs ANTES da linha (o `_vault_index_put` acontece depois
    #: do save — ate ~20 s para 262k no 35B, mais a cadencia de 30 s da varredura): uma
    #: janela maior impede que um save em curso pareca orfao. Nome citado pelo indice
    #: nunca e' podado em nenhum dos casos.
    orphan_grace_s: float = 0.0


@dataclass
class VaultColdTierCfg:
    """t2728: **um nivel** da cascata do cofre frio (`vault.cold.tiers`).

    Decisao do dono (05/12): o SSD primario guarda ate o teto e o `tank` e' o **2o nivel** —
    sob pressao do SSD a geracao de menor score desce ao `tank` por copia crua. Cada nivel e'
    um filesystem com o seu proprio `index.sqlite3` + diretorios de geracao, entao o
    `recover`/quarentena e o `/stats` sao por nivel.

    `min_free_bytes` e' o **piso de espaco livre do filesystem** daquele nivel (item 3 do
    brief: 24 GiB no `ssd2`, que divide o pool com `/data/models`): abaixo do piso o cofre
    recusa escrever ali e cai no proximo nivel. `0` = sem piso (so' o `cap_bytes` vale).
    """
    dir: str = ""
    cap_bytes: int = 96 * 1024 ** 3
    min_free_bytes: int = 0


@dataclass
class VaultColdCfg:
    """t2503/F-298: rebaixamento do cofre para o tier frio (plugin, flag OFF).

    Em vez de `unlink()` no `_evict_snapshot`, o snapshot vira uma **geracao imutavel** em
    `<dir>/<generation>/state.bin` + `manifest.json` (mecanica do `TierStore` t1780-t1784,
    sem o contrato de engine que as engines nao anunciam). O teto/TTL do frio apagam **so**
    o expirado: apagar o frio e' perder a sessao, que e' o que o plugin existe para evitar.

    Kill switch: `enabled: false` (volta ao `unlink()` de hoje; o diretorio frio nao e'
    tocado). `cap_bytes`/`ttl_s` <= 0 desligam o teto/TTL correspondentes.

    O dono condicionou o LIGAR a' recuperacao da redundancia do `tank` (F-305: 1 disco
    FAULTED em raidz1): implementado e desligado, como pedido.
    """
    enabled: bool = False
    dir: str = "/kvslots-cold/vault"    # namespace proprio (nao colide com o do tier)
    cap_bytes: int = 96 * 1024 ** 3     # 96 GiB (pior semana medida = 49,41 GiB)
    ttl_s: float = 48 * 3600.0          # 48 h cobre 100% dos retornos observados (t2501 §1.5)
    verify_async: bool = True           # sha256 durante a copia; falha = quarentena
    #: t2720 (#2 do brief `t-pool-admissao-p3`): a partir daqui o `demote` calcula o sha256
    #: **durante** a copia (uma passada so', como o `promote` ja' fazia) e guarda no ledger.
    #: A t2716 mediu o preco da segunda leitura: demote 14,2 s -> 2,4 s (6x) com os mesmos
    #: bytes verificados. `verify_async` continua sendo o liga/desliga do digest (sem ele a
    #: promocao nao tem contra o que comparar).
    #: `verify_reread: true` devolve a **releitura independente** de antes (uma segunda
    #: passada de sha256 no arquivo frio depois do `os.replace`): e' o rollback de quem nao
    #: aceita confiar no stream, ao custo dos ~12 s medidos.
    verify_reread: bool = False
    # -- t2716 (P1 da auditoria TRT-LLM): o tier frio operacional ------------------
    #: Threads de copia (`disk_io_threads` do TRT-LLM, la' 0-256). A t2501 mediu 264 MB/s
    #: numa thread FIFO unica: 13 s para 3,4 GiB sempre no pior momento. Com 3-4 threads a
    #: fila de I/O deixa de ser o gargalo (medido na t2716: tabela 1/2/4/8).
    #: t2732 (item 5.4): o knob e' de **prioridade**, nao de banda -- a banda e' do volume. A
    #: fila e' `IO_READ(0) > IO_WRITE(1) > IO_VERIFY(2)` (promote > demote > verify) e o ganho
    #: medido na t2716 e' o promote furando a fila de demotes (p50/p95), nao MB/s agregado.
    #: Fixe 3 e meca banda com `bench_digest.py` no volume, nunca por thread.
    io_threads: int = 3
    #: `disk_write_through`: a copia fria nasce **antes** da pressao, na varredura do cofre
    #: com o tmpfs ainda folgado, e o arquivo quente **fica** (duplicata contabilizada em
    #: `protected_copy_fraction`). Quando a eviccao chega, a geracao ja' esta' `ready` e o
    #: tmpfs e' liberado sem pagar a copia. Se o frio estiver cheio, a copia e' pulada e a
    #: escrita acontece na eviccao (regra do TRT-LLM).
    write_through: bool = False
    #: Ociosidade a partir da qual a varredura copia adiantado (`write_through`). `0` desliga
    #: a copia adiantada mesmo com `write_through: true` (a copia volta a nascer da eviccao).
    write_through_idle_s: float = 900.0
    #: `disk_keep_copy_after_restore`: a promocao **nao** apaga a geracao fria (a geracao e'
    #: imutavel, entao a copia continua valida); o `unlink` do frio fica com o TTL/teto.
    #: `false` restaura o comportamento da t2503 ("o KV vive num lugar so'").
    keep_after_promote: bool = True
    #: `disk_protected_copy_fraction` (0-1, default 1.0): quanto do `cap_bytes` as copias
    #: **duplicadas** (sessao tambem quente, efeito de `write_through`/`keep_after_promote`)
    #: podem ocupar a frente das copias unicas. Sem isso o teto de 96 GiB deixa de
    #: significar "quantas sessoes cabem". Sob pressao as duplicatas saem primeiro.
    protected_copy_fraction: float = 1.0
    #: `cold_tier_offload_min_priority` do TRT-LLM (0-100, la' default 30): abaixo do
    #: limiar a sessao **nao** vai ao frio, cai no `unlink()` de hoje. E' a generalizacao do
    #: `min_park_tokens` que resolveu os one-shots do Hermes (100 chamadas/2 h de ~560
    #: tokens ocupando o disco que guarda quem volta). `0` desliga (toda sessao pode ir).
    #: A prioridade da sessao esta' em `vaultcold.session_priority` (banda x tokens salvos).
    offload_min_priority: float = 0.0
    #: Prazo de UMA promocao no pool de I/O antes de a sessao cair no prefill. `0` = sem
    #: prazo (espera a fila). O restore e' o caminho critico do cliente: um prazo estourado
    #: nunca restaura bytes parciais, so' desiste.
    promote_timeout_s: float = 300.0
    # -- t2749: o gate de FILA (substitui o G5 de mediana de `demote`) ---------------
    #: Teto de **reservas de escrita em voo** (jobs de demote enfileirados + copiando).
    #: Acima dele a eviccao nao enfileira: cai no `unlink()` de hoje — a fila nao pode crescer
    #: contra o tmpfs, e a conta de bytes fica fechada por construcao
    #: (`pending_bytes <= max_inflight * maior sessao`). `0` = sem teto (comportamento da
    #: t2741). Default 8 = as 3 threads de I/O + a espera curta que o volume mediu.
    #: E' o F1 do gate de fila (`tools/coldgate.py`): `inflight_peak <= max_inflight`.
    max_inflight: int = 8
    #: t2749: o `prefetch` dispara na **espera real** da fila, nao em todo enfileiramento
    #: (sugestao #4 da t2741: o replay simulava 5 s de espera). Flag OFF = comportamento de
    #: hoje (`enqueue`); ON = o adiantamento so' comeca depois de `prefetch_wait_s` medidos
    #: no relogio do proprio pedido — nunca uma espera prevista.
    prefetch_on_wait: bool = False
    #: Limiar (s) da espera REAL para o `prefetch` com `prefetch_on_wait: true`. A copia no
    #: SSD leva ~2 s para 3,4 GiB e no tank ~24 s (t2741 §4): abaixo disso o adiantamento nao
    #: teria tempo de terminar antes do despacho.
    prefetch_wait_s: float = 5.0
    # -- t2728: cofre frio em CASCATA (SSD -> tank) -------------------------------
    #: Os niveis, do mais quente ao mais frio. **Vazio = um nivel** (compatibilidade total:
    #: `dir`/`cap_bytes` continuam valendo como o unico nivel; a config de 1 nivel de hoje
    #: nao muda de comportamento). Com `tiers` declarado, `dir`/`cap_bytes` do bloco passam a
    #: ser **derivados do nivel 0** (e recusados se declarados em conflito).
    tiers: list[VaultColdTierCfg] = field(default_factory=list)
    #: Cascata: sob **pressao de teto** do nivel i, a geracao de menor score desce ao nivel
    #: i+1 por copia crua (sem decodificar, sem novo sha256: a geracao e' imutavel). `false`
    #: volta ao comportamento de anteontem: o nivel cheio recusa e o proximo aceita direto.
    #: O **piso** (`min_free_bytes`) nunca desce nada: ele so' recusa a escrita naquele nivel.
    descent_enabled: bool = True
    # -- t2734/P2 (auditoria TRT-LLM): codec das linhas q8_0 do store --------
    #: `none` (default) = copia crua de hoje, caminho intocado. `tq2`/`tq3`/`tq4`/`tq5` =
    #: envelope `KVQC` com TurboQuant de 2/3/4/5 bits por coordenada nas linhas q8_0 do
    #: `store data`; cabecalho, tokens, posicoes, estado recorrente (GDN), fitter e o KV do
    #: draft MTP atravessam byte a byte. NMSE medido em 24 000 vetores reais do 35B
    #: (`work/t2734/relatorio.md`): 3 bits ~0,033 (gate 0,04 **passa**), 4 bits ~0,0093
    #: (gate 0,005 **nao** passa), 5 bits ~0,0025 (passa). Recusa do codec (blob que nao e'
    #: estado v4, linha != q8_0, V transposto, geometria) cai na copia crua.
    codec: str = "none"
    #: `head_dim` do modelo: o envelope fecha vetores desse tamanho dentro de cada linha.
    #: 128 e' o do 35B (linha q8_0 de 544 B = 4 vetores); 64 tambem tem codebook congelado.
    codec_dim: int = 128
    #: Semente da rotacao de Haar (muda a matriz, nao a qualidade: deterministica).
    codec_seed: int = 0
    #: Pontas preservadas em q8_0: `first_n` posicoes do comeco (sink) e `last_n` do fim
    #: (recencia — o rabo do prompt e' onde o `draft-mtp` do 35B e' sensivel). Mesma regra
    #: `mixed_precision_first_n/last_n` do TRT-LLM (§4.4 da auditoria).
    codec_first_n: int = 256
    codec_last_n: int = 512
    #: t2735/P2b: blocos **inteiros** protegidos em q8_0, independentes da posicao. Formato
    #: `"camada:k|v"` (as duas pontas da camada com `"camada"`). O rabo do prompt ja' e'
    #: coberto por `codec_last_n`; o KV do draft MTP nao tem posicao propria no stream, entao
    #: a protecao dele e' por bloco. Default vazio (nada muda em relacao ao t2734).
    codec_verbatim_blocks: list[str] = field(default_factory=list)
    #: t2735/P2b: codec do **estado recorrente** (GDN) — 72,8 MB por copia no 35B, 4 copias
    #: no blob (payload + 3 checkpoints de contexto) = 60 % do arquivo. `none` (default) =
    #: bytes crus; `bf16` = metade dos bytes no F32 (NMSE ~2,8e-6 medido; e' arredondamento
    #: de mantissa). Exige o kernel nativo (`pool_proxy/tqkern.c`) ou numpy; sem os dois o
    #: codec **nao** e' aplicado (a cauda fica crua, nada quebra).
    #: t2759: vale tambem com `codec: none` — o envelope **cru** (codec id 0) leva so' o
    #: recorrente, com as linhas q8_0 atravessando verbatim. E' a combinacao aprovada por
    #: margem na t2753 (2,491x no 35B contra 1,664x do corte puro); rollback = `none`.
    codec_recurrent: str = "none"
    #: t2738: quantos checkpoints de contexto (`SCKP`) do apendice o frio retem. `all`
    #: (default) = comportamento de hoje; `last` = so' o de maior `pos_max`. Cada checkpoint
    #: carrega uma copia inteira do estado recorrente (72,8 MB no 35B; 36,4 MB com `bf16`),
    #: e o blob real do 35B tem 3 deles = 218,4 MB (45 %) de epochs proximos do mesmo prompt.
    #: t2741: `last` **nao exige codec**. Com `codec: none` o corte vira `trim_checkpoints`:
    #: copia de bytes do apendice (485,6 -> 340,0 MB no 35B, 1,4281x) sem recomprimir linha
    #: nenhuma, logo sem `codec_laps` e sem o erro que compoe a partir da 4a volta (t2738
    #: §3.2/§5). Com codec ligado o mesmo corte viaja dentro do envelope `KVQC`.
    #: t2759: com `codec_recurrent: bf16` (envelope cru) o corte tambem viaja no envelope —
    #: na pratica os dois passos se somam numa chave so'.
    codec_checkpoints: str = "all"


@dataclass
class VaultRetentionCfg:
    """t2716 #4: retencao **quente** kvq-ready (criterio do dono, 05/12).

    Decisao do dono: o tmpfs guarda **2-3 sessoes longas ativas ou de alta probabilidade de
    hit**; o resto vai ao frio em SSD ate o limite; acima disso, prefill frio. E' o criterio
    que a auditoria do TRT-LLM (§4.2) chama de prioridade de bloco, na forma barata: sem
    faixa de tokens, so' duas perguntas por sessao — "esta' ativa?" e "quanto o prefill
    dela custaria se voltasse?" — e um teto de N sessoes longas no tmpfs.

    `kvq-ready`: um slot de 500k em KVQS ocupa ~8,5 GiB (t2704 §4.1) contra ~1,2 GB do v4
    de hoje; com `/kvslots` de 32 GiB **uma** sessao longa quase esgota o cofre. O teto de
    N sessoes longas e' o que impede o kvq de transformar o cofre em um slot so'.

    Flag OFF por padrao: sem ela o cofre mantem o TTL/LRU de hoje (nada muda).
    """
    enabled: bool = False
    #: "Sessao longa": tokens (o que decide o tamanho do blob). Default = 128k tokens, o
    #: ponto em que o v4 do 35B passa de ~1,7 GiB (188,5 MiB + 12 980 B/token, t2311).
    long_session_tokens: int = 131072
    #: Quantas sessoes longas podem ficar no tmpfs (dono: 2-3). Acima disso o excedente e'
    #: despejado por ordem de probabilidade de hit, mesmo antes do TTL/LRU.
    max_long_sessions: int = 3
    #: Janela de "alta probabilidade de hit": a sessao voltou mais de uma vez
    #: (`min_turns`) e ficou ociosa menos que isto (default = TTL do cofre).
    hit_window_s: float = 6 * 3600.0
    #: Turnos minimos para "volta" (`dispatch_count`); 1 = bastou um turno anterior.
    min_turns: int = 2


@dataclass
class VaultPoolCfg:
    """t2724 #1: orcamento **unico** do tmpfs por classes (flag OFF).

    Substitui a soma de tetos independentes da t2503/t2720 por um pool: os pisos duros
    (folga do handoff legado + folga viva do save) sao subtraidos do `tmpfs_bytes` e o resto
    e' uma **area elastica compartilhada** entre as classes (`classes`), cada uma com piso
    garantido e teto mole. `host_cap_bytes` das sessoes virtuais deixa de ser um numero
    proprio: e' a fatia `parks` DENTRO do cofre (do mesmo jeito, `checkpoints` e' a fatia
    do checkpoint de turno). Politica em `pool_proxy/config/vaultpool.py`.

    Com `enabled: false` (default) nada muda: a conta publicada no `/stats` continua sendo a
    da t2720 e o cofre segue no TTL/LRU da t2155 (mais a retencao da t2716, se ligada).

    `classes` e' `{nome: {floor_bytes, ceiling_bytes, of}}` — chave ausente herda o default
    que **reproduz os tetos vivos** (cofre 8 GiB, low 6 GiB, folga 2 GiB, folga viva 2 GiB,
    `parks` = `host_cap` clampado no cofre). A validacao recusa teto de filho acima do pai e
    soma de tetos/pisos acima da area elastica (`config/validate.py::_vault_pool`).
    """
    enabled: bool = False
    #: Tamanho do `/kvslots` declarado **no pool** (0 = usa `vault.tmpfs_bytes`). Declarar
    #: aqui liga a validacao do pool; com os dois em 0 so' o mount real (statvfs) responde.
    tmpfs_bytes: int = 0
    #: Pisos duros. 0 = herda `vault.handoff_slack_bytes` / `vault.min_free_bytes`.
    handoff_slack_bytes: int = 0
    min_free_bytes: int = 0
    #: `{nome: {floor_bytes, ceiling_bytes, of}}`; ver o docstring.
    classes: dict[str, dict] = field(default_factory=dict)


@dataclass
class VaultValueCfg:
    """t2724 #2: retencao por **valor** (prefill-segundos evitados por byte), flag OFF.

    `score = P(volta) x (prefill_s evitado - custo de trazer de volta) / bytes` — politica em
    `pool_proxy/scheduler/vaultvalue.py`, com as priors medidas no request-log do control-host.
    `min_score` substitui o limiar fixo `cold.offload_min_priority`: abaixo dele o blob sai
    com `unlink` em vez de virar copia fria (nao paga a copia).
    """
    enabled: bool = False
    #: Piso de valor: `score` abaixo disto = `unlink` (nao vai ao frio).
    min_score: float = 0.0
    #: Quanto a meia-vida rapida acompanha o ritmo da PROPRIA sessao (x mediana dos
    #: intervalos entre turnos dela). 0 = default medido (2,0).
    rhythm_factor: float = 2.0
    #: Meia-vida da cauda lenta de P(volta), em segundos (0 = 6 h medida).
    half_slow_s: float = 21600.0
    #: MB/s do promote (custo de trazer a copia fria de volta). 0 = `virtual_slots.restore_mbps`
    #: ou o medido do par AMD (950 MB/s). t2728: com o cofre em cascata e a medicao por nivel
    #: ligada, o valor MEDIDO daquele nivel (SSD x tank) tem precedencia sobre este.
    restore_mbps: float = 0.0
    #: t2728 (sugestao #1 da t2724): MB/s da **escrita** da copia fria. `0` (default) = custo
    #: de escrita fora do score (comportamento da t2724). Com um numero, uma sessao cujo
    #: prefill evitado nao paga a copia (`benefit_s <= bytes/write_mbps`) sai com `unlink`
    #: em vez de ocupar o frio. Medido na t2728: SSD ~300 MB/s (t2725), tank ~? (dados
    #: incompressiveis, `ai_docs/reports/t2728/`).
    write_mbps: float = 0.0
    #: tok/s de prefill por produto (`{produto: tok/s}`); 0/vazio = default medido (t2637).
    prefill_tps: dict[str, float] = field(default_factory=dict)


@dataclass
class VaultCfg:
    """Cofre de snapshots v4 do scheduler: TTL, LRU e teto em bytes (t2155).

    Os snapshots v4 ficam no tmpfs compartilhado (`settings.handoff_target_dir`, 32 GB no
    host, dividido com o handoff legado). Sem politica, cada sessao guardava o seu arquivo
    (~1,2 GB) para sempre e o tmpfs enchia. `max_bytes`/`ttl_s` <= 0 desligam a politica
    correspondente (kill switch); o despejo so cai sobre snapshot de sessao ociosa.

    t2503: o orcamento do tmpfs passa a morar **num lugar so'** (`budget_report()`):
    `max_bytes` (cofre) + `settings.low_session_max_bytes` (sessoes da faixa low) +
    `handoff_slack_bytes` (folga do handoff legado) <= `tmpfs_bytes`. O valor de
    `tmpfs_bytes` e' declarado na config (`0` = nao declarado: o App confere contra o mount
    real na subida e so' avisa). Nenhum valor vivo muda.
    """
    max_bytes: int = 20 * 1024 ** 3   # 20 GiB
    ttl_s: float = 6 * 3600.0         # 6 h desde o ultimo acesso
    sweep_s: float = 30.0             # intervalo da varredura no ciclo do scheduler
    # t2503/F-298: orcamento explicito do tmpfs (sugestao #7 da t2501). `tmpfs_bytes` = 0
    # desliga a validacao de config (o App ainda confere contra `statvfs` e avisa).
    tmpfs_bytes: int = 0
    handoff_slack_bytes: int = 2 * 1024 ** 3   # folga do handoff legado (t2154)
    #: t2503 passo 0 (b): folga **viva** exigida no tmpfs antes de qualquer save/park do
    #: cofre. Sem ela o save nao chama a engine: despeja LRU e, se ainda faltar, recusa
    #: (`no_space`). Em 30/11 18:21 o `/kvslots` chegou a 32/32 GiB e o save caiu em ENOSPC
    #: (27B e 35B) com 503 para o cliente. `0` desliga a guarda (comportamento anterior).
    #: O default espelha `settings.low_session_min_free_bytes` (a mesma folga do handoff).
    min_free_bytes: int = 2 * 1024 ** 3
    #: t2921/F-523: descarte AUTOMATICO do snapshot cujo `state_layout` nao casa com o que a
    #: engine do backend anuncia (`_facts_for`) — a troca de build/fork que muda o formato de
    #: estado deixa blobs que nunca voltam ocupando o tmpfs de 32 GiB (blob 130k do Qwen4 =
    #: 2 GB). OFF por padrao: a expiracao automatica apaga arquivo sem ninguem pedir, entao
    #: ela e' o passo 2 do procedimento de promocao, nao o default. Desligada, o pool ainda
    #: CONTA e LOGA o obsoleto (`pool_scheduler_vault_stale_snapshots`, `vault.purge.auto`) e
    #: o descarte fica com `POST /pool/vault/purge`.
    expire_on_contract_change: bool = False
    index: VaultIndexCfg = field(default_factory=VaultIndexCfg)
    cold: VaultColdCfg = field(default_factory=VaultColdCfg)
    #: t2716 #4: criterio de retencao quente (ativo ou alta chance de hit, N longas).
    retention: VaultRetentionCfg = field(default_factory=VaultRetentionCfg)
    #: t2724 #1: orcamento unico do tmpfs por classes (flag OFF = conta da t2720).
    pool: VaultPoolCfg = field(default_factory=VaultPoolCfg)
    #: t2724 #2: retencao por valor (`score` por prefill-segundos por byte); flag OFF = LRU.
    value: VaultValueCfg = field(default_factory=VaultValueCfg)

    def budget_report(self, low_session_max_bytes: int, floor_bytes: int = 0,
                      floor_source: str = "", host_cap_bytes: int = 0,
                      checkpoint_limits: dict | None = None,
                      pool: dict | None = None) -> dict:
        """Retrato do orcamento do tmpfs (t2503/F-298; sugestao #7 da t2501).

        Uma conta, um lugar: `cofre + low_session + folga do handoff + folga viva` contra o
        tamanho do `/kvslots`. `fits` e' `None` quando o tamanho do mount nao foi declarado
        — nesse caso o `App` confere contra o `statvfs` real na subida.

        t2511 #4 (sugestao #4 da t2509): a **folga viva** do tmpfs (`min_free_bytes`
        resolvido por `kv/snapshot.py::min_free_bytes`, o mesmo numero que o save exige)
        entra na conta. Antes ela ficava de fora: com 28 GiB de tetos + 2 GiB de folga em
        32 GiB o relatorio dizia "cabe" e o primeiro save que precisasse dos 2 GiB de folga
        recusava (`no_space`) com o `/stats` afirmando o contrario. A validacao de config
        (`config/validate.py::_vault_budget`) continua sobre os **tetos declarados**: a
        folga e' resolvida em tempo de execucao (settings > vault > low_session) e um erro
        de config ali impediria o boot por um numero que ainda pode mudar.
        do `min`, o motivo declarado no `test_t1754`.

        t2720 (#2 do brief `t-pool-admissao-p3`, sugestao 6 da t2716): o
        `checkpoint_limits` do scheduler (`{produto: {max_bytes, min_interval_s}}`, o teto do
        save completo por turno da t2616/C8) passa a sair **neste** relatorio, com
        `checkpoint_bytes` (a soma dos tetos declarados) e `checkpoint_ok` (todo teto por
        produto cabe no cofre inteiro — um teto por produto acima de `vault.max_bytes`
        promete um blob que o cofre nunca guardaria, a mesma doenca do `host_cap_ok` do
        #2). Os checkpoints **nao somam** ao `budget_bytes`: o blob do turno mora DENTRO de
        `vault.max_bytes`, entao soma-lo contaria o mesmo espaco duas vezes.
        """
        low = max(0, int(low_session_max_bytes or 0))
        folga = max(0, int(floor_bytes or 0))
        total = (max(0, int(self.max_bytes)) + low + max(0, int(self.handoff_slack_bytes))
                 + folga)
        tmpfs = int(self.tmpfs_bytes or 0)
        # t2716 #2: orcamento **unico**. As sessoes virtuais (G4b) e os snapshots do cofre
        # moram no MESMO namespace de tmpfs, entao `virtual_slots.host_cap_bytes` nao pode
        # passar de `vault.max_bytes` — acima disso o teto das sessoes virtuais prometia
        # espaco que o cofre nunca teve, e o `/stats` dizia "cabe" para uma conta que o
        # proprio cofre recusaria. O numero efetivo vai no relatorio (`min`) e a violacao
        # tem chave propria (`host_cap_ok`), porque `fits` continua sendo a conta do tmpfs.
        max_bytes = max(0, int(self.max_bytes))
        host_declared = max(0, int(host_cap_bytes or 0))
        host_efetivo = min(host_declared, max_bytes) if host_declared > 0 else max_bytes
        ckpt, ckpt_bytes, ckpt_ok = _checkpoint_view(checkpoint_limits, max_bytes)
        return {
            "declared": tmpfs > 0,
            "tmpfs_bytes": tmpfs,
            "vault_max_bytes": max_bytes,
            "low_session_max_bytes": low,
            "handoff_slack_bytes": int(self.handoff_slack_bytes),
            # t2716 #2: as sessoes virtuais cabem **dentro** do cofre (nao somam a ele).
            "virtual_host_cap_bytes": int(host_efetivo),
            "virtual_host_cap_declared": int(host_declared),
            "host_cap_ok": bool(host_declared <= max_bytes),
            # t2511 #4: a folga viva exigida pelo save (`min_free_bytes` resolvido) e a
            # chave que a decidiu, as mesmas do `/stats.scheduler.vault.floor`.
            "min_free_bytes": folga,
            "min_free_source": str(floor_source or ""),
            # t2720: o teto do checkpoint por turno (t2616/C8) na mesma leitura. `ok` =
            # nenhum produto promete mais que o cofre inteiro (None = nada declarado).
            "checkpoint_limits": ckpt,
            "checkpoint_bytes": int(ckpt_bytes),
            "checkpoint_ok": ckpt_ok,
            "budget_bytes": total,
            "fits": None if tmpfs <= 0 else bool(total <= tmpfs),
            # t2724 #1: orcamento UNICO por classes (`pool_proxy/config/vaultpool.py`).
            # `None` com a flag desligada (a conta acima continua sendo a unica publicada);
            # com ela ligada o bloco traz pisos, tetos moles, a area elastica e as violacoes
            # (`check.ok`), e e' ele que responde "quem pode usar o espaco que sobrou".
            "pool": pool,
        }


def _checkpoint_view(limits: dict | None, vault_max_bytes: int) -> tuple[dict, int, bool | None]:
    """t2720: `checkpoint_limits` no orcamento, sem contar o mesmo espaco duas vezes.

    Devolve `(limits saneados, soma dos tetos, ok)`. `ok` e' `None` quando nenhum limite foi
    declarado (nada a conferir), `True` quando cada teto por produto cabe no cofre inteiro e
    `False` quando algum promete um blob maior que o proprio `vault.max_bytes` — nesse caso o
    gate do `checkpoint` (t2616/C8) deixaria passar um save que o cofre nao guarda.
    Valores invalidos nao derrubam a leitura: sao descartados (a validacao de config ja'
    reprova a forma em `config/validate.py`).
    """
    out: dict[str, dict] = {}
    for produto, entry in dict(limits or {}).items():
        if not isinstance(entry, dict):
            continue
        try:
            teto = max(0, int(entry.get("max_bytes", 0) or 0))
            intervalo = max(0.0, float(entry.get("min_interval_s", 0) or 0.0))
        except (TypeError, ValueError):
            continue
        out[str(produto)] = {"max_bytes": teto, "min_interval_s": intervalo}
    if not out:
        return {}, 0, None
    total = sum(entry["max_bytes"] for entry in out.values())
    ok = all(entry["max_bytes"] <= int(vault_max_bytes) for entry in out.values())
    return out, total, bool(ok)


@dataclass
class VirtSlotsCfg:
    """G4b/t2299: N sessoes acima de `np` (sessoes virtuais), DESLIGADO por padrao.

    Unidade de residencia = sessao inteira em VRAM (slot fisico) ou no cofre (snapshot v4
    `unit-*.bin` em `/kvslots/handoff`). `np` e `ctx` nao mudam: a capacidade que cresce e a
    de **sessao**, nao a de contexto por slot (trava do parque). Despejo por CLOCK sobre
    residentes ociosos; admissao restaura o snapshot quando existe. Sem espaco no cofre ou
    sem vitima ociosa a admissao recusa com motivo (`host_cap`/`no_victim`), nunca descarta
    a sessao em silencio. Politica em `pool_proxy/virtual_slots.py`.

    `host_cap_bytes=0` herda o orcamento do cofre (fatia `parks` com pool ativo).
    Com tier frio ativo, o teto herdado e' alvo quente: o excedente pode demover e
    a admissao continua sujeita ao espaco fisico de staging. Um teto explicito continua duro.
    `restore_mbps`/`save_mbps` sao estimativas de latencia; `profile` vazio usa essas taxas.
    Os defaults (950 MB/s restore, 1 030 MB/s save) sao do 35B no par AMD (J1/t2311).

    `backends`/`products` (t2314) restringem a politica a um escopo: o canario do G4b liga
    a flag **so** para o produto `35b` no `amd-block-35b`. Lista vazia = todos.
    """
    enabled: bool = False
    host_cap_bytes: int = 0            # 0 = teto do cofre (vault.max_bytes)
    #: t2503 passo 0 (a): sessao menor que isto **nao** e' estacionada no cofre — o slot e'
    #: liberado sem save. O Hermes faz ~100 chamadas one-shot/2 h (prompt ~560 tokens) e cada
    #: uma virava uma sessao que estacionava ~200 MB (o overhead fixo de 188,5 MiB do 35B
    #: medido na t2311): 61 arquivos = 13,6 GiB de tmpfs em 30/11. `0` desliga a regra
    #: (comportamento anterior) e tokens desconhecidos (0) tambem nao sao descartados.
    min_park_tokens: int = 4096
    #: Teto por sessao despejada (0 = sem teto). Default = pior caso medido do 35B: o slot
    #: cheio (262 144 tokens) tem 3 433 MiB de snapshot (`188,5 MiB + 12 980 B/token`) e
    #: volta em ~3,8 s (~950 MB/s); 3,5 GiB = 3 758 096 384 B cobrem o teto com folga.
    max_park_bytes: int = 3_758_096_384
    restore_mbps: float = 950.0        # medido no par AMD (J1/t2311); 0 = perfil abaixo
    save_mbps: float = 1_030.0         # medido no par AMD (J1/t2311)
    profile: str = ""                  # "amd_pair" | "3090" | "mi50" | "cross" (vazio = amd_pair)
    kv_bytes_per_token: int = 0        # 0 = forma do produto (35B/27B)
    backends: list[str] = field(default_factory=list)   # vazio = todas as placas
    products: list[str] = field(default_factory=list)   # vazio = todos os produtos
    refuse_on_save_failure: bool = True  # save do despejo falhou => recusa, nao perde KV
    #: t2616/C7: forma do snapshot v4 **por produto** — `{produto: {base_bytes, bytes_per_token}}`
    #: (aceita tambem `draft_bytes`, somado ao termo fixo). Sem isto o modelo de `kv_bytes` so'
    #: conhece 35B (`188,5 MiB + 12 980 B/token`) e 27B (`34 816 B/token`), entao um produto com
    #: outra forma (Inkling: `17 KiB/token` de KV nao-SWA + ~265 MiB fixos + ~16,6 MiB do draft)
    #: era estimado pelo modelo ERRADO: a admissao liberava espaco que o arquivo real nao cabia
    #: (ENOSPC do `/kvslots`) e o `max_park_bytes` recusava o park de um slot cheio
    #: (`too_large`), degradando a sessao para prefill frio em silencio. Produto ausente aqui
    #: cai nos modelos medidos de 35B/27B (`kv_bytes_per_token` para os demais).
    kv_bytes_products: dict[str, dict] = field(default_factory=dict)
    #: t2616/C7: teto do park **por produto** (`{produto: bytes}`). `max_park_bytes` continua
    #: sendo o teto global (default = pior caso medido do 35B, 3,5 GiB); um produto cujo slot
    #: cheio nao cabe nesse teto declara o proprio (Inkling 131k = 4,63 GiB no limite superior).
    max_park_bytes_products: dict[str, int] = field(default_factory=dict)

    # t2446/F-148: prazo de **uma** leitura de `/slots` na reconciliacao
    # (`reconcile_virtual_sessions` -> `slot_view`). Placa/engine ausente que aceita a
    # conexao TCP e nunca responde nao pode segurar o boot do pool: estourar aqui vale o
    # mesmo que "nao sei" (`None`), a placa fica **pendente** e o laco de saude repete.
    # 0 desliga o prazo (comportamento anterior a t2446).
    reconcile_timeout_s: float = 5.0
    # t2446/F-148: prazo **total** da reconciliacao no boot (`App._start`). Sem ele, um
    # parque com N placas mudas somaria `reconcile_timeout_s` por placa e ainda atrasaria a
    # subida. Estourar encerra a reconciliacao com as placas nao lidas PENDENTES (nunca
    # "ok"). 0 desliga o prazo total.
    boot_timeout_s: float = 20.0
    # t2460/F-151: reconcilia as placas **em paralelo** (uma leitura de `/slots` por placa,
    # `asyncio.gather`). Com o laco sequencial o tempo era N x `reconcile_timeout_s` e podia
    # estourar `boot_timeout_s` marcando pendente placa nem tentada; em paralelo e' ~1 x.
    # `false` volta ao laco sequencial (rollback de deploy).
    reconcile_parallel: bool = True
    #: F-687/t2835: **teto em segundos** da espera por vitima ocupada (`victim_busy`).
    #: A recusa transitoria (a vitima estava num turno em voo) deixa de virar 503 imediato:
    #: o pedido volta para a fila global e e' reescalonado ate' este teto (ou ate' o prazo
    #: da fila, o que vier antes). `0` desliga e volta ao 503 imediato de antes; `host_cap`
    #: continua imediato de qualquer jeito (e' teto de bytes, nao muda em segundos).
    victim_wait_s: float = 30.0
    #: F-687/t2835: intervalo minimo entre duas tentativas de despacho de um pedido em
    #: espera por vitima. Sem ele o laco da fila (10 ms) tentaria despejar a vitima ~100x/s.
    victim_wait_retry_s: float = 2.0


#: t2413/F-086: histerese **default e segura** do coletor da ponte (lado do pool).
#:
#: * `DEFAULT_BRIDGE_ABSENT_AFTER = 2` — duas amostras sem prova seguidas para marcar a
#:   placa `absent`; 1 restaura o comportamento fail-closed de uma amostra (t2151).
#: * `DEFAULT_BRIDGE_ABSENT_HOLD_S = 45.0` — teto de tempo da ultima amostra boa. O laco de
#:   saude do pool roda a cada 10 s (`settings.health_interval_s`), entao 45 s cobrem 4
#:   amostras ruins (streak fecha na 2a) e nao escondem uma ponte morta por mais de ~1 min.
DEFAULT_BRIDGE_ABSENT_AFTER = 2
DEFAULT_BRIDGE_ABSENT_HOLD_S = 45.0


@dataclass
class HealthBridgeCfg:
    """Uma ponte HTTP read-only de saude (R1c/t2156): rx-host :8010 e rtx3090-host :8011.

    Mesmo contrato do coletor da t2151, mas **por ponte**: cada maquina publica so as
    engines dela, com o UUID da placa dela. `engines` mapeia backend do pool -> unit.

    `absent_after`/`absent_hold_s` (t2413/F-086) sao a histerese do **coletor** do lado do
    pool: uma ponte caida (restart/deploy/reboot do CT) nao derruba a placa na primeira
    amostra sem prova. Ver `HttpHealthCollector` (`pool_proxy/scheduler.py`).
    """
    url: str = ""
    engines: dict[str, str] = field(default_factory=dict)
    timeout_s: float = 2.0
    max_age_s: float = 10.0
    expected_uuid: str = ""
    min_vram_gib: float = 0.5
    #: Amostras **sem prova** seguidas para marcar a placa `absent` (>=1; 1 = sem histerese).
    absent_after: int = DEFAULT_BRIDGE_ABSENT_AFTER
    #: Teto de tempo (s) que a ultima amostra boa pode ser mantida viva enquanto o streak
    #: de falhas nao fecha. Curto de proposito: histerese e' ponte, nao mascara.
    absent_hold_s: float = DEFAULT_BRIDGE_ABSENT_HOLD_S


@dataclass
class SchedulerCfg:
    """Escalonador global por sessao, estado das placas e migracao any-to-any (R0)."""
    enabled: bool = False
    #: t2941: DONO da troca automatica de setup. `mode` (default) = `units.on_demand` +
    #: `units.load_switch`, como desde a t2198/t2578. `traffic` = `units.traffic` escolhe o
    #: perfil pela mistura de demanda (ver `docs/politica-trafego.md`); os outros dois ficam
    #: inertes e a validacao recusa os tres ligados ao mesmo tempo (dois donos da mesma troca).
    policy: str = "mode"
    #: F-870: planner por placas modulares (`pool_proxy/modular.py`). `off` (default) = nao
    #: instanciado; `shadow` = decide e loga divergencia; `active` = executa so' alvos que sao
    #: uma combinacao nomeada (setup de `units.modes`). Bloco de dados: `units.modular`.
    modular: str = "off"
    #: F-936: enable guarded slot actuation and exact boot adoption. Off by default.
    modular_slots: bool = False
    max_queue_depth: int = 128
    interactive_timeout_s: float = 120.0
    batch_timeout_s: float = 1800.0
    batch_max_wait_boost_s: float = 30.0
    max_consecutive_interactive: int = 4
    migration_saturation_wait_s: float = 5.0
    qwen4_pressure_balance: bool = False
    # F-943: use observed output size for pressure only, never for context admission.
    qwen4_observed_decode: bool = False
    # F-943: opt-in bounded queue budget for Qwen4 AGENTIC_BATCH (0 = legacy).
    qwen4_agentic_queue_s: float = 0.0
    qwen4_spillover_wait_s: float = 5.0
    qwen4_affinity_idle_s: float = 120.0
    qwen4_affinity_hysteresis_s: float = 0.5
    allow_cold_fallback: bool = True
    checkpoint_on_turn: bool = True
    #: t2616/C8: teto/intervalo do checkpoint pos-turno **por produto** —
    #: `{produto: {max_bytes, min_interval_s}}`. `checkpoint_on_turn: true` grava um save
    #: COMPLETO por turno (`scheduler/vault.py::complete_turn`); num slot de 131k do Inkling o
    #: blob e' 2,4–4,6 GiB, e o tmpfs do `/kvslots` tem 32 GiB compartilhados — um punhado de
    #: turnos enche o cofre (o ENOSPC de 30/11). Com o teto, o checkpoint e' PULADO com log e
    #: contador (`scheduler_vault_saves{result="refused",reason="precheck"}`): o KV segue em
    #: VRAM e o proximo despejo/troca de setup salva de novo, como antes do turno.
    #: `min_interval_s` limita a frequencia do save completo (0 = todo turno).
    checkpoint_limits: dict[str, dict] = field(default_factory=dict)
    require_engine_on_gpu: bool = True
    health_fail_closed: bool = False
    rx_thermal_gate: bool = True
    rx_thermal_power_cap_w: float = 238.0
    rx_thermal_sclk_mhz: int = 2075
    # t2160: niveis de `pp_dpm_sclk` que contam como regime nominal. O indice do topo varia
    # com driver/kernel (t2143: nivel 1 neste host), entao aceitar so "2" reprovava a placa
    # em todo pico de clock e o scheduler a via ABSENT (migracao `board_down` espuria). "S"
    # (repouso) continua aceito por codigo e um nivel fora da lista ainda vale pelo MHz.
    rx_thermal_sclk_levels: list[str] = field(default_factory=lambda: ["2"])
    rx_thermal_units: list[str] = field(default_factory=lambda: ["u-rx"])
    rx_sysfs_root: str = ""
    rx_expected_uuid: str = ""
    gpu_log_paths: dict[str, str] = field(default_factory=dict)
    gpu_vram_min_gib: float = 0.5
    # R1a: ponte HTTP read-only no rx-host (sysfs da RX + estado das engines). Quando
    # preenchida, o pool-proxy le a saude/termica dela em vez do sysfs local (que o
    # control-host nao monta). `health_bridge_engines` mapeia backend do pool -> unit do rx-host.
    health_bridge_url: str = ""
    health_bridge_engines: dict[str, str] = field(default_factory=dict)
    health_bridge_timeout_s: float = 2.0
    health_bridge_max_age_s: float = 10.0
    health_bridge_expected_uuid: str = ""
    # t2413/F-086: histerese do coletor da ponte tambem na forma ANTIGA (uma ponte).
    # Os mesmos knobs por ponte em `HealthBridgeCfg.absent_after`/`absent_hold_s`.
    health_bridge_absent_after: int = DEFAULT_BRIDGE_ABSENT_AFTER
    health_bridge_absent_hold_s: float = DEFAULT_BRIDGE_ABSENT_HOLD_S
    # t2156/R1c: forma MULTIPLA da ponte (uma por maquina de GPU). A forma antiga
    # (`health_bridge_*` acima) continua valendo para uma unica ponte; quando as duas
    # aparecem, `health_bridges` manda e a antiga e ignorada (validado em `validate.py`).
    health_bridges: list[HealthBridgeCfg] = field(default_factory=list)
    # gpu-run: unidade -> nome da placa em settings.testjobs.boards (executor HTTP).
    gpu_queue_sources: dict[str, str] = field(default_factory=dict)
    gpu_window_restore_s: float = 30.0
    gpu_window_unknown_retry_s: int = 60
    # t2275: coalescencia minima entre duas leituras NAO forçadas das filas nativas
    # (o worker do scheduler roda a cada 250 ms e cada request tambem observa). As
    # portas que podem subir/descer engine (`switch_setup`, `/pool/gpu-window`)
    # leem SEMPRE com force, entao o piso de frescor continua sendo o do ACK.
    gpu_window_poll_s: float = 0.5
    # t2318 (adendo do dono): o failover passa a ser SOB DEMANDA. Ticket na RX nao sobe
    # mais o 35B na 3090 por si so; quem dispara o deslocamento e' uma REQUISICAO do 35B
    # que chega durante a janela. O primeiro pedido espera a troca (em fila) em vez de
    # levar 503 enquanto houver plano — `gpu_window_demand_hold_s` e' o teto dessa espera.
    gpu_window_demand_hold_s: float = 90.0  # F-056: troca medida 22,8 s + admissão
    # A volta ao 27B na 3090 tambem e' sob demanda: exige `idle_s` sem pedido do 35B E um
    # pedido do 27B. Enquanto ninguem pedir o 27B, o 35B pode ficar na placa.
    gpu_window_idle_return_s: float = 300.0
    # produto -> {priority, min_ctx, min_np, enabled, allow_displace}
    gpu_window_products: dict[str, dict] = field(default_factory=dict)
    request_id_ttl_s: float = 300.0
    request_id_max_entries: int = 4096
    # t2155/R1d: cofre de snapshots v4 (TTL 6 h, teto 20 GiB, LRU por ultimo acesso).
    vault: VaultCfg = field(default_factory=VaultCfg)
    # G4b/t2299: sessoes virtuais acima de `np` (flag OFF por padrao; ver VirtSlotsCfg).
    virtual_slots: VirtSlotsCfg = field(default_factory=VirtSlotsCfg)


@dataclass
class ActuatorEngineCfg:
    """Uma engine que o pool sabe subir/descer (t2160): backend -> (host ssh, unit).

    O pool roda no control-host e cada engine e uma unit systemd num LXC de GPU (rtx3090-host/rx-host).
    O seam de execucao e o `engine-ctl` instalado em cada LXC com forced-command de
    SSH (`ssh engine-<ct> unit <start|stop|is-active> <unit>`), o mesmo transporte
    que `scripts/lib/coord-exec.sh` usa. `host`/`unit` sao validados por regex em
    `validate.py` (nunca entram num shell: o comando e argv, sem `shell=True`).
    """
    host: str = ""
    unit: str = ""


@dataclass
class ActuatorCfg:
    """Atuador de engines da troca de setup (t2160). Desligado por padrao.

    Sem ele o `PoolParkOps` so faz *fence* de admissao, como antes da t2160: a troca de
    setup e provada mas quem move os processos e o operador. Com `enabled: true` o
    scheduler para/sobe a engine do backend no ponto certo do `switch_setup`
    (drain -> migra -> **para a antiga** -> **sobe a nova** -> readmite).
    """
    enabled: bool = False
    start_timeout_s: float = 300.0    # espera o /health da engine nova
    stop_timeout_s: float = 150.0     # espera a unit sair (SIGTERM gracioso)
    action_timeout_s: float = 90.0    # teto de cada `engine-ctl unit <action>`
    # argv com `{host}`, `{action}` (start|stop) e `{unit}`; nunca passa por shell.
    command: list[str] = field(default_factory=lambda: [
        "ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5",
        "{host}", "unit", "{action}", "{unit}",
    ])
    engines: dict[str, ActuatorEngineCfg] = field(default_factory=dict)


#: F-239/t2514: sentinela de "histerese automatica" dos campos `back_demand_persist_s`,
#: `back_min_idle_s` e `min_switch_interval_s` de um perfil `units.on_demand`. `-1` (o
#: default) resolve pela regra do `hold` em `OnDemandSetupCfg.__post_init__`; um valor
#: ESCRITO na config (inclusive `0`, que desliga) sempre vence.
AUTO = -1.0

#: Campos que aceitam `AUTO` (nome unico da regra; `tests/test_config_doc.py` e a guarda da
#: t2318 leem o schema por AST, entao a lista precisa existir no fonte).
AUTO_CAMPOS = ("back_demand_persist_s", "back_min_idle_s", "min_switch_interval_s")


def _auto_histerese(campo: str, prof: "OnDemandSetupCfg") -> float:
    """Valor de `AUTO` para `campo` no perfil `prof` (F-239/t2514).

    `hold: true` -> 0 (nada muda; e' o comportamento da t2317). `hold: false` -> histerese
    proporcional ao que o perfil ja' promete ao cliente: persistencia de duas moratorias,
    uso ocioso de uma e piso igual ao `Retry-After`.
    """
    if not bool(prof.hold):
        if campo == "back_demand_persist_s":
            return 2.0 * max(0.0, float(prof.min_dwell_s))
        if campo == "back_min_idle_s":
            return max(0.0, float(prof.min_dwell_s))
        if campo == "min_switch_interval_s":
            return float(max(0, int(prof.retry_after_s)))
    return 0.0


@dataclass
class OnDemandSetupCfg:
    """Um PERFIL da troca automatica de setup por demanda (t2198/P1; lista na t2317).

    Opt-in: sem `enabled` nada muda (o pool recusa na hora produto fora do setup ativo,
    como desde a t2160). Ligado, o pedido que chega pelo produto `product` (ex.:
    `flashnext`) **nao** leva 503: ele entra na fila global, o scheduler troca o setup
    (`setup`), atende e, depois de `idle_s` sem uso, volta para `back_setup` — de onde as
    sessoes do 35B voltam do cofre v4 montadas no `restore` da propria troca.

    A troca e a mesma do `POST /pool/setup` (`GlobalScheduler.switch_setup`: drena -> migra
    -> para a engine antiga -> sobe a nova -> readmite), com `pin=False` para nao fixar o
    setup (a volta por ociosidade continua valendo).

    t2317: dois comportamentos de borda, escolhidos por perfil.
      * `hold: true` (default, o do `flashnext`): o pedido que precisa da troca **espera**
        na fila global por ate `wait_s` e e atendido no fim da troca.
      * `hold: false` (o do `inkling`): o pedido **nao** e seguro na fila. Ele leva
        `503 + Retry-After: retry_after_s` na hora, a demanda fica registrada por
        `demand_ttl_s` e a troca corre em segundo plano; o cliente repete e encontra o
        setup pronto. E o certo para um produto sob demanda que desloca producao: um
        cliente HTTP nao fica 5-10 min com a conexao aberta esperando o parque trocar, e
        o `Retry-After` diz exatamente quanto falta.
    """
    enabled: bool = False
    product: str = ""            # produto cuja demanda dispara a troca (ex.: flashnext)
    setup: str = ""              # setup de destino (ex.: S-FN)
    back_setup: str = ""         # setup de volta (vazio = `units.default_mode`)
    # Prazo do pedido que espera a troca na fila global. Tem de cobrir a troca medida
    # (~300 s quando a 3090 esta ocupada, t2191 §4) e ficar abaixo do timeout do cliente
    # (LiteLLM `request_timeout: 1200`).
    wait_s: float = 900.0
    dwell_s: float = 0.0         # a demanda espera isto antes de pedir a troca (0 = ja)
    # Teto da espera pelo setup atual ficar sem trabalho nos produtos que ele perde
    # (ex.: turno de 35B em voo): passado isto, troca de qualquer forma.
    defer_max_s: float = 120.0
    min_dwell_s: float = 60.0    # tempo minimo no setup de destino antes de voltar
    idle_s: float = 600.0        # ociosidade no setup de destino antes de voltar
    # t2317: `hold=false` responde 503 + Retry-After e troca em segundo plano; a demanda
    # sobrevive `demand_ttl_s` (tempo maximo para a troca terminar e o cliente voltar).
    hold: bool = True
    retry_after_s: int = 30
    demand_ttl_s: float = 600.0
    # ---- t2487: histerese da VOLTA (anti-flap) --------------------------------
    # O incidente de 29/11 (4 trocas medidas em 9 min, 74-118 s cada) tem uma causa unica:
    # um pedido do produto do setup de VOLTA que entra na fila durante o setup novo (o 35B
    # que o `hold` segura por `wait_s`) derrubava o setup assim que `min_dwell_s` passava —
    # `idle_s` nunca chegava a valer. Os tres campos abaixo sao o custo da troca cobrado
    # de quem pede a volta; zero em todos eles = comportamento antigo (t2198/t2317).
    #: A volta por demanda do setup de volta (`on-demand-back`) so' acontece quando essa
    #: demanda JA' esta' na fila ha' pelo menos isto (persistencia real, nao um turno
    #: isolado). E' a idade do pedido mais antigo do produto de volta, nao "desde que o
    #: ciclo olhou". `0` = volta no primeiro ciclo apos `min_dwell_s` (comportamento antigo).
    #: F-239/t2514: o default e' **auto** (`-1`) — em perfil `hold: false` vale
    #: `2 * min_dwell_s`; em `hold: true` vale 0 (o comportamento da t2317, inalterado).
    back_demand_persist_s: float = AUTO
    #: A volta (por demanda OU por ociosidade) tambem espera o produto EXCLUSIVO do setup
    #: atual ficar isto sem uso: nao se derruba uma sessao viva do dono por um turno de
    #: outro produto. `0` = nao olha o uso. F-239/t2514: default **auto** (`-1`) — em
    #: `hold: false` vale `min_dwell_s`; em `hold: true` vale 0.
    back_min_idle_s: float = AUTO
    #: Piso de tempo entre DUAS trocas automaticas deste perfil, contado do FIM da
    #: anterior; vale nas duas direcoes. 0 = desligado. Ver `flap_*` para o cooldown.
    #: F-239/t2514: default **auto** (`-1`) — em `hold: false` vale `retry_after_s` (quem
    #: ja' aceita 503 + Retry-After nunca deve pagar duas trocas dentro do prazo que ele
    #: mesmo promete); em `hold: true` vale 0.
    min_switch_interval_s: float = AUTO
    #: Detector de flapping: mais de `flap_max_switches` trocas em `flap_window_s` sao
    #: flapping (a definicao operacional da metrica, 2 em 15 min). Ao disparar, a ENTRADA
    #: no setup sob demanda fica bloqueada `flap_cooldown_s`: quem manda no parque e' a
    #: producao (`back_setup`) e o cliente do produto sob demanda leva o 503 + Retry-After
    #: que o perfil ja' declara. 0 = sem cooldown.
    flap_window_s: float = 900.0
    flap_max_switches: int = 2
    flap_cooldown_s: float = 0.0
    #: t2839: setups ALEM do par (`back_setup`/`setup`) de onde este perfil pode ser
    #: acordado. Serve a cadeia de presets do MESMO produto: com o parque no `S-INK-35`
    #: (preset padrao do Inkling) um pedido grande precisa montar o `S-INK-LONG` direto —
    #: sem isto o `_decide` so age a partir do `back_setup` (S-MIX) e o pedido leva 503.
    #: Vazio = comportamento anterior (so' o par).
    extra_setups: list[str] = field(default_factory=list)
    #: t2839: a VOLTA devolve o parque ao setup de onde este perfil foi montado, quando ele
    #: for um dos `extra_setups` (ex.: de `S-INK-35` para `S-INK-LONG` e de volta ao
    #: `S-INK-35`, nao ao `S-MIX`): sem isso, cada turno pequeno depois de um longo pagaria
    #: DUAS trocas. `False` = sempre o `back_setup` (comportamento anterior).
    #: (t2840: quando a montagem foi no `fallback_setup`, a volta por `back_prev` continua
    #: sendo o `back_setup` — o fallback e' alternativa de entrada, nao degrau de preset.)
    back_prev: bool = False
    #: t2840 (F-522): setup ALTERNATIVO de ENTRADA, usado quando o `setup` principal nao pode
    #: subir AGORA — a placa dele esta' cercada por uma janela `gpu-run` (o
    #: `switch_setup(blocked_starts)` recusa o start e o pedido levava 503, medido em 07/12) —
    #: e o perfil continua dono da volta (`back_setup`). Diferente de `setup` (que decide o
    #: par de setups do perfil): o fallback e' um destino a mais, com o mesmo produto e o
    #: mesmo `back_setup`; a volta por `idle_s`/`on-demand-back` vale igual nos dois.
    #:
    #: Medido (t2840 §3): o `S-INK-35` (Inkling na 3090) e' o setup de menor latencia por
    #: turno, mas depende da 3090; o `S-INK-MI50-AUX` (Inkling na MI50 + 27B na 3090) serve
    #: o mesmo produto quando a 3090 esta' cercada, ao custo de ctx/slot menor (32 768) e
    #: decode ~2,5x menor. Vazio = comportamento anterior (uma opcao, so' o `setup`).
    #:
    #: Compoe com a cadeia de presets da t2839: `fallback_setup` = "a placa do `setup` esta'
    #: cercada, sirva o MESMO produto na outra placa"; `extra_setups`/`back_prev` = "o MESMO
    #: produto tem outro degrau de contexto e a volta devolve o degrau de origem". Um pedido
    #: grande com a 3090 cercada usa o fallback (entrada) e, quando a 3090 voltar, a escada de
    #: presets segue valendo dentro do produto.
    fallback_setup: str = ""
    # ---- fila-pool-switch (09/12): alavancas do tempo de troca, todas opt-in ----------
    #: Piso so' da ENTRADA no setup sob demanda, contado do fim da troca anterior. `-1` =
    #: usa `min_switch_interval_s` (comportamento anterior). Medido 09/12 19:20-19:24: a
    #: volta `on-demand-back` (35B) terminou e o pedido de Qwen4 esperou 280 s pelo piso de
    #: 300 s; a VOLTA continua com o piso cheio (protege a producao), a ENTRADA nao.
    entry_min_switch_interval_s: float = -1.0
    #: `Retry-After` ESTIMADO (piso/cooldown que falta + mediana das trocas de entrada
    #: medidas neste processo, ou `switch_estimate_s` sem medida), limitado a
    #: [`retry_after_min_s`, `retry_after_s`] — o cooldown de flapping continua vencendo.
    #: `False` = o numero fixo `retry_after_s` (comportamento anterior).
    retry_after_estimate: bool = False
    retry_after_min_s: float = 15.0
    switch_estimate_s: float = 90.0
    #: Aquece o GGUF dos placements do setup de entrada (page cache do CT) assim que ha'
    #: demanda BLOQUEADA (piso, `defer_max_s`, flapping): a troca que vier depois paga o
    #: prefetch quente (~4-5 s) e nao o frio (~16 s medidos no S-Q4). `False` = so' o
    #: prefetch da propria troca (t2841).
    prefetch_on_hold: bool = False

    def __post_init__(self) -> None:
        """F-239/t2514: `hold: false` nasce com histerese; `0` explicito continua desligando.

        Um perfil `hold: false` e' o que **nao segura** o cliente na fila: ele responde
        `503 + Retry-After` e deixa a troca correr em segundo plano. Nesse desenho, voltar
        em `min_dwell_s` por *qualquer* pedido do produto de volta e' o incidente de 29/11
        (4 trocas em 9 min, t2487): o custo da troca nao cabe no prazo que o proprio perfil
        promete ao cliente. Por isso os tres campos acima nascem em `AUTO` (`-1`):

        * `back_demand_persist_s = 2 * min_dwell_s`
        * `back_min_idle_s = min_dwell_s`
        * `min_switch_interval_s = retry_after_s`

        Perfil `AUTO` em `hold: true` resolve para `0` (nada muda em quem ja' existia), e
        valor **escrito** (inclusive `0`) sempre vence a regra: a config viva do `flashnext`
        nao muda de comportamento e quem quer o modo antigo escreve `0`.
        """
        for campo in AUTO_CAMPOS:
            if getattr(self, campo) != AUTO:
                continue
            setattr(self, campo, _auto_histerese(campo, self))



@dataclass
class OnDemandCfg:
    """Bloco `units.on_demand` (t2198/P1; lista de perfis na t2317).

    O `enabled` daqui e o interruptor MESTRE do bloco. A forma antiga (escalar, um unico
    perfil escrito direto no bloco) continua valendo e vira um perfil unico — a config
    viva de 26/11 (so `flashnext`) nao muda. A forma nova e `profiles: [...]`, uma lista
    com um perfil por produto sob demanda (`flashnext`/`S-FN` e `inkling`/`S-INK` no
    parque de 26/11); o `enabled` de cada perfil e' o MESTRE AND o pedido do perfil.
    """
    enabled: bool = False
    profiles: list[OnDemandSetupCfg] = field(default_factory=list)

    # ---- leitura compativel com o bloco escalar (t2198) -----------------------
    # Quem lia `units.on_demand.product`/`.setup`/`.wait_s` (testes, `/stats` e configs de
    # um perfil so') continua lendo o MESMO valor quando ha um perfil; com dois ou mais a
    # leitura escalar nao tem sentido, entao devolve o neutro ("" / defaults). A leitura
    # boa e' sempre `profiles`.
    def _only(self) -> OnDemandSetupCfg | None:
        return self.profiles[0] if len(self.profiles) == 1 else None

    @property
    def product(self) -> str:
        prof = self._only()
        return prof.product if prof else ""

    @property
    def setup(self) -> str:
        prof = self._only()
        return prof.setup if prof else ""

    @property
    def back_setup(self) -> str:
        prof = self._only()
        return prof.back_setup if prof else ""

    @property
    def wait_s(self) -> float:
        prof = self._only()
        return prof.wait_s if prof else 900.0

    @property
    def dwell_s(self) -> float:
        prof = self._only()
        return prof.dwell_s if prof else 0.0

    @property
    def defer_max_s(self) -> float:
        prof = self._only()
        return prof.defer_max_s if prof else 120.0

    @property
    def min_dwell_s(self) -> float:
        prof = self._only()
        return prof.min_dwell_s if prof else 60.0

    @property
    def idle_s(self) -> float:
        prof = self._only()
        return prof.idle_s if prof else 600.0

    @property
    def hold(self) -> bool:
        prof = self._only()
        return prof.hold if prof else True


@dataclass
class LoadSwitchCfg:
    """Bloco `units.load_switch` — troca de setup dirigida por CARGA (F-416/t2578).

    O `units.on_demand` troca o setup quando chega um pedido de um produto que o setup
    ativo **nao tem** (flashnext/inkling). Este bloco resolve o caso oposto: o produto ja'
    esta' servido e o que falta e' **capacidade** — a fila do 27B cresce, os slots ficam
    todos ocupados e o KV dos vizinhos passa a ser despejado, enquanto o outro produto do
    parque (o 35B) esta' ocioso. Nesse estado o parque alterna `back_setup` (S-MIX) por
    `setup` (S-AG: o 27B ganha a RX solo e o 35B sai de cena) e volta quando o 27B acalma
    ou quando o produto que o setup de sobrecarga perdeu volta a ter demanda.

    Desenho (o que a F-416 pediu, item por item):
      * **sinal**: fila/despejos por JANELA (`window_s`), nao um instante — `busy_ratio`
        (fracao de amostras com todos os slots do produto ocupados), `queue_depth`,
        `queue_wait_s` (idade do pedido mais antigo) e `evictions` (despejos LRU do KV do
        produto). Qualquer um dos tres gatilhos conta (`overload_*`).
      * **histerese**: a condicao tem de valer por `confirm_s` seguidos, com pelo menos
        `min_samples` amostras na janela; a volta exige `min_dwell_s` no setup novo,
        `return_calm_s` de condicao FALSA e `return_queue_idle_s` de fila vazia.
      * **cooldown**: `cooldown_s` entre duas trocas automaticas deste bloco, contado do
        fim da anterior (nas duas direcoes) — o custo da troca (dreno + save + stop +
        load + restore) e' o que ele cobra de quem pede.
      * **o outro lado tem de estar ocioso**: nenhum produto que o setup de destino perde
        pode ter turno em voo, pedido na fila ou uso recente (`lost_idle_s`). E' a regra
        do dono: nao derrubar o 35B por um turno isolado.
      * **piso do 35B**: `floor_ctx`/`floor_np` recusam setup cujo placement do produto
        perdido fique abaixo do piso autorizado (decisao de 01/12: np 2 / ctx 380k valem
        SO no modo de sobrecarga; no S-MIX o 35B volta cheio). `0` = sem piso (default:
        ainda nao medido pelo F-417).
      * **janelas e dreno**: recusa com janela `gpu-run` ativa sobre placa do setup de
        destino, com `pin` manual (`POST /pool/setup`) e com troca em curso; a troca em si
        e' a do `GlobalScheduler.switch_setup` (dreno -> save -> stop -> start -> restore).
      * **shadow por padrao**: `mode: shadow` decide, registra no journal e nas metricas e
        **nao** troca nada; `mode: active` executa. E' o caminho de deploy seguro.
    """
    enabled: bool = False
    #: `shadow` (default) = so' decide e registra; `active` = executa a troca.
    mode: str = "shadow"
    #: Produto sobrecarregado (ex.: `27b`).
    product: str = ""
    #: Setup de sobrecarga (ex.: `S-AG`: o 27B ganha a segunda placa).
    setup: str = ""
    #: Setup de volta (vazio = `units.default_mode`).
    back_setup: str = ""
    # ---- a janela de medicao ---------------------------------------------
    #: Tamanho da janela deslizante do sinal (fila/despejos).
    window_s: float = 300.0
    #: Intervalo minimo entre duas amostras (o ciclo do scheduler e' 0,25 s).
    sample_s: float = 5.0
    #: Amostras minimas na janela para a condicao poder valer (janela recem-aberta nao decide).
    min_samples: int = 12
    #: Ocupacao MEDIA dos slots do produto na janela (1,0 = todos os slots ocupados em
    #: todas as amostras). E' o sinal de saturacao: com np 2, 0,85 = quase sempre cheio.
    busy_ratio: float = 0.85
    #: Idade minima (s) do pedido mais antigo do produto na fila para contar como sobrecarga.
    queue_wait_s: float = 15.0
    #: Profundidade minima da fila do produto para contar como sobrecarga (`queue_wait_s` E isto).
    queue_depth: int = 1
    #: Despejos de KV do produto DENTRO da janela que ja' contam como sobrecarga. Conta os
    #: dois caminhos: o despejo unificado e o REUSO DE SLOT (t2823/F-516), que e' o que a viva
    #: faz. Com o reuso contado, 1 despejo em 300 s da' ~11 decisoes/semana (mais que o
    #: criterio 3 do runbook); 5 = 3,2/semana na janela de 03-07/12.
    evictions: int = 1
    # ---- histerese e cooldown --------------------------------------------
    #: A condicao de sobrecarga tem de valer por isto, sem interrupcao, antes de trocar.
    confirm_s: float = 120.0
    #: Ociosidade exigida dos produtos que o setup de destino PERDE (35B): sem turno em voo,
    #: sem pedido na fila e sem uso ha' `lost_idle_s`.
    lost_idle_s: float = 120.0
    #: Piso entre duas trocas automaticas deste bloco (fim de uma ate' o inicio da outra).
    cooldown_s: float = 900.0
    #: Tempo minimo no setup de sobrecarga antes de qualquer volta.
    min_dwell_s: float = 300.0
    #: Condicao de sobrecarga FALSA por isto (continuamente) conta como "acalmou".
    return_calm_s: float = 300.0
    #: Fila do produto vazia por isto antes de voltar.
    return_queue_idle_s: float = 30.0
    #: Demanda do produto perdido (503 `setup_unavailable` repetido) por isto pede a volta.
    return_demand_s: float = 30.0
    #: Recusas minimas do produto perdido DENTRO da janela para a volta por demanda (o
    #: cliente recebe `Retry-After: 30`, entao repetir e' o comportamento esperado).
    return_demand_hits: int = 2
    #: Teto de permanencia no modo de sobrecarga: passado isto, volta mesmo com o 27B cheio
    #: (o 35B nao pode ficar fora do parque indefinidamente). 0 = sem teto.
    max_hold_s: float = 1800.0
    # ---- piso do produto perdido -----------------------------------------
    #: ctx POR SLOT minimo do produto perdido no setup de destino e no de volta (0 = sem piso).
    floor_ctx: int = 0
    #: np minimo do backend do produto perdido (0 = sem piso).
    floor_np: int = 0


@dataclass
class TrafficProfileCfg:
    """Um PERFIL da politica por TRAFEGO (t2941): um setup e os produtos que ele "serve".

    `products` e' a INTENCAO declarada, nao uma consequencia do YAML do setup: o perfil de
    `S-MIX` declara `[27b, 35b]` (compartilhado) e o de `S-Q4` declara `[qwen4]` (solo). A
    validacao cobra que o setup realmente tenha placement para cada produto declarado —
    perfil que promete um produto que o setup nao tem e' erro de config, nao descoberta em
    producao.

    Solo x compartilhado e' DERIVADO (|products| == 1), nao um campo: e' a mesma pergunta
    que a matriz do `docs/politica-trafego.md` faz, e um campo a mais so' criaria estado
    contraditorio (`kind: solo` com dois produtos).
    """
    #: Setup do parque que este perfil monta (tem de existir em `units.modes`).
    setup: str = ""
    #: Produtos que o perfil se propoe a servir (todos precisam de placement no setup).
    products: list[str] = field(default_factory=list)
    #: Desempate entre perfis que servem a MESMA mistura (maior vence; 0 = ordem declarada).
    priority: int = 0


@dataclass
class TrafficCfg:
    """Bloco `units.traffic` — perfil de setup escolhido pelo TRAFEGO (t2941).

    Decisao do dono (09/12): **nao existe modelo nem setup "padrao"**. O parque serve o
    produto que tem trafego com o maximo de capacidade possivel (`solo-maximo`) e, quando o
    trafego e' de mais de um produto, um preset compartilhado que mantem os dois vivos. O
    desenho completo (sinal, matriz, histerese, sessoes vivas) esta em
    `docs/politica-trafego.md`; aqui ficam so' os numeros e a lista de perfis.

    A flag que liga a politica e' `units.scheduler.policy: traffic`. Com `policy: mode`
    (default) este bloco e' inerte e `units.on_demand`/`units.load_switch` continuam donos
    das trocas automaticas.

    `mode: shadow` (default) mede, decide e registra (`/stats.scheduler.traffic`,
    `pool_traffic_*`) sem tocar no parque, e **convive** com `on_demand`/`load_switch`
    ligados: eles continuam donos da troca e a sombra publica o que FARIA, incluindo se
    concordou com a troca que o dono fez de fato (t2942); `mode: active` executa a troca pelo
    `GlobalScheduler.switch_setup` (dreno -> save -> stop -> start -> restore) e e' **dono
    unico** — a validacao recusa os outros dois ligados ao mesmo tempo.
    """
    #: `shadow` (default) = decide e registra; `active` = executa a troca.
    mode: str = "shadow"
    #: Perfis declarados (setup + produtos que ele serve). Sem perfil para a mistura ativa
    #: a politica NAO troca: publica `blocked_by` e espera (nunca inventa um alvo).
    profiles: list[TrafficProfileCfg] = field(default_factory=list)
    #: Setup de REPOUSO (trafego zero). Vazio = "sem trafego, fica onde esta" — o unico
    #: papel que sobra para o que hoje se chama `units.default_mode` (ver o desenho, §7).
    rest_setup: str = ""
    # ---- janela de demanda -----------------------------------------------
    #: Tamanho da janela deslizante do sinal (requisicoes/tokens/sessoes por produto).
    window_s: float = 300.0
    #: Intervalo minimo entre duas amostras (o ciclo do scheduler e' 0,25 s).
    sample_s: float = 5.0
    #: Amostras minimas na janela para ela poder decidir (janela recem-aberta nao decide).
    min_samples: int = 12
    #: Fracao do trafego acima da qual UM produto DOMINA a janela: o resto e' ruido e o
    #: parque vai para o perfil solo-maximo dele. Com 0,9 um pedido isolado de outro produto
    #: em ~10 nao muda o perfil; com 0,75 muda (a matriz passa a pedir um compartilhado).
    share_min: float = 0.9
    #: Fracao MINIMA para um produto contar como ATIVO. 0,1 = 1 pedido em 10 ja' e' trafego
    #: de verdade (o que separa "so' Qwen4" de "Qwen4 com um cliente de 27B pegando carona").
    active_min_share: float = 0.1
    #: Requisicoes minimas do produto na janela para ele contar como ativo (0 pedido, 0
    #: demanda: um produto que ninguem chamou nao "vence" por divisao de zero).
    solo_min_requests: int = 1
    #: Recusas (`503 setup_unavailable`) do produto na janela que ja' contam como demanda,
    #: mesmo sem pedido admitido (o cliente que repete esta' pedindo o produto).
    unserved_min: int = 1
    # ---- histerese e custo -------------------------------------------------
    #: A mistura alvo tem de se manter a MESMA por isto antes de pedir a troca.
    settle_s: float = 120.0
    #: Trafego zero por isto devolve o parque ao `rest_setup` (vazio = nunca volta).
    idle_s: float = 900.0
    #: Piso entre duas trocas automaticas desta politica, contado do FIM da anterior, nas
    #: DUAS direcoes. Default = 3x o pior ciclo medido sem gate termico (92,5 s, t2932 §7).
    cooldown_s: float = 900.0
    #: Tempo minimo no setup atual antes de qualquer troca (cobre o prefill de 250k na
    #: ponta curta, t2934 §1).
    min_dwell_s: float = 300.0
    #: Teto de permanencia: passado isto no setup atual, a troca deixa de exigir
    #: `settle_s` completo (ainda passa por cooldown/min_dwell/flap).
    max_hold_s: float = 1800.0
    #: Sessao viva de produto que o alvo NAO serve bloqueia a troca se foi usada ha' menos
    #: que isto (prioridade da sessao viva sobre a politica).
    live_grace_s: float = 600.0
    #: Anti-flap: acima de `flap_max_swaps` trocas em `flap_window_s` a politica declara
    #: flapping e so' aceita `rest_setup` por `flap_cooldown_s`.
    flap_max_swaps: int = 4
    flap_window_s: float = 3600.0
    flap_cooldown_s: float = 1800.0
    # ---- fila-pool-switch C2: custo de troca MEDIDO por par de setups ----------------
    #: Duracao medida da troca `A>B` em segundos (mediana do A1 de 09/12). Vazio = sem
    #: custo (comportamento anterior: so' o `cooldown_s` fixo).
    switch_cost_s: dict[str, float] = field(default_factory=dict)
    #: Com custo conhecido do par `atual>alvo`, o cooldown efetivo e'
    #: `max(cooldown_min_s, cooldown_cost_mult * custo)`, limitado por `cooldown_s`.
    #: 0 = desligado (cooldown fixo `cooldown_s`).
    cooldown_cost_mult: float = 0.0
    cooldown_min_s: float = 120.0
    # ---- fila-pool-switch C3: ativacao controlada ---------------------------------
    #: Em `mode: active`, deixa o `units.on_demand` declarado e DORMENTE como rede: depois
    #: de `fallback_misses` erros SEGUIDOS (produto com demanda recusada esperando mais que
    #: `miss_wait_s` sem o parque servir) a politica volta a ser sombra e o `on_demand`
    #: reassume. `fallback_recover_s` > 0 religa o modo ativo depois desse tempo (0 = so'
    #: com restart). `False` = dono unico (validacao recusa `on_demand` ligado junto).
    fallback_on_demand: bool = False
    fallback_misses: int = 3
    miss_wait_s: float = 180.0
    fallback_recover_s: float = 0.0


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
    scheduler: SchedulerCfg = field(default_factory=SchedulerCfg)
    # t2160: atuador de engines para a troca de setup (desligado = so fence, como antes).
    actuator: ActuatorCfg = field(default_factory=ActuatorCfg)
    # t2198/P1 + t2317: troca automatica de setup por demanda (S-MIX <-> S-FN, S-MIX <->
    # S-INK). Opt-in; `on_demand.profiles` e a lista de perfis (um por produto).
    on_demand: OnDemandCfg = field(default_factory=OnDemandCfg)
    # F-416/t2578: troca de setup dirigida por CARGA (S-MIX <-> S-AG sob sobrecarga do
    # 27B com o 35B ocioso). Opt-in; `mode: shadow` (default) so' decide e registra.
    load_switch: LoadSwitchCfg = field(default_factory=LoadSwitchCfg)
    # t2941: troca de setup dirigida pelo TRAFEGO (perfil solo-maximo x compartilhado).
    # Inerte enquanto `scheduler.policy` nao for `traffic`. Em `mode: active` e' dono unico
    # da troca automatica (a validacao recusa `on_demand`/`load_switch` ligados junto); em
    # `mode: shadow` roda ao lado deles, que continuam donos (t2942).
    traffic: TrafficCfg = field(default_factory=TrafficCfg)
    # F-870: bloco CRU `units.modular` (slots/presets/exclusions/weights); traduzido e
    # validado por `pool_proxy.modular.build_cfg`. Vazio = tudo derivado de `modes`.
    modular: dict = field(default_factory=dict)
    mode_min_s: float = 120.0        # tempo minimo no modo do parque antes de outro bloco
    mode_dwell_s: float = 10.0       # demanda esperando pelo bloco alvo ha quanto tempo
    mode_switch_timeout_s: float = 180.0  # espera maxima de um pedido por produto indisponivel
    drain_timeout_s: float = 180.0   # espera pelos pedidos em voo antes de tomar o bloco
    mode_fail_backoff_s: float = 120.0
    eval_interval_s: float = 5.0


@dataclass
class SttOnDemandCfg:
    """Sidecar STT na GPU do companheiro, sob demanda (t2437/t2441).

    `wait_s` (t2441) e' o orcamento de espera pela placa **antes** de cair para o
    `ggml-small` da CPU. O fallback custa ~5x de WER e 20-40x de latencia (t2432), e as
    duas recusas transitorias do pool sao curtas: uma janela `gpu-run` fina e' de
    segundos a minutos (t2437: 4 s a 4 m 43 s) e `busy` e' um turno do 27B em voo.
    Esperar `wait_s` e' melhor que responder errado, desde que caiba no timeout do
    cliente (LiteLLM `stt/whisper-turbo` = 380 s). 0 desliga a espera (comportamento
    anterior a t2441). Nunca se aplica a recusa operacional (`setup`, `disabled`,
    `stop_failed`, `backoff`): ali a GPU nao volta sozinha.

    t2471/D-01 (F-184): o orcamento passou a ser **por motivo** — `wait_window_s` e
    `wait_busy_s` (`None` = `wait_s`) — e o default de `wait_s` caiu de 10 s para 3 s: com o
    hedge o prazo e' so' espera (o CPU entrega no instante do prazo), enquanto `busy` (um
    turno do 27B) ainda vale os 10 s e `window` (duracao arbitraria) nao.
    """
    enabled: bool = False
    url: str = ""
    unit: str = "u-3090"
    companion: str = "rtx3090-27b"
    host: str = ""
    service: str = "whisper-turbo"
    setups: list[str] = field(default_factory=lambda: ["S-MIX"])
    idle_s: float = 120
    ready_s: float = 4
    inference_s: float = 35
    # t2471/D-01 (F-184): 10 -> 3 s. Com o hedge em producao (t2447) o prazo deixou de ser
    # "prazo + CPU" e virou so' prazo: o CPU fica pronto em 5,5-6,5 s e e' entregue no
    # instante do prazo. `busy` e' um turno do 27B (segundos, vale esperar) e `window` e'
    # duracao arbitraria (nao vale), por isso o orcamento tem dois motivos
    # (`wait_window_s`/`wait_busy_s`, `None` = este valor). 0 desliga a espera de TODOS os
    # motivos (comportamento da t2437).
    wait_s: float = 3.0
    # t2471/D-01: orcamento por motivo. `None` = usa `wait_s`; 0 = nao espera por AQUELE
    # motivo (fallback imediato, como na t2437).
    wait_window_s: float | None = None
    wait_busy_s: float | None = None
    # t2447: hedge — dispara a CPU (`ggml-small`) JA' na recusa transitoria (`window`/`busy`)
    # e espera a GPU em paralelo ate' `wait_s`. Se a placa liberar dentro do prazo a resposta
    # e' a DA GPU (o CPU erra ~5x mais, t2432), mesmo que o CPU ja' tenha terminado; se nao
    # liberar, o CPU e' entregue assim que ele termina. `false` volta ao comportamento da
    # t2441 (esperar e so' depois ir para a CPU).
    hedge: bool = True
    # t2447: teto opcional da ETA declarada pela fila (`GpuWindows.remaining_s`) para o hedge
    # valer. 0 = sem limite. Serve para nao pagar o caso "GPU libera perto do fim": com o CPU
    # ja' pronto e a janela declarando fechar longe, a resposta sai pelo CPU na hora.
    hedge_gpu_eta_s: float = 0.0
    # t2471/D-02 (F-184): TTL do sidecar quente por POLITICA. `idle` = t2441 (derruba
    # depois de `idle_s` sem pedido). `window` = mantem quente ate' a janela `gpu-run`
    # pedir a unidade (e' a janela que precisa da VRAM, nao a ociosidade), com `idle_max_s`
    # como teto absoluto de seguranca. Em ambos os casos o `fence` (troca de setup, stop)
    # continua derrubando o sidecar na hora.
    idle_policy: str = "idle"
    idle_max_s: float = 1800.0
    # t2474: nome da perna na cadeia (`X-Pool-STT-Backend` e `/stats.stt.chain`). Vazio =
    # o nome do servico. A perna primaria precisa continuar respondendo `whisper-turbo`
    # enquanto houver cliente lendo o header.
    name: str = ""
    # t2474: PORTAO DA PLACA da perna (default desligado = comportamento da t2437..t2471).
    # A MI50 do mi50-host divide os 16 GiB com o 35B do rx-host: a perna so' sobe se a ponte
    # read-only publicar `vram_free_mib >= min_free_mib` e `junction_c < max_junction_c`
    # (e o vigia de juncao sem alerta). Leitura ausente/ilegivel = `gate_unknown`
    # (fail-closed): a cadeia responde pela proxima perna / CPU.
    probe_url: str = ""
    min_free_mib: int = 0
    #: t2474: piso de VRAM livre EM VOO (com o sidecar quente). E' outro numero: o piso de
    #: subida vale ANTES de carregar o modelo (~2 GiB de delta, t2467/t2474); em voo o que
    #: precisa sobrar e' a reserva do VIZINHO (o 35B). 0 = sem piso em voo.
    min_free_inflight_mib: int = 0
    max_junction_c: float = 0.0
    #: t2480/F-219: ALERTA de VRAM do COMPANHEIRO com este sidecar quente (MiB; 0 = off).
    #: E' o mesmo numero da unit do sidecar (`WHISPER_MIN_FREE_MIB=4096` no rtx3090-host): com o
    #: sidecar quente ja' consumindo ~2 GiB, abaixo disso o proximo `start` falharia e o 27B
    #: pode estar a caminho do OOM. So' observa (`pool_stt_leg_warm_vram_low` + warning): nao
    #: derruba nada — quem derruba o sidecar em voo e' o `min_free_inflight_mib`.
    warm_min_free_mib: int = 0
    #: t2474: adota um sidecar de TERCEIRO que ja' responde `/health` (staging/medicao ou
    #: unit gerida fora do pool): nao sobe/derruba, so' usa (com o veto de juncao e o piso
    #: em voo). `false` (default) = o pool e' o dono do sidecar e reconcilia parando antes.
    adopt_warm: bool = False


@dataclass
class SttCfg:
    cpu_url: str = ""
    cpu_timeout_s: float = 260
    ffmpeg_path: str = ""  # optional WAV normalization for compressed uploads
    upload_timeout_s: float = 30
    max_file_bytes: int = 25 * 1024**2
    max_requests: int = 4
    on_demand: SttOnDemandCfg = field(default_factory=SttOnDemandCfg)
    # t2474: cadeia de pernas de GPU tentadas DEPOIS de `on_demand`, na ordem declarada
    # (ex.: `whisper-turbo-mi50` na MI50 do mi50-host). A proxima perna so' e' tentada quando
    # a anterior recusa/esta' indisponivel; o CPU (`cpu_url`) e' o piso e o hedge (t2447)
    # dispara a perna da CPU quando TODAS as pernas de GPU recusam.
    backup: list[SttOnDemandCfg] = field(default_factory=list)
    # t2474: regra do dono (29/11) — nunca 3090 e MI50 com o whisper ligado ao mesmo
    # tempo. `true` (default) faz a perna que vai subir derrubar as outras (`stop`) e
    # recusar (`exclusive`) se alguma estiver com pedido em voo. `false` so' para medicao
    # de duas pernas simultaneas.
    one_engine: bool = True


@dataclass
class EmbedOnDemandCfg:
    """Embedder (BGE-M3) sob demanda numa placa — t2654.

    Mesma ideia do sidecar de STT (t2437/t2441/t2471): o pool e' o DONO da unit, sobe no
    primeiro pedido de `/v1/embeddings` e derruba por ociosidade; a placa e' emprestada do
    companheiro (o 27B da 3090), entao a recusa e a volta obedecem as mesmas travas
    (`window`/`busy`/`setup`). O que muda de produto para produto:

    * **fila curta** — `wait_s` e' o orcamento de espera enquanto a unit CARREGA (~10-20 s
      do GGUF no llama.cpp, muito mais que os 4 s do whisper) e `wait_busy_s` cobre o
      turno do 27B em voo. A espera e' curta de proposito: o cliente de embedding
      (OpenViking) tem timeout proprio e o indice nao pode ficar bloqueado;
    * **janela `gpu-run`** — `wait_window_s: 0` (default) responde `503 + Retry-After` na
      hora: a janela e' de duracao arbitraria e um embedder de 0,9 GiB nao justifica
      segurar o cliente. `> 0` espera ate' esse tanto (a ESTIMATIVA do ticket encurta a
      soneca, nunca alonga);
    * **descarga por ociosidade** — `idle_s` (politica `idle`) ou a janela "gpu-run" pedindo a
      unidade (politica `window`, com `idle_max_s` de teto);
    * **placa ou CPU** — `device: gpu` (default) empresta a placa do companheiro e obedece
      janela/`busy`/VRAM; `device: cpu` (t2831) nao toca placa: nenhuma dessas travas se
      aplica e o teto de tokens do chunk passa a ser so' o `-ub` da unit.

    `dimension` NAO vive aqui: e' do produto (`embed.dimension`) e vale para o embedder, a
    placa ou a unit — a dimensao do indice do OpenViking e' create-only.
    """
    enabled: bool = False
    #: Nome do produto/backend no header `X-Pool-Embed-Backend` e no `/stats`.
    name: str = "bge-m3"
    url: str = ""
    host: str = ""
    unit: str = "u-3090"
    service: str = "bge-m3-embed-nvidia"
    #: `gpu` empresta a placa do companheiro (`window`/`busy`/VRAM valem); `cpu` (t2831) nao toca placa nenhuma.
    device: str = "gpu"
    #: Backend do pool que divide a placa: com ele em voo o pedido espera/recusa (vazio em `cpu`).
    companion: str = "rtx3090-27b"
    #: Setups em que a unit pode rodar (`[]` = sem gate de setup).
    setups: list[str] = field(default_factory=lambda: ["S-MIX"])
    #: TTL do embedder quente sem pedido (politica `idle`).
    idle_s: float = 300
    #: Prazo para a unit responder `/health` depois do `start` (carga do GGUF na 3090).
    ready_s: float = 20
    #: Teto de UM POST `/v1/embeddings` no backend (lote grande de texto).
    inference_s: float = 15
    #: Fila curta: orcamento de espera pela CARGA da unit (0 = nao espera).
    wait_s: float = 20
    #: Orcamento por MOTIVO (`None` = herda `wait_s`; 0 = nao espera por aquele motivo).
    wait_busy_s: float | None = None
    wait_window_s: float | None = 0.0
    #: Profundidade da fila de quem chega enquanto a unit carrega (429 acima disso).
    max_queue: int = 8
    #: `Retry-After` do 503 de recusa (segundos; a ETA da janela pode aumentar).
    retry_after_s: int = 10
    #: Politica do embedder quente: `idle` (t2441) ou `window` (t2471/D-02).
    idle_policy: str = "idle"
    #: Teto absoluto da politica `window` (s).
    idle_max_s: float = 1800.0
    #: Adota um embedder de TERCEIRO que ja' responde `/health` (nao sobe/derruba).
    adopt_warm: bool = False
    #: Portao da placa (ponte read-only): VRAM livre antes de carregar e em voo, juncao.
    probe_url: str = ""
    min_free_mib: int = 0
    min_free_inflight_mib: int = 0
    max_junction_c: float = 0.0
    #: ALERTA de VRAM do companheiro com o embedder quente (MiB; 0 = off).
    warm_min_free_mib: int = 0
    #: Teto de tokens POR ITEM que a unit aceita (o `-ub` dela; 0 = nao declara; t2831).
    max_input_tokens: int = 0
    #: Perna ALTERNATIVA (t2831): embedder `device: cpu` que atende quando a primaria recusa ou passa do teto.
    fallback: EmbedOnDemandCfg | None = None


@dataclass
class EmbedCfg:
    """Produto de embedding do pool (`POST /v1/embeddings`) — t2654.

    `models` sao os nomes que ESTE produto atende (o do LiteLLM `bge-m3` e o nome puro que
    o `ov.conf` usa); fora deles a rota cai no repasse `nontext` de sempre. `dimension`
    (1024 no BGE-M3) e' conferida na resposta: a dimensao do indice do OpenViking e'
    create-only, entao um embedder trocado tem de falhar ALTO aqui, nunca gravar vetor de
    outra dimensao.
    """
    models: list[str] = field(default_factory=lambda: ["bge-m3"])
    dimension: int = 1024
    #: Prazo do cliente (o alias `bge-m3` do LiteLLM usa o MESMO numero): tem de cobrir
    #: `on_demand.wait_s` + `on_demand.inference_s` — a validacao reprova se nao couber.
    timeout_s: float = 60
    max_requests: int = 4
    on_demand: EmbedOnDemandCfg = field(default_factory=EmbedOnDemandCfg)


# ---------------------------------------------------------------- midia (F-106)
#: Unidade especial de midia: backend que nao toma placa (Piper, whisper.cpp CPU).
CPU = "cpu"


@dataclass
class MediaBackendCfg:
    """Um executor de midia: uma unit systemd (opcao A da §3.2.3) + URL HTTP."""
    name: str = ""
    kind: str = "tts"
    #: Alvo ssh do `engine-ctl` (mesmo transporte do atuador de engines). Vazio = sem unit.
    host: str = ""
    #: Unit systemd do backend (`estudio-voz-kokoro`, `comfyui-3090`). Vazio + `always_on`.
    unit: str = ""
    #: Base HTTP do executor (o `estudio-voz :8095` ou a instancia ComfyUI).
    url: str = ""
    #: Caminho do health do BACKEND (nao do servico): 200 = carregado e pronto.
    health_path: str = "/health"
    #: Caminho de servico (sobrescreve o da rota do produto; ex.: `/v1/audio/speech`).
    path: str = ""
    #: Placa (`units.*` do pool, ex.: `u-3090`) ou `cpu`.
    card: str = CPU
    #: VRAM de pico declarada (MiB). Vale para o lease da placa.
    vram_mib: int = 0
    #: Servico sempre no ar (sem start/stop; ex.: Piper do estudio).
    always_on: bool = False
    #: Teto do start (unit start -> health 200).
    ready_s: float = 120.0
    #: Entrega `words[]`/timestamps por palavra (so STT; contrato da rota).
    words: bool = False
    #: Campo `model` reescrito no corpo repassado (vazio = mantem o alias).
    model: str = ""
    #: F-870: presets de engine com que este backend CO-RESIDE na placa (`coexist`).
    coexist: list[str] = field(default_factory=list)


@dataclass
class MediaAliasCfg:
    """Contrato de um alias: a cadeia e' explicita; o degrau nunca desce sem declarar."""
    chain: list[str] = field(default_factory=list)
    #: S1: aceita descer para os degraus seguintes da cadeia (ex.: CPU). Sem isso, so o 1o.
    fallback: bool = False
    #: S2: voz clonada/consentida. Nunca cai (a validacao recusa `fallback` e cadeia > 1).
    clone: bool = False
    #: STT: o alias promete `words[]`; todo backend da cadeia tem de entregar.
    words: bool = False


@dataclass
class ComfyWorkflowCfg:
    """Workflow ComfyUI declarado (o grafo vem no pedido; aqui o contrato de recurso)."""
    vram_mib: int = 0
    #: Estagios declarados (texto livre; ex.: text_encoder, diffusion, vae, upscale).
    stages: list[str] = field(default_factory=list)
    #: Placas aceitas (vazio = qualquer instancia do produto).
    cards: list[str] = field(default_factory=list)
    #: Teto do job inteiro (s).
    max_s: float = 600.0
    #: Video: prioridade batch e nunca `hold` (sempre 202 + job_id).
    video: bool = False


@dataclass
class MediaProductCfg:
    name: str = ""
    kind: str = "tts"
    #: O pedido que precisa subir o backend espera (`hold`) ou leva 503 na hora.
    hold: bool = True
    wait_s: float = 90.0          # orcamento enquanto o backend CARREGA
    wait_busy_s: float = 20.0     # placa ocupada por turno de outro dono
    wait_window_s: float = 0.0    # janela `gpu-run`: 0 = 503 imediato
    idle_s: float = 300.0         # descarga por ociosidade (0 = nunca)
    retry_after_s: int = 10
    max_queue: int = 8
    #: Teto de inferencia/repasse por pedido (s).
    request_timeout_s: float = 300.0
    #: Setups do pool em que o produto pode tomar placa (vazio = qualquer).
    setups: list[str] = field(default_factory=list)
    aliases: dict[str, MediaAliasCfg] = field(default_factory=dict)
    #: comfy: instancias (backends `kind: comfy`) e workflows.
    instances: list[str] = field(default_factory=list)
    workflows: dict[str, ComfyWorkflowCfg] = field(default_factory=dict)
    #: SQLite local opcional para a fila ComfyUI. Vazio = apenas em memoria.
    jobs_db: str = ""
    max_jobs: int = 32
    poll_s: float = 2.0
    #: Arquivo-por-workflow que desliga o workflow (`<dir>/<workflow>` existe = recusa).
    kill_switch_dir: str = ""


@dataclass
class MediaCfg:
    enabled: bool = False
    #: Teto de cada `engine-ctl unit <acao>`.
    action_timeout_s: float = 90.0
    #: argv do atuador (mesmo formato de `units.actuator.command`).
    command: list[str] = field(default_factory=lambda: [
        "ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5",
        "{host}", "unit", "{action}", "{unit}",
    ])
    #: VRAM utilizavel por placa (MiB) para o lease; ausente = preset de `media/presets.py`.
    cards: dict[str, int] = field(default_factory=dict)
    backends: dict[str, MediaBackendCfg] = field(default_factory=dict)  # chave = nome
    products: dict[str, MediaProductCfg] = field(default_factory=dict)



@dataclass
class Settings:
    stt: SttCfg = field(default_factory=SttCfg)
    embed: EmbedCfg = field(default_factory=EmbedCfg)
    # F-106: produtos de midia (TTS/STT/ComfyUI) sob demanda. Default desligado.
    media: MediaCfg = field(default_factory=MediaCfg)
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
    kv_tiers_retry_s: float = 120.0     # t1754: intervalo de nova tentativa de ativacao do D2 (backend que voltou)
    kv_tiers_handshake_timeout_s: float = 15.0  # t1754: prazo do handshake D2 por backend (estourar = fora do D2)
    # t1780/P1: 'copia em voo' entra na demanda (nunca no veredito duro). Default OFF.
    kv_tiers_inflight_accounting: bool = False
    # t1780/P3: primeiro passo da demotion poupa o prefixo quente. Default OFF.
    kv_tiers_prefix_protect: bool = False
    kv_tiers_prefix_spare_age_s: int = 3600
    # t1780/P5: instrumentacao de fases (log estruturado + /stats). Nao muda comportamento.
    kv_tiers_phase_log: bool = True
    kv_tiers_phase_samples: int = 400
    # t1782: caminho quente do restore checa tamanho/inode/mtime contra o snapshot
    # imutavel e manda o sha256 completo para auditoria assincrona, fora do flock.
    # Default OFF: o hash completo continua no caminho quente, como antes.
    kv_tiers_stat_verify: bool = False
    # t1782: copia+fsync da demotion fora do flock global (commit atomico no ledger).
    # Default OFF: a demotion mantem o lock global durante a copia, como antes.
    kv_tiers_demote_outside_lock: bool = False
    # Tamanho da fila da auditoria assincrona (melhor-esforco; nunca bloqueia restore).
    kv_tiers_audit_queue: int = 64
    # t1784: a fila de auditoria ganhou retry com backoff e varredura periodica
    # (divida da t1782: job descartado/erro ficava so com a prova de identidade).
    kv_tiers_audit_retry_s: float = 30.0
    kv_tiers_audit_sweep_s: float = 3600.0
    # t1784/P2: pre-busca do trio (page cache/tmpfs) enquanto a requisicao espera.
    # Default OFF. 'pagecache' le o trio e aquece as paginas; 'tmpfs' materializa
    # tambem uma copia residente em tmpfs (verificavel) para o mesmo job.
    kv_tiers_prefetch: bool = False
    kv_tiers_prefetch_mode: str = 'pagecache'
    kv_tiers_prefetch_wait_s: float = 0.0   # 0 = nao bloqueia o restore (so aquece)
    kv_tiers_prefetch_chunk_bytes: int = 4 * 1024**2
    kv_tiers_prefetch_max_bytes: int = 4 * 1024**3
    kv_tiers_prefetch_queue: int = 8
    kv_tiers_prefetch_tmpfs: str = ''       # vazio = raiz quente do tier
    # t1784/P2(a): o handoff de texto do 27B passa a usar o TIER tambem no restore
    # (pin+verify+commit), em vez do caminho flat legado. Exige os DOIS backends
    # (origem e destino) com o contrato snapshot_namespace_v1. Default OFF.
    kv_tiers_handoff: bool = False
    # t2591: politica de retencao de KV por VALOR ESPERADO, em modo SHADOW (calcula e loga a
    # decisao que tomaria; nunca despeja/promove). Formula do dono (03/12):
    # `P(continuar|turnos,ociosidade,padrao) x E[turnos restantes] x custo_frio(s) / bytes`.
    # Ver `pool_proxy/kvvalue.py` e `work/t2591/` (estudo + replay com log real do control-host).
    kv_value_shadow: bool = False
    kv_value_horizon_s: int = 21600      # horizonte de retorno considerado (6 h = vault.ttl_s)
    kv_value_admit_floor: float = 0.25   # P(volta) abaixo disto = nao promover ao tier
    #: t2638: taxa de prefill frio em tok/s. ESCALAR (um valor para o parque todo) ou MAPA
    #: `produto -> tok/s`, que e' o que o parque mede de fato (t2637: 27b 654, 35b 2 106).
    #: Com um escalar so' o score do 27B subestima o custo frio ~2,3x e o do 35B superestima
    #: ~1,4x. 0/mapa vazio = default medido (`kvvalue.DEFAULT_PREFILL_TPS`).
    kv_value_prefill_tps: float | dict[str, float] = 0.0
    #: t2638/F-516b: teto SINTETICO (bytes) do shadow de valor. >0 faz o shadow avaliar a
    #: cada varredura contra esse orcamento (registrando o que despejaria), sem tocar no
    #: cofre real: e' o que da' decisao diaria num cofre de 8 GiB que nunca enche.
    #: 0 (default) = desligado. Nao muda `vault.max_bytes` nem despeja nada.
    #: t2823: o valor tem de imitar o despejo REAL. 4 GiB davam `need` p50 de 3,66 GiB (5+
    #: vitimas) contra ~0,5 GiB por evento real; a viva usa 7,5 GiB (`need` p50 0,20 GiB em
    #: 34 % das varreduras).
    kv_value_probe_bytes: int = 0
    kv_value_log_every_s: float = 300.0  # 0 = loga toda varredura
    kv_value_max_candidates: int = 64    # teto de sessoes listadas por linha de log
    #: t2616/C14: planner de PLACEMENT/MIGRACAO em modo SHADOW. Ligado, a cada despacho que
    #: moveria sessao o pool calcula tambem o plano alternativo (placa/motivo/est_service_s/
    #: blob/prefill evitado/tmpfs depois) e publica em `/stats.scheduler.shadow_plan` + uma
    #: linha de log estruturada; **nunca** executa nada diferente. Desligado (default), o
    #: objeto nem e' construido. Ver `pool_proxy/scheduler/shadow.py`.
    placement_shadow: bool = False
    placement_shadow_log_every_s: float = 300.0   # 0 = loga toda decisao
    placement_shadow_max_log: int = 200           # teto de linhas guardadas no `/stats`
    hot_ttl_s: int = 7200
    cold_ttl_s: int = 172800
    nontext_enabled: bool = False
    affinity_max_wait_s: float = 30.0   # afinidade so se a espera estimada couber
    spill_after_s: float = 60.0         # espera estimada acima disto -> overflow
    queue_timeout_s: float = 120.0      # espera real maxima por slot
    #: t2720/F-591 (P3 da auditoria TRT-LLM): admissao por **assento**. Conta os assentos
    #: (slots) por backend, limita a espera por um teto **derivado do custo real** (prefill
    #: frio do prompt, `spill_after_s` e a troca de setup medida) e trata o
    #: `503 kv_capacity_error` do engine como **assento perdido** — com UMA retentativa
    #: quando existe espera viavel — em vez de erro de cliente na primeira recusa.
    #: `false` (default) = comportamento de hoje, linha por linha. Ver `routing/seats.py`.
    admission_by_seat: bool = False
    #: Piso do teto de espera por assento (s): abaixo disso nao vale a pena nem tentar
    #: esperar — o pedido segue o caminho de hoje.
    admission_seat_min_s: float = 1.0
    #: Teto do teto (s). Nenhum componente derivado passa disto: `queue_timeout_s` continua
    #: sendo o prazo da fila, este e' o limite do assento.
    admission_seat_max_s: float = 120.0
    #: Custo **declarado** de uma troca de setup (s), usado como parcela do teto quando nao
    #: ha medicao (`F-240` mede 74-118 s no parque). `0` = usa so' o que foi medido.
    admission_seat_switch_s: float = 0.0
    #: Retentativas depois de um `503 kv_capacity_error` (assento perdido). `1` = a auditoria
    #: do P3 ("no maximo uma"); `0` = conta a metrica e devolve a recusa como hoje.
    admission_seat_retries: int = 1
    #: L1/t2877: ESPERA IN-BAND. Com `stream: true` em `/v1/chat/completions`, se a admissao
    #: nao sair em `wait_stream_after_s` o pool abre `200 text/event-stream` e emite um
    #: `chat.completion.chunk` (`delta.reasoning_content`) a cada `wait_stream_every_s` com a
    #: posicao na fila / o passo da troca de setup, ate o teto `wait_stream_s` (passado o
    #: teto o stream fica em silencio, nunca em erro). **Kill switch: `0` (default) = sem
    #: espera in-band, comportamento de hoje byte a byte** — inclusive o caminho HTTP: com a
    #: flag desligada nenhum cabecalho, chunk ou metrica desta familia aparece. Ver
    #: `pool_proxy/http/wait_stream.py` e `ai_docs/reports/t2877/RESULT.md`.
    wait_stream_s: float = 0.0
    #: Silencio tolerado antes do `200` antecipado: enquanto a admissao cabe nesse tempo o
    #: cliente recebe a resposta normal (nenhum byte extra). `0` = abre no primeiro instante
    #: (nao recomendado: paga um chunk de `reasoning_content` em todo turno).
    wait_stream_after_s: float = 2.0
    #: Intervalo entre chunks de espera. E' tambem o "keep-alive" que impede um
    #: `proxy_read_timeout` de nginx/LiteLLM de matar a conexao durante a troca de setup.
    wait_stream_every_s: float = 1.5
    long_prompt_tokens: int = 3000      # prompt frio acima disto -> maior prefill_tps
    chars_per_token: float = 3.5
    image_tokens: int = 1000
    default_max_tokens: int = 512
    default_service_s: float = 10.0     # tempo medio inicial por requisicao
    ema_alpha: float = 0.2
    health_interval_s: float = 10.0
    health_timeout_s: float = 5.0
    #: L5/t2875: gauges de PLACA e energia no `/metrics` (`pool_gpu_vram_free_bytes`,
    #: `..._total_bytes`, `..._temp_celsius`, `..._power_watts`, `..._engine_on_gpu`,
    #: `..._sample_age_seconds`). Ate' a t2875 esses numeros so' existiam no JSON do
    #: `/stats.health` e nenhum alerta automatico podia olhar placa. Kill switch: `false`
    #: tira a familia inteira do expositor sem tocar na ponte nem na amostra de saude.
    metrics_gpu_gauges: bool = True
    #: t2471/F-199: prazo TOTAL do `App._start` (modes.sync/units.sync/probe.detect/
    #: swap35.reconcile/testjobs.start/...). Um `await` pendurado no boot acontece ANTES do
    #: bind do aiohttp: o pool fica sem porta e sem log util. Estourar o prazo aborta as
    #: etapas restantes, deixa o `_started` em `False` (fail-closed: os pedidos recebem 503
    #: `starting`) e publica a etapa em voo no `/stats.startup` + no log. 0 desliga.
    start_timeout_s: float = 120.0
    health_failures: int = 2            # amostras seguidas sem saude para marcar down (= `absent_after` da t2413)
    #: t2416/F-088: teto de tempo da **ultima amostra boa** no caminho direto de saude (o
    #: `Pool.mark_failure`/`App.check_all`, usado quando nao ha ponte). Mesma semantica/valor
    #: do `absent_after`/`absent_hold_s` do coletor da ponte (t2413/F-086): `held` exige
    #: `fails < health_failures` **e** ultima boa dentro de `health_absent_hold_s`. `0` desliga
    #: a histerese (fail-closed na 1a amostra, como antes da t2413 do lado da ponte).
    health_absent_hold_s: float = DEFAULT_BRIDGE_ABSENT_HOLD_S
    #: t2869: enquanto a engine carrega um modelo ela responde `503 {"error":{"message":
    #: "Loading model"}}` no `/health`. Com `True` (default) essa amostra e' `loading`: NAO
    #: conta em `health_failures`, nao zera a prova de saude e nunca arma `dirty_fenced` —
    #: a placa mantem o estado anterior e continua inelegivel para trafego. `False` volta ao
    #: comportamento antigo (qualquer nao-200 e' falha).
    engine_loading_hold: bool = True
    #: t2869: teto do episodio de carga. Passado isto sem virar `ok`, a amostra volta a
    #: contar como falha (metrica `pool_engine_loading_expired_total`). `0` desliga o teto.
    loading_max_s: float = 900.0
    #: t2869: teto ABSOLUTO da espera por `/health` que estica com progresso de carga
    #: (`units._wait_backend`), medido do inicio da espera. `-1` (default) = automatico,
    #: 3 x o prazo daquela espera (`actuator.start_timeout_s`/`start_timeout_s`); `0` = sem
    #: teto (so' o progresso manda); `> 0` = teto em segundos.
    start_timeout_max_s: float = -1.0
    connect_timeout_s: float = 5.0
    max_attempts: int = 3
    affinity_capacity: int = 50000
    probe_enabled: bool = True          # SlotProbe exp24 (sem exp24 cai no espelho local)
    probe_slots_timeout_s: float = 0.8  # /slots passa pela fila do servidor: timeout baixo
    #: Cache do `/slots` do `ServerSlotProbe` — e, desde a t2511, tambem do piso de park do
    #: cofre (`virtual_slots.min_park_tokens`): num lote de despejos a mesma leitura decide
    #: sobre N vitimas, entao N despejos custam 1 RTT em vez de N. `0` desliga o cache.
    probe_slots_ttl_s: float = 1.5
    probe_tokenize_timeout_s: float = 3.0
    probe_cache_size: int = 256         # LRU de tokenizacao por hash do corpo
    probe_recheck_s: float = 300.0      # reteste de backend marcado sem exp24
    # t2761: modo exato do probe (afinidade por prefix_hash); default OFF, ver architecture.md
    probe_prefix_hash_exact: bool = False
    low_priority_header: str = "x-pool-priority"   # valor "low" -> faixa de baixa prioridade
    low_idle_s: float = 15.0            # sem pedido de PRIMEIRO PLANO ha pelo menos isto para aceitar um pedido low
    low_max_inflight: int = 1           # pedidos low simultaneos por backend (limitado a np); low seguido de low nao espera
    low_sticky_tokens: int = 8192       # dono do cache com pelo menos isto reaproveitavel: esperar por ele
    low_sticky_wait_s: float = 30.0     # ... ate isto; depois a migracao de KV (sessao) cobre a troca de backend
    low_session: bool = False           # KV de sessao dos workers low persiste entre turnos (sessions.py)
    low_session_min_tokens: int = 8192  # so salva/restaura estados com pelo menos isto
    low_session_max_bytes: int = 6 * 1024**3   # teto do uso REAL dos sess-* (inclui .ckpt) no tmpfs; despejo LRU
    low_session_ttl_s: int = 7200       # expiracao por idade dos sess-* (segundos); <=0 desliga
    # t2405/F-055 + t2597: blob de sessao SEM identificador de layout (`state_layout`) contra um
    # engine que publica identificador. `True` (default) recusa antes de tentar: a procedencia do
    # blob nao pode ser provada e a restore condenada so custa um cold prefill com erro no log.
    # `False` deixa tentar uma vez (janela de rollout, engine como rede de seguranca).
    # O sentido espelhado -- blob COM identificador contra engine que declara o envelope v4 sem
    # discriminante -- e' sempre recusado: o endpoint legado limpa o slot antes de o leitor nativo
    # recusar (t2595), entao essa flag nao abre aquela porta.
    state_layout_legacy_refuse: bool = True
    low_session_save_every_tokens: int = 0   # >0: so salva quando o arquivo da sessao esta >= N tokens atras; o slot
                                             # fica "sujo" e e salvo antes de ser sobrescrito (outra sessao, 1o plano)
    low_handoff: bool = False            # faixa low: prefill do que falta na origem do handoff (3090), decode no destino
    low_handoff_min_tokens: int = 8192
    low_handoff_est_factor: float = 1.0  # estimativa sem tokenizar sai 30-40% abaixo do real em contexto de agente
    low_handoff_wait_s: float = 0.0       # espera a origem ociosa (turnos low na 3090 duram segundos; prefill frio nas MI50, minutos)   # tokens a prefillar no destino (estimativa - estado restauravel) para valer
    low_session_min_free_bytes: int = 2 * 1024**3  # folga minima no tmpfs antes de salvar (LEGADO: ver min_free_bytes)
    #: t2509 #7 (sugestao #7 da t2501): a folga do tmpfs em UM lugar. `0` = nao declarada:
    #: o valor sai de `units.scheduler.vault.min_free_bytes` (quando difere do default) ou
    #: de `low_session_min_free_bytes` (nome legado) e, sem nenhum dos dois, do default de
    #: 2 GiB — a resolucao mora em `kv/snapshot.py::min_free_bytes` e aparece no
    #: `/stats.scheduler.vault.floor` com a chave que decidiu (`source`). Vale para todo
    #: escritor de snapshot (cofre e sessoes da faixa low): antes eram dois numeros com o
    #: mesmo significado e a divergencia encheu o tmpfs na t2154.
    min_free_bytes: int = 0
    low_session_save_from: list[str] = field(default_factory=list)  # backends cujo save e seguro (MI50 split tensor: assert t43)
    low_wait_s: float = 1800.0          # espera maxima de um pedido low por um vao (inclui janelas de GPU)
    low_poll_s: float = 2.0
    # t1856: backpressure de KV sujo. Em vez de 503 imediato ("dirty snapshot unavailable; resident KV
    # preserved"), o pedido espera o writer/save terminar e o slot exclusivo sair, ate `dirty_wait_s`.
    # 0 = comportamento antigo (503 imediato). Vale para: `no exclusively owned low slot`, save em
    # andamento (postsave/writer pos-resposta) e writer pendente/fence de slot sujo.
    dirty_wait_s: float = 120.0
    dirty_poll_s: float = 0.5           # intervalo de re-checagem da espera acima
    # t1856: saida do fence quando a engine/epoch provou reinicio (o KV residente ja foi perdido).
    # Registra a perda (WARNING com sid/slot/tokens), preserva snapshot anterior em disco e devolve o
    # backend ao roteamento. false = fence ate reconciliacao explicita (comportamento t1628 puro).
    fence_epoch_exit: bool = True
    # t1526: reparo dos JSON Schemas de tools/response_format antes do forward (caminho unico).
    # `schema_normalize: false` desliga tudo (rollback de 1 linha, sem trocar codigo).
    schema_normalize: bool = True
    schema_minmax_cap: int = 1000       # teto medido: maxItems 1000 ok, 2000 = 400 do conversor
    #: t2423/F-095: defaults de CORPO por modelo da fachada (`alias -> {campo: valor}`),
    #: injetados no `chat()` com `setdefault` — **o cliente sempre vence**, a mesma
    #: semantica do `extra_body` do render do :4000 (t1524). Uso vigente:
    #: `inkling-2-mini-doc: {"speculative.n_max": 1}` — o MESMO engine do `inkling-2-mini`
    #: (sem segunda engine, preset intacto) com profundidade de draft 1, que a t2399 mediu
    #: como o otimo de documento longo (+9,7% sobre sem draft contra -14,7% do n=4).
    model_body_defaults: dict[str, dict[str, object]] = field(default_factory=dict)
    client_key_env: str = ""          # variavel com a chave exigida dos clientes (vazio = sem auth)
    plan_endpoint: bool = True        # t2876/L3: `GET /pool/plan` = previsao READ-ONLY da decisao ("o que aconteceria se eu pedisse X agora"); false = a rota responde 404 e nada e' calculado (kill switch). Auth = a do `/stats` (`client_key_env`), nunca dreno/setup
    nontext_routes: dict[str, dict[str, str]] = field(default_factory=dict)
    nontext_wait_s: float = 600.0
    nontext_max_queue: int = 32
    contention_handoff: bool = False  # opt-in; runtime kill switch is a local file
    # F4: kill switch do handoff quente no diretorio de estado (respeita POOL_PROXY_STATE_DIR)
    contention_disable_file: str = field(default_factory=lambda: state_path("contention.disabled"))
    contention_slot_sticky: bool = True  # t1843: turno seguinte herda o slot da conversa (nao o LRU)
    handoff_enabled: bool = False
    handoff_source: str = ""
    handoff_target: str = ""
    handoff_models: list[str] = field(default_factory=list)
    handoff_min_tokens: int = 8192
    handoff_timeout_s: float = 180.0
    handoff_prefill_margin: float = 1.6  # orcamento do prefill da origem = tokens/prefill_tps * isto + folga;
                                         # o timeout NAO pode ser menor que o prefill real do prompt (t1393)
    handoff_stage_overhead_s: float = 60.0  # folga no mesmo orcamento para template/lease/transfer/restore
    handoff_quiesce_s: float = 5.0      # apos falha: espera o slot da origem sair de is_processing (reuso LCP do caminho normal)
    handoff_transport: str = "shared"  # shared ou copy (diretorios montados no proxy)
    handoff_source_dir: str = ""
    handoff_target_dir: str = ""
    handoff_switch_overlap: bool = True  # destino router: troca/carga do modelo durante o prefill da origem
    handoff_35b: Handoff35 = field(default_factory=Handoff35)
    testjobs: TestJobsCfg = field(default_factory=TestJobsCfg)
    # t2098/R7: router de unidade do arranjo 3090 + RX + 1 MI50. Inerte sem `enabled`.
    units: UnitsCfg = field(default_factory=UnitsCfg)

    def handoff_prefill_budget_s(self, tokens: int, prefill_tps: float) -> float:
        """Orcamento de tempo do prefill+save da origem do handoff.

        handoff_timeout_s continua sendo o limite POR chamada HTTP (e o piso deste orcamento);
        o prefill de um prompt grande (~130k tokens) nao cabe nele: 130k a 629 t/s = 207 s e a
        240 s o orcamento ja era 86% consumido (t1385/t1393). O orcamento cresce com o numero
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
