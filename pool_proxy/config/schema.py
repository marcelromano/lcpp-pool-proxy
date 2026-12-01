"""Configuracao do pool-proxy: modelo de dados (DESENHO F3).

Somente dataclasses: os defaults e o contrato de chaves. A validacao e a
leitura do YAML ficam em `validate.py` (importadas pelo `__init__` do pacote,
que e o ponto de import historico: `from pool_proxy.config import ...`).
"""
from __future__ import annotations

from dataclasses import dataclass, field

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
    ctl_url: str = "http://10.0.0.66:8017"    # prefill35-ctl no LXC rtx3090-host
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
    executor_url: str = ""              # ex.: http://10.0.0.65:8110 (so IP interno)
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
    verify_async: bool = True           # sha256 fora do caminho quente; falha = quarentena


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
    index: VaultIndexCfg = field(default_factory=VaultIndexCfg)
    cold: VaultColdCfg = field(default_factory=VaultColdCfg)

    def budget_report(self, low_session_max_bytes: int, floor_bytes: int = 0,
                      floor_source: str = "") -> dict:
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
        """
        low = max(0, int(low_session_max_bytes or 0))
        folga = max(0, int(floor_bytes or 0))
        total = (max(0, int(self.max_bytes)) + low + max(0, int(self.handoff_slack_bytes))
                 + folga)
        tmpfs = int(self.tmpfs_bytes or 0)
        return {
            "declared": tmpfs > 0,
            "tmpfs_bytes": tmpfs,
            "vault_max_bytes": int(self.max_bytes),
            "low_session_max_bytes": low,
            "handoff_slack_bytes": int(self.handoff_slack_bytes),
            # t2511 #4: a folga viva exigida pelo save (`min_free_bytes` resolvido) e a
            # chave que a decidiu, as mesmas do `/stats.scheduler.vault.floor`.
            "min_free_bytes": folga,
            "min_free_source": str(floor_source or ""),
            "budget_bytes": total,
            "fits": None if tmpfs <= 0 else bool(total <= tmpfs),
        }


@dataclass
class VirtSlotsCfg:
    """G4b/t2299: N sessoes acima de `np` (sessoes virtuais), DESLIGADO por padrao.

    Unidade de residencia = sessao inteira em VRAM (slot fisico) ou no cofre (snapshot v4
    `unit-*.bin` em `/kvslots/handoff`). `np` e `ctx` nao mudam: a capacidade que cresce e a
    de **sessao**, nao a de contexto por slot (trava do parque). Despejo por CLOCK sobre
    residentes ociosos; admissao restaura o snapshot quando existe. Sem espaco no cofre ou
    sem vitima ociosa a admissao recusa com motivo (`host_cap`/`no_victim`), nunca descarta
    a sessao em silencio. Politica em `pool_proxy/virtual_slots.py`.

    `host_cap_bytes=0` herda `units.scheduler.vault.max_bytes`; `restore_mbps`/`save_mbps`
    sao apenas o modelo de latencia (nao gateiam nada). Os defaults sao as **medidas do 35B
    no par AMD** (J1 da t2311): restore 950 MB/s, save 1 030 MB/s; `profile` vazio usa o
    mesmo par medido, e os perfis `3090`/`mi50`/`cross` sao o caso medido do 27B.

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
    max_queue_depth: int = 128
    interactive_timeout_s: float = 120.0
    batch_timeout_s: float = 1800.0
    batch_max_wait_boost_s: float = 30.0
    max_consecutive_interactive: int = 4
    migration_saturation_wait_s: float = 5.0
    allow_cold_fallback: bool = True
    checkpoint_on_turn: bool = True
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
    #: ciclo olhou". 0 = volta no primeiro ciclo apos `min_dwell_s` (comportamento antigo).
    back_demand_persist_s: float = 0.0
    #: A volta (por demanda OU por ociosidade) tambem espera o produto EXCLUSIVO do setup
    #: atual ficar isto sem uso: nao se derruba uma sessao viva do dono por um turno de
    #: outro produto. 0 = nao olha o uso (comportamento antigo).
    back_min_idle_s: float = 0.0
    #: Piso de tempo entre DUAS trocas automaticas deste perfil, contado do FIM da
    #: anterior; vale nas duas direcoes. 0 = desligado. Ver `flap_*` para o cooldown.
    min_switch_interval_s: float = 0.0
    #: Detector de flapping: mais de `flap_max_switches` trocas em `flap_window_s` sao
    #: flapping (a definicao operacional da metrica, 2 em 15 min). Ao disparar, a ENTRADA
    #: no setup sob demanda fica bloqueada `flap_cooldown_s`: quem manda no parque e' a
    #: producao (`back_setup`) e o cliente do produto sob demanda leva o 503 + Retry-After
    #: que o perfil ja' declara. 0 = sem cooldown.
    flap_window_s: float = 900.0
    flap_max_switches: int = 2
    flap_cooldown_s: float = 0.0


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
class Settings:
    stt: SttCfg = field(default_factory=SttCfg)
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
    low_priority_header: str = "x-pool-priority"   # valor "low" -> faixa de baixa prioridade
    low_idle_s: float = 15.0            # sem pedido de PRIMEIRO PLANO ha pelo menos isto para aceitar um pedido low
    low_max_inflight: int = 1           # pedidos low simultaneos por backend (limitado a np); low seguido de low nao espera
    low_sticky_tokens: int = 8192       # dono do cache com pelo menos isto reaproveitavel: esperar por ele
    low_sticky_wait_s: float = 30.0     # ... ate isto; depois a migracao de KV (sessao) cobre a troca de backend
    low_session: bool = False           # KV de sessao dos workers low persiste entre turnos (sessions.py)
    low_session_min_tokens: int = 8192  # so salva/restaura estados com pelo menos isto
    low_session_max_bytes: int = 6 * 1024**3   # teto do uso REAL dos sess-* (inclui .ckpt) no tmpfs; despejo LRU
    low_session_ttl_s: int = 7200       # expiracao por idade dos sess-* (segundos); <=0 desliga
    # t2405/F-055: blob de sessao SEM identificador de layout (`state_layout`) contra um engine que
    # publica identificador. `True` (default) recusa antes de tentar: a procedencia do blob nao pode
    # ser provada e a restore condenada so custa um cold prefill com erro no log. `False` deixa
    # tentar uma vez (janela de rollout, engine como rede de seguranca).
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
