"""Interface **estreita e estavel** entre o nucleo do pool e o plugin de KV em tiers (F-274).

O dono decidiu (30/11) isolar o tiering de KV como **plugin opcional**: o nucleo nao conhece
`kvtiers`, `kvtier_ledger`, `kvtier_worker`, `vaultcold` nem `vaultindex` — conhece este
arquivo. Ele e' o unico ponto de import do plugin:

* `load_tiers()` / `build_tiers()` — o D2 (store + adapter de ledger + worker) construido a
  partir de `Settings`; o nucleo recebe um `TierBox` e nao sabe como ele foi montado;
* `contract_bound()` — o gate `save_budget_v1` que roda **antes** do store existir;
* `build_cold()` — o cofre frio do scheduler (`ColdVault`) e o indice duravel
  (`VaultIndex`); com as flags desligadas devolve os **nulos** daqui, sem importar o plugin.

Regra que o teste (`tests/test_t2518_plugin_isolation.py`) cobra nas duas direcoes:

1. **estatica** (`ast`): nenhum modulo do nucleo importa um modulo de `PLUGIN_MODULES`; o
   unico importador e' este arquivo (e os proprios modulos do plugin entre si);
2. **de execucao**: com todas as flags desligadas, `import pool_proxy.app` + montar o `App`
   nao deixa **nenhum** `PLUGIN_MODULES` em `sys.modules`.

Por que a interface e' `Protocol` + fabrica e nao `import` direto: a flag desligada precisa
custar **zero** (nem `fcntl`, nem sqlite, nem thread) — e um plugin que nao carrega nao pode
derrubar a subida do pool (tiers e' acao extra, nao requisito para servir).

Contrato (mudar = mudar `INTERFACE_VERSION` e o teste da interface):

* excecoes: `Refused`/`HotBudgetRefused` (o plugin reexporta **estas** classes, para o nucleo
  tratar recusa sem depender do plugin);
* sentinela `DEFERRED` (copia fria em voo: o quente **nao** pode ser apagado);
* `TierBox(store, adapter, worker)` — tres objetos duck-typed (o nucleo so' chama os metodos
  que o `test_t2518_plugin_isolation.py` lista);
* `build_cold(...) -> (index, cold)` — os dois objetos que o `/stats` e a varredura do cofre
  usam; desligados, os nulos daqui respondem com a **forma** do contrato e valores zerados.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Protocol

#: t2786: o backend do codec do frio e' do NUCLEO: a sondagem (kernel nativo/numpy) nao
#: importa nenhum modulo do plugin (import tardio dentro de `probe`), entao o nulo e o
#: `/stats` com a flag desligada podem publicar o veredito sem carregar o cofre.
from . import codec_backend as _codec_backend

#: Versao do contrato de interface. Subir quando a forma de `TierBox`/`build_cold` mudar.
INTERFACE_VERSION = 1

#: Modulos do plugin: **so'** `pool_proxy.kvtier_api` (este arquivo) e os proprios modulos
#: do plugin podem importa-los. O guarda AST le esta lista (um modulo novo do plugin entra
#: aqui, senao a fronteira tem um buraco).
PLUGIN_MODULES: tuple[str, ...] = (
    "pool_proxy.kvtier_plugin",
    "pool_proxy.kvtier_adapter",
    "pool_proxy.kvtier_ledger",
    "pool_proxy.kvtier_prefetch",
    "pool_proxy.kvtier_worker",
    "pool_proxy.kvtiers",
    "pool_proxy.vaultcold",
    "pool_proxy.vaultindex",
    "pool_proxy.vaultplugin",
)

#: Sentinela do tier frio: copia em voo (o chamador **nao** apaga o arquivo quente).
#: Mora aqui (e nao no plugin) para o `scheduler/vaulttier.py` comparar sem importa-lo.
DEFERRED = "deferred"

#: t2716/P1: janela de "turno recente" (banda 2) da prioridade de sessao.
ACTIVE_WINDOW_S = 900.0
#: t2716/P1: prefill que a sessao economiza quando volta, na escala da prioridade (0-100).
TOKENS_REF = 32768


def session_priority(rec: Any, now: float, *, active_window_s: float = ACTIVE_WINDOW_S,
                     tokens_ref: int = TOKENS_REF) -> int:
    """t2716/P1 (§4.2 da auditoria TRT-LLM): prioridade 0-100 de uma sessao.

    `banda x f(tokens salvos)`, a versao barata da prioridade de bloco do TRT-LLM (sem faixa
    de tokens, so' as duas perguntas que a varredura do cofre ja' responde):

    * banda 1 = interativa com **slot vivo** (`board`/`slot` preenchidos);
    * banda 2 = agente com turno recente (`dispatch_count > 0` dentro da janela);
    * banda 3 = lote/one-shot (o resto) — inclusive a sessao que nunca voltou.

    `f(tokens)` cresce com o prefill que o blob economiza (saturado em `tokens_ref`): e' isso
    que a copia fria compra. Um one-shot de ~560 tokens cai em ~13; uma interativa de 32k+
    cai em 100. Mora AQUI (e nao em `vaultcold`) porque o nucleo compara o numero com o
    limiar (`vault.cold.offload_min_priority`) e o nucleo nao importa o plugin (F-274).
    """
    if rec is None:
        return 0
    if getattr(rec, "board", None) and getattr(rec, "slot", None) is not None:
        banda = 1
    else:
        try:
            turnos = int(getattr(rec, "dispatch_count", 0) or 0)
        except (TypeError, ValueError):
            turnos = 0
        try:
            ultimo = float(getattr(rec, "last_active_at", 0.0) or 0.0)
        except (TypeError, ValueError):
            ultimo = 0.0
        banda = 2 if (turnos > 0 and float(now) - ultimo <= active_window_s) else 3
    try:
        tokens = max(0, int(getattr(rec, "tokens", 0) or 0))
    except (TypeError, ValueError):
        tokens = 0
    salvo = min(1.0, tokens / float(max(1, int(tokens_ref))))
    peso = {1: 1.0, 2: 0.66, 3: 0.33}[banda]
    return int(round(100 * peso * (0.4 + 0.6 * salvo)))


class Refused(RuntimeError):
    """Recusa do tier (contrato ausente, cofre sem folga, bind faltando...).

    O plugin **usa esta classe** (`from .kvtier_api import Refused`) e a reexporta no
    `kvtiers.py` para os imports historicos continuarem valendo.
    """


class HotBudgetRefused(Refused):
    """Recusa recuperavel de admissao: nenhuma reserva nem writer existia ainda."""


class PluginUnavailable(RuntimeError):
    """O plugin nao carrega nesta plataforma/arvore (ex.: `fcntl` ausente no Windows)."""


async def drain_cancelled(task):
    """Espera a task cancelada terminar sem propagar o cancelamento do chamador.

    Mora aqui (e nao no plugin) porque quem chama e' o **nucleo** (`slotops.execute_tier`):
    desistir da espera do `execute_tier` nao pode deixar a operacao de tier meio-feita, e
    importar `kvtier_adapter` so' para isso prenderia o nucleo ao plugin. O plugin a
    reexporta para os imports historicos.
    """
    import asyncio

    current = asyncio.current_task()
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            if current is not None:
                current.uncancel()
        except Exception:                     # noqa: BLE001 - o resultado e' o que importa
            break
    try:
        task.result()
    except BaseException:                     # noqa: BLE001 - cancelada = ja' tratado
        pass
    raise asyncio.CancelledError


# ------------------------------------------------------------------ protocolos
class TierStoreLike(Protocol):                      # pragma: no cover - contrato
    hot: Any
    cold: Any

    def recover(self) -> Any: ...
    def reconcile(self) -> Any: ...


class TierAdapterLike(Protocol):                    # pragma: no cover - contrato
    store: Any
    worker: Any

    def collect(self) -> Any: ...
    def reconcile(self) -> Any: ...
    def expire_retention(self) -> Any: ...
    def readiness(self) -> Any: ...
    def require_contract(self, capability: Any) -> None: ...


class TierWorkerLike(Protocol):                     # pragma: no cover - contrato
    task: Any

    def start(self) -> Any: ...
    def request(self) -> Any: ...
    async def close(self) -> Any: ...


class VaultIndexLike(Protocol):                     # pragma: no cover - contrato
    enabled: bool
    recovered: bool

    def active(self) -> bool: ...
    def put(self, rec: Any, *, now: float | None = None,
            rhythm_s: float | None = None) -> bool: ...
    def delete(self, session_id: str) -> None: ...
    def rows(self) -> list[dict]: ...
    def names(self) -> set[str]: ...
    def recover(self) -> list[dict]: ...
    def record_eviction(self, session_id: str, reason: str, dest: str, nbytes: int,
                        **kw: Any) -> Any: ...
    def eviction_totals(self) -> dict[str, dict[str, int]]: ...
    def stats(self) -> dict: ...


class ColdVaultLike(Protocol):                      # pragma: no cover - contrato
    def active(self) -> bool: ...
    def start(self) -> None: ...
    def close(self, timeout: float = 5.0) -> None: ...
    def wait_idle(self, timeout: float = 10.0) -> bool: ...
    def owns(self, name: str) -> bool: ...
    def missing(self, name: str) -> bool: ...
    def demote(self, rec: Any, path: Any, reason: str) -> Any: ...
    def drain(self) -> list[dict]: ...
    def promote(self, rec: Any) -> dict | None: ...
    def drop(self, ref: Any) -> None: ...
    def drop_session(self, session_id: str) -> int: ...
    def expire(self, now: float | None = None) -> dict: ...
    def recover(self) -> None: ...
    def stats(self) -> dict: ...
    #: t2728: custo de volta medido por nivel (o score da t2724 le) — contrato do cofre
    #: em cascata. `None` no protocolo = o metodo e' opcional para implementacoes antigas.
    def restore_mbps(self, tier: Any = None) -> float: ...


@dataclass
class TierBox:
    """O que o nucleo recebe do plugin do D2 (construido em `kvtier_plugin.build_tiers`)."""
    store: Any
    adapter: Any
    worker: Any


class TierPlugin(Protocol):                         # pragma: no cover - contrato
    """Fabrica do D2. Implementada em `kvtier_plugin` (fora do caminho do nucleo)."""

    def build(self, settings: Any, *, privacy: Any = None) -> TierBox: ...

    def contract_bound(self, capability: Any, hot: str, cold: str) -> None: ...


# ------------------------------------------------------------------ flags
def d2_enabled(settings: Any) -> bool:
    """Flag do D2 (`settings.kv_tiers_enabled`; default False)."""
    return bool(getattr(settings, "kv_tiers_enabled", False))


def index_enabled(index_cfg: Any) -> bool:
    """O indice duravel faz trabalho com `enabled`, `history` ou `location` (G19)."""
    return bool(getattr(index_cfg, "enabled", False) or getattr(index_cfg, "history", True)
                or getattr(index_cfg, "location", False))


def cold_enabled(cold_cfg: Any) -> bool:
    """Flag do cofre frio (`vault.cold.enabled`; default False)."""
    return bool(getattr(cold_cfg, "enabled", False))


def any_enabled(settings: Any = None, vault_cfg: Any = None) -> bool:
    """Alguma parte do plugin tem trabalho a fazer nesta config?"""
    return (d2_enabled(settings) or cold_enabled(getattr(vault_cfg, "cold", None))
            or index_enabled(getattr(vault_cfg, "index", None)))


# ------------------------------------------------------------------ carregamento
def _plugin():
    """Import **unico** do plugin do D2 (lazy). Ver `PLUGIN_MODULES`."""
    from . import kvtier_plugin                   # noqa: PLC0415 - o unico import do plugin
    return kvtier_plugin


def _vault_plugin():
    """Import do cofre frio/indice duravel (lazy; metade portavel, sem `fcntl`)."""
    from . import vaultplugin                     # noqa: PLC0415 - o unico import do plugin
    return vaultplugin


def load_tiers() -> TierPlugin:
    """Fabrica do D2, ou `PluginUnavailable` se o plugin nao carrega nesta plataforma."""
    try:
        return _plugin()
    except ImportError as exc:                    # pragma: no cover - plataforma sem fcntl
        raise PluginUnavailable(f"plugin de KV em tiers indisponivel: {exc}") from exc


def build_tiers(settings: Any, *, privacy: Any = None) -> TierBox:
    """Constroi o D2 (chamado so' com `settings.kv_tiers_enabled` ligado)."""
    return load_tiers().build(settings, privacy=privacy)


def contract_bound(capability: Any, hot: str, cold: str) -> None:
    """Gate `save_budget_v1` antes do store existir (levantado = backend fora do D2)."""
    load_tiers().contract_bound(capability, hot, cold)


def build_cold(vault_cfg: Any, *, snapshot_dir: str = "", index_dir: str = "",
               clock=time.time, score_fn=None, em_uso=None) -> tuple[Any, Any]:
    """`(vault_index, vault_cold)` da config — nulos quando a flag correspondente esta' off.

    Com as duas flags desligadas **nada do plugin e' importado** e os nulos respondem com a
    forma do contrato (zeros). `history` conta como ligado: o historico de despejos e' do
    proprio plugin, e escrever sqlite com o plugin fora do processo nao e' possivel.

    `score_fn` (t2728) e' o valor da sessao para a **descida entre niveis** da cascata
    (`score_fn(rec, now) -> float`, a politica da t2724). Opcional: sem ele a descida ordena
    pela prioridade da t2716. E' um callable e nao um import para o plugin continuar sem
    conhecer o nucleo (`scheduler.vaultvalue`). `em_uso` (G19) devolve os nomes que o
    scheduler ainda aponta: a purga do indice nunca apaga esses arquivos.
    """
    index_cfg = getattr(vault_cfg, "index", None)
    cold_cfg = getattr(vault_cfg, "cold", None)
    want_index = index_enabled(index_cfg)
    want_cold = cold_enabled(cold_cfg)
    if not (want_index or want_cold):
        return NullVaultIndex(index_cfg), NullColdVault(cold_cfg)
    return _vault_plugin().build_cold(vault_cfg, snapshot_dir=snapshot_dir,
                                      index_dir=index_dir, clock=clock,
                                      score_fn=score_fn, em_uso=em_uso)


def loaded() -> list[str]:
    """Modulos do plugin ja' importados neste processo (diagnostico e teste)."""
    import sys

    return sorted(name for name in sys.modules
                  if name in PLUGIN_MODULES or any(name.startswith(p + ".")
                                                   for p in PLUGIN_MODULES))


# ------------------------------------------------------------------ nulos
class NullVaultIndex:
    """Indice duravel desligado (plugin fora do processo) — mesma **forma**, zero trabalho.

    Existe para o `/stats` nao depender de `vault_index is not None` em cada chamador: a
    forma do bloco `vault.index` e' contrato e continua a mesma, com `enabled: false`.
    """

    def __init__(self, cfg: Any = None) -> None:
        self.enabled = bool(getattr(cfg, "enabled", False))
        self.history = bool(getattr(cfg, "history", False))
        self.location = False
        self.max_rows = int(getattr(cfg, "max_rows", 0) or 0)
        self.recovered = False
        self.last_error = ""
        self.reads = 0
        self.writes = 0

    @property
    def path(self) -> None:
        return None

    def active(self) -> bool:
        return False

    def put(self, rec: Any, *, now: float | None = None,
            rhythm_s: float | None = None) -> bool:
        return False

    def delete(self, session_id: str) -> None:
        return None

    def rows(self) -> list[dict]:
        return []

    def names(self) -> set[str]:
        return set()

    def recover(self) -> list[dict]:
        return []

    def record_eviction(self, session_id: str, reason: str, dest: str, nbytes: int,
                        **kw: Any) -> bool:
        return False

    def eviction_totals(self) -> dict[str, dict[str, int]]:
        return {}

    def stats(self) -> dict:
        return {
            "enabled": self.enabled,
            "history": self.history,
            "path": "",
            "recovered": False,
            "sessions": 0,
            "writes": 0,
            "reads": 0,
            "last_error": "",
        }


class NullColdVault:
    """Cofre frio desligado (plugin fora do processo): nunca demove, nunca copia.

    `active()` False e' a guarda que o nucleo ja' consulta antes de qualquer operacao de
    tier frio; os metodos existem para o `/stats` e para o desligamento nao precisarem de
    `if`. A forma de `stats()` e' a mesma do `ColdVault` desligado, com o `dir`/`cap`/`ttl`
    da config (numeros que o operador le^ para decidir ligar a flag).
    """

    def __init__(self, cfg: Any = None) -> None:
        self.cfg = cfg
        self.enabled = bool(getattr(cfg, "enabled", False))
        self.dir = str(getattr(cfg, "dir", "") or "")
        self.cap_bytes = int(getattr(cfg, "cap_bytes", 0) or 0)
        self.ttl_s = float(getattr(cfg, "ttl_s", 0.0) or 0.0)

    #: t2728: a cascata configurada, na forma do `/stats` (nivel 0 = `dir`/`cap_bytes`
    #: quando `tiers` esta' vazio — a config de 1 nivel de hoje).
    def _levels_shape(self) -> list[dict]:
        brutos = list(getattr(self.cfg, "tiers", None) or [])
        if not brutos:
            if not self.dir:
                return []
            brutos = [self.cfg]
        out: list[dict] = []
        for i, item in enumerate(brutos):
            diretorio = str(getattr(item, "dir", "") or "")
            if not diretorio:
                continue
            piso = int(getattr(item, "min_free_bytes", 0) or 0)
            out.append({"level": i, "dir": diretorio,
                        "cap_bytes": int(getattr(item, "cap_bytes", 0) or 0),
                        "min_free_bytes": piso, "bytes": 0, "pending_bytes": 0,
                        "generations": 0, "free_bytes": None, "floor_ok": None,
                        "descended_in_bytes": 0, "descended_out_bytes": 0,
                        "writes": 0, "promotes": 0, "demote_mbps": 0.0,
                        "promote_mbps": 0.0})
        return out

    def restore_mbps(self, tier: Any = None) -> float:
        """t2728: sem o plugin nao ha' medicao — quem chama cai no default configurado."""
        return 0.0

    def active(self) -> bool:
        return False

    def start(self) -> None:
        return None

    def close(self, timeout: float = 5.0) -> None:
        return None

    def wait_idle(self, timeout: float = 10.0) -> bool:
        return True

    def owns(self, name: str) -> bool:
        return False

    def missing(self, name: str) -> bool:
        return False

    def demote(self, rec: Any, path: Any, reason: str, *, keep_hot: bool = False) -> None:
        return None

    def prefetch(self, rec: Any) -> bool:
        return False

    def drain(self) -> list[dict]:
        return []

    def promote(self, rec: Any) -> dict | None:
        return None

    def drop(self, ref: Any) -> None:
        return None

    def drop_session(self, session_id: str) -> int:
        return 0

    def expire(self, now: float | None = None) -> dict:
        return {}

    def recover(self) -> None:
        return None

    @property
    def ledger(self) -> None:
        return None

    def stats(self) -> dict:
        return {
            "enabled": self.enabled,
            "dir": self.dir,
            "cap_bytes": self.cap_bytes,
            "ttl_s": self.ttl_s,
            # t2716: a forma do bloco `vault.cold` e' contrato do `/stats` nos dois caminhos
            # (plugin carregado e nulo), senao o painel quebra ao ligar/desligar a flag.
            "io_threads": int(getattr(self.cfg, "io_threads", 0) or 0),
            "io_threads_alive": 0,
            "write_through": bool(getattr(self.cfg, "write_through", False)),
            "keep_after_promote": bool(getattr(self.cfg, "keep_after_promote", True)),
            "protected_copy_fraction": float(getattr(self.cfg, "protected_copy_fraction", 1.0)
                                             or 0.0),
            "offload_min_priority": float(getattr(self.cfg, "offload_min_priority", 0.0)
                                          or 0.0),
            "queued": {},
            "bytes": 0, "bytes_by_tier": {"hot": 0, "cold": 0, "dup": 0, "unique": 0},
            # t2728: mesma forma do plugin (bytes por nivel + cascata configurada).
            "bytes_by_level": {str(i): 0 for i in range(len(self._levels_shape()))},
            "pending_bytes": 0, "generations": 0,
            # t2749: o gate de fila na forma do nulo (o painel e o alerta leem as mesmas
            # chaves com a flag desligada; `max_inflight` vem da config, que ja' existe).
            "max_inflight": int(getattr(self.cfg, "max_inflight", 0) or 0),
            "inflight": 0, "inflight_peak": 0, "inflight_refusals": 0,
            "pending_peak_bytes": 0,
            "promote_wait": {"n": 0, "p50_s": None, "p95_s": None, "p99_s": None,
                             "max_s": None},
            "promote_copy": {"n": 0, "p50_s": None, "p95_s": None, "p99_s": None,
                             "max_s": None},
            "prefetch_by_trigger": {},
            "prefetch_on_wait": bool(getattr(self.cfg, "prefetch_on_wait", False)),
            "prefetch_wait_s": float(getattr(self.cfg, "prefetch_wait_s", 0.0) or 0.0),
            "max_generation_bytes": 0,
            "quarantined": 0, "failed": 0, "demotions": 0, "promotions": 0,
            "expired": 0, "failures": 0, "priority_refusals": 0,
            "dup_reclaimed_bytes": 0,
            "prefetch": {"requests": 0, "hits": 0, "misses": 0},
            "promote_timeouts": 0,
            # t2728: a cascata (nivel, descidas, piso de espaco livre, custo por nivel).
            "descent_enabled": bool(getattr(self.cfg, "descent_enabled", True)),
            "levels": self._levels_shape(),
            "descents": 0, "descent_bytes": 0, "descent_failures": 0,
            "descent_time_s": 0.0,
            "floor_refusals": 0, "floor_refused_bytes": 0, "write_refusals": 0,
            "costs": {"demote_mbps": {}, "promote_mbps": {}},
            "bytes_by_level": {},
            # t2720: o digest sai da copia e a releitura independente e' opt-in — as tres
            # chaves entram na forma do nulo para o painel nao quebrar ao ligar a flag.
            "verify_digest": bool(getattr(self.cfg, "verify_async", True)),
            "verify_reread": bool(getattr(self.cfg, "verify_reread", False)),
            "reread_mismatches": 0,
            # t2734/P2: o codec do frio entra na forma do nulo pelo mesmo motivo dos
            # outros botoes — o painel nao pode quebrar quando a flag liga.
            "codec": str(getattr(self.cfg, "codec", "none") or "none"),
            "codec_writes": 0, "codec_promotes": 0, "codec_refusals": 0,
            "codec_fallbacks": 0, "codec_bytes_in": 0, "codec_bytes_out": 0,
            # t2735/P2b: estado recorrente (GDN) e blocos protegidos por bloco
            "codec_recurrent": str(getattr(self.cfg, "codec_recurrent", "none") or "none"),
            "codec_recurrent_bytes_in": 0, "codec_recurrent_bytes_out": 0,
            # t2786: o backend do codec NESTE host x o que a config pede. Com o plugin fora do
            # processo o veredito e' o mesmo (a sondagem nao depende do plugin): `enabled: false`
            # -> `desligado`; chave ligada na viva que ainda vai subir -> `ok`/`falta-backend`.
            # E' o que faz o painel/alerta ver o no-op mudo da t2785 §2.4 antes do deploy.
            "codec_backend": _codec_backend.check(self.cfg),
            "codec_no_backend": 0,
            "codec_verbatim_blocks": list(getattr(self.cfg, "codec_verbatim_blocks", ())
                                          or ()),
            # t2738: retencao de checkpoints de contexto no frio (`all` = hoje)
            "codec_checkpoints": str(getattr(self.cfg, "codec_checkpoints", "all") or "all"),
            "codec_checkpoints_dropped": 0, "codec_checkpoint_bytes_dropped": 0,
            # t2741: corte de checkpoints SEM codec e voltas de codec por sessao (forma do
            # nulo: o painel e o alerta leem as mesmas chaves com a flag desligada).
            "trim_writes": 0, "trim_refusals": 0,
            "codec_laps_max": 0, "codec_laps_over_2": 0, "superseded": 0,
            "recovered": False, "last_error": "",
        }
