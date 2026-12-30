"""Contrato v4 por produto, transporte de estado e migracao any-to-any (S8).

`check_v4_compatibility` e' o veredito entre duas pontas; `StateTransport` e' a
interface que o `ParkStateTransport` adapta sobre `ParkOps`; `MigrationMixin` executa
o plano (save na origem, restore no destino, cold fallback so' com contrato).
"""

from __future__ import annotations
import inspect
import logging
import time
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any, Callable, Protocol
from .. import state_contract
from .. import strata as strata_rules
from ..config import ProductContractCfg
from ..units import EndpointFacts, ParkOps
from ..virtual_slots import VirtualSlotRefused
from .layout import blob_provenance, layout_of_facts, note_layout_verdict
from .migrate_econ import econ_note_contract, econ_observe_migration
from .vaultsize import retire_previous
if TYPE_CHECKING:
    from .queue import AdmissionLease
    from .vault import SessionRecord
log = logging.getLogger("pool_proxy.scheduler")
@dataclass(frozen=True)
class ProductContract:
    """Contrato v4 esperado para um produto (27b: q8_0/q4_0; 35b: q8_0/q8_0).

    `state_versions_aceitos` (t2415): versoes nativas aceitas nesta placa/produto. Vazio, vale
    so `state_version` -- a config antiga nao muda de semantica. Na transicao de um fork que
    passou a publicar `state_version 5`, `[4, 5]` deixa as duas versoes conviverem na frota.
    """
    product: str
    family: str = "mainline-v1.0.0+fork"
    kv_layout: str = "upstream-v1.0.0-rotation"
    state_version: int = 4
    state_versions_aceitos: tuple[int, ...] = ()
    cache_type_k: str = "q8_0"
    cache_type_v: str = "q4_0"
    allow_cold_fallback: bool = True
    handoff_max_tokens: int = 0

    def versions(self) -> tuple[int, ...]:
        """Versoes aceitas: a lista da config ou, vazia, a versao nativa declarada."""
        out: list[int] = []
        for value in self.state_versions_aceitos or ():
            if type(value) is int and value >= 1 and value not in out:
                out.append(value)
        if out:
            return tuple(out)
        return (self.state_version,) if type(self.state_version) is int else ()

    def accepts(self, version) -> bool:
        return type(version) is int and version in self.versions()

    def admits(self, facts) -> bool:
        """Estado guardavel: hibrida com contrato publicado (STRSESS, da engine) ou versao do fork."""
        sc = getattr(facts, "state_contract", None) or {}
        if getattr(facts, "engine_kind", "") == "strata":
            return bool(sc.get("family")) and sc.get("state_version") in strata_rules.STRSS_VERSIONS
        return self.accepts(sc.get("state_version"))

@dataclass(frozen=True)
class CompatibilityVerdict:
    """Veredito explicito de compatibilidade v4 entre duas pontas/snapshots."""
    compatible: bool
    reason: str
    # unica pendencia de compatibilidade que resta entre os forks: o contrato exige o MESMO
    # sha256 de GGUF nas duas pontas (pesos diferentes = KV incompativel). Todo o resto
    # (layout, versao de estado, cache type) e incompatibilidade real, nao divida de fork
    pending_fork_compat: bool = False
    pending_detail: str = ""
    # G4a: o estado do draft MTP viaja no MESMO arquivo v4 (o .ckpt e o draft vao anexados ao
    # snapshot e o destino os restaura: `restored the draft state` nos logs). Fica False e
    # documenta que a retomada nao perde o draft; a t2136 presumia o contrario
    mtp_draft_reset_expected: bool = False

def check_v4_compatibility(
    contract: ProductContract,
    source_facts: EndpointFacts | None,
    target_facts: EndpointFacts | None,
    tokens: int,
    target_ctx_fallback: int = 0,
    *,
    identity=None,
) -> CompatibilityVerdict:
    """Valida contrato v4 entre duas pontas.

    Premissas atualizadas pelo G4a (fonte do fork multi-arch) e pelo G4b (router que repassa o
    contrato do filho):

    * o fork multi-arch AMD **anuncia v4** (`mainline-v1.0.0+fork`, `state_version=4`,
      `compat_v2=false`) e o `backend-u` passou a repassar o `state_contract` do filho ativo em
      `/props` e `/slot-operations`; logo uma leitura v2 significa engine legada ou router antigo,
      nao "porte pendente";
    * o estado do draft MTP viaja no snapshot v4;
    * resta **uma** pendencia de compatibilidade entre pontas: GGUF com sha256 diferente (o
      contrato exige o mesmo arquivo nas duas pontas).
    """
    if source_facts is None or target_facts is None:
        return CompatibilityVerdict(
            compatible=False,
            reason="missing_endpoint_facts",
            pending_fork_compat=False,
        )
    if (getattr(source_facts, "engine_kind", "")
            != getattr(target_facts, "engine_kind", "")):
        return CompatibilityVerdict(compatible=False, reason="engine_kind_mismatch")
    strata = getattr(source_facts, "engine_kind", "") == "strata"
    portable_pair = strata and strata_rules.portable_pair(
        source_facts.state_contract, target_facts.state_contract)
    if not portable_pair:
        if not source_facts.gguf_sha256 or not target_facts.gguf_sha256:
            return CompatibilityVerdict(
                compatible=False,
                reason="missing_gguf_sha256",
            )
        if source_facts.gguf_sha256 != target_facts.gguf_sha256:
            return CompatibilityVerdict(
                compatible=False,
                reason="gguf_sha256_mismatch",
                pending_fork_compat=True,
                pending_detail=(
                    "G4b: GGUF diferente entre as pontas (o contrato exige o mesmo sha256; "
                    "unificar o 27B no Swift 1.5 nas tres placas)"
                ),
            )
        if (source_facts.model_path and target_facts.model_path
                and source_facts.model_path != target_facts.model_path):
            return CompatibilityVerdict(
                compatible=False,
                reason="model_path_mismatch",
                pending_detail="G4b: mesmo GGUF montado em caminhos diferentes entre pontas",
            )
    try:
        src_c = state_contract.normalize(source_facts.state_contract)
        dst_c = state_contract.normalize(target_facts.state_contract)
    except state_contract.StateContractError as exc:
        return CompatibilityVerdict(compatible=False, reason=f"invalid_state_contract:{exc}")

    # Hibrida x hibrida: o produto descreve o blob do fork; vale o contrato que as DUAS publicam.
    if strata:
        reason = strata_rules.migration_reason(
            src_c, dst_c,
            same_engine=strata_rules.same_endpoint(source_facts, target_facts))
        if reason:
            return CompatibilityVerdict(compatible=False, reason=reason)
    for side, c in (() if strata else (("source", src_c), ("target", dst_c))):
        if not contract.accepts(c["state_version"]):
            is_v2 = c["state_version"] < 4
            accepted = ",".join(f"v{v}" for v in contract.versions()) or "(sem versao)"
            return CompatibilityVerdict(
                compatible=False,
                reason=f"{side}_fork_state_version_v{c['state_version']}",
                pending_detail=(
                    f"{side}: anuncia state_version={c['state_version']}; aceitos {accepted}"
                    + ("; o fork multi-arch anuncia v4 (G4a) e o backend-u repassa o contrato do "
                       "filho (G4b) — conferir engine/build instalado e a versao do router"
                       if is_v2 else
                       "; configurar `units.handoff.state_versions_aceitos` (t2415) se a engine "
                       "nova for legitima")
                ),
            )
        if (c["family"] != contract.family
                or state_contract.base_layout(c["kv_layout"]) != state_contract.base_layout(contract.kv_layout)):
            return CompatibilityVerdict(
                compatible=False,
                reason=f"{side}_contract_layout_mismatch",
                pending_detail=f"{side}: {c['family']}/{c['kv_layout']}",
            )
        facts = source_facts if side == "source" else target_facts
        if (facts.cache_type_k, facts.cache_type_v) != (contract.cache_type_k, contract.cache_type_v):
            return CompatibilityVerdict(
                compatible=False,
                reason=f"{side}_cache_type_mismatch",
                pending_detail=(
                    f"{side} {facts.cache_type_k}/{facts.cache_type_v} != "
                    f"{contract.cache_type_k}/{contract.cache_type_v}"
                ),
            )

    # F-055/t2405: o identificador derivado do layout do estado tem de ser o MESMO nas duas
    # pontas; e o caso que a t2391 viu passar (mesmo `state_version`/`kv_layout`, bytes
    # incompativeis). Antes de qualquer restore, com motivo proprio.
    # t2597: `identity` e' a identidade do BLOB ja' resolvida (metadado + cabecalho dos bytes),
    # o que cobre o sentido "blob com tag x engine legado" e o blob antigo sem discriminante no
    # metadado; sem ela vale a identidade do contrato lido na origem, como antes.
    if not portable_pair:
        blob = identity if identity is not None else state_contract.layout_identity(src_c)
        layout_ok, layout_why = state_contract.compare_layout(
            blob, state_contract.layout_identity(dst_c))
        if not layout_ok:
            return CompatibilityVerdict(
                compatible=False,
                reason=layout_why,
                pending_detail=(
                    f"source {blob[1] or '(' + blob[0] + ')'} != "
                    f"target {state_contract.layout_of(dst_c) or '(sem id)'}"
                ),
            )

        if state_contract.select(src_c, dst_c, identity=blob) is None:
            return CompatibilityVerdict(
                compatible=False,
                reason="state_contract_unnegotiable",
            )

    if (limit := contract.handoff_max_tokens) and tokens > limit:
        return CompatibilityVerdict(False, f"handoff_max_tokens:{tokens}>{limit}")
    cap = target_facts.ctx_slot or target_ctx_fallback
    if cap and tokens + 1 > cap:
        return CompatibilityVerdict(
            compatible=False,
            reason=f"ctx_insufficient:{tokens + 1}>{cap}",
        )

    return CompatibilityVerdict(
        compatible=True,
        reason="ok",
        # G4a: o draft MTP viaja no snapshot v4 (nao ha retomada fria do draft a esperar)
        mtp_draft_reset_expected=False,
    )

class StateTransport(Protocol):
    """Interface de transporte de estado v4 entre quaisquer placas do parque."""

    async def endpoint_facts(self, backend: str, model: str = "") -> EndpointFacts | None:
        ...

    async def save_v4(
        self, backend: str, slot: int, session_id: str, model: str = "", *, filename: str | None = None
    ) -> tuple[Any, int, float]:
        """Salva KV do slot e devolve ``(state_handle, bytes, elapsed_s)``."""
        ...

    async def restore_v4(
        self, backend: str, slot: int, session_id: str, state: Any, model: str = ""
    ) -> tuple[bool, float]:
        """Restaura ``state_handle`` no slot de destino; devolve ``(ok, elapsed_s)``."""
        ...

    async def erase_slot(self, backend: str, slot: int, model: str = "") -> None:
        ...

class ParkStateTransport:
    """Adaptador de ``StateTransport`` sobre ``ParkOps`` (ou ``UnitRouter.ops``)."""

    def __init__(self, ops: ParkOps, clock: Callable[[], float] = time.monotonic) -> None:
        self.ops = ops
        self.clock = clock

    @staticmethod
    def _supports_kw(fn: Any, name: str) -> bool:
        try:
            sig = inspect.signature(fn)
        except (TypeError, ValueError):
            return False
        if name in sig.parameters:
            return True
        return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())

    async def endpoint_facts(self, backend: str, model: str = "") -> EndpointFacts | None:
        return await self.ops.endpoint_facts(backend, model)

    async def save_v4(
        self, backend: str, slot: int, session_id: str, model: str = "", *, filename: str | None = None
    ) -> tuple[Any, int, float]:
        t0 = self.clock()
        kw: dict[str, Any] = {}
        if self._supports_kw(self.ops.save_state, "slot"): kw["slot"] = slot
        if self._supports_kw(self.ops.save_state, "session_id"): kw["session_id"] = session_id
        if filename and self._supports_kw(self.ops.save_state, "filename"): kw["filename"] = filename
        handle = await self.ops.save_state(backend, model, **kw)
        dt = max(0.0, self.clock() - t0)
        nbytes = 0
        if isinstance(handle, dict):
            handle.setdefault("session_id", session_id)
            handle.setdefault("slot", slot)
            handle.setdefault("origin", backend)
            nbytes = int(handle.get("bytes") or 0)
            if nbytes <= 0:
                nbytes = int(handle.get("tokens", 0) * 1024)
        return handle, nbytes, dt

    def last_save_refusal(self, backend: str, slot: int | None = None) -> str:
        fn = getattr(self.ops, "last_save_refusal", None)
        return fn(backend, slot) if callable(fn) else ""

    async def restore_v4(
        self, backend: str, slot: int, session_id: str, state: Any, model: str = ""
    ) -> tuple[bool, float]:
        t0 = self.clock()
        if isinstance(state, dict):
            owner = state.get("session_id")
            if owner and owner != session_id:
                log.warning("scheduler: restore_v4 recusado por dono divergente (%s != %s)", owner, session_id)
                return False, 0.0
        kw: dict[str, Any] = {}
        if self._supports_kw(self.ops.restore_state, "target_slot"):
            kw["target_slot"] = slot
        if self._supports_kw(self.ops.restore_state, "session_id"):
            kw["session_id"] = session_id
        ok = await self.ops.restore_state(backend, state, model, **kw)
        return bool(ok), max(0.0, self.clock() - t0)

    async def erase_slot(self, backend: str, slot: int, model: str = "") -> None:
        fn = getattr(self.ops, "erase_slot", None)
        if fn is not None:
            await fn(backend, slot, model)



class MigrationTrigger(str, Enum):
    SATURATION = "saturation"
    PRESSURE = "pressure"
    DRAIN = "drain"
    BOARD_DOWN = "board_down"
    SETUP_SWITCH = "setup_switch"
    MANUAL = "manual"
    #: t2616/C11: a placa de afinidade NAO entrega o ctx do pedido (`prompt+max_tokens >
    #: ctx_max`) e outra placa do produto entrega. Antes o pedido esperava
    #: `migration_saturation_wait_s` (5 s) e saia como `saturation` — o turno atrasava e a
    #: metrica mentia sobre a causa. E' migracao quente (o KV viaja) e nao espera.
    CTX_OUTGROWN = "ctx_outgrown"



class MigrationOutcome(str, Enum):
    WARM_V4 = "warm_v4"
    PARKED_V4 = "parked_v4"
    COLD_FALLBACK = "cold_fallback"
    REJECTED = "rejected"
    FAILED = "failed"



class MigrationRejected(RuntimeError):
    """Recusa explicita quando o contrato proibe prefill frio."""



@dataclass(frozen=True)
class MigrationPlan:
    session_id: str
    product: str
    source_board: str | None
    target_board: str | None
    source_slot: int | None
    target_slot: int | None
    tokens: int
    trigger: MigrationTrigger
    mode: str  # warm_v4 | park_v4 | cold_fallback
    compatibility: CompatibilityVerdict
    cold_fallback_reason: str = ""



@dataclass(frozen=True)
class MigrationResult:
    plan: MigrationPlan
    outcome: MigrationOutcome
    save_s: float = 0.0
    transfer_s: float = 0.0
    restore_s: float = 0.0
    total_s: float = 0.0
    bytes_transferred: int = 0
    tokens_migrated: int = 0
    tokens_saved: int = 0
    cold_fallback_reason: str = ""
    error: str = ""



class MigrationMixin:
    """Parte de `GlobalScheduler` que planeja e executa a **migracao any-to-any** (S8).

Contrato v4 por produto, veredito de compatibilidade entre forks, escolha do modo
(warm_v4/park_v4/cold_fallback) e o save/restore com ACK explicito do destino."""

    def contract_for(self, product: str) -> ProductContract:
        h = self.units_cfg.handoff
        pc: ProductContractCfg | None = h.per_product.get(product)
        if pc is not None:
            return ProductContract(
                product=product,
                family=pc.family,
                kv_layout=pc.kv_layout,
                state_version=pc.state_version,
                state_versions_aceitos=tuple(pc.state_versions_aceitos or ()),
                cache_type_k=pc.cache_type_k,
                cache_type_v=pc.cache_type_v,
                allow_cold_fallback=pc.allow_cold_fallback,
                handoff_max_tokens=pc.handoff_max_tokens,
            )
        # Defaults por produto conhecidos no parque (35b usa q8_0/q8_0, 27b usa q8_0/q4_0)
        if product == "35b" and not h.per_product:
            return ProductContract(
                product=product,
                family=h.family,
                kv_layout=h.kv_layout,
                state_version=h.state_version,
                state_versions_aceitos=tuple(h.state_versions_aceitos or ()),
                cache_type_k="q8_0",
                cache_type_v="q8_0",
                allow_cold_fallback=self.cfg.allow_cold_fallback,
            )
        return ProductContract(
            product=product,
            family=h.family,
            kv_layout=h.kv_layout,
            state_version=h.state_version,
            state_versions_aceitos=tuple(h.state_versions_aceitos or ()),
            cache_type_k=h.cache_type_k,
            cache_type_v=h.cache_type_v,
            allow_cold_fallback=self.cfg.allow_cold_fallback,
        )

    async def _facts_for(self, backend: str, model: str = "") -> EndpointFacts | None:
        if self.transport is None:
            return None
        try:
            facts = await self.transport.endpoint_facts(backend, model)
        except Exception as exc:
            log.debug("scheduler: endpoint_facts %s falhou (%s)", backend, type(exc).__name__)
            return None
        if facts is not None:
            econ_note_contract(self, backend, facts)
            self._vault_observe_contract(backend, facts)   # t2921/F-523: identidade vigente
        if facts is not None and facts.engine_epoch:
            b = self.boards.get(backend)
            if b is not None:
                if not b.slotops_epoch:
                    b.slotops_epoch = facts.engine_epoch
                elif facts.engine_epoch != b.slotops_epoch:
                    old_epoch = b.slotops_epoch
                    b.slotops_epoch = facts.engine_epoch
                    await self.park_resident_for_window_epoch(backend, reason="slotops_epoch_changed")  # F-995
                    self.invalidate_board_sessions(
                        backend, reason="slotops_epoch_changed",
                        old_epoch=old_epoch, new_epoch=facts.engine_epoch,
                    )
        return facts

    async def plan_migration(
        self,
        session_id: str,
        target_board: str | None,
        trigger: MigrationTrigger,
        *,
        source_board: str | None = None,
        target_slot: int | None = None,
        allow_cold_fallback: bool | None = None, no_kv_persist: bool = False,
    ) -> MigrationPlan:
        rec = self.vault.get(session_id)
        if rec is None:
            raise MigrationRejected(f"sessao {session_id} desconhecida")
        product = rec.product
        contract = self.contract_for(product)
        allow_cold = contract.allow_cold_fallback if allow_cold_fallback is None else allow_cold_fallback
        src_name = source_board if source_board is not None else rec.board
        src_slot = rec.slot
        tokens = rec.tokens
        stale_fn = getattr(self, "_ckpt_snapshot_stale", None)
        stale_tokens = self._ckpt_snapshot_tokens(rec) if callable(stale_fn) and stale_fn(rec) else tokens
        src_b = self.boards.get(src_name) if src_name else None
        src_slot_valid = (
            src_b is not None and src_slot is not None
            and src_b.slot_sessions.get(src_slot) == session_id
        )
        has_own_snapshot = self._snapshot_belongs_to(rec, session_id)

        if rec.no_kv_persist or no_kv_persist:
            reason = "no_kv_persist"
            if not allow_cold:
                raise MigrationRejected(f"migracao v4 recusada: {reason}")
            return MigrationPlan(
                session_id=session_id, product=product, source_board=src_name,
                target_board=target_board, source_slot=src_slot, target_slot=target_slot,
                tokens=tokens, trigger=trigger, mode="cold_fallback",
                compatibility=CompatibilityVerdict(False, reason),
                cold_fallback_reason=reason,
            )

        # Caminho 1: apenas estacionar no cofre (ex.: troca de setup antes da subida do destino)
        if target_board is None:
            if has_own_snapshot and (src_b is None or not src_b.healthy or not src_slot_valid):
                return MigrationPlan(
                    session_id=session_id, product=product, source_board=src_name,
                    target_board=None, source_slot=src_slot, target_slot=None,
                    tokens=stale_tokens, trigger=trigger, mode="park_v4",
                    compatibility=CompatibilityVerdict(True, "ok"),
                )
            if src_b is None or not src_b.healthy:
                reason = "source_unavailable"
                if not allow_cold:
                    raise MigrationRejected(f"park v4 recusado: {reason}")
                return MigrationPlan(
                    session_id=session_id, product=product, source_board=src_name,
                    target_board=None, source_slot=src_slot, target_slot=None,
                    tokens=tokens, trigger=trigger, mode="cold_fallback",
                    compatibility=CompatibilityVerdict(False, reason),
                    cold_fallback_reason=reason,
                )
            if not src_slot_valid:
                reason = "slot_owner_mismatch"
                if not allow_cold:
                    raise MigrationRejected(f"park v4 recusado: {reason}")
                return MigrationPlan(
                    session_id=session_id, product=product, source_board=src_name,
                    target_board=None, source_slot=src_slot, target_slot=None,
                    tokens=tokens, trigger=trigger, mode="cold_fallback",
                    compatibility=CompatibilityVerdict(False, reason),
                    cold_fallback_reason=reason,
                )
            src_facts = await self._facts_for(src_name, src_b.model)
            if src_facts is not None and contract.admits(src_facts):
                return MigrationPlan(
                    session_id=session_id, product=product, source_board=src_name,
                    target_board=None, source_slot=src_slot, target_slot=None,
                    tokens=tokens, trigger=trigger, mode="park_v4",
                    compatibility=CompatibilityVerdict(True, "ok"),
                )
            reason = "fork_state_version_v2" if src_facts is not None else "missing_endpoint_facts"
            if not allow_cold:
                raise MigrationRejected(f"park v4 recusado: {reason}")
            return MigrationPlan(
                session_id=session_id, product=product, source_board=src_name,
                target_board=None, source_slot=src_slot, target_slot=None,
                tokens=tokens, trigger=trigger, mode="cold_fallback",
                compatibility=CompatibilityVerdict(False, reason, pending_fork_compat=False),
                cold_fallback_reason=reason,
            )

        dst_b = self.boards.get(target_board)
        if dst_b is None:
            raise MigrationRejected(f"placa destino {target_board} ausente")
        if src_name == target_board and not has_own_snapshot:
            raise MigrationRejected("origem e destino identicos")

        # Caminho 2: ja existe snapshot v4 proprio no cofre e origem caiu ou perdeu o slot vivo
        use_vault = has_own_snapshot and (
            src_b is None or not src_b.healthy or trigger == MigrationTrigger.BOARD_DOWN
            or src_name is None or not src_slot_valid
        )
        if use_vault:
            src_facts = rec.v4_facts
            dst_facts = await self._facts_for(target_board, dst_b.model)
            # t2597: quem restaura e' o BLOB do cofre -- a identidade dele (metadado +
            # cabecalho dos bytes) e' que vale contra o destino, nao so' o contrato da origem.
            verdict = check_v4_compatibility(contract, src_facts, dst_facts, stale_tokens, dst_b.ctx_max,
                                             identity=blob_provenance(rec, self.snapshot_dir)[0])
            note_layout_verdict(self, dst_b.backend, verdict, session_id)
            if verdict.compatible:
                return MigrationPlan(
                    session_id=session_id, product=product, source_board=src_name,
                    target_board=target_board, source_slot=src_slot, target_slot=target_slot,
                    tokens=stale_tokens, trigger=trigger, mode="warm_v4",
                    compatibility=verdict,
                )
            if not allow_cold:
                raise MigrationRejected(f"migracao v4 recusada ({verdict.reason})")
            return MigrationPlan(
                session_id=session_id, product=product, source_board=src_name,
                target_board=target_board, source_slot=src_slot, target_slot=target_slot,
                tokens=stale_tokens, trigger=trigger, mode="cold_fallback",
                compatibility=verdict, cold_fallback_reason=verdict.reason,
            )

        # Caminho 3: origem fora sem snapshot previo (queda abrupta) ou slot ja perdido sem cofre
        if src_b is not None and not src_b.healthy:
            reason = "board_down_no_snapshot"
            if not allow_cold:
                raise MigrationRejected(f"migracao v4 impossivel: {reason}")
            return MigrationPlan(
                session_id=session_id, product=product, source_board=src_name,
                target_board=target_board, source_slot=src_slot, target_slot=target_slot,
                tokens=tokens, trigger=trigger, mode="cold_fallback",
                compatibility=CompatibilityVerdict(False, reason),
                cold_fallback_reason=reason,
            )
        if not src_slot_valid:
            reason = "slot_owner_mismatch"
            if not allow_cold:
                raise MigrationRejected(f"migracao v4 recusada: {reason}")
            return MigrationPlan(
                session_id=session_id, product=product, source_board=src_name,
                target_board=target_board, source_slot=src_slot, target_slot=target_slot,
                tokens=tokens, trigger=trigger, mode="cold_fallback",
                compatibility=CompatibilityVerdict(False, reason),
                cold_fallback_reason=reason,
            )

        # Caminho 4: any-to-any ao vivo (save v4 na origem -> restore v4 no destino)
        src_facts = await self._facts_for(src_b.backend, src_b.model)
        dst_facts = await self._facts_for(dst_b.backend, dst_b.model)
        verdict = check_v4_compatibility(contract, src_facts, dst_facts, tokens, dst_b.ctx_max)
        note_layout_verdict(self, dst_b.backend, verdict, session_id)
        if verdict.compatible:
            return MigrationPlan(
                session_id=session_id, product=product, source_board=src_b.backend,
                target_board=dst_b.backend, source_slot=src_slot, target_slot=target_slot,
                tokens=tokens, trigger=trigger, mode="warm_v4",
                compatibility=verdict,
            )
        if not allow_cold:
            raise MigrationRejected(f"migracao v4 recusada ({verdict.reason})")
        return MigrationPlan(
            session_id=session_id, product=product, source_board=src_b.backend,
            target_board=dst_b.backend, source_slot=src_slot, target_slot=target_slot,
            tokens=tokens, trigger=trigger, mode="cold_fallback",
            compatibility=verdict, cold_fallback_reason=verdict.reason,
        )

    async def execute_migration(self, plan: MigrationPlan, *, record_now: bool = True,
                                no_kv_persist: bool = False) -> MigrationResult:
        t0 = self.clock()
        rec = self.vault.get(plan.session_id)
        if rec is None:
            res = MigrationResult(
                plan=plan, outcome=MigrationOutcome.FAILED,
                error="session_missing", total_s=max(0.0, self.clock() - t0),
            )
            self._record_migration(res)
            return res
        if record_now:
            # LRU do cofre: usar o snapshot (salvar de novo ou restaurar) conta como acesso.
            rec.last_active_at = self.clock()
        # t2155: sessao em migracao ativa nunca e despejada pelo TTL/LRU do cofre.
        self._migrating_session = plan.session_id
        try:
            return await self._execute_migration(plan, rec, t0, record_now=record_now, no_kv_persist=no_kv_persist)
        finally:
            if self._migrating_session == plan.session_id:
                self._migrating_session = None

    async def _execute_migration(
        self, plan: MigrationPlan, rec: SessionRecord, t0: float, *, record_now: bool = True, no_kv_persist: bool = False,
    ) -> MigrationResult:
        # t2605: park the destination owner even on a cold fallback; never overwrite it.
        if self.virt.enabled and plan.target_board and plan.target_slot is not None:
            dst_board = self.boards.get(plan.target_board)
            if dst_board is not None:
                await self._park_slot_for(dst_board, plan.target_slot, plan.session_id)
        if plan.mode == "cold_fallback":
            # Atualiza o vinculo logico sem perder a sessao; so limpa o slot de origem se ainda for da sessao!
            if plan.source_board and plan.source_board in self.boards and plan.source_slot is not None:
                sb = self.boards[plan.source_board]
                if sb.slot_sessions.get(plan.source_slot) == plan.session_id:
                    sb.clear_slot(plan.source_slot)
            rec.board = plan.target_board
            rec.slot = plan.target_slot
            rec.v4_snapshot = None
            rec.v4_owner = ""
            rec.cold_fallback_reason = plan.cold_fallback_reason
            if plan.target_board and plan.target_board in self.boards and plan.target_slot is not None:
                self._bind_slot_owner(self.boards[plan.target_board], plan.target_slot, plan.session_id, 0)
            elif self.virt.applies(plan.source_board or "", plan.product):
                self.virt.forget(plan.session_id)
            res = MigrationResult(
                plan=plan, outcome=MigrationOutcome.COLD_FALLBACK,
                total_s=max(0.0, self.clock() - t0),
                tokens_migrated=0, tokens_saved=0,
                cold_fallback_reason=plan.cold_fallback_reason,
            )
            self._record_migration(res)
            return res

        if rec.no_kv_persist or no_kv_persist:
            res = MigrationResult(
                plan=plan, outcome=MigrationOutcome.COLD_FALLBACK,
                total_s=max(0.0, self.clock() - t0),
                cold_fallback_reason="no_kv_persist",
            )
            self._record_migration(res)
            return res

        if self.transport is None:
            res = MigrationResult(
                plan=plan, outcome=MigrationOutcome.FAILED,
                error="no_transport", total_s=max(0.0, self.clock() - t0),
            )
            self._record_migration(res)
            return res

        # t2503/F-298: sessao demovida para o tier frio volta ao tmpfs antes da migracao
        # (o transporte le um `unit-*.bin` do diretorio quente). Falha = cai no prefill.
        if isinstance(getattr(rec, "v4_cold", None), dict) and rec.v4_snapshot is None:
            await self._vault_promote(rec)

        save_s, transfer_s, restore_s = 0.0, 0.0, 0.0
        has_own = self._snapshot_belongs_to(rec, plan.session_id)
        source = self.boards.get(plan.source_board)
        virtual_source = source and self.virt.applies(source.backend, plan.product)
        stale = bool(getattr(self, "_ckpt_snapshot_stale", lambda _r: False)(rec))
        live_source = (source is not None and source.healthy and plan.source_slot is not None
                       and source.slot_sessions.get(plan.source_slot) == plan.session_id)
        if live_source and ((virtual_source and plan.trigger != MigrationTrigger.BOARD_DOWN)
                            or stale):
            has_own = False       # o KV vivo vence copia velha
        nbytes = rec.v4_bytes if has_own else 0
        state_handle = rec.v4_snapshot if has_own else None
        src_facts = rec.v4_facts if has_own else None
        if virtual_source and not has_own and not self._vault_space_ok(
                self.virt.reclaim_bytes(0, plan.tokens, plan.product)):
            raise VirtualSlotRefused("no_space")

        try:
            # Precisa salvar da origem se nao veio pronto do cofre (ou se e park_v4)
            need_save = (plan.mode == "park_v4" and state_handle is None) or (
                state_handle is None and plan.source_board is not None
            )
            if need_save and plan.source_board is not None:
                src_b = self.boards.get(plan.source_board)
                src_slot = plan.source_slot
                if src_b is None or src_slot is None or src_b.slot_sessions.get(src_slot) != plan.session_id:
                    raise RuntimeError("slot_owner_mismatch")
                src_model = src_b.model
                self._ckpt_cancel_session(plan.session_id, "invalid")
                state_handle, nbytes, save_s = await self.transport.save_v4(
                    plan.source_board, src_slot, plan.session_id, src_model,
                )
                if state_handle is None:
                    raise RuntimeError("save_v4_returned_none")
                # Revalida dono do cofre apos save
                if isinstance(state_handle, dict):
                    snap_owner = state_handle.get("session_id")
                    if snap_owner and snap_owner != plan.session_id:
                        raise RuntimeError("vault_owner_mismatch")
                src_facts = await self._facts_for(plan.source_board, src_model) or src_facts
                if virtual_source or stale:
                    retire_previous(self, rec, state_handle)
                    self._vault_note_origin(rec, plan.source_board, plan.product, src_facts)
                rec.v4_snapshot = state_handle
                rec.v4_owner = plan.session_id
                rec.v4_facts = src_facts
                # t2597: o layout do blob recem-salvo vem do engine de origem
                rec.v4_layout = layout_of_facts(src_facts)
                rec.v4_bytes = nbytes
                if self._ckpt_defer_on(): rec.v4_stale, rec.v4_snapshot_tokens = False, int(plan.tokens or 0)
                # Ordem: nao limpar a origem aqui; no warm_v4 ela so e liberada APOS o ACK do destino!

            if plan.mode == "park_v4":
                if plan.source_board and plan.source_board in self.boards and plan.source_slot is not None:
                    sb = self.boards[plan.source_board]
                    if sb.slot_sessions.get(plan.source_slot) == plan.session_id:
                        sb.clear_slot(plan.source_slot)
                rec.board = None
                rec.slot = None
                if self.virt.applies(plan.source_board or "", plan.product):
                    self.virt.mark_parked(plan.session_id, int(nbytes or 0),
                                          int(plan.tokens or 0), now=self.clock())
                res = MigrationResult(
                    plan=plan, outcome=MigrationOutcome.PARKED_V4,
                    save_s=save_s, total_s=max(0.0, self.clock() - t0),
                    bytes_transferred=nbytes, tokens_migrated=plan.tokens,
                    tokens_saved=0,
                )
                self._record_migration(res)
                return res

            # Restaurar no destino (antes de liberar o slot na origem)
            assert plan.target_board is not None
            dst_b = self.boards[plan.target_board]
            dst_slot = plan.target_slot if plan.target_slot is not None else (
                dst_b.pick_slot_for(plan.session_id) or 0
            )
            if state_handle is None:
                raise RuntimeError("missing_state_handle")
            # Explicit targets were parked before the source save above.
            if plan.target_slot is None and self.virt.enabled:
                await self._park_slot_for(dst_b, dst_slot, plan.session_id)
            t_tr = self.clock()
            ok, restore_s = await self.transport.restore_v4(
                dst_b.backend, dst_slot, plan.session_id, state_handle, dst_b.model,
            )
            transfer_s = max(0.0, (self.clock() - t_tr) - restore_s)
            if not ok:
                raise RuntimeError("restore_v4_failed")

            # ACK do destino confirmado: agora sim libera o slot de origem (se ainda for da sessao)
            if plan.source_board and plan.source_board in self.boards and plan.source_slot is not None:
                sb = self.boards[plan.source_board]
                if (plan.source_board != dst_b.backend or plan.source_slot != dst_slot) and sb.slot_sessions.get(plan.source_slot) == plan.session_id:
                    sb.clear_slot(plan.source_slot)
            if self.virt.applies(dst_b.backend, plan.product):
                self.virt.note_restore(plan.session_id, nbytes, restore_s)
                if self.metrics is not None:
                    self.metrics._safe(self.metrics.scheduler_virtual_restore,
                                       dst_b.backend, "ok")
            self._bind_slot_owner(dst_b, dst_slot, plan.session_id, plan.tokens)
            rec.board = dst_b.backend
            rec.slot = dst_slot
            rec.cold_fallback_reason = ""
            getattr(self, "_ckpt_after_restore", lambda *a: None)(rec, plan.tokens)
            res = MigrationResult(
                plan=plan, outcome=MigrationOutcome.WARM_V4,
                save_s=save_s, transfer_s=transfer_s, restore_s=restore_s,
                total_s=max(0.0, self.clock() - t0),
                bytes_transferred=nbytes,
                tokens_migrated=plan.tokens,
                tokens_saved=plan.tokens,
            )
            if record_now:
                self._record_migration(res)
            return res
        except Exception as exc:
            contract = self.contract_for(plan.product)
            if contract.allow_cold_fallback:
                rec.board = plan.target_board
                rec.slot = plan.target_slot
                rec.cold_fallback_reason = f"migration_error:{exc}"
                if plan.target_board and plan.target_board in self.boards and plan.target_slot is not None:
                    self._bind_slot_owner(self.boards[plan.target_board], plan.target_slot, plan.session_id, 0)
                res = MigrationResult(
                    plan=plan, outcome=MigrationOutcome.COLD_FALLBACK,
                    save_s=save_s, transfer_s=transfer_s, restore_s=restore_s,
                    total_s=max(0.0, self.clock() - t0),
                    cold_fallback_reason=rec.cold_fallback_reason, error=str(exc),
                )
            else:
                res = MigrationResult(
                    plan=plan, outcome=MigrationOutcome.FAILED,
                    save_s=save_s, transfer_s=transfer_s, restore_s=restore_s,
                    total_s=max(0.0, self.clock() - t0), error=str(exc),
                )
            self._record_migration(res)
            return res

    def _record_migration(self, res: MigrationResult) -> None:
        self.migration_history.append(res)
        econ_observe_migration(self, res)
        # t2605: marca de origem para a proxima adocao de posse explicar a divergencia.
        if self.virt.enabled:
            plan = res.plan
            self.virt.note_origin(
                "migracao", backend=str(plan.target_board or plan.source_board or ""),
                session_id=plan.session_id,
                detail=(f"{res.outcome.value} "
                        f"{plan.source_board or '-'}/{(plan.source_slot if plan.source_slot is not None else '-')}"
                        f"->{plan.target_board or '-'}/{(plan.target_slot if plan.target_slot is not None else '-')}"),
                now=self.clock())
            if plan.target_board and plan.source_board \
                    and plan.target_board != plan.source_board:
                self.virt.note_origin("migracao-saida", backend=plan.source_board,
                                      session_id=plan.session_id,
                                      detail=f"{res.outcome.value}", now=self.clock())
        if self.metrics is not None:
            self.metrics._safe(
                self.metrics.scheduler_migration,
                res.plan.trigger.value, res.outcome.value,
                res.total_s, res.tokens_saved, res.cold_fallback_reason,
            )
        # t2616/C12: a sessao que perdeu o KV vai PAGAR prefill frio no proximo turno. Marca-la
        # aqui e' o que permite medir o custo em segundos (e nao so' contar o evento).
        if res.outcome == MigrationOutcome.COLD_FALLBACK:
            self.note_cold_lost(res.plan.session_id,
                                backend=str(res.plan.target_board or res.plan.source_board or ""),
                                product=str(res.plan.product or ""),
                                reason=str(res.cold_fallback_reason or "cold_fallback"))

    def confirm_migration(
        self,
        lease: AdmissionLease,
        cache_n: int | None,
        *,
        ok: bool = True,
    ) -> MigrationResult | None:
        """Confirma migracao WARM_V4 pendente somente quando ``cache_n`` do destino comprova reuso (F9)."""
        pending = self._pending_migrations.pop(lease.request_id, None)
        if pending is None:
            return lease.migration_result
        ok_reuse = ok and cache_n is not None and int(cache_n) > 0
        saved = (min(pending.plan.tokens, int(cache_n)) if pending.plan.tokens > 0
                 else int(cache_n)) if ok_reuse else 0
        reason = "" if ok_reuse else (
            "cache_n_zero" if cache_n == 0 else ("cache_n_missing" if ok else "forward_failed"))
        confirmed = MigrationResult(
            plan=pending.plan,
            outcome=MigrationOutcome.WARM_V4 if ok_reuse else MigrationOutcome.COLD_FALLBACK,
            save_s=pending.save_s, transfer_s=pending.transfer_s, restore_s=pending.restore_s,
            total_s=pending.total_s, bytes_transferred=pending.bytes_transferred,
            tokens_migrated=pending.tokens_migrated if ok_reuse else 0,
            tokens_saved=saved,
            cold_fallback_reason=reason,
        )
        lease.cache_reuse_tokens = saved
        lease.cold_fallback_reason = reason
        lease.migration_result = confirmed
        self._record_migration(confirmed)
        return confirmed
