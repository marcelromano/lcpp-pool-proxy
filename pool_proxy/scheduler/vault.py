"""Cofre de snapshots v4 e sessoes (RESTRUCTURE §4 S6).

`SessionRecord`/`SessionVault` sao o indice; `VaultMixin` mantem a posse, o ciclo
TTL/LRU/teto do tmpfs, a poda de orfaos e a residencia por sessao. O subsistema de KV
tiers nao e' tocado aqui (plugin em onda propria).
"""

from __future__ import annotations

import asyncio
import logging
import time

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from typing import TYPE_CHECKING

from ..kv import snapshot as snaps
from . import vaultsize
from ..units import EndpointFacts
from .layout import layout_of_facts
from ..virtual_slots import ABSENT, VirtualSlotRefused, slot_tokens
from .boards import BoardState

if TYPE_CHECKING:
    from .queue import AdmissionLease

log = logging.getLogger("pool_proxy.scheduler")


@dataclass
class SessionRecord:
    """Estado logico + ultimo snapshot v4 conhecido de uma sessao."""
    session_id: str
    product: str
    board: str | None = None
    slot: int | None = None
    tokens: int = 0
    prefix_tokens: int = 0
    last_active_at: float = 0.0
    v4_snapshot: Any = None
    v4_owner: str = ""
    v4_facts: EndpointFacts | None = None
    v4_bytes: int = 0
    #: t2597: identidade do layout do blob gravado (`state_layout` do engine que salvou,
    #: "" quando ele nao publica discriminante). Persistida no indice duravel e confrontada
    #: com o destino ANTES do POST de restore (comparacao simetrica).
    v4_layout: str = ""
    #: t2653/F-523: procedencia do blob (`backend`/`product`/`family`/`state_version`). O
    #: `board` fica `None` quando a sessao e' estacionada, entao sem isto o cofre nao sabia de
    #: QUAL placa era o arquivo — e o `/pool/vault/purge` nao teria como filtrar por backend.
    v4_origin: dict = field(default_factory=dict)
    #: t2503/F-298: referencia da copia no tier frio quando o snapshot foi demovido
    #: (`None` = nao ha' copia fria). Com `v4_snapshot` tambem `None`, a sessao vive no
    #: frio; a promocao devolve o handle para o `v4_snapshot` antes do restore.
    v4_cold: Any = None
    v4_codec_laps: int = 0        # t2741: voltas de codec que o estado ja' pagou
    cold_fallback_reason: str = ""
    dispatch_count: int = 0
    no_kv_persist: bool = False



class SessionVault:
    """Indice em memoria das sessoes ativas e seus snapshots v4."""

    def __init__(self) -> None:
        self.records: dict[str, SessionRecord] = {}

    def get(self, session_id: str) -> SessionRecord | None:
        return self.records.get(session_id)

    def ensure(self, session_id: str, product: str, now: float = 0.0) -> SessionRecord:
        rec = self.records.get(session_id)
        if rec is None:
            rec = SessionRecord(session_id=session_id, product=product, last_active_at=now)
            self.records[session_id] = rec
        return rec

    def sessions_on(self, backend: str) -> list[SessionRecord]:
        return [r for r in self.records.values() if r.board == backend]

    def drop(self, session_id: str) -> None:
        """Remove a sessao do indice (TTL do cofre; nao toca em KV residente)."""
        self.records.pop(session_id, None)

    def snapshotted(self) -> list[SessionRecord]:
        return [r for r in self.records.values() if r.v4_snapshot is not None]



class VaultMixin:
    """Parte de `GlobalScheduler` dona do **cofre de snapshots v4** e das sessoes (S6).

Indice `SessionVault`, posse de slot, despejo/despejo-para-o-cofre, TTL/LRU/teto em
bytes, poda de orfaos e a tabela de residencia (`vram|host|absent`) alimentada pela
politica de slots virtuais (G4b)."""

    def _bind_slot_owner(self, board: BoardState, slot: int, session_id: str, tokens: int) -> None:
        """Atualiza posse; o cofre conserva a localizacao historica para restore."""
        previous = board.slot_sessions.get(slot)
        if previous is not None and previous != session_id:
            log.info("scheduler: idle LRU eviction backend=%s slot=%s session=%s replacement=%s",
                     board.backend, slot, previous, session_id)
        board.mark_slot_used(slot, session_id, tokens)
        # t2314: `applies` respeita o escopo do canario (`backends`/`products`).
        if self.virt.applies(board.backend, board.product):
            self.virt.note_request(session_id, now=self.clock())
            rec = self.vault.get(session_id)
            self.virt.mark_resident(
                session_id, board.backend, slot, tokens,
                nbytes=int(getattr(rec, "v4_bytes", 0) or 0) if rec is not None else 0,
                movable=not bool(getattr(rec, "no_kv_persist", False)),
            )

    def mark_session_private(self, session_id: str) -> None:
        rec = self.vault.get(session_id)
        if rec is not None:
            rec.no_kv_persist = True
            rec.v4_snapshot = None
            rec.v4_owner = ""
            rec.v4_facts = None
            rec.v4_layout = ""
            rec.v4_bytes = 0
        # t2503/F-298: privacidade vale para o **disco**: uma copia fria que ja' existia e'
        # apagada na hora e o indice duravel esquece a sessao (sem isso o prune acharia
        # dono e o KV privado ficaria em `/kvslots-cold`).
        cold = getattr(self, "vault_cold", None)
        if cold is not None and cold.active():
            if rec is not None and isinstance(rec.v4_cold, dict):
                cold.drop(rec.v4_cold)
            cold.drop_session(session_id)
            if rec is not None:
                rec.v4_cold = None
        self._vault_index_del(session_id)

    def _snapshot_belongs_to(self, rec: SessionRecord, session_id: str) -> bool:
        if rec.v4_snapshot is None:
            return False
        if rec.v4_owner and rec.v4_owner != session_id:
            return False
        if isinstance(rec.v4_snapshot, dict):
            snap_sid = rec.v4_snapshot.get("session_id")
            if snap_sid and snap_sid != session_id:
                return False
        return True

    def virtual_residency(self, session_id: str | None) -> str:
        """Residencia da sessao na tabela virtual (`vram|host|absent`) — t2401 item 1.

        Flag desligada = `absent`: nenhuma sessao tem residencia virtual (a tabela so e'
        mantida com a flag ligada); o request-log registra o valor na admissao.
        """
        if not session_id or not self.virt.enabled:
            return ABSENT
        return self.virt.residency(session_id)

    def canary_counters(self) -> dict:
        """Contadores que provam que o canario G4b **trabalhou** (t2401 item 3).

        `parks`/`restores`/`park_failures`/`refused` — ver `pool_proxy.canary`.
        """
        stats = self.virt.stats
        return {"parks": int(stats.parks), "restores": int(stats.restores),
                "park_failures": int(stats.park_failures),
                "refused": int(sum(stats.refused.values()))}

    def virt_counters(self) -> dict:
        """Retrato dos contadores de `virtual_slots` para o `CounterStore` (t2401 item 2)."""
        stats = self.virt.stats
        return {
            "evictions": int(stats.evictions), "parks": int(stats.parks),
            "park_failures": int(stats.park_failures), "restores": int(stats.restores),
            "restore_bytes": int(stats.restore_bytes),
            "restore_s": float(stats.restore_s), "reconciled": int(stats.reconciled),
            "refused": dict(sorted(stats.refused.items())),
        }

    def restore_virt_counters(self, data: dict | None) -> int:
        """Soma o retrato do processo anterior nos contadores de `virtual_slots` (restart)."""
        if not isinstance(data, dict):
            return 0
        stats = self.virt.stats
        restored = 0

        def _add(attr: str, raw) -> None:
            nonlocal restored
            try:
                n = int(raw or 0)
            except (TypeError, ValueError):
                return
            if n <= 0:
                return
            setattr(stats, attr, int(getattr(stats, attr, 0) or 0) + n)
            restored += 1

        for attr in ("evictions", "parks", "park_failures", "restores", "restore_bytes",
                     "reconciled"):
            _add(attr, data.get(attr))
        try:
            restore_s = float(data.get("restore_s") or 0.0)
        except (TypeError, ValueError):
            restore_s = 0.0
        if restore_s > 0:
            stats.restore_s = float(stats.restore_s or 0.0) + restore_s
            restored += 1
        for reason, raw in dict(data.get("refused") or {}).items():
            try:
                n = int(raw or 0)
            except (TypeError, ValueError):
                continue
            if n > 0:
                stats.refused[str(reason)] = stats.refused.get(str(reason), 0) + n
                restored += 1
        return restored

    async def slot_view(self, backend: str, model: str = "") -> list[dict] | None:
        """`/slots` do backend pela loja de slot-operations do parque (t2395).

        `None` = sem leitura confiavel (sem store, backend sob fence, engine mudo): a
        reconciliacao nunca age por duvida. Leitura pura, nao cria operacao de slot.

        t2446/F-148: a leitura tem prazo (`virtual_slots.reconcile_timeout_s`). Backend que
        aceita a conexao e nunca responde (engine carregando, LXC parado sem RST) prendia o
        `await` sem teto — e a reconciliacao do boot roda **antes** de o pool ficar pronto,
        entao um `/slots` mudo segurava a subida inteira. Estourar o prazo e' o mesmo que
        "nao sei": `None`, placa pendente, nova tentativa no laco de saude.
        """
        ops = getattr(self.unit_router, "ops", None)
        store = getattr(ops, "store", None)
        fn = getattr(store, "slot_view", None)
        if fn is None:
            return None
        limite = float(getattr(getattr(self.virt, "cfg", None),
                             "reconcile_timeout_s", 0.0) or 0.0)
        try:
            if limite > 0:
                async with asyncio.timeout(limite):
                    return await fn(backend, model)
            return await fn(backend, model)
        except (asyncio.TimeoutError, TimeoutError):
            # t2460/F-152: duas formas da mesma verdade — o dicionario local (bancada/stub,
            # lido pelo `/stats`) e o contador do `Metrics`, **persistido** (t2401), que vira
            # a serie `pool_virtual_slots_view_timeout_total{backend}`. O incremento fica
            # aqui (e nao num metodo auxiliar) porque o `slot_view` tambem roda sobre um
            # stub de teste que so' tem `_virt_view_timeouts`.
            self._virt_view_timeouts[backend] = self._virt_view_timeouts.get(backend, 0) + 1
            metrics = getattr(self, "metrics", None)
            if metrics is not None:
                metrics._safe(metrics.virtual_view_timeout, backend)
            log.warning("scheduler: /slots de %s nao respondeu em %.1fs na reconciliacao "
                        "(t2446); a placa fica pendente", backend, limite)
            return None
        except Exception as exc:      # noqa: BLE001 - reconciliacao e' observacao
            log.info("scheduler: /slots de %s indisponivel na reconciliacao (%s)",
                     backend, type(exc).__name__)
            return None

    def virt_view_timeouts(self) -> dict[str, int]:
        """Leituras de `/slots` estouradas, por placa (t2460/F-152).

        Fonte unica e' o contador persistido do `Metrics` quando existe (sobrevive ao
        restart e e' o mesmo numero do Prometheus); sem `Metrics` (stub/bancada) vale o
        dicionario local, que e' o que os testes de unidade montam.
        """
        metrics = getattr(self, "metrics", None)
        origem = getattr(metrics, "virtual_view_timeouts", None) if metrics is not None else None
        dados = origem if isinstance(origem, dict) else self._virt_view_timeouts
        return dict(sorted(dados.items()))

    def virt_reconcile_scope(self) -> set[str]:
        """Placas que a reconciliacao teria de conferir (t2446/F-148).

        Usado quando o boot desiste por prazo: o que nao foi lido nao pode ser dado como
        conferido, entao **todas** entram como pendentes para o laco de saude repetir.
        """
        if not self.virt.enabled:
            return set()
        return {name for name, board in self.boards.items()
                if self.virt.applies(board.backend, board.product)}

    def virt_reconcile_unread(self) -> set[str]:
        """Placas sem leitura confiavel de `/slots` na ultima reconciliacao (t2409)."""
        return set(self._virt_reconcile_unread)

    def virt_boot_pending(self) -> set[str]:
        """Placas com a reconciliacao do **boot** ainda pendente (t2409/t2413).

        O `App` e' quem retoma (no primeiro sample de saude bom); o conjunto mora aqui
        para aparecer no `snapshot()["virtual_slots"]` e na gauge
        `pool_virtual_reconcile_pending{backend}` sem uma segunda fonte de verdade.
        """
        return set(self._virt_boot_pending)

    def set_virt_boot_pending(self, backends) -> set[str]:
        """Troca o conjunto da pendencia do boot e publica a gauge (t2413 item 2)."""
        novo = {str(b) for b in (backends or ()) if str(b)}
        if novo != self._virt_boot_pending:
            self._virt_boot_pending = novo
        self._publish_board_metrics()
        return set(novo)

    def virt_reconcile_pending(self) -> set[str]:
        """Uniao do que esta pendente de reconciliacao (epoch + boot + `/slots` ilegivel).

        E' o numero que a gauge `pool_virtual_reconcile_pending{backend}` publica: qualquer
        uma das tres origens significa "a tabela de sessoes virtuais desta placa ainda nao
        foi conferida contra o `/slots`".
        """
        return set(self._virt_reconcile_pending) | set(self._virt_reconcile_unread) \
            | set(self._virt_boot_pending)

    async def reconcile_virtual_sessions(self, backend: str = "", backends=None) -> int:
        """Reconcilia `sessions_state` com o `/slots` depois de epoch/setup (t2395).

        Sem isso sobra **sessao `vram` fantasma**: a t2393 §5.2 viu 3 sessoes `vram`
        (duas com `tokens: 0`) num board com 0 slots ocupados depois de a engine
        reiniciar — o mesmo estado sem tarefa que fez o `save()` do despejo falhar
        (BUG-1). Aqui a tabela de posse e' confrontada com a ocupacao real do KV e com
        o dono do slot no board; quem nao confere vira `absent` com log.

        t2460/F-151: as placas sao reconciliadas **em paralelo** (uma leitura de `/slots`
        por placa, `asyncio.gather`), entao o tempo da reconciliacao e' ~1 x
        `reconcile_timeout_s` e nao N x — a soma das leituras mudas comia o
        `boot_timeout_s` e marcava pendente placa que nem tinha sido tentada. Cada placa
        mexe so' nas **suas** sessoes (`VirtualSlots.reconcile` filtra por `backend`), a
        tabela compartilhada nao e' desempatada por corrotina; `reconcile_parallel: false`
        volta ao laco sequencial (rollback).

        Devolve quantas sessoes foram corrigidas. Flag OFF ou sem `/slots` = 0.

        t2471/F-197: `backends=[...]` reconcilia VARIAS placas numa chamada (o filtro que
        faltava para o laco de saude). Sem ele o chamador tinha de chamar o metodo uma vez por
        placa — e cada chamada zera `_virt_reconcile_unread`, entao nao dava para disparar
        varias leituras concorrentes por fora. Lista vazia = nada a fazer (0).
        """
        if not self.virt.enabled:
            self._virt_reconcile_unread = set()
            self._publish_board_metrics()
            return 0
        self._virt_reconcile_unread = set()
        alvo = None if backends is None else {str(n) for n in backends if str(n)}
        if alvo is None and backend:
            alvo = {str(backend)}
        if alvo is not None and not alvo:
            self._publish_board_metrics()
            return 0
        alvos = [(name, board) for name, board in list(self.boards.items())
                 if (alvo is None or name in alvo)
                 and self.virt.applies(board.backend, board.product)]
        paralelo = bool(getattr(getattr(self.virt, "cfg", None), "reconcile_parallel", True))
        fixed = 0
        if paralelo and len(alvos) > 1:
            # `return_exceptions=True`: todas as placas terminam (uma falha nao cancela as
            # outras) e a primeira excecao e' relancada depois, como no laco sequencial.
            resultados = await asyncio.gather(
                *(self._reconcile_virtual_board(name, board) for name, board in alvos),
                return_exceptions=True)
            falhas = []
            for (name, _board), res in zip(alvos, resultados):
                if isinstance(res, BaseException):
                    log.error("scheduler: reconciliacao das sessoes virtuais falhou em %s (%s)",
                              name, type(res).__name__)
                    falhas.append(res)
                else:
                    fixed += int(res or 0)
            if falhas:
                raise falhas[0]
        else:
            for name, board in alvos:
                fixed += await self._reconcile_virtual_board(name, board)
        # t2413 item 2: o gauge de pendencia acompanha a reconciliacao (nao so a saude).
        self._publish_board_metrics()
        return fixed

    async def _reconcile_virtual_board(self, name: str, board: BoardState) -> int:
        """Reconcilia UMA placa (t2395; paralelizavel na t2460/F-151). Devolve #rebaixadas.

        t2605: adocao (posse que o board exerce + `tokens > 0` no `/slots`) nao entra nessa
        contagem — ela soma em `virt.stats.adopted`, junto com a adocao da admissao.
        """
        slots = await self.slot_view(name, board.model)
        if not slots:
            # t2409: "nao sei" (None/vazio = engine subindo ou sem /slots) fica registrado;
            # o chamador decide quando tentar de novo (boot -> primeiro sample de saude bom).
            self._virt_reconcile_unread.add(name)
            log.info("scheduler: /slots de %s ilegivel; reconciliacao das sessoes virtuais "
                     "fica pendente", name)
            return 0
        occupied: dict[int, int] = {}
        for s in slots:
            if not isinstance(s, dict):
                continue
            try:
                sid = int(s.get("id", -1))
            except (TypeError, ValueError):
                continue
            if sid < 0:
                continue
            occupied[sid] = slot_tokens(s)[0]
        owners = {int(k): v for k, v in board.slot_sessions.items() if v}
        # t2605: a posse que o board EXERCE e o `/slots` confirma (`tokens > 0`) e' adotada
        # antes do rebaixamento — antes so' havia `vram -> absent`, entao a divergencia
        # sobrevivia a cada reconciliacao e o pedido novo pagava adocao + save.
        self._adopt_board_owners(board, occupied)
        gone = self.virt.reconcile(name, slots_total=board.slots_total,
                                   occupied=occupied, owners=owners)
        self.virt.note_origin("reconcile", backend=name,
                              detail=f"{len(occupied)} slots, {len(gone)} rebaixada(s)",
                              now=self.clock())
        if not gone:
            return 0
        if self.metrics is not None:
            self.metrics._safe(self.metrics.scheduler_virtual_reconcile, name, len(gone))
        log.warning("scheduler: reconciliacao de sessoes virtuais em %s corrigiu %d "
                    "sessao(oes) fantasma (%s)", name, len(gone), ",".join(gone))
        return len(gone)

    async def _reconcile_pending_virtual(self) -> None:
        """Epoch mudou (t2395): roda a reconciliacao das placas marcadas."""
        for backend in sorted(self._virt_reconcile_pending):
            self._virt_reconcile_pending.discard(backend)
            try:
                await self.reconcile_virtual_sessions(backend)
            except Exception:         # noqa: BLE001 - observacao nao derruba o despacho
                log.exception("scheduler: reconciliacao das sessoes virtuais falhou em %s",
                              backend)

    def _virt_busy_sessions(self, board: BoardState, exclude_slot: int | None = None,
                            ) -> tuple[set[str], set[str]]:
        """Sessoes que a politica NAO pode despejar: slot em uso e lease em voo.

        `exclude_slot` e o slot que a admissao acabou de reservar para a sessao que esta
        ENTRANDO: ele ja esta em `slot_busy`, mas o dono antigo dele e justamente a vitima.
        """
        busy = {sid for s in board.slot_busy if s != exclude_slot
                for sid in [board.slot_sessions.get(s)] if sid}
        return busy, set(self._inflight_sessions)

    async def _park_session(self, backend: str, slot: int, session_id: str,
                            model: str = "", *, reason: str = "eviction",
                            need_bytes: int = 0) -> bool:
        """Despeja a sessao inteira para o cofre v4 (host) e libera o slot.

        Nunca e chamado com a flag desligada. Falha de save: com
        `refuse_on_save_failure` a admissao e recusada (o KV nao se perde em silencio);
        sem ela a sessao vira cold, que e o comportamento anterior a esta politica.

        t2503 passo 0 (b): **guarda de espaco livre** antes de chamar a engine. Sem
        `vault.min_free_bytes` de folga no tmpfs do cofre, despeja LRU (`_vault_space_ok`) e,
        se ainda faltar, recusa (`no_space`) sem POST para a engine — em 30/11 18:21 o
        `/kvslots` chegou a 32/32 GiB e o save caiu em ENOSPC com 503 para o cliente.
        """
        rec = self.vault.get(session_id)
        if rec is not None and rec.no_kv_persist:
            self.virt.note_refused("no_kv_persist")
            return False
        need = int(need_bytes or 0) or self._vault_need_bytes(rec)
        if not self._vault_space_ok(need):
            log.warning("scheduler: sem folga no tmpfs do cofre (save de %s nao chamado; "
                        "precisa %d + %d de folga)", session_id, need,
                        int(self.vault_floor()["bytes"]))
            self.virt.note_park_failure()
            if self.metrics is not None:
                self.metrics._safe(self.metrics.scheduler_virtual_eviction,
                                   backend, reason, "no_space")
                # t2509 #1: recusa do pool (sem POST) no contador de saves do cofre.
                self.metrics._safe(self.metrics.scheduler_vault_save, "refused", "no_space")
            if bool(getattr(self.cfg.virtual_slots, "refuse_on_save_failure", True)):
                self.virt.note_refused("no_space")
                raise VirtualSlotRefused("no_space")
            if rec is not None:
                rec.board = None
                rec.slot = None
            self.virt.forget(session_id)
            return False
        if self.transport is not None:
            try:
                state, nbytes, _save_s = await self.transport.save_v4(
                    backend, slot, session_id, model,
                )
            except Exception as exc:                     # noqa: BLE001 - save recusado
                log.warning("scheduler: despejo de %s/%s falhou (%s)",
                            backend, session_id, type(exc).__name__)
                # t2509 #1: erro de TRANSPORTE (a recusa da engine e' contada no
                # `SlotStateStore._refuse_save`, que devolve `None` sem excecao).
                if self.metrics is not None:
                    self.metrics._safe(self.metrics.scheduler_vault_save, "refused",
                                       "transport")
                state, nbytes = None, 0
            if state:
                if rec is None:
                    rec = self.vault.ensure(session_id, "", now=self.clock())
                rec.v4_snapshot = state
                rec.v4_owner = session_id
                rec.v4_facts = await self._facts_for(backend, model)
                # t2597: o layout do blob vem do engine que SALVOU (proveniencia)
                rec.v4_layout = layout_of_facts(rec.v4_facts)
                # t2653/F-523: a placa/produto/familia que salvaram, para o filtro do
                # `/pool/vault/purge` (o `board` do registro e' zerado logo abaixo).
                self._vault_note_origin(rec, backend, rec.product, rec.v4_facts)
                real = self._snapshot_size_of(rec)
                rec.v4_bytes = real or int(nbytes or 0)
                rec.board = None
                rec.slot = None
                rec.last_active_at = self.clock()
                self.virt.mark_parked(session_id, rec.v4_bytes, rec.tokens, now=self.clock())
                # t2503/F-298: o indice duravel acompanha o save (recuperacao no boot).
                self._vault_index_put(rec)
                if self.metrics is not None:
                    self.metrics._safe(self.metrics.scheduler_virtual_eviction,
                                       backend, reason, "host")
                log.info("scheduler: sessoes virtuais: %s despejada de %s/%s para o cofre "
                         "(%s, %d bytes)", session_id, backend, slot, reason, rec.v4_bytes)
                return True
        self.virt.note_park_failure()
        if self.metrics is not None:
            self.metrics._safe(self.metrics.scheduler_virtual_eviction, backend, reason, "failed")
        if bool(getattr(self.cfg.virtual_slots, "refuse_on_save_failure", True)):
            self.virt.note_refused("park_failed")
            raise VirtualSlotRefused("park_failed")
        # comportamento anterior: a sessao perde o KV residente e volta fria
        if rec is not None:
            rec.board = None
            rec.slot = None
        # F-415/t2519#8: sem `refuse_on_save_failure` a recusa nao vira `refused` na
        # `VirtualSlots` (ninguem levanta), mas o KV residente se perde do mesmo jeito:
        # conta no `kv_lost` aqui, senao o unico modo silencioso da perda e' o que escapa
        # da serie. Nao ha contagem dupla: este ramo nao chama `note_refused`.
        if self.metrics is not None:
            self.metrics._safe(self.metrics.note_kv_lost, "park_failed")
        self.virt.forget(session_id)
        return False

    def _snapshot_path(self, filename: Any) -> Path | None:
        """Caminho de UM snapshot `unit-*.bin` dentro do diretorio compartilhado.

        Nao e API de remocao generica: so o formato que o `SlotStateStore` gera, e sempre
        filho direto do diretorio configurado (`unit-*.bin`).
        """
        if not self.snapshot_dir or not snaps.is_vault_snapshot_name(filename):
            return None
        path = Path(self.snapshot_dir) / filename
        if path.parent != Path(self.snapshot_dir):
            return None
        return path

    def _snapshot_file_of(self, rec: SessionRecord) -> Path | None:
        if not isinstance(rec.v4_snapshot, dict):
            return None
        return self._snapshot_path(rec.v4_snapshot.get("filename"))

    def _snapshot_size_of(self, rec: SessionRecord) -> int:
        """Bytes que o snapshot da sessao ocupa no tmpfs (a FAMILIA: `.bin` + sidecars).

        F-258/t2514: contar so' o `.bin` subestimava o uso real do tmpfs (o mesmo erro de
        2026-10-10 na faixa low, que ja' usava `snaps.size`). `v4_bytes` e' o fallback.
        """
        if not isinstance(rec.v4_snapshot, dict):
            return max(0, int(rec.v4_bytes))
        filename = rec.v4_snapshot.get("filename")
        if self._snapshot_path(filename) is None:
            return max(0, int(rec.v4_bytes))
        return vaultsize.family_bytes(self.snapshot_dir, str(filename),
                                      int(rec.v4_bytes))

    def vault_bytes(self) -> int:
        """Uso real do cofre: soma dos snapshots das sessoes indexadas."""
        return sum(self._snapshot_size_of(rec) for rec in self.vault.records.values())

    def _session_resident(self, rec: SessionRecord) -> bool:
        b = self.boards.get(rec.board) if rec.board else None
        return bool(b is not None and rec.slot is not None
                    and b.slot_sessions.get(rec.slot) == rec.session_id)

    def _vault_protected(self) -> set[str]:
        """Sessoes que o cofre NAO pode despejar: em uso, na fila ou em migracao ativa."""
        prot = {q.session_id for q in self.queue if not q.cancelled}
        prot |= {sid for sid, n in self._inflight_sessions.items() if n > 0}
        prot |= {res.plan.session_id for res in self._pending_migrations.values()}
        if self._migrating_session:
            prot.add(self._migrating_session)
        return prot

    def _evict_snapshot(self, rec: SessionRecord, reason: str, *,
                        allow_cold: bool = True) -> int:
        """Despeja o snapshot v4 da sessao. Nunca levanta; devolve os bytes liberados.

        A remocao e por **unlink no caminho compartilhado**, nao por `/slots` da engine: o
        arquivo do tmpfs e a copia estacionada, enquanto o KV residente (o que o `erase`
        destruiria) continua valido na placa — e o despejo precisa funcionar tambem com a
        placa caida, quando nao ha HTTP para ela. Fail-safe: se o unlink falhar a sessao
        vira cold na mesma hora (o registro nunca aponta para arquivo ausente/parcial).

        t2503/F-298: com o tier frio ligado o caminho e' **demover em vez de apagar**; a
        copia roda numa thread e ate' ela terminar este metodo devolve `-2` (`DEFERRED`)
        com o quente **intacto**. `allow_cold=False` (t2724 #2) forca o `unlink`.
        """
        sid = rec.session_id
        path = self._snapshot_file_of(rec)
        freed = self._snapshot_size_of(rec)
        # `-2` = copia em voo (o quente FICA); a conclusao e' drenada no `sweep_vault`.
        demoted = self._vault_demote(rec, path, reason) if allow_cold else None
        if demoted == -2:
            return -2
        if demoted is not None:
            return demoted
        # F-258/t2514: a familia inteira sai junto (sidecar orfao ficava no tmpfs para
        # sempre, fora da conta de bytes do cofre).
        ok = path is None or vaultsize.drop_family(self.snapshot_dir, Path(path).name)
        rec.v4_snapshot = None
        rec.v4_owner = ""
        rec.v4_facts = None
        rec.v4_layout = ""
        rec.v4_bytes = 0
        rec.v4_cold = None
        if not ok:
            reason = "unlink_failed"
            freed = -1
        else:
            log.info("scheduler: cofre despejou snapshot de %s (%s, %d bytes)",
                     sid, reason, freed)
        self._vault_record_eviction(sid, reason, "hot", max(0, freed))
        self._vault_index_del(sid)
        if self.metrics is not None:
            self.metrics._safe(self.metrics.scheduler_vault_eviction, reason)
        if self.virt.enabled and self.virt.residency(sid) == "host":
            self.virt.forget(sid)
        return freed

    # t2591/t2638: a cola do shadow de valor (construir uma vez, engolir erro, publicar no
    # `/stats`) mora em `scheduler/kvshadow.py` (`KvValueShadowMixin`), para o cofre ficar com
    # os CHAMADORES e o pacote nao passar do teto de 900 linhas. Os rotulos sao os quatro
    # caminhos de despejo: `vault_lru_bytes`, `vault_make_room`, `vault_ttl` e `vault_probe`.

    def sweep_vault(self, now: float | None = None) -> dict[str, int]:
        """Aplica TTL + teto em bytes (LRU por ultimo acesso) ao cofre de snapshots v4.

        Nunca toca em sessao protegida (fila, lease em voo, migracao pendente/em curso) nem
        durante troca de setup. `max_bytes <= 0` e `ttl_s <= 0` desligam a politica
        correspondente. Idempotente e sem excecao: `/pool` e o ciclo do scheduler confiam nisso.
        """
        now = self.clock() if now is None else float(now)
        # t2724 #1: com o pool ligado o teto e' a allowance da classe `vault`.
        cap = int(self.vault_cap_bytes())
        ttl = float(self.cfg.vault.ttl_s)
        out = {"bytes": 0, "sessions": 0, "snapshots": 0, "evicted_ttl": 0,
               "evicted_lru": 0, "demoted": 0, "deferred": 0,
               "write_through": 0, "retention_evicted": 0, "value_unlinked": 0}
        # t2503/F-298: copias frias concluidas desde a ultima varredura (so' entao o
        # tmpfs e' liberado) e TTL do frio (apaga **so'** o expirado).
        out["demoted"] = self._vault_apply_demotions()
        cold = getattr(self, "vault_cold", None)
        if cold is not None and cold.active():
            cold.expire(now)
        if self.switching is not None:
            # Troca de setup esta drenando/migrando/estacionando sessoes: nada e ocioso agora.
            self._publish_vault_metrics()
        else:
            protected = self._vault_protected()
            # t2716: politica do cofre (write-through + teto de sessoes longas); no-op sem flag.
            self._vault_policy_apply(out, now)
            if ttl > 0:
                # t2638: o caminho do TTL entra na cobertura do shadow. Antes ele passava
                # inteiro por fora (`kv_value_evaluate` so' existia no caminho do teto) e e'
                # um dos dois motivos de despejo que de fato ocorrem sem pressao de espaco.
                expirados = []
                for sid, rec in list(self.vault.records.items()):
                    if sid in protected:
                        continue
                    idle = now - float(rec.last_active_at or 0.0)
                    if idle < ttl:
                        continue
                    if rec.v4_snapshot is None:
                        # Indice ocioso sem snapshot: so memoria, nada a liberar no tmpfs.
                        # t2503: com o frio ligado a sessao demovida **fica** (o TTL do
                        # frio e' quem decide); sem copia fria o indice duravel tambem sai.
                        if not self._session_resident(rec) and not isinstance(rec.v4_cold, dict):
                            self._vault_forget(sid)
                        continue
                    expirados.append(rec)
                self.kv_value_evaluate(
                    "vault_ttl",
                    [rec for rec in expirados if self._snapshot_file_of(rec) is not None],
                    now, cap)
                for rec in expirados:
                    sid = rec.session_id
                    freed = self._evict_snapshot(rec, "ttl")
                    if freed == -2:
                        out["deferred"] += 1
                        continue
                    out["evicted_ttl"] += 1
                    # Indice some junto quando o despejo deu certo; se o unlink falhou a
                    # sessao fica no cofre marcada cold (visivel no /stats, sem snapshot).
                    if freed >= 0 and not self._session_resident(rec) \
                            and not isinstance(rec.v4_cold, dict):
                        self._vault_forget(sid)
            if cap > 0 and self.vault_bytes() > cap:
                candidates = [
                    rec for sid, rec in self.vault.records.items()
                    if sid not in protected and self._snapshot_file_of(rec) is not None
                ]
                # t2591: SHADOW da politica por valor esperado, sobre a MESMA lista e o MESMO
                # teto. Calcula, loga e conta — nao despeja nada e nao troca a ordem abaixo.
                self.kv_value_evaluate("vault_lru_bytes", candidates, now, cap)
                candidates.sort(key=self._vault_lru_key)
                for rec in candidates:
                    if self.vault_bytes() <= cap:
                        break
                    freed = self._vault_value_evict(rec, now, out)   # t2724 #2
                    if freed == -2:
                        out["deferred"] += 1
                        continue
                    out["evicted_lru"] += 1
            # t2638: TETO SINTETICO (`settings.kv_value_probe_bytes` > 0). Roda a CADA
            # varredura e avalia a decisao contra um orcamento onde ha' pressao — e' o que
            # transforma "0 decisoes em 48 h" em decisao diaria. Le o cofre e nao toca em
            # nada: a lista e' a mesma que o LRU usaria, o orcamento e' o sintetico.
            probe = self.kv_value_probe_bytes()
            if probe > 0:
                self.kv_value_evaluate(
                    "vault_probe",
                    [rec for sid, rec in self.vault.records.items()
                     if sid not in protected and self._snapshot_file_of(rec) is not None],
                    now, probe)
            # Orfaos de um processo anterior (indice em memoria perdido no restart): sem isso
            # os `unit-*.bin` de antes do deploy nunca sairiam do tmpfs.
            self.prune_orphan_snapshots()
            self._publish_vault_metrics()
        out["bytes"] = self._vault_bytes
        out["sessions"] = len(self.vault.records)
        out["snapshots"] = len(self.vault.snapshotted())
        return out

    def _vault_make_room(self, target: int, exclude: set[str] | None = None) -> int:
        """Despeja snapshots ociosos (LRU) ate `vault_bytes() <= target`; devolve quantos.

        Mesmas garantias do `sweep_vault`: nunca sessao protegida nem durante troca de setup.
        """
        if self.switching is not None or target < 0:
            return 0
        skip = self._vault_protected() | set(exclude or ())
        candidates = [rec for sid, rec in self.vault.records.items()
                      if sid not in skip and self._snapshot_file_of(rec) is not None]
        # t2638: a ADMISSAO tambem entra na cobertura. Na janela da t2637 este caminho
        # (`lru_admission`) fez 25 dos 40 despejos com bytes e o shadow era cego a ele.
        self.kv_value_evaluate("vault_make_room", candidates, self.clock(), int(target))
        candidates.sort(key=self._vault_lru_key)
        n = 0
        for rec in candidates:
            if self.vault_bytes() <= target:
                break
            if self._evict_snapshot(rec, "lru_admission") == -2:
                # t2503: copia fria em voo — a admissao nunca espera a copia.
                continue
            n += 1
        if n:
            self._publish_vault_metrics()
        return n

    def prune_orphan_snapshots(self, grace_s: float | None = None) -> int:
        """Apaga `unit-*.bin` que nenhum registro do cofre referencia (orfaos de restart).

        O indice do cofre e **em memoria**: um restart do pool esquece as sessoes e os handles,
        e os arquivos ficam sem dono no tmpfs para sempre (era o caminho que enchia o
        `/kvslots/handoff` a cada deploy/reapply). O namespace `unit-` e do pool, entao todo
        arquivo nao referenciado e lixo — com carencia de `grace_s` para nao tocar em save em
        curso (arquivo recem-escrito tem mtime novo). Nunca levanta.
        """
        if not self.snapshot_dir:
            return 0
        # F-238/t2514: com outro dono VIVO no diretorio, o indice daqui nao descreve o cofre
        # dele — podar repetiria o incidente do t2487 §7 (19 snapshots de producao).
        if not vaultsize.owner_ok(self.snapshot_dir):
            return 0
        # t2509 #4: carencia resolvida no dono (`orphan_grace_s`: 60 s sem indice,
        # 300 s com o indice ligado — o arquivo nasce antes da linha no sqlite).
        grace_s = self.orphan_grace_s() if grace_s is None else float(grace_s)
        index = getattr(self, "vault_index", None)
        if index is not None and index.enabled and not index.recovered:
            # t2503/F-298: a poda so' roda **depois** do recover do indice duravel. Sem
            # prova de leitura, nao se apaga o que pode ser KV bom.
            log.warning("scheduler: indice duravel do cofre nao recuperado; poda de orfaos "
                        "suspensa nesta varredura")
            return 0
        refs = {p.name for p in (self._snapshot_file_of(r) for r in self.vault.records.values())
                if p is not None}
        # t2503: o indice duravel cita arquivos que o `SessionVault` ainda nao carregou (e
        # as sessoes demovidas apontam para o nome quente original). Nome citado pelo
        # indice nao e' orfao.
        if index is not None:
            refs |= index.names()
        cold = getattr(self, "vault_cold", None)
        if cold is not None and cold.active():
            for rec in self.vault.records.values():
                ref = getattr(rec, "v4_cold", None)
                if isinstance(ref, dict) and ref.get("hot"):
                    refs.add(str(ref["hot"]))
        removed = 0
        # t2522/F-422: a listagem e' do `vaultsize` e ja' exclui o arquivo de dono do
        # `vault_guard` (`.pool-owner.lock`, que mora dentro do cofre): poda-lo nao soltaria a
        # trava aberta, mas deixaria a proxima instancia virar um segundo dono.
        entries = vaultsize.orphan_candidates(self.snapshot_dir)
        now_wall = vaultsize.poda_instant(grace_s)   # F-741: carencia 0 nao le o relogio
        for path in entries:
            base = snaps.base_name(path.name)
            if self._snapshot_path(base) is None or base in refs:
                continue
            # F-258/t2514: o orfao e' a FAMILIA (bin + sidecars), nao so' o `.bin`.
            if vaultsize.remove_orphan_family(self.snapshot_dir, base, grace_s, now_wall):
                removed += 1
                log.info("scheduler: cofre removeu snapshot orfao %s (familia)", base)
        if removed:
            self.vault_evictions["orphan"] = self.vault_evictions.get("orphan", 0) + removed
            if index is not None:
                for _ in range(removed):
                    index.record_eviction("", "orphan", "hot", 0)
            if self.metrics is not None:
                for _ in range(removed):
                    self.metrics._safe(self.metrics.scheduler_vault_eviction, "orphan")
        return removed

    def _publish_vault_metrics(self) -> None:
        self._vault_bytes = self.vault_bytes()
        if self.metrics is not None:
            self.metrics._safe(self.metrics.set_scheduler_vault, self._vault_bytes)
            self._publish_cold_codec_laps()   # t2741: voltas de codec do frio

    def drop_snapshot_file(self, filename: Any) -> bool:
        """Apaga um snapshot v4 do diretorio compartilhado (t2154). Nunca levanta.

        So aceita o formato que o `SlotStateStore` gera (`unit-*.bin`), dentro do proprio
        diretorio: e poda de cache, nao API de remocao generica.
        """
        path = self._snapshot_path(filename)
        if path is None:
            return False
        # F-258/t2514: a familia inteira (o `.dft`/`.ckpt` sem o bin virava lixo permanente).
        return vaultsize.drop_family(self.snapshot_dir, Path(path).name)

    async def complete_turn(
        self,
        lease: AdmissionLease,
        total_tokens: int,
        *,
        save_checkpoint: bool | None = None,
    ) -> None:
        """Atualiza o KV residente e (opcionalmente) salva checkpoint v4 da sessao."""
        b = self.boards.get(lease.board)
        rec = self.vault.ensure(lease.session_id, lease.product, now=self.clock())
        rec.board = lease.board
        rec.slot = lease.slot
        rec.tokens = max(0, int(total_tokens))
        rec.last_active_at = self.clock()
        self.vault_turn_tick(rec)          # t2724: turno + ritmo da politica por valor
        if b is not None:
            self._bind_slot_owner(b, lease.slot, lease.session_id, total_tokens)
        if rec.no_kv_persist:
            return
        do_ckpt = self.cfg.checkpoint_on_turn if save_checkpoint is None else save_checkpoint
        if do_ckpt and not self._checkpoint_allowed(lease, rec):
            return
        if (do_ckpt and self.transport is not None and b is not None and b.healthy
                and b.slot_sessions.get(lease.slot) == lease.session_id):
            # t2503 passo 0 (b): sem folga no tmpfs do cofre o checkpoint nao chama a
            # engine (o KV segue em VRAM; o proximo turno/sweep tenta de novo).
            if not self._vault_space_ok(self._vault_need_bytes(rec)):
                log.info("scheduler: checkpoint de %s nao salvo: sem folga no tmpfs do "
                         "cofre (t2503)", lease.session_id)
                return
            facts = await self._facts_for(b.backend, b.model)
            contract = self.contract_for(lease.product)
            if facts is not None and contract.accepts((facts.state_contract or {}).get("state_version")):
                old = rec.v4_snapshot if isinstance(rec.v4_snapshot, dict) else None
                try:
                    handle, nbytes, _dt = await self.transport.save_v4(
                        b.backend, lease.slot, lease.session_id, b.model,
                    )
                    if handle is not None:
                        rec.v4_snapshot = handle
                        rec.v4_owner = lease.session_id
                        rec.v4_facts = facts
                        # t2597: identidade do layout gravada AO LADO do blob
                        rec.v4_layout = layout_of_facts(facts)
                        self._vault_note_origin(rec, b.backend, lease.product, facts)
                        rec.v4_bytes = nbytes
                        rec.v4_cold = None
                        # t2503/F-298: indice duravel (o boot recupera as sessoes e o
                        # `prune_orphan_snapshots` respeita o que ele cita).
                        self._vault_index_put(rec)
                        # t2154: um snapshot por sessao. O anterior sai do tmpfs compartilhado
                        # (sem isso, 1 GB por turno enchia /kvslots e o save caia em ENOSPC).
                        if old and old.get("filename") != handle.get("filename"):
                            self.drop_snapshot_file(old.get("filename"))
                        # t2155: checkpoint e o momento em que o cofre cresce — aplica TTL/teto
                        # aqui tambem (nao so no tick) para o tmpfs nunca passar do limite.
                        self.sweep_vault()
                except Exception as exc:
                    log.debug("scheduler: checkpoint pos-turno falhou (%s)", type(exc).__name__)
