"""KV sujo: save adiado, writer, fence por epoch e backpressure (RESTRUCTURE §4 S12).

Tudo o que o `app.py` fazia com `slot_dirty` mora aqui: `_flush_dirty` (salva antes de
sobrescrever/descarregar), `_wait_writer`/`_wait_free_slot` (espera o writer/lote em vez de
503 imediato), `_engine_epoch`/`_release_lost_dirty` (saida do fence com prova de reinicio
da engine) e `_route_dirty_backpressure` (o backend fora do roteamento SO por KV sujo
espera, nao vira 503 na cara).

O relogio e' o injetado (`App(clock=...)`): nenhuma leitura de relogio de parede nem
`sleep` real aqui, como pede `pool_proxy/clock.py`. Logger `pool_proxy` (literal), preservado.
"""
from __future__ import annotations

import asyncio
import logging

from .. import key_binding
from ..routing.pool import BackendState, forget_dirty
from ..routing.request_info import RequestInfo

log = logging.getLogger("pool_proxy")


class DirtySnapshotUnavailable(RuntimeError):
    """Backpressure: live dirty KV may not be overwritten or unloaded."""


class DirtyMixin:

    async def _flush_dirty(self, st: BackendState, slots, wait: float | None = None) -> None:
        """Salva os slots com turno adiado (low_session_save_every_tokens) antes que sejam sobrescritos. O chamador
        detem o slot (ou todos os slots do backend).

        t1856: `wait` e o teto de espera pelo writer/save pendente (default `dirty_wait_s`; 0 = antigo). Um save
        concorrente (outra sessao/writer pos-resposta) nao vira 503 imediato: espera e tenta de novo ate o teto."""
        budget = self._dirty_wait(wait)
        for k in slots:
            info = st.slot_dirty.get(k)
            if info is None:
                continue
            privacy = getattr(self, 'kv_privacy', None)
            if (getattr(info, 'no_kv_persist', False) or
                    (privacy and (privacy.slot(st.cfg.name, k) or key_binding.session_private(
                        privacy, info, self.sessions.sid(info))))):
                forget_dirty(st, k)
                log.info("sessao: slot %s privado descartado do slot_dirty em %s", k, st.cfg.name)
                continue
            deadline = self.clock.now() + budget
            attempts = 0
            while True:
                # writer/save em andamento (postsave) primeiro: nao ha o que concluir antes dele
                await self._wait_writer(st, deadline)
                if st.operation_blocked:
                    # t1856(c): engine/epoch provou reinicio -> o KV residente ja foi perdido
                    if await self._release_lost_dirty(st):
                        break
                    if st.operation_blocked:
                        if self.clock.now() >= deadline:
                            self.metrics.dirty_wait(st.cfg.name, "timeout")
                            raise DirtySnapshotUnavailable(
                                'dirty backend fenced/unknown; reconcile before persisting')
                        await self.clock.sleep(self._dirty_poll_s(deadline))
                        continue
                if st.slot_dirty.get(k) is not info:
                    break             # um writer/save concorrente ja persistiu este slot
                # t1628 decision: client priority never authorizes discarding dirty KV.
                # A refused/cancelled save leaves the slot dirty and blocks overwrite.
                t = self.clock.now()
                attempts += 1
                try:
                    e = await self.sessions.save(st, info, k, force=True)
                except Exception as ex:   # noqa: BLE001
                    log.info("sessao: save adiado falhou em %s (%s)", st.cfg.name, type(ex).__name__)
                    e = None
                if not e:
                    # no maximo 3 escritas por slot: save recusado nao pode virar rajada de writers
                    if attempts >= 3 or self.clock.now() >= deadline:
                        self.metrics.dirty_wait(st.cfg.name, "timeout")
                        raise DirtySnapshotUnavailable('dirty snapshot not persisted; overwrite/unload forbidden')
                    await self.clock.sleep(self._dirty_poll_s(deadline))
                    continue
                if st.slot_dirty.get(k) is info:
                    forget_dirty(st, k)
                self.metrics.dirty_wait(st.cfg.name, "settled")
                log.info("sessao: save adiado em %s slot %s: %s tokens em %.2fs", st.cfg.name, k, e["tokens"] if e else 0,
                         self.clock.now() - t)
                break

    # ---- t1856: backpressure de KV sujo + saida do fence por epoch --------------------------
    def _dirty_wait(self, wait: float | None) -> float:
        raw = self.cfg.settings.dirty_wait_s if wait is None else wait
        try:
            return max(0.0, float(raw))
        except (TypeError, ValueError):
            return 0.0

    def _dirty_poll_s(self, deadline: float) -> float:
        left = max(0.0, deadline - self.clock.now())
        return max(0.01, min(max(0.01, float(self.cfg.settings.dirty_poll_s)), left or 0.01))

    async def _wait_writer(self, st: BackendState, deadline: float) -> bool:
        """Espera o writer pos-resposta (`snapshot_done`) terminar; True se nao ha writer pendente."""
        job = getattr(st, "snapshot_done", None)
        if job is None:
            return True
        left = deadline - self.clock.now()
        if left <= 0:
            return False
        try:
            await asyncio.wait_for(asyncio.shield(job), left)
        except Exception:   # noqa: BLE001 - writer incerto: quem decide e' o fence
            return False
        return True

    async def _wait_free_slot(self, st: BackendState, wait: float | None = None) -> list[int]:
        """t1856: espera (ate `dirty_wait_s`) um slot sair de `slot_busy` em vez de 503 imediato."""
        deadline = self.clock.now() + self._dirty_wait(wait)
        while True:
            free = [k for k in range(st.cfg.np) if k not in st.slot_busy]
            if free or self.clock.now() >= deadline:
                return free
            await self.clock.sleep(self._dirty_poll_s(deadline))

    async def _engine_epoch(self, st: BackendState, model: str | None = None) -> str | None:
        """Epoch autenticada da engine que detem os slots (prova de reinicio do processo).
        None = sem prova (engine fora, sem contrato de slot-operations ou modelo nao carregado)."""
        try:
            if getattr(st.cfg, "router", False):
                manager = self.modes.get(st.cfg.name)
                canonical = (manager.resolve(model) if manager is not None and model else None) \
                    or self.cold_handoff.model_of(st)
                if manager is None or not canonical:
                    return None
                if canonical not in manager.modes.get(manager.mode or "", ()):
                    return None      # modelo nao esta carregado: nao ha epoch viva para comparar
                client = manager.ctl.slot_operations_for(canonical)
                cap = await asyncio.wait_for(
                    client._get_capability(manager.ctl.slotop_request(canonical)),
                    min(1.0, self.cfg.settings.handoff_timeout_s))
            else:
                client = self.cold_handoff.operations_for(st)
                cap = await asyncio.wait_for(
                    client._get_capability(
                        lambda method, path, body: self.cold_handoff._raw_req(st, method, path, body)),
                    min(1.0, self.cfg.settings.handoff_timeout_s))
        except Exception:      # noqa: BLE001 - sem prova: fail-closed (t1628)
            return None
        epoch = cap.get("engine_epoch") if isinstance(cap, dict) else None
        if isinstance(epoch, str) and epoch:
            st.engine_epoch = epoch
            return epoch
        return None

    async def _release_lost_dirty(self, st: BackendState) -> bool:
        """t1856(c): fence de KV sujo com prova de reinicio da engine: o KV residente morreu com o processo.

        Registra a perda (WARNING com sid/slot/tokens; o snapshot anterior em disco nao e' tocado, serve de
        restore) e devolve o backend ao roteamento. Com a MESMA epoch (engine viva) o dirty nunca e' liberado:
        a decisao t1628 continua valendo. Qualification: uma epoch por modelo; todas as epochs conhecidas dos
        slots sujos precisam discordar da epoch viva."""
        s = self.cfg.settings
        if not getattr(s, "fence_epoch_exit", True) or not st.dirty_fenced or not st.slot_dirty:
            return False
        if st.handoff_busy:
            return False          # writer terminal pendente: ainda nao ha prova de perda
        known: dict[str | None, dict[int, str]] = {}
        for slot, info in list(st.slot_dirty.items()):
            epoch = (st.dirty_epoch.get(slot, st.engine_epoch)
                     if hasattr(st, "dirty_epoch") else st.engine_epoch)
            if not isinstance(epoch, str) or not epoch:
                return False      # epoch desconhecida no momento em que o slot sujou: sem prova
            known.setdefault(getattr(info, "model", None), {})[slot] = epoch
        live = {}
        for model, slots in known.items():
            current = await self._engine_epoch(st, model)
            if current is None:
                return False      # engine inacessivel/nao carregada: sem prova de reinicio
            if any(epoch == current for epoch in slots.values()):
                return False      # algum KV sujo pode ser da engine viva: nao libera
            live[model] = current
        for slot, info in list(st.slot_dirty.items()):
            sid = self.sessions.sid(info)
            entry = self.sessions.entries.get(sid or "") or {}
            log.warning("sessao: KV residente perdido (engine reiniciou) backend=%s slot=%s sid=%s tokens=%s "
                        "snapshot=%s; dirty liberado sem salvar por cima",
                        st.cfg.name, slot, sid,
                        getattr(info, "est_prompt_tokens", None) or st.slot_tokens.get(slot),
                        entry.get("file"))
            forget_dirty(st, slot)
        st.slot_tokens.clear()
        st.slot_sid.clear()
        st.dirty_fenced = False
        if hasattr(st, "sync_operation_blocked"):
            st.sync_operation_blocked()
        else:
            st.operation_blocked = bool(st.handoff_busy or getattr(st, "slotops_fenced", False))
        if st.modes is not None:
            st.slot_epoch = st.modes.epoch
        if st.engine_epoch is None or st.engine_epoch not in live.values():
            st.engine_epoch = next(iter(live.values()), st.engine_epoch)
        self.metrics.dirty_fence_release(st.cfg.name, "engine_epoch_changed")
        log.info("backend %s: fence de KV sujo liberado (epoch da engine mudou: %s)", st.cfg.name,
                 ",".join(sorted({str(v) for v in live.values()})))
        return True

    async def _release_dirty_fences(self) -> bool:
        """Tenta liberar (com prova) todos os fences de KV sujo. Barato quando nao ha fence."""
        released = False
        for st in self.pool.states.values():
            if st.dirty_fenced and not st.handoff_busy:
                try:
                    released = await self._release_lost_dirty(st) or released
                except Exception:   # noqa: BLE001 - o fence continua; nunca derruba o loop
                    log.exception("fence: falha ao avaliar saida do fence backend=%s", st.cfg.name)
        return released

    async def _route_dirty_backpressure(self, info: RequestInfo, exclude, deadline: float):
        """t1856(a): backend fora do roteamento SO por KV sujo nao vira 503 imediato. Espera o writer
        terminar e/ou a prova de reinicio liberar o fence, ate `deadline`; depois devolve None (503)."""
        while True:
            blocked = self.pool.dirty_blocked(info, exclude)
            if not blocked:
                return None
            if self.clock.now() >= deadline:
                return None
            for st in blocked:
                await self._release_lost_dirty(st)
                await self._wait_writer(st, min(deadline, self.clock.now() + max(0.01, self.cfg.settings.dirty_poll_s)))
            dec = self.pool.route(info, exclude)
            if dec is not None:
                self.metrics.dirty_wait(dec[0].cfg.name, "settled")
                return dec
            if self.clock.now() >= deadline:
                return None
            await self.clock.sleep(self._dirty_poll_s(deadline))
