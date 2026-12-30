"""G19/B-11: integracao da maquina de estados de Location com o scheduler.

Fica em modulo proprio para `vault.py` (teto 899 linhas) e `vaulttier.py` (teto 900)
continuarem abaixo do limite de 900 linhas do pacote (`tests/test_t2497_scheduler_package.py`).
Com `vault.index.location` desligado (default), todos os helpers sao no-op e chamam o
transporte exatamente como antes.
"""
from __future__ import annotations

import inspect
import logging
from pathlib import Path

from ..kv import snapshot as snaps

log = logging.getLogger("pool_proxy.scheduler")


class VaultLocationMixin:
    """Reserva `writing` antes do save e confirma `serving` depois (G19/B-11)."""

    def _vault_location_index(self):
        index = getattr(self, "vault_index", None)
        if index is None or getattr(index, "location", False) is not True:
            return None
        return index

    def _vault_location_referenced(self) -> set[str]:
        """Nomes que a purga nao apaga: save em voo e o que um registro vivo aponta.

        Uma reserva pode nao ter sido confirmada (sqlite ocupado, geracao mais velha que
        terminou depois) e mesmo assim ser o snapshot que o registro vai restaurar.
        """
        nomes = set(getattr(self, "_vault_loc_em_voo", ()))
        for rec in list(self.vault.records.values()):
            snap = getattr(rec, "v4_snapshot", None)
            if isinstance(snap, dict) and snap.get("filename"):
                nomes.add(Path(str(snap["filename"])).name)
            ref = getattr(rec, "v4_cold", None)
            if isinstance(ref, dict) and ref.get("hot"):
                nomes.add(str(ref["hot"]))
        return nomes

    def _vault_location_save_supported(self, transport) -> bool:
        fn = getattr(transport, "save_v4", None)
        if fn is None:
            return False
        try:
            cache = getattr(self, "_vault_loc_save_cache", None)
        except Exception:                    # noqa: BLE001 - cache e' so' otimizacao
            cache = None
        if cache is not None and cache[0] == id(transport):
            return bool(cache[1])
        try:
            sig = inspect.signature(fn)
            ok = ("filename" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()))
        except (TypeError, ValueError):
            ok = False
        self._vault_loc_save_cache = (id(transport), ok)
        return ok

    def _virt_forget_host(self, session_id: str) -> None:
        """Snapshot purgado: a sessao sai da conta `host` (sem despacho nada a corrigiria)."""
        if self.virt.enabled and self.virt.residency(session_id) == "host":
            self.virt.forget(session_id)

    def _vault_drop_if_private(self, session_id: str, handle):
        """P-010: apaga o snapshot recem-escrito se a sessao virou privada durante a escrita."""
        rec = self.vault.get(session_id)
        if not isinstance(handle, dict) or rec is None or not rec.no_kv_persist:
            return handle
        filename = str(handle.get("filename") or "")
        self.drop_snapshot_file(filename)
        index = self._vault_location_index()
        if index is not None and filename:
            index.abandonar(session_id, filename)
        log.info("scheduler: %s virou privada com a escrita em voo; %s descartado",
                 session_id, filename)
        return None

    async def _vault_location_save(self, transport, backend: str, slot: int,
                                   session_id: str, model: str = ""):
        """Save do cofre; `(None, 0, s)` se a sessao virou privada com ele em voo (P-010)."""
        out = await self._vault_location_write(transport, backend, slot, session_id, model)
        if isinstance(out, tuple) and out and out[0] is not None \
                and self._vault_drop_if_private(session_id, out[0]) is None:
            return (None, 0, *out[2:])
        return out

    async def _vault_location_write(self, transport, backend: str, slot: int,
                                    session_id: str, model: str = ""):
        """Reserva o nome gerado ANTES do `save_v4`; devolve a tripla original.

        Reserva antes de chamar a engine (o filename ja' existe nesse ponto) e nunca
        confirma aqui: a confirmacao e' o `_vault_index_put` depois do save. Falha de
        save deixa a reserva em `writing` (nao servivel) ate' o prazo/purga.
        """
        index = self._vault_location_index()
        if index is None:
            return await transport.save_v4(backend, slot, session_id, model)
        try:
            filename = snaps.unit_filename(backend, int(slot))
        except (TypeError, ValueError):
            return await transport.save_v4(backend, slot, session_id, model)
        try:
            index.reservar(session_id, filename, now=self.clock())
        except Exception as exc:             # noqa: BLE001 - indice e' otimizacao
            log.warning("scheduler: reserva de Location %s falhou (%s); save segue sem "
                        "estado", filename, type(exc).__name__)
            return await transport.save_v4(backend, slot, session_id, model)
        supported = self._vault_location_save_supported(transport)
        em_voo = self.__dict__.setdefault("_vault_loc_em_voo", set())
        em_voo.add(filename)
        try:
            if supported:
                out = await transport.save_v4(backend, slot, session_id, model,
                                              filename=filename)
            else:
                out = await transport.save_v4(backend, slot, session_id, model)
        finally:
            em_voo.discard(filename)
        state = out[0] if isinstance(out, tuple) and out else out
        if isinstance(state, dict):
            got = str(state.get("filename") or "")
            if supported and not got:
                state["filename"] = filename
                got = filename
            if got != filename:
                try:
                    index.abandonar(session_id, filename)
                except Exception:            # noqa: BLE001 - limpeza best effort
                    pass
        return out

    def _vault_location_demote_unlink(self, rec, path, cold, ref) -> bool:
        """Marca `deleting` antes do unlink e so' entao remove o arquivo quente."""
        index = self._vault_location_index()
        if index is not None:
            try:
                index.begin_delete(rec.session_id, path.name)
            except Exception as exc:         # noqa: BLE001 - indice e' otimizacao
                log.warning("scheduler: marcar Location deleting de %s falhou (%s)",
                            path.name, type(exc).__name__)
        try:
            path.unlink()
        except FileNotFoundError:
            pass
        except OSError as exc:
            log.warning("scheduler: cofre nao liberou %s apos a copia fria (%s); geracao "
                        "descartada e a sessao continua quente", path, type(exc).__name__)
            if index is not None:
                index.restaurar(rec.session_id, path.name)
            cold.drop(ref)
            return False
        return True

    def _vault_location_reap(self) -> int:
        """Reservas vencidas viram `deleting` e sao purgadas na varredura."""
        index = self._vault_location_index()
        if index is None:
            return 0
        try:
            return int(index.reap(now=self.clock()))
        except Exception as exc:             # noqa: BLE001 - varredura nunca levanta
            log.debug("scheduler: reap de Locations falhou (%s)", type(exc).__name__)
            return 0
