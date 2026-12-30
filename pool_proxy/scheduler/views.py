"""Leituras puras da fachada do scheduler (`GlobalScheduler`).

Onda 2: a fachada herda este mixin em vez de carregar metodos de leitura no proprio
corpo. Aqui ficam o custo medido do prefill frio, a posicao do pedido na fila global
e a tabela de posse de sessoes (`slots_view`). Nenhum deles decide, enfileira ou
mexe no relogio.
"""
from __future__ import annotations

from typing import Any

from ..virtual_slots import ABSENT, HOST, VRAM


class ViewsMixin:
    """Leituras puras publicadas em `/stats` e nos endpoints do pool."""

    # -- t2616/C12: custo medido do prefill frio ---------------------------------
    #: validade da marca de "sessao perdeu o KV": acima disto ela nao descreve mais o turno
    #: (o cliente pode voltar horas depois e o prefill pago nao e' atribuivel a migracao).
    COLD_LOST_TTL_S = 1800.0

    def note_cold_lost(self, session_id: str, *, backend: str = "", product: str = "",
                       reason: str = "") -> None:
        """Registra que `session_id` perdeu o KV numa migracao fria (t2616/C12)."""
        if not session_id:
            return
        self._cold_lost[str(session_id)] = {
            "backend": str(backend or ""), "product": str(product or ""),
            "reason": str(reason or "cold_fallback"), "at": float(self.clock()),
        }

    def take_cold_lost(self, session_id: str) -> dict | None:
        """Consome (uma vez) a marca de prefill frio pendente desta sessao.

        Uma marca so' paga uma vez: depois do turno que reprefila do zero, o KV esta' de volta
        em VRAM e o proximo turno e' quente (contar de novo inflaria o custo do frio).
        """
        if not session_id:
            return None
        entry = self._cold_lost.pop(str(session_id), None)
        if not isinstance(entry, dict):
            return None
        if float(self.clock()) - float(entry.get("at") or 0.0) > self.COLD_LOST_TTL_S:
            return None
        return entry

    def cold_paid_snapshot(self) -> dict:
        """Bloco `scheduler.cold_paid` do `/stats` (t2616/C12) — forma estavel.

        `seconds`/`turns` por (backend, produto, motivo) medidos no request; `pending` = sessoes
        com a marca de frio ainda nao paga (o turno que vai pagar).
        """
        metrics = getattr(self, "metrics", None)
        rows = getattr(metrics, "scheduler_cold_s_paid", None) or {}
        counts = getattr(metrics, "scheduler_cold_s_paid_count", None) or {}
        return {
            "seconds": [{"backend": b, "product": p, "reason": why,
                         "s": round(float(v), 3), "turns": int(counts.get((b, p, why), 0))}
                        for (b, p, why), v in sorted(rows.items())],
            "pending": len(self._cold_lost),
        }

    def queue_position(self, request_id: str | None) -> dict[str, Any]:
        """L1/t2877: posicao do pedido na FILA GLOBAL, em leitura pura.

        Devolve `{'position': n (1-based), 'queued': total, 'product': ...}` ou `{}` quando o
        pedido nao esta' mais na fila (admitido, cancelado ou `request_id` desconhecido).

        A posicao e' a **ordem de chegada** (`enq_seq`) entre os pedidos vivos: e' o numero que
        o cliente entende como "#N na fila". Ela NAO e' a ordem de DESPACHO (que mistura
        prioridade, sequencia por sessao e afinidade — `_choose_dispatch`), e de proposito:
        publicar a ordem interna faria o numero pular para tras sem o cliente ter feito nada.

        Nada aqui decide, enfileira ou mexe no relogio: quem le (o writer de espera in-band,
        `http/wait_stream.py`, via `/stats`-free) nao pode mudar a admissao. Nunca levanta.
        """
        rid = (request_id or "").strip()
        if not rid:
            return {}
        try:
            fila = list(self.queue)
        except Exception:                 # scheduler sem fila montada (duplo de teste)
            return {}
        for q in fila:
            if q.request_id != rid:
                continue
            if q.dispatched or q.cancelled:
                return {}
            a_frente = sum(1 for outro in fila
                           if outro is not q and not outro.dispatched and not outro.cancelled
                           and outro.enq_seq < q.enq_seq)
            return {"position": a_frente + 1, "queued": len(fila), "product": q.product}
        return {}

    def slots_view(self) -> dict[str, Any]:
        """`resident: vram|host|absent` por sessao — leitura pura, sem flag.

        Uma linha por sessao **conhecida** pelo pool, agregando as duas fontes de verdade
        que ja existem: a posse do slot fisico (`BoardState.slot_sessions`, residente em
        VRAM) e o indice do cofre v4 (`SessionVault`, residente em host). Com
        `virtual_slots.enabled` a tabela de posse mandante e o `virt`, que sabe tambem
        `absent` (sessao conhecida, sem KV em lugar nenhum).

        Nada aqui executa save/restore: e a visao que faltava para o operador e para o
        guard (t2299 §"o que fica aberto" e a sugestao 4 do RESULT da t2299). `bytes` e o
        tamanho do snapshot v4 quando existe arquivo (medido desde a t2311: `stat`/
        `n_written`); residente em VRAM nao tem arquivo e devolve 0.
        """
        rows: dict[str, dict[str, Any]] = {}
        for name, board in sorted(self.boards.items()):
            for slot, sid in sorted(board.slot_sessions.items()):
                if sid is None:
                    continue
                rec = self.vault.get(sid)
                rows[sid] = {
                    "session_id": sid,
                    "resident": VRAM,
                    "backend": name,
                    "slot": int(slot),
                    "tokens": int(board.slot_tokens.get(slot, 0)
                                  or (rec.tokens if rec is not None else 0)),
                    "bytes": 0,
                    "product": ((rec.product if rec is not None else "") or board.product),
                    "movable": not bool(rec is not None and rec.no_kv_persist),
                    "engine_epoch": board.engine_epoch,
                }
        for sid, rec in sorted(self.vault.records.items()):
            if sid in rows:
                continue
            rows[sid] = {
                "session_id": sid,
                "resident": HOST if rec.v4_snapshot is not None else ABSENT,
                "backend": rec.board,
                "slot": None,
                "tokens": int(rec.tokens),
                "bytes": int(rec.v4_bytes) if rec.v4_snapshot is not None else 0,
                "product": rec.product,
                "movable": not bool(rec.no_kv_persist),
                "engine_epoch": None,
            }
        if self.virt.enabled:
            # A tabela de posse do G4b manda quando ligada: ela distingue despejo
            # (vram->host), readmissao (host->vram) e sessao sem KV (absent).
            for sid, st in self.virt.snapshot(int(self.cfg.vault.max_bytes))["sessions_state"].items():
                row = rows.setdefault(sid, {"session_id": sid, "backend": None, "slot": None,
                                            "tokens": 0, "bytes": 0, "product": "",
                                            "movable": True, "engine_epoch": None})
                row["resident"] = str(st.get("state") or ABSENT)
                row["backend"] = st.get("backend") or row.get("backend")
                row["slot"] = st.get("slot")
                row["tokens"] = int(st.get("tokens") or 0)
                row["bytes"] = int(st.get("bytes") or 0)
                row["movable"] = bool(st.get("movable", True))
        sessions = [rows[k] for k in sorted(rows)]
        counts = {"vram": 0, "host": 0, "absent": 0}
        for row in sessions:
            if row["resident"] in counts:
                counts[row["resident"]] += 1
        return {
            "enabled": bool(self.virt.enabled),
            "counts": counts,
            "host_bytes": sum(int(r["bytes"]) for r in sessions if r["resident"] == HOST),
            "sessions": sessions,
        }
