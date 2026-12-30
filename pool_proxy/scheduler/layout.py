"""t2597 — gate de layout do cofre: BLOB x DESTINO antes do POST de restore.

O cofre guarda `unit-*.bin` que podem ter sido escritos por builds diferentes. O contrato da
t2595 e' explicito: o v4 replay (fork `unif/g2`) grava o discriminante no cabecalho
(`0x67677372` + hash FNV) e o v4 legado nao (`0x67677371`), e o **endpoint legado limpa o slot
antes** de o leitor nativo recusar -- entao uma restore cruzada nao custa "um cold prefill com
erro", custa o KV do slot.

Este modulo resolve a identidade do blob (`state_contract.blob_identity`) a partir de duas
fontes e nessa ordem de confianca:

1. o metadado que o pool grava AO LADO do blob (`SessionRecord.v4_layout`, persistido no indice
   duravel desde esta tarefa e recuperado no boot);
2. o cabecalho do arquivo (`kv/state_header.probe`) quando o metadado cala -- e' o caso dos
   snapshots do candidato gravados por uma build anterior ao discriminante.

Metadado e bytes discordando = proveniencia desconhecida (cold miss). O gate so' decide, conta
(`pool_state_layout_refusals_total`) e registra; quem chama segue em prefill frio sem pedir
restore nenhuma. O descarte do blob que nunca podera' ser provado fica com o dono do cofre
(`evict`), que sabe apagar a familia de arquivos.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from ..kv import snapshot as snaps
from ..kv.state_header import probe
from ..state_contract import blob_identity, compare_layout, layout_identity, layout_of

log = logging.getLogger("pool_proxy.scheduler")

#: motivos de recusa de layout (os mesmos que o resto do pool publica em `X-Pool-Reason`)
LAYOUT_REASONS = ("state_layout_mismatch", "state_layout_unknown")


def note_layout_verdict(sched: Any, backend: str, verdict: Any, session_id: str = "") -> None:
    """t2597: motivo de layout recusado sai no journal E no contador proprio.

    O veredito ja' recusava a restore antes do POST (t2405), mas o cold prefill ficava
    silencioso: `state_layout_mismatch` num destino sem tag e o blob sem proveniencia
    contra um destino marcado eram indistinguiveis de "faltou facts".
    """
    if verdict.compatible or verdict.reason not in LAYOUT_REASONS:
        return
    log.warning("scheduler: restore de %s recusado por layout de estado backend=%s "
                "motivo=%s (%s); prefill frio sem POST",
                session_id or "?", backend, verdict.reason, verdict.pending_detail)
    metrics = getattr(sched, "metrics", None)
    if metrics is not None:
        metrics._safe(metrics.state_layout_refusal, backend, verdict.reason)


def layout_of_facts(facts: Any) -> str:
    """`state_layout` do contrato lido do engine que salvou (\"\" quando nao publica)."""
    return layout_of(getattr(facts, "state_contract", None) or {})


def snapshot_path(snapshot_dir: Any, filename: Any) -> Path | None:
    """Caminho de UM `unit-*.bin` do cofre (mesma regra do `VaultMixin._snapshot_path`)."""
    if not snapshot_dir or not snaps.is_vault_snapshot_name(filename):
        return None
    path = Path(snapshot_dir) / filename
    if path.parent != Path(snapshot_dir):
        return None
    return path


def blob_provenance(rec: Any, snapshot_dir: Any):
    """``(identidade, identidade_do_metadado, cabecalho)`` do blob de uma sessao do cofre.

    `identidade` e' o que a comparacao usa; `identidade_do_metadado` e' o que o pool **disse**
    (serve para detectar o blob do candidato sem discriminante: metadado legado, bytes replay);
    `cabecalho` e' `None` quando o arquivo nao esta' no tmpfs (sessao so' no tier frio).
    """
    entry = {"state_layout": str(getattr(rec, "v4_layout", "") or ""),
             "state_contract": getattr(getattr(rec, "v4_facts", None), "state_contract", None)}
    meta = layout_identity(entry)
    header = None
    snap = getattr(rec, "v4_snapshot", None)
    if isinstance(snap, dict):
        path = snapshot_path(snapshot_dir, snap.get("filename"))
        if path is not None:
            header = probe(path)
    return blob_identity(entry, header), meta, header


def layout_gate(metrics: Any, backend: str, rec: Any, target_contract: Any, *,
                provenance=None, snapshot_dir: Any = None, evict=None,
                session: str = ""):
    """Compara o layout do BLOB com o do engine de destino antes de qualquer POST.

    Devolve ``(ok, motivo)``. Recusa com motivo proprio (`state_layout_mismatch` /
    `state_layout_unknown`), conta em `pool_state_layout_refusals_total` e registra o porque no
    journal. `evict(rec, motivo)` (opcional) descarta o blob que nunca podera' ser provado.
    """
    if target_contract is None:
        # sem contrato do destino lido (engine fora): o veredito `missing_endpoint_facts` ja'
        # recusa; nao inventar motivo de layout aqui.
        return True, ""
    blob, meta, header = provenance if provenance is not None else blob_provenance(
        rec, snapshot_dir)
    target = layout_identity(target_contract)
    ok, why = compare_layout(blob, target)
    if ok:
        return True, ""
    log.warning("scheduler: restore de %s recusado por layout de estado backend=%s blob=%s "
                "engine=%s motivo=%s (prefill frio, sem POST)",
                session or getattr(rec, "session_id", "?"), backend,
                blob[1] or f"({blob[0]})", target[1] or f"({target[0]})", why)
    if metrics is not None:
        try:
            metrics.state_layout_refusal(backend, why)
        except Exception:      # noqa: BLE001 - metrica nunca derruba o despacho
            pass
    if meta[0] == "legacy" and getattr(header, "kind", "") == "tag" and evict is not None:
        # metadado "sem tag" + bytes replay: snapshot do candidato gravado por uma build anterior
        # ao discriminante. A partir do metadado nao da' para provar nada e o motor legado
        # limparia o slot; sai da selecao em vez de custar uma descoberta + POST por turno.
        log.warning("scheduler: snapshot %s de %s tem discriminante (%s) no cabecalho e nao no "
                    "metadado; descartado da selecao",
                    getattr(header, "layout", ""), getattr(rec, "session_id", "?"), why)
        try:
            evict(rec, "layout_unproven")
        except Exception:      # noqa: BLE001 - o descarte nunca derruba o turno
            log.warning("scheduler: descarte do blob sem prova falhou (%s)",
                        getattr(rec, "session_id", "?"), exc_info=True)
    return False, why
