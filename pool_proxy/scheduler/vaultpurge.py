"""t2653/F-523 — verbo de DESCARTE do cofre (`POST /pool/vault/purge`).

Por que existe. O cofre (`SessionVault` + `vault_history`) tinha tres formas de perder um
snapshot: TTL (`vault.ttl_s`), LRU do teto (`vault.max_bytes`) e a poda de orfaos. Nenhuma
delas responde a pergunta que a operacao faz na troca de engine: "descarta SO' os blobs
deste backend" ou "descarta o que nao casa com a identidade do engine que acabou de subir".
A t2632 mediu o custo do buraco: o blob do build antigo nao e' restauravel, a engine
**esvazia o slot de destino** ao recusar (`llama_state_seq_load_file`) e cada sessao
estacionada pagava um prefill frio; sem verbo, a unica saida documentada era esperar o TTL de
6 h ou o LRU (`ai_docs/runbooks/backend-ch.md` §5f.4).

O que este modulo e' e o que ele nao e':

* e' o dono da POLITICA do descarte: filtro (backend, produto, familia e identidade de
  engine), `dry_run` **por padrao**, protecao das sessoes em voo (fila/lease/migracao) e
  registro no `vault_history` com motivo `purge` — a serie que o `/stats`
  (`evictions_history`) e o Prometheus (`pool_scheduler_vault_evictions_total{reason="purge"}`)
  ja leem;
* nao e' API de remocao generica: o arquivo sai pela familia do snapshot
  (`vaultsize.drop_family`), dentro do diretorio do cofre, como todo despejo daqui;
* nao decide por duvida: blob cuja identidade nao pode ser provada (linha legada do indice,
  sessao so' no tier frio sem metadado, cabecalho ilegivel) entra em `skipped.unknown` e so'
  sai com `include_unknown: true`.

Identidade. `state_layout`/`state_version` do filtro sao a identidade **vigente** (a do engine
que acabou de subir): o que nao casa e' o que nao volta. E' o mesmo veredito do gate de
restore (`scheduler/layout.py`, t2597), so' que aplicado ao ESTOQUE em vez do turno — e o
metadado gravado ao lado do blob (`SessionRecord.v4_origin`, persistido no indice duravel)
vence, com o cabecalho dos bytes como segunda fonte.

t2921 (a mesma F-523, depois da troca 27B->Qwen4 na 3090):

* `older_than` ("6h", "30m", 3600) — o eixo de IDADE, que faltava: descartar o que esta'
  parado ha' mais que X e' o que a operacao faz a mao no fim de uma janela, sem saber (nem
  querer saber) a identidade do blob. Usa o MESMO relogio do TTL (`clock()` x
  `last_active_at`), entao a idade do filtro e a do `vault.ttl_s` sao a mesma grandeza;
* **expiracao automatica** (`vault.expire_on_contract_change`, OFF por padrao): quando o
  pool le o contrato de um backend (`_facts_for`) e o `state_layout` anunciado nao casa com o
  do snapshot, a varredura do cofre descarta os obsoletos **provados** — sem isso o blob do
  build antigo fica no tmpfs de 32 GiB ate' o TTL de 6 h, que e' o recurso que o handoff do
  Qwen4 (blob 130k = 2 GB) precisa. Com a flag OFF o pool so' CONTA e LOGA
  (`pool_scheduler_vault_stale_snapshots` + `vault.purge.auto` no `/stats`): a troca de
  engine continua exigindo um passo explicito.
* motivo proprio `purge_contract` no historico/metrica, para o descarte automatico nao se
  confundir com o pedido do operador (`purge`) na hora de ler o journal.
"""
from __future__ import annotations

import logging

from pathlib import Path
from typing import Any

from .. import state_contract
from . import vaultsize
from .layout import blob_provenance

log = logging.getLogger("pool_proxy.scheduler")

#: filtros aceitos pelo verbo (todos opcionais; ao menos UM e' exigido)
FILTROS = ("backend", "product", "family", "state_layout", "state_version", "older_than")
#: opcoes de execucao (nao filtram nada)
OPCOES = ("dry_run", "include_unknown", "limit")
#: quantas sessoes o relatorio lista por padrao / no maximo
LIMITE_PADRAO = 50
LIMITE_MAX = 200
#: t2921: segundos por unidade aceita em `older_than` ("6h", "30m", "2d", "90s")
OLDER_THAN_UNITS = {"": 1, "s": 1, "m": 60, "h": 3600, "d": 86400}
#: motivo do descarte AUTOMATICO (troca de contrato), separado do pedido do operador
REASON_AUTO = "purge_contract"


def parse_older_than(value: Any) -> int | None:
    """`older_than` -> segundos (int > 0); `None` quando o valor nao serve.

    Aceita inteiro (segundos) **ou** string com UMA unidade (`90s`, `30m`, `6h`, `2d`): o
    operador escreve `6h` na mao e o wrapper (`scripts/deploy/vault-purge.sh`) repassa a
    string; o corpo JSON aceita as duas formas. Fonte unica da conversao — o HTTP valida com
    esta funcao e o dono da politica revalida, para o scheduler nunca ver um valor cru.
    """
    if type(value) is int:
        return value if value > 0 else None
    if not isinstance(value, str):
        return None
    texto = value.strip().lower()
    if not texto:
        return None
    unidade = texto[-1]
    if unidade.isalpha():
        fator = OLDER_THAN_UNITS.get(unidade)
        if fator is None:
            return None
        numero = texto[:-1]
    else:
        fator, numero = 1, texto
    try:
        segundos = int(float(numero) * fator)
    except (TypeError, ValueError):
        return None
    return segundos if segundos > 0 else None


class VaultPurgeMixin:
    """Descarte de snapshots do cofre por backend/produto/familia/identidade (F-523)."""

    # -- procedencia gravada ao lado do blob ---------------------------------
    def _vault_note_origin(self, rec, backend: str, product: str = "", facts: Any = None,
                           ) -> None:
        """Grava a PROCEDENCIA do blob (`v4_origin`) — de qual placa/familia/versao ele e'.

        O `board` do registro fica `None` justamente quando a sessao e' estacionada (o slot
        deixou de ser dela), entao sem este campo o cofre nao sabia dizer de qual backend era
        o arquivo — e o filtro por backend do `/pool/vault/purge` nao teria o que comparar.
        Persistido no indice duravel (`vaultindex.put`) e devolvido no boot
        (`recover_vault_index`).
        """
        contract = getattr(facts, "state_contract", None) or {}
        try:
            versao = int(contract.get("state_version") or 0)
        except (TypeError, ValueError):
            versao = 0
        produto = str(product or getattr(rec, "product", "") or "")
        if not produto:
            # estacionamento sem produto no registro (sessao criada pelo `ensure` do despejo):
            # o board sabe qual produto ele serve.
            board = self.boards.get(str(backend or ""))
            produto = str(getattr(board, "product", "") or "")
        rec.v4_origin = {
            "backend": str(backend or ""),
            "product": produto,
            "family": str(contract.get("family") or ""),
            "state_version": max(0, versao),
        }

    # -- leitura ------------------------------------------------------------
    def _vault_purge_state(self) -> dict:
        """Contadores/ultimo relatorio do verbo (lidos pelo `/stats`; criados sob demanda)."""
        estado = getattr(self, "_vault_purge_counters", None)
        if not isinstance(estado, dict):
            estado = {"requests": 0, "sessions": 0, "bytes": 0, "last": None}
            self._vault_purge_counters = estado
        return estado

    def _vault_has_snapshot(self, rec) -> bool:
        if getattr(rec, "no_kv_persist", False):
            return False
        return rec.v4_snapshot is not None or isinstance(getattr(rec, "v4_cold", None), dict)

    def _vault_purge_entry(self, rec) -> dict:
        """Retrato de UMA sessao do cofre para o filtro (nada e' apagado aqui)."""
        origin = rec.v4_origin if isinstance(rec.v4_origin, dict) else {}
        kind, layout = blob_provenance(rec, self.snapshot_dir)[0]
        cold = rec.v4_cold if isinstance(rec.v4_cold, dict) else None
        try:
            versao = int(origin.get("state_version") or 0)
        except (TypeError, ValueError):
            versao = 0
        return {
            "session_id": rec.session_id,
            "backend": str(origin.get("backend") or rec.board or ""),
            "product": str(rec.product or origin.get("product") or ""),
            "family": str(origin.get("family") or ""),
            # `state_layout` so' quando o blob PROVA a identidade (tag no metadado ou nos
            # bytes); "" com `proveniencia: "unknown"` e' o blob que nao pode ser julgado.
            "state_layout": layout if kind == state_contract.TAG else "",
            "proveniencia": ("tag" if kind == state_contract.TAG
                             else "legacy" if kind == state_contract.LEGACY_KIND
                             else "unknown"),
            "state_version": versao,
            "bytes": self._snapshot_size_of(rec) + (int(cold.get("size") or 0) if cold else 0),
            "cold": cold is not None,
            # t2921: idade no MESMO relogio do TTL (`clock()` x `last_active_at`) — o eixo do
            # filtro `older_than`. Negativo (relogio que andou para tras) conta como 0.
            "idle_s": round(max(0.0, self.clock() - float(rec.last_active_at or 0.0)), 1),
        }

    @staticmethod
    def _vault_purge_verdict(entry: dict, filtros: dict) -> str:
        """``purge`` | ``keep`` | ``unknown`` para UMA sessao.

        Dois tipos de filtro, com semantica diferente e combinados em AND:

        * **escopo** (`backend`/`product`/`family`/`older_than`) — igualdade/limiar: o que nao
          casa esta' FORA do pedido e a sessao nem entra na conta;
        * **identidade** (`state_layout`/`state_version`) — declaram o que e' **vigente**: a
          sessao cujo blob casa fica, a que nao casa e' o que nao volta na engine nova.

        Sem nenhum filtro de identidade, o escopo sozinho e' o pedido inteiro ("descarta
        tudo deste backend", "descarta tudo parado ha' mais de 6 h"). Com identidade
        declarada, so' sai o que nao casa — e o blob cuja identidade nao pode ser provada
        (`legacy`/`unknown`) e' `unknown`, nunca `purge`.
        """
        for campo in ("backend", "product", "family"):
            querido = filtros.get(campo)
            if querido and str(entry.get(campo) or "") != querido:
                return "keep"
        # t2921: `older_than` e' escopo por IDADE (limiar, nao igualdade): a sessao que ainda
        # nao passou do limiar fica de fora, mesmo que a identidade nao case. Combinado com
        # `state_layout`, o pedido vira "o obsoleto que ja' esta' parado ha' 6 h".
        idade = filtros.get("older_than")
        if idade is not None and float(entry.get("idle_s") or 0.0) < float(idade):
            return "keep"
        identidade = False
        obsoleto = False
        layout = filtros.get("state_layout")
        if layout:
            identidade = True
            if entry.get("proveniencia") != "tag":
                return "unknown"          # legado/ilegivel: nao da' para provar a identidade
            if entry["state_layout"] != layout:
                obsoleto = True
        versao = filtros.get("state_version")
        if versao is not None:
            identidade = True
            if not int(entry.get("state_version") or 0):
                return "unknown"
            if int(entry["state_version"]) != int(versao):
                obsoleto = True
        if identidade and not obsoleto:
            return "keep"                  # casou a identidade vigente: e' o que volta
        return "purge"

    # -- execucao ----------------------------------------------------------
    def _vault_purge_session(self, rec, reason: str = "purge") -> int:
        """Descarta o snapshot (quente **e** frio) de UMA sessao. Devolve os bytes liberados.

        `-1` = o unlink falhou (o registro vira "sem snapshot" do mesmo jeito: ele nunca
        aponta para arquivo ausente/parcial, mesma invariante do `_evict_snapshot`). Difere
        do despejo por TTL/LRU em um ponto: **nunca demove** — com o tier frio ligado, um
        "descarte" que copiasse o blob para o frio nao teria descartado nada.
        """
        sid = rec.session_id
        path = self._snapshot_file_of(rec)
        freed = self._snapshot_size_of(rec)
        cold = getattr(self, "vault_cold", None)
        ref = rec.v4_cold if isinstance(rec.v4_cold, dict) else None
        if cold is not None and cold.active():
            if ref is not None:
                freed += int(ref.get("size") or 0)
                cold.drop(ref)
            cold.drop_session(sid)
        ok = path is None or vaultsize.drop_family(self.snapshot_dir, Path(path).name)
        dest = "hot" if path is not None else ("cold" if ref is not None else "hot")
        rec.v4_snapshot = None
        rec.v4_owner = ""
        rec.v4_facts = None
        rec.v4_bytes = 0
        rec.v4_cold = None
        rec.v4_layout = ""
        rec.v4_origin = {}
        rec.v4_stale = False
        rec.v4_snapshot_tokens = 0
        if not ok:
            log.warning("scheduler: cofre nao conseguiu descartar o snapshot de %s (%s)",
                        sid, path)
            freed = -1
        # Historico duravel (motivo `purge`/`purge_contract`), contador do processo e metrica
        # do motivo: os tres caminhos que ja existiam para TTL/LRU/orfao (t2653/t2921).
        self._vault_record_eviction(sid, reason if ok else "unlink_failed", dest,
                                    max(0, freed))
        if self.metrics is not None and ok:
            self.metrics._safe(self.metrics.scheduler_vault_eviction, reason)
        if self._session_resident(rec):
            # KV residente na placa: o registro fica (so' perdeu o snapshot estacionado).
            self._vault_index_del(sid)
        else:
            self._vault_forget(sid)
        log.info("scheduler: cofre descartou o snapshot de %s (%s, %s, %d bytes)",
                 sid, reason, dest, max(0, freed))
        return freed

    def vault_purge(self, filtros: dict | None = None, *, apply: bool | None = None,
                    reason: str = "purge", automatic: bool = False) -> dict:
        """Filtra o cofre e (com `apply`) descarta o que casou. Nunca levanta.

        `apply=None` (o default) resolve por `filtros["dry_run"]` — que tambem e' o default
        `True`. Assim o verbo e' seguro nas duas formas de chamada (HTTP manda `apply`, o
        operador no REPL manda `dry_run`) e nunca existe um "descarte" que na verdade nao
        descartou nada.

        `reason` e' o motivo que vai para o historico duravel e para a metrica: `purge` (o
        pedido do operador) ou `purge_contract` (t2921: a varredura que descarta o que nao
        casa com o contrato do backend). `automatic=True` mantem o ultimo pedido MANUAL
        intacto no `/stats` (`vault.purge.last`) e escreve em `vault.purge.auto` — sem isso a
        varredura de 30 s apagaria da tela o que o operador acabou de pedir.
        """
        filtros = dict(filtros or {})
        aplicar = (not bool(filtros.get("dry_run", True))) if apply is None else bool(apply)
        apply = aplicar
        if "older_than" in filtros:
            # revalidacao pelo dono da politica: o HTTP ja' converteu, o REPL nao.
            segundos = parse_older_than(filtros.get("older_than"))
            if segundos is None:
                filtros.pop("older_than")
            else:
                filtros["older_than"] = segundos
        if self.switching is not None:
            # Troca de setup em curso: as sessoes estao sendo migradas/estacionadas agora.
            return {"refused": "switching", "setup": self.switching, "dry_run": not apply}
        protegidas = self._vault_protected()
        limite = int(filtros.get("limit") or LIMITE_PADRAO)
        limite = max(1, min(limite, LIMITE_MAX))
        incluir_desconhecido = bool(filtros.get("include_unknown"))
        escolhidas: list[tuple[Any, dict]] = []
        total = {"sessions": 0, "bytes": 0}
        puladas = {"protected": 0, "unknown": 0}
        for rec in list(self.vault.records.values()):
            if not self._vault_has_snapshot(rec):
                continue
            entry = self._vault_purge_entry(rec)
            veredito = self._vault_purge_verdict(entry, filtros)
            if veredito == "keep":
                continue
            if veredito == "unknown" and not incluir_desconhecido:
                puladas["unknown"] += 1
                continue
            if rec.session_id in protegidas:
                puladas["protected"] += 1
                continue
            total["sessions"] += 1
            total["bytes"] += int(entry["bytes"])
            escolhidas.append((rec, entry))
        saida = {
            "dry_run": not apply,
            "reason": reason,
            "filters": {k: filtros[k] for k in FILTROS if k in filtros} |
                       {"include_unknown": incluir_desconhecido},
            "matched": total,
            "skipped": puladas,
            "sessions": [e for _rec, e in escolhidas[:limite]],
            "listed": min(len(escolhidas), limite),
            "purged": {"sessions": 0, "bytes": 0},
        }
        estado = self._vault_purge_state()
        alvo = estado.get("auto") if automatic else estado
        if not isinstance(alvo, dict):
            alvo = estado["auto"] = {}
        if not apply:
            alvo["last"] = {**saida["filters"], "matched": dict(total),
                            "skipped": dict(puladas), "dry_run": True}
            return saida
        descartadas, liberados, falhas = 0, 0, 0
        for rec, _entry in escolhidas:
            freed = self._vault_purge_session(rec, reason)
            if freed < 0:
                falhas += 1
                continue
            descartadas += 1
            liberados += freed
        if liberados and self.metrics is not None:
            self.metrics._safe(self.metrics.scheduler_vault_purge_bytes, int(liberados))
        self._publish_vault_metrics()
        alvo["requests"] = int(alvo.get("requests") or 0) + 1
        alvo["sessions"] = int(alvo.get("sessions") or 0) + descartadas
        alvo["bytes"] = int(alvo.get("bytes") or 0) + liberados
        alvo["last"] = {**saida["filters"], "matched": dict(total),
                        "skipped": dict(puladas), "purged": {"sessions": descartadas,
                                                             "bytes": liberados},
                        "dry_run": False}
        saida["purged"] = {"sessions": descartadas, "bytes": liberados}
        if falhas:
            saida["failed"] = falhas
        log.info("scheduler: cofre descartou %d snapshot(s)/%d bytes por filtro %s (motivo=%s, "
                 "%d protegida(s), %d de identidade desconhecida)", descartadas, liberados,
                 saida["filters"], reason, puladas["protected"], puladas["unknown"])
        return saida

    def vault_purge_snapshot(self) -> dict:
        """Bloco `vault.purge` do `/stats`: contadores do processo + ultimo pedido.

        `auto` (t2921) e' a expiracao por troca de contrato: `enabled` (a flag), o inventario
        de contratos ja' vistos por backend (`contracts`, com quantos snapshots de cada um
        nao casam), o ultimo relatorio da varredura e os contadores DELA — separados do
        pedido manual (`last`), que continua sendo o do operador.
        """
        estado = self._vault_purge_state()
        ultimo = estado.get("last")
        auto = estado.get("auto") if isinstance(estado.get("auto"), dict) else {}
        contratos = self._vault_contract_state()
        flag = bool(getattr(self.cfg.vault, "expire_on_contract_change", False))
        return {
            "requests": int(estado.get("requests") or 0),
            "sessions": int(estado.get("sessions") or 0),
            "bytes": int(estado.get("bytes") or 0),
            "last": dict(ultimo) if isinstance(ultimo, dict) else None,
            # chaves que o filtro aceita (o operador nao precisa abrir doc para lembrar)
            "filters": list(FILTROS),
            "auto": {
                "enabled": flag,
                "reason": REASON_AUTO,
                "stale_sessions": int(getattr(self, "_vault_stale_sessions", 0) or 0),
                "stale_bytes": int(getattr(self, "_vault_stale_bytes", 0) or 0),
                "contracts": [{"backend": backend, **{k: contrato.get(k) for k in
                                                     ("state_layout", "state_version")},
                               "stale_sessions": int(contrato.get("stale_sessions") or 0),
                               "stale_bytes": int(contrato.get("stale_bytes") or 0)}
                              for backend, contrato in sorted(contratos.items())],
                "requests": int(auto.get("requests") or 0),
                "sessions": int(auto.get("sessions") or 0),
                "bytes": int(auto.get("bytes") or 0),
                "last": dict(auto["last"]) if isinstance(auto.get("last"), dict) else None,
            },
        }

    # -- t2921: expiracao automatica pela troca de contrato do backend -------
    def _vault_contract_state(self) -> dict[str, dict]:
        """Contrato de estado ja' visto por backend (`{backend: {...}}`; criado sob demanda)."""
        estado = getattr(self, "_vault_contract_seen", None)
        if not isinstance(estado, dict):
            estado = {}
            self._vault_contract_seen = estado
        return estado

    def _vault_observe_contract(self, backend: str, facts) -> None:
        """Registra a identidade do estado que a engine DESTE backend acabou de anunciar.

        O ponto de chamada e' o `_facts_for` (o unico lugar em que o pool le `/props` +
        capability de verdade): e' a fonte da identidade **vigente** e e' assim que a
        varredura consegue comparar o estoque com o contrato novo sem uma leitura HTTP a
        cada `vault.sweep_s` (30 s). Nunca levanta: observacao nao pode custar um turno.
        """
        try:
            contrato = getattr(facts, "state_contract", None) or {}
            layout = state_contract.layout_of(contrato)
            if not layout or not backend:
                return      # engine antiga (sem discriminante): nada a comparar
            vistos = self._vault_contract_state()
            anterior = vistos.get(str(backend)) or {}
            mudou = bool(anterior.get("state_layout")) and anterior["state_layout"] != layout
            versao = state_contract.version_of(contrato)
            vistos[str(backend)] = {
                "state_layout": layout, "state_version": max(0, int(versao or 0)),
                "changed": mudou,
                # o inventario da varredura zera a cada observacao (recriado por ela)
                "stale_sessions": anterior.get("stale_sessions", 0) if not mudou else 0,
                "stale_bytes": anterior.get("stale_bytes", 0) if not mudou else 0,
            }
            if mudou:
                log.warning("scheduler: contrato de estado de %s mudou (%s -> %s); a "
                            "varredura do cofre compara o estoque com a identidade nova "
                            "(t2921)", backend, anterior["state_layout"], layout)
        except Exception:      # noqa: BLE001 - observacao de contrato nunca derruba o turno
            log.debug("scheduler: nao registrei o contrato de %s", backend, exc_info=True)

    def _vault_expire_stale_contracts(self) -> int:
        """Descarta (flag ON) ou apenas CONTA (flag OFF) o snapshot fora do contrato.

        Roda na varredura do cofre (`_vault_policy_apply`), entao nao paga nada no caminho do
        turno. A comparacao usa o MESMO verbo do operador (`vault_purge` com
        `backend`+`state_layout`), de proposito: uma politica so', dois gatilhos. O blob cuja
        identidade nao pode ser provada (`unknown`) fica — a automatica e' mais conservadora
        que o manual (que tem `include_unknown`).

        Devolve quantas sessoes foram descartadas (0 com a flag OFF, que so' mede).
        """
        vistos = self._vault_contract_state()
        if not vistos:
            return 0
        ligado = bool(getattr(self.cfg.vault, "expire_on_contract_change", False))
        descartadas = 0
        estaveis, estaveis_bytes = 0, 0
        for backend in sorted(vistos):
            identidade = vistos[backend]
            layout = str(identidade.get("state_layout") or "")
            if not layout:
                continue
            saida = self.vault_purge({"backend": backend, "state_layout": layout},
                                     apply=ligado, reason=REASON_AUTO, automatic=True)
            if saida.get("refused"):
                # troca de setup em curso: a proxima varredura tenta de novo
                continue
            casou = saida.get("matched") or {}
            feito = saida.get("purged") or {}
            # o que SOBRA obsoleto depois desta passada: com a flag OFF e' o inventario
            # inteiro (nada foi apagado); com a flag ON, so' os que falharam no unlink.
            restam = max(0, int(casou.get("sessions") or 0) - int(feito.get("sessions") or 0))
            identidade["stale_sessions"] = restam
            identidade["stale_bytes"] = max(
                0, int(casou.get("bytes") or 0) - int(feito.get("bytes") or 0))
            estaveis += identidade["stale_sessions"]
            estaveis_bytes += identidade["stale_bytes"]
            descartadas += int(feito.get("sessions") or 0)
        self._vault_stale_sessions, self._vault_stale_bytes = estaveis, estaveis_bytes
        if self.metrics is not None:
            self.metrics._safe(self.metrics.set_scheduler_vault_stale, estaveis)
        if ligado and descartadas:
            # o detalhe por sessao ja' saiu em `_vault_purge_session`; aqui o resumo do motivo
            log.warning("scheduler: cofre descartou %d snapshot(s) por troca de contrato "
                        "(motivo=%s)", descartadas, REASON_AUTO)
        return descartadas
