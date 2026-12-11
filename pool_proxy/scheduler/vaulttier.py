"""t2503/F-298 — indice duravel do cofre e plugin de rebaixamento para o tier frio.

F-298 do `app.py` ja' tinha isolado o D2 num ponto so' (`kvtier_boot.py`). Esta onda entrega
o **cofre v4** com o mesmo desenho: o dono do cofre (`scheduler/vault.py`) continua com o
TTL/LRU/teto do tmpfs e delega a este mixin duas coisas que nao sao dele:

* **indice duravel** (`pool_proxy/vaultindex.py`): o boot recupera as sessoes do
  `snapshot_index` e o `prune_orphan_snapshots` so' poda **depois** do recover;
* **plugin do tier frio** (`pool_proxy/vaultcold.py`): em vez de `unlink()`, o despejo
  demove a geracao imutavel para `/kvslots-cold` e a promocao devolve a copia ao tmpfs.

Fica em modulo proprio para o `vault.py` nao passar do teto de 900 linhas do pacote
(`tests/test_t2497_scheduler_package.py`). Nada aqui roda com as flags desligadas
(`vault.index.enabled`/`vault.cold.enabled`, as duas `false` por padrao).
"""
from __future__ import annotations

import asyncio
import logging

from ..kv import snapshot as snaps
from ..kvtier_api import DEFERRED
from ..obs.metrics import SAVE_REFUSED_REASONS
from ..virtual_slots import ABSENT, VirtualSlotRefused, slot_tokens, victim_block
from . import vaultsize
from .vault import SessionRecord

log = logging.getLogger("pool_proxy.scheduler")

#: Motivos de despejo que o `/stats` publica sempre (forma estavel, zeros inclusive).
#: A forma do `/stats` e' contrato (`tests/fixtures/contract/stats-tree*.json`): um mapa
#: com chave dinamica reescreveria o snapshot a cada motivo novo.
HISTORY_REASONS = ("ttl", "lru_bytes", "lru_admission", "unlink_failed", "orphan",
                   "min_park_tokens",
                   # t2653/F-523: o descarte pedido a mao (`POST /pool/vault/purge`) tem
                   # motivo proprio no historico duravel e no `/stats.evictions_history`.
                   "purge", "purge_contract")   # t2921: automatico (troca de contrato)


def history_bucket(totals: dict, reason: str) -> dict:
    n = int(totals.get(reason, {}).get("n", 0) or 0)
    b = int(totals.get(reason, {}).get("bytes", 0) or 0)
    return {"n": n, "bytes": b}


class VaultTierMixin:
    """Indice duravel + tier frio do cofre v4 (t2503/F-298; flags OFF por padrao)."""

    # -- t2503/F-298: indice duravel + tier frio -------------------------
    def _vault_record_eviction(self, sid: str, reason: str, dest: str, nbytes: int) -> None:
        """Conta o despejo no processo, grava o historico duravel e a metrica do destino."""
        self.vault_evictions[reason] = self.vault_evictions.get(reason, 0) + 1
        self._vault_deferred.pop(reason, None)
        index = getattr(self, "vault_index", None)
        if index is not None:
            index.record_eviction(sid, reason, dest, nbytes)
        metrics = self.metrics
        if metrics is not None and dest == "cold":
            # t2653/F-523: so' um DEMOTE de verdade conta transferencia (o `dest` e' so'
            # informativo no historico; tirar uma copia fria no descarte nao demove nada).
            self.metrics._safe(metrics.scheduler_vault_transfer, "demote", "ok")

    def _vault_apply_demotion(self, rec: SessionRecord, ref: dict, reason: str) -> bool:
        """Aplica uma copia fria concluida: libera o tmpfs e marca a sessao no frio.

        Se o registro mudou enquanto a copia rodava (save novo, sessao descartada), a
        geracao e' **obsoleta** e sai — nunca se aponta para um snapshot que ja' foi
        substituido. Devolve True quando o arquivo quente foi liberado.
        """
        cold = getattr(self, "vault_cold", None)
        sid = rec.session_id
        path = self._snapshot_file_of(rec)
        hot = str(ref.get("hot") or "")
        if cold is None or path is None or path.name != hot or rec.v4_snapshot is None:
            if cold is not None:
                cold.drop(ref)
            return False
        size = int(ref.get("size") or 0)
        try:
            path.unlink()
        except FileNotFoundError:
            pass
        except OSError as exc:
            log.warning("scheduler: cofre nao liberou %s apos a copia fria (%s); geracao "
                        "descartada e a sessao continua quente", path, type(exc).__name__)
            cold.drop(ref)
            return False
        rec.v4_cold = ref
        rec.v4_snapshot = None
        rec.v4_owner = ""
        rec.v4_facts = None
        rec.v4_layout = ""
        rec.v4_bytes = 0
        self._vault_index_put(rec)
        self._vault_record_eviction(sid, reason, "cold", size)
        log.info("scheduler: %s demovida para o frio (%s, %d bytes)", sid, reason, size)
        return True

    def _vault_apply_demotions(self) -> int:
        """Drena as copias frias concluidas desde a ultima varredura (t2503)."""
        cold = getattr(self, "vault_cold", None)
        if cold is None or not cold.active():
            return 0
        applied = 0
        for item in cold.drain():
            ref = item.get("ref")
            if not item.get("ok") or not isinstance(ref, dict):
                self._vault_deferred.pop(str(item.get("reason") or "lru"), None)
                if self.metrics is not None:
                    self.metrics._safe(self.metrics.scheduler_vault_transfer,
                                       "demote", "failed")
                continue
            rec = self.vault.get(str(item.get("sid") or ref.get("sid") or ""))
            if rec is None:
                cold.drop(ref)
                continue
            if item.get("keep_hot"):
                # t2716: `write_through` — o quente FICA e o registro aponta para as duas.
                if self._vault_apply_copy(rec, ref, str(item.get("reason") or "write_through")):
                    applied += 1
                continue
            if self._vault_apply_demotion(rec, ref, str(item.get("reason") or "lru")):
                applied += 1
        if applied:
            self._publish_vault_metrics()
        return applied

    def _vault_index_put(self, rec: SessionRecord) -> None:
        index = getattr(self, "vault_index", None)
        if index is not None:
            # t2728 (sugestao #2 da t2724): o ritmo medido da sessao vai junto — o boot nao
            # zera a cadencia de quem volta depois de um restart.
            politica = getattr(self, "vault_value", None)
            ritmo = None
            if politica is not None:
                try:
                    ritmo = politica.rhythm_of(rec.session_id)
                except Exception:             # noqa: BLE001 - indice e' otimizacao
                    ritmo = None
            index.put(rec, now=self.clock(), rhythm_s=ritmo)

    def _vault_index_del(self, session_id: str) -> None:
        index = getattr(self, "vault_index", None)
        if index is not None:
            index.delete(session_id)

    def _vault_forget(self, session_id: str) -> None:
        """Esquece a sessao do indice em memoria **e** do indice duravel."""
        self.vault.drop(session_id)
        self._vault_index_del(session_id)
        if self.virt.enabled:
            self.virt.forget(session_id)

    async def _vault_promote(self, rec: SessionRecord) -> bool:
        """Materializa a copia fria no tmpfs antes do restore (t2503/F-298).

        A copia roda fora do event loop (`asyncio.to_thread`): ~14 s para 3,4 GiB a
        238 MB/s (t2501 §2). A copia fria e' **removida** ao fim — o KV volta a viver num
        lugar so' (o tmpfs) e a sessao continua no cofre normal. Falha = `False` e a sessao
        cai no prefill (nunca restaura bytes errados).
        """
        cold = getattr(self, "vault_cold", None)
        if cold is None or not cold.active() or not isinstance(rec.v4_cold, dict):
            return False
        ref = rec.v4_cold
        handle = await asyncio.to_thread(cold.promote, rec)
        if not isinstance(handle, dict):
            if self.metrics is not None:
                self.metrics._safe(self.metrics.scheduler_vault_transfer,
                                   "promote", "failed")
            hot = str(ref.get("hot") or "")
            if not hot or not cold.owns(hot):
                rec.v4_cold = None
                self._vault_index_del(rec.session_id)
            self._publish_vault_metrics()
            return False
        rec.v4_cold = None
        rec.v4_snapshot = handle
        rec.v4_owner = rec.session_id
        rec.v4_bytes = int(handle.get("bytes") or 0)
        # t2741/t2738 #1: o quente herda as voltas de codec da geracao (o proximo `demote`
        # soma 1 so' se o codec rodar de novo).
        rec.v4_codec_laps = int(handle.get("codec_laps") or 0)
        self._vault_index_put(rec)
        self._publish_vault_metrics()
        if self.metrics is not None:
            self.metrics._safe(self.metrics.scheduler_vault_transfer, "promote", "ok")
            # t2716 #5: o prefetch do enfileiramento valeu? (`hit` = `os.replace` de uma
            # copia ja' pronta; `miss` = a copia foi paga no despacho).
            self.metrics._safe(self.metrics.scheduler_vault_transfer, "prefetch",
                               str(handle.get("prefetch") or "miss"))
        log.info("scheduler: %s promovida do frio (%d bytes)", rec.session_id, rec.v4_bytes)
        return True

    def recover_vault_index(self) -> int:
        """Boot: recupera as sessoes do indice duravel **antes** de qualquer poda (t2503).

        Devolve quantas sessoes voltaram ao `SessionVault`. Sem `vault.index.enabled` e'
        no-op (comportamento anterior: indice em memoria). Qualquer erro de leitura deixa
        o indice marcado (`recovered=False`) e a poda de orfaos fica suspensa — o silencio
        nao autoriza apagar KV bom.
        """
        index = getattr(self, "vault_index", None)
        cold = getattr(self, "vault_cold", None)
        if cold is not None and cold.active():
            cold.start()
        if index is None:
            return 0
        meta_rows = index.recover()
        restored = 0
        for meta in meta_rows:
            sid = str(meta.get("sid") or meta.get("session_id") or "")
            if not sid:
                continue
            if sid in self.vault.records:
                continue
            filename = str(meta.get("file") or "")
            cold_ref = meta.get("cold") if isinstance(meta.get("cold"), dict) else None
            in_cold = bool(cold_ref and cold is not None and cold.active()
                           and cold.owns(filename))
            if in_cold:
                ref = {"generation": str(cold_ref.get("generation") or ""),
                       "file": "state.bin", "hot": filename,
                       "size": int(cold_ref.get("size") or 0),
                       "sha256": str(cold_ref.get("sha256") or ""), "sid": sid,
                       "codec_laps": int(cold_ref.get("codec_laps") or 0),  # t2741
                       "state": "ready"}
                if not ref["generation"]:
                    continue
            else:
                path = self._snapshot_path(filename)
                if path is None:
                    continue
                try:
                    size = int(path.stat().st_size)
                except OSError:
                    continue          # arquivo sumiu: a poda por ausencia decide
                ref = {"filename": filename, "session_id": sid,
                       "tokens": int(meta.get("tokens") or 0), "bytes": size}
            rec = SessionRecord(session_id=sid, product=str(meta.get("product") or ""),
                                last_active_at=float(meta.get("last_active_at") or 0.0)
                                or self.clock())
            rec.tokens = int(meta.get("tokens") or 0)
            rec.v4_owner = str(meta.get("owner") or sid)
            # t2597: a identidade do layout sobrevive ao restart (o restore compara o blob
            # com o destino antes do POST); linha antiga sem o campo fica com "" e o
            # cabecalho do arquivo decide.
            rec.v4_layout = str(meta.get("state_layout") or "")
            # t2653/F-523: a procedencia tambem (o filtro por backend/familia do
            # `/pool/vault/purge` nao pode depender de o processo ter visto o save).
            origin = meta.get("origin")
            if isinstance(origin, dict):
                rec.v4_origin = {str(k): origin[k] for k in
                                 ("backend", "product", "family", "state_version")
                                 if k in origin}
            if in_cold:
                rec.v4_cold = ref
                rec.v4_codec_laps = int(ref.get("codec_laps") or 0)
                rec.v4_bytes = 0
            else:
                rec.v4_snapshot = ref
                rec.v4_bytes = int(ref.get("bytes") or 0)
            self.vault.records[sid] = rec
            # t2728: o ritmo persistido volta para a politica de valor (a sessao recuperada
            # nao e' "primeiro turno": a meia-vida rapida dela ja' foi medida antes).
            politica = getattr(self, "vault_value", None)
            if politica is not None and meta.get("rhythm_s"):
                try:
                    politica.adopt(sid, meta.get("rhythm_s"))
                except Exception:             # noqa: BLE001 - ritmo e' ganho, nao requisito
                    pass
            restored += 1
        self._vault_index_restored = restored
        # Linhas que nao voltaram (arquivo e copia fria sumiram) saem do indice: sao lixo
        # provado, e o `prune_orphan_snapshots` nao pode ser freado por elas.
        for meta in meta_rows:
            sid = str(meta.get("sid") or meta.get("session_id") or "")
            if sid and sid not in self.vault.records:
                index.delete(sid)
        if restored:
            log.info("scheduler: cofre recuperou %d sessao(oes) do indice duravel (%d fria(s))",
                     restored, sum(1 for r in self.vault.records.values()
                                   if isinstance(r.v4_cold, dict)))
            self._publish_vault_metrics()
        return restored

    def vault_budget(self) -> dict:
        """Orcamento do tmpfs (t2503/F-298; sugestao #7 da t2501) — uma conta, um lugar.

        t2511 #4: inclui a **folga viva** do save (`vault_floor()`), o numero que o
        `_vault_space_ok` exige antes de chamar a engine. Sem ela o relatorio prometia
        "cabe" para um teto que o primeiro save grande recusava.

        t2716 #2: inclui o teto das sessoes virtuais (G4b). Ele mora DENTRO do cofre (mesmo
        tmpfs), entao o relatorio publica o numero efetivo (`min`) e a violacao
        (`host_cap_ok`) — um `host_cap_bytes` maior que o cofre prometia espaco inexistente.

        t2720: inclui o `units.scheduler.checkpoint_limits` (teto do save completo por
        turno, t2616/C8) — `checkpoint_bytes` e `checkpoint_ok` na mesma leitura. Sem
        somar ao `budget_bytes`: o blob do turno mora DENTRO de `vault.max_bytes`.

        t2724 #1: com `vault.pool.enabled` o relatorio ganha o bloco `pool` (classes, pisos,
        tetos moles, area elastica e violacoes). `None` com a flag desligada: nesse caso a
        conta acima continua sendo a unica e nada muda para quem nao declarou o pool.
        """
        floor = self.vault_floor()
        virt = getattr(self, "virt", None)
        host_cap = int(virt.host_cap_bytes(int(self.cfg.vault.max_bytes))) if virt else 0
        return self.cfg.vault.budget_report(
            int(getattr(self, "_low_session_max_bytes", 0) or 0),
            floor_bytes=int(floor["bytes"]),
            floor_source=str(floor["source"]),
            host_cap_bytes=host_cap,
            checkpoint_limits=getattr(self.cfg, "checkpoint_limits", None),
            pool=self.vault_pool_report())

    #: Carencia da poda de orfaos do cofre, em segundos (t2509 #4).
    ORPHAN_GRACE_S = 60.0
    ORPHAN_GRACE_INDEX_S = 300.0

    def orphan_grace_s(self) -> float:
        """Carencia da `prune_orphan_snapshots` (t2509 #4): maior com o indice ligado.

        Sem indice, a posse e' so' a memoria do processo e 60 s cobrem um save em curso.
        Com o indice (t2503/F-298) a poda passa a confiar na lista gravada, e a janela
        entre o arquivo nascer e a linha entrar no sqlite e' o save inteiro: 300 s
        (default) para nao apagar KV de um save lento. `orphan_grace_s` explicito vence.
        """
        configurado = float(getattr(self.cfg.vault.index, "orphan_grace_s", 0.0) or 0.0)
        if configurado > 0:
            return configurado
        index = getattr(self, "vault_index", None)
        if index is not None and index.enabled:
            return float(self.ORPHAN_GRACE_INDEX_S)
        return float(self.ORPHAN_GRACE_S)

    def vault_saves(self) -> dict:
        """Saves do snapshot residente por resultado/motivo (t2509 #1).

        Forma **estavel** (contrato `/stats`): `ok`, `refused` com todos os motivos do pool
        (zeros inclusive) e `refused_total`. A fonte e' o contador do `Metrics` — o mesmo
        que vira `pool_scheduler_vault_saves_total` e sobrevive ao restart (t2401); sem
        `Metrics` (teste de unidade) a forma sai zerada.

        t2511 #5 (sugestao #5 da t2509): motivo **fora** de `SAVE_REFUSED_REASONS` nao vira
        chave nova aqui — uma chave dinamica reescreveria o contrato a cada motivo e o
        painel que agrupa por `reason` quebraria em silencio. O caminho de emissao
        (`units._refusal_reason`) so' produz motivos declarados; o que chegar aqui fora da
        lista fica no aviso do log e na serie Prometheus (rotulo cru), nao no `/stats`.
        """
        store = getattr(self.metrics, "scheduler_vault_saves", None)
        ok = 0
        refused = {reason: 0 for reason in SAVE_REFUSED_REASONS}
        if isinstance(store, dict):
            fora = set()
            for (result, reason), n in store.items():
                try:
                    n = int(n)
                except (TypeError, ValueError):
                    continue
                if str(result) == "ok":
                    ok += n
                elif str(result) == "refused":
                    if str(reason) not in refused:
                        fora.add(str(reason))
                        continue
                    refused[str(reason)] += n
            if fora:
                log.warning("scheduler: recusa de save com motivo fora do vocabulario %s "
                            "(nao entra no /stats; declare em SAVE_REFUSED_REASONS)",
                            sorted(fora))
        return {"ok": ok, "refused": refused, "refused_total": sum(refused.values())}

    def vault_floor(self) -> dict:
        """A folga UNICA do tmpfs e a chave que a decidiu (t2509 #7).

        `settings.min_free_bytes` > `vault.min_free_bytes` (quando difere do default) >
        `low_session_min_free_bytes` > default de 2 GiB. Sem `Settings` (scheduler de
        teste) vale `vault.min_free_bytes`, o comportamento anterior. O caminho low le' a
        MESMA resolucao (`LowSessions` usa `kv.snapshot.min_free_bytes`), entao os dois
        escritores nao podem mais divergir.
        """
        settings = getattr(self, "settings", None)
        if settings is None:
            nbytes = max(0, int(getattr(self.cfg.vault, "min_free_bytes", 0) or 0))
            return {"bytes": nbytes, "source": "vault"}
        nbytes, source = snaps.min_free_bytes(settings)
        return {"bytes": int(nbytes), "source": str(source)}

    def vault_history(self) -> dict:
        """Historico de despejos por motivo (sobrevive ao restart; t2501 sugestao #1)."""
        index = getattr(self, "vault_index", None)
        return index.eviction_totals() if index is not None else {}

    def _vault_demote(self, rec: SessionRecord, path, reason: str):
        """Tenta demover em vez de apagar (t2503/F-298).

        Devolve `-2` (copia em voo: **nao** apagar o quente), `bytes` (geracao ja' pronta:
        o quente pode sair agora) ou `None` (nao demove: cai no `unlink()` de hoje).
        """
        cold = getattr(self, "vault_cold", None)
        if cold is None or not cold.active() or path is None or rec.no_kv_persist:
            return None
        ref = cold.demote(rec, path, reason)
        if ref == DEFERRED:
            self._vault_deferred[reason] = self._vault_deferred.get(reason, 0) + 1
            log.debug("scheduler: cofre demovendo %s (fora do event loop); tmpfs fica "
                      "intacto ate a copia terminar", rec.session_id)
            return -2
        if isinstance(ref, dict):
            size = self._snapshot_size_of(rec)
            if self._vault_apply_demotion(rec, ref, reason):
                return size
        return None


    # -- t2503 passo 0 / t2509 #2: vítima pequena e folga do tmpfs -----
    #: t2511 #2: TTL da leitura de `/slots` reaproveitada pelo piso de park.
    #:
    #: Espelha `settings.probe_slots_ttl_s` (1,5 s) — o mesmo numero que o `ServerSlotProbe`
    #: ja' usa para o `/slots` do caminho quente. Sem `Settings` (scheduler de teste) vale
    #: este default.
    PARK_SLOTS_TTL_S = 1.5

    def _park_slots_ttl(self) -> float:
        """TTL (s) do cache de `/slots` do piso de park; `0` desliga o cache (t2511 #2)."""
        settings = getattr(self, "settings", None)
        if settings is not None:
            try:
                return max(0.0, float(getattr(settings, "probe_slots_ttl_s",
                                               self.PARK_SLOTS_TTL_S)))
            except (TypeError, ValueError):
                pass
        return float(self.PARK_SLOTS_TTL_S)

    def invalidate_park_slots(self, backend: str | None = None, slot: int | None = None) -> None:
        """Invalida o cache de `/slots` do piso de park (t2511 #2).

        Duas granularidades, porque o ganho do cache e' justamente um lote de despejos:

        * `slot` informado (escrita nossa naquele slot: park, descarte) — a leitura continua
          valendo para os **outros** slots da placa (o KV de um slot ocioso so' muda se
          alguem escrever nele), entao so' o par `(placa, slot)` vira "nao sei" ate' a
          proxima leitura;
        * `slot` ausente — derruba a leitura daquela placa (ou de todas, sem `backend`).
        """
        cache = getattr(self, "_park_slots_cache", None) or {}
        stale = getattr(self, "_park_slots_stale", None)
        if stale is None:
            stale = self._park_slots_stale = set()
        if backend is not None and slot is not None:
            stale.add((str(backend), int(slot)))
            return
        if backend is None:
            cache.clear()
            stale.clear()
            return
        for chave in [k for k in cache if k[0] == backend]:
            cache.pop(chave, None)
        for chave in [k for k in stale if k[0] == backend]:
            stale.discard(chave)

    def _invalidate_park_slots(self, backend: str, slot: int | None = None) -> None:
        """`invalidate_park_slots` tolerante a um scheduler sem o mixin (teste parcial)."""
        fn = getattr(self, "invalidate_park_slots", None)
        if fn is not None:
            fn(backend, slot)

    async def _park_slots_view(self, backend: str, model: str,
                               slot: int | None = None) -> list[dict] | None:
        """`/slots` do piso de park, com cache curto por placa (t2511 #2).

        Cada despejo consultava o `/slots` **de novo** (sugestao #2 da t2509): num lote de
        admissions no canario do G4b sao N leituras em sequencia para decidir sobre N
        vitimas que a mesma leitura ja' descrevia. Aqui a leitura vale por
        `_park_slots_ttl()` (1,5 s por padrao) e **por placa**: o unico consumidor e' o piso
        de park (`_slot_real_tokens`), que so' decide sobre slot **ocioso** — o KV de um
        slot ocioso nao cresce sozinho, e o slot em que nos mesmos escrevemos fica marcado
        em `_park_slots_stale` (a leitura deixa de valer para ele, nao para a placa).

        Leitura ilegivel (`None`) **nao** e' cacheada: "nao sei" tem que ser tentado de
        novo no proximo despejo (a regra nunca descarta por duvida).
        """
        chave = (str(backend), str(model))
        cache = getattr(self, "_park_slots_cache", None)
        if cache is None:
            cache = self._park_slots_cache = {}
        stale = getattr(self, "_park_slots_stale", None)
        if stale is None:
            stale = self._park_slots_stale = set()
        agora = float(self.clock())
        ttl = self._park_slots_ttl()
        if ttl <= 0:                          # kill switch: uma leitura por despejo
            try:
                return await self.slot_view(backend, model)
            except Exception:                 # noqa: BLE001 - leitura e' otimizacao
                return None
        if ttl > 0:
            guardado = cache.get(chave)
            limpo = slot is None or (str(backend), int(slot)) not in stale
            if guardado is not None and limpo and 0.0 <= agora - guardado[0] <= ttl:
                self._park_slots_reused = getattr(self, "_park_slots_reused", 0) + 1
                log.debug("scheduler: piso de park reaproveitou /slots de %s (%.2fs)",
                          backend, agora - guardado[0])
                return guardado[1]
        try:
            slots = await self.slot_view(backend, model)
        except Exception:                     # noqa: BLE001 - leitura e' otimizacao
            return None
        if slots:
            cache[chave] = (agora, slots)
            # leitura nova: as marcas de "nao sei" daquela placa estao cobertas por ela
            for marca in [m for m in stale if m[0] == str(backend)]:
                stale.discard(marca)
            # teto do cache: um par (placa, modelo) por placa do parque na pratica; o corte
            # existe para uma config com muitos modelos nao crescer sem limite.
            while len(cache) > 32:
                cache.pop(next(iter(cache)))
        return slots
    async def _slot_real_tokens(self, backend: str, model: str, slot: int) -> tuple[int, str] | None:
        """Tokens REAIS do KV no slot da vitima, lidos do `/slots` (t2509 #2).

        O piso de park (`virtual_slots.min_park_tokens`) comparava o **estimado** do
        pedido (`est_prompt_tokens + max_tokens`, o `tokens` do registro do cofre) — que
        num one-shot do Hermes e' maior que o KV real e fazia a sessao de ~560 tokens
        **estacionar** 188,5 MiB de overhead fixo (o defeito que o passo 0 da t2503
        atacou). A medicao real vem do mesmo `slot_tokens` que a reconciliacao usa
        (`n_prompt_tokens`/`n_cached_tokens`/`prompt_n`/`cache_n` e, sem tarefa,
        `kv_capacity`).

        t2511 #2: a leitura passa pelo cache curto de `_park_slots_view` (N despejos no
        mesmo lote = 1 RTT).

        Devolve `(tokens, origem)` ou `None` quando **nao da' para saber** — backend sob
        fence, `/slots` mudo, slot com tarefa em voo, slot fora do `/slots` ou sem
        contador nenhum. Nunca inventa: a regra de descarte nao age por duvida.
        """
        try:
            slots = await self._park_slots_view(backend, model, slot)
        except Exception:                     # noqa: BLE001 - leitura e' otimizacao
            return None
        if not slots:
            return None
        for item in slots:
            if not isinstance(item, dict):
                continue
            try:
                sid = int(item.get("id", -1))
            except (TypeError, ValueError):
                continue
            if sid != int(slot):
                # t2511: o `/slots` lista os slots **na ordem**, entao a vitima raramente e'
                # o primeiro item — o `return None` daqui fazia a medicao valer so' para o
                # slot 0 (o piso caia no registro para todos os outros).
                continue
            if item.get("is_processing"):
                return None
            tokens, origem = slot_tokens(item)
            if origem in ("task", "kv_capacity"):
                return tokens, origem
            if origem == "kv_vazio":
                # t2520: o engine AFIRMA que o KV deste slot esta vazio (`used_cells` 0) —
                # isso e' dado, nao duvida. Antes caia no `return None` de "nao sei" e o
                # piso/park usava o `tokens` ESTIMADO do registro, tentando salvar um slot
                # vazio: `sem_tokens (kv_vazio)` e, no despejo, `park_failed` -> 503.
                return 0, origem
            return None
        return None

    async def _victim_real_tokens(self, board, slot: int, victim) -> tuple[int, str]:
        """Tokens REAIS da vitima: `/slots` manda, registro do cofre e' o fallback (t2509 #2).

        t2520 #1: devolve `(0, "kv_vazio")` quando o engine AFIRMA que o slot esta vazio —
        e' dado, nao duvida, e quem chama libera o slot sem save.
        """
        tokens, origem = int(getattr(victim, "tokens", 0) or 0), "registro"
        medido = await self._slot_real_tokens(board.backend, board.model, slot)
        return medido if medido is not None else (tokens, origem)

    def _discard_small_victim(self, board, slot: int, previous: str, victim, min_park: int,
                              *, tokens: int | None = None, origem: str = "registro") -> None:
        """Sessao one-shot abaixo de `virtual_slots.min_park_tokens`: libera sem save.

        Nao e' falha de park nem despejo: o KV pequeno e' jogado fora de proposito (o
        overhead fixo do snapshot do 35B, 188,5 MiB, e' ordens de grandeza maior que o KV
        de um prompt de ~560 tokens). Se a sessao tinha um snapshot antigo no cofre, ele
        tambem sai (com demote, se o tier frio estiver ligado).
        """
        self.virt.note_discarded_small()
        medido = int(tokens if tokens is not None else getattr(victim, "tokens", 0) or 0)
        log.info("scheduler: sessoes virtuais: %s tem %d tokens (%s) < min_park_tokens=%d; "
                 "descartada sem save (slot %s/%s liberado)", previous, medido, origem,
                 min_park, board.backend, slot)
        self._release_victim_vram(board, slot, previous, "min_park_tokens")

    def _discard_empty_victim(self, board, slot: int, previous: str, victim=None,
                              *, origem: str = "kv_vazio") -> None:
        """t2520: a vitima nao tem KV nenhum no slot — libera o slot **sem** save.

        O pool registrou a posse do slot (`board.slot_sessions`/`slot_tokens`) no ultimo
        turno e a engine perdeu/largou esse KV depois (eviccao do `--cache-ram` do
        llama-server, restore que nao restaurou, restart sem troca de epoch). O `/slots`
        afirma `kv_vazio`; tentar salvar isso virava `sem_tokens (kv_vazio)` e, com
        `refuse_on_save_failure`, `VirtualSlotRefused(park_failed)` -> o pedido que estava
        ENTRANDO tomava 503 (e no caminho de migracao, 500) por um KV que nao existe.

        Antes de corrigir: journal do control-host de 01/12, `rtx3090-27b slot 1` a cada troca de
        slot, com um 500 de 3,5 min no meio. Depois: linha unica em INFO, slot liberado e
        o pedido segue frio.
        """
        self.virt.note_discarded_empty()
        log.info("scheduler: sessoes virtuais: %s sem KV no slot %s/%s (%s; o engine ja' "
                 "tinha largado); slot liberado sem save e a sessao segue fria",
                 previous, board.backend, slot, origem)
        self._release_victim_vram(board, slot, previous, "empty")

    def _release_victim_vram(self, board, slot: int, previous: str, reason: str) -> None:
        """Tira a vitima da VRAM sem save: board, indice do cofre e tabela virtual."""
        # O slot sai primeiro: `_session_resident` consulta o board, e o registro da
        # sessao descartada nao pode ser confundido com residente.
        if board.slot_sessions.get(slot) == previous:
            board.clear_slot(slot)
        rec = self.vault.get(previous)
        deferred = False
        if rec is not None:
            if rec.v4_snapshot is not None:
                deferred = self._evict_snapshot(rec, reason) == -2
            if not deferred and not self._session_resident(rec):
                self._vault_forget(previous)
        self.virt.forget(previous)
        if self.metrics is not None:
            self.metrics._safe(self.metrics.scheduler_virtual_eviction,
                               board.backend, reason, "discarded")

    def _vault_need_bytes(self, rec) -> int:
        """Bytes que o save/park da sessao deve ocupar (medido ou modelo do produto)."""
        if rec is None:
            return 0
        nbytes = int(getattr(rec, "v4_bytes", 0) or 0)
        if nbytes > 0:
            return nbytes
        try:
            return int(self.virt.kv_bytes(int(getattr(rec, "tokens", 0) or 0),
                                          getattr(rec, "product", "") or ""))
        except Exception:                 # noqa: BLE001 - estimativa nunca derruba o save
            return 0

    def _vault_free_bytes(self) -> int | None:
        """Espaco livre REAL no filesystem do cofre (`None` = nao deu para medir)."""
        directory = self.snapshot_dir
        if not directory:
            return None
        try:
            import shutil

            return int(shutil.disk_usage(directory).free)
        except OSError:
            return None

    def _vault_space_ok(self, need: int) -> bool:
        """Guarda de espaco livre antes de qualquer save/park do cofre (t2503 passo 0b).

        Exige `vault.min_free_bytes` de folga **depois** do save. Sem folga, despeja LRU
        (respeitando protegidas/troca de setup, como o `sweep_vault`) e mede de novo. Nao
        mede -> nao bloqueia (comportamento anterior: o ENOSPC da engine continua sendo o
        sinal, mas so' quando nao ha' como ler o mount).
        """
        free = self._vault_free_bytes()
        if free is None:
            return True
        # t2509 #7: uma folga so' para o cofre e a faixa low (resolvida em `kv/snapshot.py`)
        minimo = int(self.vault_floor()["bytes"])
        need = max(0, int(need or 0))
        if free - need >= minimo:
            return True
        if self.switching is None:
            falta = (need + minimo) - free
            self._vault_make_room(max(0, self.vault_bytes() - falta))
        free2 = self._vault_free_bytes()
        if free2 is None:
            return True
        if free2 - need < minimo:
            log.warning("scheduler: cofre sem folga no tmpfs (%d livre, precisa %d + %d); "
                        "save/park recusado antes de chamar a engine", free2, need, minimo)
            return False
        return True


    def _adopt_board_owner(self, board, slot: int, session_id: str, *, origem: str = "admission",
                           tokens: int | None = None):
        """Adota no cofre a posse que o `BoardState` ja' exerce (t2589).

        O board e' quem escreve `slot -> sessao` no despacho (`_bind_slot_owner`); quando o
        cofre nao tem a sessao como `vram` — registro nunca criado, reconciliacao que marcou
        `absent` (`slot_de_outra_sessao`/`sem_kv_no_engine`) ou despejo seguido de restore —
        as duas visoes divergem e o slot fica **nao-despejavel para sempre**: a admissao
        recusava `victim_busy` a cada pedido novo com os outros slots ociosos (198 recusas
        em 3 h em 03/12). Adotar usa os tokens que o proprio board ja' contabiliza (e, para
        a estimativa de bytes, o `v4_bytes` medido do cofre quando existe).

        Nao e' licenca para despejar sessao em voo: quem chama so' chega aqui depois de
        `victim_block` dizer `absent` — `busy`/`inflight`/`immovable` continuam recusando.

        t2605: a linha de log diz **de onde veio** a adocao (`origem=admission|reconcile`)
        e as marcas recentes da placa (epoch, ultima troca de setup/migracao/reconciliacao).
        Sem isso o journal mostrava a adocao e escondia o produtor da divergencia.
        """
        rec = self.vault.get(session_id)
        if tokens is None:
            tokens = int(board.slot_tokens.get(slot, 0) or 0)
            if int(tokens) <= 0 and rec is not None:
                tokens = int(getattr(rec, "tokens", 0) or 0)
        victim = self.virt.mark_resident(
            session_id, board.backend, slot, tokens,
            nbytes=int(getattr(rec, "v4_bytes", 0) or 0) if rec is not None else 0,
            movable=not bool(getattr(rec, "no_kv_persist", False) if rec is not None else False),
        )
        self.virt.note_adopted()
        if self.metrics is not None:
            self.metrics._safe(self.metrics.scheduler_virtual_eviction,
                               board.backend, origem, "adopt")
        marcas = self.virt.origin_marks(board.backend, session_id)
        log.info("scheduler: sessoes virtuais: posse de %s em %s/%s adotada do board "
                 "(%d tokens; origem=%s; epoch=%s; marcas: %s)",
                 session_id, board.backend, slot, int(tokens or 0), origem,
                 board.slotops_epoch or board.engine_epoch or "-", marcas or "nenhuma")
        return victim

    def _adopt_board_owners(self, board, occupied: dict[int, int]) -> list[str]:
        """Adota no cofre as posses que o board exerce e o `/slots` confirma (t2605).

        Chamado pela reconciliacao (`_reconcile_virtual_board`) **antes** do `reconcile`:
        quem o engine confirma com `tokens > 0` vira `vram` em vez de ser rebaixado, e a
        sessao que estava naquele slot com registro velho e' rebaixada logo depois pelo
        proprio `reconcile` (`slot_de_outra_sessao`). Assim a divergencia morre na
        reconciliacao, sem depender de um pedido novo chegar para "adotar" na admissao.
        """
        if not self.virt.applies(board.backend, board.product):
            return []
        owners = {int(k): v for k, v in board.slot_sessions.items() if v}
        adotadas = self.virt.adoption_candidates(
            board.backend, slots_total=board.slots_total, occupied=occupied, owners=owners)
        for slot, sid, tokens in adotadas:
            self._adopt_board_owner(board, slot, sid, origem="reconcile", tokens=tokens)
        if adotadas:
            log.warning("scheduler: reconciliacao das sessoes virtuais em %s adotou %d "
                        "posse(s) do board que o /slots confirmou (%s)", board.backend,
                        len(adotadas), ",".join(f"{s[:8]}@{sl}" for sl, s, _t in adotadas))
        return [sid for _slot, sid, _tokens in adotadas]

    def _settle_evicted_slot(self, board, slot: int, session_id: str, *, parked: bool) -> None:
        """Fecha a posse de um slot despejado por `evict_unified_if_needed` (t2605).

        O `BoardState.evict_unified_if_needed` limpa o slot **antes** do save (o KV
        unificado precisa sair agora) e quem despeja e' o `_finalize_dispatch`. Quando o
        save falha — ou a sessao e' `no_kv_persist` — o cofre ficava dizendo `vram` num
        slot que o board ja' nao reconhecia: a producao disso e' exatamente o
        `slot_de_outra_sessao` que a reconciliacao rebaixava depois (9 linhas no journal do
        control-host, 8 delas desse tipo). Aqui a visao do cofre acompanha o board: snapshot vivo
        => `host`; sem snapshot => a sessao nao esta' em lugar nenhum (`absent`).
        """
        rec = self.virt.get(session_id)
        if rec is None or parked:
            return                    # `_park_session` ja' marcou `host`
        if board.slot_sessions.get(slot) == session_id:
            return                    # o board nao soltou o slot: nada divergiu
        vault_rec = self.vault.get(session_id)
        tem_snapshot = (vault_rec is not None
                        and self._snapshot_belongs_to(vault_rec, session_id))
        if tem_snapshot:
            self.virt.mark_parked(session_id, int(vault_rec.v4_bytes or 0),
                                  int(vault_rec.tokens or 0), now=self.clock())
        else:
            self.virt.forget(session_id)
        log.info("scheduler: sessoes virtuais: posse de %s em %s/%s fechada apos despejo "
                 "unificado sem save (%s)", session_id, board.backend, slot,
                 "snapshot no cofre" if tem_snapshot else "sem snapshot")

    def _slots_diag(self, board) -> str:
        """Radiografia dos slots desta placa para o journal (t2589).

        `slot0=ociosa,slot1=em_voo,slot2=ociosa` — sem isso o journal dizia apenas
        `victim_busy` e escondia que havia vitima ociosa na mesma placa.
        """
        rotulo = {"": "ociosa", ABSENT: "sem_posse", "busy": "em_uso",
                  "inflight": "em_voo", "immovable": "imovel"}
        saida = []
        inflight = set(self._inflight_sessions)
        for slot in range(board.slots_total):
            sid = board.slot_sessions.get(slot)
            if sid is None:
                saida.append(f"slot{slot}=vazio")
                continue
            if slot in board.slot_busy:
                saida.append(f"slot{slot}=em_uso")
                continue
            motivo = victim_block(self.virt.get(sid), set(), inflight)
            saida.append(f"slot{slot}={rotulo.get(motivo, motivo)}")
        return ",".join(saida)

    async def _park_slot_for(self, board, slot: int, session_id: str) -> None:
        """Antes de ligar `session_id` ao slot, tira de la a sessao residente (se houver).

        O despejo so cai sobre sessao **ociosa** (nunca em voo/fila/migracao) e respeita o
        teto do cofre; sem vitima possivel a admissao recusa em vez de sobrescrever.

        t2589 (03/12, 198 recusas `victim_busy` em ~3 h com slots ociosos ao lado):
        (1) a vitima era escolhida **antes** de saber se podia sair, entao o desempate por
        custo podia apontar um slot nao-despejavel (`_victim_rank` agora devolve `None`
        para esses e o pedido espera na fila); (2) a posse que o `BoardState` ja' exerce
        (slot -> sessao, escrito no despacho) nao era adotada quando o cofre nao a tinha
        como **residente** — reconciliacao/migracao/troca de setup deixam o slot com dono no
        board e o registro `absent` no cofre, e aí todo pedido novo tomava 503 para sempre.
        Adotar e' ler a autoridade certa, nao inventar: sem esta linha o slot nao tem como
        ser liberado por ninguem.

        Ownership do metodo: mora aqui (nao no `vault.py`) porque o `vault.py` tem teto de
        900 linhas (`tests/test_t2497_scheduler_package.py`) e este mixin ja' e' o dono das
        vitimas (`_discard_*`, `_release_victim_vram`).
        """
        if not self.virt.applies(board.backend, board.product):
            return
        previous = board.slot_sessions.get(slot)
        if previous is None or previous == session_id:
            return
        busy, inflight = self._virt_busy_sessions(board, exclude_slot=slot)
        victim = self.virt.get(previous)
        block = victim_block(victim, busy, inflight)
        if block == ABSENT:
            victim = self._adopt_board_owner(board, slot, previous)
            block = victim_block(victim, busy, inflight)
        if block:
            # t2589: o motivo da recusa continua `victim_busy` para `busy`/`inflight` (as
            # series/alertas do canario t2314 e o 503 do cliente dependem desse rótulo); o
            # motivo PRECISO vai na metrica (`skip_busy`/`skip_inflight`) e no log abaixo.
            motivo = "victim_immovable" if block == "immovable" else "victim_busy"
            self.virt.note_refused(motivo)
            if self.metrics is not None:
                self.metrics._safe(self.metrics.scheduler_virtual_eviction,
                                   board.backend, "admission", f"skip_{block}")
            log.info("scheduler: sessoes virtuais: slot %s de %s nao pode ser despejado "
                     "(%s; dono %s); da placa: %s", slot, board.backend, block, previous,
                     self._slots_diag(board))
            raise VirtualSlotRefused(motivo)
        # t2503 passo 0 (a): sessao one-shot nao estaciona. O overhead fixo do snapshot do
        # 35B e' 188,5 MiB (t2311): ~100 chamadas de ~560 tokens do Hermes por 2 h
        # estacionavam 13,6 GiB de nada. A vitima abaixo do piso e' **descartada** — o slot e'
        # liberado sem save e sem chamar a engine. Tokens 0 = desconhecido: nao descarta.
        # t2520: a mesma leitura decide o `kv_vazio` (engine AFIRMA slot vazio): libera sem
        # save e segue frio, em vez de tentar salvar vazio e devolver 503.
        min_park = int(getattr(self.cfg.virtual_slots, "min_park_tokens", 0) or 0)
        if min_park > 0:
            # t2509 #2: o piso compara o KV **real** do slot (nao so' o estimado do
            # pedido). Sem leitura confiavel de `/slots` vale o registro do cofre, como
            # antes — a regra nunca descarta por duvida.
            tokens, origem = await self._victim_real_tokens(board, slot, victim)
            if tokens <= 0 and origem == "kv_vazio":
                # t2520 #1: o engine largou o KV depois do ultimo turno; sem isso o park
                # tentava salvar vazio -> `sem_tokens (kv_vazio)` -> 503 no pedido.
                self._discard_empty_victim(board, slot, previous, victim, origem=origem)
                self._invalidate_park_slots(board.backend, slot)
                return
            if 0 < tokens < min_park:
                self._discard_small_victim(board, slot, previous, victim, min_park,
                                           tokens=tokens, origem=origem)
                # t2511 #2: o slot acabou de ser liberado; a leitura que sustentou a
                # decisao deixa de descrever a placa.
                self._invalidate_park_slots(board.backend, slot)
                return
        # F-258/t2514: medido quando existe; senao o modelo COM FOLGA. Subestimar aqui e'
        # o que fazia o cofre passar do teto (a estimativa liberava espaco que o arquivo
        # real, com sidecars, nao cabia).
        reclaim = self.virt.reclaim_bytes(victim.nbytes, victim.tokens,
                                          victim.product)
        # t2616/C7: teto do park **por produto** (o global e' o pior caso do 35B, 3,5 GiB);
        # um slot cheio de outro produto (Inkling 131k = 4,63 GiB) nao cabe nele e virava
        # `too_large` — a sessao caia em prefill frio por dimensionamento, em silencio.
        park_teto = self.virt.park_ceiling(victim.product)
        if park_teto > 0 and reclaim > park_teto:
            self.virt.note_refused("too_large")
            raise VirtualSlotRefused("too_large")
        cap = self.virt.host_cap_bytes(int(self.cfg.vault.max_bytes))
        if cap > 0 and self.vault_bytes() + reclaim > cap:
            # t2491: abrir espaco despejando snapshots ociosos (LRU) antes de recusar; sem
            # isso o cofre entre (cap - reclaim) e cap nunca era varrido e toda sessao nova
            # tomava 503 (30/11, cofre cheio de 27B ocioso recusando o 35B do Hermes).
            self._vault_make_room(cap - reclaim, exclude={previous})
        if cap > 0 and self.vault_bytes() + reclaim > cap:
            self.virt.note_refused("host_cap")
            raise VirtualSlotRefused("host_cap")
        await self._park_session(board.backend, slot, previous, board.model,
                                 reason="eviction", need_bytes=reclaim)
        # F-258/t2514: o tamanho REAL (bin + sidecars) pode passar a estimativa usada acima;
        # o teto e' medido em bytes de arquivo, entao o excedente sai agora (LRU).
        vaultsize.close_ceiling(self, cap, exclude={previous})
        if board.slot_sessions.get(slot) == previous:
            board.clear_slot(slot)
        # t2511 #2: o save/restore mudou o conteudo do slot (e do cofre); o cache curto do
        # `/slots` do piso de park nao vale mais para esta placa.
        self._invalidate_park_slots(board.backend, slot)
