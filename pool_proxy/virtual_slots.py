"""G4b (t2299) — sessoes virtuais acima de `np`: politica de residencia e despejo.

O que este modulo e: **politica pura** (sem I/O e sem HTTP) para N sessoes sobre `np`
slots fisicos. Nada aqui toca o engine; quem executa o save/restore v4 e o
`scheduler.py` (`ParkStateTransport.save_v4`/`restore_v4`, o mesmo caminho do handoff e
da migracao any-to-any). Ligado por config (`units.scheduler.virtual_slots.enabled`),
**desligado por padrao**: com `enabled: false` o scheduler chama exatamente o caminho de
antes da t2299 (o pool nunca chama este modulo) e o argv das engines nao muda.

Desenho (P1 do brief; detalhe em `ai_docs/reports/data-diag/t2299-g4b-p0-p2.md`):

* unidade de residencia = **sessao inteira**. A sessao esta em `vram` (num slot fisico),
  em `host` (snapshot v4 no cofre, `unit-*.bin` em `/kvslots/handoff`) ou `absent`.
  Nunca ha sessao parcialmente residente: o `llama_state_seq` v4 e indivisivel.
* `np` e `ctx` **nao mudam**. O ganho e capacidade de sessao (N > np), nao ctx por slot.
  A trava do parque (`containers/amd/hip-35b/35b.env`: `U_HIP_CTX=786432`, `U_HIP_NP=3`)
  e um invariante testado, nao um ajuste desta politica.
* despejo **CLOCK** (relogio de segunda chance) por placa, com bit de referencia ligado
  a cada requisicao atendida. A mao varre so residentes **sem tarefa** (`is_evictable`):
  sessao em voo, na fila ou em migracao nunca e despejada — nem para "abrir espaco".
* ao admitir uma sessao que esta em `host`, o snapshot v4 e restaurado no slot liberado
  (caminho que o scheduler ja tem). A latencia de restore e **estimada** aqui para
  admissao/backpressure; o numero medido vem do proprio restore (`restore_s`).
* teto de host: `host_cap_bytes` (0 = `units.scheduler.vault.max_bytes`). Sem espaco no
  cofre para despejar, a admissao **recusa com motivo explicito** (`reason="host_cap"`)
  em vez de descartar a sessao em silencio — a regra "nunca descartar sessao com
  `id_slot` fixo" da t2247 §2.A.
* privacidade: `no_kv_persist` nunca e despejada para host (o KV dela nao pode sair da
  VRAM); a politica a marca `unmovable` e a admissao de quem colidir com ela recusa.

Numeros usados nas estimativas (medidos, nao inventados):

| ancora | tokens | bytes | tempo | taxa |
|---|---:|---:|---:|---:|
| **35B no par AMD** (RX+MI50, J1 da t2311) 8k | 8 153 | 289,4 MiB | save 0,40 s / restore 0,34 s | ~1 030 / ~950 MB/s |
| **35B no par AMD** 65k | 65 480 | 999 MiB | 0,94 s / 0,83 s | ~1 100 / ~1 250 MB/s |
| **35B no par AMD** 250k | 250 018 | 3 283 MiB | 3,36 s / 3,79 s | ~1 030 / ~910 MB/s |
| restore local 3090 (27B, turno quente) | 19 800 | 689 MB | 0,8 s | ~860 MB/s |
| restore 3090 -> MI50 (27B) | 19 800 | 689 MB | 20,8 s | ~33 MB/s |
| restore na MI50 (27B, KV split tensor) | 24 500 | 853 MB | 26-38 s | 22-33 MB/s |

O `restore` do estado e copia de KV quantizado por tensor, nao `cudaMemcpy` de um bloco: por
isso a taxa local fica abaixo do PCIe. As tres primeiras linhas sao a **medicao do J1 da
t2311** (15 pontos, mediana de 3 por tamanho, arquivo no tmpfs): o par AMD restaura a
**~950 MB/s** e salva a **~1 030 MB/s**, nao os 27 MB/s da MI50 sozinha. Os 27 MB/s
continuam como ancora de pior caso do 27B (`profile="mi50"`), nao do 35B.

O modelo de bytes do snapshot v4 do 35B tambem e medido (J1, residuo zero nos 5 pontos):
`188,5 MiB + 12 980 B/token` — o coeficiente inclui os 10 880 B/token do KV principal
mais **2 048 B/token do KV do draft MTP**, que viaja no mesmo blob. Uma sessao no teto do
slot (262 144 tokens) tem **3,35 GiB** e volta em ~3,8 s, nao os 2,65 GiB / ~105 s do
modelo antigo (P1 da t2299, ~35x pessimista na latencia).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

log = logging.getLogger("pool_proxy.virtual_slots")

#: Campos de `/slots` que dizem quantos tokens a **tarefa** do slot processou. A engine do
#: 35B (fork `mhip`) **nao** os publica para um slot restaurado que ainda nao serviu um
#: turno (`t2393/BUG-1`: `/slots` do slot 0 saiu so com `kv_capacity`), e por isso o save
#: do despejo devolvia `None` em silencio.
TOKEN_FIELDS = ("n_prompt_tokens", "n_cached_tokens", "prompt_n", "cache_n")


def _as_int(value: Any) -> int:
    """Inteiro tolerante (o `/slots` de engine antiga devolve string, `null` ou ausente)."""
    if type(value) is int:
        return value
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def slot_tokens(slot: Any) -> tuple[int, str]:
    """Tokens de KV ocupando o slot e **de onde** veio o numero (t2395/F-051).

    Ordem: (1) contadores da tarefa (`n_prompt_tokens`/`n_cached_tokens`/`prompt_n`/
    `cache_n`); (2) `kv_capacity.used_cells`/`seq_cells` — a ocupacao **real** do KV, que a
    engine publica mesmo para um slot restaurado e sem tarefa; (3) 0.

    Devolve `(tokens, origem)` com origem em `task`, `kv_capacity`, `kv_vazio` (o engine
    afirma que o KV do slot esta vazio) ou `sem_contadores` (nao ha dado nenhum: o
    chamador decide o fallback — nunca inventar token em silencio).
    """
    if not isinstance(slot, dict):
        return 0, "sem_contadores"
    n = max((_as_int(slot.get(k)) for k in TOKEN_FIELDS), default=0)
    if n > 0:
        return n, "task"
    kv = slot.get("kv_capacity")
    if isinstance(kv, dict) and kv.get("known"):
        cells = max(_as_int(kv.get("used_cells")), _as_int(kv.get("seq_cells")))
        return (cells, "kv_capacity") if cells > 0 else (0, "kv_vazio")
    return 0, "sem_contadores"

#: Termo fixo do snapshot v4 do 35B: 188,5 MiB de estado **nao-KV** (recurrent/GDN + os
#: metadados do checkpoint). Medido no J1 da t2311 com residuo zero nos 5 tamanhos.
KV_BASE_BYTES_35B = 197_656_576          # 188,5 MiB
#: Coeficiente do snapshot v4 do 35B por token: 10 880 B/token do KV principal (q8_0,
#: 10 camadas de atencao: 2 kv-heads x 256 x (K+V) x 10 x 1,0625; conferido contra a
#: producao em 786 432 tokens = 8 160 MiB, 5712 na RX + 2448 na MI50 da t2283 §2) **mais
#: 2 048 B/token do KV do draft MTP** (1 536 MiB so na MI50), que viaja no mesmo blob do
#: `llama_state_seq` v4. Total medido: `188,5 MiB + 12 980 B/token` (t2311 §3).
KV_BYTES_PER_TOKEN_35B = 12_980
#: KV por token do 27B (estimativa por forma, t2247 §1.3): 16 camadas x 2 x 4 x 256 x 1,0625.
#: O 27B nao tem termo fixo medido: o modelo dele e so o KV.
KV_BYTES_PER_TOKEN_27B = 34_816

#: Taxas medidas (MB/s) para o save/restore de estado v4, por perfil.
#: `amd_pair` e a medicao do **35B no par RX+MI50** (J1 da t2311, medianas por ponto:
#: restore 906-1 290, save 766-1 114 MB/s) e e o default desta politica. `mi50`/`cross`
#: seguem como pior caso medido do 27B (split tensor por PCIe); `3090` e o turno quente.
RESTORE_MBPS = {"3090": 860.0, "mi50": 27.0, "cross": 33.0, "amd_pair": 950.0}
SAVE_MBPS = {"3090": 400.0, "mi50": 180.0, "cross": 180.0, "amd_pair": 1_030.0}
#: Perfil default das estimativas (o 35B no par AMD e o unico caso medido no pool hoje).
DEFAULT_PROFILE = "amd_pair"

VRAM = "vram"
HOST = "host"
ABSENT = "absent"


class VirtualSlotRefused(RuntimeError):
    """Admissao recusada pela politica de sessoes virtuais (vira 503 com motivo)."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(f"virtual_slots: {reason}")


@dataclass
class Resident:
    """Uma sessao na tabela de posse. `slot` so existe quando `state == "vram"`."""

    session_id: str
    product: str = ""
    state: str = ABSENT
    backend: str | None = None
    slot: int | None = None
    tokens: int = 0
    nbytes: int = 0
    ref: bool = False          # bit de referencia do CLOCK
    used_seq: int = 0          # ordem de uso (desempate deterministico)
    last_active_at: float = 0.0
    movable: bool = True       # False = no_kv_persist (nunca sai da VRAM)


@dataclass(frozen=True)
class AdmissionDecision:
    """Resultado de `plan_admission`: o que fazer com o pedido, sem executar nada."""

    action: str                 # "resident" | "restore" | "park_then_admit" | "refuse"
    session_id: str
    backend: str | None = None
    slot: int | None = None
    victim: Resident | None = None
    restore_bytes: int = 0
    restore_s: float = 0.0
    reason: str = ""

    @property
    def refused(self) -> bool:
        return self.action == "refuse"


@dataclass
class VirtualSlotsStats:
    evictions: int = 0
    parks: int = 0
    park_failures: int = 0
    restores: int = 0
    restore_bytes: int = 0
    restore_s: float = 0.0
    reconciled: int = 0
    #: t2503 passo 0 (a): vítimas pequenas descartadas sem save (`< min_park_tokens`).
    discarded_small: int = 0
    refused: dict[str, int] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "evictions": self.evictions, "parks": self.parks,
            "park_failures": self.park_failures, "restores": self.restores,
            "restore_bytes": self.restore_bytes, "restore_s": round(self.restore_s, 3),
            "reconciled": self.reconciled,
            "discarded_small": self.discarded_small,
            "refused": dict(sorted(self.refused.items())),
        }


class VirtualSlotPolicy:
    """Tabela de posse + CLOCK de despejo. Deterministico e sem I/O.

    O scheduler e o dono unico da tabela: `note_request` a cada lease entregue,
    `mark_resident` ao ligar a posse do slot, `mark_parked` depois do save v4 e
    `forget` quando o snapshot morre (TTL/LRU do cofre, restart de engine).
    """

    def __init__(self, cfg, clock=None) -> None:
        self.cfg = cfg
        self.clock = clock
        self.sessions: dict[str, Resident] = {}
        self.stats = VirtualSlotsStats()
        self._hand: dict[str, int] = {}      # backend -> proximo slot do ponteiro
        self._seq = 0

    # -- config ---------------------------------------------------------
    @property
    def enabled(self) -> bool:
        return bool(getattr(self.cfg, "enabled", False))

    def host_cap_bytes(self, vault_cap: int = 0) -> int:
        cap = int(getattr(self.cfg, "host_cap_bytes", 0) or 0)
        return cap if cap > 0 else max(0, int(vault_cap))

    # -- tabela ---------------------------------------------------------
    def get(self, session_id: str) -> Resident | None:
        return self.sessions.get(session_id)

    def ensure(self, session_id: str, product: str = "") -> Resident:
        rec = self.sessions.get(session_id)
        if rec is None:
            rec = Resident(session_id=session_id, product=product)
            self.sessions[session_id] = rec
        elif product and not rec.product:
            rec.product = product
        return rec

    def residency(self, session_id: str) -> str:
        rec = self.sessions.get(session_id)
        return rec.state if rec is not None else ABSENT

    def note_request(self, session_id: str, product: str = "", now: float = 0.0) -> Resident:
        """Bit de referencia do CLOCK: toda requisicao atendida "segura" a sessao."""
        rec = self.ensure(session_id, product)
        rec.ref = True
        self._seq += 1
        rec.used_seq = self._seq
        rec.last_active_at = float(now or 0.0)
        return rec

    def mark_resident(self, session_id: str, backend: str, slot: int, tokens: int,
                      *, nbytes: int = 0, movable: bool = True) -> Resident:
        rec = self.ensure(session_id)
        other = self.sessions.get(session_id)
        if other is not None and other.state == VRAM and (other.backend, other.slot) != (backend, slot):
            log.warning("virtual_slots: %s estava em %s/%s e passou a %s/%s",
                        session_id, other.backend, other.slot, backend, slot)
        rec.state = VRAM
        rec.backend = backend
        rec.slot = int(slot)
        rec.tokens = max(0, int(tokens))
        rec.nbytes = max(0, int(nbytes))
        rec.movable = bool(movable)
        return rec

    def mark_parked(self, session_id: str, nbytes: int, tokens: int = 0,
                    now: float = 0.0) -> Resident:
        rec = self.ensure(session_id)
        rec.state = HOST
        rec.backend = None
        rec.slot = None
        rec.nbytes = max(0, int(nbytes))
        if tokens:
            rec.tokens = int(tokens)
        rec.last_active_at = float(now or rec.last_active_at)
        self.stats.parks += 1
        return rec

    def note_restore(self, session_id: str, nbytes: int, restore_s: float) -> None:
        self.stats.restores += 1
        self.stats.restore_bytes += max(0, int(nbytes))
        self.stats.restore_s += max(0.0, float(restore_s))

    def note_park_failure(self) -> None:
        self.stats.park_failures += 1

    def note_discarded_small(self) -> None:
        """t2503 passo 0 (a): vítima pequena liberada sem save (nao e' falha de park)."""
        self.stats.discarded_small += 1

    def note_refused(self, reason: str) -> None:
        self.stats.refused[reason] = self.stats.refused.get(reason, 0) + 1

    def forget(self, session_id: str) -> None:
        self.sessions.pop(session_id, None)

    def reconcile(self, backend: str, *, slots_total: int, occupied: dict[int, int],
                  owners: dict[int, str] | None = None) -> list[str]:
        """Reconcilia a tabela com a verdade do engine (`/slots`) — t2395/F-051 (sug. 5).

        `occupied` = slot -> tokens de KV que o **engine** reporta (0/ausente = slot sem
        KV); `owners` = slot -> sessao dona segundo o `/slots` do pool (`BoardState`).

        Uma sessao `vram` que o engine/board nao confirmam vira `absent` (com log): e' a
        "vitima-fantasma" que a t2393 §5.2 viu (3 sessoes `vram`, 0 slots ocupados) e o
        mesmo terreno do BUG-1 (estado `vram` sem tarefa correspondente). Tokens
        confirmados pelo engine atualizam a tabela — um slot restaurado e sem tarefa passa
        a ter a contagem real, nao 0.

        Devolve os ids reconciliados (lista vazia = nada a corrigir).
        """
        fixed: list[str] = []
        owners = owners or {}
        total = max(0, int(slots_total))
        for rec in list(self.sessions.values()):
            if rec.state != VRAM or (rec.backend or "") != backend:
                continue
            slot = rec.slot
            if slot is None or not (0 <= int(slot) < total):
                why = "slot_fora_da_placa"
            elif owners.get(int(slot), rec.session_id) != rec.session_id:
                why = "slot_de_outra_sessao"
            elif int(occupied.get(int(slot), 0)) <= 0:
                why = "sem_kv_no_engine"
            else:
                rec.tokens = int(occupied[int(slot)])
                continue
            rec.state = ABSENT
            rec.backend = None
            rec.slot = None
            rec.ref = False
            self.stats.reconciled += 1
            log.warning("virtual_slots: %s marcada absent na reconciliacao de %s (%s; "
                        "slot=%s tokens=%s)", rec.session_id, backend, why, slot, rec.tokens)
            fixed.append(rec.session_id)
        return fixed

    def drop_backend(self, backend: str) -> None:
        """Engine reiniciou/perdeu epoch: o que estava nessa placa virou `absent`."""
        for rec in self.sessions.values():
            if rec.state == VRAM and rec.backend == backend:
                rec.state = ABSENT
                rec.backend = None
                rec.slot = None

    def sessions_on(self, backend: str) -> list[Resident]:
        return [r for r in self.sessions.values() if r.state == VRAM and r.backend == backend]

    def host_sessions(self) -> list[Resident]:
        return [r for r in self.sessions.values() if r.state == HOST]

    # -- escopo (t2314) -------------------------------------------------
    def applies(self, backend: str = "", product: str = "") -> bool:
        """A politica vale para esta placa/produto?

        `enabled` e o interruptor geral; `backends`/`products` (t2314) restringem a
        canario — o canario do G4b liga a flag **so** para o produto `35b` no
        `amd-block-35b`, sem mudar o comportamento das outras placas do modo. Vazio =
        todas. Escopo configurado e sem placa/produto conhecido devolve `False`
        (fail-closed: nao despeja por duvida).
        """
        if not self.enabled:
            return False
        backs = tuple(getattr(self.cfg, "backends", ()) or ())
        if backs and (not backend or backend not in backs):
            return False
        prods = tuple(getattr(self.cfg, "products", ()) or ())
        if prods and (not product or product not in prods):
            return False
        return True

    # -- estimativas (so para admissao/backpressure; nunca gate de correcao) ----
    def kv_bytes(self, tokens: int, product: str = "35b") -> int:
        """Tamanho estimado do snapshot v4 (o mesmo do save) para `tokens`.

        `35b`: `188,5 MiB + 12 980 B/token` — modelo medido no J1 da t2311, com o KV do
        draft MTP incluido. `27b`: so o KV por token (nao ha termo fixo medido).
        """
        n = max(0, int(tokens))
        if product == "35b":
            return KV_BASE_BYTES_35B + n * KV_BYTES_PER_TOKEN_35B
        per = int(getattr(self.cfg, "kv_bytes_per_token", 0) or KV_BYTES_PER_TOKEN_27B)
        return n * per

    def restore_s(self, nbytes: int, profile: str = "") -> float:
        """Latencia estimada do restore (s). Perfil explicito > `cfg.restore_mbps` > medido."""
        mib_s = float(RESTORE_MBPS.get(profile or "", 0.0) or 0.0)
        if mib_s <= 0:
            mib_s = float(getattr(self.cfg, "restore_mbps", 0.0) or 0.0)
        if mib_s <= 0:
            mib_s = RESTORE_MBPS[DEFAULT_PROFILE]
        return (max(0, int(nbytes)) / 1e6) / mib_s if mib_s > 0 else 0.0

    def park_s(self, nbytes: int, profile: str = "") -> float:
        """Latencia estimada do save para o cofre (s)."""
        mib_s = float(SAVE_MBPS.get(profile or "", 0.0) or 0.0)
        if mib_s <= 0:
            mib_s = float(getattr(self.cfg, "save_mbps", 0.0) or 0.0)
        if mib_s <= 0:
            mib_s = SAVE_MBPS[DEFAULT_PROFILE]
        return (max(0, int(nbytes)) / 1e6) / mib_s if mib_s > 0 else 0.0

    # -- politica -------------------------------------------------------
    def is_evictable(self, rec: Resident, busy: set, inflight: set) -> bool:
        """Sessao pode sair da VRAM: residente, sem tarefa, movel e nao protegida."""
        return (rec.state == VRAM and rec.slot is not None and rec.movable
                and rec.session_id not in busy and rec.session_id not in inflight)

    def choose_victim(self, backend: str, *, busy=frozenset(), inflight=frozenset(),
                      slots_total: int = 0, protect: str = "") -> Resident | None:
        """CLOCK de segunda chance sobre os residentes ociosos de `backend`.

        Varre a partir da mao; se o bit de referencia esta ligado, zera e avanca (ganha
        uma volta); o primeiro com bit 0 e a vitima. Empate/desempate por `used_seq`.
        Nunca devolve sessao em `busy`/`inflight`, nem a `protect` (a que esta entrando).
        """
        cands = [r for r in self.sessions_on(backend)
                 if r.session_id != protect and self.is_evictable(r, busy, inflight)]
        if not cands:
            return None
        cands.sort(key=lambda r: (r.slot if r.slot is not None else 0))
        start = self._hand.get(backend, 0) % max(1, len(cands))
        n = len(cands)
        for i in range(n):
            rec = cands[(start + i) % n]
            if rec.ref:
                rec.ref = False          # segunda chance
                continue
            self._hand[backend] = (start + i + 1) % n
            return rec
        # todos com bit ligado: cede na proxima volta ao menos usado
        victim = min(cands, key=lambda r: (r.used_seq, r.slot or 0))
        self._hand[backend] = (start + 1) % n
        return victim

    def plan_admission(
        self,
        session_id: str,
        backend: str,
        *,
        product: str = "35b",
        free_slots: int = 0,
        busy=frozenset(),
        inflight=frozenset(),
        host_bytes: int = 0,
        vault_cap: int = 0,
        tokens: int = 0,
    ) -> AdmissionDecision:
        """Decide como atender a sessao nesta placa, sem executar nada.

        Ordem: (1) residente -> usa o slot; (2) slot livre + snapshot em host ->
        restore; (3) slot livre e sessao sem snapshot -> admitir fria; (4) sem slot
        livre -> despejar vitima ociosa para o cofre e so entao admitir/restaurar;
        (5) sem vitima, sem espaco no cofre ou vitima imovel -> `refuse` com motivo.
        """
        rec = self.ensure(session_id, product)
        if rec.state == VRAM and rec.backend == backend and rec.slot is not None:
            return AdmissionDecision("resident", session_id, backend, rec.slot)

        nbytes = rec.nbytes or self.kv_bytes(tokens or rec.tokens, product)
        need_restore = rec.state == HOST and nbytes > 0
        lat = self.restore_s(nbytes, getattr(self.cfg, "profile", "")) if need_restore else 0.0

        if free_slots > 0:
            return AdmissionDecision("restore" if need_restore else "resident",
                                     session_id, backend, None,
                                     restore_bytes=nbytes if need_restore else 0,
                                     restore_s=lat)

        victim = self.choose_victim(backend, busy=busy, inflight=inflight,
                                    protect=session_id)
        if victim is None:
            self.note_refused("no_victim")
            return AdmissionDecision("refuse", session_id, backend, None, reason="no_victim")
        cap = self.host_cap_bytes(vault_cap)
        reclaim = victim.nbytes or self.kv_bytes(victim.tokens, victim.product or product)
        park_teto = int(getattr(self.cfg, "max_park_bytes", 0) or 0)
        if park_teto > 0 and reclaim > park_teto:
            self.note_refused("too_large")
            return AdmissionDecision("refuse", session_id, backend, None, victim=victim,
                                     reason="too_large")
        if cap > 0 and host_bytes + reclaim > cap:
            self.note_refused("host_cap")
            return AdmissionDecision("refuse", session_id, backend, None, victim=victim,
                                     reason="host_cap")
        return AdmissionDecision("park_then_admit", session_id, backend, None, victim=victim,
                                 restore_bytes=nbytes if need_restore else 0, restore_s=lat)

    def snapshot(self, vault_cap: int = 0) -> dict:
        resident = [r for r in self.sessions.values() if r.state == VRAM]
        host = [r for r in self.sessions.values() if r.state == HOST]
        return {
            "enabled": self.enabled,
            "scope": {"backends": list(getattr(self.cfg, "backends", ()) or ()),
                      "products": list(getattr(self.cfg, "products", ()) or ())},
            "sessions": len(self.sessions),
            "resident": len(resident),
            "host": len(host),
            "host_bytes": sum(r.nbytes for r in host),
            "host_cap_bytes": self.host_cap_bytes(vault_cap),
            "hand": dict(sorted(self._hand.items())),
            "reconciled": self.stats.reconciled,
            "sessions_state": {
                r.session_id: {"state": r.state, "backend": r.backend, "slot": r.slot,
                               "tokens": r.tokens, "bytes": r.nbytes,
                               "ref": bool(r.ref), "movable": bool(r.movable)}
                for r in sorted(self.sessions.values(), key=lambda r: r.session_id)
            },
            "stats": self.stats.as_dict(),
        }
