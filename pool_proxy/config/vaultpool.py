"""t2724 #1 — orcamento **unico** do tmpfs, por classes (substitui a soma de tetos soltos).

O que existe depois da t2720 (`VaultCfg.budget_report`): uma conta de **tetos independentes**
— `vault.max_bytes` + `settings.low_session_max_bytes` + `handoff_slack_bytes` + a folga viva
— comparada com o `tmpfs_bytes`. Ela responde "a soma cabe?", nunca "quem usa o espaco que
sobrou?". Consequencia medida (t2637): o cofre fica em 7,02 GiB de 8 GiB enquanto a faixa low
nao chega perto dos 6 GiB dela, e o `host_cap_bytes` de 20 GiB das sessoes virtuais e' um
numero **proprio** que nunca coube no cofre (159 recusas `host_cap`).

Este modulo troca a soma por um **pool** com classes:

    tmpfs (declarado)
      - folga do handoff legado        (piso duro: nunca e' do cofre)
      - folga viva do save (`min_free`) (piso duro: o save recusa antes de comer dela)
      = area elastica compartilhada
           classe `vault`        piso x teto mole `vault.max_bytes`
             sub-fatia `parks`      piso x teto <= teto do cofre   (host_cap, sem somar)
             sub-fatia `checkpoints` piso x teto <= teto do cofre  (checkpoint_limits)
           classe `low_session`  piso x teto mole `low_session_max_bytes`

Regras (todas testadas em `tests/test_t2724_pool_budget.py`):

1. **Cada classe tem piso garantido e teto mole.** O piso e' reservado: uma classe nao pode
   comer o piso da outra. Acima do piso, o excedente da area elastica vai para quem precisa,
   capado no teto mole da classe (`allowance`). E' isso que devolve ao cofre os GiB que a
   faixa low nao esta' usando sem prometer mais que o tmpfs.
2. **`host_cap_bytes` deixa de ser numero proprio**: e' a fatia de `parks` DENTRO do cofre.
   Um teto de parques acima do teto do cofre e' uma violacao (`child_over_parent`), nao uma
   soma a mais — a generalizacao do `host_cap_ok` da t2716 para as quatro classes.
3. **A validacao recusa** (a) teto de filho acima do pai, (b) soma dos tetos de primeiro
   nivel acima da area elastica, (c) soma dos pisos acima da area elastica. Com `pool.enabled`
   desligado nada disto roda: a conta da t2720 continua sendo a unica (`compat`).
4. **O despejo entre classes usa o MESMO criterio de valor** (`vaultvalue.ValuePolicy`): o
   `evict_order` recebe os itens de todas as classes com o score de cada um e devolve a ordem
   de saida por valor esperado por byte — nao por "quem chegou primeiro" (LRU) nem por classe.

`default_plan` reproduz os **tetos vivos de hoje** (cofre 8 GiB, low 6 GiB, folga do handoff
2 GiB, folga viva 2 GiB, 32 GiB de `/kvslots`), com `host_cap` clampado ao cofre — o numero
efetivo que a t2716 ja' publicava (`virtual_host_cap_bytes`).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

GIB = 1024 ** 3

#: Nomes das classes. `parks` e `checkpoints` sao fatias do cofre (mesmo namespace de
#: tmpfs, `unit-*.bin` em `/kvslots/handoff`), por isso nao somam ao total.
VAULT = "vault"
LOW = "low_session"
PARKS = "parks"
CKPT = "checkpoints"
ORDER = (VAULT, LOW, PARKS, CKPT)


@dataclass(frozen=True)
class Share:
    """Uma classe do pool: piso garantido, teto mole e (opcional) o dono da fatia."""
    name: str
    floor_bytes: int = 0
    ceiling_bytes: int = 0          # 0 = sem teto mole proprio (herda o do pai/elastica)
    of: str = ""                    # "" = classe de primeiro nivel; senao fatia do pai

    def as_dict(self) -> dict:
        return {"floor_bytes": int(self.floor_bytes),
                "ceiling_bytes": int(self.ceiling_bytes),
                "of": self.of}


@dataclass(frozen=True)
class Plan:
    """O pool inteiro: tmpfs, pisos duros e as classes."""
    tmpfs_bytes: int
    min_free_bytes: int = 0
    handoff_slack_bytes: int = 0
    shares: tuple[Share, ...] = ()

    # -- topologia -------------------------------------------------------
    def share(self, name: str) -> Share | None:
        for sh in self.shares:
            if sh.name == name:
                return sh
        return None

    def top_level(self) -> tuple[Share, ...]:
        return tuple(sh for sh in self.shares if not sh.of)

    def children(self, parent: str) -> tuple[Share, ...]:
        return tuple(sh for sh in self.shares if sh.of == parent)

    @property
    def hard_floors_bytes(self) -> int:
        """Pisos duros: o que NUNCA e' area elastica (handoff legado + folga do save)."""
        return max(0, int(self.handoff_slack_bytes)) + max(0, int(self.min_free_bytes))

    @property
    def elastic_bytes(self) -> int:
        """Area elastica compartilhada pelas classes (pode ser negativa se o tmpfs nao couber)."""
        return int(self.tmpfs_bytes) - self.hard_floors_bytes

    # -- allow/disallow --------------------------------------------------
    def ceiling_of(self, name: str) -> int:
        """Teto efetivo de uma classe: o proprio (limitado ao pai) ou o do pai/elastica."""
        sh = self.share(name)
        if sh is None:
            return 0
        pai = self.share(sh.of) if sh.of else None
        base = int(sh.ceiling_bytes or 0)
        if pai is not None:
            teto_pai = self.ceiling_of(pai.name)
            return min(base, teto_pai) if base > 0 else teto_pai
        if base > 0:
            return min(base, max(0, self.elastic_bytes))
        return max(0, self.elastic_bytes)

    def _committed(self, name: str, usage: dict[str, int]) -> int:
        """O que a classe `name` ja' ocupa da area elastica: `max(piso, uso)`.

        Nao capa no teto mole de proposito: se a classe JA' esta' acima do teto (folga que
        ela usou quando nao havia pressao), esse uso conta contra as outras — senao o pool
        prometeria duas vezes o mesmo GiB.
        """
        sh = self.share(name)
        if sh is None:
            return 0
        uso = max(0, int(usage.get(name, 0) or 0))
        return max(max(0, int(sh.floor_bytes)), uso)

    def allowance(self, name: str, usage: dict[str, int] | None = None,
                  pressure: bool = True) -> int:
        """Quanto a classe pode ocupar AGORA.

        * `pressure=True` (o mount esta' sem a folga viva): vale o **teto mole** da classe —
          ela nao pode comer o espaco que as outras ainda podem querer. E' o modo que evita
          o ENOSPC de 30/11 e o que a validacao cobra.
        * `pressure=False` (ha' folga no mount): o teto e' mole de verdade — a classe pode
          crescer alem dele ate' o que sobra da area elastica depois do uso das outras
          (os **pisos** delas continuam reservados). E' o que devolve ao cofre os GiB que a
          faixa low nao esta' usando sem prometer espaco que o tmpfs nao tem.

        As fatias (`parks`, `checkpoints`) nao somam: o allowance delas e' o que sobra DENTRO
        do allowance do pai, capado no teto da propria fatia.
        """
        uso = dict(usage or {})
        sh = self.share(name)
        if sh is None:
            return 0
        piso = max(0, int(sh.floor_bytes))
        if sh.of:
            pai = sh.of
            irmaos = sum(self._fatia_commit(pai, irma, uso) for irma in self.children(pai)
                         if irma.name != name)
            sobra_pai = self.allowance(pai, uso, pressure=pressure) - irmaos
            return max(0, min(self.ceiling_of(name), sobra_pai))
        comprometido = sum(self._committed(outra.name, uso)
                           for outra in self.top_level() if outra.name != name)
        livre = max(0, self.elastic_bytes - comprometido)
        if pressure:
            return max(0, min(self.ceiling_of(name), max(piso, livre)))
        return max(piso, min(livre, max(0, self.elastic_bytes)))

    def _fatia_commit(self, parent: str, child: Share, usage: dict[str, int]) -> int:
        """Quanto uma fatia consome do pai (o uso dela, capado no teto dela)."""
        if child.name not in usage:
            return 0
        uso = max(0, int(usage.get(child.name, 0) or 0))
        return min(uso, self.ceiling_of(child.name))

    # -- validacao -------------------------------------------------------
    def check(self) -> dict:
        """Valida o plano. `ok` falso = a config promete espaco que o tmpfs nao tem."""
        violacoes: list[dict] = []
        tmpfs = int(self.tmpfs_bytes)
        if tmpfs <= 0:
            return {"ok": None, "declared": False, "violations": [],
                    "tmpfs_bytes": tmpfs, "hard_floors_bytes": self.hard_floors_bytes,
                    "elastic_bytes": 0}
        for sh in list(self.shares):
            if not sh.of:
                continue
            pai = self.share(sh.of)
            if pai is None:
                violacoes.append({"rule": "unknown_parent", "class": sh.name,
                                  "parent": sh.of})
                continue
            if int(sh.ceiling_bytes or 0) > self.ceiling_of(pai.name):
                violacoes.append({"rule": "child_over_parent", "class": sh.name,
                                  "parent": pai.name,
                                  "class_ceiling_bytes": int(sh.ceiling_bytes),
                                  "parent_ceiling_bytes": self.ceiling_of(pai.name)})
        pisos = sum(max(0, int(sh.floor_bytes)) for sh in self.top_level())
        if pisos > self.elastic_bytes:
            violacoes.append({"rule": "floors_over_elastic", "floors_bytes": pisos,
                              "elastic_bytes": self.elastic_bytes})
        # Soma dos tetos: um teto 0 (sem teto proprio) conta como a area elastica inteira,
        # entao o teste so' faz sentido quando TODOS os tetos foram declarados.
        tetos = [int(sh.ceiling_bytes or 0) for sh in self.top_level()]
        soma = sum(tetos)
        soma_ok = None
        if all(t > 0 for t in tetos) and tetos:
            soma_ok = soma <= self.elastic_bytes
            if not soma_ok:
                violacoes.append({"rule": "ceilings_over_elastic", "ceilings_bytes": soma,
                                  "elastic_bytes": self.elastic_bytes})
        return {
            "ok": not violacoes,
            "declared": True,
            "tmpfs_bytes": tmpfs,
            "hard_floors_bytes": self.hard_floors_bytes,
            "elastic_bytes": self.elastic_bytes,
            "floors_bytes": pisos,
            "ceilings_bytes": soma_ok is not None and soma or None,
            "fits": None if soma_ok is None else bool(soma_ok),
            "violations": violacoes,
        }

    def report(self, usage: dict[str, int] | None = None, pressure: bool = True) -> dict:
        """Retrato do pool para o `/stats` (`vault.budget.pool`)."""
        uso = dict(usage or {})
        check = self.check()
        classes = {}
        for sh in self.shares:
            classes[sh.name] = {
                "floor_bytes": int(sh.floor_bytes),
                "ceiling_bytes": int(self.ceiling_of(sh.name)),
                "declared_ceiling_bytes": int(sh.ceiling_bytes),
                "of": sh.of,
                "usage_bytes": int(uso.get(sh.name, 0) or 0),
                "allowance_bytes": int(self.allowance(sh.name, uso, pressure=pressure)),
            }
        return {
            "enabled": True,
            "tmpfs_bytes": int(self.tmpfs_bytes),
            "hard_floors_bytes": self.hard_floors_bytes,
            "elastic_bytes": max(0, self.elastic_bytes),
            "handoff_slack_bytes": int(self.handoff_slack_bytes),
            "min_free_bytes": int(self.min_free_bytes),
            "pressure": bool(pressure),
            "classes": classes,
            "check": check,
        }


def evict_order(items: Iterable[Any], *, score: Any,
                bytes_of: Any = None) -> list[Any]:
    """Ordem de saida **entre classes** pelo mesmo criterio de valor (item 2).

    `score(item)` devolve prefill-segundos esperados por byte (maior = mais valioso) e
    `bytes_of(item)` os bytes que ele libera. Sai primeiro o menor valor por byte; empate
    fica na ordem recebida (estavel). Itens sem byte a liberar vao para o fim (nada a fazer).
    """
    def _bytes(item) -> int:
        try:
            return max(0, int(bytes_of(item) if bytes_of is not None else
                              getattr(item, "bytes", 0) or 0))
        except (TypeError, ValueError):
            return 0

    def _key(item):
        try:
            valor = float(score(item))
        except Exception:                       # noqa: BLE001 - score nunca derruba o despejo
            valor = 0.0
        nbytes = _bytes(item)
        return (1 if nbytes <= 0 else 0, valor, nbytes)

    return sorted(list(items), key=_key)


def default_plan(vault_cfg: Any, settings: Any = None, *, host_cap_bytes: int = 0,
                 checkpoint_limits: dict | None = None,
                 low_session_max_bytes: int | None = None) -> Plan:
    """Plano que **reproduz os tetos vivos de hoje** (nada muda para quem nao declarar nada).

    Cofre 8 GiB, low 6 GiB, folga do handoff 2 GiB, folga viva 2 GiB. `parks` = o
    `host_cap_bytes` efetivo (clampado ao cofre, como a t2716 publica) e `checkpoints` = o
    maior teto por produto do `checkpoint_limits` (o pior caso que pode aparecer de uma vez).
    """
    def _get(obj, nome, default=0):
        return getattr(obj, nome, default) if obj is not None else default

    tmpfs = int(_get(vault_cfg, "tmpfs_bytes", 0) or 0)
    max_bytes = int(_get(vault_cfg, "max_bytes", 0) or 0)
    # O teto da faixa low pode vir explicito: o scheduler guarda o numero em
    # `_low_session_max_bytes` e um scheduler de teste nao recebe `Settings` (sem isto a
    # classe `low_session` ficaria SEM teto mole e cairia na area elastica inteira).
    low = int(low_session_max_bytes if low_session_max_bytes is not None
              else (_get(settings, "low_session_max_bytes", 0) or 0))
    folga = int(_get(vault_cfg, "handoff_slack_bytes", 0) or 0)
    viva = int(_get(vault_cfg, "min_free_bytes", 0) or 0)
    parques = int(host_cap_bytes or 0)
    # `parks` guarda o valor DECLARADO (`host_cap_bytes`); o efetivo sai de `ceiling_of`, que
    # capa a fatia no teto do pai. Guardar o efetivo aqui esconderia exatamente a violacao
    # que a t2716 mediu (`host_cap` 20 GiB num cofre de 8 GiB): o `check()` precisa ver o
    # numero declarado para reprovar.
    if parques <= 0:
        parques = max_bytes
    ckpt = 0
    for entry in dict(checkpoint_limits or {}).values():
        if isinstance(entry, dict):
            try:
                ckpt = max(ckpt, int(entry.get("max_bytes", 0) or 0))
            except (TypeError, ValueError):
                continue
    return Plan(tmpfs_bytes=tmpfs, min_free_bytes=max(0, viva),
                handoff_slack_bytes=max(0, folga),
                shares=(Share(VAULT, floor_bytes=0, ceiling_bytes=max(0, max_bytes)),
                        Share(LOW, floor_bytes=0, ceiling_bytes=max(0, low)),
                        Share(PARKS, floor_bytes=0, ceiling_bytes=max(0, parques), of=VAULT),
                        Share(CKPT, floor_bytes=0, ceiling_bytes=max(0, ckpt), of=VAULT)))


def plan_from_cfg(vault_cfg: Any, settings: Any = None, *, host_cap_bytes: int = 0,
                  checkpoint_limits: dict | None = None,
                  low_session_max_bytes: int | None = None) -> Plan:
    """Plano a partir da config: `vault.pool` quando ligado, senao `default_plan`.

    `vault.pool.tmpfs_bytes` > 0 vence o `vault.tmpfs_bytes` (o orcamento unico declara o
    mount uma vez, no pool). Pisos/tetos por classe vem de `vault.pool.classes` (mapa
    `{nome: {floor_bytes, ceiling_bytes, of}}`); chave ausente = default do `default_plan`.
    """
    base = default_plan(vault_cfg, settings, host_cap_bytes=host_cap_bytes,
                        checkpoint_limits=checkpoint_limits,
                        low_session_max_bytes=low_session_max_bytes)
    pool = getattr(vault_cfg, "pool", None)
    if pool is None or not bool(getattr(pool, "enabled", False)):
        return base
    tmpfs = int(getattr(pool, "tmpfs_bytes", 0) or 0) or base.tmpfs_bytes
    min_free = int(getattr(pool, "min_free_bytes", 0) or 0) or base.min_free_bytes
    folga = int(getattr(pool, "handoff_slack_bytes", 0) or 0) or base.handoff_slack_bytes
    declaradas = dict(getattr(pool, "classes", None) or {})
    shares = []
    for nome in ORDER:
        padrao = base.share(nome)
        bruto = declaradas.get(nome)
        if isinstance(bruto, dict):
            piso = int(bruto.get("floor_bytes", padrao.floor_bytes if padrao else 0) or 0)
            teto = bruto.get("ceiling_bytes", padrao.ceiling_bytes if padrao else 0)
            teto = int(teto or 0)
            pai = str(bruto.get("of", padrao.of if padrao else "") or "")
        elif padrao is not None:
            piso, teto, pai = padrao.floor_bytes, padrao.ceiling_bytes, padrao.of
        else:
            continue
        shares.append(Share(nome, floor_bytes=max(0, piso), ceiling_bytes=max(0, teto),
                            of=pai))
    return Plan(tmpfs_bytes=max(0, tmpfs), min_free_bytes=max(0, min_free),
                handoff_slack_bytes=max(0, folga), shares=tuple(shares))


def compat_report(vault_cfg: Any, low_session_max_bytes: int = 0,
                  floor_bytes: int = 0, host_cap_bytes: int = 0) -> dict:
    """A conta da t2720 (`budget_report`) — mantida para o rollback e para o painel.

    Com `vault.pool.enabled` desligado (default) o `/stats` continua publicando **esta** conta
    em `vault.budget`; o bloco novo (`pool`) so' aparece com a flag ligada.
    """
    max_bytes = int(getattr(vault_cfg, "max_bytes", 0) or 0)
    low = max(0, int(low_session_max_bytes or 0))
    folga = max(0, int(floor_bytes or 0))
    tmpfs = int(getattr(vault_cfg, "tmpfs_bytes", 0) or 0)
    total = max_bytes + low + max(0, int(
        getattr(vault_cfg, "handoff_slack_bytes", 0) or 0)) + folga
    return {"declared": tmpfs > 0, "tmpfs_bytes": tmpfs, "vault_max_bytes": max_bytes,
            "low_session_max_bytes": low,
            "handoff_slack_bytes": int(getattr(vault_cfg, "handoff_slack_bytes", 0) or 0),
            "min_free_bytes": folga, "budget_bytes": total,
            "host_cap_bytes": int(host_cap_bytes or 0),
            "fits": None if tmpfs <= 0 else bool(total <= tmpfs)}
