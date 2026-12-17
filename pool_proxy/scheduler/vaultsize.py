"""Familia do snapshot v4 e teto do cofre MEDIDO (F-258/t2514).

Um snapshot v4 nao e' um arquivo: e' uma **familia** — `<arquivo>.bin` (o `llama_state_seq`)
+ `.dft` (o KV do draft MTP) + `.ckpt` (checkpoints de contexto, que podem passar do tamanho
do estado: foi o que estourou o tmpfs em 2026-10-10 no caminho da faixa low). O dono da
contagem e' `pool_proxy.kv.snapshot` (`family`/`size`); este modulo so' aplica essa regra ao
COFRE do scheduler, que media e apagava apenas o `.bin`:

* `family_bytes` — bytes que a sessao ocupa no tmpfs (a conta do teto, do `/stats` e da
  metrica `pool_scheduler_vault_bytes`);
* `drop_family` — apaga a familia inteira (despejo/checkpoint novo);
* `remove_orphan_family` — poda de orfaos por familia (bin + sidecars de um orfao; sidecar
  cujo `.bin` ja' sumiu tambem sai);
* `owner_ok` — o diretorio tem outro dono VIVO? (F-238: um staging nao pode podar o cofre da
  producao);
* `orphan_candidates` — as entradas que a poda pode julgar (todas menos o arquivo de dono do
  `vault_guard`, que mora dentro do cofre desde o F-422/t2522);
* `close_ceiling` — depois de um save, fecha o teto no tamanho **medido** (o estimado pode
  ter sido menor), despejando ociosos e nunca a sessao recem-estacionada.

Manter isto fora do `vault.py` e' o mesmo criterio do pacote `scheduler/` (um dono por
responsabilidade, nenhum modulo acima do teto de linhas da onda 2).
"""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

from .. import vault_guard
from ..kv import snapshot as snaps

log = logging.getLogger("pool_proxy.scheduler")


def family_bytes(directory: Any, filename: str, fallback: int = 0) -> int:
    """Bytes da familia do snapshot (`stat` de cada membro); `fallback` se nada existir."""
    if not directory or not filename:
        return max(0, int(fallback))
    total = snaps.size(directory, str(filename))
    return total if total > 0 else max(0, int(fallback))


def drop_family(directory: Any, filename: str) -> bool:
    """Apaga bin + sidecars de `filename`; `False` se ALGUM membro nao pode ser removido."""
    if not directory or not filename:
        return False
    ok = False
    for member in snaps.family(directory, str(filename)):
        try:
            member.unlink()
            ok = True
        except FileNotFoundError:
            continue
        except OSError as exc:
            log.warning("scheduler: cofre nao apagou %s (%s)", member, type(exc).__name__)
            ok = False
    return ok


def orphan_candidates(directory: Any) -> list[Path]:
    """Entradas do diretorio que a poda de orfaos pode julgar — **nunca** o arquivo de dono.

    O `.pool-owner.lock` do `vault_guard` mora DENTRO do cofre (F-422/t2522) e e' o que
    mantem a protecao do F-238: apaga-lo nao soltaria a trava aberta, mas deixaria a proxima
    instancia criar um arquivo novo no mesmo caminho e virar um segundo dono. Fora ele,
    qualquer entrada e' candidata (os snapshots so' sao apagados depois da prova de orfao).
    Diretorio ilegivel devolve lista vazia (a varredura nao levanta) — mas **avisa**: um
    cofre que nao pode ser lido faz a poda inteira virar no-op silenciosa, e no F-741/t2879
    o unico sinal de um portao vermelho era o teste da familia (`0 removidos` indistinguivel
    de "nada a podar").
    """
    if not directory:
        return []
    try:
        entries = list(Path(directory).iterdir())
    except OSError as exc:
        log.warning("scheduler: cofre nao listou %s (%s); poda de orfaos suspensa nesta "
                    "varredura", directory, type(exc).__name__)
        return []
    return [path for path in entries if not vault_guard.is_owner_file(path.name)]


def poda_instant(grace_s: float) -> float | None:
    """Instante unico da varredura de orfaos; `None` com carencia zero (F-741/t2879).

    O chamador (`prune_orphan_snapshots`) usa o MESMO instante para todas as familias, mas
    com `grace_s <= 0` nao ha' carencia a medir: devolver `None` tira a leitura de relogio
    do caminho (a poda fica deterministica — ver `remove_orphan_family`).
    """
    return time.time() if float(grace_s) > 0 else None


def remove_orphan_family(directory: Any, base: str, grace_s: float,
                         now_wall: float | None = None) -> int:
    """Apaga a familia de um orfao (arquivo com carencia); devolve quantos arquivos sairam.

    F-741/t2879: `grace_s <= 0` significa **sem carencia** e nao consulta o relogio. Antes a
    comparacao `time.time() - st_mtime < grace` rodava ate' com carencia zero, entao a poda
    dependia do relogio de parede (mtime no futuro por ajuste de relogio/fs com outro relogio
    paralisava a varredura inteira e o resultado virava `0 removidos`, indistinguivel de
    "nada a podar"). Com carencia positiva o comportamento conservador continua: idade
    negativa (arquivo "do futuro") conta como recente e a familia fica.
    """
    membros = snaps.family(directory, str(base))
    if float(grace_s) > 0:
        now = time.time() if now_wall is None else float(now_wall)
        try:
            idade = now - Path(directory, str(base)).stat().st_mtime
        except FileNotFoundError:
            idade = None            # o `.bin` ja' sumiu (sidecar sozinho): nada a esperar
        except OSError as exc:
            log.warning("scheduler: cofre nao mediu a idade de %s (%s); familia mantida",
                        base, type(exc).__name__)
            return 0
        if idade is not None and idade < float(grace_s):
            return 0
    removidos = 0
    for member in membros:
        try:
            member.unlink()
            removidos += 1
        except FileNotFoundError:
            continue
        except OSError as exc:
            log.warning("scheduler: cofre nao removeu orfao %s (%s)",
                        member.name, type(exc).__name__)
    return removidos


def owner_ok(directory: Any) -> bool:
    """O diretorio do cofre nao tem outro dono VIVO? (F-238; `True` = pode podar)."""
    if not directory:
        return True
    if vault_guard.dir_has_foreign_owner(directory):
        log.warning("scheduler: cofre %s tem outro dono VIVO; poda de orfaos suspensa "
                    "nesta varredura (F-238)", directory)
        return False
    return True


def retire_previous(sched: Any, rec: Any, replacement: Any) -> None:
    """Release the previous generation after a successful save of a newer snapshot."""
    old = sched._snapshot_file_of(rec)
    if old is not None and isinstance(replacement, dict) and old.name != replacement.get("filename"):
        sched.drop_snapshot_file(old.name)
    if isinstance(rec.v4_cold, dict):
        if sched.vault_cold is not None:
            sched.vault_cold.drop(rec.v4_cold)
        rec.v4_cold = None
    rec.v4_codec_laps = 0


def close_ceiling(sched: Any, cap: int, *, exclude: set[str]) -> int:
    """Fecha o teto do cofre no tamanho MEDIDO depois de um save; devolve o que sobrou.

    O `reclaim` da admissao e' uma estimativa (modelo de bytes, `tokens` do registro): o
    arquivo real — com sidecars — pode ser maior. Aqui o numero que vale e' o do `stat`; o
    excedente sai despejando ociosos (LRU, mesma protecao do `sweep_vault`), nunca a sessao
    recem-estacionada (`exclude`).
    """
    if cap <= 0 or sched.vault_bytes() <= cap:
        return 0
    excedente = sched.vault_bytes() - cap
    tirou = sched._vault_make_room(cap, exclude=exclude)
    sobre = sched.vault_bytes() - cap
    if sobre > 0:
        sched.vault_evictions["over_cap"] = sched.vault_evictions.get("over_cap", 0) + 1
        log.warning("scheduler: cofre %d bytes acima do teto (%d) depois do despejo de %s; "
                    "%d sessao(oes) removida(s) — o sweep LRU fecha no proximo ciclo",
                    sobre, cap, sorted(exclude), tirou)
    else:
        log.info("scheduler: cofre passou do teto na estimativa (%d bytes); %d sessao(oes) "
                 "ociosas sairam e o uso real voltou para %d/%d (F-258)",
                 excedente, tirou, sched.vault_bytes(), cap)
    return max(0, sobre)
