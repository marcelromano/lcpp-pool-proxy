"""Dono unico dos ARQUIVOS de snapshot do pool (RESTRUCTURE §4 S18).

Antes desta onda quatro escritores (handoff, contention, sessoes da faixa low e cofre)
implementavam cada um: o nome do arquivo, os sidecars `.ckpt`/`.dft`, a conta de bytes e a
guarda de espaco livre. As regras divergiram calado — o `.ckpt` do contexto passava do teto
do tmpfs porque so o estado era contado (2026-10-10), a folga do cofre e a do handoff eram
dois numeros com o mesmo significado (t2151/t2154) e um `glob(filename + ".*")` esquecido
deixava sidecar orfao. A regra do KV sujo (`kv/dirty.py`) e a privacidade ja' tinham um dono;
aqui ficam as regras que faltavam, com o mesmo comportamento de antes:

* **Nomes** — um namespace por escritor, sem colisao: `sess-*.bin` (faixa low),
  `pp-handoff-*.bin` (handoff transitorio), `pp35-*.bin` (swap 35B), `unit-*.bin` (cofre /
  slot-operations) e `unit-cold-*.bin` (promocao do tier frio). Nenhum outro modulo monta
  esses nomes: `tests/test_t2509_snapshot_owner.py` reprova quem tentar.
* **Sidecars** — o snapshot e' um *familia*: `<arquivo>` + `<arquivo>.*` (`.ckpt` do
  contexto, `.dft` do draft, metadados futuros). Contar, copiar, apagar ou provar ausencia
  sempre pela familia (`family`/`size`/`sidecar_marker`).
* **Espaco livre** — uma leitura (`free_bytes`) e uma folga resolvida num lugar so'
  (`min_free_bytes`, t2509 #7): `settings.min_free_bytes` > `vault.min_free_bytes` (quando
  diferente do default) > `low_session_min_free_bytes`. Os dois nomes antigos continuam
  valendo (compatibilidade de config) e `0` continua desligando a guarda.
* **Privacidade** — `persist_blocked` e' o unico predicado de "esta sessao/slot nao pode
  gravar no disco"; as duas copias (sessions e contention) ficam aqui.

O tier frio (`kvtiers.py`, `vaultcold.py`) tem namespace proprio de **geracao**
(`<dir>/<generation>/state.bin` + `manifest.json`); este modulo so' nomeia o arquivo quente
que a promocao materializa (`unit-cold-*.bin`).
"""
from __future__ import annotations

import os
import re
import shutil
import uuid
from pathlib import Path

from .. import key_binding

#: Prefixos dos namespaces de arquivo (um por escritor; ver o docstring do modulo).
SESSION_PREFIX = "sess-"
HANDOFF_PREFIX = "pp-handoff-"
SWAP_PREFIX = "pp35-"
UNIT_PREFIX = "unit-"
COLD_UNIT_PREFIX = "unit-cold-"

#: Folga default do tmpfs, quando nem `settings.min_free_bytes` nem os nomes antigos dizem
#: outra coisa. O valor e' o mesmo das duas chaves legadas (2 GiB).
DEFAULT_MIN_FREE_BYTES = 2 * 1024 ** 3

#: Nome de arquivo de snapshot aceito pelos motores (`fs_validate_filename`): sem
#: separador, sem nome oculto, sem subir de diretorio.
_SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*\.bin$")


# ------------------------------------------------------------------ nomes do namespace
def session_filename() -> str:
    """`sess-<32 hex>.bin` — snapshot de sessao da faixa low."""
    return SESSION_PREFIX + uuid.uuid4().hex + ".bin"


def handoff_filename() -> str:
    """`pp-handoff-<32 hex>.bin` — snapshot transitorio do handoff (origem -> destino)."""
    return HANDOFF_PREFIX + uuid.uuid4().hex + ".bin"


def swap_filename() -> str:
    """`pp35-<32 hex>.bin` — snapshot do swap 35B (3090 <-> par AMD)."""
    return SWAP_PREFIX + uuid.uuid4().hex + ".bin"


def unit_filename(backend: str, slot: int) -> str:
    """`unit-<backend>-<slot>-<12 hex>.bin` — snapshot do cofre / slot-operations."""
    return f"{UNIT_PREFIX}{backend}-{slot}-{os.urandom(6).hex()}.bin"


def cold_unit_filename(generation: str) -> str:
    """`unit-cold-<40 chars>.bin` — arquivo quente materializado na promocao do tier frio."""
    return COLD_UNIT_PREFIX + str(generation).replace("-", "")[:40] + ".bin"


def is_safe_name(name) -> bool:
    """Nome de arquivo que o motor aceita (o mesmo predicado para todo namespace)."""
    return isinstance(name, str) and bool(_SAFE_NAME.fullmatch(name))


def is_session_name(name) -> bool:
    return isinstance(name, str) and name.startswith(SESSION_PREFIX) and is_safe_name(name)


def is_swap_name(name) -> bool:
    return isinstance(name, str) and name.startswith(SWAP_PREFIX) and is_safe_name(name)


def is_unit_name(name) -> bool:
    return isinstance(name, str) and name.startswith(UNIT_PREFIX) and is_safe_name(name)


def is_handoff_name(name, *, legacy: bool = False) -> bool:
    """`pp-handoff-<32 hex>.bin` (e, com `legacy`, o `pp-<32 hex>.bin` das versoes antigas)."""
    if not isinstance(name, str):
        return False
    pattern = r"pp-(?:handoff-)?[0-9a-f]{32}\.bin" if legacy else r"pp-handoff-[0-9a-f]{32}\.bin"
    return bool(re.fullmatch(pattern, name))


def is_vault_snapshot_name(name) -> bool:
    """Nome que o cofre aceita podar (regra **historica**, mais larga que `is_unit_name`).

    O `VaultMixin._snapshot_path` aceitava qualquer `unit-*` sem separador e sem nome
    oculto — inclusive o `unit-cold-*.bin` da promocao e nomes sem `.bin`. Apertar aqui
    mudaria o que a poda do cofre pode apagar (comportamento), entao a regra antiga fica
    registrada neste dono, num lugar so', em vez de espalhada no scheduler.
    """
    return (isinstance(name, str) and bool(name)
            and name.startswith(UNIT_PREFIX) and "/" not in name and "\\" not in name
            and not name.startswith("."))


# --------------------------------------------------------------------- sidecars
def sidecar_marker(filename: str) -> str:
    """Prefixo dos sidecars de `filename` (`<arquivo>.`), para `scandir`/prova de ausencia."""
    return str(filename) + "."


def base_name(name: str) -> str:
    """Arquivo principal de um membro da familia (`x.bin.ckpt` -> `x.bin`)."""
    name = str(name)
    return name if name.endswith(".bin") else name.split(".bin")[0] + ".bin"


def family(root, filename: str) -> list[Path]:
    """Membros da familia: o arquivo principal + todo `<arquivo>.*` (`.ckpt`, `.dft`, ...).

    `glob` engole `OSError` de diretorio ilegivel (devolve vazio), como os chamadores
    historicos esperavam; quem precisa de prova de ausencia usa `sidecar_marker` com
    `scandir` explicito (`handoff_files_absent`).
    """
    root = Path(root)
    return [root / filename, *root.glob(sidecar_marker(filename) + "*")]


def size(root, filename: str) -> int:
    """Bytes da familia inteira (o `.ckpt` conta; foi o que estourou o tmpfs em 2026-10-10)."""
    total = 0
    for path in family(root, filename):
        try:
            total += int(path.stat().st_size)
        except OSError:
            continue
    return total


def usage_bytes(root, prefix: str = SESSION_PREFIX) -> int:
    """Uso REAL do namespace `prefix` no diretorio (arquivos + sidecars), como no journal.

    Devolve `-1` quando a leitura falha no meio (o journal registra `disk_bytes=-1`), que
    e' o contrato que o caminho de contencao ja' publicava.
    """
    total = 0
    try:
        for path in Path(root).glob(str(prefix) + "*"):
            if path.is_file():
                total += int(path.stat().st_size)
    except OSError:
        return -1
    return total


# ---------------------------------------------------------------- espaco livre
def free_bytes(directory) -> int | None:
    """Espaco livre do mount de `directory`; `None` = nao deu para medir (nao bloqueia)."""
    if not directory:
        return None
    try:
        return int(shutil.disk_usage(directory).free)
    except OSError:
        return None


def has_room(directory, need: int, floor: int) -> bool | None:
    """`free - need >= floor`; `None` quando o mount nao pode ser medido."""
    free = free_bytes(directory)
    if free is None:
        return None
    return free - max(0, int(need or 0)) >= max(0, int(floor or 0))


def min_free_bytes(settings) -> tuple[int, str]:
    """A folga UNICA do tmpfs e de onde ela veio (t2509 #7, sugestao #7 da t2501).

    Ordem (deterministica, sem adivinhacao):

    1. `settings.min_free_bytes` > 0 — a chave nova, um numero para todos os escritores;
    2. `units.scheduler.vault.min_free_bytes`, quando difere do default — inclusive `0`,
       que e' o kill switch do passo 0 da t2503 (desliga a guarda em todos os caminhos);
    3. `settings.low_session_min_free_bytes`, quando difere do default (nome legado que a
       config viva ja' usava);
    4. o default (2 GiB).

    Compatibilidade: as duas chaves antigas continuam aceitas e com o mesmo significado;
    quando as duas diferem do default e a chave nova esta ausente, o cofre vence — e o
    `/stats.scheduler.vault.floor` diz qual chave decidiu (`source`).
    """
    vault = getattr(getattr(getattr(settings, "units", None), "scheduler", None), "vault", None)
    vault_floor = int(getattr(vault, "min_free_bytes", DEFAULT_MIN_FREE_BYTES) or 0)
    low_floor = int(getattr(settings, "low_session_min_free_bytes", DEFAULT_MIN_FREE_BYTES) or 0)
    unified = int(getattr(settings, "min_free_bytes", 0) or 0)
    if unified > 0:
        return unified, "settings"
    if vault_floor != DEFAULT_MIN_FREE_BYTES:
        return vault_floor, "vault"
    if low_floor != DEFAULT_MIN_FREE_BYTES:
        return low_floor, "low_session"
    return DEFAULT_MIN_FREE_BYTES, "default"


# --------------------------------------------------------------------- privacidade
def persist_blocked(app, *, info=None, sid: str | None = None, backend: str = "",
                    slot: int | None = None) -> bool:
    """Esta sessao/slot NAO pode gravar snapshot no disco? (privacidade + `no_kv_persist`)

    Predicado unico: o pedido marcou `no_kv_persist`, o slot esta marcado como privado ou a
    sessao esta. `sid=None` nao e' privacidade — quem chama trata "sem sessao" antes (o
    caminho low nem tenta salvar sem `sid`).
    """
    if bool(getattr(info, "no_kv_persist", False)):
        return True
    privacy = getattr(app, "kv_privacy", None)
    if privacy is None:
        return False
    try:
        if slot is not None and backend and privacy.slot(backend, int(slot)):
            return True
        return key_binding.session_private(privacy, info, sid)
    except Exception:                     # noqa: BLE001 - privacidade manda: falha = bloqueia
        return True
