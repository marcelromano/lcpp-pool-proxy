"""Dono unico do tmpfs do cofre (F-238/t2514): 2a instancia do pool nao sobe no mesmo dir.

O que aconteceu (t2487 §7, e a t1795 antes dela sem registro): uma segunda instancia do
pool-proxy (staging, medicao, canario em porta propria) herda `settings.handoff_source_dir`/
`handoff_target_dir` da config viva. O cofre e' **estado de processo** (indice em memoria):
o `sweep_vault` -> `prune_orphan_snapshots` da instancia nova apaga todo `unit-*.bin` que o
indice DELA nao cita — em 29/11 isso apagou 19 snapshots de producao no primeiro ciclo.

A regra que este modulo faz valer: **um diretorio de cofre tem um dono vivo por vez**. Antes
de subir, o processo trava `handoff_source_dir` e `handoff_target_dir` (os dois podem ser o
mesmo) e, quando o plugin do tier frio esta' ligado, tambem `units.scheduler.vault.cold.dir`
(F-399: o diretorio das geracoes frias e' tao destrutivo quanto o tmpfs — o TTL de uma
instancia apaga as geracoes da outra). Se um dono vivo ja' tem a trava, o boot **falha alto**
(rc 3 no `cli.main`) dizendo qual diretorio, qual pid e qual `state_dir` esta' la' e como
corrigir (dar `handoff_*_dir`/`vault.cold.dir` proprios a instancia). Sem essa trava, isolar
era uma disciplina de quem escrevia o staging.

Detalhes de desenho:

* a trava e' um lock **de sistema operacional** (`flock` no POSIX, `msvcrt.locking` no
  Windows) no arquivo `<dir>/.pool-owner.lock`, **dentro** do diretorio do cofre (F-422/
  t2522). Antes ele ficava no diretorio PAI, e em producao o pai e' `/kvslots` (`root:root
  755`, fora dos `ReadWritePaths` da unit): o `os.open`/`O_CREAT` dava `EACCES` e o guard
  degradava calado — a protecao do F-238 ficava inativa exatamente no host que ela protege
  (deploy e5c0c99, 01/12). O diretorio do cofre e' gravavel pelo usuario/grupo do pool
  (`root:kvslots 2770`) e ja' esta' nos `ReadWritePaths`, entao o dono mora la'. O SO solta
  a trava quando o processo morre (inclusive em crash/kill -9), entao arquivo velho de um
  boot anterior nao vira falso positivo: nada aqui depende de checar pid.
* o dono e' **dotfile** e nao pertence ao namespace `unit-*`: a poda de orfaos
  (`prune_orphan_snapshots`), a contagem de bytes (`vault_bytes`), a reconciliacao do tier
  frio (`ColdVault.recover`) e o indice duravel o ignoram (`is_owner_file`). Apagar o
  arquivo nao derrubaria a trava ja' aberta — mas liberaria o caminho para a proxima
  instancia criar um arquivo novo e virar um segundo dono; por isso a poda nunca o toca.
* o guard **degrada** (nunca derruba o pool por isso) quando o diretorio nao pode ser
  criado/aberto, mas a degradacao e' visivel: WARNING com o motivo no journal e
  `/stats.scheduler.vault.guard` (`state`: `ativo`|`inativo`, `reason`, `line`).
* o MESMO arquivo carrega um JSON (pid, host, `state_dir`, instante) escrito depois da
  trava. E' evidencia para o operador, nao autoridade: quem decide e' a trava.
* `dir_has_foreign_owner(dir)` e' a consulta barata usada pela poda de orfaos: se outro
  processo vivo tem a trava, `prune_orphan_snapshots` nao apaga nada (o indice em memoria
  nao descreve o cofre de outro). Instancias antigas (sem este codigo) nao travam nada —
  nesse caso a poda segue como antes; a protecao aparece quando as duas pontas tem o codigo.
* o diretorio frio (`vault.cold.dir`, F-399) so' e' travado/criado com a flag do plugin
  ligada: desligado, o pool nunca toca naquele caminho e criar diretorio por conta propria
  seria efeito colateral do guard (o `/kvslots-cold` e' do host, nao do processo).
* o guard e' **inerte** quando a config nao declara `handoff_*_dir` (pool sem cofre): nada
  a isolar, nada a travar.

Nao e' um lock de "instancia unica do processo" (o `deploy` reinicia o servico: o systemd
mata o antigo e o novo trava em seguida). E' um lock de **diretorio compartilhado**.
"""
from __future__ import annotations

import errno
import json
import logging
import os
import socket
import time
from pathlib import Path
from typing import Any, Iterable

log = logging.getLogger("pool_proxy.vault_guard")

#: Nome do arquivo de trava/dono. Ele mora DENTRO do diretorio do cofre (F-422/t2522): o
#: pai do cofre em producao (`/kvslots`, `root:root 755`) nao e' gravavel pela unit
#: (`User=pool-proxy` + `ProtectSystem=strict`: os `ReadWritePaths` cobrem o cofre, o frio e o
#: diretorio de estado, **nao** o pai) e era exatamente por isso que a trava nunca abria la'.
#: O nome e' um **dotfile** e nenhum namespace do pool o reivindica (`unit-*` e o dos
#: snapshots), entao poda, contagem de bytes, reconciliacao do frio e testes o ignoram
#: (`is_owner_file`).
OWNER_FILE = ".pool-owner.lock"

#: Codigo de saida do `cli.main` quando outro processo vivo e' dono de um dos diretorios.
EXIT_OWNER_CONFLICT = 3

#: Offset do byte travado no Windows. As travas de byte do Windows sao OBRIGATORIAS (bloqueiam
#: ate' a leitura do trecho travado): travar o byte 0 tornaria o registro JSON ilegivel para
#: quem so' quer LER o dono. O lock fica bem depois dos ~200 bytes do JSON; no POSIX o
#: `flock` e' do arquivo inteiro e o offset nao muda nada.
_LOCK_OFFSET = 4096


class VaultOwnerConflict(RuntimeError):
    """Outro processo vivo ja' e' dono de um diretorio do cofre (o boot nao prossegue)."""

    def __init__(self, message: str, *, directory: str = "", owner: dict | None = None) -> None:
        super().__init__(message)
        self.directory = str(directory)
        self.owner = dict(owner or {})


# ------------------------------------------------------------------ travas de SO
def _try_lock(fd: int) -> bool:
    """Trava exclusiva nao-bloqueante no `fd`; False = outro processo tem a trava."""
    try:
        if os.name == "nt":                       # Windows: lock de 1 byte, por handle
            import msvcrt
            try:
                os.lseek(fd, _LOCK_OFFSET, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            except OSError:
                return False
            return True
        import fcntl                              # POSIX: flock por open file description
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return False
        return True
    except ImportError:                            # plataforma sem nenhuma das duas
        log.warning("vault_guard: sem flock/msvcrt nesta plataforma; dono unico desligado")
        return True


def _unlock(fd: int) -> None:
    try:
        if os.name == "nt":
            import msvcrt
            os.lseek(fd, _LOCK_OFFSET, os.SEEK_SET)   # a trava do msvcrt e' por POSICAO
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(fd, fcntl.LOCK_UN)
    except (OSError, ImportError):
        pass


def _owner_path(directory: Path) -> Path:
    """Arquivo de trava/dono de `directory`, **dentro** dele (ver `OWNER_FILE`).

    Dentro do cofre porque e' o unico diretorio do caminho que a unit deixa gravar
    (F-422/t2522: `/kvslots` e' `root:root 755`, `/kvslots/handoff` e' `root:kvslots 2770` e
    esta' nos `ReadWritePaths`). O nome e' fixo (sem hash): o dono e' do diretorio, nao do
    caminho, e um nome estavel e' o que permite reconhecer o arquivo em qualquer varredura.
    """
    return Path(directory) / OWNER_FILE


def is_owner_file(name: "str | os.PathLike[str]") -> bool:
    """`name` e' o arquivo de dono (dotfile do guard), nunca um membro do cofre?"""
    try:
        return Path(name).name == OWNER_FILE
    except (TypeError, ValueError):                # nome invalido: nao e' o nosso arquivo
        return False


def _why(exc: BaseException) -> str:
    """Motivo legivel de uma degradacao (errno conhecido vira frase; senao o tipo)."""
    err = getattr(exc, "errno", None)
    nomes = {
        errno.EACCES: "sem permissao de escrita",
        errno.EPERM: "sem permissao de escrita",
        errno.EROFS: "filesystem somente leitura",
        errno.ENOSPC: "sem espaco no filesystem",
        errno.ENOENT: "diretorio nao existe",
        errno.ENOTDIR: "caminho nao e' diretorio",
    }
    frase = nomes.get(err, "") if err is not None else ""
    return f"{frase} ({type(exc).__name__})" if frase else type(exc).__name__


def _read_owner(path: Path) -> dict:
    try:
        raw = path.read_text(encoding="utf-8").strip()
    except (OSError, PermissionError):
        return {}
    if not raw:
        return {}
    try:
        data = json.loads(raw)
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def _write_owner(fd: int, path: Path, info: dict) -> None:
    payload = (json.dumps(info, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
    try:
        os.lseek(fd, 0, os.SEEK_SET)
        os.truncate(fd, 0)
        os.write(fd, payload)
        os.fsync(fd)
    except OSError as exc:            # evidencia e' melhor esforco; a trava ja' vale
        log.debug("vault_guard: nao gravei o dono em %s (%s)", path, type(exc).__name__)


# ------------------------------------------------------------------ consulta
def dir_has_foreign_owner(directory: str | os.PathLike, *, timeout_s: float = 0.0) -> bool:
    """Outro processo vivo tem a trava deste diretorio do cofre?

    Nao cria diretorio **nem arquivo** e nao deixa a trava presa: abre o arquivo de dono que
    ja' existe, tenta a trava e solta na hora. Sem arquivo (ninguem travou este diretorio
    ainda) ou sem permissao de leitura, nao ha' dono estrangeiro — e o cofre tambem nao
    ganha um `.pool-owner.lock` novo por causa de uma varredura (t2522). Diretorio inexistente
    devolve False (ainda nao ha cofre).
    """
    path = Path(directory)
    if not str(directory) or not path.is_dir():
        return False
    if str(path.resolve()) in _HELD:              # nos somos o dono: ${PUBLIC_VALUE_002}' estrangeiro
        return False
    try:
        fd = os.open(_owner_path(path), os.O_RDWR)
    except OSError:
        return False
    try:
        if timeout_s > 0:
            deadline = time.monotonic() + float(timeout_s)
            while True:
                if _try_lock(fd):
                    _unlock(fd)
                    return False
                if time.monotonic() >= deadline:
                    return True
                time.sleep(0.05)
        if _try_lock(fd):
            _unlock(fd)
            return False
        return True
    finally:
        try:
            os.close(fd)
        except OSError:
            pass


def read_owner(directory: str | os.PathLike) -> dict:
    """Registro do dono gravado no diretorio ({} se nao ha' ou nao deu para ler)."""
    if not str(directory):
        return {}
    return _read_owner(_owner_path(Path(directory)))


# ------------------------------------------------------------------ estado (operador)
#: Diretorios que o boot TENTOU travar e o motivo de cada degradacao. O `/stats`
#: (`.scheduler.vault.guard`) e' a leitura do estado do guard sem abrir o journal.
_DIRS: list[Path] = []
_FAILED: dict[str, str] = {}
_DISABLED = ""
_INERT = ""


def _key(directory: str | os.PathLike) -> str:
    try:
        return str(Path(directory).resolve())
    except OSError:
        return str(directory)


def disable(reason: str = "POOL_VAULT_OWNER=0") -> None:
    """Marca o guard como desligado por env (o `/stats` diz o motivo, nao um `ativo` falso)."""
    global _DISABLED
    _DISABLED = str(reason or "POOL_VAULT_OWNER=0")


def status() -> dict:
    """Estado do guard para o operador: `ativo`/`inativo` + motivo. Nunca levanta.

    `line` e' a frase de uma linha (`guard: ativo` / `guard: inativo (motivo)`) e `dirs`
    detalha cada diretorio (caminho do lock, se esta' travado aqui e o erro, quando houve).
    """
    dirs = [{"dir": str(d), "lock": str(_owner_path(d)), "held": _key(d) in _HELD,
             "error": _FAILED.get(_key(d), "")} for d in _DIRS]
    sem_trava = [d for d in dirs if not d["held"]]
    if _DISABLED:
        motivo = f"desligado por {_DISABLED}"
    elif not dirs and _INERT:
        motivo = _INERT
    elif not dirs:
        motivo = "guard nao adquirido neste processo"
    else:
        motivo = "; ".join(f"{d['dir']}: {d['error'] or 'sem trava'}" for d in sem_trava)
    ativo = bool(dirs) and not sem_trava and not _DISABLED
    return {
        "state": "ativo" if ativo else "inativo",
        "reason": "" if ativo else motivo,
        "line": "guard: ativo" if ativo else f"guard: inativo ({motivo})",
        # F-427/t2529: com o guard DESLIGADO por env o lock pode continuar held e mesmo
        # assim nao proteger nada. O gauge por diretorio precisa da distincao para nao
        # publicar 1 num diretorio que nao esta' protegido.
        "disabled": bool(_DISABLED),
        "dirs": dirs,
    }


def boot_line(estado: dict | None = None) -> str:
    """F-424/t2523: a frase de UMA linha do boot (`guard: ativo`/`guard: inativo`).

    Formato pedido pelo F-424: `guard: ativo (N dirs)` quando todos os diretorios estao
    travados e `guard: inativo (motivo)` quando algum ficou sem trava (ou o guard nao foi
    adquirido). E' a MESMA verdade do `/stats.scheduler.vault.guard`, escrita de forma que
    `journalctl | grep 'guard:'` e o smoke do `tools/predeploy_gate.py` leiam sem JSON.
    """
    estado = status() if estado is None else estado
    if estado.get("state") == "ativo":
        return f"guard: ativo ({len(estado.get('dirs') or ())} dirs)"
    return f"guard: inativo ({estado.get('reason') or 'motivo desconhecido'})"


def configured_dirs(cfg: Any) -> list[str]:
    """Diretorios que a config MANDA travar (vazio = pool sem cofre, nada a proteger).

    F-424/t2523: e' o criterio de "a config exige cofre" do smoke de pre-deploy — sem ele
    um pool sem cofre (`S-AG`) reprovaria o gate por um guard que nunca teve o que travar.
    """
    try:
        return [str(p) for p in _configured_dirs(cfg)]
    except Exception:                        # noqa: BLE001 - leitura de config nunca derruba
        return []


# ------------------------------------------------------------------ guarda
#: diretorios que ESTE processo travou (caminho resolvido -> fd aberto). O fd fica aberto
#: enquanto o guard existir: fechar = liberar o dono (usado no `/stop` e nos testes).
_HELD: dict[str, int] = {}


def _track(directory: Path) -> str:
    """Registra `directory` como tentado (uma vez) e devolve a chave resolvida."""
    key = _key(directory)
    if key not in {_key(d) for d in _DIRS}:
        _DIRS.append(Path(directory))
    return key


def _configured_dirs(cfg: Any) -> list[Path]:
    settings = getattr(cfg, "settings", cfg)
    out: list[Path] = []
    seen: set[str] = set()
    for attr in ("handoff_source_dir", "handoff_target_dir"):
        raw = str(getattr(settings, attr, "") or "").strip()
        if not raw:
            continue
        path = Path(raw)
        try:
            key = str(path.resolve())
        except OSError:
            key = str(path)
        if key in seen:
            continue
        seen.add(key)
        out.append(path)
    # F-399: o tier frio do cofre e' um SEGUNDO namespace de estado do processo (as
    # geracoes em `<dir>/<generation>/state.bin`): duas instancias no mesmo diretorio
    # apagam as geracoes uma da outra no TTL (`ColdVault.expire`), exatamente como no
    # tmpfs. So' entra com a flag ligada — desligado, o pool nunca toca nesse caminho.
    cold = _cold_cfg(settings)
    if cold is not None and bool(getattr(cold, "enabled", False)):
        # t2741: a cascata (t2728) da' ao frio **um namespace por nivel** (SSD e tank, cada
        # um com o seu `index.sqlite3` + diretorios de geracao). O guard tem de travar TODOS:
        # duas instancias no mesmo tank apagariam as geracoes uma da outra no TTL, que e' o
        # mesmo raciocinio do F-399 para o diretorio unico. `tiers` vazio = o `dir` de sempre.
        brutos = [str(getattr(tier, "dir", "") or "")
                  for tier in (getattr(cold, "tiers", None) or ())]
        if not [b for b in brutos if b.strip()]:
            brutos = [str(getattr(cold, "dir", "") or "")]
        for raw in brutos:
            raw = raw.strip()
            if not raw:
                continue
            path = Path(raw)
            try:
                key = str(path.resolve())
            except OSError:
                key = str(path)
            if key not in seen:
                seen.add(key)
                out.append(path)
    return out


def _cold_cfg(settings: Any) -> Any:
    """`units.scheduler.vault.cold` da config (`None` se a arvore nao tiver o bloco)."""
    units = getattr(settings, "units", None)
    scheduler = getattr(units, "scheduler", None)
    vault = getattr(scheduler, "vault", None)
    return getattr(vault, "cold", None)


class VaultGuard:
    """Donos travados por este processo. `close()` libera (restart/teste)."""

    def __init__(self, held: dict[str, int], dirs: Iterable[Path]) -> None:
        self._held = held
        self.dirs = [str(d) for d in dirs]

    @property
    def active(self) -> bool:
        return bool(self._held)

    def holds(self, directory: str | os.PathLike) -> bool:
        if not str(directory):
            return False
        try:
            key = str(Path(directory).resolve())
        except OSError:
            key = str(directory)
        return key in self._held

    def info(self) -> dict:
        estado = status()
        return {"dirs": list(self.dirs), "pid": os.getpid(), "held": len(self._held),
                "state": estado["state"], "reason": estado["reason"], "line": estado["line"]}

    def status(self) -> dict:
        """Mesmo retrato do `/stats` (`status()` do modulo), por instancia de guard."""
        return status()

    def close(self) -> None:
        for key, fd in list(self._held.items()):
            # a vista do guard e o registro global sao dicts distintos: sem o pop daqui,
            # `holds()` continuaria dizendo True depois do close (achado do t2518).
            self._held.pop(key, None)
            _HELD.pop(key, None)
            try:
                _unlock(fd)
            finally:
                try:
                    os.close(fd)
                except OSError:
                    pass

    def __enter__(self) -> "VaultGuard":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()


def acquire(cfg: Any, *, instance: str = "", state_dir: str | None = None) -> VaultGuard:
    """Trava os diretorios do cofre da config; `VaultOwnerConflict` se um deles e' de outro.

    Devolve um `VaultGuard` que precisa sobreviver enquanto o processo atende (nos testes,
    `close()` no fim). Idempotente para os diretorios que este processo ja' trava.
    """
    dirs = _configured_dirs(cfg)
    acquired: dict[str, int] = {}
    global _INERT
    if not dirs:
        # pool sem cofre: nao ha' nada a isolar (o `/stats` diz isso em vez de "inativo"
        # sem motivo, que viraria alarme falso num pool sem tmpfs).
        _INERT = "sem cofre configurado (nada a travar)"
    if not instance:
        instance = f"{socket.gethostname()}:{os.getpid()}"
    for directory in dirs:
        key = _track(directory)
        if key in _HELD or key in acquired:        # ja' e' nosso (re-acquire)
            _FAILED.pop(key, None)
            continue
        try:
            directory.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            _FAILED[key] = _why(exc)
            log.warning("vault_guard: cofre %s continuara' SEM TRAVA: nao criei o diretorio "
                        "(%s); guard INATIVO para ele — o F-238 fica sem protecao e um "
                        "staging no mesmo cofre pode podar estes snapshots",
                        directory, _why(exc))
            continue
        path = _owner_path(directory)
        try:
            fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
        except OSError as exc:
            _FAILED[key] = _why(exc)
            log.warning("vault_guard: cofre %s ficara' SEM TRAVA: nao abri %s (%s); guard "
                        "INATIVO para ele — o F-238 fica sem protecao neste diretorio. O "
                        "arquivo de dono mora DENTRO do cofre (F-422): de a unit escrita "
                        "no diretorio do cofre (`ReadWritePaths`/dono do grupo)",
                        directory, path, _why(exc))
            continue
        if not _try_lock(fd):
            owner = _read_owner(path)
            try:
                os.close(fd)
            except OSError:
                pass
            for key2, fd2 in acquired.items():
                _unlock(fd2)
                try:
                    os.close(fd2)
                except OSError:
                    pass
                acquired.pop(key2, None)
            quem = (f"pid={owner.get('pid')} instance={owner.get('instance')!r} "
                    f"state_dir={owner.get('state_dir')!r} desde {owner.get('started_at')}"
                    if owner else "dono desconhecido (registro ausente)")
            msg = (
                f"cofre: {directory} ja' tem um dono VIVO ({quem}); este pool recusa subir. "
                f"Duas instancias no mesmo `handoff_source_dir`/`handoff_target_dir` (ou no "
                f"mesmo `vault.cold.dir`) apagam os snapshots uma da outra no "
                f"`prune_orphan_snapshots`/TTL do frio (t2487 §7). "
                f"De a esta instancia `handoff_source_dir`/`handoff_target_dir`/"
                f"`vault.cold.dir` proprios (ex.: sob o `POOL_PROXY_STATE_DIR` dela) e suba "
                f"de novo."
            )
            log.error("vault_guard: %s", msg)
            raise VaultOwnerConflict(msg, directory=str(directory), **{'owner':owner})
        info = {
            "pid": os.getpid(),
            "instance": instance,
            "host": socket.gethostname(),
            "state_dir": str(state_dir if state_dir is not None else _state_dir()),
            "dir": str(directory),
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        _write_owner(fd, path, info)
        acquired[key] = fd
        _FAILED.pop(key, None)
        log.info("vault_guard: cofre %s travado por %s (pid %d)", directory, instance,
                 os.getpid())
    _HELD.update(acquired)
    return VaultGuard(acquired, dirs)


def _state_dir() -> str:
    try:
        from .obs.paths import state_dir
        return state_dir()
    except Exception:                              # noqa: BLE001 - evidencia, nao bloqueio
        return os.environ.get("POOL_PROXY_STATE_DIR", "").strip()


def reset() -> None:
    """Libera TUDO que este processo travou (fim do processo/teste; nao e' API do pool)."""
    _DIRS.clear()
    _FAILED.clear()
    global _DISABLED, _INERT
    _DISABLED = ""
    _INERT = ""
    for key, fd in list(_HELD.items()):
        _HELD.pop(key, None)
        _unlock(fd)
        try:
            os.close(fd)
        except OSError:
            pass
