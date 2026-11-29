"""t2401 — contadores do pool-proxy que sobrevivem ao restart do processo.

O pool publica contadores monotonos **por processo**: `pool_unit_state_ops_total` (save/
restore do estado da unidade) e o bloco `virtual_slots` do `/stats` (`parks`, `restores`,
`park_failures`, `refused`, ...). Um restart zera todos — e a observacao do canal G4b
(t2383/t2395) recomeca do zero: em 27/11 o restart das 23:52 apagou 27 h de contagem sem
que o `/metrics` dissesse que a serie tinha reiniciado.

Este modulo grava um retrato periodico em `<estado>/counters.json` e devolve os numeros na
subida. Formato (versionado, aditivo — leitor tolerante a campo desconhecido):

    {"version": 1, "saved_at": "2026-11-28T12:00:00+00:00",
     "unit_state_ops": [["amd-block-35b", "save", "ok", 7], ...],
     "virtual_slots": {"parks": 3, "restores": 2, ..., "refused": {"host_cap": 1}},
     "metrics": {"virtual_evictions": [...], "virtual_restores": [...], ...},
     "draft_tokens": [["qwen3.6-35b", "amd", 590], ...],
     "draft_accepted": [["qwen3.6-35b", "amd", 107], ...],
     "draft_rounds": [["qwen3.6-35b", "amd", 149], ...]}

`draft_*` e' a t2429 (F-102): os aditivos de `pool_draft_tokens_total`/`_accepted_total`/
`_rounds_total` (t2426/F-099) tambem sobrevivem ao restart — sem isso a profundidade efetiva
do draft (`draft/rodada`) recomeçava do zero a cada restart do pool.

Regras de desenho:

* **escrita atomica**: `tmp` no MESMO diretorio (rename so e' atomico dentro do mesmo
  filesystem) + `flush` + `fsync` + `os.replace`. Um leitor (o proprio pool reiniciando)
  nunca ve meio arquivo: ou o retrato anterior, ou o novo.
* **nunca levanta**: persistir contador e' observacao. Erro de escrita vira `log.warning`
  (com o motivo) e o pool segue servindo; o pior caso e' o de antes (contador zerado no
  restart).
* **opt-in**: quem liga e' o processo real (`cli.main` passa `persist_counters=True` para o
  `App`). A suite de testes constroi `App` sem persistencia, entao um teste nunca herda
  contador de outro pelo diretorio de estado compartilhado do `conftest`.
"""
from __future__ import annotations

import datetime
import json
import logging
import os
import threading

from .paths import state_path

log = logging.getLogger("pool_proxy.counters")

#: Versao do formato do arquivo. Incrementar quando um campo mudar de tipo; campos novos
#: sao aditivos e nao exigem bump (o leitor so consome o que conhece).
VERSION = 1
#: Cadencia do retrato. 30 s e' barato (arquivo de poucos KiB) e limita a perda a 30 s.
DEFAULT_INTERVAL_S = 30.0
#: Variavel de ambiente para apontar o arquivo (teste/deploy sem tocar no diretorio de estado).
PATH_ENV = "POOL_COUNTERS_FILE"
FILENAME = "counters.json"


def counters_path() -> str:
    """`POOL_COUNTERS_FILE`, senao `<estado>/counters.json` (`paths.state_dir()`)."""
    return os.environ.get(PATH_ENV, "").strip() or state_path(FILENAME)


class CounterStore:
    """Retrato atomico dos contadores do pool + thread de flush periodico.

    `collect` e' um callable sem argumentos que devolve o payload (dict). Quem chama decide
    o que persistir (`App._collect_counters`); o store nao conhece `Metrics` nem scheduler.
    """

    def __init__(self, path: str | None = None, *, interval_s: float = DEFAULT_INTERVAL_S) -> None:
        self.path = path or counters_path()
        self.interval_s = max(1.0, float(interval_s))
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self.saves = 0
        self.loads = 0
        self.errors = 0

    # -- leitura -------------------------------------------------------
    def load(self) -> dict:
        """Retrato anterior (dict vazio quando nao existe, esta corrompido ou e' de outra versao)."""
        try:
            with open(self.path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
        except FileNotFoundError:
            return {}
        except (OSError, ValueError) as exc:
            self.errors += 1
            log.warning("counters: retrato %s ilegivel (%s: %s); contadores comecam do zero",
                        self.path, type(exc).__name__, exc)
            return {}
        if not isinstance(data, dict) or data.get("version") != VERSION:
            log.info("counters: retrato %s de versao desconhecida (%s); ignorado",
                     self.path, (data or {}).get("version") if isinstance(data, dict) else "?")
            return {}
        self.loads += 1
        return data

    # -- escrita -------------------------------------------------------
    def save(self, payload: dict) -> bool:
        """Grava `payload` atomicamente. True = publicado; False = falhou (logado)."""
        if not isinstance(payload, dict):
            return False
        body = {"version": VERSION,
                "saved_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                **payload}
        directory = os.path.dirname(self.path) or "."
        tmp = f"{self.path}.tmp.{os.getpid()}.{threading.get_ident()}"
        with self._lock:
            try:
                os.makedirs(directory, exist_ok=True)
                with open(tmp, "w", encoding="utf-8") as fh:
                    json.dump(body, fh, separators=(",", ":"), sort_keys=True, allow_nan=False)
                    fh.flush()
                    os.fsync(fh.fileno())
                os.replace(tmp, self.path)
                self._fsync_dir(directory)
            except (OSError, ValueError) as exc:
                self.errors += 1
                log.warning("counters: falha ao gravar %s (%s: %s); contadores seguem so em "
                            "memoria ate o proximo retrato", self.path, type(exc).__name__, exc)
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
                return False
            self.saves += 1
            return True

    @staticmethod
    def _fsync_dir(directory: str) -> None:
        """`fsync` do diretorio para o rename sobreviver a queda (best-effort: Windows nao abre dir)."""
        try:
            fd = os.open(directory, os.O_RDONLY)
        except OSError:
            return
        try:
            os.fsync(fd)
        except OSError:
            pass
        finally:
            try:
                os.close(fd)
            except OSError:
                pass

    # -- ciclo de vida -------------------------------------------------
    def flush(self, collect) -> bool:
        """Coleta agora e grava. Falha de coleta tambem e' observacao (nunca levanta)."""
        try:
            payload = collect()
        except Exception as exc:      # noqa: BLE001 - persistencia nunca derruba o pool
            self.errors += 1
            log.warning("counters: coleta falhou (%s: %s)", type(exc).__name__, exc)
            return False
        return self.save(payload)

    def start(self, collect, *, interval_s: float | None = None) -> None:
        """Primeiro retrato na hora e depois a cada `interval_s` (default do store)."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        every = self.interval_s if interval_s is None else max(1.0, float(interval_s))

        def loop() -> None:
            while not self._stop.is_set():
                self.flush(collect)
                if self._stop.wait(every):
                    break

        self._thread = threading.Thread(target=loop, name="pool-counters", daemon=True)
        self._thread.start()

    def stop(self, collect=None, timeout: float = 2.0) -> None:
        """Fecha a thread (um ultimo retrato com `collect`, se dado) — shutdown limpo."""
        self._stop.set()
        thread = self._thread
        self._thread = None
        if thread is not None:
            thread.join(timeout)
        if collect is not None:
            self.flush(collect)
