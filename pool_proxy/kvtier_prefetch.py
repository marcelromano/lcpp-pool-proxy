"""t1784/P2: leitura antecipada do trio (page cache ou tmpfs) enquanto o pedido espera.

O restore do handoff 27B custa 3,4-4,7 s e a t1780 decompos 3,5 GB em ~1,5 s de
leitura + ~1,9-3,2 s de aplicacao no slot (que muta o KV e continua sincrona). So a
leitura e movivel: este modulo le o trio ANTES de a engine pedir o restore, para que
o ``read_raw`` da engine encontre as paginas no page cache (ou, no modo ``tmpfs``,
tambem uma copia residente em tmpfs).

Regras de desenho (as mesmas do ``kvtier_phase``/``AsyncVerifier``):

* **advisory, nunca bloqueia**: um job perdido/abortado nao muda o veredito de nada;
  a prova continua sendo o arquivo lido pela engine. ``wait(0)`` devolve na hora.
* **fora do event loop e fora do flock**: uma thread propria por vez (a leitura e
  sequencial, um job por gid), sem pegar ``store.lock``; um ENOENT (demotion/TTL no
  meio) aborta o job em silencio.
* **aplicacao no slot sem mudanca**: nada aqui altera o caminho do arquivo que a
  engine le; o job apenas aquece as paginas (``pagecache``) e, opcionalmente,
  materializa uma copia verificavel em tmpfs (``tmpfs``) para medicao e para o caso
  de a engine reler membros depois do restore.
* **nada de chave de sessao no log**: o sample guarda o ``generation`` hex, o tier e
  numeros; nunca o nome logico do snapshot.
"""
from __future__ import annotations

import errno
import logging
import os
from pathlib import Path
import queue
import threading
import time
from collections import deque

from .kvtier_phase import phase

log = logging.getLogger('pool_proxy.kvtier_prefetch')

MODES = ('pagecache', 'tmpfs')
MIB = 1024 * 1024


class PrefetchJob:
    """Handle de um trio em pre-busca. ``wait`` nunca levanta e nunca trava o restore."""

    def __init__(self, key, directory, members, *, tier='hot', generation=None,
                 mode='pagecache', scratch=None):
        self.key = key
        self.directory = Path(directory)
        self.members = list(members)
        self.tier = tier
        self.generation = generation
        self.mode = mode
        self.scratch = Path(scratch) if scratch else None
        self.total = 0
        self.bytes = 0
        self.digest_ms = 0.0
        self.read_ms = 0.0
        self.write_ms = 0.0
        self.outcome = 'pending'
        self.error = None
        self.ts = time.time()
        self.started_ns = time.monotonic_ns()
        self.done_ns = None
        self.done = threading.Event()
        self.cancel = threading.Event()
        self.release_when_done = False
        self._lock = threading.Lock()

    # -- leitura (roda na thread do fetcher) ------------------------------
    def run(self, chunk_bytes):
        t0 = time.monotonic_ns()
        try:
            self.total = sum(int(p.stat().st_size) for p in
                             (self.directory / name for name in self.members))
            if self.scratch is not None:
                self.scratch.mkdir(parents=True, exist_ok=True)
            for name in self.members:
                if self.cancel.is_set():
                    self.outcome = 'cancelled'
                    return
                self._member(name, chunk_bytes)
            self.outcome = 'ok'
        except FileNotFoundError:
            self.outcome = 'absent'
        except OSError as exc:
            self.outcome = 'error'
            self.error = errno.errorcode.get(exc.errno, type(exc).__name__)
            log.warning('tier_prefetch_error %s', _jd({'generation': self.generation,
                                                       'error': self.error}))
        finally:
            self.read_ms = round(self.read_ms, 3)
            self.write_ms = round(self.write_ms, 3)
            self.done_ns = time.monotonic_ns()
            self.digest_ms = round((self.done_ns - t0) / 1e6, 3)
            self.done.set()

    def _member(self, name, chunk_bytes):
        source = self.directory / name
        sink = None
        fd = os.open(source, os.O_RDONLY)
        try:
            if hasattr(os, 'posix_fadvise'):
                try:
                    # WILLNEED e dica, nao reserva: se o kernel nao couber, nada quebra.
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_WILLNEED)
                except OSError:
                    pass
            if self.scratch is not None:
                sink = os.open(self.scratch / name,
                               os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            while True:
                if self.cancel.is_set():
                    self.outcome = 'cancelled'
                    return
                t0 = time.monotonic_ns()
                block = os.read(fd, chunk_bytes)
                self.read_ms += (time.monotonic_ns() - t0) / 1e6
                if not block:
                    break
                with self._lock:
                    self.bytes += len(block)
                if sink is not None:
                    t0 = time.monotonic_ns()
                    os.write(sink, block)
                    self.write_ms += (time.monotonic_ns() - t0) / 1e6
        finally:
            os.close(fd)
            if sink is not None:
                os.close(sink)

    # -- consumidores -----------------------------------------------------
    def wait(self, timeout=None):
        """Espera (limitada) o fim do job. ``timeout=0`` e uma consulta."""
        if timeout is None:
            self.done.wait()
        else:
            self.done.wait(max(0.0, float(timeout)))
        return self.done.is_set()

    def release(self):
        """Remove a copia tmpfs (best-effort); o page cache fica."""
        if self.scratch is None:
            return True
        try:
            for p in self.scratch.iterdir():
                p.unlink(missing_ok=True)
            self.scratch.rmdir()
            return True
        except OSError:
            return False

    def snapshot(self):
        elapsed = ((self.done_ns or time.monotonic_ns()) - self.started_ns) / 1e6
        rate = (self.bytes / MIB) / (elapsed / 1000.0) if elapsed > 0 else 0.0
        return {'generation': self.generation, 'tier': self.tier, 'mode': self.mode,
                'outcome': self.outcome, 'bytes': self.bytes, 'total': self.total,
                'ms': round(elapsed, 3), 'read_ms': round(self.read_ms, 3),
                'write_ms': round(self.write_ms, 3),
                'mb_s': round(rate, 1), 'error': self.error, 'ts': self.ts}


class TrioPrefetcher:
    """Uma thread, uma fila curta, jobs idempotentes por (gid, tier).

    A fila e limitada: pre-busca e melhor-esforco e nunca pode competir com a banda
    do restore real. Um job que nao cabe volta como ``None`` e conta ``dropped``.
    """

    def __init__(self, store, *, mode='pagecache', chunk_bytes=4 * MIB,
                 max_queue=8, max_bytes=4 * 1024**3, tmpfs_root=None,
                 capacity=32, recorder=None):
        if mode not in MODES:
            raise ValueError('prefetch mode must be one of ' + ','.join(MODES))
        self.store = store
        self.mode = mode
        self.chunk_bytes = max(64 * 1024, int(chunk_bytes))
        self.max_bytes = int(max_bytes)
        self.tmpfs_root = Path(tmpfs_root) if tmpfs_root else Path(store.hot)
        self.capacity = max(1, int(capacity))
        self.queue = queue.Queue(maxsize=max(1, int(max_queue)))
        self.counts = {'queued': 0, 'ok': 0, 'absent': 0, 'error': 0,
                       'cancelled': 0, 'dropped': 0, 'too_big': 0, 'reused': 0}
        self.recent = deque(maxlen=self.capacity)
        self._thread = None
        self._mu = threading.Lock()
        self._closed = False
        self._jobs = {}
        self.recorder = recorder

    # -- produtor ---------------------------------------------------------
    def submit(self, key, directory, members, *, tier='hot', generation=None):
        generation = generation or Path(str(directory)).name
        ident = (str(directory), str(generation), tier)
        with self._mu:
            running = self._jobs.get(ident)
            if running is not None and not running.done.is_set():
                self.counts['reused'] += 1
                return running
        scratch = None
        if self.mode == 'tmpfs':
            scratch = self.tmpfs_root / ('.prefetch-' + str(generation))
        job = PrefetchJob(key, directory, members, tier=tier, generation=generation,
                          mode=self.mode, scratch=scratch)
        try:
            total = sum(int((Path(directory) / name).stat().st_size) for name in job.members)
        except OSError:
            self.counts['absent'] += 1
            job.outcome = 'absent'
            job.done.set()
            return job
        if total > self.max_bytes:
            self.counts['too_big'] += 1
            job.outcome = 'too_big'
            job.total = total
            job.done.set()
            return job
        self._ensure_thread()
        try:
            self.queue.put_nowait(job)
        except queue.Full:
            self.counts['dropped'] += 1
            job.outcome = 'dropped'
            job.done.set()
            return job
        with self._mu:
            self._jobs[ident] = job
        self.counts['queued'] += 1
        return job

    def _ensure_thread(self):
        with self._mu:
            if self._thread is None and not self._closed:
                self._thread = threading.Thread(target=self._run, name='kvtier-prefetch',
                                                daemon=True)
                self._thread.start()

    # -- consumidor -------------------------------------------------------
    def _run(self):
        while True:
            job = self.queue.get()
            try:
                if job is None:
                    return
                with phase('prefetch'):
                    job.run(self.chunk_bytes)
                self._settle(job)
            except Exception as exc:  # pre-busca nunca derruba nada
                self.counts['error'] += 1
                job.outcome = 'error'
                job.error = type(exc).__name__
                job.done.set()
                log.warning('tier_prefetch_error %s', _jd({'error': type(exc).__name__}))
            finally:
                self.queue.task_done()

    def _settle(self, job):
        self.counts[job.outcome] = self.counts.get(job.outcome, 0) + 1
        sample = job.snapshot()
        self.recent.append(sample)
        if job.outcome == 'ok':
            log.info('tier_prefetch %s', _jd({k: sample[k] for k in
                                              ('generation', 'tier', 'mode', 'bytes', 'ms',
                                               'mb_s')}))
        if self.recorder is not None:
            try:
                self.recorder.record('prefetch', job.outcome,
                                     {'prefetch_read': sample['read_ms'],
                                      'prefetch_write': sample['write_ms'],
                                      'prefetch': sample['ms'],
                                      'total': sample['ms']},
                                     generation=job.generation,
                                     engine_ms=None, n_bytes=sample['bytes'])
            except Exception:
                pass
        with self._mu:
            for ident, running in list(self._jobs.items()):
                if running is job:
                    del self._jobs[ident]
        if job.release_when_done:
            job.release()

    # -- espera/limpeza ---------------------------------------------------
    def wait(self, job, timeout=None):
        if job is None:
            return True
        return job.wait(timeout)

    def release_after(self, job):
        """Libera a copia tmpfs do job quando ele terminar (sem corrida com a escrita).

        Chamado pelo handoff DEPOIS da aplicacao no slot: se o job ainda le, a limpeza
        acontece no ``_settle`` da thread do fetcher, sob o mesmo lock; se ja terminou,
        libera agora. Nunca apaga um arquivo aberto para leitura-escrita.
        """
        if job is None:
            return True
        with self._mu:
            if job.done.is_set():
                return job.release()
            job.release_when_done = True
        return True

    def wait_idle(self, timeout=10.0, *, poll_s=0.02):
        deadline = time.monotonic() + max(0.0, float(timeout))
        while time.monotonic() < deadline:
            if self.queue.unfinished_tasks == 0:
                return True
            time.sleep(poll_s)
        return self.queue.unfinished_tasks == 0

    def stop(self, timeout=5.0):
        with self._mu:
            self._closed = True
            thread, self._thread = self._thread, None
        if thread is None:
            return True
        try:
            self.queue.put_nowait(None)
        except queue.Full:
            return False
        thread.join(timeout)
        return not thread.is_alive()

    def stats(self):
        return {'mode': self.mode, 'chunk_bytes': self.chunk_bytes,
                'counts': dict(self.counts), 'recent': list(self.recent)[-8:]}


def _jd(value):
    import json
    try:
        return json.dumps(value, sort_keys=True, separators=(',', ':'), default=str)
    except Exception:
        return '{"error":"unserializable"}'
