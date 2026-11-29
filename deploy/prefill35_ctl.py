#!/usr/bin/env python3
"""prefill35-ctl — dono UNICO da troca 27B <-> 35B na RTX 3090 (LXC rtx3090-host).

Motivo: o 35B nao coexiste com o 27B residente (22,3 GB + 18,5 GB > 24,5 GB). O handoff
prefill-3090 -> decode-MI50 do 35B exige parar `nvidia-ik`, subir um engine 35B de prefill,
e SEMPRE devolver o 27B. Este processo e o unico que toca nos dois engines da 3090:

  * pega a vez no `gpu-run` (flock /root/gpu.lock + ticket em /run/gpu-queue) para nao correr
    com janelas de experimento; recusa a troca se houver ticket vivo na fila;
  * drena o 27B (/slots sem slot processando) antes de parar;
  * registra cada passo num ledger append-only com fsync (/var/lib/prefill35/ledger.jsonl);
  * reconcilia no boot: ledger aberto ou engine 35B no ar => para o 35B e sobe o 27B;
  * TTL + heartbeat: se o pool-proxy morrer no meio, o 27B volta sozinho;
  * falha ao devolver o 27B nao e silenciosa: arquivo de alarme + retentativa em background.

API (bearer key, /etc/prefill35/ctl.env):
  GET  /health                      estado resumido (sempre 200; `ok` diz se o 27B esta de pe)
  GET  /state                       estado detalhado + ultimos eventos do ledger
  POST /open    {request_id, ttl_s} abre a janela (para o 27B, sobe o 35B de prefill)
  POST /heartbeat {token}           estende o TTL
  POST /link    {token, filename}   hardlink do snapshot para o diretorio do destino (mesmo tmpfs)
  POST /close   {token, reason, filename} para o 35B, apaga slots, sobe o 27B e prova
  *    /engine/...                  passthrough para o engine 35B (loopback, so com janela aberta)

Sem dependencias externas (stdlib). Roda como root (systemctl).
"""
from __future__ import annotations

import errno
import hashlib
import hmac
import json
import os
import shutil
import socket
import sqlite3
import re
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def _env(name, default=""):
    return os.environ.get(name, default)


def _envf(name, default):
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return float(default)


def _envi(name, default):
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return int(default)


CFG = {
    "kv_tiers_enabled": _env("KV_TIERS_ENABLED", "0") == "1",
    "port": _envi("CTL_PORT", 8017),
    "key": _env("CTL_KEY", ""),
    "prod_unit": _env("PROD_UNIT", "nvidia-ik"),
    "prod_url": _env("PROD_URL", "http://127.0.0.1:8001").rstrip("/"),
    "prod_key_file": _env("PROD_KEY_FILE", "/etc/nvidia-ik.env.secrets"),
    "prod_key_var": _env("PROD_KEY_VAR", "NVIDIA_ENGINE_API_KEY"),
    "prod_model_path": _env("PROD_MODEL_PATH", ""),
    "prod_np": _envi("PROD_NP", 2),
    "prefill_unit": _env("PREFILL_UNIT", "prefill-35b"),
    "prefill_url": _env("PREFILL_URL", "http://127.0.0.1:8011").rstrip("/"),
    "prefill_key": _env("PREFILL_API_KEY", ""),
    "prefill_model_path": _env("PREFILL_MODEL_PATH", ""),
    "prefill_save_dir": _env("PREFILL_SAVE_DIR", "/kvslots/handoff"),
    "target_link_dir": _env("TARGET_LINK_DIR", "/kvslots/router/mi50-35b"),
    "drain_timeout_s": _envf("DRAIN_TIMEOUT_S", 120.0),
    "prod_stop_timeout_s": _envf("PROD_STOP_TIMEOUT_S", 180.0),
    "prod_start_timeout_s": _envf("PROD_START_TIMEOUT_S", 300.0),
    "prefill_start_timeout_s": _envf("PREFILL_START_TIMEOUT_S", 240.0),
    "prefill_stop_timeout_s": _envf("PREFILL_STOP_TIMEOUT_S", 120.0),
    "open_ttl_s": _envf("OPEN_TTL_S", 900.0),
    "ttl_grace_s": _envf("TTL_GRACE_S", 120.0),
    "post_probe_timeout_s": _envf("POST_PROBE_TIMEOUT_S", 120.0),
    "ledger": _env("LEDGER", "/var/lib/prefill35/ledger.jsonl"),
    "alarm": _env("ALARM_FILE", "/var/lib/prefill35/RESTORE_FAILED"),
    "gpu_lock": _env("GPU_LOCK", "/root/gpu.lock"),
    "gpu_queue": _env("GPU_QUEUE", "/run/gpu-queue"),
    "poll_s": _envf("POLL_S", 0.5),
    "recover_interval_s": _envf("RECOVER_INTERVAL_S", 30.0),
}

TICKET_NAME = "prefill35"


# --------------------------------------------------------------------------- infra
class Real:
    """Efeitos colaterais reais; os testes injetam um dublê."""

    def systemctl(self, *args, timeout=None):
        cmd = ["systemctl"] + list(args)
        try:
            p = subprocess.run(cmd, capture_output=True, text=True,
                               timeout=timeout or 240)
            return p.returncode, (p.stdout or "").strip(), (p.stderr or "").strip()
        except subprocess.TimeoutExpired:
            return 124, "", "timeout"
        except OSError as exc:
            return 127, "", str(exc)

    def http(self, method, url, body=None, headers=None, timeout=10.0):
        data = None if body is None else json.dumps(body).encode()
        hdrs = {"Content-Type": "application/json"}
        if headers:
            hdrs.update(headers)
        req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                raw = r.read()
                try:
                    return r.status, json.loads(raw or b"{}")
                except ValueError:
                    return r.status, {"raw": raw[:512].decode("utf-8", "replace")}
        except urllib.error.HTTPError as exc:
            raw = exc.read()
            try:
                return exc.code, json.loads(raw or b"{}")
            except ValueError:
                return exc.code, {"raw": raw[:512].decode("utf-8", "replace")}
        except (urllib.error.URLError, OSError, socket.timeout) as exc:
            return 0, {"error": type(exc).__name__}

    def sleep(self, s):
        time.sleep(s)

    def now(self):
        return time.time()

    def monotonic(self):
        return time.monotonic()


# ---- t2420 (F-078): atribuicao de 401 ------------------------------------
# O journal do engine passou a dizer ip/metodo+path/sha256[:12] do token recebido; do lado
# do ctl o que falta e dizer QUAL chave foi enviada e em que epoch. A chave NUNCA entra no
# log: so o rotulo sha256[:12] e o comprimento.
def _key_fingerprint(key):
    if not key:
        return "none"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]


def _log_field(value, limit=160):
    """Bounded, sem caracteres de controle: um path/hostil nao forja linha de journal."""
    out = []
    for ch in str(value if value is not None else ""):
        if len(out) >= limit:
            out.append("...")
            break
        out.append(ch if " " <= ch <= "~" else "?")
    return "".join(out)


class Ledger:
    """Append-only, fsync por evento. Uma linha JSON por evento."""

    def __init__(self, path):
        self.path = path
        self.lock = threading.Lock()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.seq = 0
        self.events: list[dict] = []      # copia em memoria (ultimos N) para /state
        self._tail = 0
        try:
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    try:
                        row = json.loads(line)
                    except ValueError:
                        continue
                    self._tail = max(self._tail, int(row.get("seq") or 0))
                    self.events.append(row)
            self.events = self.events[-64:]
        except FileNotFoundError:
            pass

    def append(self, event, **fields):
        with self.lock:
            self._tail += 1
            row = {"seq": self._tail, "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                   "event": event, **fields}
            line = json.dumps(row, separators=(",", ":"), sort_keys=True)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
                f.flush()
                os.fsync(f.fileno())
            self.events.append(row)
            self.events = self.events[-64:]
            return row

    def last(self, n=8):
        return list(self.events[-n:])


class SwapError(Exception):
    def __init__(self, reason, detail=""):
        super().__init__(reason)
        self.reason = reason
        self.detail = detail


# --------------------------------------------------------------------------- controle
class Control:
    """Maquina de estados da troca. Uma troca por vez (self.lock)."""

    def __init__(self, cfg=None, io=None, ledger=None):
        self.cfg = dict(CFG if cfg is None else cfg)
        self.io = io or Real()
        self.ledger = ledger or Ledger(self.cfg["ledger"])
        self.lock = threading.Lock()
        self.state = "idle"          # idle | open
        self.token = None
        self.request_id = None
        self.opened_at = 0.0
        self.deadline = 0.0
        self.filename = None
        self.steps: dict[str, float] = {}
        self.last_error = ""
        self._ticket = None
        self._lock_fd = None
        self._stop = threading.Event()
        self._recover_thread = None
        self.engine_epoch = ""       # t2420: ultima epoch autenticada provada por /slot-operations
        self.tier_guard = self.cfg.get('kv_tiers_enabled', False)
        if self.tier_guard:
            db = self._guard_db()
            try:
                with db:
                    db.execute('CREATE TABLE IF NOT EXISTS operations(op_id TEXT PRIMARY KEY, payload TEXT NOT NULL)')
            finally:
                db.close()

    def _guard_db(self):
        db = sqlite3.connect(self.cfg['ledger'] + '.slotops.sqlite3', timeout=30)
        db.execute('PRAGMA synchronous=FULL')
        return db

    def _guard_pending(self):
        if not self.tier_guard:
            return False
        db = self._guard_db()
        try:
            return bool(db.execute('SELECT 1 FROM operations LIMIT 1').fetchone())
        finally:
            db.close()

    def engine_request(self, method, path, body=None, timeout=600):
        # Serialize the state gate with close/reconcile, including transport.
        # A long prefill is drained rather than stopped by TTL concurrently.
        with self.lock:
            if self.state != 'open':
                return 409, {'error': 'window_closed'}
            op = re.fullmatch(r'/slots/\d+\?action=(save|restore|erase)', path)
            ack = re.fullmatch(r'/slot-operations/([^/]+)/ack', path)
            tracked = self.tier_guard and method == 'POST' and op
            if tracked:
                body = body or {}
                if (not isinstance(body.get('op_id'), str)
                        or any(k not in body for k in ('engine_id','engine_epoch','owner','owner_seq'))):
                    return 400, {'error': 'incomplete_operation_identity'}
                if op[1] in ('save', 'restore') and not re.fullmatch(
                        r'/(?:kvslots/handoff/tiers|kvslots-cold)/(?:stage-|\.stage-)?[A-Za-z0-9_-]{1,128}/state\.bin',
                        body.get('filename', '')):
                    return 400, {'error': 'tier_namespace_required'}
                if op[1] == 'save' and (type(body.get('max_save_bytes')) is not int or body['max_save_bytes'] <= 0):
                    return 400, {'error': 'save_budget_required'}
                encoded = json.dumps({'path': path, 'body': body}, sort_keys=True)
                db = self._guard_db()
                try:
                    with db:
                        previous = db.execute('SELECT payload FROM operations WHERE op_id=?', (body['op_id'],)).fetchone()
                        if previous and previous[0] != encoded:
                            return 409, {'error': 'operation_payload_conflict'}
                        db.execute('INSERT OR IGNORE INTO operations VALUES(?,?)', (body['op_id'], encoded))
                finally:
                    db.close()
            if self.tier_guard and method == 'POST' and ack:
                db = self._guard_db()
                try:
                    row = db.execute('SELECT payload FROM operations WHERE op_id=?', (ack[1],)).fetchone()
                    if row:
                        expected = json.loads(row[0])['body']
                        if any((body or {}).get(k) != expected[k] for k in ('engine_id','engine_epoch','owner','owner_seq')):
                            return 409, {'error': 'ack_identity_mismatch'}
                finally:
                    db.close()
            status, data = self.prefill(method, path, body, timeout=timeout)
            if self.tier_guard and method == 'POST' and ack and 200 <= status < 300:
                db = self._guard_db()
                try:
                    with db:
                        db.execute('DELETE FROM operations WHERE op_id=?', (ack[1],))
                finally:
                    db.close()
            if tracked and status in (400, 409, 501):
                # Release only an exact authenticated preaccept proof. Network
                # errors/HTTP200 failures retain the guard until the pool ACKs.
                cap_status, cap = self.prefill('GET', '/slot-operations')
                query_status, _ = self.prefill('GET', '/slot-operations/' + body['op_id'])
                if (cap_status == 200 and query_status == 404
                        and all(cap.get(k) == body[k] for k in ('engine_id','engine_epoch','owner'))
                        and cap.get('next_seq') == body['owner_seq']):
                    db = self._guard_db()
                    try:
                        with db:
                            db.execute('DELETE FROM operations WHERE op_id=?', (body['op_id'],))
                    finally:
                        db.close()
            return status, data

    # ---- helpers ---------------------------------------------------------
    def prod_key(self):
        try:
            with open(self.cfg["prod_key_file"], "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line.startswith(self.cfg["prod_key_var"] + "="):
                        return line.split("=", 1)[1].strip()
        except OSError:
            return ""
        return ""

    def _auth(self, key):
        return {"Authorization": "Bearer " + key} if key else {}

    def _note_401(self, backend, method, path, key, status, url):
        """t2420 (F-078): 401 sai no journal e no ledger com a identidade da chave enviada."""
        if status != 401:
            return
        line = ("401 atribuido: backend=%s path=%s key_sha256=%s key_len=%d engine_epoch=%s url=%s"
                % (backend, _log_field(method + " " + path, 120), _key_fingerprint(key),
                   len(key or ""), _log_field(self.engine_epoch or "desconhecida", 64),
                   _log_field(url, 120)))
        print(line, flush=True)
        try:
            self.ledger.append("unauthorized", backend=backend,
                               path=_log_field(method + " " + path, 120),
                               key_sha256=_key_fingerprint(key), key_len=len(key or ""),
                               engine_epoch=self.engine_epoch or None)
        except OSError:
            pass

    def _note_epoch(self, path, status, data):
        """Guarda a epoch autenticada de `/slot-operations` para rotular o proximo 401."""
        if (200 <= status < 300 and path.startswith("/slot-operations")
                and isinstance(data, dict) and isinstance(data.get("engine_epoch"), str)
                and data["engine_epoch"]):
            self.engine_epoch = data["engine_epoch"]

    def prod(self, method, path, body=None, timeout=10.0):
        key = self.prod_key()
        status, data = self.io.http(method, self.cfg["prod_url"] + path, body,
                                    self._auth(key), timeout)
        self._note_401("prod-27b", method, path, key, status, self.cfg["prod_url"])
        self._note_epoch(path, status, data)
        return status, data

    def prefill(self, method, path, body=None, timeout=30.0):
        key = self.cfg["prefill_key"]
        status, data = self.io.http(method, self.cfg["prefill_url"] + path, body,
                                    self._auth(key), timeout)
        self._note_401("prefill-35b", method, path, key, status, self.cfg["prefill_url"])
        self._note_epoch(path, status, data)
        return status, data

    def _active(self, unit):
        rc, out, _ = self.io.systemctl("is-active", unit)
        return out == "active"

    def _gpu_tickets(self):
        try:
            names = sorted(os.listdir(self.cfg["gpu_queue"]))
        except OSError:
            return []
        live = []
        for name in names:
            try:
                with open(os.path.join(self.cfg["gpu_queue"], name), "r", encoding="utf-8") as f:
                    pid, _since, status, cmd = (f.read().strip().split("|") + ["", "", ""])[:4]
                int(pid)
            except (OSError, ValueError):
                continue
            try:
                os.kill(int(pid), 0)
            except OSError:
                continue                      # ticket morto: o gpu-run o remove
            live.append({"id": name, "pid": pid, "status": status, "cmd": cmd[:80]})
        return live

    def _acquire_gpu(self):
        """Pega a vez: sem ticket vivo e com o flock (o gpu-run respeita na entrada)."""
        tickets = [t for t in self._gpu_tickets() if t["id"] != self._ticket]
        if tickets:
            raise SwapError("gpu_busy", "gpu-run: " + tickets[0]["id"])
        try:
            import fcntl
        except ImportError:              # POSIX-only (producao no LXC rtx3090-host); fora dele so o ticket serializa
            fcntl = None
        try:
            fd = os.open(self.cfg["gpu_lock"], os.O_RDWR | os.O_CREAT, 0o600)
        except OSError as exc:
            raise SwapError("gpu_lock", str(exc))
        if fcntl is None:
            os.close(fd)
            self._lock_fd = -1
            tickets = [t for t in self._gpu_tickets() if t["id"] != self._ticket]
            if tickets:
                raise SwapError("gpu_busy", "gpu-run: " + tickets[0]["id"])
            return
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(fd)
            raise SwapError("gpu_busy", "flock ocupado")
        self._lock_fd = fd
        tickets = [t for t in self._gpu_tickets() if t["id"] != self._ticket]
        if tickets:                            # corrida: alguem passou na frente
            self._release_gpu()
            raise SwapError("gpu_busy", "gpu-run: " + tickets[0]["id"])

    def _release_gpu(self):
        if self._ticket:
            try:
                os.unlink(os.path.join(self.cfg["gpu_queue"], self._ticket))
            except OSError:
                pass
            self._ticket = None
        if self._lock_fd is not None and self._lock_fd >= 0:
            try:
                import fcntl
                fcntl.flock(self._lock_fd, fcntl.LOCK_UN)
            except (OSError, ImportError):
                pass
            try:
                os.close(self._lock_fd)
            except OSError:
                pass
        self._lock_fd = None

    def _open_ticket(self):
        """Ticket `running` no gpu-run: da a vez na fila e declara a janela ao prod-guard."""
        os.makedirs(self.cfg["gpu_queue"], exist_ok=True)
        name = "%d-%s" % (int(self.io.now() * 1000), TICKET_NAME)
        rec = "%d|%d|running|prefill35 swap (27B<->35B) request_id=%s" % (
            os.getpid(), int(self.io.now()), self.request_id or "-")
        path = os.path.join(self.cfg["gpu_queue"], name)
        with open(path, "w", encoding="utf-8") as f:
            # newline obrigatorio: gpu-run e prod-guard leem com read e sem newline
            # o read devolve EOF nao-zero, o ticket e ignorado e a janela nao e declarada
            f.write(rec + chr(10))
        self._ticket = name
        return name

    def _slots_idle(self, reader, np, need):
        """`need` amostras consecutivas sem slot processando."""
        ok = 0
        last = None
        for _ in range(2000):
            try:
                status, data = reader()
            except Exception:
                return False, last
            if status != 200:
                return False, last
            slots = data if isinstance(data, list) else data.get("data") or []
            if not isinstance(slots, list):
                return False, last
            last = slots
            busy = [s for s in slots if isinstance(s, dict) and s.get("is_processing")]
            if not busy and len(slots) == np:
                ok += 1
                if ok >= need:
                    return True, slots
            else:
                ok = 0
            self.io.sleep(self.cfg["poll_s"])
        return False, last

    def drain_prod(self):
        t0 = self.io.monotonic()
        ok, slots = self._slots_idle(lambda: self.prod("GET", "/slots"), self.cfg["prod_np"], 2)
        self.steps["prod_drain_ms"] = round((self.io.monotonic() - t0) * 1000, 1)
        if not ok:
            raise SwapError("prod_busy", "slots do 27B nao ficaram ociosos")

    def drain_prefill(self):
        t0 = self.io.monotonic()
        # engine 35B de prefill: np 2; nao falha o close se nao drenar (o stop e o que importa)
        ok, _slots = self._slots_idle(lambda: self.prefill("GET", "/slots", timeout=3.0), 2, 2)
        self.steps["prefill_drain_ms"] = round((self.io.monotonic() - t0) * 1000, 1)
        return ok

    def stop_unit(self, unit, timeout):
        t0 = self.io.monotonic()
        rc, out, err = self.io.systemctl("stop", unit, timeout=timeout)
        ms = round((self.io.monotonic() - t0) * 1000, 1)
        if rc != 0 or self._active(unit):
            raise SwapError("stop_failed", "%s rc=%s %s" % (unit, rc, err or out))
        return ms

    def start_prod(self):
        """Sobe o 27B e PROVA: health, /props do GGUF certo, np slots e POST 200 (com folga de
        alguns segundos: o engine responde /health antes de estar 100% pronto para slot/POST)."""
        t0 = self.io.monotonic()
        attempts = 0
        last = ""
        while True:
            attempts += 1
            rc, out, err = self.io.systemctl("start", self.cfg["prod_unit"],
                                             timeout=self.cfg["prod_start_timeout_s"])
            if rc == 0:
                deadline = self.io.monotonic() + self.cfg["prod_start_timeout_s"]
                while self.io.monotonic() < deadline:
                    if not self._active(self.cfg["prod_unit"]):
                        last = "unit caiu"
                        break
                    status, props = self.prod("GET", "/props", timeout=10.0)
                    if status != 200 or props.get("model_path") != self.cfg["prod_model_path"]:
                        last = "props %s %s" % (status, str(props.get("model_path"))[:60])
                        self.io.sleep(1.0)
                        continue
                    status_sl, slots = self.prod("GET", "/slots", timeout=10.0)
                    if status_sl != 200 or not isinstance(slots, list) or len(slots) != self.cfg["prod_np"]:
                        last = "slots %s" % status_sl
                        self.io.sleep(1.0)
                        continue
                    status_post, body = self.prod(
                        "POST", "/v1/chat/completions",
                        {"messages": [{"role": "user", "content": "ok"}], "max_tokens": 1,
                         "stream": False}, timeout=self.cfg["post_probe_timeout_s"])
                    if str(status_post).startswith("2"):
                        ms = round((self.io.monotonic() - t0) * 1000, 1)
                        self.steps["prod_first_attempt"] = 1 if attempts == 1 else 0
                        if attempts > 1:
                            self.steps["prod_first_error"] = str(last)[:120]
                        return ms, attempts
                    last = "POST %s %s" % (status_post, str(body)[:120])
                    self.io.sleep(1.0)
            else:
                last = "start rc=%s %s" % (rc, (err or out)[:120])
            if attempts >= 2:
                raise SwapError("prod_restore_failed", str(last))
            self.io.systemctl("reset-failed", self.cfg["prod_unit"])
            self.io.sleep(2.0)

    def start_prefill(self):
        t0 = self.io.monotonic()
        self.io.systemctl("reset-failed", self.cfg["prefill_unit"])
        rc, out, err = self.io.systemctl("start", self.cfg["prefill_unit"],
                                         timeout=self.cfg["prefill_start_timeout_s"])
        if rc != 0:
            raise SwapError("prefill_start_failed", "rc=%s %s" % (rc, (err or out)[:160]))
        deadline = self.io.monotonic() + self.cfg["prefill_start_timeout_s"]
        while self.io.monotonic() < deadline:
            status, _ = self.prefill("GET", "/health", timeout=5.0)
            if status == 200:
                break
            if not self._active(self.cfg["prefill_unit"]):
                raise SwapError("prefill_start_failed", "unit caiu no load")
            self.io.sleep(1.0)
        status, props = self.prefill("GET", "/props", timeout=10.0)
        if status != 200 or props.get("model_path") != self.cfg["prefill_model_path"]:
            raise SwapError("prefill_start_failed",
                            "props %s %s" % (status, str(props.get("model_path"))[:60]))
        status, slots = self.prefill("GET", "/slots", timeout=10.0)
        if status != 200 or not isinstance(slots, list) or len(slots) != 2:
            raise SwapError("prefill_start_failed", "slots %s" % status)
        return round((self.io.monotonic() - t0) * 1000, 1)

    def link_snapshot(self, filename):
        """Mesmo tmpfs entre 221/220: hardlink do snapshot salvo pela origem para o diretorio
        do preset do destino (o engine resolve `slot_save_path + filename`)."""
        src_dir = self.cfg["prefill_save_dir"]
        dst_dir = self.cfg["target_link_dir"]
        linked = []
        total = 0
        names = [filename]
        try:
            for name in os.listdir(src_dir):
                if name.startswith(filename + "."):
                    names.append(name)
        except OSError as exc:
            raise SwapError("link_failed", str(exc))
        for name in names:
            src = os.path.join(src_dir, name)
            dst = os.path.join(dst_dir, name)
            try:
                st = os.stat(src)
            except OSError as exc:
                raise SwapError("link_failed", "%s: %s" % (name, exc))
            hard = False
            try:
                if os.path.exists(dst):
                    os.unlink(dst)
                os.link(src, dst)
                hard = True
            except OSError as exc:
                if exc.errno != errno.EXDEV:
                    raise SwapError("link_failed", "%s: %s" % (name, exc))
                # /kvslots/handoff e /kvslots/router podem ser mounts distintos (EXDEV):
                # copia no tmpfs (1-3 GB => 1-3 s), nao muda o custo do handoff
                try:
                    shutil.copyfile(src, dst)
                except OSError as cpy:
                    raise SwapError("link_failed", "%s: %s" % (name, cpy))
            try:
                b = os.stat(dst)
            except OSError as exc:
                raise SwapError("link_failed", "%s: %s" % (name, exc))
            if b.st_size != st.st_size:
                raise SwapError("link_failed", "%s: tamanho %d != %d" % (name, b.st_size, st.st_size))
            if hard and (b.st_ino != st.st_ino or b.st_dev != st.st_dev):
                raise SwapError("link_failed", "%s: inode diferente" % name)
            linked.append(name)
            total += int(st.st_size)
        return {"linked": linked, "bytes": total}

    def cleanup_snapshot(self, filename):
        """Apaga o snapshot e sidecars nos DOIS diretorios e PROVA ausencia."""
        result = {"removed": [], "absent": True}
        if not filename:
            return result
        for directory in (self.cfg["prefill_save_dir"], self.cfg["target_link_dir"]):
            try:
                names = [n for n in os.listdir(directory)
                         if n == filename or n.startswith(filename + ".")]
            except OSError as exc:
                result["absent"] = False
                result["error"] = str(exc)
                continue
            for name in names:
                try:
                    os.unlink(os.path.join(directory, name))
                    result["removed"].append(os.path.join(directory, name))
                except OSError:
                    result["absent"] = False
        for directory in (self.cfg["prefill_save_dir"], self.cfg["target_link_dir"]):
            try:
                names = [n for n in os.listdir(directory)
                         if n == filename or n.startswith(filename + ".")]
            except OSError:
                result["absent"] = False
                names = []
            if names:
                result["absent"] = False
        return result

    # ---- reconciliacao ---------------------------------------------------
    def reconcile(self, why="startup"):
        with self.lock:
            return self._reconcile(why)

    def _reconcile(self, why):
        """Idempotente: garante 27B de pe e 35B de prefill fora (ledger/boot/crash)."""
        prod_up = self._active(self.cfg["prod_unit"])
        pre_up = self._active(self.cfg["prefill_unit"])
        open_row = self._ledger_open()
        if self.tier_guard and self._guard_pending():
            self.last_error = 'tier operations require pool publication/ACK before reconcile'
            self._alarm(self.last_error)
            self.state = 'open'
            return {'restored': False, 'error': 'tier_ack_pending'}
        if pre_up and self.tier_guard and not self.drain_prefill():
            self._alarm('prefill not drained; reconcile cannot stop engine')
            self.state = 'open'
            return {'restored': False, 'error': 'prefill_not_drained'}
        if pre_up:
            self.io.systemctl("stop", self.cfg["prefill_unit"], timeout=self.cfg["prefill_stop_timeout_s"])
            pre_up = self._active(self.cfg["prefill_unit"])
        detail = {"why": why, "prod_active": prod_up, "prefill_active": pre_up,
                  "ledger_open": open_row is not None}
        if open_row and not prod_up:
            try:
                restored_ms, attempts = self.start_prod()
                detail.update(restored=True, restored_ms=restored_ms, attempts=attempts)
            except SwapError as exc:
                detail.update(restored=False, error=exc.reason, detail=exc.detail)
                self._alarm("reconcile_restore_failed: %s" % exc.detail)
        elif pre_up:
            detail.update(restored=False, error="prefill_still_running")
        else:
            detail.setdefault("restored", False)
        self.ledger.append("reconciled", **detail)
        self.state = "idle"
        self.token = None
        self.filename = None
        return detail

    def _ledger_open(self):
        last_open = None
        for row in self.ledger.events:
            if row.get("event") == "open":
                last_open = row
            elif row.get("event") in ("closed", "open_failed", "reconciled"):
                last_open = None
        return last_open

    def _alarm(self, detail):
        try:
            os.makedirs(os.path.dirname(self.cfg["alarm"]), exist_ok=True)
            with open(self.cfg["alarm"], "a", encoding="utf-8") as f:
                f.write("%s %s\n" % (time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), detail))
                f.flush()
                os.fsync(f.fileno())
        except OSError:
            pass

    def _clear_alarm(self):
        try:
            os.unlink(self.cfg["alarm"])
        except OSError:
            pass

    # ---- API: open/close ----------------------------------------------
    def open(self, request_id=None, ttl_s=None):
        with self.lock:
            if self._guard_pending():
                return 409, {'error': 'tier_ack_pending'}
            if self.state == "open":
                return 409, {"error": "already_open", "token": self.token}
            self.steps = {}
            self.request_id = request_id or "-"
            ttl = float(ttl_s or self.cfg["open_ttl_s"])
            t0 = self.io.monotonic()
            opened_partial = False
            try:
                self._acquire_gpu()
                self._open_ticket()          # janela declarada ANTES de derrubar o 27B
                if not self._active(self.cfg["prod_unit"]):
                    raise SwapError("prod_down", "27B nao esta active")
                self.drain_prod()
                self.steps["prod_stop_ms"] = self.stop_unit(self.cfg["prod_unit"],
                                                            self.cfg["prod_stop_timeout_s"])
                opened_partial = True
                self.steps["prefill_load_ms"] = self.start_prefill()
                self.token = hashlib.sha256(("%s|%s|%s" % (os.getpid(), self.request_id,
                                                           self.io.now())).encode()).hexdigest()[:32]
                self.state = "open"
                self.opened_at = self.io.now()
                self.deadline = self.opened_at + ttl + self.cfg["ttl_grace_s"]
                self.steps["total_open_ms"] = round((self.io.monotonic() - t0) * 1000, 1)
                self.ledger.append("open", request_id=self.request_id, token=self.token,
                                   ttl_s=ttl, **self.steps)
                return 200, {"token": self.token, "ttl_s": ttl, "steps": self.steps,
                             "prefill": {"np": 2, "engine_id": _env("PREFILL_ENGINE_ID", "prefill35-3090")}}
            except SwapError as exc:
                self.last_error = "%s: %s" % (exc.reason, exc.detail)
                rollback = self._rollback_open(opened_partial)
                self.ledger.append("open_failed", request_id=self.request_id, reason=exc.reason,
                                   detail=exc.detail, rollback=rollback, **self.steps)
                self.state = "idle"
                self.token = None
                return 503, {"error": exc.reason, "detail": exc.detail, "rollback": rollback}

    def _rollback_open(self, partial):
        out = {}
        try:
            if self._active(self.cfg["prefill_unit"]):
                out["prefill_stop_ms"] = self.stop_unit(self.cfg["prefill_unit"],
                                                        self.cfg["prefill_stop_timeout_s"])
        except SwapError as exc:
            out["prefill_stop_error"] = exc.detail
        try:
            if partial and not self._active(self.cfg["prod_unit"]):
                out["prod_restore_ms"], out["prod_attempts"] = self.start_prod()
            out["prod_active"] = self._active(self.cfg["prod_unit"])
        except SwapError as exc:
            out["prod_restore_error"] = exc.detail
            self._alarm("open_rollback_restore_failed: %s" % exc.detail)
            self._start_recover()
        self._release_gpu()
        return out

    def heartbeat(self, token):
        with self.lock:
            if self.state != "open" or token != self.token:
                return 409, {"error": "no_such_open", "state": self.state}
            self.deadline = self.io.now() + (self.deadline - self.opened_at)
            return 200, {"ok": True, "deadline_in_s": round(self.deadline - self.io.now(), 1)}

    def link(self, token, filename):
        if self.tier_guard:
            return 409, {'error': 'tier_transport_is_shared_no_link'}
        with self.lock:
            if self.state != "open" or token != self.token:
                return 409, {"error": "no_such_open", "state": self.state}
            self.filename = filename          # mesmo se o link falhar, o close apaga o snapshot
            try:
                res = self.link_snapshot(filename)
            except SwapError as exc:
                self.ledger.append("link_failed", filename=filename, reason=exc.reason,
                                   detail=exc.detail)
                return 500, {"error": exc.reason, "detail": exc.detail}
            self.ledger.append("link", filename=filename, **res)
            return 200, res

    def close(self, token=None, reason="request"):
        with self.lock:
            if self._guard_pending():
                return 409, {'error': 'tier_ack_pending', 'ok': False}
            if self.state != "open":
                return 200, {"ok": True, "already": "idle"}
            if token and self.token and token != self.token:
                return 409, {"error": "token_mismatch"}
            t0 = self.io.monotonic()
            steps = dict(self.steps)
            filename = self.filename
            drained = self.drain_prefill()
            steps["prefill_drain_ok"] = drained
            if self.tier_guard and not drained:
                return 409, {'error': 'prefill_not_drained', 'ok': False}
            err = None
            try:
                steps["prefill_stop_ms"] = self.stop_unit(self.cfg["prefill_unit"],
                                                          self.cfg["prefill_stop_timeout_s"])
            except SwapError as exc:
                err = exc.detail
                steps["prefill_stop_error"] = exc.detail
            cleanup = ({'managed_by_pool': True, 'absent': False} if self.tier_guard
                       else self.cleanup_snapshot(filename))
            steps["cleanup_absent"] = cleanup.get("absent")
            restored_ms = None
            attempts = None
            try:
                if not self._active(self.cfg["prod_unit"]):
                    restored_ms, attempts = self.start_prod()
                steps["prod_restore_ms"] = restored_ms
                steps["prod_attempts"] = attempts
                for k in ("prod_first_attempt", "prod_first_error"):
                    if k in self.steps:
                        steps[k] = self.steps[k]
                self._clear_alarm()
            except SwapError as exc:
                err = err or exc.detail
                steps["prod_restore_error"] = exc.detail
                self._alarm("close_restore_failed: %s" % exc.detail)
                self._start_recover()
            steps["total_close_ms"] = round((self.io.monotonic() - t0) * 1000, 1)
            self._release_gpu()
            self.state = "idle"
            self.token = None
            self.filename = None
            self.ledger.append("closed", reason=reason, filename=filename,
                               restored=restored_ms is not None, error=err, **steps)
            body = {"ok": restored_ms is not None, "reason": reason, "filename": filename,
                    "cleanup": cleanup, "steps": steps, "error": err}
            clean = restored_ms is not None and err is None
            return (200 if clean else 500), body

    # ---- recuperacao em background --------------------------------------
    def _start_recover(self):
        if self._recover_thread and self._recover_thread.is_alive():
            return
        def run():
            while not self._stop.is_set():
                with self.lock:
                    if self._guard_pending():
                        self._alarm('tier_ack_pending: recovery may not stop the writer')
                        return
                    if self._active(self.cfg["prod_unit"]) and self._active(self.cfg["prefill_unit"]):
                        if self.tier_guard and not self.drain_prefill():
                            self._alarm('prefill not drained; recovery cannot stop engine')
                            return
                        self.io.systemctl("stop", self.cfg["prefill_unit"],
                                          timeout=self.cfg["prefill_stop_timeout_s"])
                    try:
                        if not self._active(self.cfg["prod_unit"]):
                            restored_ms, attempts = self.start_prod()
                            self.ledger.append("recovered", restored_ms=restored_ms, attempts=attempts)
                            self._clear_alarm()
                            return
                        return
                    except SwapError as exc:
                        self.ledger.append("recover_failed", reason=exc.reason, detail=exc.detail)
                        self._alarm("recover_failed: %s" % exc.detail)
                self._stop.wait(self.cfg["recover_interval_s"])
        self._recover_thread = threading.Thread(target=run, daemon=True, name="prefill35-recover")
        self._recover_thread.start()

    def watchdog(self):
        """TTL sem heartbeat (pool-proxy morto) => devolve o 27B."""
        while not self._stop.wait(5.0):
            try:
                if self.state == "open" and self.io.now() > self.deadline:
                    self.close(reason="ttl")
            except Exception:
                traceback.print_exc()

    def snapshot(self):
        return {
            "kv_tiers_v1": {'enforced': self.tier_guard, 'shared_namespace': self.tier_guard,
                            'ack_before_close': self.tier_guard},
            "tier_ack_pending": self._guard_pending(),
            "state": self.state,
            "open": self.state == "open",
            "token": self.token,
            "request_id": self.request_id,
            "age_s": round(self.io.now() - self.opened_at, 1) if self.state == "open" else None,
            "prod_active": self._active(self.cfg["prod_unit"]),
            "prefill_active": self._active(self.cfg["prefill_unit"]),
            "prod_model_path": self.cfg["prod_model_path"],
            "prefill_model_path": self.cfg["prefill_model_path"],
            "filename": self.filename,
            "gpu_tickets": self._gpu_tickets(),
            "alarm": os.path.exists(self.cfg["alarm"]),
            "last_error": self.last_error,
            "steps": self.steps,
        }

    def health(self):
        prod_up = self._active(self.cfg["prod_unit"])
        pre_up = self._active(self.cfg["prefill_unit"])
        status, props = self.prod("GET", "/props", timeout=3.0) if prod_up else (0, {})
        prod_ok = bool(prod_up and status == 200 and props.get("model_path") == self.cfg["prod_model_path"])
        return {
            "ok": prod_ok and not pre_up,
            "prod_active": prod_up,
            "prod_serving": prod_ok,
            "prefill_active": pre_up,
            "open": self.state == "open",
            "alarm": os.path.exists(self.cfg["alarm"]),
        }


# --------------------------------------------------------------------------- HTTP
class Handler(BaseHTTPRequestHandler):
    server_version = "prefill35-ctl/1"
    control: Control = None      # injetado

    def log_message(self, fmt, *args):
        sys.stderr.write("%s %s\n" % (time.strftime("%Y-%m-%dT%H:%M:%S"), fmt % args))

    # ---- util
    def _send(self, status, body):
        raw = json.dumps(body, separators=(",", ":")).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _body(self):
        try:
            n = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            n = 0
        raw = self.rfile.read(n) if n else b""
        if not raw:
            return {}
        try:
            return json.loads(raw)
        except ValueError:
            return {"__raw__": raw.decode("utf-8", "replace")}

    def _auth_ok(self):
        want = self.control.cfg["key"]
        got = self.headers.get("Authorization", "")
        got = got[7:] if got.startswith("Bearer ") else ""
        return bool(want) and hmac.compare_digest(got.encode(), want.encode())

    def _engine(self, method):
        path = self.path[len("/engine"):]                  # preserva query
        if not path.startswith("/"):
            return self._send(404, {"error": "bad_engine_path"})
        if self.control.state != "open":
            return self._send(409, {"error": "window_closed"})
        status, data = self.control.engine_request(method, path, self._body() if method != "GET" else None,
                                           timeout=float(self.headers.get("X-Timeout") or 600))
        return self._send(status or 502, data)

    # ---- rotas
    def do_GET(self):
        if not self._auth_ok():
            return self._send(401, {"error": "unauthorized"})
        if self.path == "/health":
            return self._send(200, self.control.health())
        if self.path == "/state":
            body = self.control.snapshot()
            body["ledger"] = self.control.ledger.last(10)
            return self._send(200, body)
        if self.path.startswith("/engine"):
            return self._engine("GET")
        return self._send(404, {"error": "not_found"})

    def do_POST(self):
        if not self._auth_ok():
            return self._send(401, {"error": "unauthorized"})
        if self.path.startswith("/engine"):
            return self._engine("POST")
        body = self._body()
        if self.path == "/open":
            status, res = self.control.open(body.get("request_id"), body.get("ttl_s"))
            return self._send(status, res)
        if self.path == "/heartbeat":
            status, res = self.control.heartbeat(body.get("token"))
            return self._send(status, res)
        if self.path == "/link":
            status, res = self.control.link(body.get("token"), body.get("filename") or "")
            return self._send(status, res)
        if self.path == "/close":
            status, res = self.control.close(body.get("token"), body.get("reason") or "request")
            return self._send(status, res)
        if self.path == "/reconcile":
            return self._send(200, self.control.reconcile(body.get("why") or "api"))
        return self._send(404, {"error": "not_found"})


def main():
    if not CFG["key"] or not CFG["prod_model_path"] or not CFG["prefill_model_path"]:
        sys.stderr.write("prefill35-ctl: CTL_KEY / PROD_MODEL_PATH / PREFILL_MODEL_PATH obrigatorios\n")
        return 2
    os.makedirs(os.path.dirname(CFG["ledger"]), exist_ok=True)
    ctl = Control()
    try:
        ctl.reconcile("startup")
    except Exception:
        traceback.print_exc()
    threading.Thread(target=ctl.watchdog, daemon=True, name="prefill35-ttl").start()
    Handler.control = ctl
    srv = ThreadingHTTPServer(("0.0.0.0", CFG["port"]), Handler)
    srv.daemon_threads = True
    sys.stderr.write("prefill35-ctl: escutando :%d\n" % CFG["port"])
    try:
        srv.serve_forever()
    finally:
        ctl._stop.set()
    return 0


if __name__ == "__main__":
    sys.exit(main())
