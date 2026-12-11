"""Gera os fixtures do **contrato ponte -> pool** a partir do `/health` das duas pontes (t2413).

Por que existe (sugestao 5 da t2410): os testes do pool falavam com payloads escritos a mao
(`test_t2151_http_health.bridge_payload`, `test_t2156_multi_bridge.rx_payload`), entao um
campo novo/renomeado na ponte so' aparecia em producao. Aqui o JSON do fixture e' gerado pelo
**codigo de producao** das pontes:

* importa `containers/{amd,nvidia}/health-bridge/health_bridge.py` (os dois se chamam
  `health_bridge`, entao entram por caminho, com nomes distintos);
* injeta hardware FALSO (sysfs da RX, `/proc`, `systemd`, `nvidia-smi`, journal) — o mesmo
  caminho que os testes das pontes usam, nada de GPU/CT/rede;
* sobe o snapshot no **mesmo** handler HTTP da ponte (`make_handler`) numa porta efemera;
* faz `GET /health` e grava o corpo da resposta. Ou seja: o fixture e' literalmente o que a
  ponte devolve, nao um payload idealizado.

Uso (de `containers/pool-proxy`, com o `.venv` do repo):

    ../../.venv/Scripts/python.exe tests/fixtures/bridge-health/gen_fixtures.py

Escreve/atualiza `rx-amd.json`, `rtx3090-nvidia.json` e `MANIFEST.json` nesta pasta.
O teste `tests/test_t2413_bridge_contract.py` consome os JSONs e **reprova** se eles
estiverem fora do formato (inclusive se `MANIFEST.json` nao bater com o sha256 do arquivo).
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
import threading
import time
import urllib.request
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]                     # .../llama-coordinator
AMDB = REPO / "containers/amd/health-bridge"
NVB = REPO / "containers/nvidia/health-bridge"

#: Relogio fixo do snapshot: fixture deterministico (diffavel) e `ts` legivel pelo teste
#: (que injeta o relogio do coletor em `ts + 1 s` para o `max_age_s` do pool valer).
NOW = 1_700_000_500.0
STARTED = 1_700_000_000.0
UUID_RX = "GPU-2d4056c3af2f7817"
UUID_3090 = "GPU-63063a5a-39b7-6276-8837-53730aefc19d"

#: Nome de host injetado no `/health` de cada fixture (t2527): fixo e **de laboratorio**.
#: O bridge publica `os.uname().nodename`; sem pino o fixture carrega o host de quem gerou.
HOST_AMD = "bridge-amd"
HOST_NVIDIA = "bridge-nvidia"


@contextmanager
def uname_fixo(nodename: str):
    """Pina `os.uname().nodename` enquanto o snapshot e' montado (t2527).

    O `/health` de cada ponte publica `os.uname().nodename` (`health_bridge.py`); sem o pino o
    fixture carrega o hostname de QUEM gerou — vazio no Windows (nao ha `uname`) e o nome do
    CT no Linux — e o caso `test_fixture_e_o_que_a_ponte_publica_hoje` reprovava em todo
    POSIX. O hostname aqui e' o mesmo tipo de injecao que o sysfs/proc/journal: um valor
    FIXO, de laboratorio, que nao nomeia nenhum host do parque (nome de host real e' o que o
    gate do export publico nao pode encontrar no espelho).
    """
    from collections import namedtuple

    uname = namedtuple("uname_result", "sysname nodename release version machine")
    fake = uname("Linux", nodename, "6.8.12-fixo", "#1 SMP falso", "x86_64")
    with mock.patch.object(os, "uname", create=True, new=lambda: fake):
        yield

#: Linha real de `nvidia-smi --query-gpu=...` do rtx3090-host (2026-11-22, engine ociosa), ordem de
#: `nvidia_health_bridge.GPU_FIELDS`.
NV_GPU_ROW = (
    "0, NVIDIA GeForce RTX 3090, GPU-63063a5a-39b7-6276-8837-53730aefc19d, "
    "00000000:04:00.0, 580.178.04, 52, 26.36, 270.00, 400.00, 270.00, 24576, 19867, 0, "
    "210, 2115, 1, 4, 8, 16"
)


def load_bridge(path: Path, name: str):
    """Importa `health_bridge.py` por caminho (as duas pontes tem o mesmo nome de modulo)."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module


def make_reader(hb):
    """Leitura de journal boa e **truncada no orcamento** — o estado medido na t2410.

    40 MB de journal de carga viraram `196 608 B / 974 linhas em 0,062 s` (cap por bytes);
    truncar nao e' falha, e o trecho util (inicio da carga) e' o que foi lido. Reproduzir
    esse numero no fixture e' o que prova que `journal_bytes_last` chega ao pool.
    """
    def reader(unit: str, since_epoch: float, **kwargs):
        return hb.JournalReading(
            ok=True, text="", lines=974, bytes=196608, truncated=True, reason="budget",
            duration_s=0.062, since=since_epoch,
            until=kwargs.get("until_epoch"), cmd=["journalctl"],
        )
    return reader


def make_proc(root: Path, rows: list[dict]) -> Path:
    """`/proc` falso com um dir por engine (`cmdline`, `cgroup`, `stat`, `fdinfo`)."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "stat").write_text("cpu 0 0 0\nbtime 1700000000\n", encoding="ascii")
    for row in rows:
        pid = int(row["pid"])
        proc = root / str(pid)
        (proc / "fdinfo").mkdir(parents=True)
        (proc / "cmdline").write_bytes(
            f"/opt/{row['unit']}/llama-server\0-m\0/models/x.gguf\0--port\0{int(row['port'])}\0"
            .encode())
        (proc / "cgroup").write_text(f"0::/system.slice/{row['unit']}.service\n", encoding="ascii")
        tail = ["S"] + ["0"] * 18 + [str(int(row.get("start_ticks", 1000)))]
        (proc / "stat").write_text(f"{pid} (llama-server) " + " ".join(tail) + "\n",
                                   encoding="ascii")
        for name, text in (row.get("fdinfo") or {}).items():
            (proc / "fdinfo" / name).write_text(text, encoding="ascii")
    return root


def make_pci_rx(root: Path) -> Path:
    """sysfs minimo da RX 7900 XT (mesmos arquivos que `gpu_snapshot` le)."""
    dev = root / "rx-pci"
    hwmon = dev / "hwmon" / "hwmon7"
    hwmon.mkdir(parents=True)
    (dev / "device").write_text("0x744c\n", encoding="ascii")
    (dev / "unique_id").write_text(UUID_RX.removeprefix("GPU-") + "\n", encoding="ascii")
    (dev / "power_dpm_force_performance_level").write_text("manual\n", encoding="ascii")
    (dev / "pp_dpm_sclk").write_text("0: 500Mhz \n1: 2075Mhz *\n", encoding="ascii")
    (dev / "mem_info_vram_used").write_text("20290912256\n", encoding="ascii")
    (dev / "mem_info_vram_total").write_text("21458059264\n", encoding="ascii")
    (hwmon / "power1_cap").write_text("238000000\n", encoding="ascii")
    (hwmon / "power1_average").write_text("223000000\n", encoding="ascii")
    for idx, (label, millic) in enumerate(
            {"edge": 85000, "junction": 106000, "mem": 98000}.items(), start=1):
        (hwmon / f"temp{idx}_input").write_text(str(millic) + "\n", encoding="ascii")
        (hwmon / f"temp{idx}_label").write_text(label + "\n", encoding="ascii")
    return dev


def rx_fdinfo(total_vram: str = "19594672 KiB") -> str:
    return (
        "pos:\t0\nflags:\t02100002\ndrm-driver:\tamdgpu\ndrm-client-id:\t394\n"
        f"drm-pdev:\t0000:85:00.0\ndrm-total-gtt:\t8280 KiB\ndrm-total-vram:\t{total_vram}\n"
    )


def prime(hb, hub) -> None:
    """`JournalHub.prime()` com relogio FIXO (fixture deterministico).

    A producao usa `prime()` (que carimba `time.time()` em `journal_last_ok_at`); aqui a
    unica diferenca e' o carimbo, para o JSON gerado nao mudar a cada execucao.
    """
    for spec in hub.cfg.engines:
        probe = hub.probes[spec.unit]
        pid = hb.find_engine_pid(spec.port, spec.unit, proc_root=hub.cfg.proc_root)
        started = hb.proc_start_epoch(pid, hub.cfg.proc_root) if pid else None
        probe.read_now(pid=pid, started=started, now=NOW)


def get_health(builder) -> dict:
    """Serve o snapshot pelo handler real da ponte e devolve o corpo do `GET /health`."""
    hb = builder.hb
    httpd = hb.ThreadingHTTPServer(
        ("127.0.0.1", 0), hb.make_handler(hb.SnapshotCache(0, builder=builder.build)))
    httpd.daemon_threads = True
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{httpd.server_address[1]}/health"
        with urllib.request.urlopen(url, timeout=10) as resp:  # noqa: S310 - loopback
            assert resp.status == 200, resp.status
            body = json.loads(resp.read())
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)
    body.pop("served_at", None)          # muda a cada request: nao faz parte do contrato
    return body


class _Builder:
    def __init__(self, hb, build) -> None:
        self.hb = hb
        self.build = build


def build_amd(tmp: Path) -> dict:
    hb = load_bridge(AMDB / "health_bridge.py", "health_bridge_amd")
    proc = make_proc(tmp / "proc", [
        {"pid": 6595, "port": 8002, "unit": "u-rx-27b", "fdinfo": {"8": rx_fdinfo()}},
    ])
    cfg = hb.BridgeConfig(
        pci_root=str(make_pci_rx(tmp / "sys")),
        pci_pdev="0000:85:00.0",
        expected_uuid=UUID_RX,
        proc_root=str(proc),
        min_vram_gib=0.5,
        cache_ms=0,
        # t2527: a placa VIZINHA (t2474, bloco `mi50`) so' entra no `/health` quando o sysfs
        # dela existe — e no control-host (control-plane) o `/sys` do host e' visivel, entao o fixture
        # ganhava um bloco `mi50` que o JSON versionado nao tem e o teste reprovava. Mesma
        # regra do resto do gerador: hardware e' INJETADO, nunca lido da maquina.
        mi50_enabled=False,
    )
    hub = hb.JournalHub(cfg, reader=make_reader(hb))
    prime(hb, hub)                       # prova sincrona, como no arranque real

    active = {"state": "active", "sub_state": "running", "main_pid": 6595,
              "n_restarts": 0, "error": None}
    inactive = {"state": "inactive", "sub_state": "dead", "main_pid": 0,
                "n_restarts": 0, "error": None}
    healthy = {"ok": True, "status_code": 200, "status": "ok", "error": None}
    down = {"ok": False, "status_code": None, "status": None,
            "error": "ConnectionRefusedError"}

    def build() -> dict:
        return hb.build_snapshot(
            cfg,
            unit_state_fn=lambda unit: active if unit == "u-rx-27b" else inactive,
            health_fn=lambda port: healthy if port == 8002 else down,
            journal_hub=hub,
            now=NOW,
        )

    with uname_fixo(HOST_AMD):
        return get_health(_Builder(hb, build))


def build_nvidia(tmp: Path) -> dict:
    hb = load_bridge(NVB / "health_bridge.py", "health_bridge_nvidia")
    proc = make_proc(tmp / "proc", [
        {"pid": 64094, "port": 8001, "unit": "nvidia-ik"},
    ])
    cfg = hb.BridgeConfig(
        expected_uuid=UUID_3090,
        proc_root=str(proc),
        min_vram_gib=0.5,
        cache_ms=0,
    )
    hub = hb.JournalHub(cfg, reader=make_reader(hb))
    prime(hb, hub)                       # prova sincrona, como no arranque real

    active = {"state": "active", "sub_state": "running", "main_pid": 64094,
              "n_restarts": 0, "error": None}
    inactive = {"state": "inactive", "sub_state": "dead", "main_pid": 0,
                "n_restarts": 0, "error": None}
    healthy = {"ok": True, "status_code": 200, "status": "ok", "error": None}
    down = {"ok": False, "status_code": None, "status": None,
            "error": "ConnectionRefusedError"}

    def gpu_fn() -> dict:
        # `nvidia-smi --query-gpu` real do rtx3090-host (linha de 2026-11-22), sem chamar o binario.
        class _Cmd:
            returncode = 0
            stderr = ""

            def __init__(self, stdout: str) -> None:
                self.stdout = stdout

        def runner(cmd, timeout=3.0):
            return _Cmd(NV_GPU_ROW + "\n")

        return hb.gpu_snapshot(expected_uuid=UUID_3090, gpu_index="0", runner=runner)

    def build() -> dict:
        return hb.build_snapshot(
            cfg,
            unit_state_fn=lambda unit: active if unit == "nvidia-ik" else inactive,
            health_fn=lambda port: healthy if port == 8001 else down,
            journal_hub=hub,
            gpu_fn=gpu_fn,
            vram_fn=lambda: ({64094: 19858}, None),
            now=NOW,
        )

    with uname_fixo(HOST_NVIDIA):
        return get_health(_Builder(hb, build))


def dump(name: str, payload: dict) -> str:
    path = HERE / name
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main() -> int:
    import tempfile

    with tempfile.TemporaryDirectory(prefix="t2413-fixtures-") as tmp:
        tmp_path = Path(tmp)
        amd = build_amd(tmp_path / "amd")
        nvidia = build_nvidia(tmp_path / "nvidia")
    manifest = {
        "gerado_por": "tests/fixtures/bridge-health/gen_fixtures.py",
        "origem": "GET /health do handler real de cada ponte, hardware falso (sysfs/proc/"
                  "systemd/nvidia-smi/journal injetados)",
        "ts": NOW,
        "arquivos": {},
    }
    for name, payload in (("rx-amd.json", amd), ("rtx3090-nvidia.json", nvidia)):
        digest = dump(name, payload)
        manifest["arquivos"][name] = {
            "sha256": digest,
            "source": payload.get("source"),
            "schema": payload.get("schema"),
            "engines": sorted(payload.get("engines") or {}),
            "backends": sorted(payload.get("backends") or {}),
        }
    (HERE / "MANIFEST.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
