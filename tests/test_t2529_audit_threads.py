"""F-449/t2529 — a thread do auditor do TierStore sobe com o submit e MORRE com o teardown.

O custo de 2,3x dos arquivos do plugin dentro da suite cheia no CT vinha de threads
`kvtier-audit` sem teardown: cada `TierStore` com auditoria assincrona sobe uma thread
daemon que so' sai com `stop_audit()`; os testes criavam centenas de stores e nenhum parava a
thread, entao ela seguia varrendo a fila (`sweep_s` de 0,02-0,05 s nos testes) durante o
resto da suite. O conserto esta' nos testes (`make_store` registra o store e a fixture autouse
de `tests/threads_probe.py` chama `stop_audit()`), e este arquivo prova as duas metades:

* a thread SO' existe depois de um submit (nao ha' thread "de fabrica");
* `stop_audit()` a encerra (o mecanismo que o teardown usa) e `fechar_audits()` devolve 0
  threads vivas — e' o helper que a fixture chama;
* os tres arquivos do plugin registram o store no `make_store` (guarda de texto: um
  `make_store` novo sem `registrar(store)` volta a vazar sem ninguem ver).

POSIX/CT only: importa `kvtiers` (fcntl).
"""
from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest

pytest.importorskip("fcntl")
from pool_proxy.kvtiers import FILES, TierStore  # noqa: E402
from threads_probe import AUDIT_NAME, audits_vivas, fechar_audits, registrar  # noqa: E402

CAP = 1024 * 1024
ARQUIVOS_DO_PLUGIN = (
    "tests/test_t1780_tier_phases.py",
    "tests/test_t1782_stat_verify_demote_lock.py",
    "tests/test_t1784_handoff_tier_prefetch.py",
)


def make_store(root) -> TierStore:
    return TierStore(Path(root) / "hot", Path(root) / "cold", cap=CAP, margin=0,
                     cold_cap=8 * CAP, stat_verify=True, audit_retry_s=0.02)


def save(store: TierStore) -> int:
    gid, stage = store.reserve(16384, enforced=True)
    for name in FILES:
        (stage / name).write_bytes(b"x" * 1024)
    store.publish(gid, "session", terminal_verified=True)
    return gid


def _espera(condicao, prazo_s: float = 10.0) -> bool:
    limite = time.monotonic() + prazo_s
    while time.monotonic() < limite:
        if condicao():
            return True
        time.sleep(0.01)
    return condicao()


def _audits_do_teste() -> list[threading.Thread]:
    return [t for t in threading.enumerate() if t.name == AUDIT_NAME and t.is_alive()]


def test_thread_do_audit_sobe_no_submit_e_morre_no_stop_audit(tmp_path):
    store = make_store(tmp_path)
    try:
        assert not _audits_do_teste(), "nenhuma thread `kvtier-audit` antes do primeiro submit"
        gid = save(store)
        token, _path = store.pin("session")
        store.unpin(token, terminal_verified=True)
        assert _espera(lambda: bool(_audits_do_teste())), "o submit tem de subir a thread"
        assert store.wait_audit(10) is True
        # o MESMO mecanismo que o teardown dos testes usa
        assert store.stop_audit(5.0) is True
        assert _espera(lambda: not _audits_do_teste()), (
            "stop_audit() nao encerrou a thread `kvtier-audit`")
        assert gid  # o save continua valendo (o auditor nao mexe no ledger)
    finally:
        store.stop_audit(1.0)


def test_fechar_audits_fecha_o_store_esquecido_e_devolve_zero(tmp_path):
    """O helper do teardown: um store que o teste esqueceu de parar sai da contagem."""
    store = make_store(tmp_path)
    save(store)
    token, _path = store.pin("session")
    store.unpin(token, terminal_verified=True)
    assert _espera(lambda: bool(_audits_do_teste()))
    registrar(store)                     # como o `make_store` dos tres arquivos faz
    assert fechar_audits([store]) == 0   # 0 `kvtier-audit` vivas depois do teardown
    assert store.stop_audit(1.0) is True  # idempotente


def test_os_tres_arquivos_do_plugin_registram_o_store_no_make_store():
    """Guarda de texto: `make_store` novo sem `registrar(store)` volta a vazar em silencio."""
    raiz = Path(__file__).resolve().parent
    for rel in ARQUIVOS_DO_PLUGIN:
        fonte = (raiz.parent / rel).read_text(encoding="utf-8")
        assert "registrar(store)" in fonte, f"{rel}: make_store sem registrar(store)"
        assert "from threads_probe import registrar" in fonte, f"{rel}: sem o import"
