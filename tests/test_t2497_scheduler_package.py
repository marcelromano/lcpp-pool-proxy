"""t2497 — onda 2 do RESTRUCTURE (§4 S5-S10): o pacote `scheduler/` e a fachada.

O `scheduler.py` de 4 148 linhas virou um pacote com um dono por responsabilidade. O
movimento e' puro (nenhum comportamento muda), e este arquivo fixa o **criterio de saida**
da onda, para a forma nao se degradar em silencio:

1. tamanho: nenhum modulo de `scheduler/` acima de 900 linhas e `GlobalScheduler` abaixo de
   600 (o numero que o RESTRUCTURE §4 exige para sair da onda 2);
2. superficie publica: todo nome que os chamadores importavam da raiz continua importavel
   (`from pool_proxy.scheduler import ...`), e o arquivo unico nao volta;
3. camada: o pacote nao depende de servidor HTTP (`aiohttp`/`web`), entao fila e lease
   rodam num teste com relogio virtual e sem servidor — provado pelo `make_sched` da
   bancada, que usa `FakeClock`/`VirtualClock` e nenhuma porta.
"""
from __future__ import annotations

import ast
import inspect
from pathlib import Path

import pytest

from pool_proxy.scheduler import GlobalScheduler

HERE = Path(__file__).resolve().parent
PKG = HERE.parent
SCHED = PKG / "pool_proxy" / "scheduler"

#: nomes que o arquivo unico expunha e que algum chamador (runtime, tests/, bench/) importa.
SUPERFICIE = (
    "AdmissionLease", "BackpressureReject", "BoardHealthCollector", "BoardHealthSample",
    "BoardState", "BoardStatus", "CompatibilityVerdict", "CompositeHealthCollector",
    "EngineGpuLogVramCollector", "GPU_WINDOW_SWITCH_REASONS", "GlobalScheduler",
    "HttpHealthCollector", "MigrationOutcome", "MigrationPlan", "MigrationRejected",
    "MigrationResult", "MigrationTrigger", "ParkStateTransport", "Priority", "ProductContract",
    "QueueTimeoutError", "QueuedRequest", "RxSysfsThermalCollector", "SessionRecord",
    "SessionVault", "StateTransport", "ThermalState", "WindowUnavailable",
    "check_v4_compatibility", "EndpointFacts", "HostProbe", "HostSample", "ParkOps",
    "UnitRouter", "SystemClock", "Config", "PlacementCfg", "ProductContractCfg",
    "SchedulerCfg", "UnitsCfg", "ABSENT", "HOST", "VRAM", "VirtualSlotPolicy",
    "VirtualSlotRefused", "slot_tokens", "state_contract", "log",
)


def _linhas(path: Path) -> int:
    return len(path.read_text(encoding="utf-8").splitlines())


def test_nenhum_modulo_do_scheduler_acima_de_900_linhas():
    grandes = {p.name: _linhas(p) for p in sorted(SCHED.glob("*.py")) if _linhas(p) > 900}
    assert not grandes, f"modulo de scheduler/ acima do teto da onda 2: {grandes}"


def test_global_scheduler_e_uma_fachada_abaixo_de_600_linhas():
    fonte = inspect.getsource(GlobalScheduler)
    assert len(fonte.splitlines()) < 600, (
        f"GlobalScheduler tem {len(fonte.splitlines())} linhas; a onda 2 exige < 600 "
        "(o dono do metodo e' o mixin do modulo, nao a fachada)"
    )
    # a fachada herda os mixins (um dono por responsabilidade) e nao reimplementa nada
    bases = {b.__name__ for b in GlobalScheduler.__mro__}
    assert {"BoardsMixin", "MigrationMixin", "VaultMixin", "QueueMixin",
            "SetupMixin"} <= bases


def test_superficie_publica_do_arquivo_unico_continua_importavel():
    import pool_proxy.scheduler as pacote

    faltando = [nome for nome in SUPERFICIE if not hasattr(pacote, nome)]
    assert not faltando, f"nomes que sumiram da superficie: {faltando}"
    # o monolito nao volta: o dono e' o pacote (mesmo padrao do S4 para os shims)
    assert not (PKG / "pool_proxy" / "scheduler.py").exists()


def test_o_pacote_nao_depende_de_servidor_http():
    offenders: list[str] = []
    for path in sorted(SCHED.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            modulos = []
            if isinstance(node, ast.Import):
                modulos = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                modulos = [node.module]
            for modulo in modulos:
                if modulo.split(".")[0] in ("aiohttp", "web"):
                    offenders.append(f"{path.name}:{node.lineno}: importa {modulo}")
    assert not offenders, (
        "fila/lease/migracao tem de ser testaveis sem servidor (RESTRUCTURE §2):\n"
        + "\n".join(offenders)
    )


async def test_decisao_de_fila_e_lease_roda_no_relogio_virtual_sem_servidor():
    """A decisao de admissao (S7) e' exercitada sem HTTP e sem espera de parede.

    `make_sched` e' a bancada da t2172/R0: `FakeClock` (VirtualClock que anda sozinho),
    `FakeParkAndTransport` em memoria e nenhum socket. Se o split tivesse arrastado o
    servidor para dentro do scheduler, este teste nao subiria.
    """
    from test_r0_scheduler import make_sched

    sched, _park, clock, _metrics, _probe = make_sched("S-AG")
    antes = clock.now()
    lease = await sched.submit("sid-fila", "27b", 1024, 32)
    try:
        assert lease.board == "rtx3090-27b" and lease.slot >= 0
        assert clock.now() >= antes                    # tempo logico, nao parede
        await sched.complete_turn(lease, 1056)
    finally:
        lease.release()
    assert lease._released and "sid-fila" in sched.vault.records


def test_snapshot_do_scheduler_publica_as_mesmas_chaves():
    """`/stats` do scheduler nao muda com o split (chaves, nao valores)."""
    from test_r0_scheduler import make_sched

    sched, *_ = make_sched("S-AG")
    chaves = set(sched.snapshot())
    assert {"enabled", "setup", "switching", "switch_modes", "last_switch", "on_demand",
            "gpu_windows", "queue_depth", "sessions_tracked", "duplicate_requests_blocked",
            "backpressure_waits", "backpressure_rejects", "vault", "virtual_slots",
            "migrations", "boards"} <= chaves
    assert set(sched.snapshot()["vault"]) == {"bytes", "max_bytes", "ttl_s", "sweep_s",
                                              "sessions", "snapshots", "evictions",
                                              # t2503/F-298: indice duravel, tier frio,
                                              # orcamento do tmpfs e historico duravel
                                              # (tudo aditivo; flags OFF por padrao).
                                              "evictions_history", "deferred", "index",
                                              "cold", "budget", "index_restored",
                                              # t2509 #7: folga unica do tmpfs + a chave
                                              # que a decidiu (`source`); #1: saves do
                                              # snapshot por resultado/motivo.
                                              "floor", "saves",
                                              # F-422/t2522: estado do guard de dono unico
                                              # do diretorio (`ativo`/`inativo` + motivo).
                                              "guard",
                                              # t2591: decisao que a politica de retencao
                                              # por valor esperado TOMARIA (modo shadow;
                                              # `enabled: false` com a flag desligada).
                                              "value_shadow",
                                              # t2724 #2: politica por valor (score por
                                              # prefill-s/byte). `enabled: false` com a flag
                                              # desligada, forma estavel.
                                              "value",
                                              # t2653/F-523: contadores/ultimo pedido do
                                              # descarte do cofre (`/pool/vault/purge`).
                                              "purge"}


@pytest.mark.parametrize("modulo", ["boards", "collectors", "vault", "vaulttier",
                                    "vaultpurge", "queue", "migration", "setup",
                                    "__init__"])
def test_cada_modulo_do_pacote_importa_sozinho(modulo: str):
    """Import isolado do submodulo: sem ciclo, o movimento pode ser bisectado por modulo."""
    import importlib

    importlib.import_module(f"pool_proxy.scheduler.{modulo}")
