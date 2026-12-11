"""t2460 — lote pool-proxy (CPU): F-151, F-152 e F-163.

F-151: a reconciliacao de `virtual_slots` era um laco **sequencial** por placa, entao o
tempo dela era N x `reconcile_timeout_s` (t2446) e a soma comia o `boot_timeout_s` — a
ultima placa do parque nem completava a leitura e virava pendente sem ter sido tentada.
Agora as placas vao em paralelo (`asyncio.gather`, uma leitura de `/slots` por placa) e o
tempo e' ~1 x `reconcile_timeout_s`. `reconcile_parallel: false` volta ao laco antigo
(rollback de deploy).

F-152: `pool_virtual_slots_view_timeout_total{backend}` — a causa que o `/stats` ja'
mostrava (`slots_view_timeouts`) como contador Prometheus **persistido** (t2401), para o
guard ver a subida sem abrir o `/stats` e sem perder a serie num restart do pool.

F-163: `/stats.stt.hedge` ganha `discarded_cpu_s` (CPU acumulada que o hedge jogou fora,
i.e. a GPU venceu ou a perna da CPU falhou) e `hedges_1h` (janela deslizante de 1 h). Antes
o custo por hora do hedge so' saia de somar o `hedge_last.cpu_s` do journal.
"""
from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace as NS

import pytest

from bench.harness import make_rig
from pool_proxy.config.schema import VirtSlotsCfg
from pool_proxy.obs.metrics import Metrics
from pool_proxy.scheduler import GlobalScheduler
from pool_proxy.stt import SMALL
from test_stt import form, mock_gpu, post, service  # noqa: F401 (fixtures reexportadas)
from test_t2441_stt_wait import table, timed
from test_t2447_stt_hedge import later, table_until

NAMES = ["a", "b", "c"]


# ------------------------------------------------------------------ F-151: boot
def _settings(**virt):
    """Parque de 3 placas, G4b no escopo das tres, com prazos curtos (0,4 s / 0,9 s)."""
    v = {"enabled": True, "host_cap_bytes": 0, "restore_mbps": 950.0, "save_mbps": 1030.0,
         "profile": "amd_pair", "backends": list(NAMES), "products": ["35b"],
         "reconcile_timeout_s": 0.4, "boot_timeout_s": 0.9}
    v.update(virt)
    return {"units": {
        "enabled": True, "default_mode": "S-MIX",
        "units": {"u-" + n: {"arch": "hip", "vram_gib": 19.2} for n in NAMES},
        "products": {"35b": {"ctx_min": 262144, "prefer": ["u-a"]}},
        "modes": {"S-MIX": {"placements": [
            {"product": "35b", "backend": n, "units": ["u-" + n], "model": "pool",
             "ctx": 262144} for n in NAMES]}},
        "scheduler": {"enabled": True, "rx_thermal_gate": False,
                      "virtual_slots": v, "vault": {"max_bytes": 1024 ** 3}},
    }}


async def _rig(tmp_path, **virt):
    return await make_rig(tmp_path, [{"name": n, "np": 3, "fail": "slots_hang"} for n in NAMES],
                          settings=_settings(**virt))


def _medir_reconciliacao(monkeypatch):
    """Mede SO' a reconciliacao do boot (o `make_rig` + `App` tem custo proprio de ~0,7 s).

    Envolve `GlobalScheduler.reconcile_virtual_sessions` (o metodo que o boot e o laco de
    saude chamam) e guarda a duracao de cada chamada; a primeira e' a do boot.
    """
    duracoes: list[float] = []
    original = GlobalScheduler.reconcile_virtual_sessions

    async def wrapper(self, backend=""):
        t0 = time.monotonic()
        try:
            return await original(self, backend)
        finally:
            duracoes.append(time.monotonic() - t0)

    monkeypatch.setattr(GlobalScheduler, "reconcile_virtual_sessions", wrapper)
    return duracoes


async def test_boot_com_tres_placas_mudas_cabe_no_prazo_total(tmp_path, monkeypatch):
    """Paralelo: as 3 placas mudas pagam 1 x `reconcile_timeout_s` e nao N x (t2446 §2)."""
    duracoes = _medir_reconciliacao(monkeypatch)
    inicio = time.monotonic()
    rig = await _rig(tmp_path)
    parede = time.monotonic() - inicio
    try:
        sched = rig.app.scheduler
        assert rig.app._started is True
        assert sorted(sched.boards) == NAMES
        # cada placa teve a SUA leitura estourada: as tres foram tentadas no mesmo prazo
        assert sched.snapshot()["virtual_slots"]["slots_view_timeouts"] == {n: 1 for n in NAMES}
        assert {n: e.slots_hung for n, e in rig.engines.items()} == {n: 1 for n in NAMES}
        # "nao sei" nas tres: a pendencia do boot cobre o escopo e a saude retoma
        assert rig.app._virt_reconcile_pending == set(NAMES)
        # a conta da F-151: 3 x 0,4 s sequencial = 1,2 s; paralelo = 0,4 s (+ folga)
        assert duracoes, "a reconciliacao do boot nao passou pelo metodo medido"
        assert duracoes[0] < 0.75, f"reconciliacao levou {duracoes[0]:.2f}s (soma dos prazos)"
        assert parede < 5.0, f"boot levou {parede:.2f}s"
    finally:
        await rig.stop()


async def test_boot_sequencial_estoura_o_prazo_total(tmp_path, monkeypatch):
    """Rollback (`reconcile_parallel: false`): a soma dos prazos volta e corta a 3a placa."""
    duracoes = _medir_reconciliacao(monkeypatch)
    rig = await _rig(tmp_path, reconcile_parallel=False)
    try:
        sched = rig.app.scheduler
        assert rig.app._started is True
        # a soma dos prazos aparece na duracao da reconciliacao (paralelo: ~0,4 s)
        assert duracoes[0] > 0.7, f"reconciliacao sequencial levou so' {duracoes[0]:.2f}s"
        timeouts = sched.snapshot()["virtual_slots"]["slots_view_timeouts"]
        # com 0,4 s por placa e 0,9 s de teto, a terceira leitura nem chega a estourar o
        # proprio prazo: o prazo TOTAL encerra a reconciliacao (o defeito da t2446 §2)
        assert 0 < len(timeouts) < 3, timeouts
        assert rig.app._virt_reconcile_pending == set(NAMES)
    finally:
        await rig.stop()


async def test_paralelo_reconcilia_o_fantasma_de_cada_placa(tmp_path):
    """Com `/slots` bom nas tres, o gather corrige a tabela compartilhada de cada placa."""
    rig = await make_rig(tmp_path, [{"name": n, "np": 3} for n in NAMES],
                         settings=_settings(reconcile_timeout_s=5.0, boot_timeout_s=20.0))
    try:
        sched = rig.app.scheduler
        for n in NAMES:
            sched.virt.mark_resident(f"fantasma-{n}", n, 2, 4096)
            assert sched.virtual_residency(f"fantasma-{n}") == "vram"
        fixed = await sched.reconcile_virtual_sessions()
        assert fixed == 3
        for n in NAMES:
            assert sched.virtual_residency(f"fantasma-{n}") == "absent"
        assert sched.virt_reconcile_unread() == set()
        assert sched.snapshot()["virtual_slots"]["slots_view_timeouts"] == {}
    finally:
        await rig.stop()


class _Store:
    """`/slots` lento por placa (o `slot_view` real le a mesma loja de slot-operations)."""

    def __init__(self, delay):
        self.delay = delay
        self.calls: list[str] = []

    async def slot_view(self, backend, model=""):
        import asyncio
        self.calls.append(backend)
        await asyncio.sleep(self.delay)
        return [{"id": 0, "id_task": -1, "n_ctx": 4096, "is_processing": False,
                 "prompt_n": 0, "cache_n": 0, "kv_capacity": {"size": 10, "used": 0}}]


def _sched_stub(delay, *, parallel=True, fixed=False):
    """Scheduler minimo para exercitar so' o laco da reconciliacao (sem App)."""
    boards = {n: NS(backend=n, product="35b", model="pool", slots_total=2, slot_sessions={})
              for n in NAMES}
    feitos: list[str] = []

    def reconcilia(name, **_kw):
        feitos.append(name)
        return [f"fantasma-{name}"] if fixed else []

    stub = NS(
        unit_router=NS(ops=NS(store=_Store(delay))),
        boards=boards,
        metrics=None,
        virt=NS(enabled=True, applies=lambda b, p: True, reconcile=reconcilia,
                 note_origin=lambda *a, **k: None,
                 cfg=NS(reconcile_timeout_s=5.0, reconcile_parallel=parallel)),
        _virt_view_timeouts={}, _virt_reconcile_unread=set(),
        clock=lambda: 0.0,
        _adopt_board_owners=lambda board, occupied: [],
        _publish_board_metrics=lambda: None)
    stub.reconciliadas = feitos
    # o metodo real por placa (usa `slot_view`, a loja e o `virt` do stub); atribuido na
    # instancia porque o unbound nao liga `self`
    stub._reconcile_virtual_board = (
        lambda name, board: GlobalScheduler._reconcile_virtual_board(stub, name, board))
    stub.slot_view = lambda name, model="": GlobalScheduler.slot_view(stub, name, model)
    return stub


async def test_reconciliacao_em_paralelo_nao_soma_as_leituras():
    """Tres placas de 0,2 s: paralelo ~0,2 s, sequencial ~0,6 s (mesma tabela, 3 corrigidas)."""
    stub = _sched_stub(0.2, parallel=True, fixed=True)
    inicio = time.monotonic()
    fixed = await GlobalScheduler.reconcile_virtual_sessions(stub)
    paralelo = time.monotonic() - inicio
    assert fixed == 3
    assert sorted(stub.unit_router.ops.store.calls) == NAMES
    assert paralelo < 0.5, f"paralelo levou {paralelo:.2f}s"

    stub = _sched_stub(0.2, parallel=False, fixed=True)
    inicio = time.monotonic()
    fixed = await GlobalScheduler.reconcile_virtual_sessions(stub)
    sequencial = time.monotonic() - inicio
    assert fixed == 3
    assert stub.unit_router.ops.store.calls == NAMES      # ordem do laco antigo
    assert sequencial > paralelo + 0.3, (paralelo, sequencial)


async def test_reconciliacao_com_uma_placa_so_nao_depende_do_paralelismo():
    """`backend=` (epoch/saude) continua isolando a placa, com o gather ou sem ele."""
    stub = _sched_stub(0.05, parallel=True, fixed=True)
    assert await GlobalScheduler.reconcile_virtual_sessions(stub, "b") == 1
    assert stub.unit_router.ops.store.calls == ["b"]


async def test_paralelo_uma_placa_com_erro_nao_cancela_as_outras():
    """`gather(return_exceptions=True)`: a falha de uma placa nao aborta as outras leituras.

    O laco sequencial parava na primeira excecao (as placas seguintes nem eram tentadas).
    Aqui todas terminam, a falha e' logada e relancada depois — o `App` trata o boot como
    "sem reconciliacao" e o escopo inteiro fica pendente, nunca meio-conferido.
    """
    stub = _sched_stub(0.05, parallel=True, fixed=True)
    reconcilia = stub.virt.reconcile

    def com_falha(name, **kw):
        if name == "b":
            raise RuntimeError("tabela de sessoes ilegivel")
        return reconcilia(name, **kw)

    stub.virt.reconcile = com_falha
    with pytest.raises(RuntimeError):
        await GlobalScheduler.reconcile_virtual_sessions(stub)
    # as outras duas foram lidas e reconciliadas antes da relancao
    assert stub.unit_router.ops.store.calls == NAMES
    assert stub.reconciliadas == ["a", "c"]


def test_config_do_paralelismo():
    """Default LIGADO (t2460) e booleano de verdade na validacao."""
    assert VirtSlotsCfg().reconcile_parallel is True
    from pool_proxy.config import from_dict
    base = _settings(reconcile_parallel=False)

    def cfg(**virt):
        return from_dict({"backends": [{"name": n, "url": "http://127.0.0.1:1", "np": 1,
                                        "prefill_tps": 500, "decode_tps": 30}
                                       for n in NAMES],
                          "settings": _settings(**virt) if virt else base,
                          "models": ["pool"]})

    assert cfg().settings.units.scheduler.virtual_slots.reconcile_parallel is False
    assert cfg(reconcile_parallel=True).settings.units.scheduler.virtual_slots.reconcile_parallel
    with pytest.raises(ValueError):
        cfg(reconcile_parallel="true")


# ---------------------------------------------------------------- F-152: metrica
def test_contador_de_estouro_persiste_no_retrato():
    """`pool_virtual_slots_view_timeout_total` e' contador persistido (t2401)."""
    m = Metrics()
    m.virtual_view_timeout("amd")
    m.virtual_view_timeout("amd")
    m.virtual_view_timeout("3090")
    payload = m.counters_payload()
    assert payload["virtual_view_timeouts"] == {"3090": 1, "amd": 2}
    # restart do pool: o retrato anterior volta somado e o Prometheus nao recomeca do zero
    novo = Metrics()
    assert novo.restore_counters(payload) >= 2
    texto = novo.render([])
    assert 'pool_virtual_slots_view_timeout_total{backend="amd"} 2' in texto
    assert 'pool_virtual_slots_view_timeout_total{backend="3090"} 1' in texto


async def test_metrica_de_estouro_no_metrics_e_no_stats(tmp_path):
    """A causa do boot aparece no `/metrics` (por placa) e o `/stats` le a mesma conta."""
    rig = await _rig(tmp_path)
    try:
        texto = await rig.metrics()
        for n in NAMES:
            assert f'pool_virtual_slots_view_timeout_total{{backend="{n}"}} 1' in texto
        async with rig.http.get(rig.url + "/stats") as r:
            body = await r.json()
        assert body["scheduler"]["virtual_slots"]["slots_view_timeouts"] == {n: 1 for n in NAMES}
        # o contador do Metrics e' a fonte do `/stats` quando ele existe
        assert rig.app.metrics.virtual_view_timeouts == {n: 1 for n in NAMES}
        # e o retrato que vai para o CounterStore carrega o contador
        assert rig.app.metrics.counters_payload()["virtual_view_timeouts"] == {n: 1 for n in NAMES}
    finally:
        await rig.stop()


# ------------------------------------------------------------- F-163: `/stats.stt`
async def test_stats_acumula_cpu_descartada_quando_a_gpu_vence(service, monkeypatch):
    """GPU libera dentro do prazo: a perna da CPU foi descartada e o custo e' acumulado."""
    p, cpu, gpu = service
    with monkeypatch.context() as m:
        stt, a, _ = mock_gpu(p, gpu, m)
        p.app.scheduler = table_until(stt, 0.3)
        stt.profile.wait_s = 3.0
        # a perna da CPU leva ~0,2 s (sem o hold ela termina em <1 ms e `cpu_s` arredonda 0)
        cpu.hold = asyncio.Event()
        tarefa = await later(0.2, cpu.hold.set)
        try:
            assert (await post(p))[:2] == (200, 'whisper-turbo')
            bloco = stt.snapshot()['hedge']
            assert bloco['hedges_1h'] == 1
            assert bloco['discarded_cpu_s'] >= 0.15
            assert bloco['discarded_cpu_s'] < 1.0
            assert bloco['discarded_cpu_s'] == round(stt.discarded_cpu_s, 3)
            assert stt.counts['hedge', 'gpu'] == 1
        finally:
            tarefa.cancel()
            await stt.close()


async def test_cpu_que_entrega_a_resposta_nao_entra_no_descarte(service, monkeypatch):
    """Janela que nao fecha: a perna da CPU entregou a nota — nao ha' CPU descartada."""
    p, cpu, gpu = service
    with monkeypatch.context() as m:
        stt, a, _ = mock_gpu(p, gpu, m)
        p.app.scheduler = table(stt, blocked=True)
        stt.profile.wait_s = 0.3
        try:
            (status, backend, _), _elapsed = await timed(p)
            assert (status, backend) == (200, SMALL)
            bloco = stt.snapshot()['hedge']
            assert bloco['hedges_1h'] == 1
            assert bloco['discarded_cpu_s'] == 0.0
            assert stt.discarded_cpu_s == 0.0
        finally:
            await stt.close()


async def test_hedges_1h_e_janela_deslizante(service, monkeypatch):
    """Fora da hora o hedge nao conta; o corte e' pela hora corrente (sem deriva)."""
    p, cpu, gpu = service
    with monkeypatch.context() as m:
        stt, a, _ = mock_gpu(p, gpu, m)
        p.app.scheduler = table(stt, blocked=True)
        stt.profile.wait_s = 0.2
        try:
            assert (await post(p))[0] == 200
            agora = p.app.clock.now()
            stt.hedge_ends.appendleft(agora - stt.HEDGE_WINDOW_S - 5)   # 1 h e 5 s atras
            assert stt.snapshot()['hedge']['hedges_1h'] == 1              # o velho foi podado
            assert len(stt.hedge_ends) == 1
            # o `_prune` e' idempotente e nao mexe no que esta' dentro da janela
            assert stt.hedges_1h() == 1
        finally:
            await stt.close()


async def test_metricas_do_hedge_no_exporter(service, monkeypatch):
    """`pool_stt_discarded_cpu_seconds_total` e `pool_stt_hedges_1h` no `/metrics`."""
    p, cpu, gpu = service
    with monkeypatch.context() as m:
        stt, a, _ = mock_gpu(p, gpu, m)
        p.app.scheduler = table_until(stt, 0.2)
        stt.profile.wait_s = 2.0
        cpu.hold = asyncio.Event()
        tarefa = await later(0.15, cpu.hold.set)
        try:
            assert (await post(p))[:2] == (200, 'whisper-turbo')
            assert 'pool_stt_hedges_1h 1' in stt.metrics()
            linha = [ln for ln in stt.metrics().splitlines()
                     if ln.startswith('pool_stt_discarded_cpu_seconds_total ')]
            assert len(linha) == 1 and float(linha[0].split()[-1]) >= 0.1
        finally:
            tarefa.cancel()
            await stt.close()
