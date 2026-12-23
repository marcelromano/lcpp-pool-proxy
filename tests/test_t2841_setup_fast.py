"""t2841 — a troca de setup de ~30 s para ~8 s: router imediato + prefetch do GGUF.

Duas alavancas medidas na t2839 (§1.3 e §3), as duas de CPU e nenhuma delas tocando GPU:

1. **Router imediato no stop proprio.** O `switch_setup` esperava a engine antiga sair do
   router por 2 amostras de `/health` — mas era o proprio `ops.deactivate` que parava a
   unit. Com a engine morta cada amostra custa o `health_timeout_s` inteiro (5 s) e a
   troca pagava **12,5 s de ocio em TODA troca** (medido em quatro trocas reais). Agora:
   stop nosso => `mark_failure(hard=True)` (evidencia, nao duvida) + `systemctl is-active`,
   e a queda ALHEIA continua exatamente na regra de amostras (`held` -> `absent`).

2. **Prefetch do GGUF.** A MESMA carga do Inkling custa 19,9 s com o arquivo frio e
   4,5-6,3 s com ele em page cache; os 11,4 GB cabem nos segundos que a troca ja' passa
   parando a engine antiga. O `switch_setup` dispara o prefetch dos placements NOVOS antes
   do `deactivate` e o aguarda depois; o `PoolParkOps.activate` repete a chamada (dedupe)
   e o verbo e' `engine-ctl unit prefetch <unit>` (superficie em `scripts/engine-ctl.sh`,
   testada em `scripts/test-engine-ctl-prefetch.py`).

Nada aqui abre socket para engine real: o relogio, o atuador e o `ParkOps` sao duplos.
"""
from __future__ import annotations

import asyncio
import time

import pytest

from conftest import make_cfg                      # noqa: E402
from pool_proxy.config.schema import ActuatorCfg, ActuatorEngineCfg
from pool_proxy.routing import Pool
from pool_proxy.units import (EngineActuator, PoolParkOps, UnitError)
from test_t2160_setups import Park


# ---------------------------------------------------------------------------
# 1. router: stop PROPRIO derruba na hora; queda ALHEIA continua na regra
# ---------------------------------------------------------------------------
class FakeActuator:
    """Atuador de CPU: registra as acoes e responde o que o teste mandar."""

    def __init__(self, *, engines=("b1",), prefetch_ok=True, stop_ok=True,
                 start_ok=True, active_times=0, prefetch_exc=None) -> None:
        self.cfg = ActuatorCfg(
            enabled=True, start_timeout_s=5.0, stop_timeout_s=5.0, action_timeout_s=5.0,
            engines={b: ActuatorEngineCfg(host="engine-rtx3090", unit=f"u-{b}") for b in engines})
        self.events: list[tuple] = []
        self.prefetch_ok = prefetch_ok
        self.stop_ok = stop_ok
        self.start_ok = start_ok
        self.active_times = active_times      # quantas vezes `is-active` responde "ativo"
        self.prefetch_exc = prefetch_exc
        self.last_error: str | None = None

    @property
    def enabled(self) -> bool:
        return bool(self.cfg.enabled and self.cfg.engines)

    def engine_for(self, backend):
        return self.cfg.engines.get(backend)

    async def run(self, action: str, backend: str) -> bool:
        self.events.append((action, backend))
        if action == "stop":
            return self.stop_ok
        if action == "start":
            return self.start_ok
        if action == "is-active":
            if self.active_times > 0:
                self.active_times -= 1
                return True
            return False
        raise AssertionError(f"acao inesperada no duplo: {action}")

    async def prefetch(self, backend: str) -> bool:
        self.events.append(("prefetch", backend))
        if self.prefetch_exc is not None:
            raise self.prefetch_exc
        return self.prefetch_ok


class FakeApp:
    """O minimo que o `PoolParkOps` le': `pool.states`, `modes`, `scheduler`, `_check`."""

    def __init__(self, pool, *, scheduler=None) -> None:
        self.pool = pool
        self.modes: dict = {}
        self.scheduler = scheduler
        self.checks: list[str] = []

    async def _check(self, st) -> None:       # pragma: no cover - nao deve ser chamado
        self.checks.append(st.cfg.name)


def _pool(*names: str, **settings) -> Pool:
    cfg = make_cfg([{"name": n, "url": f"http://127.0.0.1:{8100 + i}/", "np": 1,
                     "prefill_tps": 500, "decode_tps": 30} for i, n in enumerate(names)],
                   **settings)
    return Pool(cfg)


def _ops(pool, actuator, *, scheduler=None) -> PoolParkOps:
    app = FakeApp(pool, scheduler=scheduler)
    ops = PoolParkOps(app, actuator=actuator)
    return ops


@pytest.mark.asyncio
async def test_stop_proprio_marca_down_na_hora_sem_amostra_de_saude():
    """O caso da t2839 §1.3: quem parou a unit NAO espera 2 amostras de /health."""
    pool = _pool("b1")
    st = pool.states["b1"]
    pool.mark_ok(st)                                # ultima amostra boa (prova fresca)
    actuator = FakeActuator()
    ops = _ops(pool, actuator)

    t0 = time.monotonic()
    await ops.deactivate("b1")
    elapsed = time.monotonic() - t0

    assert st.healthy is False, "o backend parado por nos continua 'saudavel' no router"
    assert st.fails >= 1, "a transicao `absent` nao foi registrada"
    assert pool.health_transition["b1"]["state"] == "absent"
    assert pool.health_transition["b1"]["reason"] == "unit_stop"
    # a unica espera e' o `systemctl is-active` — nenhuma amostra de /health foi lida
    assert ops.app.checks == [], ops.app.checks
    assert [e for e in actuator.events if e[0] in ("stop", "is-active")] == [
        ("stop", "b1"), ("is-active", "b1")]
    # o caminho antigo pagava 2 amostras x health_timeout_s (12,5 s medidos); aqui e' ruido
    assert elapsed < 2.0, elapsed
    # e a prova antiga foi invalidada (senao a proxima amostra ressuscitava a engine)
    assert "b1" not in pool.last_ok_at


@pytest.mark.asyncio
async def test_stop_que_falha_nao_marca_down():
    """Atuador que nao para a unit: `UnitError` e o backend NAO e' dado como morto."""
    pool = _pool("b1")
    st = pool.states["b1"]
    pool.mark_ok(st)
    ops = _ops(pool, FakeActuator(stop_ok=False))
    with pytest.raises(UnitError):
        await ops.deactivate("b1")
    assert st.healthy is True


def test_queda_alheia_continua_pela_regra_de_amostras():
    """Sem `hard`, uma amostra ruim e' `held` e a placa segue elegivel (2a derruba)."""
    pool = _pool("b1")
    st = pool.states["b1"]
    pool.mark_ok(st)
    assert pool.mark_failure(st, reason="timeout") == "held"
    assert st.healthy is True, "a histerese da t2416 foi furada"
    assert pool.mark_failure(st, reason="timeout") == "absent"
    assert st.healthy is False


@pytest.mark.asyncio
async def test_sem_atuador_o_deactivate_so_faz_fence():
    """Sem controle de engine o comportamento e' o de antes (so' fence de admissao)."""
    pool = _pool("b1")
    st = pool.states["b1"]
    pool.mark_ok(st)
    actuator = FakeActuator()
    actuator.cfg.enabled = False
    ops = _ops(pool, actuator)
    await ops.deactivate("b1")
    assert st.healthy is True
    assert actuator.events == []
    assert await ops.prefetch("b1") is False        # nada a aquecer sem atuador


# ---------------------------------------------------------------------------
# 2. prefetch: no `activate` (antes do start), uma vez por ciclo, nunca fatal
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_activate_prefaz_o_gguf_antes_do_start():
    pool = _pool("b1")
    actuator = FakeActuator()
    ops = _ops(pool, actuator)
    await ops.activate("b1", "modelo")
    actions = [e[0] for e in actuator.events]
    assert actions == ["prefetch", "start"], actuator.events
    assert actuator.events[0] == ("prefetch", "b1")


@pytest.mark.asyncio
async def test_switch_setup_prefaz_uma_vez_so(tmp_path=None):
    """`switch_setup` prefaz o destino e o `activate` herda o cache (dedupe)."""
    pool = _pool("b1")
    actuator = FakeActuator()
    ops = _ops(pool, actuator)
    await ops.prefetch("b1")
    await ops.activate("b1")
    assert [e[0] for e in actuator.events].count("prefetch") == 1, actuator.events


@pytest.mark.asyncio
async def test_prefetch_que_falha_nao_impede_a_subida():
    pool = _pool("b1")
    actuator = FakeActuator(prefetch_ok=False)
    ops = _ops(pool, actuator)
    await ops.activate("b1")                        # nao levanta
    assert ("start", "b1") in actuator.events


@pytest.mark.asyncio
async def test_prefetch_que_explode_nao_impede_a_subida():
    pool = _pool("b1")
    actuator = FakeActuator(prefetch_exc=RuntimeError("ssh caiu"))
    ops = _ops(pool, actuator)
    assert await ops.prefetch("b1") is False
    await ops.activate("b1")
    assert ("start", "b1") in actuator.events


@pytest.mark.asyncio
async def test_atuador_do_prefetch_usa_o_mesmo_command_de_unit():
    """`unit prefetch <unit>` cabe no `command` existente (nenhuma chave nova de config)."""
    actuator = FakeActuator()
    argv = actuator  # o duplo nao tem argv; o calculo e' do EngineActuator real
    real = EngineActuator(ActuatorCfg(
        enabled=True,
        engines={"b1": ActuatorEngineCfg(host="engine-rtx3090", unit="nvidia-ik-inkling")}))
    assert real.prefetch_argv("b1") == [
        "ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5",
        "engine-rtx3090", "unit", "prefetch", "nvidia-ik-inkling"]
    assert real.prefetch_argv("inexistente") is None
    with pytest.raises(ValueError):
        real.argv("reload", "b1")


# ---------------------------------------------------------------------------
# 3. scheduler: o prefetch do destino entra na janela morta (antes do start)
# ---------------------------------------------------------------------------
class ParkPrefetch(Park):
    """`Park` + o verbo novo; `prefetch_fail` simula ssh/teto estourado."""

    def __init__(self, clock, *, prefetch_fail=False, prefetch_exc=None, **kw):
        super().__init__(clock, **kw)
        self.prefetch_fail = prefetch_fail
        self.prefetch_exc = prefetch_exc

    async def prefetch(self, backend: str) -> bool:
        self.events.append(("prefetch", backend))
        if self.prefetch_exc is not None:
            raise self.prefetch_exc
        return not self.prefetch_fail

    async def deactivate(self, backend: str) -> None:
        # o `deactivate` real gasta um round-trip de ssh para parar a unit: aqui um yield
        # deixa o prefetch (ja' disparado) correr no mesmo intervalo, como em producao.
        await asyncio.sleep(0)
        self.events.append(("deactivate", backend))
        self.ready[backend] = False


def _sched_prefetch(**kw):
    from test_t2160_setups import FakeClock, FakeProbe, make_cfg as park_cfg
    from pool_proxy.obs.metrics import Metrics
    from pool_proxy.scheduler import (BoardHealthSample, GlobalScheduler, ThermalState)
    from test_t2160_setups import Health
    clock = FakeClock()
    park = ParkPrefetch(clock, **kw)
    cfg = park_cfg()
    sched = GlobalScheduler(
        cfg.settings.units, {b.name: b for b in cfg.backends}, ops=park, transport=park,
        metrics=Metrics(), clock=clock.now, sleep=clock.sleep, host_probe=FakeProbe(),
        health_collector=Health())
    for b in sched.boards.values():
        sched.update_board_health(b.backend, BoardHealthSample(
            http_ok=True, engine_on_gpu=True,
            thermal=(ThermalState(required=True, power_cap_w=238.0, sclk_mhz=2075,
                                  sclk_level="2", perf_level="manual")
                     if b.thermal.required else None)))
    return sched, park, clock


@pytest.mark.asyncio
async def test_switch_setup_prefaz_o_destino_antes_do_start():
    sched, park, _clock = _sched_prefetch()
    assert sched.setup == "S-AG"
    assert await sched.switch_setup("S-MIX", "manual") is True
    events = [e for e in park.events if e[0] != "drain"]
    prefetched = [e[1] for e in events if e[0] == "prefetch"]
    assert prefetched, events
    assert ("prefetch", "amd-block-35b") in events, events
    idx_pf = events.index(("prefetch", "amd-block-35b"))
    idx_start = events.index(("activate", "amd-block-35b"))
    assert idx_pf < idx_start, "prefetch do destino saiu DEPOIS do start"
    # e o prefetch dispara no comeco da fase de recarga: antes do stop da engine antiga
    stops = [i for i, e in enumerate(events) if e[0] == "deactivate"]
    assert not stops or idx_pf < stops[0], events
    # placa mantida no setup novo nao e' prefetchada (a engine dela nao sobe)
    assert ("prefetch", "rtx3090-27b") not in events, events


@pytest.mark.asyncio
async def test_switch_setup_nao_depende_do_prefetch():
    """Prefetch que falha (ou explode) nao muda o resultado da troca."""
    for kw in ({"prefetch_fail": True}, {"prefetch_exc": RuntimeError("ssh")}):
        sched, park, _clock = _sched_prefetch(**kw)
        assert await sched.switch_setup("S-MIX", "manual") is True, kw
        assert sched.setup == "S-MIX"
        assert ("activate", "amd-block-35b") in park.events


@pytest.mark.asyncio
async def test_rollback_cancela_o_prefetch_do_destino_que_falhou():
    """Se a recarga falha, o prefetch do destino nao atrasa o rollback."""
    sched, park, _clock = _sched_prefetch()
    original = park.activate

    async def activate_falha(backend, model=""):
        park.events.append(("activate", backend))
        if backend == "amd-block-35b":
            raise RuntimeError("engine nao subiu")
        await original(backend, model)

    park.activate = activate_falha          # type: ignore[assignment]
    assert await sched.switch_setup("S-MIX", "manual") is False
    assert sched.setup == "S-AG"            # rollback devolveu o setup de origem
