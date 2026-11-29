"""Cenário 4 — restart de engine (TESTES §4.5 `restart`; t1856 §epoch).

Uma engine (3090). O que se prova, pelo caminho real do `App`:

* engine fora do ar (health falhando) => backend sai do roteamento e o pedido leva 503;
* engine volta **com epoch nova** => o health loop devolve o backend, o fence de KV
  sujo cai por prova de reinício e o pedido volta a ser atendido;
* o snapshot anterior em disco é **preservado** (é o que serve de restore depois da
  perda do KV residente).
"""
import asyncio

from bench import PROFILE_3090_27B, make_rig
from pool_proxy.router import RequestInfo

U = [{"role": "user", "content": "restart " + "x" * 160}]


async def wait_for(predicate, timeout: float = 3.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        assert asyncio.get_running_loop().time() < deadline, "condição não chegou"
        await asyncio.sleep(0.01)


async def test_engine_restart_releases_fence_and_preserves_snapshot(tmp_path):
    rig = await make_rig(tmp_path, [{"name": "3090", "np": 1, "profile": PROFILE_3090_27B}],
                         settings={"health_interval_s": 0.02, "queue_timeout_s": 0.1,
                                   "dirty_wait_s": 0.1, "dirty_poll_s": 0.005})
    try:
        engine = rig.engines["3090"]
        st = rig.app.pool.states["3090"]
        snapshot = engine.directory / "sess-abc.bin"
        snapshot.write_bytes(b"kv-anterior")
        assert (await rig.chat(U))[0] == 200

        # engine cai: health loop tira o backend do roteamento -> 503
        engine.fail = "health"
        await wait_for(lambda: not st.healthy)
        assert (await rig.chat(U))[0] == 503

        # engine volta com epoch nova e um slot sujo da epoch antiga pendente
        epoch = engine.restart()
        engine.fail = ""
        info = RequestInfo.from_body({"model": "pool", "messages": U}, rig.app.cfg.settings)
        st.slot_dirty[0] = info
        st.dirty_epoch[0] = "epoch-antiga"
        st.dirty_fenced = True
        await wait_for(lambda: st.healthy and not st.dirty_fenced)

        status, headers, _ = await rig.chat(U)
        assert status == 200 and headers["X-Pool-Backend"] == "3090"
        assert engine.restarts == 1 and st.engine_epoch == epoch
        assert not st.slot_dirty
        assert rig.app.metrics.dirty_fences[("3090", "engine_epoch_changed")] >= 1
        assert snapshot.read_bytes() == b"kv-anterior"     # snapshot preservado
        assert engine.chats[-1]["cache_n"] >= 0
    finally:
        await rig.stop()
