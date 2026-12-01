"""Cenário 3 — fence de KV sujo e save (TESTES §4.5 `fence`; t1856).

Um backend direto (3090) com slot sujo marcado numa epoch antiga. O que se prova,
pelo caminho HTTP real do `App`:

* **com prova de reinício** (epoch da engine diferente da epoch do dirty): o fence cai
  (`_release_lost_dirty`), o pedido é atendido e a métrica
  `pool_dirty_fence_release_total{reason=engine_epoch_changed}` conta 1;
* **com a mesma epoch** (engine viva): o fence NÃO cai, o pedido espera
  `dirty_wait_s` (relógio virtual) e leva 503 — a decisão t1628 continua valendo;
* **kill switch** `dirty_wait_s: 0`: 503 imediato, sem espera.
"""
from bench import PROFILE_3090_27B, make_rig
from pool_proxy.routing import RequestInfo

U = [{"role": "user", "content": "turno sujo " + "x" * 160}]


def fence_a_slot(rig, epoch: str):
    st = rig.app.pool.states["3090"]
    info = RequestInfo.from_body({"model": "pool", "messages": U}, rig.app.cfg.settings)
    st.engine_epoch = epoch
    st.slot_dirty[0] = info
    st.dirty_epoch[0] = epoch
    st.slot_tokens[0] = info.est_prompt_tokens
    st.dirty_fenced = True
    st.operation_blocked = True
    return st, info


async def test_fence_released_when_engine_epoch_changed(tmp_path):
    rig = await make_rig(tmp_path, [{"name": "3090", "np": 1, "profile": PROFILE_3090_27B}],
                         settings={"dirty_wait_s": 5.0})
    try:
        st, info = fence_a_slot(rig, "epoch-perdida")
        rig.engines["3090"].restart("epoch-nova")      # engine reiniciou: KV residente morreu
        started = rig.clock.now()
        status, headers, _ = await rig.chat(U)
        assert status == 200
        assert headers["X-Pool-Backend"] == "3090"
        assert not st.slot_dirty and not st.dirty_fenced and not st.operation_blocked
        assert rig.app.metrics.dirty_fences[("3090", "engine_epoch_changed")] >= 1
        assert st.engine_epoch == "epoch-nova"
        assert info.est_prompt_tokens > 0 and rig.clock.now() > started
    finally:
        await rig.stop()


async def test_same_epoch_keeps_the_fence_and_times_out(tmp_path):
    rig = await make_rig(tmp_path, [{"name": "3090", "np": 1, "profile": PROFILE_3090_27B}],
                         settings={"dirty_wait_s": 0.2, "dirty_poll_s": 0.01})
    try:
        st, _ = fence_a_slot(rig, "epoch-viva")
        rig.engines["3090"].engine_epoch = "epoch-viva"   # engine viva: sem prova de perda
        started = rig.clock.now()
        status, _, body = await rig.chat(U)
        elapsed = rig.clock.now() - started
        assert status == 503
        assert "dirty" in body or "indispon" in body
        assert st.slot_dirty and st.dirty_fenced          # dirty preservado (t1628)
        # onda 3 (F9/S22): a espera do fence segue o relogio **injetado** — o `dirty_wait_s`
        # e' consumido em `clock.now()`/`clock.sleep()`, sem espera de parede (era
        # `time.monotonic()` ate' a fatia que levou o KV sujo para `kv/dirty.py`).
        assert elapsed >= 0.15
    finally:
        await rig.stop()


async def test_dirty_wait_zero_is_the_old_immediate_503(tmp_path):
    rig = await make_rig(tmp_path, [{"name": "3090", "np": 1, "profile": PROFILE_3090_27B}],
                         settings={"dirty_wait_s": 0.0})
    try:
        fence_a_slot(rig, "epoch-viva")
        rig.engines["3090"].engine_epoch = "epoch-viva"
        started = rig.clock.now()
        status, _, _ = await rig.chat(U)
        assert status == 503
        assert rig.clock.now() - started < 0.15          # sem espera: kill switch
    finally:
        await rig.stop()
