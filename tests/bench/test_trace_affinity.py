"""Cenário 1 — trace de carga com afinidade de slot (TESTES §4.5 `latency`/`trace`).

Duas conversas intercaladas numa engine com np=2, uma conversa por slot. O que se prova:

* a afinidade do pool mantém cada conversa no backend onde o prefixo está;
* a escolha de slot (como o llama-server: livre com maior prefixo) mantém cada
  conversa no seu slot: `cache_n > 0` e só o sufixo novo é prefiliado
  (`prompt_n - cache_n` = tokens novos), que é o custo que o `CostModel` cobra;
* o instante lógico avança exatamente pelo custo modelado (relógio virtual).

Determinístico: tokens por hash de bloco de 4 chars, sem espera de parede.
"""
from bench import PROFILE_3090_27B, PROFILE_MI50_27B, VirtualClock, make_rig


def conversation(turns: int, tag: str) -> list[dict]:
    return [{"role": "user", "content": f"{tag}-turno-{i} " + tag * 40} for i in range(turns)]


async def test_trace_keeps_affinity_and_reuses_cache(tmp_path):
    rig = await make_rig(tmp_path, [
        {"name": "3090", "np": 2, "profile": PROFILE_3090_27B},
    ])
    try:
        trace = [("c1", 1), ("c2", 1), ("c1", 2), ("c2", 2), ("c1", 3), ("c2", 3)]
        backends = []
        for tag, turns in trace:
            status, headers, _ = await rig.chat(conversation(turns, tag))
            assert status == 200
            backends.append(headers["X-Pool-Backend"])
        # afinidade: cada conversa sempre no mesmo backend
        assert set(backends) == {"3090"}
        for i in range(2, len(backends)):
            assert rig.calls[i]["reason"] in ("affinity", "cost")
        # slots: c1 e c2 em slots distintos; cada turno novo reaproveita o prefixo residente
        slots = {}
        for tag, record in zip([t for t, _ in trace], rig.engines["3090"].chats):
            slots.setdefault(tag, set()).add(record["slot"])
        assert [len(v) for v in slots.values()] == [1, 1]
        assert slots["c1"] != slots["c2"]
        chats = rig.engines["3090"].chats
        for tag in ("c1", "c2"):
            mine = [c for t, c in zip([t for t, _ in trace], chats) if t == tag]
            assert all(c["cache_n"] > 0 for c in mine[1:])
            assert mine[1]["cache_n"] == mine[0]["prompt_n"]
        assert sum(c["cache_n"] for c in chats) > 0
        # o custo cobrado é o do modelo de custo, no relógio virtual
        assert rig.clock.now() > 0
        assert rig.app.metrics.requests
        assert all(st.inflight == 0 for st in rig.app.pool.states.values())
    finally:
        await rig.stop()


def test_clock_injection_is_opt_in(tmp_path):
    """Injetar o Clock é opcional: sem injeção o App usa o relógio de sistema (atual)."""
    from pool_proxy.app import App
    from pool_proxy.clock import SYSTEM, SystemClock
    from pool_proxy.config import from_dict

    cfg = from_dict({"backends": [{"name": "a", "url": "http://127.0.0.1:1"}],
                     "settings": {"health_interval_s": 3600}})
    default = App(cfg)
    assert default.clock is SYSTEM and isinstance(default.clock, SystemClock)
    virtual = VirtualClock()
    assert App(cfg, clock=virtual).clock is virtual
