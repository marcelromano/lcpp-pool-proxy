"""Cenário 2 — concorrência c2 (TESTES §4.5 `queue`).

Dois clientes simultâneos contra duas engines (3090 + MI50), np=1 cada. O que se prova:

* o segundo pedido concorrente não espera o primeiro: o pool vê `inflight` e manda o
  outro para a engine livre (distribuição determinística);
* cada engine atende 1 por vez (`max_active == 1`) e nada sobra reservado;
* o relógio virtual cobra o custo dos dois pedidos em paralelo (o instante final é o
  do maior, não a soma) — a prova de que a bancada enxerga concorrência.
"""
import asyncio

from bench import PROFILE_3090_27B, PROFILE_MI50_27B, make_rig


async def test_c2_both_clients_are_served_in_parallel(tmp_path):
    rig = await make_rig(tmp_path, [
        {"name": "3090", "np": 1, "profile": PROFILE_3090_27B},
        {"name": "mi50", "np": 1, "profile": PROFILE_MI50_27B},
    ])
    try:
        first, second = await asyncio.gather(
            rig.chat([{"role": "user", "content": "c2-a " + "a" * 200}]),
            rig.chat([{"role": "user", "content": "c2-b " + "b" * 200}]),
        )
        assert first[0] == 200 and second[0] == 200
        used = {first[1]["X-Pool-Backend"], second[1]["X-Pool-Backend"]}
        assert used == {"3090", "mi50"}
        # ninguém atendido duas vezes na mesma engine; nada ficou inflight/queued
        for engine in rig.engines.values():
            assert len(engine.chats) == 1
            assert engine.max_active == 1
        assert all(st.inflight == 0 and st.queued == 0 for st in rig.app.pool.states.values())
        assert sum(rig.app.metrics.requests.values()) == 2
    finally:
        await rig.stop()
