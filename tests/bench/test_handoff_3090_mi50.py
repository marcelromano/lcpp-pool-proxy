"""Cenário 5 — handoff 3090 -> MI50 (TESTES §4.5 `handoff`).

O caminho completo do `handoff.py` real contra duas engines falsas: template +
`/tokenize`, prefill sem decode + save do slot na origem (3090), transporte dos
arquivos (`.bin`, `.dft`, `.ckpt`), restore + decode no destino (MI50). O que se prova:

* o handoff acontece (`X-Pool-Reason: handoff`) e o KV viaja: `n_saved == n_restored`
  e o save/restore custa o que o `CostModel` manda (MB/s por placa);
* só o prefixo da 3090 é prefiliado; o decode roda na MI50 (eventos por engine);
* os arquivos de snapshot são limpos depois e nada fica reservado.
"""
import asyncio

from bench import PROFILE_3090_27B, PROFILE_MI50_27B, make_rig, messages_tokens

U = [{"role": "user", "content": "a" * 60}]


async def test_handoff_prefills_on_3090_and_decodes_on_mi50(tmp_path):
    gguf = tmp_path / "27b.gguf"
    gguf.write_bytes(b"same model")
    rig = await make_rig(
        tmp_path,
        [
            {"name": "3090", "np": 1, "profile": PROFILE_3090_27B, "gguf": str(gguf),
             "handoff_model_path": str(gguf), "handoff_gguf_path": str(gguf),
             "handoff_state_format": "mainline-q8-q4", "snapshot_bytes": True},
            {"name": "mi50", "np": 1, "profile": PROFILE_MI50_27B, "gguf": str(gguf),
             "handoff_model_path": str(gguf), "handoff_gguf_path": str(gguf),
             "handoff_state_format": "mainline-q8-q4", "snapshot_bytes": True},
        ],
        settings={"handoff_enabled": True, "handoff_source": "3090", "handoff_target": "mi50",
                  "handoff_models": ["pool"], "handoff_min_tokens": 8,
                  "handoff_transport": "copy", "handoff_stage_overhead_s": 0.2,
                  "handoff_source_dir": str(tmp_path / "3090"),
                  "handoff_target_dir": str(tmp_path / "mi50")},
    )
    try:
        source, target = rig.engines["3090"], rig.engines["mi50"]
        # tokenizador das duas pontas concorda com o corpo do pedido (contrato do handoff)
        source.tokens = target.tokens = messages_tokens(U)
        cold = rig.app.cold_handoff
        for _ in range(200):
            if cold.ready_digest(str(gguf)) is not None:
                break
            await asyncio.sleep(0.005)
        else:
            raise AssertionError("startup hash não terminou")

        status, headers, body = await rig.chat(U)
        assert status == 200, body
        assert headers["X-Pool-Backend"] == "mi50"
        assert headers["X-Pool-Reason"] == "handoff"
        assert [e[0] for e in source.events] == ["template", "prefill", "save"]
        assert [e[0] for e in target.events][:2] == ["template", "restore"]
        # o KV viajou inteiro: o que a origem gravou é o que o destino restaurou
        saved = next(iter(source.saves.values()))
        restored = next(iter(target.restores.values()))
        assert saved["tokens"] == restored["tokens"] == len(source.tokens) - 1
        assert saved["bytes"] == restored["bytes"] > 0
        # custo modelado: save na 3090 (400 MB/s) e restore na MI50 (60 MB/s)
        assert saved["ms"] == round(saved["bytes"] / 1e6 / 400 * 1000, 3)
        assert restored["ms"] == round(restored["bytes"] / 1e6 / 60 * 1000, 3)
        # prefill só na origem; decode só no destino
        assert source.chats == []
        assert target.chats and target.chats[0]["cache_n"] >= saved["tokens"] - 1
        assert rig.app.metrics.handoffs["ok"] == 1
        assert all(st.inflight == 0 and not st.handoff_busy for st in rig.app.pool.states.values())
        assert not list((tmp_path / "3090").glob("pp-handoff-*"))
        assert not list((tmp_path / "mi50").glob("pp-handoff-*"))
        # o tempo lógico cobre prefill + save + restore
        assert rig.clock.now() >= (saved["ms"] + restored["ms"]) / 1000
    finally:
        await rig.stop()
