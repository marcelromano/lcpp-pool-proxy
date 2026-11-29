"""Cenário P-05/D-02 (t1890) — afinidade de slot na faixa LOW (batch/27b, batch/35b).

Reprodução do gargalo medido na t1843: a escolha de slot por conversa existia duas vezes
(`ContentionHandoff.slot_hint` e `App._low_session_slot`) e a correção da t1843 mexeu só na
primeira. No caminho low o probe (`/slots` exp24) era descartado quando o prefixo reaproveitável
era menor que `low_session_min_tokens` (8192) — e, junto com ele, o `slot_sid` — então o LRU
alternava os slots (`id_slot 0,1,0,1,0`) e cada turno refazia o prefill do contexto inteiro
(~10,7k tokens/turno nas MI50).

O cenário modela a engine com o contrato exp24 (`exp24=True`: `prefix_hash` em blocos +
`n_cached_tokens` + `/v1/chat/completions/input_tokens`), np=2, e manda uma conversa multi-turno
de ~1k tokens/turno — abaixo de `low_session_min_tokens` de propósito, que é justamente o
prefixo que o caminho low descartava. O que se cobra, na engine falsa:

* todos os turnos no MESMO slot (uma conversa, um slot residente);
* `cache_n` do turno = tokens do turno anterior (só o delta é prefiliado);
* prefill total = tamanho do último prompt (nenhum token refeito), não ~2× isso.

Antes da unificação (t1890) este teste falha: turnos alternam 0,1,0,1 e `cache_n` volta a 0.
"""
from bench import PROFILE_3090_27B, make_rig

TURNS = 4
CHARS = 4000          # ~1k tokens por turno (est_tokens = chars / chars_per_token)


def turn(tag: str, i: int) -> dict:
    return {"role": "user", "content": f"{tag}-turno-{i} " + "x" * CHARS}


async def test_conversa_low_fica_no_mesmo_slot_e_nao_repete_prefill(tmp_path):
    rig = await make_rig(
        tmp_path,
        [{"name": "3090", "np": 2, "profile": PROFILE_3090_27B, "exp24": True}],
        settings={"probe_enabled": True,        # o probe é quem vê o prefixo residente
                  "probe_slots_ttl_s": 0.0,    # turno a turno no relógio virtual: sem cache de /slots
                  "low_idle_s": 0.0,
                  "low_session": True,
                  "low_session_save_from": [],  # sem snapshot: o KV residente é a única prova
                  "low_session_min_tokens": 8192},
    )
    try:
        engine = rig.engines["3090"]
        messages = []
        for i in range(TURNS):
            messages = messages + [turn("c1", i)]
            status, headers, body = await rig.request(
                "/v1/chat/completions",
                {"model": "pool", "messages": messages},
                headers={"x-pool-priority": "low"})
            assert status == 200, body
            assert headers["X-Pool-Backend"] == "3090"
        chats = engine.chats
        assert len(chats) == TURNS
        slots = [c["slot"] for c in chats]
        # uma conversa, um slot residente: o turno seguinte herda o slot do anterior
        assert set(slots) == {slots[0]}, slots
        # só o delta do turno é prefiliado (o teste falha no código anterior à t1890: cache_n=0)
        for i in range(1, TURNS):
            assert chats[i]["cache_n"] == chats[i - 1]["prompt_n"], chats
            assert chats[i]["prompt_n"] - chats[i]["cache_n"] == chats[i]["prompt_n"] - chats[i - 1]["prompt_n"]
        assert all(c["cache_n"] == 0 for c in chats[:1])
        # nenhum prefill repetido: o custo total é o tamanho do último prompt
        assert engine.total_prefill_tokens == chats[-1]["prompt_n"], engine.total_prefill_tokens
        assert all(st.inflight == 0 for st in rig.app.pool.states.values())
    finally:
        await rig.stop()


async def test_mesma_evidencia_mesma_decisao_nos_dois_caminhos(tmp_path):
    """O módulo único é a regra: probe com prefixo pequeno (>0) fixa o slot nos DOIS caminhos.

    Antes da t1890 `slot_hint` respondia o slot do probe e `_low_session_slot` o descartava
    (`reuse >= 8192`) e caía no LRU — as duas cópias da mesma heurística discordavam.
    """
    from pool_proxy import slot_affinity
    from pool_proxy.router import RequestInfo

    rig = await make_rig(
        tmp_path,
        [{"name": "3090", "np": 2, "profile": PROFILE_3090_27B, "exp24": True}],
        settings={"probe_enabled": True, "probe_slots_ttl_s": 0.0, "low_idle_s": 0.0,
                  "low_session": True,
                  "contention_handoff": True, "contention_disable_file": str(tmp_path / "off"),
                  "handoff_models": ["pool"]},
    )
    try:
        status, _, _ = await rig.chat([turn("c1", 0)])
        assert status == 200
        info = RequestInfo.from_body({"model": "pool", "messages": [turn("c1", 0)]},
                                     rig.app.cfg.settings)
        info.reuse = {"3090": 768}
        info.slot = {"3090": 1}
        st = rig.app.pool.states["3090"]
        body = {"model": "pool", "messages": [turn("c1", 0), turn("c1", 1)]}
        assert rig.app.contention.slot_hint(st, info) == 1
        choice = slot_affinity.choose_slot(
            [0, 1], name="3090", info=info,
            sid=rig.app.sessions.sid(RequestInfo.from_body(body, rig.app.cfg.settings)),
            slot_sid=st.slot_sid, slot_used=st.slot_used, allow_lru=True,
            prefer_untracked=True)
        assert choice == slot_affinity.SlotChoice(1, slot_affinity.PROBE)
        # sem prefixo no probe o registro interno é que vale (e, sem prova nenhuma, o LRU)
        info.reuse, info.slot = {"3090": 0}, {"3090": None}
        assert rig.app.contention.slot_hint(st, info) is None
        assert slot_affinity.choose_slot(
            [0, 1], name="3090", info=info, sid=None, slot_sid=st.slot_sid,
            slot_used=st.slot_used, allow_lru=True).source == slot_affinity.LRU
    finally:
        await rig.stop()
