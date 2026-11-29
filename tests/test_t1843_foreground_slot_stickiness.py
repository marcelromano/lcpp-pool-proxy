"""t1843: o slot do pedido de primeiro plano tem de ficar preso a conversa.

Reproducao do incidente de 2026-11-12 03:54-04:01Z no `mi50-router` (np=2, kv-unified,
`contention_handoff: true`):

* o `/slots` do motor nao expoe `prefix_hash` (nem `n_cached_tokens`/`n_checkpoints`), entao o
  SlotProbe nao sabe onde o prefixo esta e `info.reuse`/`info.slot` ficam vazios (t1393);
* `contention.reserve_slot` precisa fixar o slot ANTES do pedido (e' o que permite salvar o KV
  depois), e sem dado do probe caia em `min(candidates, key=slot_used)` = LRU;
* com np=2 e UMA conversa ativa o LRU alterna 0,1,0,1,0 -> o journal do router mostra
  `selected slot by id (0)`, `(1)`, `(0)`, `(1)`, `(0)` e o `prompt_n` de cada turno volta a
  ~10,7k tokens (o delta acumulado desde o ultimo uso daquele slot), em vez de so o delta do turno.

Sem `id_slot` o proprio llama-server escolhe por LCP (`slot_prompt_similarity` 0.5, journal:
`selected slot by LCP similarity, f_sim_best = 1.000`) e reusa o prefixo inteiro.
"""
from conftest import Fake

# ~10k tokens estimados (chars/4) => acima de handoff_min_tokens/8192, como no incidente.
PROMPT = [{"role": "system", "content": "agente"},
          {"role": "user", "content": "x" * 40000}]
OUTRA = [{"role": "system", "content": "outra conversa"},
         {"role": "user", "content": "y" * 52000}]


async def node(env, tmp_path, np=2):
    fake = Fake("mi50")
    p = await env([fake], [{"np": np}],
                  contention_handoff=True,
                  contention_disable_file=str(tmp_path / "contention.off"),
                  low_session=True,
                  low_session_save_from=["mi50"],
                  handoff_source_dir=str(tmp_path / "slots"),
                  handoff_models=["pool"])
    return p, fake


def slots(fake):
    return [r["body"].get("id_slot") for r in fake.requests]


async def turn(p, messages, saida="ok"):
    status = (await p.chat(messages))[0]
    assert status == 200
    return messages + [{"role": "assistant", "content": saida},
                       {"role": "user", "content": "turno"}]


async def test_mesma_conversa_fica_no_mesmo_slot(env, tmp_path):
    p, fake = await node(env, tmp_path)
    convo = PROMPT
    for _ in range(4):
        convo = await turn(p, convo)
    ids = slots(fake)
    assert ids[0] is not None          # o pool fixa o slot: precisa dele para o snapshot
    assert set(ids) == {ids[0]}, ids   # ... e nao troca de slot entre turnos da mesma conversa


async def test_duas_conversas_nao_roubam_o_slot_uma_da_outra(env, tmp_path):
    p, fake = await node(env, tmp_path)
    a, b = PROMPT, OUTRA
    a = await turn(p, a)
    a = await turn(p, a)
    b = await turn(p, b)
    b = await turn(p, b)
    a = await turn(p, a)
    ids = slots(fake)
    assert ids[0] is not None and ids[2] is not None
    assert len(set(ids)) == 2, ids                 # duas conversas, dois slots
    assert ids[0] == ids[1] == ids[4], ids         # A volta para o slot de A
    assert ids[2] == ids[3], ids                   # B fica no slot de B


async def test_probe_que_viu_os_slots_manda_no_registro_local(env, tmp_path):
    """Espelha a regra de `_low_session_slot`: se o probe leu /slots deste backend e nao viu o
    prefixo, o registro interno (slot_sid) esta velho e nao pode fixar o slot."""
    p, fake = await node(env, tmp_path)
    convo = await turn(p, PROMPT)
    st = p.app.pool.states["mi50"]
    body = {"model": "pool", "messages": convo}
    from pool_proxy.router import RequestInfo
    info = RequestInfo.from_body(body, p.app.cfg.settings)
    info.reuse = {"mi50": 0}          # probe leu os slots e nao achou o prefixo
    info.slot = {"mi50": None}
    assert p.app.contention.reserve_slot(st, body, info) is not None
    first = slots(fake)[-1]
    st.slot_busy.clear()
    assert p.app.contention.slot_hint(st, info) is None
    info.reuse["mi50"] = 9000         # probe: prefixo de 9000 tokens no slot 1
    info.slot = {"mi50": 1}
    assert p.app.contention.slot_hint(st, info) == 1


def prefill_repetido(ids, lens):
    """Prefill de um turno alem do delta dele (tokens), descontado o prefill do primeiro turno.

    Modelo: cada slot so' reaproveita o prefixo da ultima conversa que atendeu; o turno t de uma
    conversa so' precisa prefillar lens[t]-lens[t-1]. O que passar disso e' prefill repetido.
    """
    ultimo, total = {}, 0
    for t, (slot, n) in enumerate(zip(ids, lens)):
        disponivel = ultimo.get(slot, 0)
        if t:
            total += max(0, lens[t - 1] - disponivel)
        ultimo[slot] = n
    return total


async def test_sequencia_do_incidente_nao_repete_prefill(env, tmp_path):
    """Tokens do request-log de 2026-11-12 (prompt_tokens): 18977, 19072, 20343, 30039, 31162.
    Prefixo identico + delta => o unico prefill legitimo e' o delta do turno."""
    p, fake = await node(env, tmp_path)
    alvos = [18977, 19072, 20343, 30039, 31162]
    cpt = p.app.cfg.settings.chars_per_token
    # como no incidente: system + primeira tarefa (sid = hash em cadeia ate a 2a mensagem)
    convo, anterior, lens, chars = [{"role": "system", "content": "agente"}], 0, [], 0
    for alvo in alvos:
        if convo:
            convo.append({"role": "assistant", "content": ""})
        # chars_per_token e' o mesmo usado por RequestInfo.from_body: est = int(chars / cpt)
        alvo_chars = int(alvo * cpt)
        add = max(0, alvo_chars - chars)
        convo.append({"role": "user", "content": "z" * add})
        chars += add
        anterior = alvo
        lens.append(int(chars / cpt))          # estimativa que o proxy de fato usa
        status = (await p.chat(convo))[0]
        assert status == 200
    ids = slots(fake)
    assert len(ids) == len(alvos)
    assert set(ids) == {ids[0]}, ids
    # o proprio modelo do defeito, para o numero nao sair do relatorio: alternar 0,1,0,1,0
    # custa 30038 tokens de prefill repetido nesta sequencia (medido no router: 29599).
    assert prefill_repetido([0, 1, 0, 1, 0], lens) == 30038
    assert prefill_repetido(ids, lens) == 0, (ids, lens)


async def test_indice_de_sessao_nao_rouba_slot_de_outra_conversa(env, tmp_path):
    """O `origin_slot` do snapshot publicado (que sobrevive a restart) so' vale enquanto o
    `slot_sid` deste processo nao disser que o slot ja' e' de outra sessao."""
    from pool_proxy.router import RequestInfo
    p, fake = await node(env, tmp_path)
    convo = await turn(p, PROMPT)
    st = p.app.pool.states["mi50"]
    info = RequestInfo.from_body({"model": "pool", "messages": convo}, p.app.cfg.settings)
    sid = p.app.sessions.sid(info)
    assert st.slot_sid.get(0) == sid
    longo = RequestInfo.from_body({"model": "pool", "messages": convo + [{"role": "user", "content": "mais"}]},
                                  p.app.cfg.settings)
    p.app.sessions.entries[sid] = {"sid": sid, "key": longo.chain[-2], "nmsgs": len(longo.chain) - 1,
                                   "model": "pool", "model_alias": "pool", "origin": "mi50",
                                   "origin_slot": ("mi50", 0), "file": "sess-t1843.bin", "tokens": 10000,
                                   "size": 0, "fmt": "x", "pins": 0}
    assert p.app.contention.slot_hint(st, longo) == 0      # sem registro local: vale o indice
    st.slot_sid[0] = "sessao-antiga"                       # slot 0 passou para outra conversa
    assert p.app.contention.slot_hint(st, longo) is None
