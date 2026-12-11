"""t2605 — invariante de posse `BoardState` x cofre e a adocao na reconciliacao.

O t2589 fechou o sintoma (198 recusas `victim_busy` em 3 h no control-host) adotando, **na
admissao**, a posse que o board exercia e o cofre nao tinha como `vram`. Ficaram duas
perguntas abertas: quem **produz** a divergencia e por que a reconciliacao so' sabia
rebaixar. Este arquivo responde as duas.

Invariante (uma linha): para cada `(backend, slot)` existe **o mesmo dono** nas duas visoes
— `board.slot_sessions[slot]` e um registro `vram` do cofre apontando para aquele slot — ou
nenhum dos dois.

Produtores encontrados (sonda `work/t2605/evidence/probe_posse.py`, antes/depois):

1. `evict_unified_if_needed` limpa o slot no board **antes** do save; quando o save e'
   recusado (`park_failed`) ou a sessao e' `no_kv_persist`, o cofre ficava dizendo `vram`
   num slot vazio — e o proximo despacho naquele slot produzia `slot_de_outra_sessao`;
2. `execute_migration` no `cold_fallback` (e no rollback frio da excecao) fazia
   `_bind_slot_owner` no destino **sem** despejar o dono anterior: dois `vram` no mesmo
   slot (so' o `warm_v4` passava por `_park_slot_for`);
3. `park_v4` (estacionar para o cofre na troca de setup) soltava o slot no board e deixava
   a sessao `vram` no cofre — a fonte mais frequente depois de uma troca;
4. `cold_fallback` sem destino: idem, sem snapshot nenhum.

Reparo: a reconciliacao (`_reconcile_virtual_board`) **adota** a posse que o board exerce e
o `/slots` confirma (`tokens > 0`) antes de rebaixar, e toda adocao publica no journal a
origem provavel (epoch, ultima troca de setup/migracao/reconciliacao) — sem isso a frase
"adotada do board" nao dizia o que criar a divergencia.

Evidencia viva (control-host, so' leitura, journal completo de 06/10 a 03/12): `adotada do board`
= 0 (o texto nasceu na t2589, deploy 03/12 03:43 UTC, e nao houve adocao desde entao);
`marcada absent na reconciliacao` = 9, **8 delas `slot_de_outra_sessao`** — a divergencia
que este arquivo elimina na origem; `victim_busy` = 198, todas anteriores ao deploy.
"""
from __future__ import annotations

import logging
from pathlib import Path

import pytest

from bench.cost import CostModel
from bench.harness import make_rig
from pool_proxy.scheduler import MigrationTrigger
from pool_proxy.virtual_slots import (KV_BYTES_PER_TOKEN_35B, RESTORE_MBPS,
                                      VirtualSlotPolicy)

A = "amd-a"
B = "amd-b"
PROFILE = CostModel(prefill_tps=1350, decode_tps=150, save_mbps=1030,
                    restore_mbps=RESTORE_MBPS["amd_pair"],
                    kv_bytes_per_token=KV_BYTES_PER_TOKEN_35B, load_s=5)


def _settings(backends=(A,), *, budget_gib: int = 4) -> dict:
    """Parque minimo com o G4b ligado (uma placa por `backend` passado)."""
    return {
        "units": {
            "enabled": True, "default_mode": "S-MIX",
            "units": {f"u-{b}": {"arch": "hip", "vram_gib": 19.2} for b in backends},
            "products": {"35b": {"ctx_min": 262144,
                                 "prefer": [f"u-{b}" for b in backends]}},
            "modes": {"S-MIX": {"placements": [
                {"product": "35b", "backend": b, "units": [f"u-{b}"],
                 "model": "qwen3.6-35b-mhip", "ctx": 262144} for b in backends]}},
            "scheduler": {
                "enabled": True, "rx_thermal_gate": False,
                "checkpoint_on_turn": False,
                "virtual_slots": {"enabled": True, "host_cap_bytes": 0,
                                  "restore_mbps": 950.0, "save_mbps": 1030.0,
                                  "profile": "amd_pair", "min_park_tokens": 0},
                "vault": {"max_bytes": budget_gib * 1024 ** 3},
            },
        },
    }


def _invariante(sched) -> list[str]:
    """Divergencias de posse board x cofre (`[]` = invariante vale).

    Um `(backend, slot)` tem de ter **exatamente** o mesmo dono nas duas visoes: um unico
    registro `vram` no cofre apontando para o slot e `board.slot_sessions[slot]` igual a
    ele (ou nenhum dos dois).
    """
    falhas: list[str] = []
    cofre: dict[tuple[str, int], list[str]] = {}
    for rec in sched.virt.sessions.values():
        if rec.state != "vram":
            continue
        chave = (str(rec.backend), int(rec.slot if rec.slot is not None else -1))
        cofre.setdefault(chave, []).append(rec.session_id)
    for nome, board in sorted(sched.boards.items()):
        for slot in range(board.slots_total):
            donos = cofre.pop((nome, int(slot)), [])
            sid = board.slot_sessions.get(slot)
            if sid is None and donos:
                falhas.append(f"board {nome}/{slot} vazio, cofre diz vram para "
                              f"{','.join(d[:8] for d in donos)}")
            elif sid is not None and donos != [sid]:
                falhas.append(f"board {nome}/{slot} = {sid[:8]}, cofre diz vram para "
                              f"{','.join(d[:8] for d in donos) or 'ninguem'}")
    for (backend, slot), donos in sorted(cofre.items()):
        falhas.append(f"cofre diz vram de {','.join(d[:8] for d in donos)} em "
                      f"{backend}/{slot}, slot inexistente no board")
    return falhas


def _ligar(sched, engine, backend: str, slot: int, sid: str, tokens: int, *,
           virt: bool = True) -> None:
    """Sessao residente: board + (opcional) tabela virtual + cofre + KV na engine."""
    board = sched.boards[backend]
    board.mark_slot_used(slot, sid, tokens)
    engine.slot_tokens[slot] = list(range(tokens))
    if virt:
        sched.virt.mark_resident(sid, backend, slot, tokens)
    rec = sched.vault.ensure(sid, "35b", now=sched.clock())
    rec.board = backend
    rec.slot = slot
    rec.tokens = tokens


# ---------------------------------------------------------------------------
# 1. politica pura: quem pode ser adotado e como a origem e' publicada
# ---------------------------------------------------------------------------

def _policy() -> VirtualSlotPolicy:
    from pool_proxy.config.schema import VirtSlotsCfg
    return VirtualSlotPolicy(VirtSlotsCfg(enabled=True))


def test_adoption_candidates_so_com_posse_do_board_e_kv_confirmado():
    """Adota so' o que o board exerce E o `/slots` confirma (`tokens > 0`)."""
    p = _policy()
    p.mark_resident("ja-ok", A, 0, 1000)                     # consistente: nao entra
    p.mark_resident("velha", A, 2, 500)                      # registro velho no slot 2
    candidatos = p.adoption_candidates(
        A, slots_total=3, occupied={0: 1000, 1: 14_102, 2: 64},
        owners={0: "ja-ok", 1: "sem-registro", 2: "nova"},
    )
    assert [(slot, sid, tokens) for slot, sid, tokens in candidatos] == [
        (1, "sem-registro", 14_102), (2, "nova", 64)]
    # slot cujo `/slots` nao confirma KV nao e' adotado por duvida
    assert p.adoption_candidates(A, slots_total=3, occupied={1: 0},
                                 owners={1: "sem-kv"}) == []
    # fora do range da placa / dono vazio nunca entram
    assert p.adoption_candidates(A, slots_total=2, occupied={7: 99},
                                 owners={7: "x", 1: ""}) == []


def test_marcas_de_origem_dizem_o_que_pode_ter_criado_a_divergencia():
    """`note_origin`/`origin_marks`: texto do journal, sem marca inventada."""
    p = _policy()
    assert p.origin_marks(A) == ""
    p.note_origin("setup_switch", backend=A, detail="S-MIX->S-FN", now=1_000.0)
    p.note_origin("migracao", backend=A, session_id="s1", detail="cold_fallback a/0->a/1",
                  now=1_010.0)
    p.note_origin("reconcile", backend=A, detail="3 slots, 1 rebaixada(s)", now=1_020.0)
    texto = p.origin_marks(A)
    assert "setup_switch@" in texto and "S-MIX->S-FN" in texto
    assert "migracao@" in texto and "reconcile@" in texto
    # marca de OUTRA sessao fica de fora quando o filtro pede uma sessao
    assert "migracao" not in p.origin_marks(A, "s2")
    assert "migracao" in p.origin_marks(A, "s1")
    # a lista e' limitada (o journal nao cresce sem teto)
    for i in range(20):
        p.note_origin("reconcile", backend=A, detail=f"r{i}", now=2_000.0 + i)
    assert len(p._marks[A]) == VirtualSlotPolicy.MAX_MARKS


# ---------------------------------------------------------------------------
# 2. invariante nos caminhos que escrevem posse
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_admissao_com_despejo_mantem_a_invariante(tmp_path):
    """Controle: o caminho normal (despacho + despejo) ja' era consistente."""
    rig = await make_rig(tmp_path, [{"name": A, "np": 3, "profile": PROFILE}],
                         settings=_settings())
    try:
        sched = rig.app.scheduler
        _ligar(sched, rig.engines[A], A, 0, "s0", 40_000)
        _ligar(sched, rig.engines[A], A, 1, "s1", 16_000)
        _ligar(sched, rig.engines[A], A, 2, "s2", 14_000)
        status, _h, texto = await rig.chat([{"role": "user", "content": "x" * 4000}],
                                           max_tokens=4)
        assert status == 200, texto
        assert _invariante(sched) == []
    finally:
        await rig.stop()


@pytest.mark.asyncio
async def test_evict_unified_com_save_recusado_nao_deixa_posse_orfa(tmp_path):
    """Produtor 1: `evict_unified_if_needed` + save recusado (o caso `no_kv_persist` idem).

    O `BoardState` solta o slot porque o KV unificado precisa sair **agora**; o save e' do
    `_finalize_dispatch`. Se ele falha, o cofre tem de acompanhar — antes ficava `vram` num
    slot vazio, e o proximo despacho naquele slot gerava `slot_de_outra_sessao`.
    """
    rig = await make_rig(tmp_path, [{"name": A, "np": 3, "profile": PROFILE,
                                     "kv_unified_ctx": 40_000}], settings=_settings())
    try:
        sched = rig.app.scheduler
        engine = rig.engines[A]
        _ligar(sched, engine, A, 0, "s0", 16_000)
        _ligar(sched, engine, A, 1, "s1", 14_000)
        engine.fail = "save"            # o despejo unificado vai falhar (park_failed)
        status, _h, texto = await rig.chat(
            [{"role": "user", "content": "x" * 120_000}], max_tokens=4)
        assert status == 200, texto     # o pedido ENTRA; o KV antigo e' que se perde
        assert sched.virt.stats.park_failures >= 1
        assert _invariante(sched) == []
        for sid in ("s0", "s1"):
            assert sched.virtual_residency(sid) != "vram", (
                f"{sid} continua 'vram' num slot que o board ja' soltou")
    finally:
        await rig.stop()


@pytest.mark.asyncio
async def test_migracao_cold_fallback_despeja_o_dono_do_slot_de_destino(tmp_path):
    """Produtor 2: o `cold_fallback` (e o rollback frio) sobrescrevia a posse do destino.

    So' o `warm_v4` chamava `_park_slot_for`; no frio o `_bind_slot_owner` apontava o slot
    para a sessao nova e o cofre ficava com DOIS donos no mesmo slot.
    """
    rig = await make_rig(tmp_path, [{"name": A, "np": 2, "profile": PROFILE},
                                    {"name": B, "np": 2, "profile": PROFILE}],
                         settings=_settings((A, B)))
    try:
        sched = rig.app.scheduler
        _ligar(sched, rig.engines[A], A, 0, "viajante", 12_000)
        _ligar(sched, rig.engines[B], B, 1, "dono-do-slot", 18_000)
        sched.boards[A].http_healthy = False          # origem fora -> cold_fallback
        plano = await sched.plan_migration("viajante", B, MigrationTrigger.BOARD_DOWN,
                                           target_slot=1, allow_cold_fallback=True)
        assert plano.mode == "cold_fallback"
        res = await sched.execute_migration(plano)
        assert res.outcome.value == "cold_fallback"
        assert _invariante(sched) == []
        # o dono anterior do slot foi despejado para o cofre (nao sobrescrito em silencio)
        assert sched.virtual_residency("dono-do-slot") == "host"
        assert sched.boards[B].slot_sessions[1] == "viajante"
    finally:
        await rig.stop()


@pytest.mark.asyncio
async def test_park_v4_marca_a_sessao_host(tmp_path):
    """Produtor 3: estacionar para o cofre soltava o slot e deixava `vram` na tabela."""
    rig = await make_rig(tmp_path, [{"name": A, "np": 2, "profile": PROFILE}],
                         settings=_settings())
    try:
        sched = rig.app.scheduler
        engine = rig.engines[A]
        engine.snapshot_bytes = True
        _ligar(sched, engine, A, 0, "estacionar", 12_000)
        rec = sched.vault.get("estacionar")
        rec.v4_snapshot = {"filename": "unit-t2605.bin", "session_id": "estacionar"}
        rec.v4_owner = "estacionar"
        rec.v4_bytes = 4096
        board = sched.boards[A]
        board.http_healthy = False       # sem destino e com snapshot -> park_v4
        plano = await sched.plan_migration("estacionar", None,
                                           MigrationTrigger.SETUP_SWITCH)
        assert plano.mode == "park_v4"
        board.http_healthy = True        # a engine precisa estar de pe' para o park
        res = await sched.execute_migration(plano)
        assert res.outcome.value == "parked_v4"
        assert _invariante(sched) == []
        assert sched.virtual_residency("estacionar") == "host"
    finally:
        await rig.stop()


@pytest.mark.asyncio
async def test_cold_fallback_sem_destino_nao_deixa_vram_fantasma(tmp_path):
    """Produtor 4: queda fria SEM destino (KV morto, sem snapshot) -> `absent`, nao `vram`."""
    rig = await make_rig(tmp_path, [{"name": A, "np": 2, "profile": PROFILE}],
                         settings=_settings())
    try:
        sched = rig.app.scheduler
        _ligar(sched, rig.engines[A], A, 0, "perdida", 9000)
        board = sched.boards[A]
        board.http_healthy = False
        plano = await sched.plan_migration("perdida", None, MigrationTrigger.SETUP_SWITCH)
        assert plano.mode == "cold_fallback"
        res = await sched.execute_migration(plano)
        assert res.outcome.value == "cold_fallback"
        assert _invariante(sched) == []
        assert sched.virtual_residency("perdida") == "absent"
    finally:
        await rig.stop()


# ---------------------------------------------------------------------------
# 3. a reconciliacao adota (em vez de so' rebaixar) e diz a origem
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_reconcile_adota_a_posse_que_o_slots_confirma(tmp_path, caplog):
    """Posse que o board exerce + `/slots` com `tokens > 0` -> `vram`, nao `absent`."""
    caplog.set_level(logging.INFO, logger="pool_proxy.scheduler")
    rig = await make_rig(tmp_path, [{"name": A, "np": 3, "profile": PROFILE}],
                         settings=_settings())
    try:
        sched = rig.app.scheduler
        _ligar(sched, rig.engines[A], A, 1, "dono-verdadeiro", 14_000, virt=False)
        sched.virt.note_origin("setup_switch", backend=A, detail="S-MIX->S-FN",
                               now=sched.clock())
        assert _invariante(sched) != []                  # divergencia existe
        assert await sched.reconcile_virtual_sessions() == 0   # nada a rebaixar
        rec = sched.virt.get("dono-verdadeiro")
        assert rec is not None and (rec.state, rec.backend, rec.slot) == ("vram", A, 1)
        assert rec.tokens == 14_000                      # tokens do `/slots`, nao inventados
        assert _invariante(sched) == []
        assert sched.virt.stats.adopted == 1
        linha = next(r.getMessage() for r in caplog.records if "adotada do board" in r.getMessage())
        assert "origem=reconcile" in linha
        assert "setup_switch@" in linha and "S-MIX->S-FN" in linha
    finally:
        await rig.stop()


@pytest.mark.asyncio
async def test_reconcile_corrige_registro_velho_e_adota_o_dono_do_slot(tmp_path, caplog):
    """O caso do incidente (`slot_de_outra_sessao`): 8 das 9 linhas do journal do control-host.

    O cofre dizia que a sessao A estava no slot 0; o board (autoridade de quem esta' no
    slot) dizia B e o `/slots` confirmava KV. Antes: A virava `absent` e B continuava sem
    registro (a divergencia sobrevivia). Agora: B e' adotada e A rebaixada na mesma passada.
    """
    caplog.set_level(logging.WARNING, logger="pool_proxy.virtual_slots")
    rig = await make_rig(tmp_path, [{"name": A, "np": 3, "profile": PROFILE}],
                         settings=_settings())
    try:
        sched = rig.app.scheduler
        _ligar(sched, rig.engines[A], A, 0, "sessao-velha", 14_102)
        sched.boards[A].mark_slot_used(0, "sessao-nova", 14_102)
        await sched.reconcile_virtual_sessions()
        assert sched.virtual_residency("sessao-velha") == "absent"
        nova = sched.virt.get("sessao-nova")
        assert nova is not None and (nova.state, nova.backend, nova.slot) == ("vram", A, 0)
        assert _invariante(sched) == []
        # a origem do rebaixamento continua declarada (comportamento da t2395)
        assert any("slot_de_outra_sessao" in r.getMessage() for r in caplog.records)
    finally:
        await rig.stop()


@pytest.mark.asyncio
async def test_reconcile_nao_adota_por_duvida(tmp_path):
    """`/slots` mudo ou sem KV: a reconciliacao nao inventa posse (fail-closed)."""
    rig = await make_rig(tmp_path, [{"name": A, "np": 3, "profile": PROFILE}],
                         settings=_settings())
    try:
        sched = rig.app.scheduler
        board = sched.boards[A]
        # board diz o dono, mas o engine nao tem KV no slot (0 tokens)
        board.mark_slot_used(2, "sem-kv", 0)
        await sched.reconcile_virtual_sessions()
        assert sched.virt.get("sem-kv") is None or sched.virtual_residency("sem-kv") != "vram"
        # registro velho no slot 2 continua sendo rebaixado (`sem_kv_no_engine`)
        sched.virt.mark_resident("fantasma", A, 1, 4096)
        rig.engines[A].slot_tokens[1] = []
        await sched.reconcile_virtual_sessions()
        assert sched.virtual_residency("fantasma") == "absent"
    finally:
        await rig.stop()


@pytest.mark.asyncio
async def test_adocao_na_admissao_publica_origem_e_epoch(tmp_path, caplog):
    """t2605 item 3: a adocao do t2589 passa a dizer a origem provavel e o epoch."""
    caplog.set_level(logging.INFO, logger="pool_proxy.scheduler")
    rig = await make_rig(tmp_path, [{"name": A, "np": 3, "profile": PROFILE}],
                         settings=_settings())
    try:
        sched = rig.app.scheduler
        engine = rig.engines[A]
        # tres slots com dono no board e sem registro no cofre (o estado do t2589)
        _ligar(sched, engine, A, 0, "s0", 52_000, virt=False)
        _ligar(sched, engine, A, 1, "s1", 16_000, virt=False)
        _ligar(sched, engine, A, 2, "s2", 14_000, virt=False)
        sched.boards[A].slotops_epoch = "epoch-abc"
        sched.virt.note_origin("epoch", backend=A, detail="old->epoch-abc (health_epoch)",
                               now=sched.clock())
        status, _h, texto = await rig.chat([{"role": "user", "content": "x" * 4000}],
                                           max_tokens=4)
        assert status == 200, texto
        linha = next(r.getMessage() for r in caplog.records if "adotada do board" in r.getMessage())
        assert "origem=admission" in linha
        assert "epoch=epoch-abc" in linha
        assert "epoch@" in linha
        # a admissao adota o slot que ela mesma toca (o despejado); os outros dois ficam
        # para a reconciliacao — que agora ADOTA em vez de so' rebaixar (item 2 da t2605).
        assert any("board amd-a/0 = s0" in f for f in _invariante(sched))
        await sched.reconcile_virtual_sessions()
        assert _invariante(sched) == []
        assert sched.virt.get("s0").tokens == 52_000      # tokens do `/slots`, nao inventados
        assert sched.virt.stats.adopted >= 3
    finally:
        await rig.stop()
