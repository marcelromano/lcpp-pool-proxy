"""F-258/t2514 — a estimativa de reclaim subestimava o snapshot REAL: o cofre passava do teto.

O que se viu no teste da t2491 e o que o `sessions.py` (faixa low) ja' tinha documentado em
2026-10-10: o snapshot v4 e' uma **familia** (`<arquivo>.bin` + `.dft` do draft + `.ckpt` do
contexto), mas o cofre media e apagava so' o `.bin`:

* `vault_bytes()` (o numero do teto, do `/stats` e da metrica) contava menos do que o tmpfs
  de fato ocupa; o sidecar ficava para sempre (ninguem o referencia e a poda so' olhava
  `unit-*.bin`), entao o cofre "cabia" no teto e o disco nao;
* o `reclaim` usado na admissao/despejo vinha do MODELO de bytes do `.bin`, sem folga para
  sidecars nem para `tokens` atrasado do registro — liberava espaco que o arquivo real nao
  ocupava, e o teto era ultrapassado antes do proximo `sweep_vault`.

A correcao tem tres partes, cada uma provada aqui com o harness do cofre (relogio falso, sem
GPU): medir pela **familia** (`snaps.size`, o mesmo dono da conta da faixa low), apagar a
familia (despejo e poda de orfaos) e **fechar o teto no tamanho medido** depois do save
(LRU dos ociosos; nunca a sessao recem-estacionada).

F-741/t2879 (08/12): o teste da poda de orfaos reprovou o portao de pre-deploy do control-host e
passou na repeticao. Duas dependencias do AMBIENTE (nao do codigo) sairam daqui: o cofre
virou subdiretorio proprio (residuo no `tmp_path` nao entra na conta) e a poda com carencia
zero deixou de ler o relogio de parede (`vaultsize.remove_orphan_family`). Cada uma tem o
seu teste abaixo — o da carencia proibe `time` nos dois modulos do cofre.
"""
from __future__ import annotations

import pytest

from pool_proxy.config.schema import VirtSlotsCfg
from pool_proxy.virtual_slots import (KV_BASE_BYTES_35B, KV_BYTES_PER_TOKEN_27B,
                                      KV_RECLAIM_RESERVE, KV_RECLAIM_SIDECAR_BYTES,
                                      VirtualSlotPolicy)

MIB = 1024 ** 2


@pytest.fixture()
def cofre(tmp_path):
    """Diretorio do cofre **so' deste teste** (F-741/t2879).

    O cofre era o `tmp_path` inteiro, e os asserts falavam de *todas* as entradas dele e de
    uma contagem exata de familias podadas: qualquer residuo que o ambiente deixasse ali (um
    `.pool-owner.lock` de outro guard, um `unit-*.bin` de outra varredura) virava falha do
    teste — foi assim que ele reprovou o portao do control-host em 08/12. Com o cofre num
    subdiretorio o namespace `unit-*` e' o do teste e o que esta' fora nao entra na conta.
    """
    caminho = tmp_path / "cofre"
    caminho.mkdir()
    return caminho


class _BoardStub:
    """Placa crua: so o que `_bind_slot_owner`/`_park_slot_for` leem (como a t2314)."""

    def __init__(self, backend: str, product: str) -> None:
        self.backend = backend
        self.product = product
        self.model = ""
        self.slots_total = 1
        self.slot_sessions: dict[int, str | None] = {0: None}
        self.slot_tokens: dict[int, int] = {0: 0}
        self.slot_busy: set[int] = set()

    def mark_slot_used(self, slot: int, session_id: str, tokens: int) -> None:
        self.slot_sessions[slot] = session_id
        self.slot_tokens[slot] = tokens

    def clear_slot(self, slot: int) -> None:
        self.slot_sessions[slot] = None
        self.slot_tokens[slot] = 0


def _familia(directory, sched, sid, *, bin_bytes=1024, dft_bytes=0, ckpt_bytes=0,
             board="rtx3090-27b", slot=0, age_s=0.0):
    """Indexa uma sessao cuja familia no tmpfs tem o tamanho pedido (bin + sidecars)."""
    from pathlib import Path

    fname = f"unit-{board}-{slot}-{sid}.bin"
    (Path(directory) / fname).write_bytes(b"x" * int(bin_bytes))
    for sufixo, tamanho in ((".dft", dft_bytes), (".ckpt", ckpt_bytes)):
        if tamanho:
            (Path(directory) / (fname + sufixo)).write_bytes(b"y" * int(tamanho))
    rec = sched.vault.ensure(sid, "27b", now=sched.clock())
    rec.board = board
    rec.slot = slot
    rec.tokens = 16384
    rec.v4_snapshot = {"session_id": sid, "filename": fname, "slot": slot,
                       "origin": board, "tokens": 16384}
    rec.v4_owner = sid
    rec.v4_bytes = int(bin_bytes)
    rec.last_active_at = sched.clock() - float(age_s)
    return rec


# ---------------------------------------------------------------------------
# 1. medir: o teto e' o que o tmpfs ocupa (familia), nao o `.bin`
# ---------------------------------------------------------------------------


def test_bytes_do_cofre_contam_a_familia_inteira(cofre):
    from test_t2155_vault import _files, _make, _metrics

    sched, _park, _clock, _cfg = _make(cofre, vault={"ttl_s": 0, "max_bytes": 0})
    _familia(cofre, sched, "s1", bin_bytes=1024, dft_bytes=300, ckpt_bytes=5000)
    _familia(cofre, sched, "s2", bin_bytes=2048, dft_bytes=0, ckpt_bytes=64)

    assert len(_files(cofre)) == 5, "bin + sidecars existem no tmpfs"
    # antes da F-258 a conta era `1024 + 2048 = 3072`; o disco sempre teve 8436
    assert sched.vault_bytes() == 1024 + 300 + 5000 + 2048 + 64 == 8436
    assert sched.snapshot()["vault"]["bytes"] == 8436
    sched._publish_vault_metrics()          # o gauge do cofre (publicado no ciclo/sweep)
    assert "pool_scheduler_vault_bytes 8436" in _metrics(sched)


def test_teto_em_bytes_lru_conta_o_sidecar(cofre):
    """O LRU do `sweep_vault` derruba o snapshot pela FAMILIA (antes ele 'cabia' so' o bin)."""
    from test_t2155_vault import _make

    sched, _park, _clock, _cfg = _make(cofre, vault={"ttl_s": 0, "max_bytes": 4096})
    _familia(cofre, sched, "velha", bin_bytes=1024, ckpt_bytes=3072, age_s=400)
    _familia(cofre, sched, "nova", bin_bytes=1024, age_s=10, slot=1)
    assert sched.vault_bytes() == 5120

    out = sched.sweep_vault()
    assert out["evicted_lru"] == 1
    assert sched.vault_bytes() == 1024
    # o snapshot saiu (a familia inteira); o indice da sessao fica como "cold"
    assert sched.vault.get("velha").v4_snapshot is None
    assert not (cofre / "unit-rtx3090-27b-0-velha.bin.ckpt").exists()


# ---------------------------------------------------------------------------
# 2. apagar: despejo e poda levam a familia inteira
# ---------------------------------------------------------------------------


def test_despejo_por_ttl_apaga_a_familia(cofre):
    from test_t2155_vault import _files, _make

    sched, _park, _clock, _cfg = _make(cofre, vault={"ttl_s": 600, "max_bytes": 0})
    _familia(cofre, sched, "velha", bin_bytes=1024, dft_bytes=100, ckpt_bytes=900,
             age_s=700)
    _familia(cofre, sched, "nova", bin_bytes=1024, dft_bytes=50, age_s=10, slot=1)

    assert sched.sweep_vault()["evicted_ttl"] == 1
    assert _files(cofre) == {"unit-rtx3090-27b-1-nova.bin",
                            "unit-rtx3090-27b-1-nova.bin.dft"}


def test_poda_de_orfao_apaga_a_familia_e_preserva_a_das_referenciadas(cofre):
    from pathlib import Path

    from test_t2155_vault import _files, _make

    sched, _park, _clock, _cfg = _make(cofre, vault={"ttl_s": 0, "max_bytes": 0})
    _familia(cofre, sched, "viva", bin_bytes=1024, dft_bytes=10, ckpt_bytes=20)
    # orfao completo (bin + sidecars) e um sidecar SEM bin (lixo de um unlink antigo)
    (Path(cofre) / "unit-rtx3090-27b-0-orfa.bin").write_bytes(b"o" * 128)
    (Path(cofre) / "unit-rtx3090-27b-0-orfa.bin.ckpt").write_bytes(b"o" * 4096)
    (Path(cofre) / "unit-rtx3090-27b-0-sumiu.bin.dft").write_bytes(b"o" * 64)

    assert sched.prune_orphan_snapshots(grace_s=0) == 2
    assert _files(cofre) == {"unit-rtx3090-27b-0-viva.bin",
                            "unit-rtx3090-27b-0-viva.bin.dft",
                            "unit-rtx3090-27b-0-viva.bin.ckpt"}


def test_poda_com_carencia_zero_nao_le_o_relogio(cofre, monkeypatch):
    """`grace_s=0` e' "sem carencia": a poda nao consulta `time` (F-741/t2879).

    A comparacao `time.time() - st_mtime < grace` rodava mesmo com carencia zero, então o
    resultado da poda dependia do relogio de parede (um `mtime` no futuro — fs com outro
    relogio, ajuste de hora — devolvia `0 removidos`, indistinguivel de "nada a podar").
    Aqui o `time` dos dois modulos do cofre fica PROIBIDO: se alguem voltar a consultar o
    relogio com carencia zero, este teste cai. Com carencia positiva o relogio continua
    sendo consultado (comportamento conservador de sempre).
    """
    from pathlib import Path

    from test_t2155_vault import _make
    from pool_proxy.scheduler import vault as vaultmod
    from pool_proxy.scheduler import vaultsize

    class _SemRelogio:
        chamadas = 0

        def time(self):
            type(self).chamadas += 1
            raise AssertionError("carencia zero nao pode consultar o relogio")

    proibido = _SemRelogio()
    monkeypatch.setattr(vaultmod, "time", proibido)
    monkeypatch.setattr(vaultsize, "time", proibido)
    sched, _park, _clock, _cfg = _make(cofre, vault={"ttl_s": 0, "max_bytes": 0})
    _familia(cofre, sched, "viva", bin_bytes=1024, dft_bytes=10, ckpt_bytes=20)
    (Path(cofre) / "unit-rtx3090-27b-0-orfa.bin").write_bytes(b"o" * 128)
    (Path(cofre) / "unit-rtx3090-27b-0-orfa.bin.ckpt").write_bytes(b"o" * 4096)

    assert sched.prune_orphan_snapshots(grace_s=0) == 1
    assert _SemRelogio.chamadas == 0
    assert not (Path(cofre) / "unit-rtx3090-27b-0-orfa.bin").exists()

    # carencia positiva volta a olhar o relogio: e' o comportamento conservador (o
    # arquivo recem-escrito nao sai). O `time` proibido prova que houve leitura.
    with pytest.raises(AssertionError):
        sched.prune_orphan_snapshots(grace_s=60)
    assert _SemRelogio.chamadas == 1


def test_residuo_fora_do_cofre_nao_muda_a_poda(cofre, tmp_path):
    """O que nao esta' no cofre nao entra na conta nem na poda (F-741/t2879).

    O teste reprovou o portao do control-host em 08/12 falando de *todas* as entradas do `tmp_path`
    (conjunto exato + contagem exata de familias): um `.pool-owner.lock` de outro guard ou
    um `unit-*.bin` de outra varredura no mesmo diretorio virava falha do teste. Com o cofre
    num subdiretorio esse residuo e' ignorado — e continua onde estava.
    """
    from pathlib import Path

    from test_t2155_vault import _files, _make

    (tmp_path / ".pool-owner.lock").write_text('{"pid": 999999}', encoding="utf-8")
    (tmp_path / "unit-rtx3090-27b-0-outrasessao.bin").write_bytes(b"z" * 64)
    sched, _park, _clock, _cfg = _make(cofre, vault={"ttl_s": 0, "max_bytes": 0})
    _familia(cofre, sched, "viva", bin_bytes=1024, dft_bytes=10, ckpt_bytes=20)
    (Path(cofre) / "unit-rtx3090-27b-0-orfa.bin").write_bytes(b"o" * 128)
    (Path(cofre) / "unit-rtx3090-27b-0-orfa.bin.ckpt").write_bytes(b"o" * 4096)
    (Path(cofre) / "unit-rtx3090-27b-0-sumiu.bin.dft").write_bytes(b"o" * 64)

    assert sched.prune_orphan_snapshots(grace_s=0) == 2
    assert _files(cofre) == {"unit-rtx3090-27b-0-viva.bin",
                            "unit-rtx3090-27b-0-viva.bin.dft",
                            "unit-rtx3090-27b-0-viva.bin.ckpt"}
    # o residuo de fora nao foi tocado (a poda so' olha o cofre)
    assert (tmp_path / "unit-rtx3090-27b-0-outrasessao.bin").exists()
    assert (tmp_path / ".pool-owner.lock").exists()


def test_drop_snapshot_file_apaga_a_familia(cofre):
    from test_t2155_vault import _files, _make

    sched, _park, _clock, _cfg = _make(cofre, vault={"ttl_s": 0, "max_bytes": 0})
    _familia(cofre, sched, "s1", bin_bytes=1024, dft_bytes=10, ckpt_bytes=20)
    assert sched.drop_snapshot_file("unit-rtx3090-27b-0-s1.bin") is True
    assert _files(cofre) == set()
    # nome fora do namespace do cofre continua recusado
    assert sched.drop_snapshot_file("../../etc/passwd") is False


# ---------------------------------------------------------------------------
# 3. estimar: medido manda; modelo ganha folga (sidecars + tokens atrasado)
# ---------------------------------------------------------------------------


def _policy(**kw) -> VirtualSlotPolicy:
    return VirtualSlotPolicy(VirtSlotsCfg(enabled=True, **kw))


def test_reclaim_do_modelo_tem_folga_e_nunca_e_zero():
    p = _policy()
    # medido: o numero e' o dos arquivos (familia), sem folga nem chute
    assert p.reclaim_bytes(1234567, 99999, "35b") == 1234567
    # modelo: `kv_bytes` + 10% + 8 MiB (sidecars + registro atrasado)
    modelo = p.kv_bytes(16384, "35b")
    assert p.reclaim_bytes(0, 16384, "35b") == int(modelo * KV_RECLAIM_RESERVE) \
        + KV_RECLAIM_SIDECAR_BYTES
    # sessao sem token conhecido nao vira "reclaim zero" (o 27b nao tem termo fixo medido)
    assert p.reclaim_bytes(0, 0, "27b") == KV_RECLAIM_SIDECAR_BYTES
    assert p.reclaim_bytes(0, 0, "35b") == int(KV_BASE_BYTES_35B * KV_RECLAIM_RESERVE) \
        + KV_RECLAIM_SIDECAR_BYTES
    assert KV_BYTES_PER_TOKEN_27B > 0


# ---------------------------------------------------------------------------
# 4. fechar o teto no tamanho MEDIDO depois do save
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_cofre_fecha_o_teto_quando_o_snapshot_real_passa_a_estimativa(cofre,
                                                                            monkeypatch):
    """Estimativa passou o pre-check, o save real foi maior: o teto e' fechado no medido."""
    from test_t2155_vault import _make

    sched, _park, _clock, _cfg = _make(
        cofre, vault={"ttl_s": 0, "max_bytes": 0},
        virtual_slots={"enabled": True, "host_cap_bytes": 40 * MIB, "min_park_tokens": 0})
    assert sched.virt.enabled
    # 20 MiB de snapshot ocioso, de outra sessao (o LRU tem o que despejar)
    _familia(cofre, sched, "velha", bin_bytes=20 * MIB, age_s=500)

    board = _BoardStub("rtx3090-27b", "27b")
    sched._bind_slot_owner(board, 0, "vit", 64)     # residente, sem snapshot medido
    assert sched.virt.get("vit").state == "vram"

    async def park_de_mentira(backend, slot, session_id, model="", *, reason="",
                              need_bytes=0):
        """Save REAL de 31 MiB (o modelo do perfil diria ~8 MiB para 64 tokens)."""
        from pathlib import Path
        fname = f"unit-{backend}-{slot}-{session_id}.bin"
        (Path(cofre) / fname).write_bytes(b"v" * (30 * MIB))
        (Path(cofre) / (fname + ".ckpt")).write_bytes(b"c" * (1 * MIB))
        rec = sched.vault.ensure(session_id, "27b", now=sched.clock())
        rec.v4_snapshot = {"session_id": session_id, "filename": fname, "slot": slot,
                           "origin": backend, "tokens": 64}
        rec.v4_owner = session_id
        rec.v4_bytes = 30 * MIB
        rec.board = None
        rec.slot = None
        return True

    monkeypatch.setattr(sched, "_park_session", park_de_mentira)
    antes = sched.vault_bytes()
    assert antes == 20 * MIB

    await sched._park_slot_for(board, 0, "novo")

    # o teto foi fechado no tamanho MEDIDO (31 MiB <= 40 MiB), nao na estimativa (~8 MiB)
    assert sched.vault_bytes() <= 40 * MIB
    assert board.slot_sessions.get(0) is None        # o slot da vitima foi liberado
    assert sched.vault.get("velha").v4_snapshot is None   # o ocioso mais antigo pagou
    assert sched.vault.get("vit").v4_snapshot is not None  # a recem-estacionada fica
