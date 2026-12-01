"""S18 (RESTRUCTURE §4 onda 4) — um dono so' para os ARQUIVOS de snapshot.

O que a onda 4 existe para impedir: quatro escritores (handoff, contention, sessoes low,
cofre) com a propria regra de nome, sidecar, conta de bytes e folga de espaco. As copias
divergiram calado (o `.ckpt` fora da conta em 2026-10-10; a folga do tmpfs em dois numeros,
t2151/t2154). Este teste fixa:

1. **nomes** — um namespace por escritor, e o mesmo predicado de "nome seguro" para todos;
2. **familia** — principal + sidecars (`.ckpt`/`.dft`): conta, copia e prova de ausencia pela
   familia, nunca so' pelo `.bin`;
3. **espaco livre** — uma leitura (`free_bytes`) e uma folga unica resolvida por
   `min_free_bytes` (#7 da t2509): chave nova > `vault.min_free_bytes` > nome legado >
   default, com `0` desligando;
4. **privacidade** — um predicado (`persist_blocked`) para os dois chamadores;
5. **um dono so'** — nenhum modulo fora de `kv/snapshot.py` monta os nomes dos snapshots
   (AST: literais `sess-`, `pp-handoff-`, `pp35-`, `unit-`/`unit-cold-`). Um segundo dono
   volta a falhar aqui.
"""
from __future__ import annotations

import ast
import shutil
from collections import namedtuple
from pathlib import Path
from types import SimpleNamespace

import pytest

from pool_proxy.kv import snapshot as snaps

PKG = Path(__file__).resolve().parent.parent / "pool_proxy"
GIB = 1024 ** 3
_Usage = namedtuple("_Usage", "total used free")


# ---------------------------------------------------------------------------
# 1. nomes
# ---------------------------------------------------------------------------


def test_nomes_por_namespace_e_nome_seguro():
    sess = snaps.session_filename()
    hand = snaps.handoff_filename()
    swap = snaps.swap_filename()
    unit = snaps.unit_filename("amd-block-35b", 2)
    generation = "v1-0123456789abcdef0123456789abcdef"
    cold = snaps.cold_unit_filename(generation)

    assert sess.startswith("sess-") and len(sess) == len("sess-") + 32 + 4
    assert hand.startswith("pp-handoff-")
    assert swap.startswith("pp35-")
    assert unit.startswith("unit-amd-block-35b-2-") and unit.endswith(".bin")
    assert cold.startswith("unit-cold-")
    assert cold == "unit-cold-" + generation.replace("-", "")[:40] + ".bin"
    for name in (sess, hand, swap, unit, cold):
        assert snaps.is_safe_name(name), name
    # nomes diferentes a cada chamada (nunca reaproveitar o arquivo de outro turno)
    assert snaps.session_filename() != sess
    assert snaps.handoff_filename() != hand


def test_predicados_de_namespace_nao_se_confundem():
    assert snaps.is_session_name(snaps.session_filename())
    assert not snaps.is_session_name(snaps.handoff_filename())
    assert snaps.is_handoff_name(snaps.handoff_filename())
    assert not snaps.is_handoff_name("pp-handoff-xyz.bin")            # 32 hex obrigatorios
    assert snaps.is_handoff_name("pp-" + "a" * 32 + ".bin", legacy=True)
    assert not snaps.is_handoff_name("pp-" + "a" * 32 + ".bin")
    assert snaps.is_swap_name(snaps.swap_filename())
    assert snaps.is_unit_name(snaps.unit_filename("b", 0))
    # `unit-cold-*` e' do cofre (poda); o namespace `unit-` o aceita, o formato do
    # `SlotStateStore` (usado na poda por nome) tambem
    assert snaps.is_vault_snapshot_name(snaps.cold_unit_filename("x" * 8))
    # o cofre mantem a regra historica, mais larga (nomes sem `.bin` e com `unit-`)
    assert snaps.is_vault_snapshot_name("unit-qualquer")
    for bad in ("../unit-x.bin", "unit-x/y.bin", ".unit-x.bin", "", None):
        assert not snaps.is_vault_snapshot_name(bad)


# ---------------------------------------------------------------------------
# 2. familia (principal + sidecars)
# ---------------------------------------------------------------------------


def test_familia_conta_e_apaga_sidecars_juntos(tmp_path):
    base = snaps.session_filename()
    (tmp_path / base).write_bytes(b"a" * 100)
    (tmp_path / (base + ".ckpt")).write_bytes(b"c" * 30)
    (tmp_path / (base + ".dft")).write_bytes(b"d" * 7)
    (tmp_path / (base + "-outro")).write_bytes(b"x" * 99)     # nao e' sidecar

    nomes = sorted(p.name for p in snaps.family(tmp_path, base))
    assert nomes == sorted([base, base + ".ckpt", base + ".dft"])
    assert snaps.size(tmp_path, base) == 137
    assert snaps.size(tmp_path, "nao-existe.bin") == 0
    assert snaps.sidecar_marker(base) == base + "."
    assert snaps.base_name(base + ".ckpt") == base
    assert snaps.base_name(base) == base


def test_uso_real_do_namespace_inclui_sidecars(tmp_path):
    base = snaps.session_filename()
    (tmp_path / base).write_bytes(b"a" * 10)
    (tmp_path / (base + ".ckpt")).write_bytes(b"c" * 5)
    (tmp_path / snaps.handoff_filename()).write_bytes(b"h" * 50)
    assert snaps.usage_bytes(tmp_path, snaps.SESSION_PREFIX) == 15
    assert snaps.usage_bytes(tmp_path / "nao-existe", snaps.SESSION_PREFIX) == 0


# ---------------------------------------------------------------------------
# 3. espaco livre e a folga unica (#7)
# ---------------------------------------------------------------------------


def test_free_bytes_e_has_room(monkeypatch, tmp_path):
    assert snaps.free_bytes("") is None
    assert snaps.free_bytes(str(tmp_path / "sumiu")) is None

    monkeypatch.setattr(shutil, "disk_usage", lambda _d: _Usage(32 * GIB, 30 * GIB, 2 * GIB))
    assert snaps.free_bytes(tmp_path) == 2 * GIB
    assert snaps.has_room(tmp_path, need=1 * GIB, floor=1 * GIB) is True
    assert snaps.has_room(tmp_path, need=2 * GIB, floor=1 * GIB) is False
    monkeypatch.setattr(shutil, "disk_usage", lambda _d: (_ for _ in ()).throw(OSError("x")))
    assert snaps.has_room(tmp_path, need=0, floor=1) is None


def _settings(*, unified=0, vault=2 * GIB, low=2 * GIB):
    return SimpleNamespace(
        min_free_bytes=unified, low_session_min_free_bytes=low,
        units=SimpleNamespace(scheduler=SimpleNamespace(vault=SimpleNamespace(
            min_free_bytes=vault))))


def test_folga_unica_resolve_as_tres_chaves():
    assert snaps.min_free_bytes(_settings()) == (2 * GIB, "default")
    # a chave nova vence tudo
    assert snaps.min_free_bytes(_settings(unified=4 * GIB, vault=0, low=1)) == (4 * GIB, "settings")
    # `vault.min_free_bytes` diferente do default vence o nome legado (inclui 0 = desliga)
    assert snaps.min_free_bytes(_settings(vault=0)) == (0, "vault")
    assert snaps.min_free_bytes(_settings(vault=1 * GIB, low=8 * GIB)) == (1 * GIB, "vault")
    # nome legado vale quando o cofre esta no default
    assert snaps.min_free_bytes(_settings(low=4 * GIB)) == (4 * GIB, "low_session")
    # config viva da entrega (vault default, low = default): um numero, sem mudar valor
    assert snaps.min_free_bytes(_settings(vault=2 * GIB, low=2 * GIB)) == (2 * GIB, "default")


def test_config_nova_e_validada():
    from pool_proxy import config as cfgmod

    assert cfgmod.schema.Settings().min_free_bytes == 0        # 0 = nao declarado
    assert cfgmod.schema.VaultCfg().min_free_bytes == 2 * GIB   # compatibilidade
    assert cfgmod.schema.Settings().low_session_min_free_bytes == 2 * GIB
    with pytest.raises(ValueError, match="min_free_bytes"):
        cfgmod.from_dict({
            "models": ["local/pool"],
            "backends": [{"name": "b", "url": "http://127.0.0.1:1", "np": 1}],
            "settings": {"min_free_bytes": -1},
        })


# ---------------------------------------------------------------------------
# 4. privacidade
# ---------------------------------------------------------------------------


class _Privacy:
    def __init__(self, *, slot=False, session=False):
        self.slot_mark, self.session_mark = slot, session

    def slot(self, _backend, _slot):
        return self.slot_mark

    def session(self, _sid):
        return self.session_mark


def test_persist_blocked_um_predicado_para_os_dois_chamadores():
    app = SimpleNamespace(kv_privacy=_Privacy())
    assert snaps.persist_blocked(app, info=SimpleNamespace(no_kv_persist=False),
                                 sid="s", backend="b", slot=0) is False
    assert snaps.persist_blocked(app, info=SimpleNamespace(no_kv_persist=True),
                                 sid="s", backend="b", slot=0) is True
    assert snaps.persist_blocked(SimpleNamespace(kv_privacy=_Privacy(slot=True)),
                                 sid="s", backend="b", slot=0) is True
    assert snaps.persist_blocked(SimpleNamespace(kv_privacy=_Privacy(session=True)),
                                 sid="s", backend="b", slot=0) is True
    assert snaps.persist_blocked(SimpleNamespace(kv_privacy=None), sid="s") is False

    class _Boom:
        def slot(self, *_a):
            raise RuntimeError("privacidade ilegivel")

        def session(self, *_a):
            raise RuntimeError("privacidade ilegivel")

    assert snaps.persist_blocked(SimpleNamespace(kv_privacy=_Boom()),
                                 sid="s", backend="b", slot=0) is True


# ---------------------------------------------------------------------------
# 5. um dono so' para os nomes
# ---------------------------------------------------------------------------

_PREFIXOS = ("sess-", "pp-handoff-", "pp35-", "unit-cold-")


def _monta_nome(path: Path) -> list[str]:
    """Nomes de snapshot MONTADOS neste modulo (AST, sem importar).

    Flagra concatenacao (`"sess-" + uuid...`) e f-string (`f"unit-{backend}..."`). Uma
    comparacao/prefixo (`key.startswith("sess-")`, t1780/t2503 no tier) nao monta nome e
    nao conta: o tier inspeciona, nao escreve.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    out = []

    def prefix_const(node) -> str | None:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if node.value.startswith(_PREFIXOS) or node.value == "unit-":
                return node.value
        return None

    for node in ast.walk(tree):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            for side in (node.left, node.right):
                found = prefix_const(side)
                if found:
                    out.append(ast.unparse(node))
        elif isinstance(node, ast.JoinedStr):
            first = node.values[0] if node.values else None
            if prefix_const(first):
                out.append(ast.unparse(node))
    return out


def test_so_o_dono_monta_os_nomes_dos_snapshots():
    fora = {}
    for path in sorted(PKG.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        names = _monta_nome(path)
        if names:
            fora[path.relative_to(PKG).as_posix()] = names
    # Ninguem monta nome com literal: o dono usa as constantes (`SESSION_PREFIX` etc.), que
    # ficam num lugar so'. Um segundo dono volta a falhar aqui.
    assert fora == {}, fora


def test_os_escritores_usam_o_dono():
    """Cada escritor chama a funcao do dono (nao monta o nome a mao)."""
    esperado = {
        "sessions.py": "session_filename",
        "handoff.py": "handoff_filename",
        "routing/lowband.py": "handoff_filename",
        "swap35.py": "swap_filename",
        "units.py": "unit_filename",
        "vaultcold.py": "cold_unit_filename",
    }
    for rel, fn in esperado.items():
        fonte = (PKG / rel).read_text(encoding="utf-8")
        assert f"snaps.{fn}(" in fonte, f"{rel} nao usa snaps.{fn}()"
