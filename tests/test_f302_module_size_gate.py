"""F-302: size ceilings and explicit legacy ratchet for pool_proxy modules."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1] / "tools"
SPEC = importlib.util.spec_from_file_location("module_size_gate", TOOLS / "module_size_gate.py")
assert SPEC and SPEC.loader
module_size_gate = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module_size_gate)


def tree(tmp_path: Path, *, ratchet: dict | None = None) -> Path:
    (tmp_path / "pool_proxy").mkdir()
    (tmp_path / "tests").mkdir()
    document = {"schema": "module-size-ratchet/1", "modules": ratchet or {}}
    (tmp_path / "tests/module-size-ratchet.json").write_text(
        json.dumps(document), encoding="utf-8")
    return tmp_path


def test_modulo_dentro_do_teto_passa(tmp_path: Path):
    root = tree(tmp_path)
    (root / "pool_proxy/small.py").write_text("x = 1\n", encoding="utf-8")
    result = module_size_gate.check_module_sizes(root)
    assert result["ok"] and result["rc"] == 0


def test_modulo_novo_acima_do_teto_reprova_com_diagnostico(tmp_path: Path):
    root = tree(tmp_path)
    # write_bytes: `write_text` troca \n por CRLF no Windows (7007 bytes) e deixa LF no CT
    # (6006 bytes); o guarda le bytes, entao o teto/teste nao pode depender da plataforma.
    (root / "pool_proxy/new.py").write_bytes(b"x = 1\n" * 1001)
    result = module_size_gate.check_module_sizes(root)
    assert result["rc"] == 10
    assert result["violations"] == [{"file": "new.py", "lines": 1001, "line_limit": 1000,
                                    "bytes": 6006, "byte_limit": 65536}]
    message = module_size_gate.format_result(result)
    assert "pool_proxy/new.py" in message and "1001 linhas (teto 1000)" in message


def test_modulo_legado_no_ratchet_passa(tmp_path: Path):
    root = tree(tmp_path, ratchet={"legacy.py": {"lines": 1001, "bytes": 7007}})
    (root / "pool_proxy/legacy.py").write_text("x = 1\n" * 1001, encoding="utf-8")
    result = module_size_gate.check_module_sizes(root)
    assert result["ok"] and result["rc"] == 0


def test_crescimento_de_legado_acima_do_ratchet_reprova(tmp_path: Path):
    root = tree(tmp_path, ratchet={"legacy.py": {"lines": 1001, "bytes": 6006}})
    (root / "pool_proxy/legacy.py").write_text("x = 1\n" * 1002, encoding="utf-8")
    result = module_size_gate.check_module_sizes(root)
    assert result["rc"] == 10
    assert result["violations"][0]["line_limit"] == 1001


def test_ratchet_ausente_e_inconclusivo_fail_closed(tmp_path: Path):
    (tmp_path / "pool_proxy").mkdir()
    result = module_size_gate.check_module_sizes(tmp_path)
    assert result["rc"] == 12 and not result["ok"]
