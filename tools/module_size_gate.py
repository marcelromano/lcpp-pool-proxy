#!/usr/bin/env python3
"""Fail-closed guard for Python module size in ``pool_proxy/`` (F-302).

New modules are limited to 1,000 lines and 64 KiB. Existing modules above either
limit have an explicit, versioned ratchet in tests/module-size-ratchet.json; they
may be refactored or stay unchanged, but may not grow past their recorded size.
"""
from __future__ import annotations

import json
from pathlib import Path

MAX_LINES = 1_000
MAX_BYTES = 64 * 1024


def check_module_sizes(root: str | Path) -> dict:
    """Return ``{ok, rc, violations, error}``; absent/broken inputs are inconclusive."""
    root = Path(root)
    package = root / "pool_proxy"
    ratchet_path = root / "tests" / "module-size-ratchet.json"
    try:
        if not package.is_dir():
            raise OSError(f"diretorio pool_proxy ausente: {package}")
        ratchet = json.loads(ratchet_path.read_text(encoding="utf-8"))
        if (not isinstance(ratchet, dict) or ratchet.get("schema") != "module-size-ratchet/1"
                or not isinstance(ratchet.get("modules"), dict)):
            raise ValueError("schema/shape do ratchet invalido")
        entries = ratchet["modules"]
        violations: list[dict] = []
        found: set[str] = set()
        for path in sorted(package.rglob("*.py")):
            rel = path.relative_to(package).as_posix()
            data = path.read_bytes()
            lines = len(data.splitlines())
            found.add(rel)
            limits = entries.get(rel, {"lines": MAX_LINES, "bytes": MAX_BYTES})
            if (not isinstance(limits, dict) or type(limits.get("lines")) is not int
                    or type(limits.get("bytes")) is not int
                    or limits["lines"] < 0 or limits["bytes"] < 0):
                raise ValueError(f"entrada de ratchet invalida: {rel}")
            if lines > limits["lines"] or len(data) > limits["bytes"]:
                violations.append({"file": rel, "lines": lines, "line_limit": limits["lines"],
                                   "bytes": len(data), "byte_limit": limits["bytes"]})
        vanished = sorted(set(entries) - found)
        if vanished:
            raise ValueError("ratchet aponta para módulos inexistentes: " + ", ".join(vanished))
        return {"ok": not violations, "rc": 0 if not violations else 10,
                "violations": violations, "error": ""}
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
        return {"ok": False, "rc": 12, "violations": [],
                "error": f"guarda de tamanho inconclusiva: {exc}"}


def format_result(result: dict) -> str:
    if result["rc"] == 0:
        return "module-size: verde (pool_proxy/; teto 1000 linhas / 65536 bytes)"
    if result["rc"] == 12:
        return result["error"]
    lines = ["PREDEPLOY-GATE VERMELHO — módulos acima do teto/ratchet; divida o módulo ou reduza-o:"]
    for item in result["violations"]:
        lines.append(f"  - pool_proxy/{item['file']}: {item['lines']} linhas (teto {item['line_limit']}), "
                     f"{item['bytes']} bytes (teto {item['byte_limit']})")
    return "\n".join(lines)
