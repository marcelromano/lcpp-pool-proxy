"""Wire-state compatibility. Configuration still proves GGUF/KV portability.

Never cache discovery across an operation: a router parent can survive child restarts.
Missing announcements mean legacy v2; malformed/conflicting ones fail closed.
"""
import hashlib
import json


class StateContractError(ValueError):
    pass


LEGACY = {"family": "fork-v2", "kv_layout": "fork-v2", "state_version": 2,
          "read_versions": [2], "write_versions": [2], "contract": "legacy-v2"}


def normalize(value):
    if value is None:
        return dict(LEGACY)
    if not isinstance(value, dict):
        raise StateContractError("malformed state contract")
    for key in ("family", "kv_layout", "contract"):
        if not isinstance(value.get(key), str) or not value[key]:
            raise StateContractError("missing state contract identity")
    if type(value.get("state_version")) is not int:
        raise StateContractError("missing native state version")
    for key in ("read_versions", "write_versions"):
        versions = value.get(key)
        if not isinstance(versions, list) or not versions or any(type(v) is not int or v < 1 for v in versions):
            raise StateContractError("invalid state versions")
    return {k: value[k] for k in LEGACY}


def select(source, target):
    source, target = normalize(source), normalize(target)
    if any(source[k] != target[k] for k in ("family", "kv_layout")):
        return None
    common = set(source["write_versions"]) & set(target["read_versions"])
    # Writers currently expose only their native encoding, no format selector.
    native = source["state_version"]
    return native if native in common else None


def namespace(contract):
    c = normalize(contract)
    if c == LEGACY:
        return "v2"
    # Revision is audit-only; compatible platform revisions share an index space.
    wire = {k: c[k] for k in ("family", "kv_layout", "state_version")}
    return "v%d-%s" % (c["state_version"], hashlib.sha256(json.dumps(wire, sort_keys=True).encode()).hexdigest()[:16])


async def discover(request, client=None):
    props = await request("GET", "/props", None)
    cap = await (client._get_capability(request) if client else request("GET", "/slot-operations", None))
    if not isinstance(props, dict) or not isinstance(cap, dict) or not cap.get("engine_epoch"):
        raise StateContractError("state discovery lacks authenticated child epoch")
    a, b = props.get("state_contract"), cap.get("state_contract")
    if a is not None and b is not None and normalize(a) != normalize(b):
        raise StateContractError("props/capability state contract disagreement")
    return {"state_contract": normalize(b if b is not None else a),
            "engine_epoch": cap["engine_epoch"], "engine_id": cap.get("engine_id")}
