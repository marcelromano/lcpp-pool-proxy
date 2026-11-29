"""Wire-state compatibility. Configuration still proves GGUF/KV portability.

Never cache discovery across an operation: a router parent can survive child restarts.
Missing announcements mean legacy v2; malformed/conflicting ones fail closed.

F-055/t2405: alem de `family`/`kv_layout`/`state_version`, o engine publica o identificador
derivado do layout do estado serializado (`state_layout`, "ss-<16 hex>") e o repete como sufixo
de `kv_layout` (`upstream-v1.0.0-rotation+ss-...`). A restore so e pedida quando o identificador
do blob e igual ao do engine; `check_layout()` da o motivo (`state_layout_mismatch` /
`state_layout_unknown`) antes de qualquer POST ao engine. O `kv_layout` base (prefixo antes do
'+') continua sendo o que a configuracao compara.

t2415: a versao nativa do container deixou de ser um numero unico na configuracao. O fork passou a
publicar `state_version 5` (cabecalho do blob com o identificador de layout) e o pool exigia
`state_version: 4`, entao TODA restore era recusada. `state_versions_aceitos` e uma lista
(`[4, 5]` na janela de transicao) e `check_version()` compara o blob com o engine com motivo
explicito (`state_version_mismatch(blob=4,engine=5)`), como ja se fazia com o layout.
"""
import hashlib
import json
from collections.abc import Mapping


class StateContractError(ValueError):
    pass


LEGACY = {"family": "fork-v2", "kv_layout": "fork-v2", "state_version": 2,
          "read_versions": [2], "write_versions": [2], "contract": "legacy-v2"}

#: campo explicito com o identificador derivado do layout do estado (t2405/F-055)
LAYOUT_KEY = "state_layout"
#: versao nativa do container de estado (o parser do engine compara antes de tocar no blob)
VERSION_KEY = "state_version"
#: descritor canonico que gerou o identificador (auditoria; o pool so compara o id)
LAYOUT_DESC_KEY = "state_layout_descriptor"


def base_layout(kv_layout) -> str:
    """`upstream-v1.0.0-rotation+ss-<hex>` -> `upstream-v1.0.0-rotation`."""
    return str(kv_layout or "").split("+", 1)[0].strip()


def layout_of(contract) -> str:
    """Identificador de layout de um contrato/entrada de blob ("" se nao anunciado)."""
    c = contract if isinstance(contract, Mapping) else {}
    explicit = c.get(LAYOUT_KEY)
    if isinstance(explicit, str) and explicit:
        return explicit.strip()
    kv = c.get("kv_layout")
    if isinstance(kv, str) and "+" in kv:
        return kv.split("+", 1)[1].strip()
    return ""


def check_layout(blob, engine, *, allow_legacy: bool = False) -> tuple[bool, str]:
    """Compara o identificador do BLOB com o do ENGINE antes de tentar a restore (F-055).

    Devolve ``(ok, motivo)``:

    * ``(True, "")``    -- identificadores iguais, ou engine antigo que nao publica id (nada a
      comparar: o comportamento volta a ser o de antes da t2405);
    * ``(False, "state_layout_mismatch")`` -- os dois lados anunciam ids diferentes: a restore
      falharia no engine (o incidente `mismatched layer count` da t2391) e nao deve ser tentada;
    * ``(False, "state_layout_unknown")``  -- blob legado (sem id) contra engine que publica id:
      a procedencia do blob nao pode ser provada. Default refusa; `allow_legacy` (config
      `state_layout_legacy_refuse: false`) deixa tentar uma vez, com o engine como rede.
    """
    want, have = layout_of(blob), layout_of(engine)
    if not have:
        return True, ""
    if not want:
        return (True, "") if allow_legacy else (False, "state_layout_unknown")
    if want != have:
        return False, "state_layout_mismatch"
    return True, ""


def version_of(contract) -> int | None:
    """Versao nativa anunciada por um contrato/entrada de blob (None se nao anunciada)."""
    c = contract if isinstance(contract, Mapping) else {}
    version = c.get(VERSION_KEY)
    return version if type(version) is int else None


def check_version(blob, engine) -> tuple[bool, str]:
    """Compara a versao nativa do BLOB com a do ENGINE antes de tentar a restore (t2415).

    Devolve ``(ok, motivo)``:

    * ``(True, "")`` -- versoes iguais, ou alguma das pontas sem versao declarada (nada a
      comparar: o comportamento volta a ser o de antes desta checagem);
    * ``(False, "state_version_mismatch(blob=<b>,engine=<e>)")`` -- o loader do engine recusaria
      o blob (`state version mismatch (blob 4 != engine 5)`); a restore nao deve nem ser pedida.
      O motivo viaja em `X-Pool-Reason` (sem espacos: e um header).
    """
    want, have = version_of(blob), version_of(engine)
    if want is None or have is None:
        return True, ""
    if want != have:
        return False, f"state_version_mismatch(blob={want},engine={have})"
    return True, ""


def accepted_versions(cfg, *, product_cfg=None) -> tuple[int, ...]:
    """Versoes de estado aceitas pela configuracao (t2415).

    `state_versions_aceitos` e uma LISTA (ex.: `[4, 5]` na janela de transicao de um fork que
    passou a publicar `state_version 5`); vazia/ausente, vale a versao nativa declarada em
    `state_version` -- a config antiga continua valendo sem edicao e sem mudar de semantica.
    `product_cfg` (bloco `per_product`) tem precedencia quando declara a sua propria lista.
    """
    def _list(source):
        raw = getattr(source, "state_versions_aceitos", None) if source is not None else None
        out: list[int] = []
        for value in raw or ():
            if type(value) is int and value >= 1 and value not in out:
                out.append(value)
        return out

    out = _list(product_cfg) or _list(cfg)
    if out:
        return tuple(out)
    declared = getattr(product_cfg if product_cfg is not None else cfg, VERSION_KEY, None)
    if type(declared) is not int or declared < 1:
        declared = getattr(cfg, VERSION_KEY, None) if cfg is not None else None
    return (declared,) if type(declared) is int and declared >= 1 else ()


def normalize(value):
    if value is None:
        return dict(LEGACY, **{LAYOUT_KEY: "", LAYOUT_DESC_KEY: ""})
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
    layout = value.get(LAYOUT_KEY)
    # "" = nao anunciado (normalize e idempotente: o proprio contrato normalizado pode voltar)
    if layout is not None and not isinstance(layout, str):
        raise StateContractError("invalid state layout identity")
    out = {k: value[k] for k in LEGACY}
    out[LAYOUT_KEY] = layout or ""
    out[LAYOUT_DESC_KEY] = str(value.get(LAYOUT_DESC_KEY) or "")
    return out


def select(source, target, *, allow_legacy_layout: bool = False):
    source, target = normalize(source), normalize(target)
    if source["family"] != target["family"]:
        return None
    # o `kv_layout` base e o que a configuracao conhece; o identificador derivado e comparado
    # separadamente (t2405) para o motivo ficar explicito em `check_layout()`.
    if base_layout(source["kv_layout"]) != base_layout(target["kv_layout"]):
        return None
    if not check_layout(source, target, allow_legacy=allow_legacy_layout)[0]:
        return None
    common = set(source["write_versions"]) & set(target["read_versions"])
    # Writers currently expose only their native encoding, no format selector.
    native = source["state_version"]
    return native if native in common else None


def contract_accepted(required, have, versions) -> bool:
    """O contrato `have` e um dos aceitos? (`family`, `kv_layout` base e versao na lista)

    `required`/`have` sao o NUCLEO ja reduzido pelo chamador (`family`/`kv_layout`/
    `state_version`/listas de leitura-escrita), nao o contrato cru: por isso aqui nao se chama
    `normalize()`. `versions` vem de `accepted_versions()`; vazio volta a ser a igualdade exata
    de antes desta tarefa. A negociacao fina de leitura/escrita continua em `select()`.
    """
    a = required if isinstance(required, Mapping) else {}
    b = have if isinstance(have, Mapping) else {}
    if not versions:
        return dict(b) == dict(a)
    return (str(b.get("family") or "") == str(a.get("family") or "")
            and base_layout(b.get("kv_layout")) == base_layout(a.get("kv_layout"))
            and version_of(b) in versions)


def namespace(contract):
    c = normalize(contract)
    if all(c[k] == v for k, v in LEGACY.items()):
        return "v2"
    # Revision is audit-only; compatible platform revisions share an index space.
    wire = {k: c[k] for k in ("family", "kv_layout", "state_version")}
    return "v%d-%s" % (c["state_version"], hashlib.sha256(json.dumps(wire, sort_keys=True).encode()).hexdigest()[:16])


async def discover(request, client=None, *, observe=None):
    """`/props` + capability autenticados. `observe(method, path, exc)` (t2420) ve' cada
    falha ANTES de virar excecao: e' o gancho de atribuicao do 401 no cliente (a descoberta
    em si segue fail-closed igual). Observador que estoura nunca muda o fluxo."""

    async def call(method, path, body=None):
        try:
            return await request(method, path, body)
        except Exception as exc:      # noqa: BLE001 - so diagnostico; a excecao original sobe
            if observe is not None:
                try:
                    observe(method, path, exc)
                except Exception:     # noqa: BLE001 - log de atribuicao nao derruba descoberta
                    pass
            raise

    props = await call("GET", "/props", None)
    cap = await (client._get_capability(call) if client else call("GET", "/slot-operations", None))
    if not isinstance(props, dict) or not isinstance(cap, dict) or not cap.get("engine_epoch"):
        raise StateContractError("state discovery lacks authenticated child epoch")
    a, b = props.get("state_contract"), cap.get("state_contract")
    if a is not None and b is not None and normalize(a) != normalize(b):
        raise StateContractError("props/capability state contract disagreement")
    return {"state_contract": normalize(b if b is not None else a),
            "engine_epoch": cap["engine_epoch"], "engine_id": cap.get("engine_id")}
