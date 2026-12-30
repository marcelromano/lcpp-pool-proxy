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

t2597: a comparacao passou a ser SIMETRICA e a olhar a proveniencia dos BYTES. O sentido que a
t2405 deixava passar -- blob com identificador contra engine que nao publica nenhum (build
legado) -- e' justamente o que a t2595 mediu: o endpoint lacrado limpa o slot antes de o leitor
nativo recusar, entao a restore nao pode nem ser pedida. As identidades tem tres estados
(`TAG`/`LEGACY`/`UNKNOWN`):

* `TAG`     -- `state_layout` anunciado (contrato do engine no save, metadado do blob ou o hash
  do proprio cabecalho, `kv/state_header.py`);
* `LEGACY`  -- a ponta declara o container v4 SEM discriminante (engine antiga, blob v4 legado);
* `UNKNOWN` -- nao ha' com o que provar (metadado ausente e cabecalho ilegivel/desconhecido).

Sao cold miss: tags diferentes, tag contra legado (os dois sentidos) e proveniencia desconhecida
contra um engine que publica tag. `allow_legacy` (`state_layout_legacy_refuse: false`) so' abre a
janela de rollout do sentido BLOB sem id x engine com id -- ele nunca autoriza mandar um blob
com tag para um motor legado.
"""
import hashlib
import json
import re
from collections.abc import Mapping

from .engine import PROPS
from . import strata as strata_rules


class StateContractError(ValueError):
    pass


LEGACY = {"family": "fork-v2", "kv_layout": "fork-v2", "state_version": 2,
          "read_versions": [2], "write_versions": [2], "contract": "legacy-v2"}

#: campo explicito com o identificador derivado do layout do estado (t2405/F-055)
LAYOUT_KEY = "state_layout"
#: versao nativa do container de estado (o parser do engine compara antes de tocar no blob)
VERSION_KEY = "state_version"
#: descritor canonico que gerou o identificador (auditoria e gate de handoff)
LAYOUT_DESC_KEY = "state_layout_descriptor"
#: campos opcionais do contrato STRSESS (strata-hetero-dev#72)
STATE_PROPS_FIELDS = ("handoff_state_format", "portable_layout", "kv_type",
                      "model_digest", "tokenizer_digest", "layer_split", "backend")
_OPTIONAL_STR_KEYS = ("handoff_state_format", "kv_type", "model_digest",
                      "tokenizer_digest", "backend")

#: t2916: campos do descritor que precisam ser IGUAIS entre as duas pontas do handoff. O
#: identificador `ss-<hex>` ja' cobre tudo isso (e' o hash do descritor), mas ele so' existe quando
#: as duas pontas publicam tag: com `handoff_require_descriptor` a comparacao e' por CAMPO, entao a
#: recusa diz QUAL folha divergiu (`rs_seq`, `kv_unified`, os tipos de KV por camada...). E' o que
#: separa "o par nao carrega o mesmo perfil especulativo" de "os dois lados sao legados".
# Legacy descriptors keep their geometry checks; portable engines publish only
# the sequence format, in a distinct fingerprint namespace.
DESC_CORE_KEYS = ("arch", "kv_unified", "n_seq_max", "rs_seq", "rs_replay", "seq_scope")
_PAR_DESC = re.compile(r"(?<![\w:])([a-z_]+)=([^;,}]+)")
_PAR_KV_LAYER = re.compile(r"(l\d+):k=([^,/]+)/[\d]+,v=(?:([^,;/]+)/[\d]+|undefined)")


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


#: identidades de layout (t2597) -- `TAG` tem id, `LEGACY` dispensa, `UNKNOWN` nao prova
TAG = "tag"
LEGACY_KIND = "legacy"
UNKNOWN = "unknown"


def layout_identity(value) -> tuple[str, str]:
    """Identidade de layout de UMA ponta: ``(kind, id)`` -- sem I/O (t2597).

    Aceita o contrato do engine (``state_contract`` normalizado) **ou** uma entrada de blob
    (`{state_layout, state_contract, ...}`): o campo explicito vence, depois o sufixo de
    `kv_layout`, depois o contrato aninhado. Um contrato que declara `state_version`/`family`
    sem identificador e' ``LEGACY`` (a ponta afirmou que nao ha' discriminante); um valor
    ausente/ilegivel e' ``UNKNOWN`` (nao ha' afirmacao nenhuma a comparar).
    """
    if not isinstance(value, Mapping):
        return UNKNOWN, ""
    explicit = layout_of(value)
    if explicit:
        return TAG, explicit
    nested = value.get("state_contract")
    if isinstance(nested, Mapping):
        inner = layout_identity(nested)
        if inner[0] != UNKNOWN:
            return inner
    if any(key in value for key in (VERSION_KEY, "family", "kv_layout", "contract")):
        return LEGACY_KIND, ""
    return UNKNOWN, ""


def blob_identity(entry, header=None) -> tuple[str, str]:
    """Identidade do BLOB: metadado do pool x cabecalho dos bytes (t2597).

    O cabecalho (`kv/state_header.probe`) e' a verdade dos BYTES e vence o metadado quando os
    dois discordam: um blob replay gravado por uma build que ainda nao anunciava o
    identificador tem metadado "sem tag", e era exatamente esse que a comparacao antiga
    deixaria ir para um engine legado. Metadado e bytes discordando = ``UNKNOWN`` (nao da'
    para provar), e proveniencia desconhecida e' cold miss contra quem publica tag.
    """
    meta = layout_identity(entry)
    kind = getattr(header, "kind", None)
    layout = str(getattr(header, "layout", "") or "")
    if header is None or kind in (None, UNKNOWN):
        return meta                       # so' o metadado fala: usa o que ele disser
    if kind == LEGACY_KIND:
        return (LEGACY_KIND, "") if meta[0] != TAG else (UNKNOWN, "")
    if not layout:
        return UNKNOWN, ""            # tag sem id no cabecalho: nao identifica geometria
    if meta[0] == TAG and meta[1] != layout:
        return UNKNOWN, ""
    return TAG, layout


def compare_layout(blob, target, *, allow_legacy: bool = False) -> tuple[bool, str]:
    """Compara duas IDENTIDADES de layout (blob x engine) antes do POST (t2597).

    Devolve ``(ok, motivo)``:

    * ``(True, "")`` -- dois legados (nada a provar, comportamento pre-t2405) ou a mesma tag;
    * ``(False, "state_layout_mismatch")`` -- tags diferentes, ou uma ponta tem tag e a outra
      declara o envelope sem discriminante (os dois sentidos). O engine legado limpa o slot
      antes de chamar o leitor nativo, entao esse POST nunca e' gratuito;
    * ``(False, "state_layout_unknown")`` -- o blob nao prova o layout (metadado ausente e
      cabecalho ilegivel) contra um engine com tag. `allow_legacy` abre esse caso (janela de
      rollout, engine como rede de seguranca).

    Blob de proveniencia desconhecida contra engine legado continua permitido: sem tag em
    nenhuma das pontas nao ha' o que comparar (e' o comportamento pre-t2405, que a t2595 nao
    mediu em risco -- o dano medido esta' no sentido do blob marcado).
    """
    bkind, bid = blob
    tkind, tid = target
    if tkind == UNKNOWN:
        # engine sem identidade legivel: nao e' prova de compatibilidade nem de recusa
        return False, "state_layout_unknown"
    if bkind == UNKNOWN:
        if tkind == LEGACY_KIND:
            return True, ""                   # nada a comparar (sem tag em nenhuma ponta)
        return False, "state_layout_unknown"
    if bkind == LEGACY_KIND and tkind == LEGACY_KIND:
        return True, ""
    if bkind == TAG and tkind == TAG:
        return (True, "") if bid == tid else (False, "state_layout_mismatch")
    if tkind == TAG:                      # blob legado x engine com tag
        return (True, "") if allow_legacy else (False, "state_layout_unknown")
    # blob com tag x engine legado: fora da janela de rollout, nunca
    return False, "state_layout_mismatch"


def check_layout(blob, engine, *, allow_legacy: bool = False, header=None,
                 identity=None) -> tuple[bool, str]:
    """Compara o layout do BLOB com o do ENGINE antes de tentar a restore (F-055/t2597).

    `blob` e' o metadado (contrato do engine no save, contrato normalizado ou entrada de blob);
    `identity` permite passar a identidade ja' resolvida (inclusive a do cabecalho, via
    `blob_identity(entry, header)`); `header` faz essa resolucao aqui. Sem nenhum dos dois o
    metadado manda -- o comportamento de quem so' tem o contrato.
    """
    if (strata_rules.is_strsess(blob) and strata_rules.is_strsess(engine)
            and (strata_rules.is_portable(blob) or strata_rules.is_portable(engine))):
        cross = strata_rules.strsess_cross_allowed(blob, engine)
        if cross is True:
            return True, ""
        why = strata_rules.portable_field_mismatch(blob, engine)
        return False, f"strata_portable_{why}_mismatch"
    if identity is None:
        identity = blob_identity(blob, header) if header is not None else layout_identity(blob)
    return compare_layout(identity, layout_identity(engine), allow_legacy=allow_legacy)


def version_of(contract) -> int | None:
    """Versao nativa anunciada por um contrato/entrada de blob (None se nao anunciada)."""
    c = contract if isinstance(contract, Mapping) else {}
    version = c.get(VERSION_KEY)
    return version if type(version) is int else None


def descriptor_of(contract) -> str:
    """Descritor canonico do layout publicado pela engine ("" se ela nao publica).

    O descritor mora em `state_contract.state_layout_descriptor` (t2405) ou, para uma entrada de
    blob, dentro do contrato aninhado. E' o descritor que gerou o identificador
    `ss-<hex>`: inclui a geometria em engines antigas; com `seq_scope=portable`,
    descreve somente o formato de uma sequencia.
    """
    c = contract if isinstance(contract, Mapping) else {}
    desc = c.get(LAYOUT_DESC_KEY)
    if isinstance(desc, str) and desc.strip():
        return desc.strip()
    nested = c.get("state_contract")
    if isinstance(nested, Mapping):
        inner = nested.get(LAYOUT_DESC_KEY)
        if isinstance(inner, str) and inner.strip():
            return inner.strip()
    return ""


def descriptor_fields(contract) -> dict[str, str]:
    """Campos COMPARAVEIS do descritor, sem I/O (t2916).

    Devolve `{campo: valor}` para os `DESC_CORE_KEYS` (multi-valor vira lista ordenada separada
    por `,`: `n_seq_max` aparece no bloco `kv` e no `rec`) mais `kv_layers`, a assinatura dos
    pares de tipo de KV por camada (`l3:q8_0/q4_0,...`) -- e' ela que denuncia um par com o mesmo
    `kv_unified` e KV trocado. Descritor ausente/ilegivel devolve `{}` (quem chama decide se
    ausencia e' recusa).
    """
    desc = descriptor_of(contract)
    if not desc:
        return {}
    multi: dict[str, set[str]] = {}
    for chave, valor in _PAR_DESC.findall(desc):
        if chave in DESC_CORE_KEYS:
            multi.setdefault(chave, set()).add(valor.strip())
    campos = {k: ",".join(sorted(v)) for k, v in multi.items()}
    camadas = _PAR_KV_LAYER.findall(desc)
    if camadas:
        campos["kv_layers"] = ",".join(sorted({f"{i}:{k}/{v}" for i, k, v in camadas}))
    return campos


def compare_descriptor(source, target, *, required: bool = False) -> tuple[bool, str]:
    """Compara o DESCRITOR das duas pontas antes do save/POST (t2916).

    * ``(True, "")`` -- os campos comparaveis batem (ou nenhuma das pontas publica descritor e
      `required=False`, que e' o comportamento anterior);
    * ``(False, "state_layout_descriptor_unknown(origem|destino)")`` -- `required=True` e uma das
      pontas nao publica o descritor: sem ele nao ha' como provar que o perfil especulativo e a
      geometria do KV sao os mesmos, e o resto do gate (`state_layout`) ja' aceita LEGACY;
    * ``(False, "state_layout_descriptor_mismatch(<campo>:<origem>!=<destino>)")`` -- a folha
      divergiu. O motivo viaja em `X-Pool-Reason` e nao tem espacos.
    """
    a, b = descriptor_fields(source), descriptor_fields(target)
    if not a or not b:
        if not required:
            return True, ""
        lado = "origem" if not a else "destino"
        return False, f"state_layout_descriptor_unknown({lado})"
    for campo in sorted(set(a) | set(b)):
        va, vb = a.get(campo, ""), b.get(campo, "")
        if va != vb:
            return False, f"state_layout_descriptor_mismatch({campo}:{va or '-'}!={vb or '-'})"
    # For the portable contract every byte of the canonical descriptor is a
    # format field. Catch differences outside the diagnostic subset (row
    # sizes, rotations, section order, etc.), independently of the layout ID.
    if a.get("seq_scope") == "portable" and descriptor_of(source) != descriptor_of(target):
        return False, "state_layout_descriptor_mismatch(seq_format)"
    return True, ""


def check_version(blob, engine) -> tuple[bool, str]:
    """Compara a versao nativa do BLOB com a do ENGINE antes de tentar a restore (t2415).

    Devolve ``(ok, motivo)``:

    * ``(True, "")`` -- versoes iguais, ou alguma das pontas sem versao declarada (nada a
      comparar: o comportamento volta a ser o de antes desta checagem);
    * ``(False, "state_version_mismatch(blob=<b>,engine=<e>)")`` -- o loader do engine recusaria
      o blob (`state version mismatch (blob 4 != engine 5)`); a restore nao deve nem ser pedida.
      O motivo viaja em `X-Pool-Reason` (sem espacos: e um header).
    """
    if strata_rules.is_strsess(blob) and strata_rules.is_strsess(engine):
        if strata_rules.strsess_version_ok(blob, engine):
            return True, ""
        want, have = version_of(blob), version_of(engine)
        return False, f"state_version_mismatch(blob={want},engine={have})"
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
    for key in _OPTIONAL_STR_KEYS:
        val = value.get(key)
        if val is not None and not isinstance(val, str):
            raise StateContractError(f"invalid {key}")
    if "portable_layout" in value and value["portable_layout"] is not None \
            and type(value["portable_layout"]) is not bool:
        raise StateContractError("invalid portable_layout")
    out = {k: value[k] for k in LEGACY}
    out[LAYOUT_KEY] = layout or ""
    out[LAYOUT_DESC_KEY] = str(value.get(LAYOUT_DESC_KEY) or "")
    for key in _OPTIONAL_STR_KEYS:
        out[key] = value.get(key) or ""
    out["portable_layout"] = value.get("portable_layout") is True
    out["layer_split"] = value.get("layer_split")
    return out


def select(source, target, *, allow_legacy_layout: bool = False, identity=None):
    source, target = normalize(source), normalize(target)
    if strata_rules.is_strsess(source) and strata_rules.is_strsess(target):
        if not strata_rules.strsess_version_ok(source, target):
            return None
        cross = strata_rules.strsess_cross_allowed(source, target)
        if cross is True:
            return source["state_version"]
        if strata_rules.is_portable(source) or strata_rules.is_portable(target):
            return None
        if any(source.get(key) != target.get(key) for key in ("backend", "layer_split")):
            return None
    if source["family"] != target["family"]:
        return None
    # o `kv_layout` base e o que a configuracao conhece; o identificador derivado e comparado
    # separadamente (t2405/t2597) para o motivo ficar explicito em `check_layout()`.
    if base_layout(source["kv_layout"]) != base_layout(target["kv_layout"]):
        return None
    # `identity` permite usar a identidade do BLOB ja' resolvida (metadado + cabecalho);
    # sem ela vale o proprio `source`, como antes.
    blob = identity if identity is not None else layout_identity(source)
    if not compare_layout(blob, layout_identity(target), allow_legacy=allow_legacy_layout)[0]:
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


async def discover(request, client=None, *, observe=None, require_published: bool = False):
    """`/props` + capability autenticados. `observe(method, path, exc)` (t2420) ve' cada
    falha ANTES de virar excecao: e' o gancho de atribuicao do 401 no cliente (a descoberta
    em si segue fail-closed igual). Observador que estoura nunca muda o fluxo.

    `require_published=True` (opt-in Strata) exige `state_contract` nas DUAS respostas;
    ausente/vazio recusa em vez de cair em LEGACY."""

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

    props = await call("GET", PROPS, None)
    cap = await (client._get_capability(call) if client else call("GET", "/slot-operations", None))
    if not isinstance(props, dict) or not isinstance(cap, dict) or not cap.get("engine_epoch"):
        raise StateContractError("state discovery lacks authenticated child epoch")
    a, b = props.get("state_contract"), cap.get("state_contract")
    def _with_props(contract):
        if not isinstance(contract, dict) or not isinstance(props, dict):
            return contract
        out = dict(contract)
        for key in STATE_PROPS_FIELDS:
            if key not in props:
                continue
            if key == "backend" and not (strata_rules.is_strsess(out)
                                         or "handoff_state_format" in props):
                continue
            if key in out and out[key] != props[key]:
                raise StateContractError(f"props/state_contract disagreement on {key}")
            out.setdefault(key, props[key])
        return out
    a, b = _with_props(a), _with_props(b)
    if require_published and (a is None or b is None):
        raise StateContractError("state contract not published in /props and /slot-operations")
    if a is not None and b is not None and normalize(a) != normalize(b):
        raise StateContractError("props/capability state contract disagreement")
    return {"state_contract": normalize(b if b is not None else a),
            "engine_epoch": cap["engine_epoch"], "engine_id": cap.get("engine_id"),
            # t2616/C10: o `/props` CRU vai junto. A identidade do handoff (`model_path`,
            # ctx/slot real, `n_slots`) tem de vir da engine e nao so' da config — duas copias
            # do mesmo GGUF em paths diferentes (ou dois quants de forma identica) passavam no
            # gate e o restore carregava KV alheio. Quem nao usa o campo ignora (aditivo).
            "props": props}
