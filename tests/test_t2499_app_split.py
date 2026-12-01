"""t2499 — onda 3 do RESTRUCTURE (§4 S11-S16): `app.py` vira composicao.

Depois da onda 2 (`scheduler.py` -> `scheduler/`), esta onda tirou de `app.py` o que nao era
composicao, com movimento puro verificado byte a byte no `work/t2500/`:

| passo | dono | o que saiu do `app.py` |
|---|---|---|
| S11 | `http/proxy.py` | `_forward`, SSE, `X-Pool-*`, `cache_n` |
| S12 | `kv/dirty.py` | `_flush_dirty`, writer, fence por epoch, backpressure |
| S13 | `routing/admission.py` | `_chat_scheduled`, `_chat_ready`, `_foreground_release` |
| S14 | `routing/lowband.py` | faixa low inteira (vaos, handoff, KV unificado, save pos-turno) |
| S15 | `routing/handoff_chain.py` | a ordem `contention -> cold -> swap35` (era `if is None` copiado) |
| S16 | `app.py` | fica com composicao, ciclo de vida, saude e a rota `chat` |

O que este arquivo guarda (o que o revert de um passo quebraria em silencio):

* cada dono existe, e' um mixin e **tem** os metodos que sairam (e o `app.py` nao os define
  mais — senao a copia volta e as duas divergem, o defeito que o RESTRUCTURE §1 descreve);
* `engine.py` e' o dono unico dos erros de transporte: `http/proxy.py` e `routing/` usam o
  **mesmo objeto** (identidade, nao copia);
* a ordem do handoff e' uma lista explicita e para no primeiro que responde;
* o relogio e' o injetado nas fatias de `routing/`/`kv/dirty.py` (sem leitura de parede);
* `kvtier_boot.py` e' o ponto unico do D2 (o `app.py` nao importa `kvtiers`/ledger/worker);
* os nomes historicos de `pool_proxy.app` continuam importaveis e o logger continua
  `pool_proxy` (as linhas de log movidas sao as mesmas, byte a byte).
"""
from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parent
PKG = HERE.parent / "pool_proxy"


def source(rel: str) -> str:
    return (PKG / rel).read_text(encoding="utf-8")


def methods(rel: str, cls: str) -> dict[str, ast.AST]:
    """Metodos definidos na classe `cls` do arquivo `rel` (AST, sem importar)."""
    tree = ast.parse(source(rel), filename=rel)
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == cls:
            return {m.name: m for m in node.body
                    if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))}
    raise AssertionError(f"{rel}: classe {cls} nao existe")


def module_functions(rel: str) -> set[str]:
    tree = ast.parse(source(rel), filename=rel)
    return {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}


# --------------------------------------------------------------- os donos e o que levou
DONOS = {
    "http/proxy.py": ("ProxyMixin", {"_forward"}),
    "kv/dirty.py": ("DirtyMixin", {"_flush_dirty", "_dirty_wait", "_dirty_poll_s",
                                   "_wait_writer", "_wait_free_slot", "_engine_epoch",
                                   "_release_lost_dirty", "_release_dirty_fences",
                                   "_route_dirty_backpressure"}),
    "routing/admission.py": ("AdmissionMixin", {"_chat_scheduled", "_chat_ready",
                                                "_foreground_release"}),
    "routing/lowband.py": ("LowBandMixin", {"_chat_low", "_chat_low_loop", "_low_session_slot",
                                            "_low_handoff", "_low_release", "_fit_unified",
                                            "_low_session_save", "_low_model_parked"}),
    "kvtier_boot.py": ("TiersMixin", {"init_tiers", "close_tiers", "_start_tiers",
                                      "_reconcile_tiers", "_finish_tier_activation",
                                      "_tier_handshake", "_tier_clients"}),
}


@pytest.mark.parametrize("rel", sorted(DONOS), ids=sorted(DONOS))
def test_o_dono_tem_o_metodo_que_saiu_do_app(rel: str):
    cls, esperados = DONOS[rel]
    definidos = set(methods(rel, cls))
    assert esperados <= definidos, f"{rel}: faltam {sorted(esperados - definidos)}"


@pytest.mark.parametrize("rel", sorted(DONOS), ids=sorted(DONOS))
def test_o_app_nao_define_mais_o_metodo_que_saiu(rel: str):
    """Sem isso o movimento "volta": alguem readiciona o metodo em `app.py` e vira copia."""
    _, do_dono = DONOS[rel]
    no_app = set(methods("app.py", "App"))
    assert not (do_dono & no_app), f"app.py ainda define {sorted(do_dono & no_app)} (dono: {rel})"


def test_app_herda_os_donos_na_ordem_da_composicao():
    from pool_proxy.app import App

    bases = [c.__name__ for c in App.__mro__]
    for esperado in ("TiersMixin", "ProxyMixin", "DirtyMixin", "LowBandMixin",
                     "AdmissionMixin", "SetupMixin", "DrainMixin", "RoutesMixin",
                     "EndpointsMixin"):
        assert esperado in bases, f"{esperado} nao esta no MRO do App"


def test_app_cabe_no_teto_da_onda_e_nao_tem_dono_de_dominio():
    """S16: `app.py` = composicao + ciclo de vida + saude + a rota `chat`.

    O teto do plano (400 linhas) depende de tirar tambem o watchdog do `_start` e a saude,
    que nao estao em S11-S15; o teto desta onda e' o que o passo entregou (medido: 1003),
    com folga para nao congelar o arquivo.
    """
    linhas = len(source("app.py").splitlines())
    assert linhas <= 1050, f"app.py com {linhas} linhas (teto da onda 3: 1050)"


# --------------------------------------------------- engine.py, o dono dos erros de transporte
def test_os_erros_de_transporte_tem_um_dono_so():
    from pool_proxy import engine
    from pool_proxy.http import proxy
    from pool_proxy.routing import admission, lowband

    assert engine.UpstreamDown is proxy.UpstreamDown is admission.UpstreamDown is lowband.UpstreamDown
    assert engine.KvCapacity is proxy.KvCapacity is admission.KvCapacity is lowband.KvCapacity
    # e o `app.py` reexporta os mesmos objetos (a superficie historica nao mudou)
    from pool_proxy.app import KvCapacity, UpstreamDown

    assert (UpstreamDown, KvCapacity) == (engine.UpstreamDown, engine.KvCapacity)


def test_engine_e_folha_no_grafo_de_imports():
    """`engine.py` so' pode importar o proprio pacote: nada de voltar a depender do servidor."""
    alvos = set()
    for node in ast.walk(ast.parse(source("engine.py"))):
        if isinstance(node, ast.ImportFrom) and node.level == 0:
            alvos.add(node.module or "")
        elif isinstance(node, ast.Import):
            alvos.update(a.name for a in node.names)
    assert not [a for a in alvos if a.startswith("pool_proxy")], sorted(alvos)


# ------------------------------------------------------------------ S15: ordem do handoff
class _Planner:
    def __init__(self, nome, calls, resp=None):
        self.nome = nome
        self.calls = calls
        self.resp = resp

    async def attempt(self, request, raw, body, info):
        self.calls.append(self.nome)
        return self.resp


def _chain(respostas: dict[str, object]):
    from pool_proxy.routing.handoff_chain import HandoffChain

    calls: list[str] = []
    app = SimpleNamespace(**{nome: _Planner(nome, calls, respostas.get(nome))
                             for nome in ("contention", "cold_handoff", "swap35")})
    return HandoffChain(app), calls


def test_a_ordem_do_handoff_e_uma_lista_explicita():
    from pool_proxy.routing.handoff_chain import PLANNERS

    assert PLANNERS == ("contention", "cold_handoff", "swap35")


async def test_a_cadeia_para_no_primeiro_que_responde():
    chain, chamados = _chain({"cold_handoff": "resposta"})
    assert await chain.attempt(None, b"{}", {}, None) == "resposta"
    assert chamados == ["contention", "cold_handoff"]     # swap35 nao foi consultado


async def test_a_cadeia_sem_planejador_que_responda_devolve_none():
    chain, chamados = _chain({})
    assert await chain.attempt(None, b"{}", {}, None) is None
    assert chamados == ["contention", "cold_handoff", "swap35"]


def test_o_app_monta_a_cadeia_na_hora_sobre_os_atributos():
    """Trocar um planejador depois de montar o `App` tem de valer (testes fazem isso)."""
    from pool_proxy.app import App

    assert isinstance(App.handoff_chain, property)
    app = object.__new__(App)
    app.contention = "C"
    app.cold_handoff = "H"
    app.swap35 = "S"
    assert app.handoff_chain.ordered() == ["C", "H", "S"]


# --------------------------------------------------------------------- S22: relogio injetado
@pytest.mark.parametrize("rel", ["kv/dirty.py", "routing/admission.py", "routing/lowband.py"])
def test_o_relogio_das_fatias_e_o_injetado(rel: str):
    """Regra do `pool_proxy/clock.py`: sem `time.monotonic()`/`asyncio.sleep()` cru aqui."""
    achados = []
    for node in ast.walk(ast.parse(source(rel), filename=rel)):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        if isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name):
            if (fn.value.id, fn.attr) in {("time", "monotonic"), ("time", "time"),
                                          ("asyncio", "sleep")}:
                achados.append(f"{fn.value.id}.{fn.attr} (linha {node.lineno})")
    assert not achados, f"{rel}: relogio de parede no caminho quente: {achados}"


# ------------------------------------------------- F-298: tiers num ponto unico de extensao
def test_o_app_nao_conhece_o_store_de_tiers():
    fonte = source("app.py")
    for proibido in ("from .kvtiers", "from .kvtier_ledger", "from .kvtier_worker",
                     "tiers.store", "tier_worker.close"):
        assert proibido not in fonte, f"app.py ainda fala com o D2 direto: {proibido!r}"


def test_o_ponto_unico_de_tiers_e_o_mixin():
    from pool_proxy.kvtier_boot import TiersMixin

    for nome in ("init_tiers", "close_tiers", "_start_tiers", "_reconcile_tiers",
                 "_tier_handshake", "_adopt_tier_backend", "_tier_pending"):
        assert hasattr(TiersMixin, nome), f"TiersMixin sem {nome}"


def test_init_tiers_cria_o_estado_do_d2():
    from pool_proxy.kvtier_boot import TiersMixin

    fake = object.__new__(TiersMixin)
    TiersMixin.init_tiers(fake)
    assert (fake.tiers, fake.tier_worker, fake.kv_tiers_blocker) == (None, None, None)
    assert fake.tier_backends == set()
    assert fake._tier_lock.locked() is False and fake._tier_retry_task is None
    assert fake._tier_retried_at == 0.0


# --------------------------------------------------- superficie publica e loggers preservados
def test_os_nomes_historicos_de_pool_proxy_app_continuam_importaveis():
    from pool_proxy.app import (  # noqa: F401 - e' o contrato de compatibilidade
        DROP_REQ, INFO_KEY, App, DirtySnapshotUnavailable, KvCapacity, UpstreamDown,
        _json_object_to_schema, slot_payload,
    )

    assert DROP_REQ and "x-no-kv-persist" in DROP_REQ
    assert isinstance(INFO_KEY, object)


def test_slot_payload_continua_com_o_mesmo_contrato():
    from pool_proxy.app import slot_payload

    corpo = {"model": "pool"}
    # `slot_pick == "engine"` sem prova de prefixo: o engine escolhe o slot
    assert "id_slot" not in slot_payload(corpo, slot=0, reuse_tokens=0, slot_pick="engine")
    # default historico: o proxy fixa o slot e forca cache_prompt
    pago = slot_payload(corpo, slot=1, reuse_tokens=0)
    assert pago["id_slot"] == 1 and pago["cache_prompt"] is True


@pytest.mark.parametrize("rel", sorted(DONOS) + ["engine.py", "routing/handoff_chain.py"])
def test_o_logger_continua_pool_proxy(rel: str):
    """`journalctl | grep pool_proxy` dos runbooks: o nome e' superficie."""
    fonte = source(rel)
    if "log." in fonte:                      # so' quem loga
        assert 'logging.getLogger("pool_proxy")' in fonte, f"{rel}: logger renomeado"


# ------------------------------------------- imports relativos: o nivel tem de resolver
#: Um movimento muda o nivel dos imports tardios (`from .handoff import ...` dentro de
#: `_forward` virou `from ..handoff import ...`). O erro nao aparece no import do modulo (e'
#: tardio): aparece em runtime, no meio do turno. Foi assim que `test_handoff.py` pegou o
#: `from .handoff` errado em `http/proxy.py` — este teste pega antes, em qualquer modulo.
NOVOS_MODULOS = sorted(DONOS) + ["engine.py", "routing/handoff_chain.py"]


@pytest.mark.parametrize("rel", NOVOS_MODULOS)
def test_todo_import_relativo_do_modulo_novo_resolve(rel: str):
    import importlib.util

    modulo = "pool_proxy." + rel[:-3].replace("/", ".")
    pacote = modulo.rsplit(".", 1)[0]
    ruins = []
    for node in ast.walk(ast.parse(source(rel), filename=rel)):
        if not isinstance(node, ast.ImportFrom) or not node.level:
            continue
        base = pacote.split(".")
        base = base[:len(base) - (node.level - 1)]
        alvo = ".".join(base + ([node.module] if node.module else []))
        try:
            achou = importlib.util.find_spec(alvo) is not None
        except (ImportError, AttributeError, ValueError):
            achou = False
        if not achou:
            ruins.append(f"linha {node.lineno}: from {'.' * node.level}{node.module or ''} "
                         f"({alvo})")
    assert not ruins, f"{rel}: import relativo com nivel errado: {ruins}"
