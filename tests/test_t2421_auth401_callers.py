"""t2421 (F-092) — 401 atribuivel em TODOS os chamadores de `state_contract.discover`.

A t2420 fiou o `observe` so em `units.endpoint_facts`. Este teste cobre os tres que faltavam:

  * `handoff.state_contract` (engine direto e router);
  * o laco de save (+restore) do `modes.py`;
  * o par `swap35._state_pair` (origem pelo ctl do prefill, destino pelo router).

A invariante em todos: o 401 sai no log com `backend`, `metodo+path`, `sha256[:12]` da chave
ENVIADA e a `engine_epoch` conhecida, a chave nunca aparece, e o fluxo continua exatamente
o de antes (a excecao original sobe / o resultado e' o mesmo quando nao ha 401).
CPU puro: sem engine, sem GPU, sem rede.
"""
from __future__ import annotations

import hashlib
import logging
from types import SimpleNamespace

import pytest

from pool_proxy import authdiag, swap35
from pool_proxy.config import ModePolicy
from pool_proxy.handoff import ColdHandoff
from pool_proxy.modes import ModeManager

SECRET = "chave-real-do-engine-t2421-nao-pode-vazar"
ROUTER_KEY = "router-key-t2421-nao-pode-vazar"
CTL_KEY = "ctl-key-t2421-nao-pode-vazar"
EPOCH = "1759021234:1720000000"

CAP = {"capability": "slotops-v1", "engine_epoch": EPOCH, "next_seq": 1,
       "owner": "pool-proxy", "engine_id": "e1"}


def sha12(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:12]


class Unauthorized(Exception):
    def __init__(self, path, status=401):
        super().__init__("HTTP %s" % status)
        self.status = status
        self.path = path


class CapClient:
    """Mesmo contrato de `SlotOperations._get_capability` (o `/slot-operations` autenticado)."""

    engine_id = "e1"
    engine_owner = "pool-proxy"

    async def _get_capability(self, request):
        return await request("GET", "/slot-operations", None)


def _ops():
    def observe(line):
        assert "401 atribuido" in line
        assert SECRET not in line and ROUTER_KEY not in line and CTL_KEY not in line
        return line
    return observe


# ------------------------------------------------------------------ helpers novos
def test_env_key_follows_the_environment_and_is_empty_when_undeclared(monkeypatch):
    assert authdiag.env_key("") == ""
    monkeypatch.setenv("T2421_KEY", SECRET)
    sent = authdiag.env_key("T2421_KEY")
    assert callable(sent) and sent() == SECRET
    assert authdiag.fingerprint(sent()) == sha12(SECRET)


def test_sent_key_of_tolerates_fakes_without_sent_key():
    class WithIt:
        def sent_key(self):
            return ROUTER_KEY

    assert authdiag.sent_key_of(WithIt())() == ROUTER_KEY
    assert authdiag.sent_key_of(SimpleNamespace()) == ""
    assert authdiag.sent_key_of(None) == ""


# ------------------------------------------------- cold handoff: engine direto/router
def make_state(*, router=False, key_env="T2421_ENGINE_KEY"):
    cfg = SimpleNamespace(name="mi50-router" if router else "rtx3090-27b", router=router,
                          key_env=key_env, url="http://127.0.0.1:8001",
                          handoff_model="mi50-35b" if router else "")
    return SimpleNamespace(cfg=cfg, engine_epoch=EPOCH, slot_dirty={}, dirty_epoch={})


class FakeCtl:
    def __init__(self, key=ROUTER_KEY, status=401):
        self.key, self.status, self.calls = key, status, []

    def sent_key(self):
        return self.key

    def slotop_request(self, model):
        async def request(method, path, body=None):
            self.calls.append((method, path))
            raise Unauthorized(path, self.status)
        return request

    def slot_operations_for(self, model):
        return CapClient()


def cold_handoff(*, ctl=None, modes=None, raw=None):
    """`ColdHandoff` sem passar por `App`: so os atributos que `state_contract()` usa."""
    ch = object.__new__(ColdHandoff)
    ch.app = SimpleNamespace(modes=modes or {})
    ch.slot_operations = {}

    def operations_for(st):
        return CapClient()

    ch.operations_for = operations_for
    if raw is not None:
        async def req(st, method, path, body=None, **kw):
            raw.append((method, path))
            raise Unauthorized(path)
        ch._raw_req = req
    return ch


@pytest.mark.asyncio
async def test_handoff_state_contract_router_logs_the_key_the_router_sends(caplog, monkeypatch):
    monkeypatch.setenv("T2421_ENGINE_KEY", SECRET)
    ctl = FakeCtl()
    st = make_state(router=True)
    ch = cold_handoff(ctl=ctl, modes={st.cfg.name: SimpleNamespace(ctl=ctl)})
    caplog.set_level(logging.WARNING, logger="pool_proxy.authdiag")
    with pytest.raises(Unauthorized):
        await ch.state_contract(st)
    line = _ops()(caplog.records[-1].getMessage())
    assert "backend=mi50-router" in line
    assert "path=GET /props" in line
    assert "key_sha256=" + sha12(ROUTER_KEY) in line
    assert "key_len=%d" % len(ROUTER_KEY) in line
    assert "engine_epoch=" + EPOCH in line


@pytest.mark.asyncio
async def test_handoff_state_contract_direct_logs_the_env_key(caplog, monkeypatch):
    monkeypatch.setenv("T2421_ENGINE_KEY", SECRET)
    st = make_state()
    ch = cold_handoff(raw=[])
    caplog.set_level(logging.WARNING, logger="pool_proxy.authdiag")
    with pytest.raises(Unauthorized):
        await ch.state_contract(st)
    line = caplog.records[-1].getMessage()
    assert "backend=rtx3090-27b" in line
    assert "key_sha256=" + sha12(SECRET) in line
    assert SECRET not in caplog.text


@pytest.mark.asyncio
async def test_handoff_state_contract_without_key_declared_logs_none(caplog, monkeypatch):
    monkeypatch.delenv("T2421_ENGINE_KEY", raising=False)
    st = make_state()
    ch = cold_handoff(raw=[])
    caplog.set_level(logging.WARNING, logger="pool_proxy.authdiag")
    with pytest.raises(Unauthorized):
        await ch.state_contract(st)
    line = caplog.records[-1].getMessage()
    assert "key_sha256=none" in line and "key_len=0" in line


@pytest.mark.asyncio
async def test_handoff_state_contract_does_not_log_on_a_healthy_discovery(caplog):
    class OkCtl(FakeCtl):
        def slotop_request(self, model):
            async def request(method, path, body=None):
                if path == "/props":
                    return {"state_contract": None}
                return dict(CAP, state_contract=None)
            return request

    ctl = OkCtl()
    st = make_state(router=True)
    ch = cold_handoff(ctl=ctl, modes={st.cfg.name: SimpleNamespace(ctl=ctl)})
    caplog.set_level(logging.WARNING, logger="pool_proxy.authdiag")
    fresh = SimpleNamespace(**st.__dict__)
    fresh.engine_epoch = None                        # epoch ainda nao observada
    got = await ch.state_contract(fresh)
    assert got["engine_epoch"] == EPOCH and got["engine_id"] == "e1"
    assert "state_contract" in got
    assert caplog.records == []


# ------------------------------------------------- modes.py: laco de save e restore
class FakeModesCtl:
    """Router minimo que responde o que `_save`/`_restore` leem antes do `discover`."""

    def __init__(self, status=401, key=ROUTER_KEY):
        self.status, self.key, self.calls = status, key, []
        self.snapshot_dir = ""
        self.tiers = None

    def pending_operation_models(self):
        return set()

    def sent_key(self):
        return self.key

    async def list_models(self):
        return {"mi50-35b": SimpleNamespace(status="loaded", running=True)}

    async def slots(self, model):
        return [{"id": 0, "n_cached_tokens": 5000, "n_prompt_tokens": 5000}]

    def slotop_request(self, model):
        async def request(method, path, body=None):
            self.calls.append((method, path))
            raise Unauthorized(path, self.status)
        return request

    def slot_operations_for(self, model):
        return CapClient()

    async def slot_save(self, model, slot, filename, publish=None, metadata=None):
        raise AssertionError("nao deveria salvar sem descoberta")

    async def slot_restore(self, model, slot, filename, metadata=None):
        raise AssertionError("nao deveria restaurar sem descoberta")


def manager(ctl):
    cfg = SimpleNamespace(name="mi50-router", mode_policy=ModePolicy(save_min_tokens=100),
                          modes={"m35": ["mi50-35b"]}, model_aliases={}, no_slot_save=set())
    mgr = ModeManager(cfg, ctl, None, lambda ok: None)
    # `app._modes_manager` liga esta lambda no backend (t2421)
    mgr.engine_epoch = lambda: EPOCH
    return mgr


@pytest.mark.asyncio
async def test_mode_save_logs_the_401_of_state_discovery(caplog):
    ctl = FakeModesCtl()
    mgr = manager(ctl)
    caplog.set_level(logging.WARNING, logger="pool_proxy.authdiag")
    with pytest.raises(Exception) as exc:
        await mgr._save({"mi50-35b"})
    assert "state discovery failed" in str(exc.value)
    line = caplog.records[-1].getMessage()
    assert "401 atribuido" in line
    assert "backend=mi50-router" in line
    assert "path=GET /props" in line
    assert "key_sha256=" + sha12(ROUTER_KEY) in line
    assert "engine_epoch=" + EPOCH in line
    assert ROUTER_KEY not in caplog.text


@pytest.mark.asyncio
async def test_mode_restore_logs_the_401_of_state_discovery(caplog, tmp_path):
    ctl = FakeModesCtl()
    ctl.snapshot_dir = str(tmp_path)
    (tmp_path / "pp-mi50-35b-slot0.bin").write_bytes(b"x")
    mgr = manager(ctl)
    mgr.saved[("mi50-35b", 0)] = "pp-mi50-35b-slot0.bin"
    caplog.set_level(logging.WARNING, logger="pool_proxy.authdiag")
    with pytest.raises(Exception):
        await mgr._restore({"mi50-35b"})
    line = caplog.records[-1].getMessage()
    assert "401 atribuido" in line and "backend=mi50-router" in line
    assert "key_sha256=" + sha12(ROUTER_KEY) in line


def test_mode_manager_epoch_is_declared_unknown_until_the_app_wires_it():
    cfg = SimpleNamespace(name="b", mode_policy=ModePolicy(save_min_tokens=100),
                          modes={}, model_aliases={}, no_slot_save=set())
    mgr = ModeManager(cfg, FakeModesCtl(), None, lambda ok: None)
    assert mgr.engine_epoch is None            # -> `engine_epoch=desconhecida` no log
    observe = mgr._auth_observer()
    observe("GET", "/props", Unauthorized("/props"))


# ------------------------------------------------------ swap35: o par origem/destino
class SwapCtl(FakeCtl):
    """`CtlClient` falso: o `/engine` vem pelo ctl do prefill (loopback no rtx3090-host)."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.ctl_key_env = "T2421_CTL_KEY"

    async def engine(self, method, path, body=None, timeout=None):
        self.calls.append((method, path))
        raise swap35.CtlError("HTTP 401", status=401)


def swap(note=None):
    ctl = SwapCtl()
    s = SimpleNamespace(router_model="mi50-35b", ctl_key_env="T2421_CTL_KEY",
                        engine_id="prefill35-3090", target="mi50-router",
                        ctl_url="http://127.0.0.1:8017", source="rtx3090-27b",
                        ledger_dir="", stage_timeout_s=5.0, engine_owner="proxy")
    sw = object.__new__(swap35.Swap35)
    sw.app = SimpleNamespace(tiers=None)
    sw.s = s
    sw.ctl = ctl
    sw._source_ops = None
    return sw, ctl


@pytest.mark.asyncio
async def test_swap35_state_pair_labels_both_legs(caplog, monkeypatch, tmp_path):
    monkeypatch.setenv("T2421_CTL_KEY", CTL_KEY)
    sw, ctl = swap()
    sw.s.ledger_dir = str(tmp_path)
    sw._source_ops = CapClient()          # fonte = o ctl do prefill (sem ledger real no teste)
    mgr_ctl = FakeCtl()
    mgr = SimpleNamespace(name="mi50-router", ctl=mgr_ctl, engine_epoch=lambda: EPOCH)
    caplog.set_level(logging.WARNING, logger="pool_proxy.authdiag")
    with pytest.raises(swap35.Handoff35Error):
        await sw._state_pair(mgr)
    lines = [r.getMessage() for r in caplog.records]
    origem = next(l for l in lines if "prefill-ctl" in l)
    assert "backend=prefill35-3090/prefill-ctl" in origem
    assert "key_sha256=" + sha12(CTL_KEY) in origem
    assert "key_len=%d" % len(CTL_KEY) in origem
    # o destino so' e' lido depois da origem: o 401 da origem ja' aborta o par (fail-closed)
    assert "backend=mi50-router" not in caplog.text
    assert CTL_KEY not in caplog.text


@pytest.mark.asyncio
async def test_swap35_state_pair_labels_the_target_leg(caplog, tmp_path):
    sw, ctl = swap()
    sw.s.ledger_dir = str(tmp_path)
    sw._source_ops = CapClient()

    class SourceOk(swap35.Swap35):
        async def _engine_request(self, method, path, body):
            if path == "/props":
                return {"state_contract": None}
            return dict(CAP, state_contract=None)

    sw._engine_request = SourceOk._engine_request.__get__(sw)
    mgr_ctl = FakeCtl()
    mgr = SimpleNamespace(name="mi50-router", ctl=mgr_ctl, engine_epoch=lambda: EPOCH)
    caplog.set_level(logging.WARNING, logger="pool_proxy.authdiag")
    with pytest.raises(swap35.Handoff35Error):
        await sw._state_pair(mgr)
    line = caplog.records[-1].getMessage()
    assert "backend=mi50-router" in line
    assert "path=GET /props" in line
    assert "key_sha256=" + sha12(ROUTER_KEY) in line
    assert "engine_epoch=" + EPOCH in line
    assert ROUTER_KEY not in caplog.text


@pytest.mark.asyncio
async def test_swap35_state_pair_keeps_the_original_error_reason(caplog, tmp_path, monkeypatch):
    monkeypatch.setenv("T2421_CTL_KEY", CTL_KEY)
    sw, ctl = swap()
    sw.s.ledger_dir = str(tmp_path)
    sw._source_ops = CapClient()

    async def source_ok(method, path, body=None):
        if path == "/props":
            return {"state_contract": None}
        return dict(CAP, state_contract=None)

    sw._engine_request = source_ok
    mgr = SimpleNamespace(name="mi50-router", ctl=FakeCtl(status=503), engine_epoch=None)
    caplog.set_level(logging.WARNING, logger="pool_proxy.authdiag")
    with pytest.raises(swap35.Handoff35Error) as exc:
        await sw._state_pair(mgr)
    assert exc.value.reason == "state_contract"
    assert caplog.records == []            # 503 nao e' atribuicao de identidade

