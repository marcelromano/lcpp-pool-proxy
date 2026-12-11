"""F-419 e F-423 (t2523) — o contador da falha de despacho e o gauge do guard do cofre.

Dois buracos de OBSERVABILIDADE que os incidentes de 30/11 e 01/12 deixaram:

* **F-419** — a t2520 #1 fez a falha de contencao no despacho virar 503 (com
  `X-Pool-Reason: dispatch_failed`) em vez de 500. O cliente passou a ver "indisponivel",
  mas o pool nao dizia QUANTAS vezes nem ONDE (`pool_scheduler_backpressure_total{action=
  "reject"}` soma tudo, sem placa nem causa). Agora cada falha entra em
  `pool_scheduler_dispatch_failures_total{backend,type}` (tipo = classe da excecao) e o
  `tools/pp_alert.py` alerta `>2 em 10 min`;
* **F-423** — o guard de dono unico do cofre (F-238/F-422) degradava em silencio: o
  `/stats.scheduler.vault.guard` tinha o motivo, mas ninguem abria o painel. Agora existe o
  gauge `pool_scheduler_vault_guard_active` (1 = tudo travado, 0 = degradado) e a regra
  `== 0` no `pp_alert`. Serie AUSENTE quando o pool nao tem cofre (nada a proteger, nada a
  alertar).

O contador entra no retrato persistido (`counters.json`): um restart do pool nao pode zerar
a rajada que o alerta esta' contando.
"""
from __future__ import annotations

from bench import make_rig
from pool_proxy import vault_guard
from pool_proxy.obs.metrics import Metrics

BACKEND = "rtx3090-27b"

UNITS_SETTINGS = {
    "units": {
        "enabled": True, "default_mode": "S-MIX",
        "units": {"u-hip-35b": {"arch": "hip", "vram_gib": 34.6}},
        "products": {"35b": {"ctx_min": 262144, "prefer": ["u-hip-35b"]}},
        "modes": {"S-MIX": {"placements": [{"product": "35b", "backend": BACKEND,
                                            "units": ["u-hip-35b"], "model": "pool",
                                            "ctx": 262144}]}},
        "scheduler": {"enabled": True, "rx_thermal_gate": False,
                      "vault": {"max_bytes": 1024 ** 3}},
    },
}


# --------------------------------------------------------------------- F-419
async def _get(rig, path: str):
    """GET no rig (`Rig.request` so' faz POST)."""
    async with rig.http.get(rig.url + path) as resp:
        return resp.status, dict(resp.headers), await resp.text()


def test_contador_de_falha_de_despacho_por_backend_e_tipo():
    m = Metrics()
    assert "pool_scheduler_dispatch_failures_total" not in m.render([])
    m.scheduler_dispatch_failure(BACKEND, "RuntimeError")
    m.scheduler_dispatch_failure(BACKEND, "RuntimeError")
    m.scheduler_dispatch_failure("amd-block-35b", "OSError")
    texto = m.render([])
    assert ("pool_scheduler_dispatch_failures_total"
            f'{{backend="{BACKEND}",type="RuntimeError"}} 2') in texto
    assert ('pool_scheduler_dispatch_failures_total{backend="amd-block-35b",type="OSError"} 1'
            in texto)
    # HELP + TYPE: e' serie de contador de verdade (o `rate`/`increase` do alerta depende)
    assert "# TYPE pool_scheduler_dispatch_failures_total counter" in texto


def test_contador_de_despacho_sobrevive_ao_restart():
    m = Metrics()
    m.scheduler_dispatch_failure(BACKEND, "TimeoutError")
    payload = m.counters_payload()
    assert payload["dispatch_failures"] == [[BACKEND, "TimeoutError", 1]]
    novo = Metrics()
    assert novo.restore_counters(payload) >= 1
    novo.scheduler_dispatch_failure(BACKEND, "TimeoutError")
    assert (f'pool_scheduler_dispatch_failures_total{{backend="{BACKEND}",'
            'type="TimeoutError"} 2') in novo.render([])


async def test_falha_no_meio_do_despacho_conta_e_responde_503(tmp_path, monkeypatch):
    """O caminho real: `_finalize_dispatch` estoura, o cliente leva 503 e o tipo aparece."""
    rig = await make_rig(tmp_path, [{"name": BACKEND, "np": 2}],
                         settings=UNITS_SETTINGS)
    try:
        sched = rig.app.scheduler

        def explode(*_a, **_k):
            raise OSError("transporte morreu no meio do despejo")

        monkeypatch.setattr(type(sched), "_bind_slot_owner", explode)
        status, headers, text = await rig.request(
            "/v1/chat/completions", {"model": "pool",
                                     "messages": [{"role": "user", "content": "oi"}],
                                     "max_tokens": 8},
            headers={"x-session-id": "s-dispatch"})
        assert status == 503, (status, text)
        assert headers.get("X-Pool-Reason") == "dispatch_failed"
        metrica = await rig.metrics()
        assert (f'pool_scheduler_dispatch_failures_total{{backend="{BACKEND}",'
                'type="OSError"} 1') in metrica, metrica
    finally:
        await rig.stop()


# --------------------------------------------------------------------- F-423
def _estado(**kw) -> dict:
    base = {"state": "ativo", "reason": "", "line": "guard: ativo",
            "dirs": [{"dir": "/kvslots/handoff", "lock": "/kvslots/handoff/.pool-owner.lock",
                      "held": True, "error": ""}]}
    base.update(kw)
    return base


def test_gauge_do_guard_publica_1_quando_ativo_e_0_quando_degradado():
    m = Metrics()
    assert "pool_scheduler_vault_guard_active" not in m.render([])   # sem cofre: nao publica
    m.set_vault_guard(_estado())
    assert "pool_scheduler_vault_guard_active 1" in m.render([])
    m.set_vault_guard(_estado(state="inativo", reason="sem permissao de escrita (PermissionError)",
                              line="guard: inativo (sem permissao de escrita (PermissionError))",
                              dirs=[{"dir": "/kvslots/handoff", "lock": "", "held": False,
                                     "error": "sem permissao de escrita (PermissionError)"}]))
    assert "pool_scheduler_vault_guard_active 0" in m.render([])
    # sem `dirs` = pool sem cofre: o gauge SAI (a regra `== 0` do alerta nao pode disparar)
    m.set_vault_guard({"state": "inativo", "reason": "sem cofre configurado", "dirs": []})
    assert "pool_scheduler_vault_guard_active" not in m.render([])


async def test_o_scheduler_empurra_o_estado_real_do_guard(tmp_path, monkeypatch):
    """O canal e' o scheduler (`obs/` e' folha): `_publish_vault_guard` le o status real."""
    rig = await make_rig(tmp_path, [{"name": BACKEND, "np": 2}],
                         settings=UNITS_SETTINGS)
    guard = None
    try:
        # nenhum guard adquirido neste processo: nada publicado (o rig nao passa pelo cli)
        rig.app.scheduler._publish_vault_guard()
        assert "pool_scheduler_vault_guard_active" not in await rig.metrics()

        cofre = tmp_path / "kvslots"
        cfg = rig.app.cfg
        cfg.settings.handoff_source_dir = str(cofre)
        cfg.settings.handoff_target_dir = str(cofre)
        guard = vault_guard.acquire(cfg)
        rig.app.scheduler._publish_vault_guard()
        metrica = await rig.metrics()
        assert "pool_scheduler_vault_guard_active 1" in metrica, metrica
        # o `/stats` e o gauge contam a mesma historia
        _st, _h, texto = await _get(rig, "/stats")
        assert '"guard"' in texto and '"state": "ativo"' in texto

        # degradacao (o EACCES de producao, sem chmod): gauge desce para 0
        monkeypatch.setattr(vault_guard, "status", lambda: _estado(
            state="inativo", reason="sem permissao de escrita (PermissionError)",
            line="guard: inativo (sem permissao de escrita (PermissionError))",
            dirs=[{"dir": str(cofre), "lock": str(cofre / ".pool-owner.lock"),
                   "held": False, "error": "sem permissao de escrita (PermissionError)"}]))
        rig.app.scheduler._publish_vault_guard()
        assert "pool_scheduler_vault_guard_active 0" in await rig.metrics()
    finally:
        if guard is not None:
            guard.close()
        vault_guard.reset()
        await rig.stop()
