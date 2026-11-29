"""Entrada do servico: `argparse` + `web.run_app` (DESENHO §6/F2).

A assinatura de linha de comando **nao muda**: a unit systemd usa
`python -m pool_proxy -c <config>` (`deploy/pool-proxy.service` e o drop-in `handoff.conf`)
e `--host`/`--port` continuam opcionais, sobrepondo o que veio do YAML.
"""
from __future__ import annotations

import argparse
import logging
import os

from aiohttp import web

from . import config as cfgmod
from .app import App


def run_app_kwargs() -> dict:
    # handler_cancellation: desconexao do cliente cancela o handler mesmo sem escrita (prefill longo)
    return {"handler_cancellation": True}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="pool proxy v1")
    ap.add_argument("-c", "--config", required=True)
    ap.add_argument("--host")
    ap.add_argument("--port", type=int)
    return ap


def main() -> None:
    a = build_parser().parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    cfg = cfgmod.load(a.config)
    # t2401 item 2: o processo real persiste os contadores (`<estado>/counters.json`) para
    # que `pool_unit_state_ops_total` e o bloco `virtual_slots` sobrevivam ao restart.
    # `POOL_COUNTERS=0` desliga (rollback sem trocar o binario).
    persist = os.environ.get("POOL_COUNTERS", "1").strip() != "0"
    web.run_app(App(cfg, persist_counters=persist).build(),
                host=a.host or cfg.host, port=a.port or cfg.port, **run_app_kwargs())
