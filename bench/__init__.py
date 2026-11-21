"""Bancada simulada do pool-proxy (DESENHO §6/F0, TESTES §4).

Módulos:
- `clock.py`  — `VirtualClock` (mesmo contrato de `pool_proxy.clock.Clock`).
- `cost.py`   — `CostModel` (prefill/decode/save/restore) e perfis de produção.
- `engine.py` — `FakeEngine`: llama-server falso com KV por slot + protocolo de slot.
- `harness.py`— `make_rig(...)`: App real contra N engines falsas, relógio virtual.

Importado **só** por `tests/`; nunca pelo runtime (`grep -r "bench" pool_proxy/` fora
de testes deve continuar sem resultado).
"""
from .clock import VirtualClock
from .cost import (PROFILE_3090_27B, PROFILE_MI50_27B, PROFILE_MI50_35B, PROFILES,
                   CostModel)
from .engine import FakeEngine, lcp, messages_text, messages_tokens
from .harness import Rig, make_rig

__all__ = ["VirtualClock", "CostModel", "PROFILES", "PROFILE_3090_27B", "PROFILE_MI50_27B",
           "PROFILE_MI50_35B", "FakeEngine", "lcp", "messages_text", "messages_tokens", "Rig", "make_rig"]
