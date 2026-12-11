"""Configuracao do pool-proxy (DESENHO §3/§6 F3).

O pacote existe para separar **dados** (`schema.py`: as dataclasses e os defaults, que
sao o contrato de chaves do YAML) de **validacao** (`validate.py`: `_build`, `_backend`,
`_testjobs`, `from_dict`, `load`). Este `__init__` reexporta os dois: o ponto de import
historico (`from pool_proxy.config import Settings, from_dict`) e os nomes privados que
a suite usa (`_testjobs`) continuam valendo, sem mudar comportamento.

Regra de compatibilidade: `deploy/config-handoff-router.yaml` e a config viva; chave
desconhecida continua reprovando (`_build`) e nenhum campo foi renomeado.
"""
from __future__ import annotations

from .schema import (ActuatorCfg, ActuatorEngineCfg, AdmissionCfg, BackendCfg, Config,
                     Handoff35, HandoffV4Cfg,
                     HealthBridgeCfg, LoadSwitchCfg, ModePolicy, OnDemandSetupCfg,
                     ParkModeCfg, PlacementCfg, ProductCfg, ProductContractCfg, SchedulerCfg,
                     Settings, TrafficCfg, TrafficProfileCfg, TestJobsBoard, TestJobsCfg, TestJobsPolicy, UnitCfg,
                     UnitModePolicy, UnitsCfg, VaultCfg, VaultPoolCfg, VaultValueCfg)
from .validate import _backend, _build, _executor_url, _testjobs, _units, from_dict, load

__all__ = [
    "ActuatorCfg", "ActuatorEngineCfg", "AdmissionCfg", "BackendCfg", "Config", "Handoff35", "HandoffV4Cfg",
    "HealthBridgeCfg", "LoadSwitchCfg", "ModePolicy", "OnDemandSetupCfg",
    "ParkModeCfg", "PlacementCfg", "ProductCfg", "ProductContractCfg", "SchedulerCfg",
    "Settings", "TrafficCfg", "TrafficProfileCfg", "TestJobsBoard", "TestJobsCfg", "TestJobsPolicy", "UnitCfg",
    "UnitModePolicy", "UnitsCfg", "VaultCfg", "VaultPoolCfg", "VaultValueCfg",
    "from_dict", "load",
]
