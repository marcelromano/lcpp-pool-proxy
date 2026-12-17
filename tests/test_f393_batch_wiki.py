"""F-393: a wiki cron uses the Qwen4 product through the low-priority batch lane."""
from pathlib import Path
from types import SimpleNamespace

import yaml

from pool_proxy.routing.admission import AdmissionMixin
from pool_proxy.scheduler import Priority


ROOT = Path(__file__).resolve().parent.parent.parent.parent


def test_production_candidate_keeps_wiki_alias_on_qwen4_product():
    config = yaml.safe_load((ROOT / "containers/pool-proxy/deploy/config-t2318-combined.yaml").read_text())
    assert "qwen4-35b" in config["models"]
    assert config["settings"]["units"]["products"]["qwen4"]["models"] == ["qwen4-35b"]
    # LiteLLM's batch/wiki alias sends qwen4-35b plus x-pool-priority: low; thus
    # product lookup remains the production Qwen4 facade and admission is batch.
    app = SimpleNamespace()
    assert AdmissionMixin._scheduled_agentic(app, SimpleNamespace(headers={}),
                                             SimpleNamespace(), "qwen4", is_low=True)
    # Enum ranks are ascending priority: interactive (0) is dequeued before batch (1).
    assert Priority.AGENTIC_BATCH.value > Priority.INTERACTIVE.value


def test_batch_age_and_timeout_policy_remain_configured():
    config = yaml.safe_load((ROOT / "containers/pool-proxy/deploy/config-t2318-combined.yaml").read_text())
    from pool_proxy.config.schema import SchedulerCfg

    scheduler = SchedulerCfg()
    assert scheduler.batch_timeout_s > scheduler.interactive_timeout_s
    assert scheduler.batch_max_wait_boost_s > 0
