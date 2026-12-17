"""Explicit cooperative actuation scope; never used on ordinary pool requests."""
import asyncio

from .f864_plan import SOURCES, authorized, decide


BACKENDS = {
    "rtx3090-27b": ("u-3090", "nvidia-ik"),
    "rtx3090-q4": ("u-3090", "nvidia-ik-q4"),
    "amd-block-35b": ("u-rx", "u-hip-35b"),
    "amd-block-q4": ("u-rx", "u-hip-q4"),
}
HOME = {"u-3090": "nvidia-ik", "u-rx": "u-hip-35b"}


class CooperativeSwitch:
    def __init__(self, scheduler, profile, identities, bridge, local_restore_evidence):
        self.scheduler = scheduler
        self.profile = profile
        self.identities = dict(identities)
        self.bridge = bridge
        self.local_restore_evidence = local_restore_evidence
        self.failed = False

    async def queues(self):
        snapshots = await asyncio.gather(*(self.scheduler.gpu_windows.fetch(unit)
                                           for unit in SOURCES), return_exceptions=True)
        return dict(zip(SOURCES, snapshots))

    async def decision(self):
        if self.failed:
            return None
        return decide(self.scheduler, self.profile, await self.queues(), self.identities)

    async def action(self, action, backend):
        if (action not in {"start", "stop"} or self.failed or backend not in BACKENDS
                or not authorized(self.scheduler, await self.queues(), self.identities)):
            self.failed = True
            raise RuntimeError("cooperative actuation fenced")
        source, unit = BACKENDS[backend]
        identity = self.identities[source]
        try:
            ack = await self.bridge(source, action, identity, unit)
            if not isinstance(ack, dict) or ack.get("ok") is not True or ack.get("identity") != identity:
                raise RuntimeError("cooperative actuation unconfirmed")
        except BaseException:
            self.failed = True
            raise

    async def confirm_target(self):
        return not self.failed and authorized(self.scheduler, await self.queues(), self.identities)

    async def confirm_recovery(self):
        """Read evidence only: never perform a normal actuation after an ambiguous ACK."""
        return self.failed and await self.confirm_closed()

    async def confirm_closed(self):
        # Native restore returns both actuators to HOME, independent of the last logical setup.
        if self.scheduler.cfg.gpu_queue_sources != SOURCES or self.identities.keys() != HOME.keys():
            return False
        evidence = await asyncio.gather(*(self.local_restore_evidence(source, self.identities[source])
                                          for source in HOME), return_exceptions=True)
        if any(value != {"identity": self.identities[source], "unit": HOME[source], "healthy": True}
               for source, value in zip(HOME, evidence)):
            return False
        # Recovery allows no outstanding retention on either actuator and also
        # needs a fresh read of the independent observer after both proofs.
        queues = await self.queues()
        return (self.scheduler.switching is None
                and all(isinstance(queues[unit], dict) and queues[unit].get("board") == source
                        and queues[unit].get("tickets") == [] and queues[unit].get("retention") is None
                        and (unit not in HOME or "retention" in queues[unit])
                        for unit, source in SOURCES.items()))
