"""Explicit model allowlist. All pools share one admission scheduler."""

from ..backends.endpoints import endpoint
from ..backends.vllm import model_name
from .discovery import Monitor
from .routing import Router


def parse_pool(value):
    name, _, workers = value.partition("=")
    return model_name(name), tuple(endpoint(w) for w in workers.split(","))


class Pools:
    def __init__(self, engine, model, workers, routing, extras, interval, discover):
        self.routers = {}
        self.monitors = []
        taken = set()
        if discover and extras:
            raise ValueError("Use static workers with multiple models")
        for name, group in [(model, workers), *extras]:
            if model_name(name) in self.routers:
                raise ValueError("Each pool needs a distinct model")
            router = Router(group, routing)
            if taken.intersection(router.ports):
                raise ValueError("Use dedicated workers for each model")
            taken.update(router.ports)
            self.routers[name] = router
            if interval:
                self.monitors.append(Monitor(router, engine, name, interval, discover))

    @property
    def ports(self):
        return tuple(p for router in self.routers.values() for p in router.ports)

    def snapshot(self):
        workers = [dict(w, model=name) for name, router in self.routers.items()
                   for w in router.snapshot()["workers"]]
        return dict(workers=workers, models=list(self.routers),
                    routing=next(iter(self.routers.values())).policy)
