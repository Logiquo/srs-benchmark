from __future__ import annotations

from typing import Callable

from algorithm.base import BaseScheduler

SchedulerFactory = Callable[..., BaseScheduler]

_REGISTRY: dict[str, SchedulerFactory] = {}


def register_scheduler(name: str) -> Callable[[SchedulerFactory], SchedulerFactory]:
    """Decorator to register a scheduler factory under a unique canonical name."""

    def decorator(factory: SchedulerFactory) -> SchedulerFactory:
        if name in _REGISTRY:
            raise ValueError(f"Scheduler {name!r} is already registered.")
        _REGISTRY[name] = factory
        return factory

    return decorator


def create_scheduler(name: str, **kwargs) -> BaseScheduler:
    if name not in _REGISTRY:
        available = ", ".join(sorted(_REGISTRY)) or "(none registered yet)"
        raise KeyError(f"Unknown scheduler {name!r}. Available: {available}")
    return _REGISTRY[name](**kwargs)


def list_schedulers() -> list[str]:
    return sorted(_REGISTRY)
