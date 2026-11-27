from __future__ import annotations

from collections.abc import Callable
from importlib import import_module

from algorithm.base import BaseScheduler

SchedulerFactory = Callable[..., BaseScheduler]

_REGISTRY: dict[str, SchedulerFactory] = {}
_BUILTIN_MODULES = {
    "fsrs_v1": "algorithm.fsrs.v1",
    "fsrs_v2": "algorithm.fsrs.v2",
    "fsrs_v3": "algorithm.fsrs.v3",
    "fsrs_v4": "algorithm.fsrs.v4",
    "fsrs_v4_5": "algorithm.fsrs.v4_5",
    "fsrs_v5": "algorithm.fsrs.v5",
    "fsrs_v6": "algorithm.fsrs.v6",
    "fsrs_v6_default": "algorithm.fsrs.v6",
    "fsrs_v6_recency": "algorithm.fsrs.v6",
    "fsrs_v7": "algorithm.fsrs.v7",
    "fsrs_v7_default": "algorithm.fsrs.v7",
    "fsrs_v7_recency": "algorithm.fsrs.v7",
    "fsrs_v7_sched_penalties": "algorithm.fsrs.v7",
    "fsrs_v7_recency_sched_penalties": "algorithm.fsrs.v7",
    "fsrs_v7(day)": "algorithm.fsrs.v7",
    "fsrs_v7_default(day)": "algorithm.fsrs.v7",
    "fsrs_v7_recency(day)": "algorithm.fsrs.v7",
    "fsrs_v7_sched_penalties(day)": "algorithm.fsrs.v7",
    "fsrs_v7_recency_sched_penalties(day)": "algorithm.fsrs.v7",
    "sbd": "algorithm.sbd",
    "hlr": "algorithm.hlr",
    "ebisu_v2": "algorithm.ebisu",
    "dash": "algorithm.dash",
    "dash_mcm": "algorithm.dash",
    "dash_act_r": "algorithm.dash",
    "act_r": "algorithm.act_r",
    "sm2": "algorithm.sm2",
    "sm2_anki": "algorithm.sm2",
    "sm2_trainable": "algorithm.sm2",
    "avg": "algorithm.baseline",
    "moving_avg": "algorithm.baseline",
    "echo": "algorithm.baseline",
    "logistic_regression": "algorithm.logistic_regression",
    "transformer_day(jarrett)": "algorithm.transformer.scheduler",
    "transformer_sec(jarrett)": "algorithm.transformer.scheduler",
    "nn_17_day(jarrett)": "algorithm.nn_17.scheduler",
    "nn_17_sec(jarrett)": "algorithm.nn_17.scheduler",
    "gru_day(expertium)": "algorithm.gru.scheduler",
    "gru_sec(expertium)": "algorithm.gru.scheduler",
    "lstm_day(jarrett)": "algorithm.lstm.scheduler",
    "lstm_sec(jarrett)": "algorithm.lstm.scheduler",
}


def register_scheduler[T: SchedulerFactory](name: str) -> Callable[[T], T]:
    """Decorator to register a scheduler factory under a unique canonical name."""

    def decorator(factory: T) -> T:
        if name in _REGISTRY:
            raise ValueError(f"Scheduler {name!r} is already registered.")
        _REGISTRY[name] = factory
        return factory

    return decorator


def create_scheduler(name: str, **kwargs) -> BaseScheduler:
    if name not in _REGISTRY and name in _BUILTIN_MODULES:
        import_module(_BUILTIN_MODULES[name])
    if name not in _REGISTRY:
        available = ", ".join(list_schedulers()) or "(none registered yet)"
        raise KeyError(f"Unknown scheduler {name!r}. Available: {available}")
    return _REGISTRY[name](**kwargs)


def list_schedulers() -> list[str]:
    return sorted(_REGISTRY.keys() | _BUILTIN_MODULES.keys())
