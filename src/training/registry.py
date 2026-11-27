from __future__ import annotations

from collections.abc import Callable
from importlib import import_module

from training.base import TrainingSpec

_REGISTRY: dict[str, TrainingSpec] = {}
_BUILTIN_MODULES: dict[str, str] = {
    "transformer_day": "training.transformer.module",
    "transformer_sec": "training.transformer.module",
    "nn_17_day": "training.nn_17.module",
    "nn_17_sec": "training.nn_17.module",
    "gru_day": "training.gru.reptile",
    "gru_sec": "training.gru.reptile",
    "lstm_day": "training.lstm.reptile",
    "lstm_sec": "training.lstm.reptile",
}


def register_trainer(spec: TrainingSpec) -> TrainingSpec:
    """Register a TrainingSpec under its canonical algorithm+variant name."""
    if spec.name in _REGISTRY:
        raise ValueError(f"Trainer {spec.name!r} is already registered.")
    _REGISTRY[spec.name] = spec
    return spec


def register_trainer_fn(spec_factory: Callable[[], TrainingSpec]) -> Callable[[], TrainingSpec]:
    """Decorator helper that registers the TrainingSpec returned by `spec_factory`."""
    register_trainer(spec_factory())
    return spec_factory


def get_training_spec(name: str) -> TrainingSpec:
    """Resolve a TrainingSpec by canonical name (lazily importing its module)."""
    if name not in _REGISTRY and name in _BUILTIN_MODULES:
        import_module(_BUILTIN_MODULES[name])
    if name not in _REGISTRY:
        available = ", ".join(list_trainers()) or "(none registered)"
        raise KeyError(f"Unknown trainer {name!r}. Available: {available}")
    return _REGISTRY[name]


def list_trainers() -> list[str]:
    """Return all registered and built-in trainable algorithm variant names."""
    return sorted(_REGISTRY.keys() | _BUILTIN_MODULES.keys())
