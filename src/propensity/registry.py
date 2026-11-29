from __future__ import annotations

from importlib import import_module
from pathlib import Path
from typing import Any

from propensity.base import BaseLoggingPolicy, PropensitySpec

_REGISTRY: dict[str, PropensitySpec] = {}
_BUILTIN_MODULES: dict[str, str] = {
    "resmlp_hist": "propensity.resmlp",
    "mdn": "propensity.mdn",
    "lgbm_hist": "propensity.lgbm",
}


def register_propensity(spec: PropensitySpec) -> PropensitySpec:
    """Register a PropensitySpec under its canonical name."""
    if spec.name in _REGISTRY:
        raise ValueError(f"Propensity model {spec.name!r} is already registered.")
    _REGISTRY[spec.name] = spec
    return spec


def get_propensity_spec(name: str) -> PropensitySpec:
    """Resolve a PropensitySpec by canonical name (lazily importing its module)."""
    if name not in _REGISTRY and name in _BUILTIN_MODULES:
        import_module(_BUILTIN_MODULES[name])
    if name not in _REGISTRY:
        available = ", ".join(list_propensities()) or "(none registered)"
        raise KeyError(f"Unknown propensity model {name!r}. Available: {available}")
    return _REGISTRY[name]


def create_propensity(name: str, **kwargs: Any) -> BaseLoggingPolicy:
    spec = get_propensity_spec(name)
    return spec.policy_cls(**kwargs)


def load_propensity(name: str, weights_path: Path | str, **kwargs: Any) -> BaseLoggingPolicy:
    spec = get_propensity_spec(name)
    return spec.policy_cls.load(weights_path, **kwargs)


def list_propensities() -> list[str]:
    """Return all registered and built-in propensity model names."""
    return sorted(_REGISTRY.keys() | _BUILTIN_MODULES.keys())
