from __future__ import annotations
from typing import Callable, Dict

_REGISTRY: Dict[str, Callable] = {}

def register(name: str) -> Callable:
    def decorator(cls_or_func):
        if name in _REGISTRY:
            raise ValueError(f"Name '{name}' is already registered.")
        _REGISTRY[name] = cls_or_func
        return cls_or_func
    return decorator

def get(name: str) -> Callable:
    if name not in _REGISTRY:
        raise KeyError(f"Name '{name}' is not registered.")
    return _REGISTRY[name]

def list_models() -> list:
    return sorted(_REGISTRY.keys())
