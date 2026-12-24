"""
physresearch/backends/__init__.py

Backend registry and factory.

Usage
-----
    from physresearch.backends import get_backend, list_backends

    backend = get_backend("torch", device="cuda")
    backend = get_backend("torch", device="auto")   # best device detected
    backend = get_backend("jax",   enable_x64=True)
    backend = get_backend("tensorflow", memory_growth=True)
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Type

from .base import AbstractBackend, BackendCapabilities

# Backend name → (import path, class name)
_BACKEND_REGISTRY: Dict[str, tuple] = {
    "torch":       ("physresearch.backends.torch_backend",       "TorchBackend"),
    "pytorch":     ("physresearch.backends.torch_backend",       "TorchBackend"),
    "jax":         ("physresearch.backends.jax_backend",         "JAXBackend"),
    "tensorflow":  ("physresearch.backends.tensorflow_backend",  "TensorFlowBackend"),
    "tf":          ("physresearch.backends.tensorflow_backend",  "TensorFlowBackend"),
    "paddlepaddle":     ("physresearch.backends.paddle_backend",     "PaddleBackend"),
    "paddle":           ("physresearch.backends.paddle_backend",     "PaddleBackend"),
}

# Singleton cache — one instance per (name, canonical_key)
_INSTANCES: Dict[str, AbstractBackend] = {}


def get_backend(name: str, *, cache: bool = True, **kwargs: Any) -> AbstractBackend:
    """
    Instantiate and return a PhysResearch backend by name.

    Parameters
    ----------
    name   : "torch" | "pytorch" | "jax" | "tensorflow" | "tf" | "paddle" | "paddlepaddle"
    cache  : If True (default), return the same instance for identical kwargs.
    **kwargs: Passed directly to the backend constructor.

    Returns
    -------
    AbstractBackend subclass instance.

    Raises
    ------
    ValueError  : Unknown backend name.
    ImportError : Required framework not installed.
    """
    key = name.lower()
    if key not in _BACKEND_REGISTRY:
        raise ValueError(
            f"Unknown backend '{name}'. "
            f"Available: {list(_BACKEND_REGISTRY)}."
        )

    if isinstance(kwargs.get("device"), str) and kwargs["device"].lower() == "auto":
        # Resolve to the best device this machine offers for this framework.
        from physresearch.hardware import detect_hardware
        kwargs["device"] = detect_hardware(key).recommended_device(key)

    cache_key = f"{key}:{sorted(kwargs.items())}"
    if cache and cache_key in _INSTANCES:
        return _INSTANCES[cache_key]

    module_path, class_name = _BACKEND_REGISTRY[key]
    import importlib
    module = importlib.import_module(module_path)
    cls: Type[AbstractBackend] = getattr(module, class_name)
    instance = cls(**kwargs)

    if cache:
        _INSTANCES[cache_key] = instance

    return instance


def list_backends() -> list:
    """Return a list of registered backend names (deduplicated)."""
    seen = set()
    result = []
    for name, (_, cls_name) in _BACKEND_REGISTRY.items():
        if cls_name not in seen:
            seen.add(cls_name)
            result.append(name)
    return result


def clear_backend_cache() -> None:
    """Evict all cached backend instances."""
    _INSTANCES.clear()


__all__ = [
    "AbstractBackend",
    "BackendCapabilities",
    "get_backend",
    "list_backends",
    "clear_backend_cache",
]