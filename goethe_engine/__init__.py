__version__ = "0.4.0"
_LAZY = {"Backend": "core.backend", "Caps": "core.backend", "KVGeometry": "core.backend", "Work": "core.backend", "Engine": "core.engine",
         "RequestOutput": "core.engine", "SamplingParams": "core.sampling", "Config": "core.scheduler"}


def __getattr__(name):   # lazy: the index and pack CLIs must not import torch
    if name in _LAZY:
        import importlib
        return getattr(importlib.import_module(f".{_LAZY[name]}", __name__), name)
    raise AttributeError(name)
