"""Loading a function a user named, on the command line or in an exported test case."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def load_callable(spec: str) -> Any:
    """``package.module:function`` (or ``path/to/file.py:function``) -> the function."""
    import importlib
    import importlib.util
    import sys

    target, sep, attr = spec.rpartition(":")
    if not sep or not target or not attr:
        raise ValueError("use module:function, e.g. myapp.rag:answer")
    if target.endswith(".py"):
        location = Path(target).resolve()
        loaded = importlib.util.spec_from_file_location(location.stem, location)
        if loaded is None or loaded.loader is None:
            raise ImportError(f"cannot load {target}")
        module = importlib.util.module_from_spec(loaded)
        loaded.loader.exec_module(module)
    else:
        if str(Path.cwd()) not in sys.path:
            sys.path.insert(0, str(Path.cwd()))
        module = importlib.import_module(target)
    fn = getattr(module, attr)
    if not callable(fn):
        raise ValueError(f"{attr} is not callable")
    return fn
