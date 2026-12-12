"""The upstream-ready footprint guard (pure numpy), loaded by path: dimos 0.0.14 has no such module.
Shared by connection.py (teleop guard) and recovery.py (turn / reverse checks); no DimOS import."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

F = Path(__file__).resolve().parent / "footprint_guard.py"  # written as a DimOS module (dimos/navigation/teleop_guard), kept here


def _load():
    name = "go2dimos_footprint_guard"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, F)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # dataclasses look the module up by name
    spec.loader.exec_module(mod)
    return mod


GUARD = _load()
