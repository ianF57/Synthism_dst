"""Engine adapters.

``reference`` — a small, deterministic, dependency-free in-process engine.
``oasis``     — wraps CAMEL-AI OASIS, the adopted engine (see
                docs/engine_selection.md).

Both satisfy :class:`synthsim.interfaces.EngineAdapter`, so the rest of the
service never imports either directly.
"""

from .factory import build_engine, available_engines

__all__ = ["build_engine", "available_engines"]
