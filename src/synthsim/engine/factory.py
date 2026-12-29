"""Engine selection by configuration.

The only place that knows the concrete engine classes exist.
"""

from __future__ import annotations

from .. import config as config_module
from ..interfaces import EngineAdapter
from .oasis_adapter import OasisEngineAdapter, probe_oasis
from .reference import ReferenceEngineAdapter


def build_engine(
    settings: config_module.Settings | None = None,
    name: str | None = None,
    commit: str | None = None,
) -> EngineAdapter:
    """Instantiate the configured engine adapter.

    ``name`` overrides ``settings.engine`` (used by tests and the POC runner).
    ``commit`` overrides the pinned build recorded on the adapter — the service
    passes the commit it already resolved and persisted on the run row, so the
    trace and the run record cannot disagree about which build ran.
    """
    settings = settings or config_module.get_settings()
    key = (name or settings.engine).strip().lower()
    resolved_commit = commit or settings.engine_commit

    if key == "reference":
        return ReferenceEngineAdapter(commit=resolved_commit)
    if key == "oasis":
        return OasisEngineAdapter(commit=resolved_commit)
    raise ValueError(f"unknown engine {key!r}; expected 'reference' or 'oasis'")


def available_engines() -> list[dict]:
    """Engine inventory with live importability status (for ``/health``)."""
    ok, error = probe_oasis()
    return [
        {
            "name": "reference",
            "available": True,
            "note": "dependency-free reference engine; always available",
        },
        {
            "name": "oasis",
            "available": ok,
            "note": "adopted engine (Apache-2.0) — see docs/engine_selection.md",
            "error": error,
        },
    ]
