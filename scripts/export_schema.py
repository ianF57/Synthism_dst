#!/usr/bin/env python
"""Regenerate docs/report.schema.json from the Report Pydantic model.

Run after any schema change:  make schema

Keeping the schema generated (rather than hand-written) is what stops the
document and the validator from drifting apart.
"""

from __future__ import annotations

import json
from pathlib import Path

from synthsim.report import ReportBuilder

OUT = Path(__file__).resolve().parents[1] / "docs" / "report.schema.json"


def main() -> int:
    schema = ReportBuilder.json_schema()
    schema["$schema"] = "https://json-schema.org/draft/2020-12/schema"
    schema["title"] = "synthsim simulation report"
    schema["description"] = (
        "Report produced by synthsim. Every claim cites at least one "
        "round/agent-turn in the trace it came from. Output is synthetic and "
        "not validated."
    )
    OUT.write_text(json.dumps(schema, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({len(json.dumps(schema))} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
