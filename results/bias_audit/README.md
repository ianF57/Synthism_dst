# Diagnostic Bias Audit Artifacts

This directory preserves the recorded data and analysis scripts from SynthSim's
first diagnostic generator audit (2026-10-16), documented in
[`docs/bias_audit.md`](../../docs/bias_audit.md).

## Contents

- `panels.json` — panel specifications (P1, P1bis, P2_weighted, P3_single, P4_custom) used in the panel-composition sensitivity test.
- `segment_stats.json` — per-run, per-segment polarity, action-mix, and turn-count measurements across 35 historical runs.
- `segment_stats.py`, `panel_compare.py`, `archetype_audit.py`, `panel_runs.py`, `seed_probe.py`, `_db.py` — original audit query/execution scripts archived verbatim for methodological transparency.

## Provenance Note

The original scripts queried the development PostgreSQL database in place during
the 2026-10-16 diagnostic pass; `panels.json` and `segment_stats.json` capture
the exact recorded outputs so every table in `docs/bias_audit.md` can be
independently inspected offline without live database access. As stated in
`docs/bias_audit.md`, this audit is a **diagnostic on generated output** and is
**not** a fairness finding or bias clearance.
