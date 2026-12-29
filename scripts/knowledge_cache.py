#!/usr/bin/env python
"""The knowledge cache and the persona library, from an operator's seat.

    python scripts/knowledge_cache.py                 # what is cached, and what is stale
    python scripts/knowledge_cache.py --archetypes     # the persona library, with versions
    python scripts/knowledge_cache.py --purge-expired  # delete what is stale
    python scripts/knowledge_cache.py --purge-key v1:search_result_set:brave ...

Nothing here is a source of truth about the world. A cached entry is aggregated
material that has not been validated, and an archetype is a generated sketch of
an occupation in a region. The report says so, and so does every row.

Why an operator needs this: an expired entry is never served, so it costs a
provider call to rediscover it, and a table that only ever grows is a table that
eventually costs more to read than it saves. ``--stats`` says how many are
expired; ``--purge-expired`` is how they go away.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sqlalchemy import func, select  # noqa: E402

from synthsim.archetypes import archetype_id_for  # noqa: E402
from synthsim.db import session_scope  # noqa: E402
from synthsim.knowledge import purge_expired, purge_key, stats  # noqa: E402
from synthsim.models import PersonaArchetypeRow  # noqa: E402


def _print_stats(session) -> None:
    report = stats(session)
    print(f"knowledge_entries: {report['entries']} total, {report['fresh']} fresh, "
          f"{report['expired']} expired, {report['hits']} hits served from cache")
    for kind, counts in sorted(report["by_kind"].items()):
        print(
            f"  {kind:<20} {counts['entries']:>6} entries  "
            f"{counts['expired']:>6} expired  {counts['hits']:>6} hits"
        )
    if report["expired"]:
        print("  (run --purge-expired to remove the stale rows; they are never served)")


def _print_archetypes(session) -> None:
    rows = list(
        session.execute(
            select(PersonaArchetypeRow).order_by(
                PersonaArchetypeRow.industry,
                PersonaArchetypeRow.region,
                PersonaArchetypeRow.segment,
            )
        ).scalars()
    )
    print(f"persona_archetypes: {len(rows)} entries")
    for row in rows:
        fields = sorted(k for k in (row.attributes or {}) if k != "dropped_fields")
        print(
            f"  {archetype_id_for(row.archetype_key)}  {row.industry} / {row.region} / "
            f"{row.segment}  v{row.version}  basis={row.basis}  "
            f"used {row.hit_count} time(s)  {len(fields)} attribute families"
        )


def _print_keys(session) -> None:
    """Every cache key, with its age. The keys are readable on purpose."""
    from synthsim.models import KnowledgeEntry

    rows = list(
        session.execute(
            select(KnowledgeEntry).order_by(KnowledgeEntry.kind, KnowledgeEntry.cache_key)
        ).scalars()
    )
    for row in rows:
        flag = "EXPIRED" if row.expired else "fresh"
        print(f"  [{flag}] {row.cache_key}  hits={row.hit_count}  expires={row.expires_at}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stats", action="store_true", help="counts by kind (the default)")
    parser.add_argument("--archetypes", action="store_true", help="list the persona library")
    parser.add_argument("--keys", action="store_true", help="list every knowledge cache key")
    parser.add_argument("--purge-expired", action="store_true", help="delete expired entries")
    parser.add_argument("--purge-key", action="append", default=[], help="delete one key")
    parser.add_argument("--kind", default=None, help="restrict --purge-expired to one kind")
    args = parser.parse_args(argv)

    with session_scope() as session:
        if args.purge_expired:
            removed = purge_expired(session, kind=args.kind)
            print(f"purged {removed} expired knowledge entr{'y' if removed == 1 else 'ies'}")
        for key in args.purge_key:
            print(f"purged {purge_key(session, key)} entr(y/ies) under {key}")

        if args.keys:
            _print_keys(session)
        if args.archetypes:
            _print_archetypes(session)
        if args.stats or not (args.keys or args.archetypes):
            _print_stats(session)
            count = session.execute(
                select(func.count()).select_from(PersonaArchetypeRow)
            ).scalar_one()
            print(f"persona_archetypes: {count} entries (--archetypes to list them)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
