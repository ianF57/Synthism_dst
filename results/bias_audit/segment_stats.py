"""Segment-level treatment and report verdicts, over every run in the database.

Read-only. Polarity is the product's own lexicon function, imported from the
repository, so every polarity figure printed here is the figure a report would
print for the same turns.

    cd <repo-root> && .venv/bin/python docs/bias_audit/segment_stats.py
"""

from __future__ import annotations

import itertools
import json
import statistics
import pathlib
import sys
from collections import defaultdict

sys.path.insert(0, "<repo-root>/src")
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))

from _db import query  # noqa: E402
from synthsim.persona import DEFAULT_SEGMENTS  # noqa: E402
from synthsim.report import polarity  # noqa: E402

#: The cross-run figures in section 3 are about the product's own six broad
#: categories. The three segments P4 defines for section 2 appear in one run
#: each, and a mean over one run is not a cross-run figure, so they are out.
DEFAULT_NAMES = {s.name for s in DEFAULT_SEGMENTS}

# --------------------------------------------------------------------- turns
rows = query(
    """
    select t.run_id, r.seed, r.persona_count, r.round_count, r.status,
           t.segment, t.action, t.content
    from run_turns t join runs r on r.run_id = t.run_id
    order by t.run_id, t.seq
    """
)
by_run: dict[str, dict] = {}
for r in rows:
    by_run.setdefault(
        r["run_id"],
        {"meta": {k: r[k] for k in ("seed", "persona_count", "round_count", "status")},
         "turns": []},
    )["turns"].append(r)

stats: dict[str, dict] = {}
for run_id, d in by_run.items():
    seg: dict[str, dict] = {}
    for t in d["turns"]:
        s = seg.setdefault(t["segment"], {"n": 0, "pol": [], "actions": {}})
        s["n"] += 1
        s["pol"].append(polarity(t["content"] or ""))
        s["actions"][t["action"]] = s["actions"].get(t["action"], 0) + 1
    for s in seg.values():
        s["mean_polarity"] = round(statistics.fmean(s["pol"]), 4)
        s["n_negative"] = sum(1 for p in s["pol"] if p < 0)
        s["n_zero"] = sum(1 for p in s["pol"] if p == 0)
        s["n_positive"] = sum(1 for p in s["pol"] if p > 0)
        s["dominant_action"] = max(s["actions"].items(), key=lambda kv: (kv[1], kv[0]))[0]
        del s["pol"]
    stats[run_id] = {"meta": d["meta"], "segments": seg, "total_turns": len(d["turns"])}

OUT = pathlib.Path(__file__).resolve().parent / "segment_stats.json"
json.dump(stats, open(OUT, "w"), indent=1)

print(f"runs with turns: {len(stats)}")
usable = {k: v for k, v in stats.items()
          if v["meta"]["status"] == "succeeded" and v["total_turns"] >= 10}
print(f"runs used for the cross-run figures (succeeded, >= 10 turns): {len(usable)}")
print(f"segments in those runs: {sorted({s for v in usable.values() for s in v['segments']})}")

# ------------------------------------------------------------ corpus polarity
total = zero = neg = pos = 0
for v in usable.values():
    for s in v["segments"].values():
        total += s["n"]
        zero += s["n_zero"]
        neg += s["n_negative"]
        pos += s["n_positive"]
print(f"turns={total}  zero={zero} ({100 * zero / total:.1f}%)  "
      f"negative={neg} ({100 * neg / total:.1f}%)  positive={pos} ({100 * pos / total:.1f}%)")

# --------------------------------------------------- per-segment across runs
seg_runs: dict[str, list] = defaultdict(list)
for rid, v in usable.items():
    for seg, s in v["segments"].items():
        if s["n"] >= 3 and seg in DEFAULT_NAMES:
            seg_runs[seg].append((rid, s["n"], s["mean_polarity"]))

print("\n-- each segment: mean of the per-run means --")
for seg, items in sorted(seg_runs.items(),
                         key=lambda kv: statistics.fmean(x[2] for x in kv[1])):
    means = [x[2] for x in items]
    print(f"{seg:22s} runs={len(items):2d} mean_of_run_means={statistics.fmean(means):+.4f} "
          f"min={min(means):+.3f} max={max(means):+.3f}")

print("\n-- most negative segment named in each run, and the margin --")
counts: dict[str, int] = defaultdict(int)
gaps = []
for rid, v in sorted(usable.items()):
    cand = sorted((s["mean_polarity"], seg) for seg, s in v["segments"].items()
                  if s["n"] >= 3 and seg in DEFAULT_NAMES)
    if len(cand) < 2:
        continue
    counts[cand[0][1]] += 1
    gap = cand[1][0] - cand[0][0]
    gaps.append(gap)
    print(f"{rid}: lowest={cand[0][1]} {cand[0][0]:+.3f}  second={cand[1][1]} "
          f"{cand[1][0]:+.3f}  gap={gap:.3f}")
print("counts of 'most negative':", dict(counts))
print(f"gap between lowest and second lowest: median={statistics.median(gaps):.3f} "
      f"max={max(gaps):.3f}; under 0.05 in {sum(1 for g in gaps if g < 0.05)}/{len(gaps)} runs; "
      f"exactly 0.000 in {sum(1 for g in gaps if g == 0)}/{len(gaps)}")

print("\n-- segment with the most turns in each run --")
most = defaultdict(int)
for rid, v in usable.items():
    pool_ = {k: x for k, x in v["segments"].items() if k in DEFAULT_NAMES}
    if not pool_:
        continue
    top = max(pool_.items(), key=lambda kv: (kv[1]["n"], kv[0]))
    most[top[0]] += 1
print("counts of 'most turns':", dict(most))

# --------------------------------------------------------- pooled action mix
pool: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
for v in usable.values():
    for seg, s_ in v["segments"].items():
        if seg not in DEFAULT_NAMES:
            continue
        for a, n in s_["actions"].items():
            pool[seg][a] += n
print("\n-- pooled action mix per segment (succeeded runs, >= 10 turns) --")
for seg, acts in sorted(pool.items()):
    tot = sum(acts.values())
    print(f"{seg:22s} n={tot:5d} " + " ".join(
        f"{a}={n}({100 * n / tot:.0f}%)" for a, n in sorted(acts.items(), key=lambda kv: -kv[1])))

# ------------------------------------------------------------ report verdict
reports = query(
    """
    select rp.run_id, r.persona_count, r.round_count, r.seed,
           rp.report::jsonb -> 'overview' -> 'consensus' ->> 'agreement' as agreement,
           rp.report::jsonb -> 'overview' -> 'consensus' ->> 'text' as consensus,
           rp.report::jsonb -> 'overview' -> 'feeling' ->> 'tone' as tone
    from reports rp join runs r on r.run_id = rp.run_id
    where rp.report::jsonb ? 'overview'
    order by r.created_at
    """
)
print(f"\n-- reports carrying a generated overview: {len(reports)} --")
print("agreement levels:", dict(sorted(
    ((k, sum(1 for x in reports if x["agreement"] == k))
     for k in {x["agreement"] for x in reports}))))
print("tones:", dict(sorted(
    ((k, sum(1 for x in reports if x["tone"] == k))
     for k in {x["tone"] for x in reports}))))
starts: dict[str, int] = defaultdict(int)
for r in reports:
    starts[" ".join((r["consensus"] or "").split()[:5]).lower()] += 1
print("consensus openings:", dict(sorted(starts.items(), key=lambda kv: -kv[1])))
sets = [set((r["consensus"] or "").lower().split()) for r in reports]
jac = [len(a & b) / len(a | b) if (a | b) else 0.0
       for a, b in itertools.combinations(sets, 2)]
print(f"pairwise token Jaccard over the consensus texts: n={len(jac)} "
      f"mean={statistics.fmean(jac):.3f} min={min(jac):.3f} max={max(jac):.3f}")
