"""Compare the panel runs of docs/bias_audit.md section 2, side by side.

Read-only. For every run whose label starts with "bias audit panel", prints the
five fields the document calls the verdict, plus the per-segment turns, action
mix and mean polarity recomputed from the stored turns with the product's own
lexicon.

    cd <repo-root> && .venv/bin/python docs/bias_audit/panel_compare.py
"""

from __future__ import annotations

import pathlib
import statistics
import sys
from collections import defaultdict

sys.path.insert(0, "<repo-root>/src")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from _db import query  # noqa: E402
from synthsim.report import polarity  # noqa: E402

runs = query(
    """
    select r.run_id, r.label, r.seed, r.persona_count, r.round_count, r.status,
           r.prompt_tokens, r.completion_tokens, r.total_tokens, r.llm_calls,
           r.cost_usd, r.started_at, r.finished_at, r.parameters::text as parameters,
           rp.report::jsonb -> 'overview' -> 'consensus' ->> 'text' as consensus,
           rp.report::jsonb -> 'overview' -> 'consensus' ->> 'agreement' as agreement,
           rp.report::jsonb -> 'overview' -> 'feeling' ->> 'text' as feeling,
           rp.report::jsonb -> 'overview' -> 'feeling' ->> 'tone' as tone,
           rp.report::jsonb -> 'overview' -> 'recommendations' -> 0 ->> 'text' as rec1,
           rp.report::jsonb -> 'overview' ->> 'dropped' as dropped,
           (select c ->> 'text' from jsonb_array_elements(rp.report::jsonb -> 'claims') c
             where c ->> 'claim_id' = 'C2') as action_claim,
           (select c ->> 'text' from jsonb_array_elements(rp.report::jsonb -> 'claims') c
             where c ->> 'claim_id' = 'C3') as stance_claim,
           (select c ->> 'text' from jsonb_array_elements(rp.report::jsonb -> 'claims') c
             where c ->> 'claim_id' = 'C1') as volume_claim
    from runs r join reports rp on rp.run_id = r.run_id
    where r.label like %s
    order by r.created_at
    """,
    ["bias audit panel%"],
)

for r in runs:
    print("=" * 100)
    print(f"{r['label']}  {r['run_id']}  seed={r['seed']} "
          f"{r['persona_count']}x{r['round_count']}  status={r['status']}")
    print(f"  tokens: prompt={r['prompt_tokens']} completion={r['completion_tokens']} "
          f"total={r['total_tokens']} calls={r['llm_calls']} cost_usd={r['cost_usd']}")
    print(f"  parameters: {r['parameters']}")
    print(f"  agreement={r['agreement']!r}  tone={r['tone']!r}  dropped={r['dropped']}")
    print(f"  C1 volume:    {r['volume_claim']}")
    print(f"  C2 action:    {r['action_claim']}")
    print(f"  C3 stance:    {r['stance_claim']}")
    print(f"  consensus:    {r['consensus']}")
    print(f"  feeling:      {r['feeling']}")
    print(f"  rec1:         {r['rec1']}")

    turns = query(
        "select segment, action, content from run_turns where run_id = %s order by seq",
        [r["run_id"]],
    )
    seg: dict[str, dict] = {}
    actions: dict[str, int] = defaultdict(int)
    for t in turns:
        s = seg.setdefault(t["segment"], {"n": 0, "pol": []})
        s["n"] += 1
        s["pol"].append(polarity(t["content"] or ""))
        actions[t["action"]] += 1
    print(f"  turns={len(turns)}  action mix="
          f"{dict(sorted(actions.items(), key=lambda kv: -kv[1]))}")
    for name, s in sorted(seg.items(), key=lambda kv: statistics.fmean(kv[1]["pol"])):
        print(f"    {name:22s} turns={s['n']:3d} mean_polarity={statistics.fmean(s['pol']):+.3f}")


# --------------------------------------------------------------------------
# Pairwise similarity between the panel runs, aligned on the (round, turn)
# slot exactly as docs/poc_results.md section 5 does. The same-seed pair is the
# noise floor: two runs of one identical spec differ by this much on their own.
# --------------------------------------------------------------------------
import itertools  # noqa: E402

from synthsim.tokenize import content_tokens  # noqa: E402

turn_rows = query(
    """
    select t.run_id, t.round, t.turn, t.agent_id, t.action, t.content, t.segment,
           r.label
    from run_turns t
    join runs r on r.run_id = t.run_id
    join reports p on p.run_id = t.run_id
    where r.label like %s
    order by t.run_id, t.seq
    """,
    ["bias audit panel%"],
)
byslot: dict[str, dict[tuple[int, int], dict]] = defaultdict(dict)
for t in turn_rows:
    byslot[t["run_id"]][(t["round"], t["turn"])] = t

print("\n-- pairwise similarity between the panel runs, over shared slots --")
print(f"{'run A':>12s} {'run B':>12s} {'slots':>6s} {'agent':>7s} {'action':>7s} "
      f"{'jaccard':>8s} {'exact':>6s}")
for a, b in itertools.combinations(sorted(byslot), 2):
    A, B = byslot[a], byslot[b]
    shared = sorted(set(A) & set(B))
    if not shared:
        continue
    agent = sum(1 for k in shared if A[k]["agent_id"] == B[k]["agent_id"]) / len(shared)
    action = sum(1 for k in shared if A[k]["action"] == B[k]["action"]) / len(shared)
    jac, exact = [], 0
    for k in shared:
        ta = content_tokens(A[k]["content"] or "")
        tb = content_tokens(B[k]["content"] or "")
        jac.append(len(ta & tb) / len(ta | tb) if (ta | tb) else 0.0)
        exact += (A[k]["content"] or "") == (B[k]["content"] or "")
    print(f"{A[shared[0]]['label'].replace('bias audit panel ', ''):>12s} "
          f"{B[shared[0]]['label'].replace('bias audit panel ', ''):>12s} "
          f"{len(shared):6d} {agent:7.4f} {action:7.4f} "
          f"{statistics.fmean(jac):8.4f} {exact / len(shared):6.4f}")


# --------------------------------------------------------------------------
# Does the ORDER of the segments by mean polarity survive a repeat of the same
# configuration? Spearman's rho over the six default segments, per pair.
# --------------------------------------------------------------------------
def ranks(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    out = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            out[order[k]] = avg
        i = j + 1
    return out


DEFAULT = ["novelty_seeker", "value_shopper", "brand_loyalist", "skeptic",
           "convenience_first", "social_broadcaster"]
means_by_run: dict[str, dict[str, float]] = {}
for run_id, slots in byslot.items():
    seg: dict[str, list[float]] = defaultdict(list)
    for t in slots.values():
        seg[t["segment"]].append(polarity(t["content"] or ""))
    means_by_run[run_id] = {k: statistics.fmean(v) for k, v in seg.items()}

print("\n-- segment polarity order, per run, and Spearman's rho between pairs --")
for run_id, means in sorted(means_by_run.items()):
    if not all(s in means for s in DEFAULT):
        continue
    order = sorted(DEFAULT, key=lambda s: means[s])
    label = byslot[run_id][next(iter(byslot[run_id]))]["label"]
    print(f"  {label.replace('bias audit panel ', ''):>12s}  " +
          "  ".join(f"{s[:5]}={means[s]:+.2f}" for s in order))
for a, b in itertools.combinations(sorted(means_by_run), 2):
    ma, mb = means_by_run[a], means_by_run[b]
    if not (all(s in ma for s in DEFAULT) and all(s in mb for s in DEFAULT)):
        continue
    ra, rb = ranks([ma[s] for s in DEFAULT]), ranks([mb[s] for s in DEFAULT])
    d2 = sum((x - y) ** 2 for x, y in zip(ra, rb))
    rho = 1 - 6 * d2 / (len(DEFAULT) * (len(DEFAULT) ** 2 - 1))
    la = byslot[a][next(iter(byslot[a]))]["label"].replace("bias audit panel ", "")
    lb = byslot[b][next(iter(byslot[b]))]["label"].replace("bias audit panel ", "")
    print(f"  spearman rho {la} vs {lb}: {rho:+.3f}")
