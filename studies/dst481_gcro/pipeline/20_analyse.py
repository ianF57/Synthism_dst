"""Distributional analysis for the DST481 C0/C1 study (v2).

Reports per-domain JS, uniform baseline, per-seed deltas, within-seed paired
agent-bootstrap intervals, range across seeds, oracle noise floors, ER noise
floors and the exploratory ablations.  All quoted values are written to
results/registry.json.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DERIVED = ROOT / "data" / "derived"
OUT = ROOT / "results" / "processed"
EPS = 1e-6
B = 10_000
ORACLE_DRAWS = 1_000


def load_domains() -> dict:
    return json.loads((DERIVED / "domains.json").read_text())


def probs(counter: Counter, categories: list[str]) -> np.ndarray:
    n = sum(counter.get(c, 0) for c in categories)
    if n == 0:
        return np.full(len(categories), 1.0 / len(categories))
    return np.array([counter.get(c, 0) / n for c in categories], dtype=float)


def smooth(p: np.ndarray, eps: float = EPS) -> np.ndarray:
    return (p + eps) / (1.0 + eps * len(p))


def kl(p: np.ndarray, q: np.ndarray) -> float:
    p, q = smooth(p), smooth(q)
    return float(np.sum(p * np.log2(p / q)))


def js(p: np.ndarray, q: np.ndarray) -> float:
    m = 0.5 * (smooth(p) + smooth(q))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def tv(p: np.ndarray, q: np.ndarray) -> float:
    return float(0.5 * np.sum(np.abs(p - q)))


def emd(p: np.ndarray, q: np.ndarray) -> float:
    return float(np.sum(np.abs(np.cumsum(p) - np.cumsum(q))))


def entropy(p: np.ndarray) -> float:
    p = smooth(p)
    return float(-np.sum(p * np.log2(p)))


def metrics(p: np.ndarray, q: np.ndarray) -> dict:
    hp, hq = entropy(p), entropy(q)
    k = len(p)
    scores = np.arange(k - 1, -1, -1, dtype=float)
    return {
        "js": js(p, q), "sqrt_js": math.sqrt(max(js(p, q), 0.0)),
        "kl_p_q": kl(p, q), "tv": tv(p, q), "emd": emd(p, q),
        "mean_bias": float(np.sum(q * scores) - np.sum(p * scores)),
        "entropy_q": hq, "entropy_p": hp,
        "entropy_norm_q": hq / math.log2(k), "entropy_norm_p": hp / math.log2(k),
        "er": hq / hp if hp > 0 else float("nan"),
        "coverage_q": int(np.sum(q > 0)), "modal_share_q": float(np.max(q)),
        "modal_share_p": float(np.max(p)),
        "gini_simpson_q": float(1 - np.sum(q ** 2)),
        "gini_simpson_p": float(1 - np.sum(p ** 2)),
    }


def oracle_floor(p: np.ndarray, n: int, rng: np.random.Generator) -> dict:
    js_vals, er_vals = [], []
    hp = entropy(p)
    for _ in range(ORACLE_DRAWS):
        draw = rng.multinomial(n, p) / n
        js_vals.append(js(p, draw))
        er_vals.append(entropy(draw) / hp)
    j, e = np.array(js_vals), np.array(er_vals)
    return {
        "js_mean": float(j.mean()), "js_sd": float(j.std(ddof=1)),
        "js_p95": float(np.percentile(j, 95)),
        "er_mean": float(e.mean()), "er_sd": float(e.std(ddof=1)),
        "er_lo": float(np.percentile(e, 2.5)), "er_hi": float(np.percentile(e, 97.5)),
        "n_draws": ORACLE_DRAWS, "n_sample": n,
    }


def boot_seed_delta(q0: np.ndarray, q1: np.ndarray, n: int, p: np.ndarray, rng, draws: int = B):
    vals = []
    for _ in range(draws):
        a = rng.multinomial(n, q0) / n
        b = rng.multinomial(n, q1) / n
        vals.append(js(p, a) - js(p, b))
    arr = np.array(vals)
    return float(np.median(arr)), float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))


def boot_median_delta(seed_q0: dict, seed_q1: dict, seed_n: dict, p: np.ndarray, rng, draws: int = B):
    seeds = sorted(seed_q0)
    vals = []
    for _ in range(draws):
        ds = []
        for s in seeds:
            a = rng.multinomial(seed_n[s], seed_q0[s]) / seed_n[s]
            b = rng.multinomial(seed_n[s], seed_q1[s]) / seed_n[s]
            ds.append(js(p, a) - js(p, b))
        vals.append(float(np.median(ds)))
    arr = np.array(vals)
    return float(np.median(arr)), float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))


def ablation_metrics(path: Path, domains: dict) -> tuple[list[dict], list[dict]]:
    if not path.exists():
        return [], []
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    rows = [r for r in rows if r.get("parse_status") == "ok"]
    metrics_rows, compare_rows = [], []
    for domain, meta in domains.items():
        cats = [c["label"] for c in meta["categories"]]
        p = np.array([c["p"] for c in meta["categories"]], dtype=float)
        for condition in ("A1_household", "A2_passages", "A3_neutral"):
            sub = [r for r in rows if r["domain"] == domain and r["condition"] == condition]
            if not sub:
                continue
            q = probs(Counter(r["parsed_category"] for r in sub), cats)
            m = metrics(p, q)
            metrics_rows.append({
                "domain": domain, "condition": condition, "n": len(sub),
                "prompt_chars_mean": float(np.mean([r.get("prompt_chars", 0) for r in sub])),
                **m,
            })
        # Descriptive differences to C0 and C1 are computed in the text from
        # the formal pooled values; the ablation table reports absolute JS/ER.
    return metrics_rows, compare_rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", default="results/raw/formal_deepseek.jsonl")
    ap.add_argument("--ablations", default="results/raw/ablations_deepseek.jsonl")
    ap.add_argument("--seed", type=int, default=20261116)
    args = ap.parse_args()

    raw_rows = [json.loads(line) for line in Path(args.trace).read_text().splitlines() if line.strip()]
    rows = [r for r in raw_rows if r.get("parse_status") == "ok"]
    direct_path = ROOT / "results" / "raw" / "direct_deepseek.jsonl"
    direct_rows = []
    if direct_path.exists():
        direct_rows = [json.loads(line) for line in direct_path.read_text().splitlines() if line.strip()]
        direct_rows = [r for r in direct_rows if r.get("parse_status") == "ok"]
    baseline_rows = []
    domains = load_domains()
    rng = np.random.default_rng(args.seed)
    OUT.mkdir(parents=True, exist_ok=True)

    metric_rows, delta_rows, decision_rows, floor_rows, dist_rows = [], [], [], [], []

    for domain, meta in domains.items():
        cats = [c["label"] for c in meta["categories"]]
        p = np.array([c["p"] for c in meta["categories"]], dtype=float)
        floor = oracle_floor(p, n=300, rng=rng)
        floor_rows.append({"domain": domain, **floor})

        seeds = sorted({r["seed"] for r in rows if r["domain"] == domain})
        q_pool, n_pool = {}, {}
        for condition in ("C0", "C1"):
            cond = [r for r in rows if r["domain"] == domain and r["condition"] == condition]
            q_pool[condition] = probs(Counter(r["parsed_category"] for r in cond), cats)
            n_pool[condition] = len(cond)
            for cat, prob in zip(cats, q_pool[condition]):
                dist_rows.append({"domain": domain, "seed": "pooled", "condition": condition,
                                  "category": cat, "p": float(prob)})

        js_c0 = js(p, q_pool["C0"])
        js_c1 = js(p, q_pool["C1"])
        js_uniform = js(p, np.full(len(cats), 1 / len(cats)))
        q_direct = probs(Counter(r["parsed_category"] for r in direct_rows if r["domain"] == domain), cats) if direct_rows else None
        js_direct = js(p, q_direct) if q_direct is not None else None
        baseline_rows.append({"domain": domain, "baseline": "uniform", "js": js_uniform})
        if js_direct is not None:
            baseline_rows.append({"domain": domain, "baseline": "direct_llm", "js": js_direct})
        er_c0 = entropy(q_pool["C0"]) / entropy(p)
        er_c1 = entropy(q_pool["C1"]) / entropy(p)

        seed_q0, seed_q1, seed_n = {}, {}, {}
        for seed in seeds:
            c0 = [r for r in rows if r["domain"] == domain and r["seed"] == seed and r["condition"] == "C0"]
            c1 = [r for r in rows if r["domain"] == domain and r["seed"] == seed and r["condition"] == "C1"]
            q0 = probs(Counter(r["parsed_category"] for r in c0), cats)
            q1 = probs(Counter(r["parsed_category"] for r in c1), cats)
            seed_q0[seed], seed_q1[seed], seed_n[seed] = q0, q1, len(c0)
            d = js(p, q0) - js(p, q1)
            med, lo, hi = boot_seed_delta(q0, q1, len(c0), p, rng, draws=2_000)
            delta_rows.append({"domain": domain, "seed": seed, "js_c0": js(p, q0), "js_c1": js(p, q1),
                               "delta_js": d, "boot_med": med, "boot_lo": lo, "boot_hi": hi})
            for cat, prob in zip(cats, q0):
                dist_rows.append({"domain": domain, "seed": seed, "condition": "C0", "category": cat, "p": float(prob)})
            for cat, prob in zip(cats, q1):
                dist_rows.append({"domain": domain, "seed": seed, "condition": "C1", "category": cat, "p": float(prob)})

        deltas = [r["delta_js"] for r in delta_rows if r["domain"] == domain]
        med_delta = float(np.median(deltas))
        paired_med, paired_lo, paired_hi = boot_median_delta(seed_q0, seed_q1, seed_n, p, rng, draws=B)
        seed_min, seed_max = float(np.min(deltas)), float(np.max(deltas))
        delta_over_floor = med_delta / floor["js_sd"] if floor["js_sd"] else float("nan")

        if med_delta > floor["js_sd"] and paired_lo > 0:
            decision = "SUPPORTED"
        elif med_delta < -floor["js_sd"] and paired_hi < 0:
            decision = "WORSE"
        elif abs(med_delta) <= floor["js_sd"]:
            decision = "SIMILAR"
        else:
            decision = "INCONCLUSIVE"

        uniform_beats_c0 = js_uniform < js_c0
        uniform_beats_c1 = js_uniform < js_c1
        if uniform_beats_c0 and uniform_beats_c1:
            uniform_vs_both = "Uniform better than both"
        elif not uniform_beats_c0 and not uniform_beats_c1:
            uniform_vs_both = "C0/C1 better than uniform"
        else:
            uniform_vs_both = "Mixed"
        if uniform_beats_c0 and uniform_beats_c1:
            p1_domain = "NOT SUPPORTED (uniform better)"
        elif decision == "SUPPORTED":
            p1_domain = "SUPPORTED vs C0 only"
        else:
            p1_domain = decision

        er_c0_seed = []
        er_c1_seed = []
        for seed in seeds:
            er_c0_seed.append(entropy(seed_q0[seed]) / entropy(p))
            er_c1_seed.append(entropy(seed_q1[seed]) / entropy(p))
        closer = abs(1 - er_c1) < abs(1 - er_c0)
        improvement = abs(1 - er_c0) - abs(1 - er_c1)
        p2_direction = "CLOSER" if closer else "FARTHER"
        p2_magnitude = "NEGLIGIBLE" if max(er_c0, er_c1) < 0.8 or improvement < 0.10 else "MATERIAL"

        decision_rows.append({
            "domain": domain,
            "js_c0": js_c0, "js_c1": js_c1, "js_uniform": js_uniform,
            "js_direct_llm": js_direct,
            "median_delta_js": med_delta,
            "paired_ci_lo": paired_lo, "paired_ci_hi": paired_hi,
            "seed_min": seed_min, "seed_max": seed_max,
            "oracle_sd": floor["js_sd"], "delta_over_floor": delta_over_floor,
            "decision": decision, "p1_domain": p1_domain,
            "uniform_beats_c0": uniform_beats_c0, "uniform_beats_c1": uniform_beats_c1,
            "uniform_vs_both": uniform_vs_both,
            "uniform_better_short": "Yes" if (uniform_beats_c0 and uniform_beats_c1) else "No",
            "er_c0": er_c0, "er_c1": er_c1,
            "er_c0_min": float(np.min(er_c0_seed)), "er_c0_max": float(np.max(er_c0_seed)),
            "er_c1_min": float(np.min(er_c1_seed)), "er_c1_max": float(np.max(er_c1_seed)),
            "er_oracle_sd": floor["er_sd"], "er_oracle_lo": floor["er_lo"], "er_oracle_hi": floor["er_hi"],
            "p2_direction": p2_direction, "p2_magnitude": p2_magnitude,
            "p2_improvement": improvement,
        })
        metric_rows.append({"domain": domain, "seed": "pooled", "condition": "C0", "n": n_pool["C0"], **metrics(p, q_pool["C0"])})
        metric_rows.append({"domain": domain, "seed": "pooled", "condition": "C1", "n": n_pool["C1"], **metrics(p, q_pool["C1"])})

    def write_csv(path: Path, rows_: list[dict]) -> None:
        if not rows_:
            return
        keys: list[str] = []
        for row in rows_:
            for k in row:
                if k not in keys:
                    keys.append(k)
        with path.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows_)

    write_csv(OUT / "domain_metrics.csv", metric_rows)
    write_csv(OUT / "paired_deltas.csv", delta_rows)
    write_csv(OUT / "oracle_floor.csv", floor_rows)
    write_csv(OUT / "decision_table.csv", decision_rows)
    write_csv(OUT / "distributions.csv", dist_rows)

    abl, _ = ablation_metrics(Path(args.ablations), domains)
    write_csv(OUT / "ablation_metrics.csv", abl)
    write_csv(OUT / "baseline_metrics.csv", baseline_rows)

    supported = sum(1 for r in decision_rows if r["decision"] == "SUPPORTED")
    worse = sum(1 for r in decision_rows if r["decision"] == "WORSE")
    uniform_both = sum(1 for r in decision_rows if r["uniform_beats_c0"] and r["uniform_beats_c1"])
    p2_closer = sum(1 for r in decision_rows if r["p2_direction"] == "CLOSER")
    p2_material = sum(1 for r in decision_rows if r["p2_magnitude"] == "MATERIAL")
    overall_p1 = (
        f"NOT SUPPORTED — the uniform baseline beats both conditions in {uniform_both} of 4 domains; "
        f"{supported} of 4 domains is supported relative to C0 only"
    )
    overall_p2 = "DIRECTIONAL, NEGLIGIBLE" if p2_closer >= 3 and p2_material == 0 else "MIXED"
    best = max(decision_rows, key=lambda r: r["median_delta_js"])
    worst = min(decision_rows, key=lambda r: r["median_delta_js"])

    calls = len(raw_rows)
    parsed = len(rows)
    latencies = [r["latency_ms"] for r in raw_rows if r.get("latency_ms") is not None]
    summary = {
        "trace": args.trace,
        "n_calls": calls, "n_rows": parsed,
        "parse_fail_rate": (calls - parsed) / calls if calls else 0.0,
        "prompt_tokens": int(sum(r.get("prompt_tokens") or 0 for r in raw_rows)),
        "completion_tokens": int(sum(r.get("completion_tokens") or 0 for r in raw_rows)),
        "median_latency_ms": float(np.median(latencies)) if latencies else 0.0,
        "seeds": sorted({r["seed"] for r in rows}),
        "decisions": decision_rows,
        "overall_p1": overall_p1,
        "overall_p2": overall_p2,
        "supported_domains": supported, "worse_domains": worse,
        "uniform_both_domains": uniform_both, "p2_closer_domains": p2_closer,
        "generated": datetime.now(timezone.utc).isoformat(),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    registry = {
        "_meta": {
            "generated": summary["generated"], "trace": args.trace,
            "trace_sha256": hashlib.sha256(Path(args.trace).read_bytes()).hexdigest(),
            "script": "pipeline/20_analyse.py", "n_rows": parsed,
        }
    }
    for r in decision_rows:
        for k, v in r.items():
            registry[f"{r['domain']}.{k}"] = v
    for m in metric_rows:
        d, c = m["domain"], m["condition"]
        for k, v in m.items():
            if k in ("domain", "seed", "condition"):
                continue
            registry[f"{d}.{c}.{k}"] = v
    for r in delta_rows:
        for k, v in r.items():
            if k in ("domain", "seed"):
                continue
            registry[f"{r['domain']}.seed{r['seed']}.{k}"] = v
    for f in floor_rows:
        for k, v in f.items():
            if k != "domain":
                registry[f"{f['domain']}.oracle.{k}"] = v
    for b in baseline_rows:
        registry[f"{b['domain']}.baseline_{b['baseline']}.js"] = b["js"]
    for m in abl:
        d, c = m["domain"], m["condition"]
        for k, v in m.items():
            if k in ("domain", "condition"):
                continue
            registry[f"{d}.{c}.{k}"] = v
    registry.update({
        "overall_p1": overall_p1, "overall_p2": overall_p2,
        "p1_short": f"NOT SUPPORTED (uniform better in {uniform_both}/4)",
        "max_improvement_domain": best["domain"],
        "max_improvement": best["median_delta_js"],
        "max_worsening_domain": worst["domain"],
        "max_worsening": worst["median_delta_js"],
        "c0_js_mean": float(np.mean([r["js_c0"] for r in decision_rows])),
        "c1_js_mean": float(np.mean([r["js_c1"] for r in decision_rows])),
        "direct_js_mean": float(np.mean([r["js_direct_llm"] for r in decision_rows if r["js_direct_llm"] is not None])) if direct_rows else None,
        "p2_short": overall_p2,
        "supported_domains": supported, "worse_domains": worse,
        "uniform_both_domains": uniform_both, "p2_closer_domains": p2_closer,
        "N_CALLS": calls, "N_ROWS": parsed,
        "PARSE_RATE": parsed / calls if calls else 0.0,
        "PARSE_FAIL_RATE": (calls - parsed) / calls if calls else 0.0,
        "PROMPT_TOKENS": summary["prompt_tokens"],
        "COMPLETION_TOKENS": summary["completion_tokens"],
        "MEDIAN_LATENCY_MS": summary["median_latency_ms"],
        "RUN_MINUTES": None,
    })
    for condition in ("C0", "C1"):
        cond = [r for r in raw_rows if r.get("condition") == condition]
        registry[f"run.{condition.lower()}_calls"] = len(cond)
        registry[f"run.{condition.lower()}_parsed"] = sum(1 for r in cond if r.get("parse_status") == "ok")
        registry[f"run.{condition.lower()}_failed"] = sum(1 for r in cond if r.get("parse_status") != "ok")
        registry[f"run.{condition.lower()}_retried"] = sum(1 for r in cond if (r.get("n_retries") or 0) > 0)
    (ROOT / "results" / "registry.json").write_text(json.dumps(registry, indent=2, ensure_ascii=False))
    print(json.dumps({k: summary[k] for k in [
        "n_calls", "n_rows", "parse_fail_rate", "seeds", "overall_p1", "overall_p2",
        "supported_domains", "worse_domains", "uniform_both_domains", "p2_closer_domains",
    ]}, indent=2))


if __name__ == "__main__":
    main()
