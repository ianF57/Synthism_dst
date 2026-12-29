"""Exploratory 3-seed ablations: household-only, passages-only, neutral text.

Usage:
  python pipeline/run_ablations.py --profiles 100 --seeds 3 --out results/raw/ablations.jsonl
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from pipeline.llm_client import OpenCodeClient
from pipeline.retrieval import Retriever
from pipeline.study import (
    DOMAIN_ORDER,
    build_prompt,
    load,
    parse_response,
    sample_profiles,
)

ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = ("A1_household", "A2_passages", "A3_neutral")


async def run(args) -> None:
    domains, _ = load()
    cats = {d: [c["label"] for c in domains[d]["categories"]] for d in DOMAIN_ORDER}
    retriever = Retriever()
    client = OpenCodeClient(model=args.model, concurrency=args.concurrency)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()
    seeds = list(range(args.seed_start, args.seed_start + args.seeds))
    started = time.time()
    counts = {"calls": 0, "ok": 0, "failed": 0}

    with out.open("a") as fh:
        for seed in seeds:
            profiles = sample_profiles(args.profiles, seed)
            (ROOT / "results" / "raw" / f"profiles_ablation_seed{seed}.json").write_text(json.dumps(profiles, indent=2))
            tasks = []
            for p in profiles:
                for domain in DOMAIN_ORDER:
                    for condition in CONDITIONS:
                        passages = retriever.search(domain, p["municipality"], k=3) if condition in ("A2_passages", "A3_neutral") else None
                        prompt = build_prompt(p, domain, condition, cats[domain], passages)
                        tasks.append((seed, p, domain, condition, passages, prompt))

            async def one(task):
                seed, p, domain, condition, passages, prompt = task
                res = await client.complete(prompt, max_tokens=768)
                cat, reason, status = parse_response(res["text"], cats[domain])
                counts["calls"] += 1
                counts["ok"] += 1 if status == "ok" else 0
                counts["failed"] += 0 if status == "ok" else 1
                return {
                    "run_id": args.run_id, "seed": seed, "agent_id": p["agent_id"],
                    "condition": condition, "domain": domain, "profile": p,
                    "retrieved_ids": [x["id"] for x in (passages or [])],
                    "prompt_hash": hashlib.sha256(prompt.encode()).hexdigest(),
                    "prompt_chars": len(prompt), "raw_output": res["text"],
                    "parsed_category": cat, "parsed_reason": reason,
                    "parse_status": status, "n_retries": 0,
                    "prompt_tokens": res["prompt_tokens"],
                    "completion_tokens": res["completion_tokens"],
                    "latency_ms": res["latency_ms"], "model": res["model"],
                    "error": res["error"],
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }

            results = await asyncio.gather(*(one(t) for t in tasks))
            for row in results:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            print(f"seed {seed}: {len(results)} rows; calls={counts['calls']} ok={counts['ok']} elapsed={(time.time()-started)/60:.1f} min", flush=True)

    (out.parent / f"{out.stem}_manifest.json").write_text(json.dumps({
        "run_id": args.run_id, "minutes": (time.time() - started) / 60,
        "profiles_per_seed": args.profiles, "seeds": seeds,
        "conditions": list(CONDITIONS), "domains": DOMAIN_ORDER,
        "model": client.model, "endpoint": client.base_url,
        "temperature": 0.7, "top_p": 0.95, "max_tokens": 768,
        "counts": counts,
    }, indent=2))
    print(json.dumps(counts, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profiles", type=int, default=100)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--seed-start", type=int, default=1000)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--out", default="results/raw/ablations.jsonl")
    ap.add_argument("--model", default="deepseek-v4.1-flash")
    ap.add_argument("--run-id", default="ablations-3seed")
    args = ap.parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
