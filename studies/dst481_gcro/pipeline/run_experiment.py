"""Run the C0 / C1 comparison against the OpenCode Console endpoint.

Usage:
  python -m pipeline.run_experiment --profiles 300 --seeds 3 --out results/raw/formal_deepseek.jsonl
  python pipeline/run_experiment.py --profiles 20 --seeds 1 --pilot --out results/raw/pilot.jsonl
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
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


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


async def run(args: argparse.Namespace) -> None:
    domains, _ = load()
    categories = {d: [c["label"] for c in domains[d]["categories"]] for d in DOMAIN_ORDER}
    retriever = Retriever()
    client = OpenCodeClient(model=args.model, concurrency=args.concurrency)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and not args.append:
        out_path.unlink()

    seeds = list(range(args.seed_start, args.seed_start + args.seeds))
    started = time.time()
    counts = {"calls": 0, "ok": 0, "retried": 0, "failed": 0}

    with out_path.open("a") as fh:
        for seed in seeds:
            profiles = sample_profiles(args.profiles, seed)
            (ROOT / "results" / "raw" / f"profiles_seed{seed}.json").write_text(
                json.dumps(profiles, indent=2)
            )
            tasks = []
            for p in profiles:
                for domain in DOMAIN_ORDER:
                    for condition in ("C0", "C1"):
                        passages = (
                            retriever.search(domain, p["municipality"], k=3)
                            if condition == "C1"
                            else None
                        )
                        prompt = build_prompt(
                            p, domain, condition, categories[domain], passages
                        )
                        tasks.append((seed, p, domain, condition, passages, prompt))

            async def one(task):
                seed, p, domain, condition, passages, prompt = task
                attempts = 0
                last = None
                while attempts <= 2:
                    res = await client.complete(prompt, max_tokens=768)
                    cat, reason, status = parse_response(res["text"], categories[domain])
                    counts["calls"] += 1
                    if status == "ok":
                        counts["ok"] += 1
                        if attempts:
                            counts["retried"] += 1
                        return {
                            "run_id": args.run_id,
                            "seed": seed,
                            "agent_id": p["agent_id"],
                            "condition": condition,
                            "domain": domain,
                            "profile": p,
                            "retrieved_ids": [x["id"] for x in (passages or [])],
                            "retrieved_sources": [x["source"] for x in (passages or [])],
                            "prompt_hash": sha(prompt),
                            "prompt_chars": len(prompt),
                            "raw_output": res["text"],
                            "reasoning_chars": len(res["reasoning"]),
                            "parsed_category": cat,
                            "parsed_reason": reason,
                            "parse_status": status,
                            "n_retries": attempts,
                            "prompt_tokens": res["prompt_tokens"],
                            "completion_tokens": res["completion_tokens"],
                            "latency_ms": res["latency_ms"],
                            "model": res["model"],
                            "error": res["error"],
                            "timestamp": datetime.now(timezone.utc).isoformat(),
                        }
                    last = {
                        "run_id": args.run_id,
                        "seed": seed,
                        "agent_id": p["agent_id"],
                        "condition": condition,
                        "domain": domain,
                        "profile": p,
                        "retrieved_ids": [x["id"] for x in (passages or [])],
                        "retrieved_sources": [x["source"] for x in (passages or [])],
                        "prompt_hash": sha(prompt),
                        "prompt_chars": len(prompt),
                        "raw_output": res["text"],
                        "reasoning_chars": len(res["reasoning"]),
                        "parsed_category": cat,
                        "parsed_reason": reason,
                        "parse_status": status,
                        "n_retries": attempts,
                        "prompt_tokens": res["prompt_tokens"],
                        "completion_tokens": res["completion_tokens"],
                        "latency_ms": res["latency_ms"],
                        "model": res["model"],
                        "error": res["error"],
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                    }
                    attempts += 1
                counts["failed"] += 1
                return last

            results = await asyncio.gather(*(one(t) for t in tasks))
            for row in results:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            print(
                f"seed {seed}: {len(results)} rows; cumulative calls={counts['calls']} "
                f"ok={counts['ok']} failed={counts['failed']} "
                f"elapsed={(time.time()-started)/60:.1f} min",
                flush=True,
            )

    manifest = {
        "run_id": args.run_id,
        "started": started,
        "finished": time.time(),
        "minutes": (time.time() - started) / 60,
        "profiles_per_seed": args.profiles,
        "seeds": seeds,
        "domains": DOMAIN_ORDER,
        "conditions": ["C0", "C1"],
        "model": client.model,
        "endpoint": client.base_url,
        "temperature": 0.7,
        "top_p": 0.95,
        "max_tokens": 768,
        "concurrency": args.concurrency,
        "counts": counts,
        "pilot": args.pilot,
    }
    (out_path.parent / f"{out_path.stem}_manifest.json").write_text(
        json.dumps(manifest, indent=2)
    )
    print(json.dumps(manifest, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profiles", type=int, default=300)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--seed-start", type=int, default=1000)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--out", default="results/raw/formal_deepseek.jsonl")
    ap.add_argument("--model", default="deepseek-v4.1-flash")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--append", action="store_true")
    args = ap.parse_args()
    if args.run_id is None:
        args.run_id = (
            "pilot-" if args.pilot else "formal-"
        ) + datetime.now().strftime("%Y%m%d%H%M")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
