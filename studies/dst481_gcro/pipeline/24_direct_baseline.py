"""Direct-LLM baseline: the same model, no profile and no local context."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from pipeline.llm_client import OpenCodeClient
from pipeline.study import DOMAIN_ORDER, DOMAIN_QUESTIONS, load, parse_response

ROOT = Path(__file__).resolve().parents[1]


def prompt(domain: str, categories: list[str]) -> str:
    return (
        "You are asked to answer a survey question as a typical adult resident of Gauteng, "
        "South Africa. You are not a real person; the answer is used only for research.\n\n"
        f"Question: {DOMAIN_QUESTIONS[domain]}\n\n"
        f"Choose exactly one of these categories: {'; '.join(categories)}.\n"
        "Return JSON only, with two keys: \"category\" (copy one category exactly) and "
        "\"reason\" (one short sentence, at most 25 words)."
    )


async def main_async(args) -> None:
    domains, _ = load()
    cats = {d: [c["label"] for c in domains[d]["categories"]] for d in DOMAIN_ORDER}
    client = OpenCodeClient(model=args.model, concurrency=args.concurrency)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()

    async def one(domain: str, i: int):
        p = prompt(domain, cats[domain])
        res = await client.complete(p, max_tokens=768)
        cat, reason, status = parse_response(res["text"], cats[domain])
        return {
            "run_id": "direct-baseline",
            "i": i,
            "domain": domain,
            "condition": "direct",
            "parsed_category": cat,
            "parsed_reason": reason,
            "parse_status": status,
            "prompt_hash": hashlib.sha256(p.encode()).hexdigest(),
            "prompt_tokens": res["prompt_tokens"],
            "completion_tokens": res["completion_tokens"],
            "latency_ms": res["latency_ms"],
            "model": res["model"],
            "raw_output": res["text"],
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

    tasks = [(d, i) for d in DOMAIN_ORDER for i in range(args.n)]
    results = await asyncio.gather(*(one(d, i) for d, i in tasks))
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in results) + "\n")
    print(f"{len(results)} calls; ok={sum(1 for r in results if r['parse_status']=='ok')}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--out", default="results/raw/direct_deepseek.jsonl")
    ap.add_argument("--model", default="deepseek-v4.1-flash")
    args = ap.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
