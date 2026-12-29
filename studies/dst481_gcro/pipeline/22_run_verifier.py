"""Run the verifier on Set A and score it against the four trivial baselines."""

from __future__ import annotations

import argparse
import asyncio
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from pipeline.llm_client import OpenCodeClient
from pipeline.study import parse_response

ROOT = Path(__file__).resolve().parents[1]
SET_A = ROOT / "annotation" / "verifier_setA.jsonl"


def prompt_for(row: dict) -> str:
    return (
        "You are a verification assistant. Decide whether the CLAIM is supported by the PASSAGE.\n"
        "Answer supported only if every factual element of the claim is entailed by the passage. "
        "If a number, named municipality, direction or relation differs, answer unsupported.\n\n"
        f"PASSAGE:\n{row['passage']}\n\nCLAIM:\n{row['claim']}\n\n"
        "Return JSON only with two keys: \"verdict\" (either \"supported\" or \"unsupported\") "
        "and \"reason\" (one short sentence)."
    )


def score(pred: list[int], truth: list[int]) -> dict:
    # Positive class = unsupported (0).
    tp = sum(1 for p, t in zip(pred, truth) if p == 0 and t == 0)
    fp = sum(1 for p, t in zip(pred, truth) if p == 0 and t == 1)
    fn = sum(1 for p, t in zip(pred, truth) if p == 1 and t == 0)
    tn = sum(1 for p, t in zip(pred, truth) if p == 1 and t == 1)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    acc = (tp + tn) / len(truth) if truth else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": precision,
            "recall": recall, "f1": f1, "fpr": fpr, "accuracy": acc, "n": len(truth)}


async def main_async(args) -> None:
    rows = [json.loads(line) for line in SET_A.read_text().splitlines() if line.strip()]
    truth = [int(r["label"]) for r in rows]
    client = OpenCodeClient(concurrency=args.concurrency)

    async def one(row):
        res = await client.complete(prompt_for(row), max_tokens=768)
        text = res["text"]
        verdict = None
        try:
            obj = json.loads(re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip())
            verdict = str(obj.get("verdict", "")).lower().strip()
        except Exception:
            m = re.search(r"\b(supported|unsupported)\b", text.lower())
            verdict = m.group(1) if m else ""
        label = 0 if verdict == "unsupported" else 1 if verdict == "supported" else None
        return {**row, "verdict": verdict, "pred_label": label,
                "raw_output": text, "tokens": res["completion_tokens"],
                "latency_ms": res["latency_ms"], "error": res["error"]}

    results = await asyncio.gather(*(one(r) for r in rows))
    out = ROOT / "annotation" / "verifier_setA_predictions.jsonl"
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in results) + "\n")

    usable = [r for r in results if r["pred_label"] is not None]
    pred = [r["pred_label"] for r in usable]
    tru = [r["label"] for r in usable]
    llm = score(pred, tru)

    flag_all = score([0] * len(truth), truth)
    flag_none = score([1] * len(truth), truth)
    rng = np.random.default_rng(20261116)
    rand_scores = [score(rng.integers(0, 2, len(truth)).tolist(), truth) for _ in range(1000)]
    rand = {k: float(np.mean([s[k] for s in rand_scores])) for k in ["precision", "recall", "f1", "fpr", "accuracy"]}

    # Lexical baseline: TF-IDF cosine between claim and passage.
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    vec.fit([r["claim"] for r in rows] + [r["passage"] for r in rows])
    claim_mat = vec.transform([r["claim"] for r in rows])
    pass_mat = vec.transform([r["passage"] for r in rows])
    sims = [float(cosine_similarity(claim_mat[i], pass_mat[i])[0, 0]) for i in range(len(rows))]
    lex_pred = [1 if s >= 0.30 else 0 for s in sims]
    lex = score(lex_pred, truth)

    metrics = {
        "generated": datetime.now(timezone.utc).isoformat(),
        "verifier_model": "deepseek-v4.1-flash",
        "generator_model": "deepseek-v4.1-flash",
        "n_claims": len(rows),
        "n_usable": len(usable),
        "parse_failures": len(rows) - len(usable),
        "class_balance": dict(Counter(truth)),
        "llm": llm,
        "flag_all": flag_all,
        "flag_none": flag_none,
        "random": rand,
        "lexical": lex,
    }
    (ROOT / "results" / "processed" / "verifier_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--concurrency", type=int, default=8)
    args = ap.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
