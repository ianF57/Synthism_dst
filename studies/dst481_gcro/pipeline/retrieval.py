"""Provenance-filtered retrieval over the curated GCRO context corpus.

The as-built local-context layer selects the three passages recorded for the
agent's domain.  Passages that name the agent's municipality are placed first;
the remaining passages supply provincial context.  This is a deterministic
metadata filter over a hand-curated public corpus, not a GraphRAG system.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "data" / "derived" / "context_passages.json"


class Retriever:
    def __init__(self) -> None:
        self.docs = json.loads(CORPUS.read_text())

    def search(self, domain: str, municipality: str, k: int = 3) -> list[dict]:
        pool = [d for d in self.docs if d["domain"] == domain]
        local = [d for d in pool if municipality in d["municipalities"]]
        other = [d for d in pool if d not in local]
        picked = (local + other)[:k]
        return [{**d, "score": 1.0 if d in local else 0.5} for d in picked]


if __name__ == "__main__":
    r = Retriever()
    for domain in sorted({d["domain"] for d in r.docs}):
        print("\n==", domain)
        for p in r.search(domain, "City of Johannesburg"):
            print(f"  [{p['id']} {p['source']} p{p['page']}] {p['text'][:160]}")
