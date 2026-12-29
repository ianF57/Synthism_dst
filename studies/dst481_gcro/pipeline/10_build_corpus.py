"""Build a provenance-labelled local corpus from the public GCRO QoL 7 briefs.

Only public PDFs are used.  Sentences that state the four target item results
are removed so the retrieval layer cannot leak the benchmark distribution into
the local-context prompt.  Each chunk keeps its source document and page.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BRIEFS = ROOT / "data" / "gcro_docs" / "briefs" / "Qol2023-24 Databriefs"
OUT = ROOT / "data" / "derived" / "corpus.json"

# Phrases that would leak the target items or their answer categories.
LEAK = [
    "life as a whole",
    "trust the current leaders",
    "satisfied with the water you currently",
    "water you currently have access to",
    "amount of money you have available",
    "very satisfied",
    "very dissatisfied",
    "strongly trust",
    "strongly distrust",
    "neither satisfied nor dissatisfied",
    "neither trust nor distrust",
]

HEADER = re.compile(
    r"^(GCRO QUALITY OF LIFE SURVEY 7 \(2023/24\)|DATA BRIEF|GCRO QUALITY OF LIFE SURVEY|"
    r"\d+\s*$|DST481 Dissertation.*)$",
    re.I,
)


def clean_page(page: str) -> str:
    lines = []
    for line in page.splitlines():
        s = line.strip()
        if not s:
            continue
        if HEADER.match(s):
            continue
        if len(s) < 3:
            continue
        lines.append(s)
    return " ".join(lines)


def chunk_page(page: str, target: int = 700) -> list[str]:
    text = clean_page(page)
    if not text:
        return []
    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks, buf = [], ""
    for sent in sentences:
        if len(buf) + len(sent) + 1 <= target:
            buf = f"{buf} {sent}".strip()
        else:
            if len(buf) >= 180:
                chunks.append(buf)
            buf = sent
    if len(buf) >= 180:
        chunks.append(buf)
    return chunks


def main() -> None:
    docs = []
    txt_files = sorted(BRIEFS.glob("*.txt"))
    for txt in txt_files:
        pages = txt.read_text(encoding="utf-8", errors="ignore").split("\f")
        for pno, page in enumerate(pages, start=1):
            for chunk in chunk_page(page):
                low = chunk.lower()
                if any(phrase in low for phrase in LEAK):
                    continue
                # Drop tables of contents, reference lists, figure captions and
                # other low-information furniture.
                if low.count("....") >= 3:
                    continue
                if "doi.org" in low or "available at" in low or "http" in low:
                    continue
                if low.startswith("contents") or low.startswith("list of"):
                    continue
                if len(chunk.split()) < 35:
                    continue
                if sum(c.isdigit() for c in chunk) / max(len(chunk), 1) > 0.28:
                    continue
                docs.append(
                    {
                        "id": f"{txt.stem[:28]}-p{pno:03d}-{len(docs):04d}",
                        "source": txt.stem.replace("_", " "),
                        "page": pno,
                        "text": chunk,
                    }
                )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(docs, indent=2, ensure_ascii=False))
    print(f"{len(docs)} chunks from {len(txt_files)} briefs")
    for d in docs[:3]:
        print("\n", d["source"], "p", d["page"], "\n", d["text"][:400])


if __name__ == "__main__":
    main()
