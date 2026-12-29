"""Check table and figure numbering and captions in the assembled manuscript."""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MD = ROOT / "dissertation" / "manuscript_filled.md"
if not MD.exists():
    MD = ROOT / "dissertation" / "manuscript.md"


def main() -> None:
    text = MD.read_text()
    body = text[text.find("# CHAPTER 1"):]
    tables = [int(n) for n in re.findall(r"Table (\d+):", body)]
    figures = [int(n) for n in re.findall(r"Figure (\d+):", body)]
    print("table captions:", tables)
    print("figure captions:", figures)
    ok = True
    if tables != list(range(1, len(tables) + 1)):
        print("ERROR: table captions are not sequential")
        ok = False
    if figures != list(range(1, len(figures) + 1)):
        print("ERROR: figure captions are not sequential")
        ok = False
    refs = set(int(n) for n in re.findall(r"Table (\d+)", body))
    if not refs.issubset(set(tables)):
        print("ERROR: table reference without caption:", sorted(refs - set(tables)))
        ok = False
    frefs = set(int(n) for n in re.findall(r"Figure (\d+)", body))
    if not frefs.issubset(set(figures)):
        print("ERROR: figure reference without caption:", sorted(frefs - set(figures)))
        ok = False
    if "{{" in text:
        print("ERROR: unresolved macro")
        ok = False
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
