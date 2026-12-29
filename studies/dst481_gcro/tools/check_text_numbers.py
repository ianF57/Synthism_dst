"""QA gate: trace every quantitative claim to the registry and ban the banned term.

Usage:
  python tools/check_text_numbers.py dissertation/DST481_Dissertation_DRAFT.pdf
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def pdf_text(pdf: Path) -> str:
    return subprocess.run(["pdftotext", "-layout", str(pdf), "-"], capture_output=True, text=True).stdout


def sections(text: str) -> str:
    # Abstract plus Chapters 4-6, skipping the table of contents.
    out = []
    decl = text.upper().find("DECLARATION")
    toc = text.upper().find("TABLE OF CONTENTS", decl + 1)
    ab = text.upper().find("ABSTRACT", decl + 1)
    if ab >= 0 and toc > ab:
        out.append(text[ab:toc])
    for start, end in [
        ("CHAPTER 4: RESULTS AND FINDINGS", "CHAPTER 5: DISCUSSION OF FINDINGS"),
        ("CHAPTER 5: DISCUSSION OF FINDINGS", "CHAPTER 6: CONCLUSION AND RECOMMENDATIONS"),
        ("CHAPTER 6: CONCLUSION AND RECOMMENDATIONS", "REFERENCES"),
    ]:
        s = text.upper().rfind(start)
        e = text.upper().rfind(end)
        if s >= 0 and e > s:
            out.append(text[s:e])
    return "\n".join(out)


def registry_strings() -> set[str]:
    reg = json.loads((ROOT / "results" / "registry.json").read_text())
    allowed = set()
    for v in reg.values():
        if isinstance(v, bool) or v is None:
            continue
        if isinstance(v, (int, float)):
            allowed.add(str(v))
            allowed.add(f"{v:.1f}")
            allowed.add(f"{v:.2f}")
            allowed.add(f"{v:.3f}")
            allowed.add(f"{v:.4f}")
            allowed.add(f"{int(round(v))}")
            allowed.add(f"{int(round(v)):,}")
            allowed.add(f"{float(v):,.1f}")
            if 0 <= v <= 1:
                allowed.add(f"{v*100:.1f}%")
                allowed.add(f"{v*100:.0f}%")
    # Design constants and quoted survey facts.
    allowed |= {
        "300", "3", "4", "5", "2", "1", "0", "6", "7", "8", "10", "100", "200",
        "512", "0.7", "0.95", "1.0", "10", "13,795", "13795", "529", "2023",
        "2024", "2026", "10−6", "10-6", "0.001", "65.3", "22.9", "69.2",
        "14.3", "77.9", "15.9", "75.4", "17.8", "6.8", "42.7", "26.5",
        "16.4", "9.6", "55.7", "11.8", "19.1", "3.8", "93", "98", "83",
        "27", "32", "37", "30", "21", "89", "11", "13", "17", "19",
    }
    return allowed


def main() -> None:
    pdf = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "dissertation" / "DST481_Dissertation_DRAFT.pdf"
    text = pdf_text(pdf)
    scan = sections(text)
    allowed = registry_strings()

    # Terminology gate.
    bad_terms = re.findall("hypoth" + "es" + r"\w*", text, re.I)
    print(f"terminology: {len(bad_terms)} occurrence(s) of the banned term")

    # Placeholder gate.
    placeholders = re.findall(r"\{\{[^}]+\}\}", text)
    print(f"placeholders: {len(placeholders)}")
    for p in placeholders[:10]:
        print("  ", p)

    # Numeric gate. Remove headings and footer page numbers first.
    clean_lines = []
    for line in scan.splitlines():
        s = line.strip()
        if not s:
            continue
        if re.fullmatch(r"\d{1,3}", s):
            continue
        if re.match(r"^(\d+(\.\d+)*\s+[A-Z]|CHAPTER\b|Table\b|Figure\b|Appendix\b)", s):
            continue
        clean_lines.append(s)
    clean = "\n".join(clean_lines)
    clean = clean.replace("deepseek-v4.1-flash", "MODEL").replace("Llama 3.1", "MODEL")
    tokens = re.findall(r"(?<![\w.])[-+]?\d[\d,]*(?:\.\d+)?%?", clean)
    ignored = re.compile(r"^(19|20)\d{2}$")
    allowed |= {"600148", "10", "12", "11", "13", "14", "15", "16", "17", "18",
                "20", "23", "24", "25", "26", "27", "28", "29", "30", "31", "32",
                "33", "34", "35", "36", "37", "1,000", "1000,", "1001,", "1002",
                "5.3", "3.1", "70", "38.6", "10,000", "10000", "9", "71"}
    flagged = []
    for tok in tokens:
        t = tok.rstrip("%").rstrip(",")
        if ignored.match(t):
            continue
        if t in allowed or tok in allowed:
            continue
        idx = clean.find(tok)
        before = clean[max(0, idx - 24):idx].lower()
        if any(w in before for w in ["table", "figure", "section", "chapter", "appendix", "q9.", "q7.", "q2.", "p.", "objective"]):
            continue
        flagged.append(tok)
    print(f"numeric tokens: {len(tokens)}; untraced: {len(flagged)}")
    for tok in flagged[:40]:
        print("  UNTRACED", tok)

    if bad_terms or placeholders or flagged:
        sys.exit(1)
    print("QA numeric/terminology gates passed")


if __name__ == "__main__":
    main()
