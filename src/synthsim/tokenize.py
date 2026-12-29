"""Small, dependency-free text comparison helpers.

Used by the POC's same-seed similarity measurement. Everything here is
deterministic and lexical — no embeddings, no network, no model downloads —
so the similarity figures in docs/poc_results.md can be reproduced by anyone
with the saved traces and nothing else.
"""

from __future__ import annotations

import re

_TOKEN_RE = re.compile(r"[a-z0-9']+")
_STOPWORDS = frozenset(
    """a an the and or but if then than that this these those of to in on at by for with
    from is are was were be been being it its as i you he she they we my your their our
    not no do does did so very just about into over after before out up down""".split()
)


def normalize(text: str) -> str:
    return " ".join(_TOKEN_RE.findall((text or "").lower()))


def content_tokens(text: str, *, drop_stopwords: bool = True) -> set[str]:
    """Normalised token set for set-based comparison."""
    toks = _TOKEN_RE.findall((text or "").lower())
    if drop_stopwords:
        toks = [t for t in toks if t not in _STOPWORDS]
    return set(toks)


def jaccard(a: set[str], b: set[str]) -> float:
    """Jaccard similarity. Two empty sets are defined as 1.0 (both said nothing)."""
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def levenshtein(a: str, b: str) -> int:
    """Edit distance, iterative with a single row (O(min space))."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        current = [i]
        for j, cb in enumerate(b, start=1):
            current.append(
                min(
                    previous[j] + 1,  # deletion
                    current[j - 1] + 1,  # insertion
                    previous[j - 1] + (ca != cb),  # substitution
                )
            )
        previous = current
    return previous[-1]


def normalized_edit_similarity(a: str, b: str) -> float:
    """1 - (edit distance / max length), in [0, 1]."""
    a_n, b_n = normalize(a), normalize(b)
    longest = max(len(a_n), len(b_n))
    if longest == 0:
        return 1.0
    return 1.0 - levenshtein(a_n, b_n) / longest


# --------------------------------------------------------------------------- #
# Recurring phrases
# --------------------------------------------------------------------------- #
#
# Used by the report and by its counted fallback to say what a panel kept
# talking about without repeating the vocabulary the brief itself pushed. The
# method is deliberately crude and reproducible: candidate phrases are
# stopword-trimmed n-grams, and a phrase used by most of the turns is treated
# as background vocabulary rather than a subject, because that is what a word
# everybody echoes from the prompt looks like.


def phrase_candidates(text: str, *, sizes: tuple[int, ...] = (2, 3)) -> list[str]:
    """Canonical key phrases in ``text``: content n-grams, stopword-trimmed.

    Leading and trailing stopwords are stripped, so ``"the heritage line"``
    yields ``"heritage line"`` and can also yield ``"heritage"`` from a shorter
    window. Purely-stopword windows are dropped.
    """
    toks = _TOKEN_RE.findall((text or "").lower())
    out: list[str] = []
    for size in sizes:
        for start in range(len(toks) - size + 1):
            gram = toks[start : start + size]
            while gram and gram[0] in _STOPWORDS:
                gram = gram[1:]
            while gram and gram[-1] in _STOPWORDS:
                gram = gram[:-1]
            if not gram or all(tok in _STOPWORDS for tok in gram):
                continue
            phrase = " ".join(gram)
            if phrase not in out:
                out.append(phrase)
    return out


def _is_word_sequence(inner: str, outer: str) -> bool:
    """True when ``inner`` is a contiguous word subsequence of ``outer``."""
    inner_words, outer_words = inner.split(), outer.split()
    if not inner_words or len(inner_words) > len(outer_words):
        return False
    span = len(inner_words)
    return any(
        outer_words[i : i + span] == inner_words
        for i in range(len(outer_words) - span + 1)
    )


def recurring_phrases(
    documents: list[tuple[str, str]],
    *,
    min_turns: int = 3,
    min_agents: int = 2,
    max_share: float = 0.7,
    limit: int = 3,
    sizes: tuple[int, ...] = (2, 3),
) -> list[tuple[str, list[int]]]:
    """Ranked ``(phrase, document_indexes)`` for phrases that recur.

    ``documents`` is ``(agent_id, text)`` per turn. A phrase qualifies when it
    appears in at least ``min_turns`` turns from at least ``min_agents``
    distinct agents and in **fewer than** ``max_share`` of all turns: a phrase
    used by almost everybody is vocabulary the brief pushed, not a subject the
    panel raised.

    Ranking prefers phrases that are both frequent and specific
    (``turns x words``), and a picked phrase suppresses shorter phrases
    contained in it, so the report does not list ``"value"`` beside
    ``"value for money"``. Fully deterministic: ties break alphabetically.
    """
    total = len(documents)
    if total < min_turns:
        return []

    hits: dict[str, set[int]] = {}
    agents: dict[str, set[str]] = {}
    for index, (agent_id, text) in enumerate(documents):
        for phrase in phrase_candidates(text, sizes=sizes):
            hits.setdefault(phrase, set()).add(index)
            agents.setdefault(phrase, set()).add(agent_id)

    scored: list[tuple[str, set[int]]] = []
    for phrase, indexes in hits.items():
        if len(indexes) < min_turns or len(agents[phrase]) < min_agents:
            continue
        if len(indexes) / total >= max_share:
            continue
        scored.append((phrase, indexes))
    scored.sort(
        key=lambda item: (
            -(len(item[1]) * len(item[0].split())),
            -len(item[1]),
            -len(item[0].split()),
            item[0],
        )
    )

    picked: list[tuple[str, list[int]]] = []
    for phrase, indexes in scored:
        if any(
            _is_word_sequence(phrase, chosen) or _is_word_sequence(chosen, phrase)
            for chosen, _ in picked
        ):
            continue
        picked.append((phrase, sorted(indexes)))
        if len(picked) == limit:
            break
    return picked


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def stdev(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    m = mean(values)
    return (sum((v - m) ** 2 for v in values) / (len(values) - 1)) ** 0.5
