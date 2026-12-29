"""Recurring phrases: what the report is allowed to call a theme.

The reader exists because counting raw tokens ranked the words the seed
material itself repeats. These tests pin the two properties that make a phrase
reportable: it recurs across turns from more than one agent, and it is not
background vocabulary (a share at or above the cut is excluded).
"""

from __future__ import annotations

from synthsim.tokenize import phrase_candidates, recurring_phrases


def test_candidates_are_stopword_trimmed_ngrams():
    assert "heritage line" in phrase_candidates("the heritage line is the point")
    assert "heritage" in phrase_candidates("the heritage line is the point")
    # A window of nothing but stopwords is not a phrase.
    assert "is the" not in phrase_candidates("the heritage line is the point")


def test_a_phrase_everyone_uses_is_background_vocabulary():
    documents = [(f"a{i}", "the heritage line matters here") for i in range(10)]
    assert recurring_phrases(documents, min_turns=3, min_agents=2) == []


def test_a_phrase_used_by_most_but_not_all_is_still_background():
    documents = [(f"a{i}", "heritage line") for i in range(7)] + [
        (f"b{i}", "something else entirely") for i in range(3)
    ]
    # 7/10 is at the cut, and the cut excludes: "most turns" is the definition
    # of vocabulary the brief pushed.
    found = recurring_phrases(documents, min_turns=3, min_agents=2, max_share=0.7)
    assert all("heritage" not in phrase for phrase, _ in found)


def test_a_phrase_needs_more_than_one_agent():
    documents = [("same", "caramel swirl")] * 3 + [
        ("other1", "nothing to add"),
        ("other2", "nothing to add"),
    ]
    assert recurring_phrases(documents, min_turns=3, min_agents=2) == []


def test_a_phrase_needs_the_minimum_turn_count():
    documents = [
        ("a1", "caramel swirl"),
        ("a2", "caramel swirl"),
        ("a3", "not that at all"),
        ("a4", "not that at all"),
    ]
    assert recurring_phrases(documents, min_turns=3) == []
    found = recurring_phrases(documents, min_turns=2, max_share=0.7)
    assert found[0][0] == "caramel swirl"


def test_longer_phrases_suppress_the_shorter_ones_inside_them():
    documents = [
        ("a1", "value for money"),
        ("a2", "value for money"),
        ("a3", "value for money"),
        ("a4", "such value"),
        ("a5", "such value"),
    ] + [(f"c{i}", "just chatting about something") for i in range(5)]
    found = recurring_phrases(
        documents, min_turns=2, min_agents=2, max_share=1.0, limit=5
    )
    phrases = [phrase for phrase, _ in found]
    assert "value for money" in phrases
    # "value" alone is a subsequence of a picked phrase: not a second finding.
    assert "value" not in phrases


def test_ranking_is_deterministic_and_indexes_are_sorted():
    documents = [
        ("a1", "the roast profile is what I want"),
        ("a2", "roast profile, exactly"),
        ("a3", "the roast profile again"),
        ("a4", "something else"),
    ]
    first = recurring_phrases(documents, min_turns=2, min_agents=2, max_share=1.0)
    second = recurring_phrases(documents, min_turns=2, min_agents=2, max_share=1.0)
    assert first == second
    phrase, indexes = first[0]
    assert phrase == "roast profile"
    assert indexes == sorted(indexes)
