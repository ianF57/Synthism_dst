"""Benchmark adapter and group-level fidelity scoring."""

from __future__ import annotations

import json

import pytest

from synthsim.evaluation import benchmark


def test_load_and_evaluate_items(tmp_path):
    path = tmp_path / "items.json"
    path.write_text(
        json.dumps(
            {
                "is_fixture": True,
                "items": [
                    {
                        "item_id": "i1",
                        "group": "g1",
                        "options": ["a", "b"],
                        "human": {"a": 0.6, "b": 0.4},
                        "synthetic": {"a": 0.7, "b": 0.3},
                        "demographics_baseline": {"a": 0.5, "b": 0.5},
                    },
                    {
                        "item_id": "i2",
                        "group": "g2",
                        "options": ["a", "b"],
                        "human": {"a": 0.2, "b": 0.8},
                        "synthetic": {"a": 0.4, "b": 0.6},
                    },
                ],
            }
        )
    )
    items = benchmark.load_items(path)
    assert len(items) == 2
    result = benchmark.evaluate_items(items)
    assert result["items"] == 2
    assert result["mean_tv"] is not None
    assert result["items_with_demographics_baseline"] == 1
    groups = benchmark.group_summary(result["per_item"])
    assert {row["group"] for row in groups} == {"g1", "g2"}


def test_loader_refuses_a_missing_distribution(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps([{"item_id": "x", "human": {"a": 1}}]))
    with pytest.raises(ValueError):
        benchmark.load_items(path)


def test_loader_refuses_a_negative_value(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(
        json.dumps(
            [
                {
                    "item_id": "x",
                    "human": {"a": -1},
                    "synthetic": {"a": 1},
                }
            ]
        )
    )
    with pytest.raises(ValueError):
        benchmark.load_items(path)
