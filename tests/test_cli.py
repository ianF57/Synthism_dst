"""CLI smoke and reproducibility tests for ``python -m synthsim``."""

from __future__ import annotations

import json

import pytest

from synthsim.__main__ import main


def test_cli_info_outputs_redacted_json(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["info"])
    assert exc.value.code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["package"] == "synthsim"
    assert payload["synthetic_not_validated"] is True
    assert "config_hash" in payload


def test_cli_run_evaluate_and_compare_offline(tmp_path, capsys):
    out_a = tmp_path / "run_a"
    out_b = tmp_path / "run_b"

    for out in (out_a, out_b):
        with pytest.raises(SystemExit) as exc:
            main(
                [
                    "run",
                    "--provider",
                    "stub",
                    "--seed",
                    "4242",
                    "--personas",
                    "4",
                    "--rounds",
                    "2",
                    "--boards",
                    "reddit",
                    "--out-dir",
                    str(out),
                ]
            )
        assert exc.value.code == 0
        assert (out / "trace.json").is_file()
        assert (out / "report.json").is_file()
        assert (out / "report.md").is_file()
    capsys.readouterr()

    with pytest.raises(SystemExit) as exc:
        main(
            [
                "evaluate",
                "--trace",
                str(out_a / "trace.json"),
                "--report",
                str(out_a / "report.json"),
                "--json",
            ]
        )
    assert exc.value.code == 0
    ev = json.loads(capsys.readouterr().out)
    metrics = {
        m["metric"]: m["value"]
        for sec in ev["sections"]
        for m in sec["metrics"]
    }
    assert metrics["context.turns"] == 8.0
    assert metrics["context.manifest_complete"] == 1.0

    with pytest.raises(SystemExit) as exc:
        main(["compare", str(out_a / "trace.json"), str(out_b / "trace.json")])
    assert exc.value.code == 0
    cmp_out = json.loads(capsys.readouterr().out)
    assert len(cmp_out["pairs"]) == 1
    assert cmp_out["pairs"][0]["agent_identity"] == 1.0
    assert cmp_out["pairs"][0]["mean_token_jaccard"] == 1.0
