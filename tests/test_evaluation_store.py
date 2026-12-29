"""Evaluation study persistence."""

from __future__ import annotations

import pytest
from sqlalchemy.exc import IntegrityError

from synthsim.evaluation.report import (
    EvaluationMetric,
    EvaluationReport,
    EvaluationSection,
)
from synthsim.evaluation.store import EvaluationStore


def make_study(session):
    return EvaluationStore.create_study(
        session,
        name="Context pilot",
        question="Does the source move the panel?",
        primary_metric="context.claim_to_source_support",
        expected_direction="increase",
        min_effect=0.1,
        n_planned=30,
        protocol={"conditions": ["full", "no_source"]},
    )


def test_create_and_read_a_study(session):
    study = make_study(session)
    assert study.study_id.startswith("eval_")
    assert study.status == "draft"
    assert EvaluationStore.get_study(session, study.study_id) is study
    listed = EvaluationStore.list_studies(session)
    assert [item.study_id for item in listed] == [study.study_id]


def test_invalid_direction_and_empty_primary_metric_are_refused(session):
    with pytest.raises(ValueError):
        EvaluationStore.create_study(
            session,
            name="x",
            question="y",
            primary_metric="z",
            expected_direction="sideways",
        )
    with pytest.raises(ValueError):
        EvaluationStore.create_study(session, name="x", question="y", primary_metric=" ")


def test_condition_item_score_and_summary(session):
    study = make_study(session)
    condition = EvaluationStore.add_condition(
        session,
        study_id=study.study_id,
        label="full",
        config={"sources": ["brief", "fact"]},
    )
    item = EvaluationStore.add_item(
        session,
        study_id=study.study_id,
        condition_id=condition.condition_id,
        kind="turn",
        ref={"round": 0, "turn": 1, "agent_id": "a1"},
        payload={"content": "the grinder is free on the annual plan"},
    )
    EvaluationStore.add_score(
        session,
        study_id=study.study_id,
        condition_id=condition.condition_id,
        item_id=item.item_id,
        metric="context.claim_to_source_support",
        value=0.9,
        n=10,
        ci_low=0.6,
        ci_high=1.0,
        detail={"method": "lexical"},
    )
    summary = EvaluationStore.summary(session, study.study_id)
    assert summary["study"]["status"] == "draft"
    assert summary["conditions"][0]["label"] == "full"
    assert summary["scores"][0]["value"] == pytest.approx(0.9)
    assert summary["judgments"] == {"model": 0, "human": 0}


def test_record_report_persists_every_metric(session):
    study = make_study(session)
    report = EvaluationReport(
        run_id="run_x",
        sections=[
            EvaluationSection(
                name="context",
                metrics=[
                    EvaluationMetric(metric="context.source_coverage", value=1.0, n=10),
                    EvaluationMetric(
                        metric="context.claim_to_source_support",
                        value=0.8,
                        n=5,
                        ci_low=0.4,
                        ci_high=1.0,
                    ),
                ],
            )
        ],
    )
    rows = EvaluationStore.record_report(session, study.study_id, report)
    assert len(rows) == 2
    scores = EvaluationStore.scores(session, study.study_id)
    assert {score.metric for score in scores} == {
        "context.source_coverage",
        "context.claim_to_source_support",
    }


def test_judgment_provenance_is_enforced(session):
    study = make_study(session)
    human = EvaluationStore.add_judgment(
        session,
        study_id=study.study_id,
        rubric="support",
        label="supported",
        rater_id="rater-1",
        is_human=True,
    )
    assert human.is_human is True

    model = EvaluationStore.add_judgment(
        session,
        study_id=study.study_id,
        rubric="support",
        score=0.9,
        model="judge-1",
        prompt_hash="a" * 64,
    )
    assert model.is_human is False

    with pytest.raises(ValueError):
        EvaluationStore.add_judgment(
            session,
            study_id=study.study_id,
            rubric="support",
            score=0.9,
            model="judge-1",
            prompt_hash="short",
        )
    with pytest.raises(ValueError):
        EvaluationStore.add_judgment(
            session,
            study_id=study.study_id,
            rubric="support",
            label="supported",
            is_human=True,
        )
    with pytest.raises(ValueError):
        EvaluationStore.add_judgment(
            session,
            study_id=study.study_id,
            rubric="support",
        )


def test_status_moves_to_complete_and_sets_completed_at(session):
    study = make_study(session)
    EvaluationStore.set_status(session, study.study_id, "running")
    assert study.status == "running"
    EvaluationStore.set_status(session, study.study_id, "complete")
    assert study.status == "complete"
    assert study.completed_at is not None
    with pytest.raises(ValueError):
        EvaluationStore.set_status(session, study.study_id, "finished")


def test_unknown_study_is_refused(session):
    with pytest.raises(ValueError):
        EvaluationStore.add_condition(session, study_id="eval_missing", label="x")
    with pytest.raises(ValueError):
        EvaluationStore.summary(session, "eval_missing")
