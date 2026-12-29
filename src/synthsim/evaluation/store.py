"""Persistence for evaluation studies.

The store is deliberately thin: it writes rows and reads them back. The
statistics live in the metric modules, so a score can be recomputed from the
saved artefacts rather than trusted because it is in a table.

A score is append-only in practice. ``record_scores`` always inserts; it never
updates an existing row. A corrected score is a second row with a later
``computed_at`` and a note in ``detail``, which is the same discipline the
credit ledger uses for corrections.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, Sequence

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..models import (
    EVAL_DIRECTIONS,
    EVAL_STATUSES,
    EvaluationCondition,
    EvaluationItem,
    EvaluationJudgment,
    EvaluationScore,
    EvaluationStudy,
)
from .report import EvaluationReport


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:20]}"


class EvaluationStore:
    """Create and read evaluation studies."""

    # ------------------------------------------------------------------ study
    @staticmethod
    def create_study(
        session: Session,
        *,
        name: str,
        question: str,
        primary_metric: str,
        expected_direction: str = "two_sided",
        min_effect: float | None = None,
        n_planned: int = 0,
        protocol: dict[str, Any] | None = None,
        created_by: str | None = None,
        notes: str | None = None,
    ) -> EvaluationStudy:
        if not name.strip():
            raise ValueError("a study requires a name")
        if not question.strip():
            raise ValueError("a study requires a question")
        if not primary_metric.strip():
            raise ValueError("a study requires one primary metric")
        if expected_direction not in EVAL_DIRECTIONS:
            raise ValueError(
                f"unknown expected_direction {expected_direction!r}; "
                f"expected one of {EVAL_DIRECTIONS}"
            )
        if min_effect is not None and min_effect < 0:
            raise ValueError("min_effect cannot be negative")
        study = EvaluationStudy(
            study_id=_new_id("eval"),
            name=name.strip(),
            question=question.strip(),
            status="draft",
            primary_metric=primary_metric.strip(),
            expected_direction=expected_direction,
            min_effect=min_effect,
            n_planned=max(0, int(n_planned)),
            protocol=dict(protocol or {}),
            created_by=created_by,
            notes=notes,
        )
        session.add(study)
        session.flush()
        return study

    @staticmethod
    def get_study(session: Session, study_id: str) -> EvaluationStudy | None:
        return session.get(EvaluationStudy, study_id)

    @staticmethod
    def list_studies(
        session: Session,
        *,
        status: str | None = None,
        limit: int = 100,
    ) -> list[EvaluationStudy]:
        statement = select(EvaluationStudy).order_by(
            EvaluationStudy.created_at.desc()
        )
        if status is not None:
            statement = statement.where(EvaluationStudy.status == status)
        statement = statement.limit(max(1, min(limit, 500)))
        return list(session.execute(statement).scalars().all())

    @staticmethod
    def set_status(
        session: Session, study_id: str, status: str
    ) -> EvaluationStudy:
        if status not in EVAL_STATUSES:
            raise ValueError(f"unknown status {status!r}")
        study = session.get(EvaluationStudy, study_id)
        if study is None:
            raise ValueError(f"unknown study {study_id}")
        study.status = status
        if status == "complete":
            study.completed_at = datetime.now(timezone.utc)
        session.flush()
        return study

    # -------------------------------------------------------------- condition
    @staticmethod
    def add_condition(
        session: Session,
        *,
        study_id: str,
        label: str,
        run_id: str | None = None,
        config: dict[str, Any] | None = None,
    ) -> EvaluationCondition:
        if not label.strip():
            raise ValueError("a condition requires a label")
        if session.get(EvaluationStudy, study_id) is None:
            raise ValueError(f"unknown study {study_id}")
        condition = EvaluationCondition(
            condition_id=_new_id("cond"),
            study_id=study_id,
            label=label.strip(),
            run_id=run_id,
            config=dict(config or {}),
        )
        session.add(condition)
        session.flush()
        return condition

    @staticmethod
    def conditions(session: Session, study_id: str) -> list[EvaluationCondition]:
        return list(
            session.execute(
                select(EvaluationCondition)
                .where(EvaluationCondition.study_id == study_id)
                .order_by(EvaluationCondition.created_at)
            )
            .scalars()
            .all()
        )

    # ------------------------------------------------------------------- item
    @staticmethod
    def add_item(
        session: Session,
        *,
        study_id: str,
        kind: str,
        condition_id: str | None = None,
        run_id: str | None = None,
        ref: dict[str, Any] | None = None,
        payload: dict[str, Any] | None = None,
    ) -> EvaluationItem:
        if session.get(EvaluationStudy, study_id) is None:
            raise ValueError(f"unknown study {study_id}")
        item = EvaluationItem(
            study_id=study_id,
            condition_id=condition_id,
            run_id=run_id,
            kind=kind,
            ref=dict(ref or {}),
            payload=dict(payload or {}),
        )
        session.add(item)
        session.flush()
        return item

    # ------------------------------------------------------------------ score
    @staticmethod
    def add_score(
        session: Session,
        *,
        study_id: str,
        metric: str,
        value: float | None,
        condition_id: str | None = None,
        item_id: int | None = None,
        n: int = 0,
        ci_low: float | None = None,
        ci_high: float | None = None,
        source: str = "deterministic",
        detail: dict[str, Any] | None = None,
        caveat: str | None = None,
    ) -> EvaluationScore:
        score = EvaluationScore(
            study_id=study_id,
            condition_id=condition_id,
            item_id=item_id,
            metric=metric,
            value=value,
            n=max(0, int(n)),
            ci_low=ci_low,
            ci_high=ci_high,
            source=source,
            detail=dict(detail or {}),
            caveat=caveat,
        )
        session.add(score)
        session.flush()
        return score

    @staticmethod
    def record_report(
        session: Session,
        study_id: str,
        report: EvaluationReport,
        *,
        condition_id: str | None = None,
    ) -> list[EvaluationScore]:
        """Persist every metric in an :class:`EvaluationReport`."""
        rows: list[EvaluationScore] = []
        for item in report.flat():
            rows.append(
                EvaluationStore.add_score(
                    session,
                    study_id=study_id,
                    condition_id=condition_id,
                    metric=item["metric"],
                    value=item["value"],
                    n=item["n"],
                    ci_low=item["ci_low"],
                    ci_high=item["ci_high"],
                    source=item["source"],
                    detail={**item["detail"], "section": item["section"]},
                    caveat=item["caveat"],
                )
            )
        return rows

    @staticmethod
    def scores(
        session: Session,
        study_id: str,
        *,
        metric: str | None = None,
        condition_id: str | None = None,
    ) -> list[EvaluationScore]:
        statement = (
            select(EvaluationScore)
            .where(EvaluationScore.study_id == study_id)
            .order_by(EvaluationScore.computed_at)
        )
        if metric is not None:
            statement = statement.where(EvaluationScore.metric == metric)
        if condition_id is not None:
            statement = statement.where(
                EvaluationScore.condition_id == condition_id
            )
        return list(session.execute(statement).scalars().all())

    # --------------------------------------------------------------- judgment
    @staticmethod
    def add_judgment(
        session: Session,
        *,
        study_id: str,
        rubric: str,
        score: float | None = None,
        label: str | None = None,
        rationale: str | None = None,
        item_id: int | None = None,
        model: str | None = None,
        provider: str | None = None,
        prompt_hash: str = "",
        rater_id: str | None = None,
        is_human: bool = False,
    ) -> EvaluationJudgment:
        """Record a judge or human label.

        The database constraint enforces provenance. This method raises first so
        the caller gets an actionable message rather than an IntegrityError.
        """
        if is_human:
            if not rater_id:
                raise ValueError("a human judgment requires a rater_id")
            if model is not None or prompt_hash:
                raise ValueError("a human judgment must not carry a model or prompt hash")
        else:
            if not model:
                raise ValueError("a model judgment requires a model id")
            if len(prompt_hash) != 64:
                raise ValueError(
                    "a model judgment requires the SHA-256 prompt hash (64 hex characters)"
                )
            if rater_id:
                raise ValueError("a model judgment must not carry a rater_id")
        if score is None and label is None:
            raise ValueError("a judgment requires a score or a label")
        judgment = EvaluationJudgment(
            study_id=study_id,
            item_id=item_id,
            model=model,
            provider=provider,
            prompt_hash=prompt_hash,
            rubric=rubric,
            score=score,
            label=label,
            rationale=rationale,
            rater_id=rater_id,
            is_human=is_human,
        )
        session.add(judgment)
        session.flush()
        return judgment

    @staticmethod
    def judgments(
        session: Session,
        study_id: str,
        *,
        is_human: bool | None = None,
        rubric: str | None = None,
    ) -> list[EvaluationJudgment]:
        statement = (
            select(EvaluationJudgment)
            .where(EvaluationJudgment.study_id == study_id)
            .order_by(EvaluationJudgment.created_at)
        )
        if is_human is not None:
            statement = statement.where(EvaluationJudgment.is_human == is_human)
        if rubric is not None:
            statement = statement.where(EvaluationJudgment.rubric == rubric)
        return list(session.execute(statement).scalars().all())

    # ---------------------------------------------------------------- summary
    @staticmethod
    def summary(session: Session, study_id: str) -> dict[str, Any]:
        study = session.get(EvaluationStudy, study_id)
        if study is None:
            raise ValueError(f"unknown study {study_id}")
        conditions = EvaluationStore.conditions(session, study_id)
        scores = EvaluationStore.scores(session, study_id)
        judgments = EvaluationStore.judgments(session, study_id)
        return {
            "study": {
                "study_id": study.study_id,
                "name": study.name,
                "question": study.question,
                "status": study.status,
                "primary_metric": study.primary_metric,
                "expected_direction": study.expected_direction,
                "min_effect": study.min_effect,
                "n_planned": study.n_planned,
                "protocol": study.protocol,
                "created_by": study.created_by,
                "created_at": study.created_at.isoformat()
                if study.created_at
                else None,
                "completed_at": study.completed_at.isoformat()
                if study.completed_at
                else None,
                "notes": study.notes,
            },
            "conditions": [
                {
                    "condition_id": condition.condition_id,
                    "label": condition.label,
                    "run_id": condition.run_id,
                    "config": condition.config,
                }
                for condition in conditions
            ],
            "scores": [
                {
                    "metric": score.metric,
                    "value": score.value,
                    "n": score.n,
                    "ci_low": score.ci_low,
                    "ci_high": score.ci_high,
                    "source": score.source,
                    "condition_id": score.condition_id,
                    "detail": score.detail,
                    "caveat": score.caveat,
                    "computed_at": score.computed_at.isoformat()
                    if score.computed_at
                    else None,
                }
                for score in scores
            ],
            "judgments": {
                "model": sum(1 for judgment in judgments if not judgment.is_human),
                "human": sum(1 for judgment in judgments if judgment.is_human),
            },
        }
