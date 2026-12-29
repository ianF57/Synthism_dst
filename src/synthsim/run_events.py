"""The run timeline.

Every state change a run goes through is appended to ``run_events``. This is
what makes "what happened to this run" answerable without reading logs, and it
is what the frontend's status view renders.

Two properties matter:

* **Append-only.** Enforced for real (ORM guards plus a database trigger), so a
  support conversation reconstructs the same story the customer saw.
* **Densely numbered.** ``seq`` is per-run and monotonic, assigned inside the
  same transaction as the change it describes. A gap means an event was lost;
  ``tests/test_run_events.py`` asserts there are none.

The timeline is also a small audit log for the run itself, separate from the
administrator-facing ``audit_log``: it records what the *system* did to a run,
not what a *person* did to an account.
"""

from __future__ import annotations

import logging

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from .models import RunEvent

log = logging.getLogger(__name__)


class RunTimeline:
    """Append-only event log for one run."""

    @staticmethod
    def next_seq(session: Session, run_id: str) -> int:
        """The next sequence number for this run, starting at 1."""
        current = session.execute(
            select(func.max(RunEvent.seq)).where(RunEvent.run_id == run_id)
        ).scalar_one_or_none()
        return int(current or 0) + 1

    @classmethod
    def append(
        cls,
        session: Session,
        run_id: str,
        event_type: str,
        message: str = "",
        payload: dict | None = None,
    ) -> RunEvent:
        """Append one event.

        Called inside the transaction that performs the change, so an event
        cannot describe something that then rolled back.
        """
        # ``seq`` is MAX(seq)+1, which is not atomic. Two sessions appending to
        # the same run at the same moment can read the same maximum; the unique
        # constraint then fails one of them. Retrying inside a SAVEPOINT turns
        # that collision into a new sequence number instead of a failed
        # transaction, which matters when one writer is the cancel endpoint and
        # the other is the worker recording the run's outcome.
        last_error: IntegrityError | None = None
        for _attempt in range(3):
            event = RunEvent(
                run_id=run_id,
                seq=cls.next_seq(session, run_id),
                event_type=event_type,
                message=message[:500],
                payload=payload or {},
            )
            try:
                with session.begin_nested():
                    session.add(event)
                    session.flush()
            except IntegrityError as exc:
                last_error = exc
                continue
            log.debug(
                "run event",
                extra={"run_id": run_id, "seq": event.seq, "event_type": event_type},
            )
            return event
        raise RuntimeError(
            "could not append a run event after three sequence collisions"
        ) from last_error

    @staticmethod
    def list_for_run(session: Session, run_id: str) -> list[RunEvent]:
        """Oldest first, which is how a timeline is read."""
        return list(
            session.execute(
                select(RunEvent).where(RunEvent.run_id == run_id).order_by(RunEvent.seq)
            )
            .scalars()
            .all()
        )

    @staticmethod
    def to_public(events: list[RunEvent]) -> list[dict]:
        return [
            {
                "seq": e.seq,
                "event_type": e.event_type,
                "message": e.message,
                "payload": e.payload or {},
                "created_at": e.created_at.isoformat() if e.created_at else None,
            }
            for e in events
        ]

    @staticmethod
    def verify_sequence(events: list[RunEvent]) -> list[str]:
        """Check the sequence is dense and monotonic. Returns discrepancies."""
        problems: list[str] = []
        expected = 1
        for event in sorted(events, key=lambda e: e.seq):
            if event.seq != expected:
                problems.append(
                    f"expected seq {expected}, found {event.seq} "
                    f"({event.event_type}) — an event is missing or out of order"
                )
                expected = event.seq
            expected += 1
        return problems
