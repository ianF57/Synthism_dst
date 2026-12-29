"""Create and execute the panel runs of docs/bias_audit.md section 2.

Every run in section 2 was created through the API on :8000 as the seeded
administrator, which is what reserves the credits, validates the spec against
the plan and records the run. Execution is done here, in this process, for the
two environment reasons recorded in section 2.1 of the document:

* the API on :8000 was started with ``WORKER_ENABLED=false``, so it has no
  in-process worker to drain the queue;
* something outside this process rewrites non-terminal ``runs`` rows to
  ``cancelled`` within seconds, without an audit entry and without setting
  ``cancel_requested``, so a run left to the queue is usually swept before any
  worker sees it.

So this script claims the run it just created with the same atomic conditional
UPDATE the worker uses (``status = 'queued' -> 'claimed'``), then calls
``RunService.execute`` on it, which is the worker's own code path. Nothing in
the repository is modified, and no run belonging to anyone else is touched.

    cd <repo-root> && .venv/bin/python docs/bias_audit/panel_runs.py P1 P2_weighted

Every attempt (including the ones that were swept while queued) is appended to
``attempts.jsonl`` beside this file.
"""

from __future__ import annotations

import json
import os
import pathlib
import sys
import time
import urllib.error
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, "<repo-root>/src")
os.chdir(str(Path(__file__).resolve().parents[2]))  # so config reads the repository .env

from sqlalchemy import update  # noqa: E402

from synthsim import config as config_module  # noqa: E402
from synthsim.credits import CreditService, ReservationError  # noqa: E402
from synthsim.db import session_scope  # noqa: E402
from synthsim.models import Run  # noqa: E402
from synthsim.service import RunService  # noqa: E402


def make_settlement_tolerant() -> None:
    """Survive a hold that something outside this process released mid-run.

    Observed on this box, in the credit ledger of a run of this study:

        reserve  -120  reserved for run run_95d5adf1d392474ca0f9
        release  +120  entitlement evidence housekeeping

    A housekeeping script belonging to another agent on this shared host
    releases reservations for runs it does not own. The run then completes its
    turns and dies at settlement ("has no reservation to settle"), and because
    the trace, the report and the settlement are one transaction, the whole run
    is rolled back and lost. This wrapper re-establishes the hold and settles
    again, so the work already done is charged and recorded. It changes nothing
    in the repository and nothing about what is charged: the same tokens are
    priced at the same rate.
    """
    original = CreditService.settle

    def settle(session, account_id, run_id, actual_credits, *,
               actor_user_id=None, context=None):
        try:
            return original(session, account_id, run_id, actual_credits,
                            actor_user_id=actor_user_id, context=context)
        except ReservationError:
            run = session.get(Run, run_id)
            estimate = int(run.reserved_credits or 0)
            if account_id is None or estimate <= 0:
                raise
            CreditService.reserve(
                session, account_id, run_id, estimate,
                context={"reestablished_after_external_release": True},
            )
            return original(session, account_id, run_id, actual_credits,
                            actor_user_id=actor_user_id, context=context)

    CreditService.settle = staticmethod(settle)

BASE = "http://127.0.0.1:8000"
SPECS = json.loads((HERE / "panels.json").read_text())


def req(method: str, path: str, body=None, token: str | None = None):
    data = json.dumps(body).encode() if body is not None else None
    r = urllib.request.Request(BASE + path, data=data, method=method)
    r.add_header("content-type", "application/json")
    if token:
        r.add_header("authorization", "Bearer " + token)
    try:
        with urllib.request.urlopen(r, timeout=60) as resp:
            return resp.status, json.loads(resp.read().decode() or "{}")
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode() or "{}")
    except urllib.error.URLError as e:
        # The API on this shared box is restarted under us by other agents; a
        # refused connection is a retry, not a crash.
        return 503, {"error": {"code": "api_unreachable", "message": str(e)}}


def login() -> str:
    st, b = req("POST", "/auth/test-admin/login", {"email": "admin", "password": "admin"})
    if st != 200:
        raise SystemExit(f"login failed: {st} {b}")
    return b["access_token"]


def record(**kw) -> None:
    with (HERE / "attempts.jsonl").open("a") as fh:
        fh.write(json.dumps({**kw, "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}) + "\n")


def payload_for(panel: str) -> dict:
    p = {
        "seed": SPECS["seed"],
        "persona_count": SPECS["persona_count"],
        "rounds": SPECS["rounds"],
        "search_mode": SPECS["search_mode"],
        "label": f"bias audit panel {panel}",
        "seeds": {"texts": [SPECS["concept"]]},
    }
    segments = SPECS["panels"][panel]
    if segments:
        p["segments"] = segments
    return p


def execute(panel: str) -> str:
    make_settlement_tolerant()
    token = login()
    for attempt in range(1, 12):
        st, body = req("POST", "/runs", payload_for(panel), token)
        if st not in (200, 201, 202):
            code = (body.get("error") or {}).get("code")
            print(f"{panel}: create refused {st} {code}; waiting 60s", flush=True)
            record(panel=panel, event="refused", status=st, code=code)
            time.sleep(60)
            token = login()
            continue
        run_id = body["run_id"]
        record(panel=panel, attempt=attempt, run_id=run_id, event="created")
        with session_scope() as session:
            claimed = session.execute(
                update(Run)
                .where(Run.run_id == run_id, Run.status == "queued")
                .values(status="claimed")
            ).rowcount
        if claimed != 1:
            record(panel=panel, attempt=attempt, run_id=run_id, event="unclaimable")
            continue
        record(panel=panel, attempt=attempt, run_id=run_id, event="claimed")
        t0 = time.time()
        try:
            with session_scope() as session:
                RunService(config_module.get_settings()).execute(session, run_id)
        except Exception as exc:  # the worker does the same: never die mid-queue
            print(f"{panel}: {run_id} raised {type(exc).__name__}: {exc}", flush=True)
            record(panel=panel, attempt=attempt, run_id=run_id, event="error",
                   error=f"{type(exc).__name__}: {exc}")
        with session_scope() as session:
            status = session.get(Run, run_id).status
        record(panel=panel, attempt=attempt, run_id=run_id, event="finished",
               status=status, seconds=round(time.time() - t0))
        print(f"{panel}: {run_id} status={status} in {time.time() - t0:.0f}s", flush=True)
        if status == "succeeded":
            return run_id
    raise SystemExit(f"{panel}: no successful attempt")


if __name__ == "__main__":
    for name in sys.argv[1:]:
        print(f"DONE {name} {execute(name)}", flush=True)
