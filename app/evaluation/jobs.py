"""SQLite evaluation queue with atomic claims, expiring leases, and fenced completion.

Multiple worker processes may share one local database. This is deliberately a
single-host design, not a substitute for a distributed broker at large scale.
"""

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from time import time
from typing import Any
from uuid import uuid4

from app.evaluation.agents import AgentSuite


class EvaluationQueue:
    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.connection() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("""CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY, payload TEXT NOT NULL, state TEXT NOT NULL DEFAULT 'queued',
                attempts INTEGER NOT NULL DEFAULT 0, token TEXT, lease_until REAL,
                result TEXT, error TEXT, created REAL NOT NULL
            )""")

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def enqueue(self, suite: AgentSuite, key: str) -> str:
        if not key or len(key) > 200:
            raise ValueError("Idempotency key must contain 1-200 characters")
        payload = suite.model_dump_json()
        with self.connection() as db:
            db.execute(
                "INSERT OR IGNORE INTO jobs(id, payload, created) VALUES (?, ?, ?)",
                (key, payload, time()),
            )
            row = db.execute("SELECT payload FROM jobs WHERE id=?", (key,)).fetchone()
            if row["payload"] != payload:
                raise ValueError("Idempotency key already used with a different dataset")
        return key

    def claim(
        self, *, lease_seconds: float = 60, now: float | None = None
    ) -> dict[str, Any] | None:
        if lease_seconds <= 0:
            raise ValueError("Lease must be positive")
        tick = time() if now is None else now
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute(
                """UPDATE jobs SET state='failed', token=NULL, error='lease_exhausted'
                WHERE state='running' AND lease_until<=? AND attempts>=3""",
                (tick,),
            )
            row = db.execute(
                """SELECT * FROM jobs WHERE state='queued' OR
                (state='running' AND lease_until<=? AND attempts<3)
                ORDER BY created, id LIMIT 1""",
                (tick,),
            ).fetchone()
            if row is None:
                return None
            token = uuid4().hex
            db.execute(
                """UPDATE jobs SET state='running', attempts=attempts+1,
                token=?, lease_until=? WHERE id=?""",
                (token, tick + lease_seconds, row["id"]),
            )
            return {
                "id": row["id"],
                "token": token,
                "suite": AgentSuite.model_validate_json(row["payload"]),
            }

    def renew(self, job_id: str, token: str, *, lease_seconds: float = 60) -> bool:
        tick = time()
        with self.connection() as db:
            cursor = db.execute(
                """UPDATE jobs SET lease_until=? WHERE id=? AND token=?
                AND state='running' AND lease_until>?""",
                (tick + lease_seconds, job_id, token, tick),
            )
            return cursor.rowcount == 1

    def finish(
        self, job_id: str, token: str, *, result: str | None = None, error: str | None = None
    ) -> bool:
        if (result is None) == (error is None):
            raise ValueError("Provide exactly one result or error")
        with self.connection() as db:
            cursor = db.execute(
                """UPDATE jobs SET state=?, result=?, error=?, token=NULL
                WHERE id=? AND token=? AND state='running' AND lease_until>?""",
                ("failed" if error else "succeeded", result, error, job_id, token, time()),
            )
            return cursor.rowcount == 1

    def get(self, job_id: str) -> dict[str, Any] | None:
        with self.connection() as db:
            row = db.execute(
                """SELECT id, state, attempts, result, error, created
                FROM jobs WHERE id=?""",
                (job_id,),
            ).fetchone()
            if row is None:
                return None
            data = dict(row)
            data["result"] = json.loads(data["result"]) if data["result"] else None
            return data
