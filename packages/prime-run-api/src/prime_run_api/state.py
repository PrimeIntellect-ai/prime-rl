"""One writer per run. Readers share immutable, pre-encoded snapshots."""

import asyncio
import json
import sqlite3
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path

REVISION_BLOCK = 1_000_000


class RunState:
    def __init__(self, path: Path, run_id: str):
        self.db = sqlite3.connect(path, isolation_level=None)
        self.db.executescript("""
            PRAGMA journal_mode=WAL;
            PRAGMA synchronous=FULL;
            PRAGMA cache_size=-512;
            CREATE TABLE IF NOT EXISTS state(
                singleton INTEGER PRIMARY KEY CHECK(singleton=1),
                run TEXT NOT NULL, ceiling INTEGER NOT NULL, snapshot TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS actions(
                id TEXT PRIMARY KEY, payload TEXT NOT NULL, result TEXT NOT NULL
            );
        """)
        initial = {"run_id": run_id, "state": "starting", "checkpoints": [], "components": {}, "action": None}
        self.db.execute("INSERT OR IGNORE INTO state VALUES (1,?,0,?)", (run_id, json.dumps(initial)))
        owner, self.revision, snapshot = self.db.execute("SELECT run, ceiling, snapshot FROM state").fetchone()
        if owner != run_id:
            self.db.close()
            raise ValueError("Database belongs to a different run")
        self.data = json.loads(snapshot)
        self.changed = asyncio.Event()
        self._publish()

    def action(self, key: str) -> tuple[dict, dict] | None:
        row = self.db.execute("SELECT payload,result FROM actions WHERE id=?", (key,)).fetchone()
        return (json.loads(row[0]), json.loads(row[1])) if row else None

    def close(self) -> None:
        self.db.close()

    async def events(self, after: int) -> AsyncIterator[bytes]:
        # A slow reader holds at most one old frame. Every frame replaces the whole view.
        while True:
            wake = self.changed
            if after != self.revision:
                after = self.revision
                yield self.frame
                continue
            try:
                await asyncio.wait_for(wake.wait(), timeout=15)
            except TimeoutError:
                yield b": heartbeat\n\n"

    def update(self, *, payload: dict | None = None, **changes) -> None:
        data = self.data | changes
        if data == self.data:
            return
        durable = _durable(data)
        if durable != _durable(self.data):
            self.db.execute("BEGIN IMMEDIATE")
            try:
                if action := changes.get("action"):
                    self.db.execute(
                        "INSERT INTO actions VALUES(?,?,?) ON CONFLICT(id) DO UPDATE SET result=excluded.result",
                        (action["id"], json.dumps(payload), json.dumps(action)),
                    )
                self.db.execute("UPDATE state SET snapshot=?", (json.dumps(durable),))
                self.db.execute("COMMIT")
            except sqlite3.Error:
                self.db.execute("ROLLBACK")
                raise
        self.data = data
        self._publish()

    def _publish(self) -> None:
        # Reserve revisions before use. A process restart never reuses an in-memory cursor.
        if self.revision % REVISION_BLOCK == 0:
            self.db.execute("UPDATE state SET ceiling=?", (self.revision + REVISION_BLOCK,))
        self.revision += 1
        self.body = json.dumps(
            self.data | {"revision": self.revision, "observed_at": datetime.now(UTC).isoformat()}, separators=(",", ":")
        ).encode()
        self.frame = b"id: %d\ndata: %s\n\n" % (self.revision, self.body)
        self.changed.set()
        self.changed = asyncio.Event()


def _durable(data: dict) -> dict:
    checkpoints = [{k: v for k, v in c.items() if k != "transfer"} for c in data["checkpoints"]]
    milestones = {k: v for k, v in data.get("activity", {}).items() if "current" not in v}
    return data | {"components": {}, "checkpoints": checkpoints, "activity": milestones}
