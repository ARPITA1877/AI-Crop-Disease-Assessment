"""Optional result history stored in SQLite (no images are stored)."""
import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS analyses (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    module     TEXT NOT NULL,
    headline   TEXT NOT NULL,
    details    TEXT NOT NULL
)
"""


class HistoryDB:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as conn:
            conn.execute(SCHEMA)
            conn.commit()

    def add(self, module, headline, details):
        stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        with closing(sqlite3.connect(self.path)) as conn:
            conn.execute(
                "INSERT INTO analyses (created_at, module, headline, details) VALUES (?, ?, ?, ?)",
                (stamp, module, headline, json.dumps(details)),
            )
            conn.commit()

    def recent(self, limit=50):
        with closing(sqlite3.connect(self.path)) as conn:
            rows = conn.execute(
                "SELECT id, created_at, module, headline, details FROM analyses "
                "ORDER BY id DESC LIMIT ?", (int(limit),)
            ).fetchall()
        return [
            {"id": r[0], "created_at": r[1], "module": r[2], "headline": r[3],
             "details": json.loads(r[4])}
            for r in rows
        ]

    def counts(self):
        with closing(sqlite3.connect(self.path)) as conn:
            rows = conn.execute("SELECT module, COUNT(*) FROM analyses GROUP BY module").fetchall()
        result = {"detection": 0, "severity": 0, "risk": 0}
        result.update({m: n for m, n in rows})
        return result

    def clear(self):
        with closing(sqlite3.connect(self.path)) as conn:
            conn.execute("DELETE FROM analyses")
            conn.commit()
