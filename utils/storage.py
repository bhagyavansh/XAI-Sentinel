import json
import os
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from config.settings import ARTIFACTS


def database_path():
    return Path(os.environ.get("XAI_SENTINEL_DB", ARTIFACTS / "history.sqlite3"))


def connect(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=15)
    connection.execute("""
        CREATE TABLE IF NOT EXISTS experiments (
            id INTEGER PRIMARY KEY,
            created TEXT NOT NULL,
            payload TEXT NOT NULL
        )
    """)
    return connection


def save(results, path=None):
    if not results:
        return
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with closing(connect(path or database_path())) as connection, connection:
        connection.executemany("INSERT INTO experiments (created, payload) VALUES (?, ?)",
                               [(timestamp, json.dumps(result, allow_nan=False)) for result in results])


def history(path=None):
    with closing(connect(path or database_path())) as connection:
        records = connection.execute("SELECT id, created, payload FROM experiments ORDER BY id DESC").fetchall()
    return [{**json.loads(payload), "id": identifier, "timestamp": created} for identifier, created, payload in records]
