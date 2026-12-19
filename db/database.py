"""SQLite storage for check results, part traceability and test rig readings."""
import json
import os
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

import pandas as pd

DEFAULT_PATH = Path(__file__).parent / "assemvision.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS checks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    check_type TEXT NOT NULL,
    result TEXT NOT NULL,
    summary TEXT NOT NULL,
    details TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS part_links (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    chassis_number TEXT NOT NULL,
    part_type TEXT NOT NULL,
    part_number TEXT NOT NULL,
    notes TEXT NOT NULL DEFAULT '',
    UNIQUE (part_type, part_number)
);
CREATE TABLE IF NOT EXISTS rig_readings (
    check_id INTEGER NOT NULL REFERENCES checks(id),
    seconds REAL NOT NULL,
    rpm REAL NOT NULL,
    noise_db REAL NOT NULL,
    gear TEXT,
    amps REAL
);
"""


def _connect():
    # ASSEMVISION_DB lets the tests use a separate database file.
    conn = sqlite3.connect(os.environ.get("ASSEMVISION_DB", DEFAULT_PATH))
    conn.executescript(SCHEMA)
    # Databases made before the gear-by-gear test lack these two columns.
    have = {row[1] for row in conn.execute("PRAGMA table_info(rig_readings)")}
    for name, kind in (("gear", "TEXT"), ("amps", "REAL")):
        if name not in have:
            conn.execute(f"ALTER TABLE rig_readings ADD COLUMN {name} {kind}")
    return conn


def _now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _insert_check(conn, check_type, result, summary, details):
    cur = conn.execute(
        "INSERT INTO checks (created_at, check_type, result, summary, details)"
        " VALUES (?, ?, ?, ?, ?)",
        (_now(), check_type, result, summary, json.dumps(details or {})),
    )
    return cur.lastrowid


def save_check(check_type, result, summary, details=None):
    """Add one row to the history log and return its id."""
    with closing(_connect()) as conn, conn:
        return _insert_check(conn, check_type, result, summary, details)


def save_rig_run(result, summary, details, readings):
    """Save a test rig run: one history row plus every reading."""
    with closing(_connect()) as conn, conn:
        check_id = _insert_check(conn, "Test rig", result, summary, details)
        conn.executemany(
            "INSERT INTO rig_readings (check_id, seconds, rpm, noise_db, gear, amps)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            [(check_id, r["seconds"], r["rpm"], r["noise_db"], r["gear"], r["amps"])
             for r in readings],
        )
        return check_id


def link_part(chassis_number, part_type, part_number, notes=""):
    """Link a part to a tractor. Raises ValueError if the part is already used."""
    with closing(_connect()) as conn, conn:
        used = conn.execute(
            "SELECT chassis_number FROM part_links WHERE part_type = ? AND part_number = ?",
            (part_type, part_number),
        ).fetchone()
        if used:
            raise ValueError(f"{part_type} {part_number} is already linked to chassis {used[0]}.")
        conn.execute(
            "INSERT INTO part_links (created_at, chassis_number, part_type, part_number, notes)"
            " VALUES (?, ?, ?, ?, ?)",
            (_now(), chassis_number, part_type, part_number, notes),
        )
        _insert_check(
            conn, "Traceability", "LINKED",
            f"{part_type} {part_number} linked to chassis {chassis_number}",
            {"chassis_number": chassis_number, "part_type": part_type,
             "part_number": part_number, "notes": notes},
        )


def get_checks():
    with closing(_connect()) as conn:
        return pd.read_sql_query("SELECT * FROM checks ORDER BY id DESC", conn)


def get_part_links():
    with closing(_connect()) as conn:
        return pd.read_sql_query(
            "SELECT created_at, chassis_number, part_type, part_number, notes"
            " FROM part_links ORDER BY id DESC", conn)
