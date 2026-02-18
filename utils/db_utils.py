"""
utils/db_utils.py
Attendance data persistence layer.

Supports two backends (configurable via config.STORAGE_BACKEND):
  • CSV  — one file per day, human-readable, easy to export
  • SQLite — queryable, supports history across days
  • Both — write to both simultaneously
"""

import csv
import sqlite3
import logging
from datetime import datetime, date
from pathlib import Path
from typing import List, Optional, Dict

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
import config

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════════
# SQLite backend
# ═══════════════════════════════════════════════════════════════════════════════

def get_db_connection() -> sqlite3.Connection:
    """
    Open (or create) the SQLite database and ensure the schema exists.
    Uses WAL journal mode for better concurrent read performance.
    """
    config.ATTENDANCE_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(config.DB_FILE))
    conn.row_factory = sqlite3.Row          # rows behave like dicts
    conn.execute("PRAGMA journal_mode=WAL") # better concurrency
    conn.execute("PRAGMA foreign_keys=ON")
    _create_schema(conn)
    return conn


def _create_schema(conn: sqlite3.Connection) -> None:
    """Create tables if they don't exist yet."""
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS attendance (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            name        TEXT    NOT NULL,
            date        TEXT    NOT NULL,   -- YYYY-MM-DD
            time_in     TEXT    NOT NULL,   -- HH:MM:SS
            timestamp   REAL    NOT NULL,   -- Unix epoch for sorting
            confidence  REAL    DEFAULT 0.0,
            camera_id   INTEGER DEFAULT 0
        );

        CREATE INDEX IF NOT EXISTS idx_attendance_name_date
            ON attendance(name, date);

        CREATE TABLE IF NOT EXISTS persons (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            name        TEXT    NOT NULL UNIQUE,
            registered  TEXT    NOT NULL,   -- ISO datetime
            image_count INTEGER DEFAULT 0
        );
    """)
    conn.commit()


def record_attendance_db(
    name:       str,
    confidence: float  = 0.0,
    camera_id:  int    = 0,
    conn:       Optional[sqlite3.Connection] = None,
) -> bool:
    """
    Insert an attendance record into SQLite.
    Returns True on success, False on error.
    """
    close_after = conn is None
    if conn is None:
        conn = get_db_connection()

    now = datetime.now()
    try:
        conn.execute(
            """
            INSERT INTO attendance (name, date, time_in, timestamp, confidence, camera_id)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                name,
                now.strftime("%Y-%m-%d"),
                now.strftime("%H:%M:%S"),
                now.timestamp(),
                round(confidence, 2),
                camera_id,
            ),
        )
        conn.commit()
        return True
    except sqlite3.Error as e:
        logger.error(f"SQLite insert error: {e}")
        return False
    finally:
        if close_after:
            conn.close()


def has_attendance_today_db(
    name: str,
    cooldown_sec: int  = None,
    conn: Optional[sqlite3.Connection] = None,
) -> bool:
    """
    Check if `name` has been marked within the cooldown window today.
    """
    if cooldown_sec is None:
        cooldown_sec = config.ATTENDANCE_COOLDOWN_SEC

    close_after = conn is None
    if conn is None:
        conn = get_db_connection()

    today     = date.today().isoformat()
    now_epoch = datetime.now().timestamp()
    cutoff    = now_epoch - cooldown_sec

    try:
        row = conn.execute(
            """
            SELECT id FROM attendance
            WHERE name = ? AND date = ? AND timestamp >= ?
            LIMIT 1
            """,
            (name, today, cutoff),
        ).fetchone()
        return row is not None
    finally:
        if close_after:
            conn.close()


def get_attendance_today_db(
    conn: Optional[sqlite3.Connection] = None,
) -> List[Dict]:
    """Return all attendance records for today."""
    close_after = conn is None
    if conn is None:
        conn = get_db_connection()

    today = date.today().isoformat()
    try:
        rows = conn.execute(
            "SELECT * FROM attendance WHERE date = ? ORDER BY timestamp",
            (today,),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        if close_after:
            conn.close()


def get_attendance_by_date_db(target_date: str) -> List[Dict]:
    """Return attendance records for a specific date (YYYY-MM-DD)."""
    with get_db_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM attendance WHERE date = ? ORDER BY timestamp",
            (target_date,),
        ).fetchall()
    return [dict(r) for r in rows]


def register_person_db(name: str, image_count: int = 0) -> None:
    """Upsert a person record in the persons table."""
    with get_db_connection() as conn:
        conn.execute(
            """
            INSERT INTO persons (name, registered, image_count)
            VALUES (?, ?, ?)
            ON CONFLICT(name) DO UPDATE SET image_count = excluded.image_count
            """,
            (name, datetime.now().isoformat(), image_count),
        )
        conn.commit()


# ═══════════════════════════════════════════════════════════════════════════════
# CSV backend
# ═══════════════════════════════════════════════════════════════════════════════

CSV_HEADERS = ["Name", "Date", "Time", "Confidence", "CameraID"]


def _today_csv_path() -> Path:
    config.ATTENDANCE_DIR.mkdir(parents=True, exist_ok=True)
    filename = datetime.now().strftime(config.CSV_FILENAME_PATTERN)
    return config.ATTENDANCE_DIR / filename


def _ensure_csv_headers(path: Path) -> None:
    """Write CSV headers if the file is new/empty."""
    if not path.exists() or path.stat().st_size == 0:
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_HEADERS)
            writer.writeheader()


def record_attendance_csv(
    name:       str,
    confidence: float = 0.0,
    camera_id:  int   = 0,
) -> bool:
    """Append one attendance record to today's CSV file."""
    path = _today_csv_path()
    _ensure_csv_headers(path)

    now = datetime.now()
    try:
        with open(path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_HEADERS)
            writer.writerow({
                "Name":       name,
                "Date":       now.strftime("%Y-%m-%d"),
                "Time":       now.strftime("%H:%M:%S"),
                "Confidence": f"{confidence:.2f}",
                "CameraID":   camera_id,
            })
        return True
    except OSError as e:
        logger.error(f"CSV write error: {e}")
        return False


def has_attendance_today_csv(name: str, cooldown_sec: int = None) -> bool:
    """
    Check CSV for a recent attendance record for `name`.
    Scans today's file for the most recent row matching name,
    then checks if it's within the cooldown window.
    """
    if cooldown_sec is None:
        cooldown_sec = config.ATTENDANCE_COOLDOWN_SEC

    path = _today_csv_path()
    if not path.exists():
        return False

    today_str   = date.today().strftime("%Y-%m-%d")
    now_epoch   = datetime.now().timestamp()
    last_seen   = None

    try:
        with open(path, "r", newline="") as f:
            for row in csv.DictReader(f):
                if row["Name"] == name and row["Date"] == today_str:
                    try:
                        dt = datetime.strptime(
                            f"{row['Date']} {row['Time']}", "%Y-%m-%d %H:%M:%S"
                        )
                        last_seen = dt.timestamp()
                    except ValueError:
                        pass
    except OSError:
        return False

    if last_seen is None:
        return False
    return (now_epoch - last_seen) < cooldown_sec


# ═══════════════════════════════════════════════════════════════════════════════
# Unified API  (used by attendance_manager.py)
# ═══════════════════════════════════════════════════════════════════════════════

def record_attendance(name: str, confidence: float = 0.0, camera_id: int = 0) -> bool:
    """Write attendance to configured backend(s). Returns True if all succeeded."""
    backend = config.STORAGE_BACKEND
    results = []

    if backend in ("csv", "both"):
        results.append(record_attendance_csv(name, confidence, camera_id))
    if backend in ("sqlite", "both"):
        results.append(record_attendance_db(name, confidence, camera_id))

    if results:
        logger.info(f"Attendance marked: {name} ({confidence:.1f}%)")
    return all(results)


def has_attendance_today(name: str) -> bool:
    """Check cooldown using the primary backend."""
    backend = config.STORAGE_BACKEND
    if backend in ("sqlite", "both"):
        return has_attendance_today_db(name)
    return has_attendance_today_csv(name)


def get_today_summary() -> List[Dict]:
    """
    Return all unique names marked today with their first-seen time.
    Pulls from SQLite if available, else CSV.
    """
    backend = config.STORAGE_BACKEND
    if backend in ("sqlite", "both"):
        records = get_attendance_today_db()
        # Deduplicate — keep first occurrence per name
        seen: Dict[str, Dict] = {}
        for r in records:
            if r["name"] not in seen:
                seen[r["name"]] = r
        return list(seen.values())

    # CSV fallback
    path = _today_csv_path()
    if not path.exists():
        return []
    seen: Dict[str, Dict] = {}
    with open(path, "r", newline="") as f:
        for row in csv.DictReader(f):
            if row["Name"] not in seen:
                seen[row["Name"]] = row
    return list(seen.values())