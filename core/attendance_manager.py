"""
core/attendance_manager.py
Attendance marking logic with cooldown, consecutive-hit validation, and storage.

Flow per frame:
  1. Receive list of recognised FaceDetection objects
  2. For each known (non-Unknown) face:
       a. Check consecutive hit counter (requires MIN_CONSECUTIVE_HITS)
       b. Check cooldown (avoid duplicate entries within N seconds)
       c. If both pass → write attendance record → notify callbacks
  3. Provide real-time stats for overlay / dashboard
"""

import logging
from collections import defaultdict
from datetime import datetime
from typing import Callable, Dict, List, Optional

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import config
from core.detector import FaceDetection
from utils.db_utils import record_attendance, has_attendance_today, get_today_summary

logger = logging.getLogger(__name__)


# ── Attendance Manager ─────────────────────────────────────────────────────────

class AttendanceManager:
    """
    Stateful manager that decides when to write an attendance record.

    State held in memory:
      • _hit_counters    — consecutive frame hits per person
      • _session_marked  — people already marked *this session* (in-memory)
      • _marked_times    — last mark timestamp per person
    """

    def __init__(
        self,
        cooldown_sec:      int = None,
        min_hits:          int = None,
        on_mark_callbacks: List[Callable] = None,
    ):
        """
        Args:
            cooldown_sec:      Seconds between re-marking same person.
            min_hits:          Consecutive frames required before marking.
            on_mark_callbacks: Functions called with (name, confidence, time)
                               when attendance is marked.
        """
        self.cooldown_sec  = cooldown_sec or config.ATTENDANCE_COOLDOWN_SEC
        self.min_hits      = min_hits     or config.MIN_CONSECUTIVE_HITS
        self._callbacks    = on_mark_callbacks or []

        # Per-session state
        self._hit_counters:   Dict[str, int]   = defaultdict(int)
        self._session_marked: Dict[str, float] = {}   # name → epoch of last mark
        self._today_count:    int              = 0
        self._total_frames:   int              = 0

    # ── Process detections ─────────────────────────────────────────────────────

    def process(self, detections: List[FaceDetection]) -> List[str]:
        """
        Process recognised faces from one frame.

        Args:
            detections: Recognised FaceDetection list from FaceRecognizer.

        Returns:
            List of names newly marked this call (usually empty or length 1+).
        """
        self._total_frames += 1
        newly_marked = []

        # Reset hit counters for people NOT seen this frame
        seen_names = {d.name for d in detections if d.name != "Unknown"}
        for name in list(self._hit_counters.keys()):
            if name not in seen_names:
                self._hit_counters[name] = 0

        for det in detections:
            if det.name == "Unknown":
                continue

            # Filter out low-confidence detections
            if det.confidence is not None and det.confidence < config.MIN_CONFIDENCE_DISPLAY:
                self._hit_counters[det.name] = 0
                continue

            # Increment consecutive hit counter
            self._hit_counters[det.name] += 1

            # Not enough consecutive hits yet
            if self._hit_counters[det.name] < self.min_hits:
                continue

            # Check cooldown (in-memory first for speed, then DB/CSV)
            if self._in_cooldown(det.name):
                continue

            # ── Mark attendance ──
            success = self._mark(det.name, det.confidence or 0.0)
            if success:
                newly_marked.append(det.name)
                self._hit_counters[det.name] = 0   # reset after marking

        return newly_marked

    # ── Internal helpers ───────────────────────────────────────────────────────

    def _in_cooldown(self, name: str) -> bool:
        """
        Two-level cooldown check:
          1. In-memory (fast) — avoids DB lookup on every frame
          2. Persistent storage — for correctness after restart
        """
        now = datetime.now().timestamp()

        # 1. In-memory check
        last = self._session_marked.get(name)
        if last is not None and (now - last) < self.cooldown_sec:
            return True

        # 2. Storage check (only if not recently seen in-memory)
        if has_attendance_today(name):
            # Populate in-memory cache so we skip DB next time
            self._session_marked[name] = now
            return True

        return False

    def _mark(self, name: str, confidence: float) -> bool:
        """
        Write one attendance record and notify callbacks.
        """
        success = record_attendance(name, confidence)

        if success:
            now = datetime.now().timestamp()
            self._session_marked[name] = now
            self._today_count += 1

            ts = datetime.fromtimestamp(now).strftime("%H:%M:%S")
            logger.info(f"[MARKED] Attendance marked: {name} at {ts} ({confidence:.1f}%)")

            for cb in self._callbacks:
                try:
                    cb(name, confidence, ts)
                except Exception as e:
                    logger.warning(f"Callback error: {e}")

        return success

    # ── Callback management ────────────────────────────────────────────────────

    def add_callback(self, fn: Callable) -> None:
        """Register a callback: fn(name: str, confidence: float, time: str)"""
        self._callbacks.append(fn)

    # ── Stats & reporting ──────────────────────────────────────────────────────

    @property
    def today_count(self) -> int:
        """Number of unique attendances marked today (session + DB)."""
        return len(get_today_summary())

    @property
    def session_marked_names(self) -> List[str]:
        """Names marked since system started."""
        return list(self._session_marked.keys())

    def get_hit_progress(self, name: str) -> int:
        """
        Current consecutive hit count for a name.
        Useful for drawing a 'locking on' progress bar in the UI.
        """
        return self._hit_counters.get(name, 0)

    def today_summary(self) -> List[dict]:
        """Full list of today's attendance records from storage."""
        return get_today_summary()

    def reset_session(self) -> None:
        """Clear in-memory state (does not touch storage)."""
        self._hit_counters.clear()
        self._session_marked.clear()
        self._today_count = 0
        logger.info("Attendance session reset")