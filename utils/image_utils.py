"""
utils/image_utils.py
Image preprocessing utilities + real-time FPS counter.

Key responsibilities:
  • Resize frames for faster processing
  • Convert BGR ↔ RGB (OpenCV vs dlib/face_recognition colour order)
  • Draw bounding boxes, labels, confidence bars
  • Track and display FPS
"""

import time
import cv2
import numpy as np
from collections import deque

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
import config


# ── FPS Counter ───────────────────────────────────────────────────────────────

class FPSCounter:
    """
    Rolling-window FPS counter.
    Measures actual throughput over the last `window` frames
    rather than instantaneous frame delta (much smoother).
    """

    def __init__(self, window: int = 30):
        """
        Args:
            window: Number of recent frame timestamps to average over.
        """
        self._timestamps: deque = deque(maxlen=window)
        self._start = time.perf_counter()

    def tick(self):
        """Call once per processed frame."""
        self._timestamps.append(time.perf_counter())

    @property
    def fps(self) -> float:
        """Current rolling FPS. Returns 0.0 if fewer than 2 samples."""
        if len(self._timestamps) < 2:
            return 0.0
        elapsed = self._timestamps[-1] - self._timestamps[0]
        return (len(self._timestamps) - 1) / elapsed if elapsed > 0 else 0.0

    def reset(self):
        self._timestamps.clear()


# ── Frame preprocessing ───────────────────────────────────────────────────────

def resize_frame(frame: np.ndarray, scale: float = None) -> np.ndarray:
    """
    Scale a frame by `scale` factor.
    Default scale comes from config.PROCESS_SCALE.

    Smaller frames → faster face detection at cost of accuracy on tiny faces.
    """
    if scale is None:
        scale = config.PROCESS_SCALE
    if scale == 1.0:
        return frame
    width  = int(frame.shape[1] * scale)
    height = int(frame.shape[0] * scale)
    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_LINEAR)


def bgr_to_rgb(frame: np.ndarray) -> np.ndarray:
    """
    OpenCV loads images as BGR; dlib / face_recognition expect RGB.
    This is the #1 gotcha that causes poor detection.
    """
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def rgb_to_bgr(frame: np.ndarray) -> np.ndarray:
    """Convert RGB back to BGR for OpenCV display."""
    return cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)


def equalize_histogram(frame: np.ndarray) -> np.ndarray:
    """
    Histogram equalisation on the luminance channel (YCrCb).
    Improves face detection under poor / uneven lighting.
    """
    ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
    ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)


def preprocess_for_detection(frame: np.ndarray, scale: float = None) -> np.ndarray:
    """
    Full preprocessing pipeline used before face detection:
      1. Resize  (speed)
      2. BGR→RGB (dlib compatibility)

    Returns the small RGB frame ready for face_recognition functions.
    """
    small = resize_frame(frame, scale)
    rgb   = bgr_to_rgb(small)
    return rgb


# ── Scale helpers ─────────────────────────────────────────────────────────────

def scale_face_locations(
    face_locations: list,
    scale: float = None
) -> list:
    """
    face_recognition returns locations relative to the *small* frame.
    Scale them back up to match the *original* frame dimensions.

    face_location format: (top, right, bottom, left)
    """
    if scale is None:
        scale = config.PROCESS_SCALE
    inv = 1.0 / scale
    return [
        (
            int(top    * inv),
            int(right  * inv),
            int(bottom * inv),
            int(left   * inv),
        )
        for (top, right, bottom, left) in face_locations
    ]


# ── Drawing utilities ─────────────────────────────────────────────────────────

def draw_face_box(
    frame:      np.ndarray,
    location:   tuple,
    name:       str,
    confidence: float = None,
    known:      bool  = True,
) -> None:
    """
    Draw a bounding box + label on `frame` in-place.

    Args:
        frame:      BGR frame (will be modified in-place).
        location:   (top, right, bottom, left) in original frame coords.
        name:       Person name or "Unknown".
        confidence: Recognition confidence 0–100. None = don't show.
        known:      True = green box, False = red box.
    """
    top, right, bottom, left = location
    colour = config.COLOUR_KNOWN if known else config.COLOUR_UNKNOWN

    # ── Bounding rectangle ──
    cv2.rectangle(frame, (left, top), (right, bottom), colour, 2)

    # ── Label background ──
    label = name
    if confidence is not None and config.SHOW_CONFIDENCE:
        label = f"{name}  {confidence:.0f}%"

    (text_w, text_h), baseline = cv2.getTextSize(
        label,
        cv2.FONT_HERSHEY_DUPLEX,
        config.FONT_SCALE,
        config.FONT_THICKNESS,
    )
    label_top = bottom - text_h - baseline - 4
    cv2.rectangle(
        frame,
        (left,          label_top),
        (left + text_w, bottom),
        colour,
        cv2.FILLED,
    )

    # ── Name text ──
    cv2.putText(
        frame,
        label,
        (left, bottom - baseline - 2),
        cv2.FONT_HERSHEY_DUPLEX,
        config.FONT_SCALE,
        (255, 255, 255),    # White text
        config.FONT_THICKNESS,
        cv2.LINE_AA,
    )


def draw_confidence_bar(
    frame:      np.ndarray,
    location:   tuple,
    confidence: float,
    known:      bool = True,
) -> None:
    """
    Draw a thin confidence bar below the bounding box.
    Green fill proportional to confidence level.
    """
    top, right, bottom, left = location
    bar_y = bottom + 5
    bar_w = right - left
    fill  = int(bar_w * confidence / 100)

    # Background bar
    cv2.rectangle(frame, (left, bar_y), (right, bar_y + 6), (60, 60, 60), cv2.FILLED)
    # Filled portion
    colour = (0, 200, 0) if known else (0, 0, 200)
    cv2.rectangle(frame, (left, bar_y), (left + fill, bar_y + 6), colour, cv2.FILLED)


def draw_fps(frame: np.ndarray, fps: float) -> None:
    """Overlay current FPS in the top-left corner."""
    text   = f"FPS: {fps:.1f}"
    target = config.TARGET_FPS
    colour = config.COLOUR_FPS if fps >= target * 0.8 else (0, 0, 255)

    cv2.putText(
        frame, text, (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 2, cv2.LINE_AA,
    )


def draw_status_bar(frame: np.ndarray, message: str, colour=(200, 200, 200)) -> None:
    """Draw a status message at the bottom of the frame."""
    h = frame.shape[0]
    cv2.rectangle(frame, (0, h - 28), (frame.shape[1], h), (30, 30, 30), cv2.FILLED)
    cv2.putText(
        frame, message, (10, h - 8),
        cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 1, cv2.LINE_AA,
    )


def draw_multi_face_count(frame: np.ndarray, count: int) -> None:
    """Show detected face count in top-right corner."""
    text = f"Faces: {count}"
    (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
    x = frame.shape[1] - tw - 10
    cv2.putText(
        frame, text, (x, 30),
        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA,
    )


# ── Utility ───────────────────────────────────────────────────────────────────

def confidence_from_distance(distance: float, tolerance: float = None) -> float:
    """
    Convert face distance (0.0 = perfect match) to a 0–100 confidence %.

    Linear mapping:  distance 0.0 → 100%
                     distance tolerance → 0%
    Clamped to [0, 100].
    """
    if tolerance is None:
        tolerance = config.FACE_MATCH_TOLERANCE
    if tolerance == 0:
        return 100.0 if distance == 0 else 0.0
    pct = (1.0 - distance / tolerance) * 100.0
    return max(0.0, min(100.0, pct))