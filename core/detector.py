"""
core/detector.py
Real-time multi-face detector using OpenCV + face_recognition (dlib).

Key design decisions:
  • Process every Nth frame (config.PROCESS_EVERY_N) — trades latency for FPS
  • Downscale before detection, then map coords back to original resolution
  • Returns structured FaceDetection objects for the recognizer
"""

import logging
import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import numpy as np
import face_recognition

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import config
from utils.image_utils import preprocess_for_detection, scale_face_locations

logger = logging.getLogger(__name__)


# ── Data class ─────────────────────────────────────────────────────────────────

@dataclass
class FaceDetection:
    """
    Represents one detected face in a frame.

    Attributes:
        location:   (top, right, bottom, left) in *original* frame coords.
        encoding:   128-d numpy array. None until encoder assigns it.
        name:       Recognised person name. "Unknown" until recognizer runs.
        confidence: Recognition confidence 0–100. None until recognizer runs.
        frame_idx:  Frame number this detection came from.
    """
    location:   Tuple[int, int, int, int]
    encoding:   Optional[np.ndarray] = None
    name:       str                  = "Unknown"
    confidence: Optional[float]      = None
    frame_idx:  int                  = 0

    @property
    def top(self)    -> int: return self.location[0]
    @property
    def right(self)  -> int: return self.location[1]
    @property
    def bottom(self) -> int: return self.location[2]
    @property
    def left(self)   -> int: return self.location[3]

    @property
    def center(self) -> Tuple[int, int]:
        return (
            (self.left + self.right)  // 2,
            (self.top  + self.bottom) // 2,
        )


# ── Detector ───────────────────────────────────────────────────────────────────

class FaceDetector:
    """
    Wraps face_recognition + OpenCV for optimised multi-face detection.

    Performance optimisations:
      1. Frame skipping     — only detect every Nth frame
      2. Resolution scaling — detect on small frame, draw on full frame
      3. Encoding on demand — only encode when location changes
    """

    def __init__(
        self,
        model:          str   = None,
        upsample:       int   = None,
        process_scale:  float = None,
        process_every_n: int  = None,
    ):
        self.model           = model          or config.DETECTION_MODEL
        self.upsample        = upsample       or config.UPSAMPLE_TIMES
        self.process_scale   = process_scale  or config.PROCESS_SCALE
        self.process_every_n = process_every_n or config.PROCESS_EVERY_N

        # State across frames
        self._frame_count:      int              = 0
        self._last_detections:  List[FaceDetection] = []
        self._last_process_time: float           = 0.0

    # ── Main detection method ──────────────────────────────────────────────────

    def detect(self, bgr_frame: np.ndarray) -> List[FaceDetection]:
        """
        Detect all faces in the given BGR frame.

        On process frames:  runs full detection + encoding
        On skip frames:     returns cached results from last process frame

        Args:
            bgr_frame: Full-resolution BGR frame from OpenCV.

        Returns:
            List of FaceDetection objects (may be empty).
        """
        self._frame_count += 1
        should_process = (self._frame_count % self.process_every_n == 0)

        if not should_process:
            return self._last_detections

        t0 = time.perf_counter()

        # 1. Preprocess: resize + BGR→RGB
        small_rgb = preprocess_for_detection(bgr_frame, self.process_scale)

        # 2. Locate faces in the small frame
        small_locations = face_recognition.face_locations(
            small_rgb,
            number_of_times_to_upsample=self.upsample,
            model=self.model,
        )

        if not small_locations:
            self._last_detections = []
            return []

        # 3. Scale locations back to original resolution
        orig_locations = scale_face_locations(small_locations, self.process_scale)

        # 4. Generate 128-d encodings from the small frame
        #    (more efficient than encoding the large frame)
        encodings = face_recognition.face_encodings(
            small_rgb,
            known_face_locations=small_locations,
        )

        # 5. Build FaceDetection objects
        detections = []
        for loc, enc in zip(orig_locations, encodings):
            detections.append(FaceDetection(
                location=loc,
                encoding=enc,
                frame_idx=self._frame_count,
            ))

        self._last_detections   = detections
        self._last_process_time = time.perf_counter() - t0

        if len(detections) > 1:
            logger.debug(f"Frame {self._frame_count}: {len(detections)} faces detected")

        return detections

    # ── Camera management ──────────────────────────────────────────────────────

    @staticmethod
    def open_camera(
        index:  int = None,
        width:  int = None,
        height: int = None,
    ) -> cv2.VideoCapture:
        """
        Open and configure a webcam capture.

        Args:
            index:  Camera device index (0 = default).
            width:  Requested frame width in pixels.
            height: Requested frame height in pixels.

        Returns:
            Opened cv2.VideoCapture object.

        Raises:
            RuntimeError: If camera cannot be opened.
        """
        idx = index  if index  is not None else config.CAMERA_INDEX
        w   = width  if width  is not None else config.FRAME_WIDTH
        h   = height if height is not None else config.FRAME_HEIGHT

        cap = cv2.VideoCapture(idx)
        if not cap.isOpened():
            raise RuntimeError(
                f"Cannot open camera {idx}. "
                "Check that a webcam is connected and not used by another app."
            )

        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        cap.set(cv2.CAP_PROP_BUFFERSIZE,   1)   # Minimise latency / lag

        actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        logger.info(f"Camera {idx} opened at {actual_w}×{actual_h}")

        return cap

    # ── Properties ─────────────────────────────────────────────────────────────

    @property
    def last_process_time_ms(self) -> float:
        """Time (ms) spent on the last detection pass."""
        return self._last_process_time * 1000

    @property
    def frame_count(self) -> int:
        return self._frame_count

    def reset(self) -> None:
        """Reset frame counter and cached detections."""
        self._frame_count      = 0
        self._last_detections  = []