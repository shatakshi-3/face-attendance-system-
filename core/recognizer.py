"""
core/recognizer.py
Face matching engine — compares live encodings to known encodings.

Consumes FaceDetection objects (with encodings) from detector.py,
assigns name + confidence, and returns enriched FaceDetection objects.
"""

import logging
from typing import List

import numpy as np

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import config
from core.detector import FaceDetection
from core.encoder import Encoder
from utils.face_utils import best_match
from utils.image_utils import confidence_from_distance

logger = logging.getLogger(__name__)


class FaceRecognizer:
    """
    Matches a list of FaceDetection objects against a known encodings database.

    Usage:
        recognizer = FaceRecognizer()
        recognizer.load()
        detections = recognizer.recognize(detections)
    """

    def __init__(self, encoder: Encoder = None, tolerance: float = None):
        """
        Args:
            encoder:   Encoder instance. Created fresh if not provided.
            tolerance: Override config.FACE_MATCH_TOLERANCE for this session.
        """
        self.encoder   = encoder or Encoder()
        self.tolerance = tolerance or config.FACE_MATCH_TOLERANCE
        self._loaded   = False

    # ── Setup ──────────────────────────────────────────────────────────────────

    def load(self) -> None:
        """Load known encodings from disk."""
        data = self.encoder.load()
        self._known_encodings: List[np.ndarray] = data.get("encodings", [])
        self._known_names:     List[str]         = data.get("names", [])
        self._loaded = True

        n = len(self._known_names)
        if n == 0:
            logger.warning(
                "No known encodings loaded — all faces will be 'Unknown'. "
                "Run: python scripts/train_encodings.py"
            )
        else:
            people = len(set(self._known_names))
            logger.info(f"Recognizer ready — {n} encodings, {people} people")

    def reload(self) -> None:
        """Hot-reload encodings without restarting the system."""
        self.encoder._data = None   # clear cache
        self.load()
        logger.info("Encodings hot-reloaded")

    # ── Core recognition ───────────────────────────────────────────────────────

    def recognize(self, detections: List[FaceDetection]) -> List[FaceDetection]:
        """
        Assign name + confidence to each FaceDetection.

        Mutates detections in-place AND returns the same list.

        Args:
            detections: List of FaceDetection objects with .encoding populated.

        Returns:
            Same list with .name and .confidence filled in.
        """
        if not self._loaded:
            self.load()

        for det in detections:
            if det.encoding is None:
                logger.debug("Skipping detection with no encoding")
                continue

            name, distance = best_match(
                self._known_encodings,
                self._known_names,
                det.encoding,
                tolerance=self.tolerance,
            )

            det.name       = name
            det.confidence = confidence_from_distance(distance, self.tolerance)

        return detections

    def recognize_one(self, encoding: np.ndarray):
        """
        Convenience method — match a single encoding.

        Returns:
            (name: str, confidence: float)
        """
        if not self._loaded:
            self.load()
        name, distance = best_match(
            self._known_encodings,
            self._known_names,
            encoding,
            tolerance=self.tolerance,
        )
        confidence = confidence_from_distance(distance, self.tolerance)
        return name, confidence

    # ── Info ───────────────────────────────────────────────────────────────────

    @property
    def known_people(self) -> List[str]:
        """Sorted list of unique known person names."""
        return sorted(set(self._known_names)) if self._loaded else []

    @property
    def is_ready(self) -> bool:
        return self._loaded and len(self._known_encodings) > 0