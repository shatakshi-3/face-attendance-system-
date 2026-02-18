"""
utils/face_utils.py
Low-level face encoding helpers.

Responsibilities:
  • Generate 128-dimensional face encodings from images
  • Compare encodings (Euclidean distance)
  • Load / save encodings cache (pickle)
  • Validate face images before encoding
"""

import pickle
import logging
from pathlib import Path
from typing import List, Tuple, Optional, Dict

import cv2
import numpy as np
import face_recognition

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
import config

logger = logging.getLogger(__name__)


# ── Encoding I/O ──────────────────────────────────────────────────────────────

def save_encodings(encodings: Dict, path: Path = None) -> None:
    """
    Persist the encodings dictionary to disk as a pickle file.

    Dict structure:
        {
            "encodings": [np.ndarray, ...],   # list of 128-d vectors
            "names":     ["Alice", "Alice", "Bob", ...],
        }
    """
    if path is None:
        path = config.ENCODINGS_FILE
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "wb") as f:
        pickle.dump(encodings, f, protocol=pickle.HIGHEST_PROTOCOL)
    logger.info(f"Saved {len(encodings.get('names', []))} encodings → {path}")


def load_encodings(path: Path = None) -> Dict:
    """
    Load encodings dictionary from disk.
    Returns empty dict {"encodings": [], "names": []} if file not found.
    """
    if path is None:
        path = config.ENCODINGS_FILE
    path = Path(path)

    if not path.exists():
        logger.warning(f"Encodings file not found: {path}")
        return {"encodings": [], "names": []}

    with open(path, "rb") as f:
        data = pickle.load(f)

    n = len(data.get("names", []))
    logger.info(f"Loaded {n} encodings from {path}")
    return data


def encodings_loaded(data: Dict) -> bool:
    """Return True if the encodings dict contains at least one entry."""
    return bool(data.get("encodings")) and bool(data.get("names"))


# ── Single-image encoding ─────────────────────────────────────────────────────

def encode_face_image(
    image_path: Path,
    model: str = config.DETECTION_MODEL,
    upsample: int = config.UPSAMPLE_TIMES,
) -> Optional[np.ndarray]:
    """
    Load an image file and return a single 128-d face encoding.

    Returns None if:
      • File cannot be read
      • Image is too small
      • No face detected
      • Multiple faces detected (ambiguous — skip during training)
    """
    image_path = Path(image_path)
    if not image_path.exists():
        logger.error(f"Image not found: {image_path}")
        return None

    # Load with OpenCV, convert to RGB
    bgr = cv2.imread(str(image_path))
    if bgr is None:
        logger.warning(f"Cannot read image: {image_path}")
        return None

    h, w = bgr.shape[:2]
    if h < config.MIN_IMAGE_SIZE or w < config.MIN_IMAGE_SIZE:
        logger.warning(f"Image too small ({w}×{h}): {image_path.name}")
        return None

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    # Detect face locations
    locations = face_recognition.face_locations(rgb, number_of_times_to_upsample=upsample, model=model)

    if len(locations) == 0:
        logger.warning(f"No face detected: {image_path.name}")
        return None
    if len(locations) > 1:
        logger.warning(f"Multiple faces in training image — skipping: {image_path.name}")
        return None

    # Generate 128-d encoding
    encodings = face_recognition.face_encodings(rgb, known_face_locations=locations)
    if not encodings:
        logger.warning(f"Encoding failed: {image_path.name}")
        return None

    return encodings[0]  # np.ndarray shape (128,)


def encode_face_frame(
    rgb_frame:      np.ndarray,
    face_locations: list,
) -> List[np.ndarray]:
    """
    Generate encodings for all detected faces in a single live frame.

    Args:
        rgb_frame:      RGB numpy array (already converted from BGR).
        face_locations: List of (top, right, bottom, left) tuples.

    Returns:
        List of 128-d encodings, one per location.
    """
    return face_recognition.face_encodings(rgb_frame, known_face_locations=face_locations)


# ── Face comparison ───────────────────────────────────────────────────────────

def compare_faces(
    known_encodings: List[np.ndarray],
    unknown_encoding: np.ndarray,
    tolerance: float = None,
) -> Tuple[List[bool], List[float]]:
    """
    Compare one unknown encoding against all known encodings.

    Returns:
        matches:   Boolean list — True where distance ≤ tolerance.
        distances: Float list   — Euclidean distance per known encoding.
    """
    if tolerance is None:
        tolerance = config.FACE_MATCH_TOLERANCE

    if len(known_encodings) == 0:
        return [], []

    matches   = face_recognition.compare_faces(known_encodings, unknown_encoding, tolerance=tolerance)
    distances = face_recognition.face_distance(known_encodings, unknown_encoding)
    return matches, list(distances)


def best_match(
    known_encodings: List[np.ndarray],
    known_names:     List[str],
    unknown_encoding: np.ndarray,
    tolerance: float = None,
) -> Tuple[str, float]:
    """
    Find the best matching name for an unknown face encoding.

    Strategy:
      1. Compute distances to all known encodings.
      2. Pick the minimum distance.
      3. If minimum ≤ tolerance → return that name.
      4. Otherwise → return "Unknown".

    Returns:
        (name, distance)  — distance is 0.0 for perfect match.
    """
    if tolerance is None:
        tolerance = config.FACE_MATCH_TOLERANCE

    if not known_encodings:
        return "Unknown", 1.0

    matches, distances = compare_faces(known_encodings, unknown_encoding, tolerance)

    if not any(matches):
        return "Unknown", float(min(distances)) if distances else 1.0

    # Among all matches, pick the one with the smallest distance
    best_idx      = int(np.argmin(distances))
    best_name     = known_names[best_idx]
    best_distance = float(distances[best_idx])

    return best_name, best_distance


# ── Batch helpers ─────────────────────────────────────────────────────────────

def build_encodings_from_dataset(dataset_dir: Path = None) -> Dict:
    """
    Walk the dataset directory and encode all face images.

    Expected structure:
        dataset/
            Alice/
                img1.jpg
                img2.jpg
            Bob/
                img1.jpg

    Returns:
        {"encodings": [...], "names": [...]}
    """
    from tqdm import tqdm

    if dataset_dir is None:
        dataset_dir = config.DATASET_DIR
    dataset_dir = Path(dataset_dir)

    all_encodings = []
    all_names     = []
    skipped       = 0

    person_dirs = sorted([d for d in dataset_dir.iterdir() if d.is_dir()])
    if not person_dirs:
        logger.warning(f"No person directories found in {dataset_dir}")
        return {"encodings": [], "names": []}

    for person_dir in tqdm(person_dirs, desc="People"):
        name   = person_dir.name
        images = list(person_dir.glob("*.[jJpPbB][pPnNmM][gGpPpP]*"))  # jpg, png, bmp
        logger.info(f"  {name}: {len(images)} images")

        person_enc_count = 0
        for img_path in tqdm(images, desc=f"  {name}", leave=False):
            enc = encode_face_image(img_path)
            if enc is not None:
                all_encodings.append(enc)
                all_names.append(name)
                person_enc_count += 1
            else:
                skipped += 1

        logger.info(f"    → {person_enc_count} encodings generated")

    logger.info(
        f"Dataset encoding complete: {len(all_encodings)} encodings, "
        f"{skipped} images skipped"
    )
    return {"encodings": all_encodings, "names": all_names}