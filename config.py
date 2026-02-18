"""
config.py — Central configuration for Face Attendance System
All tunable parameters live here. Import this wherever needed.
"""

from pathlib import Path
import os
from dotenv import load_dotenv

load_dotenv()  # Support optional .env overrides

# ── Base paths ─────────────────────────────────────────────────────────────────
BASE_DIR       = Path(__file__).parent
DATASET_DIR    = BASE_DIR / "dataset"
ENCODINGS_DIR  = BASE_DIR / "encodings"
ATTENDANCE_DIR = BASE_DIR / "attendance"
MODELS_DIR     = BASE_DIR / "models"
LOGS_DIR       = BASE_DIR / "logs"

# ── Model file paths ───────────────────────────────────────────────────────────
SHAPE_PREDICTOR_PATH = MODELS_DIR / "shape_predictor_68_face_landmarks.dat"
FACE_REC_MODEL_PATH  = MODELS_DIR / "dlib_face_recognition_resnet_model_v1.dat"
ENCODINGS_FILE       = ENCODINGS_DIR / "encodings.pkl"

# ── Face recognition thresholds ───────────────────────────────────────────────
# Lower  = stricter matching (fewer false positives, more false negatives)
# Higher = looser  matching (more false positives, fewer false negatives)
FACE_MATCH_TOLERANCE   = float(os.getenv("FACE_MATCH_TOLERANCE", 0.5))

# Minimum confidence % to display name label (0–100)
MIN_CONFIDENCE_DISPLAY = float(os.getenv("MIN_CONFIDENCE_DISPLAY", 45.0))

# dlib upsampling — 0=fast, 1=more accurate (detects smaller faces)
UPSAMPLE_TIMES = int(os.getenv("UPSAMPLE_TIMES", 1))

# Face detection model: "hog" (CPU, fast) | "cnn" (GPU, accurate)
DETECTION_MODEL = os.getenv("DETECTION_MODEL", "hog")

# ── Camera / video settings ───────────────────────────────────────────────────
CAMERA_INDEX    = int(os.getenv("CAMERA_INDEX", 0))    # 0 = default webcam
FRAME_WIDTH     = int(os.getenv("FRAME_WIDTH",  640))
FRAME_HEIGHT    = int(os.getenv("FRAME_HEIGHT", 480))

# Resize frame before detection (speeds up processing; 0.5 = half size)
PROCESS_SCALE   = float(os.getenv("PROCESS_SCALE", 0.5))

# Process every Nth frame for face detection (1 = every frame)
PROCESS_EVERY_N = int(os.getenv("PROCESS_EVERY_N", 2))

# ── FPS optimisation ──────────────────────────────────────────────────────────
# Target FPS — system will warn if sustained FPS drops below this
TARGET_FPS = int(os.getenv("TARGET_FPS", 20))

# ── Attendance logic ──────────────────────────────────────────────────────────
# Cooldown in seconds before the same person can be marked again
ATTENDANCE_COOLDOWN_SEC = int(os.getenv("ATTENDANCE_COOLDOWN_SEC", 30))

# Required consecutive frame hits before marking attendance
MIN_CONSECUTIVE_HITS = int(os.getenv("MIN_CONSECUTIVE_HITS", 3))

# Storage backends: "csv" | "sqlite" | "both"
STORAGE_BACKEND = os.getenv("STORAGE_BACKEND", "both")

# SQLite database file
DB_FILE = ATTENDANCE_DIR / "attendance.db"

# CSV filename pattern — strftime format
CSV_FILENAME_PATTERN = "attendance_%Y-%m-%d.csv"

# ── Display / UI settings ─────────────────────────────────────────────────────
SHOW_FPS         = bool(int(os.getenv("SHOW_FPS",         1)))
SHOW_CONFIDENCE  = bool(int(os.getenv("SHOW_CONFIDENCE",  1)))
SHOW_LANDMARKS   = bool(int(os.getenv("SHOW_LANDMARKS",   0)))

# Bounding box colours (BGR)
COLOUR_KNOWN     = (0, 255,   0)   # Green  — recognised face
COLOUR_UNKNOWN   = (0,   0, 255)   # Red    — unrecognised face
COLOUR_TEXT_BG   = (0,   0,   0)   # Black  — label background
COLOUR_FPS       = (255, 255,  0)  # Yellow — FPS overlay

FONT_SCALE       = 0.55
FONT_THICKNESS   = 1

# ── Logging ───────────────────────────────────────────────────────────────────
LOG_FILE         = LOGS_DIR / "system.log"
LOG_LEVEL        = os.getenv("LOG_LEVEL", "INFO")   # DEBUG | INFO | WARNING | ERROR

# ── Flask web dashboard ───────────────────────────────────────────────────────
FLASK_HOST       = os.getenv("FLASK_HOST", "0.0.0.0")
FLASK_PORT       = int(os.getenv("FLASK_PORT", 5000))
FLASK_DEBUG      = bool(int(os.getenv("FLASK_DEBUG", 0)))

# ── Dataset / registration ────────────────────────────────────────────────────
# Images captured per person during interactive registration
REGISTER_CAPTURE_COUNT = int(os.getenv("REGISTER_CAPTURE_COUNT", 20))

# Minimum image size (px) — smaller images skipped during training
MIN_IMAGE_SIZE = int(os.getenv("MIN_IMAGE_SIZE", 50))