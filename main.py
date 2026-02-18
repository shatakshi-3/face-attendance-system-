"""
main.py — Entry point for the Face Recognition Attendance System
═══════════════════════════════════════════════════════════════════

Pipeline (per frame):
  Camera → FaceDetector → FaceRecognizer → AttendanceManager → Display

Controls (in OpenCV window):
  Q / ESC  — Quit
  R        — Reload encodings (hot-reload after adding new people)
  S        — Show today's attendance summary in terminal
  F        — Toggle FPS display
  H        — Toggle this help overlay
"""

import logging
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).parent))

import config
from core.detector import FaceDetector
from core.recognizer import FaceRecognizer
from core.encoder import Encoder
from core.attendance_manager import AttendanceManager
from utils.image_utils import (
    FPSCounter,
    draw_face_box,
    draw_confidence_bar,
    draw_fps,
    draw_status_bar,
    draw_multi_face_count,
)

# ── Logging ────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=getattr(logging, config.LOG_LEVEL, logging.INFO),
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(config.LOG_FILE),
    ],
)
logger = logging.getLogger("main")

# ── Help overlay text ──────────────────────────────────────────────────────────
HELP_LINES = [
    "Controls:",
    "  Q / ESC  — Quit",
    "  R        — Reload encodings",
    "  S        — Today's summary",
    "  F        — Toggle FPS",
    "  H        — Toggle help",
]


def draw_help_overlay(frame) -> None:
    """Draw semi-transparent help overlay in top-right corner."""
    h, w = frame.shape[:2]
    panel_w, panel_h = 260, len(HELP_LINES) * 22 + 20
    x0, y0 = w - panel_w - 10, 40

    overlay = frame.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + panel_w, y0 + panel_h), (30, 30, 30), cv2.FILLED)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    for i, line in enumerate(HELP_LINES):
        y = y0 + 18 + i * 22
        colour = (180, 220, 255) if i == 0 else (220, 220, 220)
        cv2.putText(frame, line, (x0 + 8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, 1, cv2.LINE_AA)


def draw_attendance_flash(frame, name: str, alpha_fn) -> None:
    """Brief green flash banner when attendance is marked."""
    text   = f"✔  Marked: {name}"
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, 0.9, 2)
    cx = (frame.shape[1] - tw) // 2
    cy = frame.shape[0] // 2

    overlay = frame.copy()
    cv2.rectangle(overlay, (cx - 10, cy - 40), (cx + tw + 10, cy + 10), (0, 180, 0), cv2.FILLED)
    cv2.addWeighted(overlay, alpha_fn(), frame, 1 - alpha_fn(), 0, frame)
    cv2.putText(frame, text, (cx, cy - 5), cv2.FONT_HERSHEY_DUPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)


def print_summary(manager: AttendanceManager) -> None:
    """Print today's attendance to terminal."""
    records = manager.today_summary()
    print(f"\n{'─'*50}")
    print(f"  Today's Attendance — {datetime.now().strftime('%Y-%m-%d')}")
    print(f"  Total: {len(records)}")
    print(f"{'─'*50}")
    for r in records:
        name = r.get("name") or r.get("Name", "?")
        tin  = r.get("time_in") or r.get("Time In", "?")
        conf = r.get("confidence") or r.get("Confidence %", 0)
        print(f"  {name:<25} {tin}  ({float(conf):.1f}%)")
    print(f"{'─'*50}\n")


# ── Main loop ──────────────────────────────────────────────────────────────────

def run():
    logger.info("Starting Face Recognition Attendance System")
    logger.info(f"Detection model  : {config.DETECTION_MODEL}")
    logger.info(f"Tolerance        : {config.FACE_MATCH_TOLERANCE}")
    logger.info(f"Process every Nth: {config.PROCESS_EVERY_N}")
    logger.info(f"Scale            : {config.PROCESS_SCALE}")
    logger.info(f"Storage backend  : {config.STORAGE_BACKEND}")

    # ── Initialise components ──────────────────────────────────────────────────
    encoder    = Encoder()
    recognizer = FaceRecognizer(encoder=encoder)
    detector   = FaceDetector()
    manager    = AttendanceManager()

    # Print summary callback
    def on_mark(name, confidence, ts):
        print(f"\n  ✔  Marked: {name}  ({confidence:.1f}%)  at {ts}")

    manager.add_callback(on_mark)
    recognizer.load()

    # ── Open camera ────────────────────────────────────────────────────────────
    try:
        cap = FaceDetector.open_camera()
    except RuntimeError as e:
        logger.error(str(e))
        sys.exit(1)

    fps_counter = FPSCounter()

    # UI state
    show_fps      = config.SHOW_FPS
    show_help     = False
    flash_queue   = []       # [(name, start_time), ...]
    FLASH_DURATION = 2.0     # seconds

    print("\n  System running — press H in the window for controls\n")
    logger.info("Entering main loop")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                logger.warning("Empty frame received — camera issue?")
                time.sleep(0.05)
                continue

            fps_counter.tick()

            # ── Detect ────────────────────────────────────────────────────────
            detections = detector.detect(frame)

            # ── Recognise ─────────────────────────────────────────────────────
            detections = recognizer.recognize(detections)

            # ── Attendance ────────────────────────────────────────────────────
            newly_marked = manager.process(detections)
            now = time.time()
            for name in newly_marked:
                flash_queue.append((name, now))

            # ── Draw ──────────────────────────────────────────────────────────
            for det in detections:
                known = det.name != "Unknown"
                draw_face_box(frame, det.location, det.name, det.confidence, known)
                if config.SHOW_CONFIDENCE and det.confidence is not None:
                    draw_confidence_bar(frame, det.location, det.confidence, known)

            draw_multi_face_count(frame, len(detections))

            if show_fps:
                draw_fps(frame, fps_counter.fps)

            if show_help:
                draw_help_overlay(frame)

            # Active flashes
            flash_queue = [(n, t) for n, t in flash_queue if now - t < FLASH_DURATION]
            if flash_queue:
                name, start = flash_queue[-1]
                alpha = 1.0 - (now - start) / FLASH_DURATION
                draw_attendance_flash(frame, name, lambda a=alpha: a)

            # Status bar
            count  = manager.today_count
            people = len(recognizer.known_people)
            draw_status_bar(
                frame,
                f"Registered: {people}  |  Marked today: {count}  |  H for help",
            )

            cv2.imshow("Face Attendance System", frame)

            # ── Key handling ──────────────────────────────────────────────────
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), 27):               # Q or ESC
                logger.info("Quit requested")
                break
            elif key == ord("r"):                    # R — reload
                recognizer.reload()
                print("  Encodings reloaded")
            elif key == ord("s"):                    # S — summary
                print_summary(manager)
            elif key == ord("f"):                    # F — FPS toggle
                show_fps = not show_fps
            elif key == ord("h"):                    # H — help toggle
                show_help = not show_help

    except KeyboardInterrupt:
        logger.info("Interrupted by user")

    finally:
        cap.release()
        cv2.destroyAllWindows()
        logger.info("System stopped")
        print_summary(manager)
        print("  Goodbye.\n")


if __name__ == "__main__":
    run()