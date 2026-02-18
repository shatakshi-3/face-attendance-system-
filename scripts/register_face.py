"""
scripts/register_face.py
Interactive CLI to capture face images from webcam and register a new person.

Usage:
    python scripts/register_face.py --name "John Doe"
    python scripts/register_face.py --name "Jane" --count 30
    python scripts/register_face.py --name "Bob" --image-dir /path/to/photos
"""

import argparse
import logging
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).parent.parent))
import config
from core.detector import FaceDetector
from core.encoder import Encoder
from utils.db_utils import register_person_db
from utils.image_utils import FPSCounter, draw_face_box, draw_fps, draw_status_bar

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def capture_from_webcam(name: str, count: int = None) -> Path:
    """
    Open webcam, detect face, save `count` snapshots to dataset/{name}/.

    Args:
        name:  Person's name (used as directory name).
        count: Number of images to capture.

    Returns:
        Path to the person's dataset directory.
    """
    if count is None:
        count = config.REGISTER_CAPTURE_COUNT

    # Sanitise name for filesystem
    safe_name  = name.strip().replace(" ", "_")
    person_dir = config.DATASET_DIR / safe_name
    person_dir.mkdir(parents=True, exist_ok=True)

    detector  = FaceDetector()
    fps_counter = FPSCounter()

    cap = detector.open_camera()
    print(f"\n  Registering: {name}")
    print(f"  Target images: {count}")
    print(f"  Saving to: {person_dir}")
    print(f"\n  ► Press SPACE to capture | Q to quit\n")

    captured   = 0
    auto_mode  = False    # Hold SPACE for auto-capture
    last_auto  = 0.0

    while captured < count:
        ret, frame = cap.read()
        if not ret:
            logger.error("Failed to read from camera")
            break

        fps_counter.tick()
        display = frame.copy()
        detections = detector.detect(frame)

        # Draw face boxes
        face_found = False
        for det in detections:
            draw_face_box(display, det.location, "Ready", known=True)
            face_found = True

        # Status messages
        if not face_found:
            draw_status_bar(display, "No face detected — position your face in frame", (0, 0, 255))
        else:
            remaining = count - captured
            draw_status_bar(
                display,
                f"SPACE=Capture | A=Auto | Q=Quit    Captured: {captured}/{count}  Remaining: {remaining}",
                (0, 255, 0),
            )

        draw_fps(display, fps_counter.fps)

        # Capture count overlay
        cv2.putText(
            display,
            f"{captured}/{count}",
            (display.shape[1] - 100, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2,
        )

        cv2.imshow(f"Register: {name}", display)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            print("\n  Registration cancelled by user.")
            break
        elif key == ord("a"):
            auto_mode = not auto_mode
            print(f"  Auto-capture: {'ON' if auto_mode else 'OFF'}")
        elif key == ord(" ") or (auto_mode and face_found and time.time() - last_auto > 0.3):
            if face_found:
                img_path = person_dir / f"{safe_name}_{captured:04d}.jpg"
                cv2.imwrite(str(img_path), frame)
                captured += 1
                last_auto = time.time()
                print(f"  Saved: {img_path.name}  [{captured}/{count}]")

    cap.release()
    cv2.destroyAllWindows()
    return person_dir


def register_from_images(name: str, image_dir: Path) -> int:
    """
    Register a person from an existing directory of images.
    No webcam needed.
    """
    image_dir = Path(image_dir)
    if not image_dir.exists():
        raise FileNotFoundError(f"Directory not found: {image_dir}")

    safe_name  = name.strip().replace(" ", "_")
    dest_dir   = config.DATASET_DIR / safe_name
    dest_dir.mkdir(parents=True, exist_ok=True)

    # Copy images
    import shutil
    images = list(image_dir.glob("*.[jJpP][pPnN][gGgG]*"))
    for i, img in enumerate(images):
        dest = dest_dir / f"{safe_name}_{i:04d}{img.suffix}"
        shutil.copy2(img, dest)

    print(f"  Copied {len(images)} images → {dest_dir}")
    return len(images)


def main():
    parser = argparse.ArgumentParser(
        description="Register a new face in the attendance system"
    )
    parser.add_argument(
        "--name", required=True,
        help='Full name of the person, e.g. "John Doe"',
    )
    parser.add_argument(
        "--count", type=int, default=config.REGISTER_CAPTURE_COUNT,
        help=f"Number of images to capture (default: {config.REGISTER_CAPTURE_COUNT})",
    )
    parser.add_argument(
        "--image-dir", type=Path, default=None,
        help="Use existing images from this directory instead of webcam",
    )
    parser.add_argument(
        "--train", action="store_true", default=True,
        help="Retrain encodings immediately after registration (default: True)",
    )
    parser.add_argument(
        "--no-train", action="store_false", dest="train",
        help="Skip retraining after registration",
    )
    args = parser.parse_args()

    name = args.name.strip()
    if not name:
        print("Error: --name cannot be empty")
        sys.exit(1)

    print(f"\n{'═'*50}")
    print(f"  Face Registration — {name}")
    print(f"{'═'*50}")

    # Capture or import images
    if args.image_dir:
        person_dir = config.DATASET_DIR / name.replace(" ", "_")
        person_dir.mkdir(parents=True, exist_ok=True)
        n = register_from_images(name, args.image_dir)
    else:
        person_dir = capture_from_webcam(name, args.count)
        n = len(list(person_dir.glob("*.jpg")))

    print(f"\n  ✔ {n} images saved for '{name}'")

    # Register in DB
    register_person_db(name, n)
    print(f"  ✔ Person registered in database")

    # Retrain encodings
    if args.train and n > 0:
        print(f"\n  Training encodings…")
        enc = Encoder()
        data = enc.build(save=True)
        total = len(data.get("names", []))
        print(f"  ✔ Encodings updated ({total} total)")

    print(f"\n  Registration complete!\n")


if __name__ == "__main__":
    main()