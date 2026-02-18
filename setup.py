"""
setup.py — Auto-installer & project bootstrapper
Face Recognition Attendance System

Run once:  python setup.py
"""

import subprocess
import sys
import os
import urllib.request
import zipfile
from pathlib import Path


# ── ANSI colours ──────────────────────────────────────────────────────────────
GREEN  = "\033[92m"
YELLOW = "\033[93m"
RED    = "\033[91m"
CYAN   = "\033[96m"
RESET  = "\033[0m"
BOLD   = "\033[1m"

def ok(msg):   print(f"{GREEN}  ✔  {msg}{RESET}")
def info(msg): print(f"{CYAN}  ➤  {msg}{RESET}")
def warn(msg): print(f"{YELLOW}  ⚠  {msg}{RESET}")
def err(msg):  print(f"{RED}  ✖  {msg}{RESET}")


# ── Folder structure ──────────────────────────────────────────────────────────
DIRS = [
    "dataset",
    "encodings",
    "attendance",
    "models",
    "logs",
    "utils",
    "core",
    "ui",
    "scripts",
]

# dlib pre-trained model download URLs
MODELS = {
    "shape_predictor_68_face_landmarks.dat": (
        "http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2"
    ),
    "dlib_face_recognition_resnet_model_v1.dat": (
        "http://dlib.net/files/dlib_face_recognition_resnet_model_v1.dat.bz2"
    ),
}


def create_directory_structure():
    """Create all required project directories."""
    print(f"\n{BOLD}── Creating directory structure ──{RESET}")
    base = Path(__file__).parent

    for d in DIRS:
        path = base / d
        path.mkdir(parents=True, exist_ok=True)
        # Create __init__.py for Python packages
        if d in ("utils", "core", "ui", "scripts"):
            init = path / "__init__.py"
            if not init.exists():
                init.write_text('"""Package init."""\n')
        ok(f"/{d}")

    # .gitkeep placeholders so empty dirs are tracked
    for d in ("dataset", "encodings", "attendance", "models", "logs"):
        keep = base / d / ".gitkeep"
        if not keep.exists():
            keep.touch()


def install_dependencies():
    """Install Python packages from requirements.txt."""
    print(f"\n{BOLD}── Installing Python dependencies ──{RESET}")
    req_file = Path(__file__).parent / "requirements.txt"

    if not req_file.exists():
        err("requirements.txt not found!")
        sys.exit(1)

    info("Running pip install — this may take a few minutes (dlib compiles C++)…")
    result = subprocess.run(
        [sys.executable, "-m", "pip", "install", "-r", str(req_file)],
        capture_output=False,
    )

    if result.returncode == 0:
        ok("All packages installed successfully")
    else:
        err("Some packages failed to install — check output above")
        warn("For dlib issues on Windows: pip install cmake then retry")
        warn("Or use a pre-built wheel: https://github.com/z-mahmud22/Dlib_Windows")


def download_models():
    """Download dlib .dat model files if not present."""
    print(f"\n{BOLD}── Checking dlib model files ──{RESET}")
    models_dir = Path(__file__).parent / "models"

    for filename, url in MODELS.items():
        dest = models_dir / filename
        if dest.exists():
            ok(f"{filename} already present")
            continue

        info(f"Downloading {filename}…")
        bz2_path = models_dir / (filename + ".bz2")

        try:
            urllib.request.urlretrieve(url, bz2_path)
            info("Decompressing…")
            import bz2
            with bz2.open(bz2_path, "rb") as f_in:
                data = f_in.read()
            dest.write_bytes(data)
            bz2_path.unlink()
            ok(f"{filename} ready")
        except Exception as e:
            err(f"Failed to download {filename}: {e}")
            warn("Download manually from http://dlib.net/files/ and place in /models/")


def verify_imports():
    """Quick import check after install."""
    print(f"\n{BOLD}── Verifying imports ──{RESET}")
    checks = [
        ("cv2",             "OpenCV"),
        ("dlib",            "dlib"),
        ("face_recognition","face_recognition"),
        ("numpy",           "NumPy"),
        ("pandas",          "Pandas"),
        ("flask",           "Flask"),
        ("PIL",             "Pillow"),
    ]
    all_ok = True
    for module, label in checks:
        try:
            __import__(module)
            ok(label)
        except ImportError:
            err(f"{label} — import failed")
            all_ok = False
    return all_ok


def main():
    print(f"""
{BOLD}{CYAN}
╔══════════════════════════════════════════════════════╗
║   Face Recognition Attendance System — Setup         ║
║   Python + OpenCV + dlib                             ║
╚══════════════════════════════════════════════════════╝
{RESET}""")

    create_directory_structure()
    install_dependencies()
    download_models()
    success = verify_imports()

    if success:
        print(f"""
{GREEN}{BOLD}
✔  Setup complete!

Next steps:
  1. Add face images:  python scripts/register_face.py --name "John Doe"
  2. Train encodings:  python scripts/train_encodings.py
  3. Start system:     python main.py
{RESET}""")
    else:
        warn("Setup finished with errors — resolve imports before running")


if __name__ == "__main__":
    main()