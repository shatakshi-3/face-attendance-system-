# Face Recognition Attendance System
**Python · OpenCV · dlib · Multi-Face · Real-Time**

---

## Features
- ✅ Real-time **multi-face** recognition (all faces in frame simultaneously)
- ✅ 128-dimensional dlib face encodings (ResNet model)
- ✅ **20 FPS** optimised pipeline (frame skipping + resolution scaling)
- ✅ Dual storage: **SQLite** + **CSV** per day
- ✅ Cooldown system — no duplicate entries within configurable window
- ✅ Consecutive-hit validation — prevents false positives from single frames
- ✅ Hot-reload encodings without restarting
- ✅ CLI tools for registration, training, and report export

---

## Project Structure

```
face_attendance_system/
├── dataset/             ← Face images (one subdirectory per person)
├── encodings/           ← encodings.pkl (auto-generated)
├── attendance/          ← attendance.db + daily CSV files
├── models/              ← dlib .dat model files
├── logs/                ← system.log
├── utils/
│   ├── image_utils.py   ← FPS counter, frame preprocessing, drawing
│   ├── face_utils.py    ← encoding generation & comparison
│   └── db_utils.py      ← SQLite + CSV storage layer
├── core/
│   ├── encoder.py       ← Batch encoding builder
│   ├── detector.py      ← Multi-face detector (optimised)
│   ├── recognizer.py    ← Face matching engine
│   └── attendance_manager.py  ← Marking logic + callbacks
├── scripts/
│   ├── register_face.py      ← Add new person (webcam or images)
│   ├── train_encodings.py    ← Rebuild encodings.pkl
│   └── export_report.py      ← Excel / CSV attendance reports
├── config.py            ← All tunable parameters
├── main.py              ← Entry point
├── setup.py             ← Auto-installer
└── requirements.txt
```

---

## Quick Start

### 1. Install dependencies
```bash
python setup.py
```

### 2. Register people
```bash
# Capture from webcam (20 photos by default)
python scripts/register_face.py --name "Alice Smith"

# Or import from existing folder
python scripts/register_face.py --name "Bob Jones" --image-dir /path/to/photos
```

### 3. Train encodings
```bash
python scripts/train_encodings.py --show-summary
```

### 4. Run the system
```bash
python main.py
```

---

## Camera Controls

| Key | Action |
|-----|--------|
| `Q` / `ESC` | Quit |
| `R` | Hot-reload encodings |
| `S` | Print today's summary |
| `F` | Toggle FPS display |
| `H` | Toggle help overlay |

---

## Configuration (`config.py`)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `FACE_MATCH_TOLERANCE` | `0.5` | Lower = stricter matching |
| `DETECTION_MODEL` | `"hog"` | `"hog"` (CPU) or `"cnn"` (GPU) |
| `PROCESS_SCALE` | `0.5` | Resize factor before detection |
| `PROCESS_EVERY_N` | `2` | Detect every Nth frame |
| `TARGET_FPS` | `20` | Target frame rate |
| `ATTENDANCE_COOLDOWN_SEC` | `30` | Seconds before re-marking |
| `MIN_CONSECUTIVE_HITS` | `3` | Frames before marking |
| `STORAGE_BACKEND` | `"both"` | `"csv"`, `"sqlite"`, or `"both"` |

Override any setting with an `.env` file.

---

## FPS Optimisation Explained

The pipeline achieves 20 FPS on CPU via three techniques:

1. **Frame skipping** — Face detection runs every 2nd frame (`PROCESS_EVERY_N=2`). The display always renders at full FPS using cached results.
2. **Resolution scaling** — Detection runs on a 50% scaled frame (`PROCESS_SCALE=0.5`). Coordinates are mapped back to full resolution for drawing.
3. **HOG model** — Faster than CNN on CPU; switch to CNN if you have a CUDA GPU.

---

## Export Reports

```bash
# Today's attendance → Excel
python scripts/export_report.py

# Specific date
python scripts/export_report.py --date 2024-01-15

# All records → CSV
python scripts/export_report.py --all --format csv
```

---

## Dataset Structure

```
dataset/
  Alice_Smith/
    Alice_Smith_0000.jpg
    Alice_Smith_0001.jpg
    ...
  Bob_Jones/
    Bob_Jones_0000.jpg
    ...
```

- One subdirectory per person
- Directory name = person's name (spaces replaced with `_`)
- Minimum 10 images recommended; 20–30 for best accuracy
- Images must contain **exactly one face**

---

## Troubleshooting

**dlib install fails on Windows**
```bash
pip install cmake
pip install dlib
# Or download pre-built wheel from:
# https://github.com/z-mahmud22/Dlib_Windows
```

**Low accuracy / false positives**
- Lower `FACE_MATCH_TOLERANCE` (try `0.45`)
- Add more training images per person (30+)
- Ensure training images cover different lighting/angles

**Low FPS**
- Increase `PROCESS_EVERY_N` (try `3` or `4`)
- Switch `DETECTION_MODEL` to `"hog"` (CPU) if using `"cnn"`
- Lower `FRAME_WIDTH` and `FRAME_HEIGHT`