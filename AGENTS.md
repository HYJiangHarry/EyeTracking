# EyeTracking — Project Context

> This file is auto-generated context for AI agents. Do not delete.

## Project Overview

**Name**: EyeTracking — Real-time webcam-based gaze tracking with heatmap generation

**Purpose**: Research prototype / teaching demo tool. Uses a standard webcam to capture facial/eye features, estimate gaze position, map it to a loaded image, and generate heatmaps.

**Tech Stack**: Python 3.8+, PyQt5, OpenCV, MediaPipe, NumPy, Pandas, SciPy, Pillow, Matplotlib

**Repo**: https://github.com/OVS-Lab/EyeTracking

## Project Structure

```
├── main.py                     # Entry point (PyQt5 GUI)
├── config.py                   # All configurable parameters
├── requirements.txt            # Python dependencies
├── .gitignore                  # Git ignore rules
├── AGENTS.md                   # This file — AI context
├── README.md                   # User-facing documentation
├── eye_tracking/
│   ├── __init__.py
│   ├── camera.py               # Threaded webcam capture
│   ├── detector.py             # MediaPipe face/eye landmark detection
│   ├── gaze_estimator.py       # Geometric gaze estimation + Kalman filter
│   ├── calibration.py          # 5-point / 9-point calibration system
│   ├── data_logger.py          # Gaze data recording (CSV/JSON)
│   └── heatmap_generator.py    # Heatmap / overlay / scatter plot generation
└── outputs/                    # Runtime output directory (gitignored except .gitkeep)
```

## Workflow

1. **Init** → Load all modules, start QTimer loop
2. **Load Image** → User loads an image to track gaze on
3. **Calibrate** (optional but recommended) → 5/9-point calibration to map raw gaze to screen coords
4. **Record** → Start/Stop recording gaze data
5. **Generate Heatmap** → Gaussian-smoothed heatmap + overlay + scatter plot

## Key Design Decisions

- **Gaze estimation**: Geometric method using iris position relative to eye corners. Abstract base class (`GazeEstimatorBase`) allows swapping in ML models.
- **Smoothing**: EMA + velocity-adaptive alpha + Kalman filter
- **Calibration**: Confidence-weighted polynomial fitting (np.polyfit), Space key to confirm each point
- **Camera**: Background thread for non-blocking frame capture
- **Display**: Main image shows gaze point; webcam preview shows eye landmarks

## Known Issues / Limitations

1. **Precision**: ~±50-100px accuracy with standard webcam
2. **Light sensitive**: Needs uniform lighting
3. **Single user only**
4. **Not suitable for clinical/high-precision research**

## Bug Fixes Applied (History)

| Date | Fix | File |
|------|-----|------|
| 2025-05-17 | `btn_show_gaze` → `cb_show_gaze` (AttributeError on stop recording) | main.py |
| 2025-05-17 | Added `self.show_gaze` check in `display_image_with_overlay` | main.py |
| 2025-05-17 | Removed duplicate `close_webcam_window` method | main.py |
| 2025-05-17 | Fixed unused imports, magic numbers → config constants | main.py |
| 2025-05-17 | Fixed `EAR_THRESHOLD` inconsistency (0.2 vs 0.22) | detector.py |
| 2025-05-17 | Fixed `iris_validity` logic (was always penalizing valid detections) | detector.py |
| 2025-05-17 | Removed dead code, consistent config imports | gaze_estimator.py |
| 2025-05-17 | Removed unused `heatmap_resized` variable | heatmap_generator.py |
| 2025-05-17 | Deprecated `cm.get_cmap()` → `plt.colormaps[]` | heatmap_generator.py |
| 2025-05-17 | Hardcoded duration → config import | calibration.py |
| 2025-05-17 | Relaxed calibration quality thresholds | calibration.py |
| 2025-05-17 | Added calibration progress bar updates | main.py |
| 2025-05-17 | Fixed webcam RGB/BGR color inversion (faces appeared blue) | main.py |
| 2025-05-17 | Removed unused `asdict` import | data_logger.py |
| 2025-05-17 | Added `QScrollArea` to right panel for scrollable controls | main.py |
| 2025-05-17 | Replaced timer-based calibration with Space key confirmation | main.py, calibration.py |
| 2025-05-17 | Use `QShortcut` instead of `keyPressEvent` for Space during calibration | main.py |
| 2025-05-17 | Removed confidence threshold during calibration (was blocking all samples) | calibration.py |
| 2025-05-17 | Show webcam preview during calibration so user can verify face detection | main.py |
| 2025-05-17 | Lowered heatmap confidence threshold 0.5 → 0.2 | main.py |
| 2025-05-17 | Added debug info for heatmap filtering (shows recorded vs passed counts) | main.py |
| 2026-05-17 | Added `get_all_points()` method to data_logger | data_logger.py |
| 2026-05-17 | Relaxed binocular consistency penalty (`max(0.0, diff*2.0)` → `max(0.3, diff*0.5)`) to fix zero-confidence issue | gaze_estimator.py |
| 2026-05-17 | Added EAR confidence floor (0.4) when eyes are detected as open | detector.py |
| 2026-05-17 | Added `WindowStaysOnTopHint` to webcam preview window | main.py |
| 2026-05-17 | Added "Show Webcam During Recording" checkbox for user control | main.py |
| 2026-05-17 | Fixed `btn_close_webcam` enable/disable logic (was always disabled) | main.py |
| 2026-05-17 | Fixed `_confirm_calibration_point`: handle COMPLETED/FAILED states correctly (was returning early on last point) | main.py |
| 2026-05-17 | Fixed `cancel_calibration`: clear `gaze_estimator` calibration matrix | main.py |
| 2026-05-17 | Fixed `GazeEstimator.get_calibration_error`: added missing `calibration_type` parameter (caused crash) | gaze_estimator.py |
| 2026-05-17 | Relaxed calibration polynomial degree: degree 1 for ≤5 points, degree 2 for 6-9 points | calibration.py |
| 2026-05-17 | Fixed `_advance_to_next_point`: return `True` when calibration finishes (was returning `False`) | calibration.py |
| 2026-05-17 | Lowered fitting confidence threshold: 0.3 → 0.15 | calibration.py |
| 2026-05-17 | Fixed `get_progress`: return 1.0 when COMPLETED or FAILED | calibration.py |
| 2026-05-17 | Removed auto-popup of webcam window during calibration | main.py |
| 2026-05-17 | Added outlier rejection: `_check_point_quality` called during fitting (spread > 0.25 rejected) | calibration.py |
| 2026-05-17 | Added trimmed mean for calibration points (trim top/bottom 20% by confidence) | calibration.py |
| 2026-05-17 | Added debug logging for rejected calibration points | calibration.py |

## Current Pending Issues (Last Updated: 2026-05-17)

### 1. Calibration accuracy still needs improvement
- Multiple fixes applied but user still reports accuracy issues
- **Fixes applied so far**:
  - Polynomial degree: degree 1 for ≤5 points, degree 2 for 6-9 points
  - Added outlier rejection via `_check_point_quality` (spread > 0.25 rejected)
  - Added trimmed mean (top/bottom 20% by confidence removed)
  - Relaxed spread threshold: 0.12 → 0.25
  - Unified confidence threshold: 0.3 → 0.15
  - Fixed completion flow: 5th Space now auto-completes calibration
  - Fixed cancel: clears `gaze_estimator` calibration matrix
  - Fixed `get_calibration_error` missing `calibration_type` parameter (crash)
  - Removed auto-popup of webcam window during calibration
  - Added debug logging for rejected calibration points
- **Still pending**: User needs to test with latest fixes and report if accuracy is acceptable

### ~~2. Heatmap generation fails with "Not enough gaze points (have 0)"~~ — RESOLVED
- **Root cause**: Binocular consistency check was too strict (`max(0.0, diff*2.0)`), causing confidence to be zeroed even for valid detections
- **Fix**: Relaxed consistency penalty to `max(0.3, diff*0.5)` and added EAR confidence floor (0.4) when eyes are open
- **Result**: Valid detections now produce confidence values in the 0.3–0.8 range, heatmap threshold 0.2 works correctly

### ~~3. Calibration point 5 shows weird sample count (243/5)~~ — RESOLVED
- This was expected behavior — user needs to press Space to confirm each point
- The `/5` is `min_samples` which is satisfied; point didn't advance because Space wasn't pressed
- No fix needed; user education on Space-key confirmation workflow

## What to Upload / Not Upload

**Upload**:
- All `.py` source files
- `config.py`, `requirements.txt`, `README.md`, `AGENTS.md`
- `.gitignore`
- `outputs/` directory (with `.gitkeep` only)

**Do NOT upload**:
- `__pycache__/` (compiled Python)
- `.DS_Store` (macOS metadata)
- `outputs/*.csv`, `outputs/*.json`, `outputs/*.png` (runtime generated)
- `train_step_*.png` (unrelated artifact)
- Any credentials, `.env` files, or API keys
- User's test images (add to .gitignore, do not delete)

## How to Run

```bash
# In conda environment with pytorch
conda activate pytorch
pip install -r requirements.txt
python main.py
```

## Environment

- Python: 3.8.16
- mediapipe: 0.10.5 (last version supporting Python 3.8)
- PyQt5: 5.15.11
- numpy: 1.24.4
- opencv-python: 4.13.0
