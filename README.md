# Eye Tracking Heatmap

A real-time webcam-based gaze tracking heatmap generation tool built with Python.

## Overview

This project uses a standard webcam to capture the user's facial and eye features in real time, estimate gaze position, and map gaze points to a loaded image. After viewing is complete, it generates a gaze heatmap for further analysis.

**Positioning**: Research prototype / teaching demo tool

## Features

- Real-time webcam video capture
- MediaPipe face/eye landmark detection
- Geometric algorithm-based gaze estimation
- Optional 5-point/9-point calibration system
- Real-time gaze visualization
- Start/Stop recording control
- CSV/JSON data export
- Gaussian-smoothed heatmap generation
- Heatmap overlay and scatter plot output

## Project Structure

```
├── main.py                     # Main entry point (PyQt5 GUI)
├── config.py                   # Configuration file
├── requirements.txt            # Dependencies
├── README.md                   # Documentation
├── eye_tracking/
│   ├── __init__.py
│   ├── camera.py               # Webcam capture
│   ├── detector.py             # MediaPipe detection
│   ├── gaze_estimator.py       # Gaze estimation (replaceable)
│   ├── calibration.py          # Calibration system
│   ├── data_logger.py          # Data logging
│   └── heatmap_generator.py    # Heatmap generation
└── outputs/                    # Output directory
```

## Requirements

- Python 3.8+
- OpenCV
- MediaPipe
- NumPy, Pandas, SciPy
- PyQt5
- Pillow

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### 1. Run the Program

```bash
python main.py
```

### 2. Basic Workflow

1. **Load Image**: Click the "Load Image" button to select the target image
2. **Calibration**: Select calibration type (5-point/9-point), click "Start Calibration", and gaze at each point as instructed
3. **Recording**: Click "Start Recording" to begin tracking, click "Stop Recording" to stop
4. **Generate Heatmap**: Click "Generate Heatmap" to generate and save results

### 3. Output Files

The program generates the following files in the `outputs/` directory:

| File | Description |
|------|-------------|
| `gaze_data_*.csv` | Raw gaze data |
| `gaze_data_*.json` | Metadata + gaze data |
| `heatmap_*.png` | Pure heatmap |
| `overlay_*.png` | Heatmap overlay |
| `scatter_*.png` | Scatter plot |
| `original_*.png` | Original image |

## Module Description

### Camera (`camera.py`)
- Webcam video capture
- Supports multiple camera selection

### Detector (`detector.py`)
- MediaPipe Face Mesh integration
- Face/eye landmark detection
- Eye Aspect Ratio (EAR) calculation

### Gaze Estimator (`gaze_estimator.py`)
- Iris position-based gaze estimation
- Preserves abstract interface for ML model replacement

### Calibration (`calibration.py`)
- 5-point/9-point calibration
- Gaze sample collection
- Homography transformation matrix calculation

### Data Logger (`data_logger.py`)
- Gaze data recording
- CSV/JSON format export

### Heatmap Generator (`heatmap_generator.py`)
- Gaussian-smoothed heatmap
- Image overlay
- Scatter plot generation

## Limitations

1. **Limited Precision**: Standard webcam resolution and field of view limit gaze estimation accuracy to approximately ±50-100 pixels
2. **Light Sensitive**: Requires uniform lighting, avoid backlighting
3. **Head Stability**: Head movement affects detection stability
4. **Single User**: Current version only supports single-person tracking
5. **Not Suitable For**: High-precision research or clinical applications

## Extension Interface

The project provides an interface for replacing with higher precision gaze estimation methods:

```python
# Replace estimator in gaze_estimator.py
class MyGazeEstimator(GazeEstimatorBase):
    def estimate(self, eye_landmarks):
        # Implement custom estimation method
        pass

# Use in main.py
self.gaze_estimator = GazeEstimator(estimator_type='custom')
```

## FAQ

**Q: What if calibration fails?**
A: Ensure good lighting conditions and keep your head stable during calibration.

**Q: Face not detected?**
A: Check if lighting is sufficient and ensure your face is centered in the camera frame.

**Q: Heatmap is inaccurate?**
A: Try recalibrating or recording in a more stable environment.

## License

MIT License

## Contributing

Issues and Pull Requests are welcome!
