"""
Configuration file for Eye Tracking Heatmap project
"""

import os

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'outputs')
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Camera
CAMERA_INDEX = 0
TARGET_FPS = 30
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
CAMERA_BUFF_SIZE = 64  # Buffer size for threaded camera

# Calibration
CALIBRATION_POINTS = {
    '5': [
        (0.1, 0.1),  # Top-left
        (0.9, 0.1),  # Top-right
        (0.5, 0.5),  # Center
        (0.1, 0.9),  # Bottom-left
        (0.9, 0.9),  # Bottom-right
    ],
    '9': [
        (0.1, 0.1), (0.5, 0.1), (0.9, 0.1),
        (0.1, 0.5), (0.5, 0.5), (0.9, 0.5),
        (0.1, 0.9), (0.5, 0.9), (0.9, 0.9),
    ]
}

CALIBRATION_DURATION = 2.0
CALIBRATION_SAMPLES_PER_POINT = 30
CALIBRATION_MIN_SAMPLES = 5
CALIBRATION_ACCEPT_ERROR = 0.15  # Max RMS reprojection error

# Gaze estimation
GAZE_SMOOTHING_ALPHA = 0.18       # EMA smoothing for filtered gaze
GAZE_VELOCITY_ADAPTIVE = False    # Keep stationary gaze stable by default
GAZE_VEL_SMOOTHING_MIN = 0.08
GAZE_VEL_SMOOTHING_MAX = 0.35
GAZE_VEL_SCALE = 4.0              # Velocity multiplier for adaptive alpha
GAZE_X_GAIN = 1.6                 # Raw horizontal eye-ratio gain
GAZE_Y_GAIN = 0.9                 # Raw vertical eye-ratio gain
GAZE_MEDIAN_WINDOW = 7            # Rolling median window for raw gaze
GAZE_OUTLIER_THRESHOLD = 0.22     # Reject single-frame jumps larger than this
GAZE_OUTLIER_RELEASE_FRAMES = 4   # Accept large movement if it persists
GAZE_DEADBAND = 0.012             # Freeze tiny residual jitter around stable gaze
GAZE_MIN_CONFIDENCE = 0.15        # Below this, hold previous gaze point

# Kalman filter for gaze stabilization
KALMAN_ENABLED = False
KALMAN_PROCESS_NOISE = 1e-3
KALMAN_MEASUREMENT_NOISE = 1e-2
KALMAN_VELOCITY_NOISE = 1e-1

# Blink / eye state
BLINK_EAR_THRESHOLD = 0.22
BLINK_CONSEC_FRAMES = 3           # Consecutive closed frames to register blink
EYE_AR_LOW = 0.2                  # Below this = definitely closed
EYE_AR_HIGH = 0.35                # Above this = definitely open

# Iris refinement
IRIS_REFINE_METHOD = 'moments'    # 'contour' or 'moments' for sub-pixel accuracy
IRIS_SMOOTHING_ALPHA = 0.4        # EMA for iris position smoothing

# Confidence
MIN_EYE_ASPECT_RATIO = 0.2
GAZE_CONFIDENCE_THRESHOLD = 0.5
CONSISTENCY_THRESHOLD = 0.6       # Binocular consistency min threshold

# Heatmap
HEATMAP_SIGMA = 30
HEATMAP_ALPHA = 0.5
HEATMAP_COLORMAP = 'jet'
HEATMAP_DPI = 100
HEATMAP_DOWNSAMPLE_FACTOR = 4
HEATMAP_DECAY_FACTOR = 0.95       # Decay old gaze points in real-time heatmap
HEATMAP_POINT_INTENSITY = 1.0

# Gaze indicator overlay
GAZE_INDICATOR_RADIUS = 20
GAZE_INDICATOR_COLOR = (0, 0, 255)        # Red in BGR
GAZE_INDICATOR_THICKNESS = 3
GAZE_INDICATOR_CROSSHAIR_LEN = 15        # Cross-hair half-length
GAZE_INDICATOR_SMOOTH_RADIUS = 3         # Gaussian blur on indicator
GAZE_INDICATOR_HISTORY_DOTS = 30         # Trail of recent gaze dots
GAZE_INDICATOR_HISTORY_ALPHA = 0.1       # Trail fading factor

# Display
DISPLAY_MAX_W = 1200
DISPLAY_MAX_H = 800

GazeEstimatorType = 'geometric'
