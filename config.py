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
CAMERA_BACKEND = 'auto'  # 'auto', 'avfoundation', or OpenCV default
CAMERA_MIRROR = True     # Mac built-in cameras are easiest to calibrate with mirrored preview/input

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
    ],
    '13': [
        (0.1, 0.1), (0.5, 0.1), (0.9, 0.1),
        (0.1, 0.5), (0.5, 0.5), (0.9, 0.5),
        (0.1, 0.9), (0.5, 0.9), (0.9, 0.9),
        (0.03, 0.5), (0.97, 0.5), (0.5, 0.03), (0.5, 0.97),
    ]
}

CALIBRATION_DURATION = 2.4
CALIBRATION_SETTLE_TIME = 0.7
CALIBRATION_SAMPLES_PER_POINT = 50
CALIBRATION_MIN_SAMPLES = 25
CALIBRATION_ACCEPT_ERROR = 0.15  # Max RMS reprojection error
CALIBRATION_STABILITY_THRESHOLD = 0.04
CALIBRATION_RETAKE_SPREAD = 0.12
CALIBRATION_MAX_RETAKES = 2
CALIBRATION_ACCEPT_AFTER_RETAKE_SPREAD = 0.18
CALIBRATION_UI_WARN_CONFIDENCE = 0.25
CALIBRATION_VALIDATION_WARN_ERROR = 0.15
VALIDATION_POINTS = [
    (0.5, 0.5),
    (0.15, 0.15),
    (0.85, 0.15),
    (0.15, 0.85),
    (0.85, 0.85),
]
VALIDATION_DURATION = 1.6
VALIDATION_MIN_SAMPLES = 15

# Gaze estimation
GAZE_SMOOTHING_ALPHA = 0.16       # EMA smoothing for filtered gaze
GAZE_VELOCITY_ADAPTIVE = True     # Move quickly on saccades, stay stable on fixation
GAZE_VEL_SMOOTHING_MIN = 0.04
GAZE_VEL_SMOOTHING_MAX = 0.38
GAZE_VEL_SCALE = 4.0              # Velocity multiplier for adaptive alpha
GAZE_X_GAIN = 1.05                # Raw horizontal eye-ratio gain
GAZE_Y_GAIN = 0.72                # Raw vertical eye-ratio gain
GAZE_MEDIAN_WINDOW = 9            # Rolling median window for raw gaze
GAZE_OUTLIER_THRESHOLD = 0.18     # Reject single-frame jumps larger than this
GAZE_OUTLIER_RELEASE_FRAMES = 5   # Accept large movement if it persists
GAZE_DEADBAND = 0.018             # Freeze tiny residual jitter around stable gaze
GAZE_MIN_CONFIDENCE = 0.18        # Below this, hold previous gaze point
GAZE_RAW_RANGE_X = 0.36           # Soft raw mapping half-range before calibration
GAZE_RAW_RANGE_Y = 0.32
GAZE_OUTPUT_DEADBAND = 0.006      # Final output deadband after calibration
GAZE_OUTPUT_MAX_STEP = 0.12       # Max normalized movement per frame
GAZE_OUTPUT_SMOOTHING_ALPHA = 0.28
GAZE_EDGE_SOFT_LIMIT = 0.0        # Allow calibrated gaze to reach screen/image edges
GAZE_CALIBRATION_RIDGE = 1e-3     # Regularize calibration fit against edge overfitting

# Kalman filter for gaze stabilization
KALMAN_ENABLED = True
KALMAN_PROCESS_NOISE = 8e-4
KALMAN_MEASUREMENT_NOISE = 2e-2
KALMAN_VELOCITY_NOISE = 4e-2

# Blink / eye state
BLINK_EAR_THRESHOLD = 0.22
BLINK_CONSEC_FRAMES = 3           # Consecutive closed frames to register blink
EYE_AR_LOW = 0.2                  # Below this = definitely closed
EYE_AR_HIGH = 0.35                # Above this = definitely open

# Iris refinement
IRIS_REFINE_METHOD = 'moments'    # 'contour' or 'moments' for sub-pixel accuracy
IRIS_SMOOTHING_ALPHA = 0.35       # EMA for iris position smoothing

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
