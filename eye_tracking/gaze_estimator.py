"""
Gaze estimation module - estimates gaze point from eye landmarks

This module provides an interface for gaze estimation that can be replaced
with more advanced ML-based models or professional eye trackers.
Includes Kalman filtering for smooth, jitter-free gaze output.
"""

import math
import numpy as np
from abc import ABC, abstractmethod
from typing import Tuple, List, Optional, Dict
from dataclasses import dataclass
from collections import deque
import cv2
import time


@dataclass
class GazePoint:
    """Gaze point data"""
    x: float
    y: float
    confidence: float
    timestamp: float
    raw_x: float = 0.5
    raw_y: float = 0.5
    calibration_x: float = 0.5
    calibration_y: float = 0.5
    record_x: float = 0.5
    record_y: float = 0.5
    feature_vector: Optional[List[float]] = None
    feature_names: Optional[List[str]] = None
    stable: bool = True


class GazeKalmanFilter:
    """
    2D Kalman filter for gaze stabilization.

    State vector: [x, y, vx, vy] (position + velocity)
    Measurement vector: [x, y]

    Predicts gaze position between measurements and smooths out jitter.
    """

    def __init__(self, process_noise: float = 1e-3, measurement_noise: float = 1e-2,
                 velocity_noise: float = 1e-1):
        """
        Initialize Kalman filter.

        Args:
            process_noise: Process noise covariance (Q diagonal)
            measurement_noise: Measurement noise covariance (R diagonal)
            velocity_noise: Velocity state noise
        """
        self.dt = 1.0 / 30.0  # Default timestep (will be updated from timestamps)

        # State: [x, y, vx, vy]
        self.state = np.array([0.5, 0.5, 0.0, 0.0], dtype=np.float64)

        # State transition matrix (constant velocity model)
        self.F = np.array([
            [1, 0, self.dt, 0],
            [0, 1, 0, self.dt],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ], dtype=np.float64)

        # Measurement matrix (we observe position only)
        self.H = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0]
        ], dtype=np.float64)

        # Process noise covariance
        q = process_noise
        qv = velocity_noise
        self.Q = np.array([
            [q, 0, 0, 0],
            [0, q, 0, 0],
            [0, 0, qv, 0],
            [0, 0, 0, qv]
        ], dtype=np.float64)

        # Measurement noise covariance
        r = measurement_noise
        self.R = np.array([
            [r, 0],
            [0, r]
        ], dtype=np.float64)

        # State covariance
        self.P = np.eye(4, dtype=np.float64) * 0.1

        # Last measurement timestamp
        self.last_timestamp = None
        self.initialized = False

    def update_dt(self, timestamp: float):
        """Update dt based on actual time difference between measurements."""
        if self.last_timestamp is not None:
            dt = timestamp - self.last_timestamp
            # Clamp dt to reasonable range (10-100ms)
            dt = np.clip(dt, 0.01, 0.1)
            self.dt = dt
            # Update transition matrix with actual dt
            self.F[0, 2] = self.dt
            self.F[1, 3] = self.dt
        self.last_timestamp = timestamp

    def predict(self) -> np.ndarray:
        """
        Predict next state.

        Returns:
            Predicted state [x, y, vx, vy]
        """
        self.state = self.F @ self.state
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.state

    def update(self, measurement: np.ndarray, timestamp: float) -> np.ndarray:
        """
        Update state with new measurement.

        Args:
            measurement: [x, y] normalized gaze position
            timestamp: Current timestamp

        Returns:
            Updated state [x, y, vx, vy]
        """
        self.update_dt(timestamp)

        # Predict
        self.predict()

        # Kalman gain
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)

        # Update
        y = measurement - self.H @ self.state  # Innovation
        self.state = self.state + K @ y
        self.P = (np.eye(4) - K @ self.H) @ self.P

        self.initialized = True
        return self.state

    def get_position(self) -> Tuple[float, float]:
        """Get current estimated position."""
        x = float(np.clip(self.state[0], 0.0, 1.0))
        y = float(np.clip(self.state[1], 0.0, 1.0))
        return x, y

    def reset(self, x: float = 0.5, y: float = 0.5):
        """Reset filter state."""
        self.state = np.array([x, y, 0.0, 0.0], dtype=np.float64)
        self.P = np.eye(4, dtype=np.float64) * 0.1
        self.initialized = False
        self.last_timestamp = None


class GazeEstimatorBase(ABC):
    """Abstract base class for gaze estimators"""

    @abstractmethod
    def estimate(self, eye_landmarks) -> Tuple[float, float, float]:
        """
        Estimate gaze point from eye landmarks

        Args:
            eye_landmarks: EyeLandmarks object from detector

        Returns:
            Tuple of (normalized_x, normalized_y, confidence)
        """
        pass

    @abstractmethod
    def set_calibration_matrix(self, matrix: np.ndarray):
        """Set calibration transformation matrix"""
        pass


class GeometricGazeEstimator(GazeEstimatorBase):
    """
    Per-eye geometric gaze estimator with adaptive smoothing and Kalman filtering.

    Improvements:
    - Adaptive EMA smoothing based on gaze velocity
    - Kalman filter for temporal smoothing
    - Weighted binocular fusion based on eye aspect ratio
    - Refined offset calculation with better direction consistency
    """

    def __init__(self, frame_size: Tuple[int, int] = (640, 480)):
        import config as cfg
        self.frame_width, self.frame_height = frame_size
        self.calibration_matrix = None
        self.is_calibrated = False
        self.prev_gaze = (0.5, 0.5)
        self.prev_output_gaze = (0.5, 0.5)
        self.output_initialized = False
        self.warmup_frames = 0
        self.prev_left_iris = None
        self.prev_right_iris = None
        self.iris_alpha = cfg.IRIS_SMOOTHING_ALPHA
        self.smoothing_alpha = cfg.GAZE_SMOOTHING_ALPHA
        self.vel_adaptive = cfg.GAZE_VELOCITY_ADAPTIVE
        self.vel_smoothing_min = cfg.GAZE_VEL_SMOOTHING_MIN
        self.vel_smoothing_max = cfg.GAZE_VEL_SMOOTHING_MAX
        self.vel_scale = cfg.GAZE_VEL_SCALE
        self.x_gain = cfg.GAZE_X_GAIN
        self.y_gain = cfg.GAZE_Y_GAIN
        self.median_window = cfg.GAZE_MEDIAN_WINDOW
        self.outlier_threshold = cfg.GAZE_OUTLIER_THRESHOLD
        self.outlier_release_frames = cfg.GAZE_OUTLIER_RELEASE_FRAMES
        self.deadband = cfg.GAZE_DEADBAND
        self.min_confidence = cfg.GAZE_MIN_CONFIDENCE
        self.raw_range_x = cfg.GAZE_RAW_RANGE_X
        self.raw_range_y = cfg.GAZE_RAW_RANGE_Y
        self.output_deadband = cfg.GAZE_OUTPUT_DEADBAND
        self.output_max_step = cfg.GAZE_OUTPUT_MAX_STEP
        self.output_smoothing_alpha = cfg.GAZE_OUTPUT_SMOOTHING_ALPHA
        self.edge_soft_limit = cfg.GAZE_EDGE_SOFT_LIMIT
        self.calibration_ridge = cfg.GAZE_CALIBRATION_RIDGE

        if cfg.KALMAN_ENABLED:
            self.kalman = GazeKalmanFilter(
                process_noise=cfg.KALMAN_PROCESS_NOISE,
                measurement_noise=cfg.KALMAN_MEASUREMENT_NOISE,
                velocity_noise=cfg.KALMAN_VELOCITY_NOISE
            )
        else:
            self.kalman = None

        self.gaze_history = deque(maxlen=10)
        self.raw_history = deque(maxlen=self.median_window)
        self.pending_raw_history = deque(maxlen=self.outlier_release_frames)
        self.low_confidence_frames = 0
        self.last_debug = {}
        self.last_feature_vector: List[float] = []
        self.feature_names = [
            'bias',
            'raw_x', 'raw_y',
            'left_ratio_x', 'left_ratio_y',
            'right_ratio_x', 'right_ratio_y',
            'left_offset_x', 'left_offset_y',
            'right_offset_x', 'right_offset_y',
            'avg_offset_x', 'avg_offset_y',
            'left_ear', 'right_ear',
            'left_eye_weight', 'right_eye_weight',
            'inter_eye_diff',
            'face_center_x', 'face_center_y',
            'face_width_norm',
            'nose_offset_x', 'nose_offset_y',
            'eye_distance_norm',
            'eye_mid_x', 'eye_mid_y',
        ]

    @staticmethod
    def _eye_metrics(iris: Tuple[float, float], eye_points: List[Tuple[float, float]]) -> Optional[Dict[str, float]]:
        """Return normalized iris position inside one eye contour."""
        if len(eye_points) < 6:
            return None

        pts = np.array(eye_points[:6], dtype=np.float64)
        iris_arr = np.array(iris, dtype=np.float64)

        min_x = float(min(pts[0, 0], pts[3, 0]))
        max_x = float(max(pts[0, 0], pts[3, 0]))
        width = max(max_x - min_x, 1.0)

        upper_y = float(np.mean(pts[[1, 2], 1]))
        lower_y = float(np.mean(pts[[4, 5], 1]))
        min_y = min(upper_y, lower_y)
        max_y = max(upper_y, lower_y)
        height = max(max_y - min_y, 1.0)

        ratio_x = (float(iris_arr[0]) - min_x) / width
        ratio_y = (float(iris_arr[1]) - min_y) / height
        ratio_x = float(np.clip(ratio_x, 0.05, 0.95))
        ratio_y = float(np.clip(ratio_y, 0.08, 0.92))

        center = np.mean(pts, axis=0)
        iris_distance = float(np.linalg.norm(iris_arr - center))
        size = max(width, height)
        in_eye_score = 1.0 - max(0.0, iris_distance - size * 0.1) / max(size * 0.9, 1.0)
        in_eye_score = float(np.clip(in_eye_score, 0.0, 1.0))

        return {
            'ratio_x': ratio_x,
            'ratio_y': ratio_y,
            'offset_x': ratio_x - 0.5,
            'offset_y': ratio_y - 0.5,
            'width': width,
            'height': height,
            'in_eye_score': in_eye_score,
        }

    @staticmethod
    def _ear_weight(ear: float) -> float:
        """Weight one eye by openness; partly closed eyes are unreliable."""
        return float(np.clip((ear - 0.14) / 0.16, 0.0, 1.0))

    def _build_feature_vector(
            self, eye_landmarks, left: Dict[str, float], right: Dict[str, float],
            raw_x: float, raw_y: float, avg_offset_x: float, avg_offset_y: float,
            left_weight: float, right_weight: float, inter_eye_diff: float) -> List[float]:
        """Build head-pose-aware calibration features for ridge regression."""
        fw = max(float(self.frame_width), 1.0)
        fh = max(float(self.frame_height), 1.0)
        face_width_norm = float(np.clip(eye_landmarks.face_width / fw, 0.0, 1.5))

        left_center = np.mean(np.array(eye_landmarks.left_eye_points[:6], dtype=np.float64), axis=0)
        right_center = np.mean(np.array(eye_landmarks.right_eye_points[:6], dtype=np.float64), axis=0)
        eye_mid = (left_center + right_center) / 2.0
        eye_distance = float(np.linalg.norm(left_center - right_center))
        scale = max(eye_distance, eye_landmarks.face_width, 1.0)
        nose = np.array(eye_landmarks.nose_tip, dtype=np.float64)
        nose_offset = (nose - eye_mid) / scale

        return [
            1.0,
            float(raw_x), float(raw_y),
            float(left['ratio_x']), float(left['ratio_y']),
            float(right['ratio_x']), float(right['ratio_y']),
            float(left['offset_x']), float(left['offset_y']),
            float(right['offset_x']), float(right['offset_y']),
            float(avg_offset_x), float(avg_offset_y),
            float(eye_landmarks.left_ear), float(eye_landmarks.right_ear),
            float(left_weight), float(right_weight),
            float(inter_eye_diff),
            float(np.clip(eye_landmarks.face_center[0] / fw, 0.0, 1.0)),
            float(np.clip(eye_landmarks.face_center[1] / fh, 0.0, 1.0)),
            face_width_norm,
            float(np.clip(nose_offset[0], -2.0, 2.0)),
            float(np.clip(nose_offset[1], -2.0, 2.0)),
            float(np.clip(eye_distance / fw, 0.0, 1.0)),
            float(np.clip(eye_mid[0] / fw, 0.0, 1.0)),
            float(np.clip(eye_mid[1] / fh, 0.0, 1.0)),
        ]

    def estimate(self, eye_landmarks) -> Tuple[float, float, float]:
        left_iris = eye_landmarks.left_iris
        right_iris = eye_landmarks.right_iris
        left_eye_points = eye_landmarks.left_eye_points
        right_eye_points = eye_landmarks.right_eye_points
        left_ear = eye_landmarks.left_ear
        right_ear = eye_landmarks.right_ear

        if len(left_eye_points) < 6 or len(right_eye_points) < 6:
            return 0.5, 0.5, 0.0

        # --- EMA smoothing for iris positions ---
        if self.prev_left_iris is not None:
            left_iris = (
                left_iris[0] * self.iris_alpha + self.prev_left_iris[0] * (1 - self.iris_alpha),
                left_iris[1] * self.iris_alpha + self.prev_left_iris[1] * (1 - self.iris_alpha)
            )
        if self.prev_right_iris is not None:
            right_iris = (
                right_iris[0] * self.iris_alpha + self.prev_right_iris[0] * (1 - self.iris_alpha),
                right_iris[1] * self.iris_alpha + self.prev_right_iris[1] * (1 - self.iris_alpha)
            )
        self.prev_left_iris = left_iris
        self.prev_right_iris = right_iris

        left = self._eye_metrics(left_iris, left_eye_points)
        right = self._eye_metrics(right_iris, right_eye_points)
        if left is None or right is None:
            return self.prev_gaze[0], self.prev_gaze[1], 0.0

        left_weight = self._ear_weight(left_ear) * left['in_eye_score']
        right_weight = self._ear_weight(right_ear) * right['in_eye_score']
        total_weight = left_weight + right_weight
        if total_weight < 1e-3:
            return self.prev_gaze[0], self.prev_gaze[1], 0.0

        w_left = left_weight / total_weight
        w_right = right_weight / total_weight
        avg_offset_x = w_left * left['offset_x'] + w_right * right['offset_x']
        avg_offset_y = w_left * left['offset_y'] + w_right * right['offset_y']

        # Penalize frames where the two eyes disagree; this usually indicates bad landmarks,
        # blink/occlusion, or a head pose outside the useful webcam range.
        inter_eye_diff = abs(left['offset_x'] - right['offset_x']) + abs(left['offset_y'] - right['offset_y'])
        consistency = float(np.exp(-3.0 * inter_eye_diff))

        # Bounded response avoids amplifying small webcam landmark noise into edge-hugging gaze.
        raw_gaze_x = 0.5 + self.raw_range_x * np.tanh(avg_offset_x * self.x_gain * 2.0)
        raw_gaze_y = 0.5 + self.raw_range_y * np.tanh(avg_offset_y * self.y_gain * 2.0)
        raw_gaze_x, raw_gaze_y = self._soft_bound(raw_gaze_x, raw_gaze_y)
        feature_vector = self._build_feature_vector(
            eye_landmarks, left, right, float(raw_gaze_x), float(raw_gaze_y),
            avg_offset_x, avg_offset_y, left_weight, right_weight, inter_eye_diff
        )
        self.last_feature_vector = feature_vector

        # --- Combine base confidence with consistency before filtering ---
        base_confidence = eye_landmarks.confidence
        openness_confidence = min(1.0, total_weight / 1.6)
        final_confidence = float(np.clip(base_confidence * consistency * openness_confidence, 0.0, 1.0))

        filtered_x, filtered_y, stable = self._filter_raw_gaze(
            float(raw_gaze_x), float(raw_gaze_y), final_confidence
        )
        calibration_x, calibration_y = self._clip_unit(filtered_x, filtered_y)
        gaze_x, gaze_y = calibration_x, calibration_y

        self.prev_gaze = (gaze_x, gaze_y)
        self.gaze_history.append((gaze_x, gaze_y))

        # --- Apply calibration ---
        record_x, record_y = gaze_x, gaze_y
        if self.is_calibrated and self.calibration_matrix is not None:
            record_x, record_y = self._apply_calibration(gaze_x, gaze_y, feature_vector)
            gaze_x, gaze_y = record_x, record_y

        # --- Kalman filtering ---
        if self.kalman is not None and self.kalman.initialized:
            timestamp = time.time()
            try:
                kalman_state = self.kalman.update(
                    np.array([gaze_x, gaze_y], dtype=np.float64),
                    timestamp
                )
                kalman_x = float(np.clip(kalman_state[0], 0.0, 1.0))
                kalman_y = float(np.clip(kalman_state[1], 0.0, 1.0))
                # Blend: trust Kalman more for slow movements, raw more for fast saccades
                if len(self.gaze_history) >= 2:
                    recent_vel = abs(self.gaze_history[-1][0] - self.gaze_history[-2][0]) + \
                                 abs(self.gaze_history[-1][1] - self.gaze_history[-2][1])
                    # High velocity = saccade = trust raw more
                    blend = np.clip(recent_vel * 5.0, 0.2, 0.8)  # 0.2 = trust Kalman 80%, 0.8 = trust raw 80%
                else:
                    blend = 0.5
                gaze_x = blend * gaze_x + (1 - blend) * kalman_x
                gaze_y = blend * gaze_y + (1 - blend) * kalman_y
            except Exception:
                pass  # Fall through to raw values
        elif self.kalman is not None and not self.kalman.initialized:
            timestamp = time.time()
            self.kalman.update(np.array([gaze_x, gaze_y], dtype=np.float64), timestamp)

        gaze_x, gaze_y = self._stabilize_output(gaze_x, gaze_y, final_confidence)

        self.last_debug = {
            'raw_x': float(raw_gaze_x),
            'raw_y': float(raw_gaze_y),
            'calibration_x': float(calibration_x),
            'calibration_y': float(calibration_y),
            'filtered_x': float(gaze_x),
            'filtered_y': float(gaze_y),
            'record_x': float(record_x),
            'record_y': float(record_y),
            'feature_vector': list(feature_vector),
            'feature_names': list(self.feature_names),
            'left_ratio_x': float(left['ratio_x']),
            'right_ratio_x': float(right['ratio_x']),
            'left_ratio_y': float(left['ratio_y']),
            'right_ratio_y': float(right['ratio_y']),
            'inter_eye_diff': float(inter_eye_diff),
            'base_confidence': float(base_confidence),
            'final_confidence': float(final_confidence),
            'stable': bool(stable),
        }

        return gaze_x, gaze_y, final_confidence

    def _soft_bound(self, gaze_x: float, gaze_y: float) -> Tuple[float, float]:
        """Keep gaze away from hard 0/1 saturation without discarding edge intent."""
        margin = float(np.clip(self.edge_soft_limit, 0.0, 0.15))
        x = float(np.clip(gaze_x, margin, 1.0 - margin))
        y = float(np.clip(gaze_y, margin, 1.0 - margin))
        return x, y

    @staticmethod
    def _clip_unit(gaze_x: float, gaze_y: float) -> Tuple[float, float]:
        """Clamp normalized coordinates to the full screen/image range."""
        return float(np.clip(gaze_x, 0.0, 1.0)), float(np.clip(gaze_y, 0.0, 1.0))

    def _stabilize_output(self, gaze_x: float, gaze_y: float, confidence: float) -> Tuple[float, float]:
        """Final stabilization: deadband, low-pass smoothing, and max-step limiting."""
        gaze_x, gaze_y = self._soft_bound(gaze_x, gaze_y)
        current = np.array([gaze_x, gaze_y], dtype=np.float64)

        if not self.output_initialized:
            self.prev_output_gaze = (float(current[0]), float(current[1]))
            self.output_initialized = True
            return self.prev_output_gaze

        prev = np.array(self.prev_output_gaze, dtype=np.float64)
        delta = current - prev
        dist = float(np.linalg.norm(delta))

        if dist < self.output_deadband or confidence < self.min_confidence:
            return self.prev_output_gaze

        if dist > self.output_max_step:
            current = prev + delta / dist * self.output_max_step

        alpha = self.output_smoothing_alpha
        if dist > self.output_max_step * 2.0:
            alpha = min(0.35, alpha + 0.12)

        smoothed = prev * (1.0 - alpha) + current * alpha
        smoothed = np.array(self._soft_bound(float(smoothed[0]), float(smoothed[1])), dtype=np.float64)
        self.prev_output_gaze = (float(smoothed[0]), float(smoothed[1]))
        return self.prev_output_gaze

    def _filter_raw_gaze(self, raw_x: float, raw_y: float, confidence: float) -> Tuple[float, float, bool]:
        """Reject obvious spikes, then smooth raw gaze for stationary stability."""
        if confidence < self.min_confidence and self.warmup_frames >= 3:
            self.low_confidence_frames += 1
            if self.low_confidence_frames < self.outlier_release_frames:
                return self.prev_gaze[0], self.prev_gaze[1], False
        else:
            self.low_confidence_frames = 0

        if self.warmup_frames >= 3:
            jump = abs(raw_x - self.prev_gaze[0]) + abs(raw_y - self.prev_gaze[1])
            if jump > self.outlier_threshold and confidence < 0.75:
                self.pending_raw_history.append((raw_x, raw_y))
                if len(self.pending_raw_history) < self.outlier_release_frames:
                    return self.prev_gaze[0], self.prev_gaze[1], False

                pending = np.array(self.pending_raw_history, dtype=np.float64)
                pending_spread = float(np.std(pending[:, 0]) + np.std(pending[:, 1]))
                if pending_spread > self.deadband * 4:
                    return self.prev_gaze[0], self.prev_gaze[1], False

                raw_x = float(np.median(pending[:, 0]))
                raw_y = float(np.median(pending[:, 1]))
                self.raw_history.clear()
                self.pending_raw_history.clear()
            else:
                self.pending_raw_history.clear()

        self.raw_history.append((raw_x, raw_y))
        history = np.array(self.raw_history, dtype=np.float64)
        median_x = float(np.median(history[:, 0]))
        median_y = float(np.median(history[:, 1]))

        if self.warmup_frames < 3:
            self.warmup_frames += 1
            return median_x, median_y, True

        delta = abs(median_x - self.prev_gaze[0]) + abs(median_y - self.prev_gaze[1])
        if delta < self.deadband:
            return self.prev_gaze[0], self.prev_gaze[1], True

        if self.vel_adaptive:
            alpha = float(np.clip(delta * self.vel_scale, self.vel_smoothing_min, self.vel_smoothing_max))
        else:
            alpha = self.smoothing_alpha

        gaze_x = alpha * median_x + (1 - alpha) * self.prev_gaze[0]
        gaze_y = alpha * median_y + (1 - alpha) * self.prev_gaze[1]
        return float(gaze_x), float(gaze_y), True

    def _apply_calibration(
            self, gaze_x: float, gaze_y: float,
            feature_vector: Optional[List[float]] = None) -> Tuple[float, float]:
        """Apply polynomial calibration and clamp output to [0, 1]."""
        if self.calibration_matrix is None:
            return gaze_x, gaze_y

        try:
            if isinstance(self.calibration_matrix, dict):
                if self.calibration_matrix.get('type') == 'feature_ridge':
                    coeff_x = self.calibration_matrix.get('coeff_x')
                    coeff_y = self.calibration_matrix.get('coeff_y')
                    feature_mean = self.calibration_matrix.get('feature_mean')
                    feature_scale = self.calibration_matrix.get('feature_scale')
                    if (
                            coeff_x is not None and coeff_y is not None and
                            feature_vector is not None and feature_mean is not None and
                            feature_scale is not None):
                        features = np.array(feature_vector, dtype=np.float64)
                        mean = np.asarray(feature_mean, dtype=np.float64)
                        scale = np.asarray(feature_scale, dtype=np.float64)
                        if features.shape == mean.shape == scale.shape:
                            normalized = (features - mean) / scale
                            calibrated_x = float(normalized @ coeff_x)
                            calibrated_y = float(normalized @ coeff_y)
                            return self._clip_unit(calibrated_x, calibrated_y)

                if self.calibration_matrix.get('type') == 'poly2d':
                    degree = self.calibration_matrix.get('degree', 1)
                    coeff_x = self.calibration_matrix.get('coeff_x')
                    coeff_y = self.calibration_matrix.get('coeff_y')
                    if coeff_x is not None and coeff_y is not None:
                        features = self._build_calibration_features(gaze_x, gaze_y, degree)
                        calibrated_x = float(features @ coeff_x)
                        calibrated_y = float(features @ coeff_y)
                        calibrated_x, calibrated_y = self._apply_local_residual_correction(
                            gaze_x, gaze_y, calibrated_x, calibrated_y
                        )
                        return self._clip_unit(calibrated_x, calibrated_y)

                poly_x = self.calibration_matrix.get('poly_x')
                poly_y = self.calibration_matrix.get('poly_y')
                if poly_x is not None and poly_y is not None:
                    calibrated_x = float(np.polyval(poly_x, gaze_x))
                    calibrated_y = float(np.polyval(poly_y, gaze_y))
                    return self._clip_unit(calibrated_x, calibrated_y)

            src = np.array([[gaze_x, gaze_y]], dtype=np.float32)
            dst = cv2.perspectiveTransform(src.reshape(1, -1, 2), self.calibration_matrix)
            result_x = float(dst[0][0][0])
            result_y = float(dst[0][0][1])
            return self._clip_unit(result_x, result_y)
        except Exception:
            return gaze_x, gaze_y

    def _apply_local_residual_correction(
            self, gaze_x: float, gaze_y: float,
            calibrated_x: float, calibrated_y: float) -> Tuple[float, float]:
        """Blend nearby calibration-point residuals after the global polynomial fit."""
        if not isinstance(self.calibration_matrix, dict):
            return calibrated_x, calibrated_y

        raw_points = self.calibration_matrix.get('raw_points')
        residuals = self.calibration_matrix.get('residuals')
        if raw_points is None or residuals is None:
            return calibrated_x, calibrated_y

        raw_arr = np.asarray(raw_points, dtype=np.float64)
        residual_arr = np.asarray(residuals, dtype=np.float64)
        if raw_arr.ndim != 2 or residual_arr.shape != raw_arr.shape or len(raw_arr) == 0:
            return calibrated_x, calibrated_y

        point = np.array([gaze_x, gaze_y], dtype=np.float64)
        distances = np.linalg.norm(raw_arr - point, axis=1)
        nearest = float(np.min(distances))

        # Exact or near-exact calibration samples should reproduce their target.
        if nearest < 1e-6:
            idx = int(np.argmin(distances))
            return calibrated_x + residual_arr[idx, 0], calibrated_y + residual_arr[idx, 1]

        radius = float(self.calibration_matrix.get('local_radius', 0.22))
        weights = 1.0 / np.maximum(distances, 1e-4) ** 2
        weights *= np.exp(-(distances ** 2) / max(2 * radius * radius, 1e-6))
        weight_sum = float(np.sum(weights))
        if weight_sum <= 1e-9:
            return calibrated_x, calibrated_y

        correction = (weights[:, None] * residual_arr).sum(axis=0) / weight_sum
        influence = 0.35 * float(np.clip((radius - nearest) / radius, 0.0, 1.0))
        return calibrated_x + correction[0] * influence, calibrated_y + correction[1] * influence

    @staticmethod
    def _build_calibration_features(gaze_x: float, gaze_y: float, degree: int) -> np.ndarray:
        """Build the same 2D polynomial basis used by calibration fitting."""
        if degree <= 1:
            return np.array([1.0, gaze_x, gaze_y], dtype=np.float64)
        return np.array([1.0, gaze_x, gaze_y, gaze_x * gaze_y, gaze_x * gaze_x, gaze_y * gaze_y],
                        dtype=np.float64)

    def set_calibration_matrix(self, matrix: np.ndarray):
        self.calibration_matrix = matrix
        self.is_calibrated = matrix is not None

    def calibrate(self, calibration_data: Dict[int, List[Tuple[float, float]]], calibration_type: str = '5'):
        """Fit polynomial mapping: raw gaze → screen target.

        Args:
            calibration_data: Dict mapping point index to list of (x, y) gaze samples.
            calibration_type: '5' for 5-point or '9' for 9-point calibration.
        """
        from config import CALIBRATION_POINTS

        if calibration_type not in CALIBRATION_POINTS:
            calibration_type = '5'

        src_points = []
        dst_points = []

        for point_idx, samples in calibration_data.items():
            if len(samples) < 3:
                continue

            avg_gaze = (
                np.mean([s[0] for s in samples]),
                np.mean([s[1] for s in samples])
            )

            point_pos = CALIBRATION_POINTS[calibration_type][point_idx]

            dst_points.append(avg_gaze)
            src_points.append(point_pos)

        if len(src_points) >= 3:
            src_arr = np.array(src_points, dtype=np.float32)
            dst_arr = np.array(dst_points, dtype=np.float32)
            num_points = len(dst_arr)
            degree = 2 if num_points >= 6 else 1

            design = self._build_calibration_design(dst_arr, degree)
            coeff_x = self._solve_ridge(design, src_arr[:, 0])
            coeff_y = self._solve_ridge(design, src_arr[:, 1])
            fitted = np.column_stack([design @ coeff_x, design @ coeff_y])
            residuals = src_arr.astype(np.float64) - fitted
            point_errors = np.linalg.norm(residuals, axis=1)

            self.calibration_matrix = {
                'type': 'poly2d',
                'degree': degree,
                'coeff_x': coeff_x,
                'coeff_y': coeff_y,
                'raw_points': dst_arr.astype(np.float64),
                'target_points': src_arr.astype(np.float64),
                'residuals': residuals,
                'point_errors': point_errors.astype(np.float64),
                'rms_error': float(np.sqrt(np.mean(point_errors ** 2))),
                'local_radius': 0.28 if num_points <= 5 else 0.22,
            }
            self.is_calibrated = True

    @staticmethod
    def _build_calibration_design(points: np.ndarray, degree: int) -> np.ndarray:
        """Build 2D calibration design matrix for batched points."""
        x = points[:, 0]
        y = points[:, 1]
        if degree <= 1:
            return np.column_stack([np.ones_like(x), x, y])
        return np.column_stack([np.ones_like(x), x, y, x * y, x * x, y * y])

    def _solve_ridge(self, design: np.ndarray, target: np.ndarray) -> np.ndarray:
        """Solve calibration coefficients with light regularization."""
        reg = np.eye(design.shape[1], dtype=np.float64) * self.calibration_ridge
        reg[0, 0] = 0.0
        lhs = design.T @ design + reg
        rhs = design.T @ target
        try:
            return np.linalg.solve(lhs, rhs)
        except np.linalg.LinAlgError:
            return np.linalg.lstsq(design, target, rcond=None)[0]

    def get_calibration_error(self, calibration_data: Dict[int, List[Tuple[float, float]]],
                               calibration_type: str = '5') -> float:
        """Compute RMS reprojection error for calibration quality."""
        from config import CALIBRATION_POINTS

        if calibration_type not in CALIBRATION_POINTS:
            calibration_type = '5'

        if self.calibration_matrix is None or not isinstance(self.calibration_matrix, dict):
            return float('inf')

        total_sq_error = 0.0
        count = 0

        for point_idx, samples in calibration_data.items():
            if len(samples) < 3:
                continue

            avg_gaze = (
                np.mean([s[0] for s in samples]),
                np.mean([s[1] for s in samples])
            )

            target_pos = CALIBRATION_POINTS[calibration_type][point_idx]

            calibrated = self._apply_calibration(avg_gaze[0], avg_gaze[1])
            dx = calibrated[0] - target_pos[0]
            dy = calibrated[1] - target_pos[1]
            total_sq_error += dx * dx + dy * dy
            count += 1

        if count == 0:
            return float('inf')
        return math.sqrt(total_sq_error / count)

    def reset_smoothing(self):
        """Reset all smoothing and filter state."""
        self.prev_gaze = (0.5, 0.5)
        self.prev_output_gaze = (0.5, 0.5)
        self.output_initialized = False
        self.warmup_frames = 0
        self.prev_left_iris = None
        self.prev_right_iris = None
        self.gaze_history.clear()
        self.raw_history.clear()
        self.pending_raw_history.clear()
        self.low_confidence_frames = 0
        self.last_debug = {}
        if self.kalman is not None:
            self.kalman.reset()


class GazeEstimator:
    """Main gaze estimator wrapper."""

    def __init__(self, estimator_type: str = 'geometric', frame_size: Tuple[int, int] = (640, 480)):
        self.frame_size = frame_size

        if estimator_type == 'geometric':
            self._estimator = GeometricGazeEstimator(frame_size)
        else:
            self._estimator = GeometricGazeEstimator(frame_size)

    def estimate(self, eye_landmarks) -> GazePoint:
        if eye_landmarks is None:
            return GazePoint(0.5, 0.5, 0.0, time.time())

        gaze_x, gaze_y, confidence = self._estimator.estimate(eye_landmarks)
        debug = self._estimator.last_debug

        return GazePoint(
            x=gaze_x,
            y=gaze_y,
            confidence=confidence,
            timestamp=time.time(),
            raw_x=debug.get('raw_x', gaze_x),
            raw_y=debug.get('raw_y', gaze_y),
            calibration_x=debug.get('calibration_x', gaze_x),
            calibration_y=debug.get('calibration_y', gaze_y),
            record_x=debug.get('record_x', gaze_x),
            record_y=debug.get('record_y', gaze_y),
            feature_vector=debug.get('feature_vector'),
            feature_names=debug.get('feature_names'),
            stable=debug.get('stable', True)
        )

    def get_debug_info(self) -> Dict:
        return dict(self._estimator.last_debug)

    def set_calibration(self, calibration_data: Dict[int, List[Tuple[float, float]]]):
        self._estimator.calibrate(calibration_data)

    def set_calibration_matrix(self, matrix: np.ndarray):
        self._estimator.set_calibration_matrix(matrix)

    def is_calibrated(self) -> bool:
        return self._estimator.is_calibrated

    def get_calibration_error(self, calibration_data: Dict[int, List[Tuple[float, float]]],
                              calibration_type: str = '5') -> float:
        return self._estimator.get_calibration_error(calibration_data, calibration_type)

    def reset(self):
        """Reset estimator to clean state."""
        self._estimator.reset_smoothing()
