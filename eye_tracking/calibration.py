"""
Calibration system for eye tracking

Provides calibration point display, data collection, and transformation matrix calculation.
Enhanced with better sample quality control and progressive calibration feedback.
"""

import numpy as np
import time
from typing import List, Tuple, Dict, Optional
from enum import Enum
from config import (
    CALIBRATION_DURATION,
    CALIBRATION_MIN_SAMPLES,
    CALIBRATION_SAMPLES_PER_POINT,
    CALIBRATION_SETTLE_TIME,
    CALIBRATION_STABILITY_THRESHOLD,
    CALIBRATION_RETAKE_SPREAD,
    CALIBRATION_MAX_RETAKES,
    CALIBRATION_ACCEPT_AFTER_RETAKE_SPREAD,
    CALIBRATION_UI_WARN_CONFIDENCE,
    GAZE_CALIBRATION_RIDGE,
)

CALIBRATION_MIN_CONFIDENCE = 0.25


class CalibrationState(Enum):
    """Calibration state"""
    IDLE = "idle"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class CalibrationPoint:
    """Single calibration point data with quality tracking"""

    def __init__(self, index: int, position: Tuple[float, float]):
        self.index = index
        self.position = position
        self.samples: List[Tuple[float, float]] = []
        self.feature_samples: List[List[float]] = []
        self.confidences: List[float] = []
        self.sample_count = 0

    def add_sample(self, x: float, y: float, confidence: float,
                   feature_vector: Optional[List[float]] = None):
        """Add a gaze sample with confidence score."""
        self.samples.append((x, y))
        if feature_vector is not None:
            self.feature_samples.append(list(feature_vector))
        else:
            self.feature_samples.append([])
        self.confidences.append(confidence)
        self.sample_count += 1

    @property
    def mean_position(self) -> Optional[Tuple[float, float]]:
        """Get robust weighted mean position using confidence as weight."""
        if not self.samples:
            return None

        paired = list(zip(self.samples, self.confidences))
        confident = [(s, c) for s, c in paired if c >= CALIBRATION_MIN_CONFIDENCE]
        if len(confident) >= 3:
            paired = confident

        if len(paired) > 4:
            sample_arr = np.array([s for s, _ in paired], dtype=np.float64)
            center = np.median(sample_arr, axis=0)
            distances = np.linalg.norm(sample_arr - center, axis=1)
            cutoff = np.percentile(distances, 80)
            paired = [pair for pair, distance in zip(paired, distances) if distance <= cutoff]

        if not paired:
            return None

        total_weight = sum(max(c, 1e-3) for _, c in paired)
        mean_x = sum(s[0] * max(c, 1e-3) for s, c in paired) / total_weight
        mean_y = sum(s[1] * max(c, 1e-3) for s, c in paired) / total_weight
        return (mean_x, mean_y)

    @property
    def spread(self) -> float:
        """Measure spatial spread of samples (lower = more precise)."""
        if len(self.samples) < 2:
            return float('inf')
        xs = [s[0] for s in self.samples]
        ys = [s[1] for s in self.samples]
        return float(np.std(xs) + np.std(ys))

    @property
    def avg_confidence(self) -> float:
        """Average confidence of samples."""
        if not self.confidences:
            return 0.0
        return float(np.mean(self.confidences))

    @property
    def mean_feature_vector(self) -> Optional[List[float]]:
        """Return a robust mean feature vector aligned with accepted gaze samples."""
        if not self.feature_samples or any(len(f) == 0 for f in self.feature_samples):
            return None
        feature_arr = np.array(self.feature_samples, dtype=np.float64)
        if feature_arr.ndim != 2 or len(feature_arr) == 0:
            return None

        paired = list(zip(feature_arr, self.samples, self.confidences))
        confident = [(f, s, c) for f, s, c in paired if c >= CALIBRATION_MIN_CONFIDENCE]
        if len(confident) >= 3:
            paired = confident

        if len(paired) > 4:
            sample_arr = np.array([s for _, s, _ in paired], dtype=np.float64)
            center = np.median(sample_arr, axis=0)
            distances = np.linalg.norm(sample_arr - center, axis=1)
            cutoff = np.percentile(distances, 80)
            paired = [pair for pair, distance in zip(paired, distances) if distance <= cutoff]

        if not paired:
            return None

        weights = np.array([max(c, 1e-3) for _, _, c in paired], dtype=np.float64)
        features = np.array([f for f, _, _ in paired], dtype=np.float64)
        mean = (features * weights[:, None]).sum(axis=0) / np.sum(weights)
        return mean.tolist()


class CalibrationSystem:
    """
    Calibration system for gaze estimation.

    Supports 5-point and 9-point calibration patterns.
    Collects gaze samples at each point and computes transformation matrix.
    Enhanced with confidence-weighted fitting and quality assessment.
    """

    def __init__(self, calibration_type: str = '5'):
        """
        Initialize calibration system

        Args:
            calibration_type: '5' for 5-point or '9' for 9-point
        """
        from config import CALIBRATION_POINTS

        self.calibration_type = calibration_type
        self.point_configs = CALIBRATION_POINTS.get(calibration_type, CALIBRATION_POINTS['5'])
        self.points = [CalibrationPoint(i, pos) for i, pos in enumerate(self.point_configs)]
        self.state = CalibrationState.IDLE
        self.current_point_index = 0
        self.point_start_time = 0
        self.calibration_duration = CALIBRATION_DURATION
        self.min_samples = CALIBRATION_MIN_SAMPLES
        self.target_samples = CALIBRATION_SAMPLES_PER_POINT
        self.calibration_data: Dict[int, List[Tuple[float, float]]] = {}
        self.calibration_features: Dict[int, List[List[float]]] = {}
        self.calibration_confidences: Dict[int, List[float]] = {}
        self.transformation_matrix: Optional[np.ndarray] = None
        self.retake_counts: Dict[int, int] = {}
        self.last_retake_message: Optional[str] = None
        self.last_sample_status = "idle"
        self.rejected_samples: Dict[int, int] = {}

    def _generate_calibration_points(self) -> List[CalibrationPoint]:
        """Generate calibration points based on type"""
        from config import CALIBRATION_POINTS
        positions = CALIBRATION_POINTS.get(self.calibration_type, CALIBRATION_POINTS['5'])
        return [CalibrationPoint(i, pos) for i, pos in enumerate(positions)]

    def get_calibration_points(self) -> List[Tuple[float, float]]:
        """Get all calibration point positions"""
        return [p.position for p in self.points]

    def start(self):
        """Start calibration process"""
        self.state = CalibrationState.RUNNING
        self.current_point_index = 0
        self.point_start_time = time.time()
        self.calibration_data = {}
        self.calibration_features = {}
        self.calibration_confidences = {}
        self.retake_counts = {}
        self.last_retake_message = None
        self.last_sample_status = "settling"
        self.rejected_samples = {}
        for i, _ in enumerate(self.points):
            self.calibration_data[i] = []
            self.calibration_features[i] = []
            self.calibration_confidences[i] = []
            self.retake_counts[i] = 0
            self.rejected_samples[i] = 0
            self.points[i].samples = []
            self.points[i].feature_samples = []
            self.points[i].confidences = []
            self.points[i].sample_count = 0
        self.transformation_matrix = None

    def add_sample(self, gaze_x: float, gaze_y: float, confidence: float,
                   stable: bool = True, feature_vector: Optional[List[float]] = None) -> bool:
        """
        Add a gaze sample at current calibration point.
        Calibration only accepts stable, reasonably confident samples.

        Returns True when the sample was accepted.
        """
        if self.state != CalibrationState.RUNNING:
            self.last_sample_status = "not running"
            return False
        if time.time() - self.point_start_time < CALIBRATION_SETTLE_TIME:
            self.last_sample_status = "settling"
            self._count_rejected_sample()
            return False
        if not stable or confidence < CALIBRATION_MIN_CONFIDENCE:
            self.last_sample_status = "low confidence" if confidence < CALIBRATION_MIN_CONFIDENCE else "unstable"
            self._count_rejected_sample()
            return False

        idx = self.current_point_index
        self.points[idx].add_sample(gaze_x, gaze_y, confidence, feature_vector)
        self.calibration_data[idx].append((gaze_x, gaze_y))
        self.calibration_features[idx].append(list(feature_vector) if feature_vector is not None else [])
        self.calibration_confidences[idx].append(confidence)
        self.last_sample_status = "accepted"
        return True

    def auto_advance_if_ready(self) -> bool:
        """
        Automatically advance the current calibration point when enough useful
        samples have been collected.

        Returns True if the current point changed or calibration completed.
        """
        if self.state != CalibrationState.RUNNING:
            return False

        point = self.points[self.current_point_index]
        if point.sample_count < self.min_samples:
            return False

        elapsed = time.time() - self.point_start_time
        retakes = self.retake_counts.get(self.current_point_index, 0)
        stable_enough = point.spread <= CALIBRATION_STABILITY_THRESHOLD
        timeout_acceptable = (
            elapsed >= self.calibration_duration * 2.0 and
            point.sample_count >= self.target_samples and
            (point.spread <= CALIBRATION_RETAKE_SPREAD or (
                retakes >= CALIBRATION_MAX_RETAKES and
                point.spread <= CALIBRATION_ACCEPT_AFTER_RETAKE_SPREAD
            ))
        )
        should_retake = (
            elapsed >= self.calibration_duration * 2.0 and
            point.sample_count >= self.target_samples and
            point.spread > CALIBRATION_RETAKE_SPREAD and
            retakes < CALIBRATION_MAX_RETAKES
        )
        if should_retake:
            self._retake_current_point(point.spread)
            return False
        if not stable_enough and not timeout_acceptable:
            return False

        enough_time = elapsed >= self.calibration_duration
        enough_samples = point.sample_count >= self.target_samples
        if not enough_time and not enough_samples:
            return False

        return self._advance_to_next_point()

    def confirm_point(self) -> bool:
        """
        User confirms they have looked at the current calibration point.
        Advances to next point if enough samples collected.

        Returns:
            True if calibration advanced to next point
        """
        if self.state != CalibrationState.RUNNING:
            return False

        point = self.points[self.current_point_index]

        if point.sample_count < self.min_samples:
            return False

        return self._advance_to_next_point()

    def update(self) -> bool:
        """Advance automatically when the current point has enough valid samples."""
        return self.auto_advance_if_ready()

    def _check_point_quality(self, point: CalibrationPoint) -> bool:
        """
        Check if collected samples for a point are good enough.

        Checks both sample count and spatial spread.
        """
        if point.sample_count < self.min_samples:
            return False
        if point.spread > 0.25:  # Max allowed spread (25% of screen, relaxed for webcam noise)
            return False
        if point.avg_confidence < CALIBRATION_MIN_CONFIDENCE:
            return False
        return True

    def _advance_to_next_point(self) -> bool:
        """Move to next calibration point or finish."""
        self.current_point_index += 1

        if self.current_point_index >= len(self.points):
            self._compute_transformation_matrix()
            if self.transformation_matrix is not None:
                self.state = CalibrationState.COMPLETED
            else:
                self.state = CalibrationState.FAILED
            return True  # Operation succeeded, calibration finished

        self.point_start_time = time.time()
        self.points[self.current_point_index].samples = []
        self.points[self.current_point_index].feature_samples = []
        self.points[self.current_point_index].confidences = []
        self.points[self.current_point_index].sample_count = 0
        self.last_sample_status = "settling"
        return True

    def retake_current_point(self, reason: str = "manual") -> bool:
        """Public wrapper for discarding and recollecting the current point."""
        if self.state != CalibrationState.RUNNING:
            return False
        point = self.points[self.current_point_index]
        spread = point.spread if np.isfinite(point.spread) else 0.0
        self._retake_current_point(spread, reason=reason)
        return True

    def accept_current_point(self) -> bool:
        """Manually advance the current point when enough samples exist."""
        return self.confirm_point()

    def _retake_current_point(self, spread: float, reason: str = "auto"):
        """Discard an unstable point and collect it again."""
        idx = self.current_point_index
        self.retake_counts[idx] = self.retake_counts.get(idx, 0) + 1
        self.calibration_data[idx] = []
        self.calibration_features[idx] = []
        self.calibration_confidences[idx] = []
        self.rejected_samples[idx] = 0
        self.points[idx].samples = []
        self.points[idx].feature_samples = []
        self.points[idx].confidences = []
        self.points[idx].sample_count = 0
        self.point_start_time = time.time()
        self.last_sample_status = "retake"
        self.last_retake_message = (
            f'Calibration point {idx + 1} {reason} retake #{self.retake_counts[idx]}: '
            f'spread={spread:.3f} is too high'
        )

    def _count_rejected_sample(self):
        if self.state == CalibrationState.RUNNING and self.current_point_index < len(self.points):
            idx = self.current_point_index
            self.rejected_samples[idx] = self.rejected_samples.get(idx, 0) + 1

    def get_current_point_diagnostics(self) -> Dict:
        """Return UI-friendly diagnostics for the current calibration point."""
        if self.state != CalibrationState.RUNNING or self.current_point_index >= len(self.points):
            return {
                'running': False,
                'reason': self.state.value,
                'sample_count': 0,
                'target_samples': self.target_samples,
                'min_samples': self.min_samples,
            }

        point = self.points[self.current_point_index]
        elapsed = time.time() - self.point_start_time
        spread = point.spread
        retakes = self.retake_counts.get(self.current_point_index, 0)
        rejected = self.rejected_samples.get(self.current_point_index, 0)

        if elapsed < CALIBRATION_SETTLE_TIME:
            reason = 'settling'
        elif point.sample_count < self.min_samples:
            reason = 'not enough samples'
        elif point.avg_confidence < CALIBRATION_UI_WARN_CONFIDENCE:
            reason = 'confidence low'
        elif np.isfinite(spread) and spread > CALIBRATION_RETAKE_SPREAD and retakes < CALIBRATION_MAX_RETAKES:
            reason = 'samples unstable'
        elif np.isfinite(spread) and spread > CALIBRATION_ACCEPT_AFTER_RETAKE_SPREAD:
            reason = 'too unstable'
        elif point.sample_count < self.target_samples and elapsed < self.calibration_duration:
            reason = 'collecting'
        else:
            reason = 'ready'

        return {
            'running': True,
            'point_index': self.current_point_index,
            'total_points': len(self.points),
            'sample_count': point.sample_count,
            'target_samples': self.target_samples,
            'min_samples': self.min_samples,
            'rejected_samples': rejected,
            'avg_confidence': point.avg_confidence,
            'spread': spread,
            'retakes': retakes,
            'max_retakes': CALIBRATION_MAX_RETAKES,
            'elapsed': elapsed,
            'stable_enough': np.isfinite(spread) and spread <= CALIBRATION_STABILITY_THRESHOLD,
            'last_sample_status': self.last_sample_status,
            'reason': reason,
        }

    def _compute_transformation_matrix(self):
        """Compute 2D gaze-to-target calibration using confidence weighting."""
        gaze_points = []
        feature_points = []
        target_points = []
        weights = []

        for i, point in enumerate(self.points):
            if not self._check_point_quality(point):
                import logging
                logging.warning(
                    f'Calibration point {i} rejected: '
                    f'samples={point.sample_count}, '
                    f'spread={point.spread:.3f}, '
                    f'avg_conf={point.avg_confidence:.2f}'
                )
                continue

            avg_gaze = point.mean_position
            if avg_gaze is None:
                continue

            target_points.append(point.position)
            gaze_points.append(avg_gaze)
            feature_points.append(point.mean_feature_vector)
            weights.append(point.avg_confidence * point.sample_count)

        if len(gaze_points) >= 3:
            src_arr = np.array(target_points, dtype=np.float32)
            dst_arr = np.array(gaze_points, dtype=np.float32)
            weights_arr = np.array(weights, dtype=np.float32)
            num_points = len(dst_arr)

            degree = 2 if num_points >= 6 else 1

            feature_ready = (
                len(gaze_points) >= 6 and
                all(f is not None for f in feature_points) and
                len({len(f) for f in feature_points if f is not None}) == 1
            )

            try:
                if feature_ready:
                    design = np.array(feature_points, dtype=np.float64)
                    feature_mean = np.mean(design, axis=0)
                    feature_scale = np.std(design, axis=0)
                    feature_scale = np.where(feature_scale < 1e-6, 1.0, feature_scale)
                    feature_mean[0] = 0.0
                    feature_scale[0] = 1.0
                    design = (design - feature_mean) / feature_scale
                    model_type = 'feature_ridge'
                else:
                    design = self._build_design_matrix(dst_arr, degree)
                    feature_mean = None
                    feature_scale = None
                    model_type = 'poly2d'

                sqrt_weights = np.sqrt(weights_arr)
                weighted_design = design * sqrt_weights[:, None]
                weighted_targets = src_arr * sqrt_weights[:, None]
                coeff_x = self._solve_ridge(weighted_design, weighted_targets[:, 0])
                coeff_y = self._solve_ridge(weighted_design, weighted_targets[:, 1])
                fitted = np.column_stack([design @ coeff_x, design @ coeff_y])
                residuals = src_arr.astype(np.float64) - fitted
                point_errors = np.linalg.norm(residuals, axis=1)
                self.transformation_matrix = {
                    'type': model_type,
                    'degree': degree,
                    'coeff_x': coeff_x,
                    'coeff_y': coeff_y,
                    'feature_mean': feature_mean,
                    'feature_scale': feature_scale,
                    'raw_points': dst_arr.astype(np.float64),
                    'target_points': src_arr.astype(np.float64),
                    'feature_points': np.array(feature_points, dtype=np.float64) if feature_ready else None,
                    'residuals': residuals,
                    'point_errors': point_errors.astype(np.float64),
                    'rms_error': float(np.sqrt(np.mean(point_errors ** 2))),
                    'local_radius': 0.28 if num_points <= 5 else 0.22,
                }
            except Exception:
                self.transformation_matrix = None
        else:
            self.transformation_matrix = None

    @staticmethod
    def _build_design_matrix(points: np.ndarray, degree: int) -> np.ndarray:
        """Build 2D polynomial basis [1, x, y, x*y, x^2, y^2]."""
        x = points[:, 0]
        y = points[:, 1]
        if degree <= 1:
            return np.column_stack([np.ones_like(x), x, y])
        return np.column_stack([np.ones_like(x), x, y, x * y, x * x, y * y])

    @staticmethod
    def _solve_ridge(design: np.ndarray, target: np.ndarray) -> np.ndarray:
        """Solve calibration coefficients with light regularization."""
        reg = np.eye(design.shape[1], dtype=np.float64) * GAZE_CALIBRATION_RIDGE
        reg[0, 0] = 0.0
        lhs = design.T @ design + reg
        rhs = design.T @ target
        try:
            return np.linalg.solve(lhs, rhs)
        except np.linalg.LinAlgError:
            return np.linalg.lstsq(design, target, rcond=None)[0]

    def get_transformation_matrix(self):
        """Get computed calibration matrix."""
        return self.transformation_matrix

    def get_current_point_position(self) -> Optional[Tuple[float, float]]:
        """Get current calibration point position."""
        if self.state == CalibrationState.RUNNING and self.current_point_index < len(self.points):
            return self.points[self.current_point_index].position
        return None

    def get_progress(self) -> float:
        """Get calibration progress (0-1) based on completed points."""
        if self.state in (CalibrationState.COMPLETED, CalibrationState.FAILED):
            return 1.0
        if self.state != CalibrationState.RUNNING:
            return 0.0

        total_points = len(self.points)
        if total_points == 0:
            return 0.0

        current = self.points[self.current_point_index]
        sample_progress = min(current.sample_count / max(self.target_samples, 1), 1.0)
        return (self.current_point_index + sample_progress) / total_points

    def get_point_samples(self, point_index: int):
        """Get samples collected at a specific point."""
        if 0 <= point_index < len(self.points):
            return self.points[point_index].samples
        return []

    def get_all_samples(self) -> Dict[int, List[Tuple[float, float]]]:
        """Get all calibration samples."""
        return self.calibration_data

    def get_all_features(self) -> Dict[int, List[List[float]]]:
        """Get all calibration feature vectors."""
        return self.calibration_features

    def get_all_confidences(self) -> Dict[int, List[float]]:
        """Get all calibration confidence scores."""
        return self.calibration_confidences

    def get_calibration_quality_report(self) -> Dict:
        """Generate a quality report for the calibration."""
        report = {
            'points_completed': 0,
            'total_points': len(self.points),
            'per_point': [],
            'overall_quality': 'unknown'
        }

        for i, point in enumerate(self.points):
            point_info = {
                'index': i,
                'target_position': point.position,
                'sample_count': point.sample_count,
                'avg_confidence': point.avg_confidence,
                'spread': point.spread,
                'mean_position': point.mean_position,
                'quality': 'good' if point.sample_count >= self.min_samples and
                                      point.spread <= CALIBRATION_RETAKE_SPREAD and
                                      point.avg_confidence >= CALIBRATION_MIN_CONFIDENCE else 'poor'
            }
            report['per_point'].append(point_info)
            if point_info['quality'] == 'good' and point.sample_count > 0:
                report['points_completed'] += 1

        completed_ratio = report['points_completed'] / len(self.points) if self.points else 0
        if completed_ratio >= 0.8:
            report['overall_quality'] = 'good'
        elif completed_ratio >= 0.5:
            report['overall_quality'] = 'acceptable'
        else:
            report['overall_quality'] = 'poor'

        return report

    def reset(self):
        """Reset calibration state."""
        self.state = CalibrationState.IDLE
        self.current_point_index = 0
        self.calibration_data = {}
        self.calibration_features = {}
        self.calibration_confidences = {}
        self.retake_counts = {}
        self.last_retake_message = None
        self.last_sample_status = "idle"
        self.rejected_samples = {}
        self.transformation_matrix = None

    def is_running(self) -> bool:
        """Check if calibration is running."""
        return self.state == CalibrationState.RUNNING

    def is_completed(self) -> bool:
        """Check if calibration is completed."""
        return self.state == CalibrationState.COMPLETED

    def is_failed(self) -> bool:
        """Check if calibration failed."""
        return self.state == CalibrationState.FAILED

    def get_state(self) -> CalibrationState:
        """Get current calibration state."""
        return self.state
