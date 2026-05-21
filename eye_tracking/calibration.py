"""
Calibration system for eye tracking

Provides calibration point display, data collection, and transformation matrix calculation.
Enhanced with better sample quality control and progressive calibration feedback.
"""

import time
import numpy as np
from typing import List, Tuple, Dict, Optional
from enum import Enum
from config import CALIBRATION_MIN_SAMPLES, CALIBRATION_ACCEPT_ERROR, CALIBRATION_DURATION

CALIBRATION_SETTLE_TIME = 0.25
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
        self.confidences: List[float] = []
        self.sample_count = 0

    def add_sample(self, x: float, y: float, confidence: float):
        """Add a gaze sample with confidence score."""
        self.samples.append((x, y))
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
        self.calibration_data: Dict[int, List[Tuple[float, float]]] = {}
        self.calibration_confidences: Dict[int, List[float]] = {}
        self.transformation_matrix: Optional[np.ndarray] = None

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
        self.calibration_confidences = {}
        for i, _ in enumerate(self.points):
            self.calibration_data[i] = []
            self.calibration_confidences[i] = []
            self.points[i].samples = []
            self.points[i].confidences = []
            self.points[i].sample_count = 0
        self.transformation_matrix = None

    def add_sample(self, gaze_x: float, gaze_y: float, confidence: float, stable: bool = True):
        """
        Add a gaze sample at current calibration point.
        Calibration only accepts stable, reasonably confident samples.
        """
        if self.state != CalibrationState.RUNNING:
            return
        if time.time() - self.point_start_time < CALIBRATION_SETTLE_TIME:
            return
        if not stable or confidence < CALIBRATION_MIN_CONFIDENCE:
            return

        idx = self.current_point_index
        self.points[idx].add_sample(gaze_x, gaze_y, confidence)
        self.calibration_data[idx].append((gaze_x, gaze_y))
        self.calibration_confidences[idx].append(confidence)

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
        """Deprecated: kept for backward compatibility. Use confirm_point() instead."""
        return self.confirm_point()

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
        return True

    def _compute_transformation_matrix(self):
        """Compute 2D gaze-to-target calibration using confidence weighting."""
        gaze_points = []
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
            weights.append(point.avg_confidence * point.sample_count)

        if len(gaze_points) >= 3:
            src_arr = np.array(target_points, dtype=np.float32)
            dst_arr = np.array(gaze_points, dtype=np.float32)
            weights_arr = np.array(weights, dtype=np.float32)
            num_points = len(dst_arr)

            degree = 2 if num_points >= 6 else 1

            try:
                design = self._build_design_matrix(dst_arr, degree)
                sqrt_weights = np.sqrt(weights_arr)
                weighted_design = design * sqrt_weights[:, None]
                weighted_targets = src_arr * sqrt_weights[:, None]
                coeff_x = np.linalg.lstsq(weighted_design, weighted_targets[:, 0], rcond=None)[0]
                coeff_y = np.linalg.lstsq(weighted_design, weighted_targets[:, 1], rcond=None)[0]
                self.transformation_matrix = {
                    'type': 'poly2d',
                    'degree': degree,
                    'coeff_x': coeff_x,
                    'coeff_y': coeff_y,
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
        return self.current_point_index / total_points

    def get_point_samples(self, point_index: int):
        """Get samples collected at a specific point."""
        if 0 <= point_index < len(self.points):
            return self.points[point_index].samples
        return []

    def get_all_samples(self) -> Dict[int, List[Tuple[float, float]]]:
        """Get all calibration samples."""
        return self.calibration_data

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
                                      point.spread <= 0.12 and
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
        self.calibration_confidences = {}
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
