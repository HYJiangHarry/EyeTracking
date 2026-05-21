"""
Face and eye detection using MediaPipe
"""

import cv2
import mediapipe as mp
import numpy as np
from typing import Optional, Tuple, List, Dict
from dataclasses import dataclass, field
import logging

logger = logging.getLogger(__name__)


@dataclass
class GazeIndicatorState:
    """Tracks gaze indicator overlay state for real-time display"""
    history_positions: List[Tuple[int, int]] = field(default_factory=list)
    last_draw_pos: Optional[Tuple[int, int]] = None
    is_blinking: bool = False
    blink_counter: int = 0
    eyes_closed_frames: int = 0


@dataclass
class EyeLandmarks:
    """Container for eye landmark data"""
    left_iris: Tuple[float, float]
    right_iris: Tuple[float, float]
    left_eye_points: List[Tuple[float, float]]
    right_eye_points: List[Tuple[float, float]]
    left_ear: float
    right_ear: float
    confidence: float
    nose_tip: Tuple[float, float]
    face_center: Tuple[float, float]
    face_width: float
    left_eye_open: bool
    right_eye_open: bool
    is_blinking: bool = False
    left_iris_center: Optional[Tuple[float, float]] = None
    right_iris_center: Optional[Tuple[float, float]] = None


class FaceDetector:
    """Face and eye detection using MediaPipe Face Mesh"""

    # Precise eye boundary indices (MediaPipe Face Mesh)
    LEFT_EYE_INDICES = [33, 159, 158, 133, 153, 144, 362, 381, 385, 388, 387, 263, 466, 373, 380, 374]
    RIGHT_EYE_INDICES = [263, 386, 385, 362, 373, 374, 33, 246, 161, 160, 159, 158, 157, 173, 133, 153]

    # Iris landmark indices. Keep these paired with the eye-boundary groups above:
    # 33/133 eye uses iris 468-472, 362/263 eye uses iris 473-477.
    LEFT_IRIS_INDEX = 468
    RIGHT_IRIS_INDEX = 473

    # Additional iris boundary points for refined center calculation
    LEFT_IRIS_BOUNDARY = [469, 470, 471, 472]
    RIGHT_IRIS_BOUNDARY = [474, 475, 476, 477]

    # Facial feature indices
    NOSE_TIP_INDEX = 1
    FOREHEAD_INDEX = 10
    CHIN_INDEX = 152
    LEFT_CHEEK_INDEX = 234
    RIGHT_CHEEK_INDEX = 454

    def __init__(self, min_detection_confidence: float = 0.5, min_tracking_confidence: float = 0.5):
        from config import BLINK_EAR_THRESHOLD
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
            refine_landmarks=True
        )
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
        self.EAR_THRESHOLD = BLINK_EAR_THRESHOLD
        self.indicator_state = GazeIndicatorState()

    def detect(self, frame: np.ndarray) -> Optional[EyeLandmarks]:
        """
        Detect face and eye landmarks in frame

        Args:
            frame: RGB image frame

        Returns:
            EyeLandmarks object or None if no face detected
        """
        if frame is None or frame.size == 0:
            return None

        h, w = frame.shape[:2]
        results = self.face_mesh.process(frame)

        if not results.multi_face_landmarks:
            self.indicator_state.eyes_closed_frames = 0
            return None

        landmarks = results.multi_face_landmarks[0].landmark

        try:
            # Refined iris center using contour boundary points
            left_iris = self._get_refined_iris_center(landmarks, self.LEFT_IRIS_BOUNDARY, w, h)
            right_iris = self._get_refined_iris_center(landmarks, self.RIGHT_IRIS_BOUNDARY, w, h)

            left_eye_points = self._get_eye_points(landmarks, self.LEFT_EYE_INDICES, w, h)
            right_eye_points = self._get_eye_points(landmarks, self.RIGHT_EYE_INDICES, w, h)

            left_ear = self._calculate_ear(left_eye_points)
            right_ear = self._calculate_ear(right_eye_points)

            # Blink detection
            is_blinking = self._detect_blink(left_ear, right_ear)

            nose_tip = (landmarks[self.NOSE_TIP_INDEX].x * w, landmarks[self.NOSE_TIP_INDEX].y * h)
            forehead = (landmarks[self.FOREHEAD_INDEX].x * w, landmarks[self.FOREHEAD_INDEX].y * h)
            chin = (landmarks[self.CHIN_INDEX].x * w, landmarks[self.CHIN_INDEX].y * h)
            left_cheek = (landmarks[self.LEFT_CHEEK_INDEX].x * w, landmarks[self.LEFT_CHEEK_INDEX].y * h)
            right_cheek = (landmarks[self.RIGHT_CHEEK_INDEX].x * w, landmarks[self.RIGHT_CHEEK_INDEX].y * h)

            # Improved face center: weighted average favoring nose
            face_center = (
                (nose_tip[0] * 3 + forehead[0] + chin[0] + left_cheek[0] + right_cheek[0]) / 7,
                (nose_tip[1] * 3 + forehead[1] + chin[1] + left_cheek[1] + right_cheek[1]) / 7
            )
            face_width = np.sqrt((right_cheek[0] - left_cheek[0])**2 + (right_cheek[1] - left_cheek[1])**2)

            # Eye openness state
            left_eye_open = left_ear >= self.EAR_THRESHOLD
            right_eye_open = right_ear >= self.EAR_THRESHOLD

            # Confidence: combine EAR-based and iris detection quality
            confidence = self._calculate_confidence(left_ear, right_ear, left_iris, right_iris)

            return EyeLandmarks(
                left_iris=left_iris,
                right_iris=right_iris,
                left_eye_points=left_eye_points,
                right_eye_points=right_eye_points,
                left_ear=left_ear,
                right_ear=right_ear,
                confidence=confidence,
                nose_tip=nose_tip,
                face_center=face_center,
                face_width=face_width,
                left_eye_open=left_eye_open,
                right_eye_open=right_eye_open,
                is_blinking=is_blinking,
                left_iris_center=self._get_iris_center(landmarks, self.LEFT_IRIS_INDEX, w, h),
                right_iris_center=self._get_iris_center(landmarks, self.RIGHT_IRIS_INDEX, w, h),
            )
        except Exception as e:
            logger.warning(f"detect() failed: {e}")
            return None

    def _get_refined_iris_center(self, landmarks, boundary_indices, w: int, h: int) -> Tuple[float, float]:
        """
        Calculate refined iris center using boundary contour points.
        Uses centroid of iris boundary for sub-pixel accuracy.
        """
        if len(boundary_indices) == 0:
            return (0.0, 0.0)

        boundary_points = []
        for idx in boundary_indices:
            if idx < len(landmarks):
                lm = landmarks[idx]
                boundary_points.append((lm.x * w, lm.y * h))

        if not boundary_points:
            return (0.0, 0.0)

        # Use contour centroid for more accurate center
        pts = np.array(boundary_points, dtype=np.float32)

        # Method 1: Moments-based centroid (most accurate for irregular shapes)
        moments = cv2.moments(pts)
        if moments['m00'] != 0:
            cx = moments['m10'] / moments['m00']
            cy = moments['m01'] / moments['m00']
            return (cx, cy)

        # Fallback: simple average
        return (
            np.mean([p[0] for p in boundary_points]),
            np.mean([p[1] for p in boundary_points])
        )

    def _get_iris_center(self, landmarks, iris_index: int, w: int, h: int) -> Tuple[float, float]:
        """Calculate iris center from single landmark"""
        iris = landmarks[iris_index]
        return (iris.x * w, iris.y * h)

    def _get_eye_points(self, landmarks, indices: List[int], w: int, h: int) -> List[Tuple[float, float]]:
        """Extract eye boundary points"""
        return [(landmarks[i].x * w, landmarks[i].y * h) for i in indices if i < len(landmarks)]

    def _calculate_ear(self, eye_points: List[Tuple[float, float]]) -> float:
        """
        Calculate Eye Aspect Ratio (EAR)

        EAR = (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)
        """
        if len(eye_points) < 6:
            return 0.0

        p1, p2, p3, p4, p5, p6 = eye_points[0], eye_points[1], eye_points[2], eye_points[3], eye_points[4], eye_points[5]

        vert1 = np.sqrt((p2[0] - p6[0])**2 + (p2[1] - p6[1])**2)
        vert2 = np.sqrt((p3[0] - p5[0])**2 + (p3[1] - p5[1])**2)
        hori = np.sqrt((p1[0] - p4[0])**2 + (p1[1] - p4[1])**2)

        if hori == 0:
            return 0.0

        ear = (vert1 + vert2) / (2 * hori)
        return ear

    def _detect_blink(self, left_ear: float, right_ear: float) -> bool:
        """Detect blink based on consecutive low EAR frames"""
        from config import BLINK_EAR_THRESHOLD, BLINK_CONSEC_FRAMES

        current_blinking = (left_ear < BLINK_EAR_THRESHOLD) and (right_ear < BLINK_EAR_THRESHOLD)

        if current_blinking:
            self.indicator_state.eyes_closed_frames += 1
        else:
            self.indicator_state.eyes_closed_frames = 0
            self.indicator_state.is_blinking = False

        # Register blink when eyes have been closed for enough frames
        if self.indicator_state.eyes_closed_frames >= BLINK_CONSEC_FRAMES:
            self.indicator_state.is_blinking = True

        return self.indicator_state.is_blinking

    def _calculate_confidence(self, left_ear: float, right_ear: float,
                              left_iris: Tuple, right_iris: Tuple) -> float:
        """
        Calculate detection confidence based on EAR and iris position validity.

        Enhanced with iris boundary consistency check.
        """
        from config import EYE_AR_LOW, EYE_AR_HIGH

        avg_ear = (left_ear + right_ear) / 2

        # EAR-based base confidence
        if avg_ear < 0.1:
            ear_confidence = 0.0
        elif avg_ear > 0.35:
            ear_confidence = 1.0
        else:
            ear_confidence = (avg_ear - 0.1) / 0.25

        # Ensure minimum confidence when eyes are open
        if avg_ear >= self.EAR_THRESHOLD:
            ear_confidence = max(ear_confidence, 0.4)

        # Iris validity check - penalize only if iris was not detected (0,0)
        iris_validity = 1.0
        if left_iris[0] == 0 and left_iris[1] == 0:
            iris_validity *= 0.5
        if right_iris[0] == 0 and right_iris[1] == 0:
            iris_validity *= 0.5

        final_confidence = ear_confidence * iris_validity
        return float(np.clip(final_confidence, 0.0, 1.0))

    def draw_eye_landmarks(self, frame: np.ndarray, eye_landmarks: EyeLandmarks,
                           show_gaze: bool = True, gaze_point: Optional[Tuple[float, float]] = None,
                           image_size: Optional[Tuple[int, int]] = None) -> np.ndarray:
        """
        Draw eye landmarks on frame for visualization

        Args:
            frame: Input BGR frame
            eye_landmarks: Detected eye landmarks
            show_gaze: Whether to draw gaze indicator
            gaze_point: Normalized gaze point (x, y) on screen
            image_size: Target image size (width, height) the gaze maps to

        Returns:
            Annotated frame
        """
        if frame is None or frame.size == 0:
            return frame

        result = frame.copy()
        frame_h, frame_w = result.shape[:2]

        try:
            # Draw left eye boundary
            for i, point in enumerate(eye_landmarks.left_eye_points):
                px, py = int(point[0]), int(point[1])
                if 0 <= px < frame_w and 0 <= py < frame_h:
                    color = (0, 255, 0) if eye_landmarks.left_eye_open else (0, 0, 255)
                    cv2.circle(result, (px, py), 2, color, -1)

            # Draw right eye boundary
            for i, point in enumerate(eye_landmarks.right_eye_points):
                px, py = int(point[0]), int(point[1])
                if 0 <= px < frame_w and 0 <= py < frame_h:
                    color = (0, 255, 0) if eye_landmarks.right_eye_open else (0, 0, 255)
                    cv2.circle(result, (px, py), 2, color, -1)

            # Draw left iris center (raw detection)
            lx, ly = int(eye_landmarks.left_iris[0]), int(eye_landmarks.left_iris[1])
            if 0 <= lx < frame_w and 0 <= ly < frame_h:
                color = (0, 255, 255) if eye_landmarks.left_eye_open else (128, 128, 128)
                cv2.circle(result, (lx, ly), 4, color, -1)

            # Draw right iris center (raw detection)
            rx, ry = int(eye_landmarks.right_iris[0]), int(eye_landmarks.right_iris[1])
            if 0 <= rx < frame_w and 0 <= ry < frame_h:
                color = (0, 255, 255) if eye_landmarks.right_eye_open else (128, 128, 128)
                cv2.circle(result, (rx, ry), 4, color, -1)

            # Highlight refined iris centers (bright dot inside iris)
            if eye_landmarks.left_iris_center:
                lix, liy = int(eye_landmarks.left_iris_center[0]), int(eye_landmarks.left_iris_center[1])
                if 0 <= lix < frame_w and 0 <= liy < frame_h:
                    cv2.circle(result, (lix, liy), 2, (0, 255, 255), -1)

            if eye_landmarks.right_iris_center:
                rix, riy = int(eye_landmarks.right_iris_center[0]), int(eye_landmarks.right_iris_center[1])
                if 0 <= rix < frame_w and 0 <= riy < frame_h:
                    cv2.circle(result, (rix, riy), 2, (0, 255, 255), -1)

            # Draw blink indicator
            if eye_landmarks.is_blinking:
                cv2.putText(result, "BLINK", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)

            # Draw gaze indicator on the frame when gaze tracking is active
            if show_gaze and gaze_point is not None and image_size is not None:
                result = self._draw_gaze_indicator(result, gaze_point, image_size)

        except Exception as e:
            logger.warning(f"draw_eye_landmarks error: {e}")

        return result

    def _draw_gaze_indicator(self, frame: np.ndarray, gaze_point: Tuple[float, float],
                             image_size: Tuple[int, int]) -> np.ndarray:
        """
        Draw gaze indicator showing where the user is looking on the image.

        Draws crosshair + dot at the gaze position, mapped from normalized
        gaze coordinates to the image's pixel space.

        Args:
            frame: BGR frame to draw on
            gaze_point: Normalized gaze coordinates (x, y) in [0,1]
            image_size: Target image size (width, height) the gaze maps to

        Returns:
            Frame with gaze indicator drawn
        """
        from config import GAZE_INDICATOR_RADIUS, GAZE_INDICATOR_COLOR
        from config import GAZE_INDICATOR_THICKNESS, GAZE_INDICATOR_CROSSHAIR_LEN

        img_w, img_h = image_size
        gx = int(np.clip(gaze_point[0], 0, 1) * img_w)
        gy = int(np.clip(gaze_point[1], 0, 1) * img_h)

        # Ensure within frame bounds
        if not (0 <= gx < frame.shape[1] and 0 <= gy < frame.shape[0]):
            return frame

        # Draw crosshair
        cv2.line(frame,
                 (gx - GAZE_INDICATOR_CROSSHAIR_LEN, gy),
                 (gx + GAZE_INDICATOR_CROSSHAIR_LEN, gy),
                 GAZE_INDICATOR_COLOR, 1, cv2.LINE_AA)
        cv2.line(frame,
                 (gx, gy - GAZE_INDICATOR_CROSSHAIR_LEN),
                 (gx, gy + GAZE_INDICATOR_CROSSHAIR_LEN),
                 GAZE_INDICATOR_COLOR, 1, cv2.LINE_AA)

        # Draw outer ring
        cv2.circle(frame, (gx, gy), GAZE_INDICATOR_RADIUS, GAZE_INDICATOR_COLOR, GAZE_INDICATOR_THICKNESS)

        # Draw inner filled dot
        inner_radius = max(GAZE_INDICATOR_RADIUS // 3, 2)
        cv2.circle(frame, (gx, gy), inner_radius, (0, 255, 255), -1)

        return frame

    def draw_gaze_trail(self, frame: np.ndarray, image_size: Tuple[int, int]) -> np.ndarray:
        """
        Draw gaze history trail showing recent gaze positions on the frame.

        Args:
            frame: BGR frame
            image_size: Target image size (width, height)

        Returns:
            Frame with gaze trail drawn
        """
        from config import GAZE_INDICATOR_HISTORY_DOTS, GAZE_INDICATOR_HISTORY_ALPHA

        if not self.indicator_state.history_positions:
            return frame

        positions = self.indicator_state.history_positions
        num_positions = len(positions)

        for i, (px, py) in enumerate(positions):
            # Fade older positions
            alpha = (i + 1) / num_positions * GAZE_INDICATOR_HISTORY_ALPHA
            radius = max(2, int(GAZE_INDICATOR_RADIUS * (i + 1) / num_positions * 0.5))
            if radius <= 0:
                radius = 1
            color = (0, 0, int(255 * alpha * 2))
            cv2.circle(frame, (px, py), radius, color, -1)

            if i > 0:
                prev_px, prev_py = positions[i - 1]
                cv2.line(frame, (prev_px, prev_py), (px, py),
                         (0, int(128 * alpha), int(255 * alpha)), 1, cv2.LINE_AA)

        return frame

    def record_gaze_position(self, gaze_x: float, gaze_y: float, image_size: Tuple[int, int]):
        """Record a gaze position for trail visualization"""
        from config import GAZE_INDICATOR_HISTORY_DOTS

        img_w, img_h = image_size
        px = int(np.clip(gaze_x, 0, 1) * img_w)
        py = int(np.clip(gaze_y, 0, 1) * img_h)

        self.indicator_state.history_positions.append((px, py))

        # Keep only recent positions
        if len(self.indicator_state.history_positions) > GAZE_INDICATOR_HISTORY_DOTS:
            self.indicator_state.history_positions.pop(0)

    def clear_gaze_trail(self):
        """Clear gaze history trail"""
        self.indicator_state.history_positions.clear()

    def release(self):
        """Release resources"""
        self.face_mesh.close()
