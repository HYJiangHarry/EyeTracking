"""
Main application - PyQt5 GUI for Eye Tracking with Real-time Gaze Overlay

Provides:
- Real-time webcam feed with eye landmark visualization
- Real-time gaze position indicator overlaid on the loaded image
- Calibration (5-point / 9-point)
- Recording mode with gaze tracking data logging
- Heatmap generation from recorded gaze data
"""

import sys
import os
import time
import cv2
import numpy as np
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QComboBox, QFileDialog, QMessageBox,
    QGroupBox, QStatusBar, QProgressBar, QTextEdit, QDialog, QSizePolicy,
    QCheckBox, QFrame, QScrollArea
)
from PyQt5.QtCore import QTimer, Qt, QRect
from PyQt5.QtGui import QImage, QPixmap, QFont, QPainter, QPen, QColor, QBrush

from eye_tracking.camera import Camera
from eye_tracking.detector import FaceDetector
from eye_tracking.gaze_estimator import GazeEstimator, GazePoint
from eye_tracking.calibration import CalibrationSystem, CalibrationState
from eye_tracking.data_logger import DataLogger
from eye_tracking.heatmap_generator import HeatmapGenerator
from config import (
    OUTPUT_DIR,
    TARGET_FPS, CAMERA_WIDTH, CAMERA_HEIGHT, CAMERA_BUFF_SIZE,
    CAMERA_BACKEND, CAMERA_MIRROR,
    CALIBRATION_VALIDATION_WARN_ERROR,
    VALIDATION_POINTS, VALIDATION_DURATION, VALIDATION_MIN_SAMPLES,
    GAZE_INDICATOR_HISTORY_DOTS, GAZE_CONFIDENCE_THRESHOLD,
    DISPLAY_MAX_W, DISPLAY_MAX_H,
)


class EyeTrackingWindow(QMainWindow):
    """Main application window for eye tracking with real-time overlay."""

    def __init__(self):
        super().__init__()

        # Core modules
        self.camera = None
        self.detector = None
        self.gaze_estimator = None
        self.calibration = None
        self.data_logger = None
        self.heatmap_generator = None

        # Image state
        self.current_image_path = None
        self.current_image = None
        self.current_image_size = None
        self.image_display_rect = QRect()

        # Application state
        self.is_recording = False
        self.is_calibrating = False
        self.is_validating = False
        self.is_fullscreen = False
        self.show_gaze = False
        self.show_gaze_before_calibration = False
        self.show_landmarks = True
        self.show_heatmap_overlay = False

        # Gaze tracking state
        self.last_gaze_point = GazePoint(0.5, 0.5, 0.0, time.time())
        self.gaze_history: list = []  # List of (x, y) normalized coords
        self.on_image_count = 0
        self.off_image_count = 0

        # Timer for frame updates
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)

        # FPS tracking
        self.frame_count = 0
        self.last_fps_time = time.time()
        self.current_fps = 0.0

        # Performance tracking
        self.processing_times = []

        # Recording stats for logging
        self.recording_stats = None
        self.validation_points = VALIDATION_POINTS
        self.validation_index = 0
        self.validation_start_time = 0.0
        self.validation_samples = []
        self.validation_results = []
        self.pending_calibration_error = None

        # Initialize modules
        self.init_modules()
        self.init_ui()

        # Start timer
        self.timer.start(max(1, int(1000 / TARGET_FPS)))

    def init_modules(self):
        """Initialize all tracking modules."""
        self.camera = Camera(
            camera_index=0,
            width=CAMERA_WIDTH,
            height=CAMERA_HEIGHT,
            buffer_size=CAMERA_BUFF_SIZE,
            target_fps=TARGET_FPS,
            backend=CAMERA_BACKEND,
            mirror=CAMERA_MIRROR
        )
        self.detector = FaceDetector()
        self.gaze_estimator = GazeEstimator(
            estimator_type='geometric',
            frame_size=(CAMERA_WIDTH, CAMERA_HEIGHT)
        )
        self.calibration = CalibrationSystem(calibration_type='5')
        self.data_logger = DataLogger(OUTPUT_DIR)
        self.heatmap_generator = HeatmapGenerator(OUTPUT_DIR)

    def init_ui(self):
        """Initialize the user interface."""
        self.setWindowTitle('Eye Tracking - Real-time Gaze Overlay')
        self.setGeometry(100, 100, 1500, 950)

        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout()
        main_layout.setContentsMargins(0, 0, 0, 0)
        central_widget.setLayout(main_layout)

        # --- Left panel: Image/camera display ---
        left_panel = QWidget()
        left_layout = QVBoxLayout()
        left_layout.setContentsMargins(5, 5, 5, 5)
        left_panel.setLayout(left_layout)
        main_layout.addWidget(left_panel, 7)

        # Image display label
        self.image_label = QLabel('Load an image to begin')
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setStyleSheet(self._image_label_style())
        self.image_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.image_label.setMinimumSize(400, 300)
        left_layout.addWidget(self.image_label)

        # Calibration progress bar
        self.calibration_progress = QProgressBar()
        self.calibration_progress.setMinimum(0)
        self.calibration_progress.setMaximum(100)
        self.calibration_progress.setValue(0)
        self.calibration_progress.setTextVisible(True)
        self.calibration_progress.setFormat("Calibration: %p%")
        self.calibration_progress.setVisible(False)
        self.calibration_progress.setStyleSheet('''
            QProgressBar { border: 1px solid #4a90d9; border-radius: 3px; text-align: center; color: white; }
            QProgressBar::chunk { background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #4a90d9, stop:1 #7b68ee); }
        ''')
        left_layout.addWidget(self.calibration_progress)

        # --- Webcam preview dialog ---
        self.webcam_window = QDialog(self, Qt.WindowStaysOnTopHint)
        self.webcam_window.setWindowTitle('Webcam Preview')
        self.webcam_window.resize(480, 360)
        webcam_layout = QVBoxLayout()
        self.webcam_window.setLayout(webcam_layout)

        self.webcam_label = QLabel('Webcam Preview')
        self.webcam_label.setAlignment(Qt.AlignCenter)
        self.webcam_label.setMinimumSize(480, 360)
        self.webcam_label.setStyleSheet('border: 2px solid #333; background: #000;')
        webcam_layout.addWidget(self.webcam_label)

        # --- Controls panel (right side) with scroll ---
        right_panel = QWidget()
        right_layout = QVBoxLayout()
        right_panel.setMinimumWidth(220)
        right_panel.setMaximumWidth(280)
        right_panel.setLayout(right_layout)

        scroll_area = QScrollArea()
        scroll_area.setWidget(right_panel)
        scroll_area.setWidgetResizable(True)
        scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll_area.setMinimumWidth(220)
        scroll_area.setMaximumWidth(280)
        main_layout.addWidget(scroll_area, 2)

        # Image controls
        image_group = QGroupBox('🖼 Image')
        image_layout = QVBoxLayout()
        image_group.setLayout(image_layout)
        right_layout.addWidget(image_group)

        self.btn_load_image = QPushButton('📁 Load Image')
        self.btn_load_image.clicked.connect(self.load_image)
        self.btn_load_image.setStyleSheet(self._btn_style())
        image_layout.addWidget(self.btn_load_image)

        self.btn_fullscreen = QPushButton('🖥 Fullscreen')
        self.btn_fullscreen.clicked.connect(self.toggle_fullscreen)
        self.btn_fullscreen.setEnabled(False)
        self.btn_fullscreen.setStyleSheet(self._btn_style())
        image_layout.addWidget(self.btn_fullscreen)

        # Webcam controls
        cam_group = QGroupBox('📷 Webcam')
        cam_layout = QVBoxLayout()
        cam_group.setLayout(cam_layout)
        right_layout.addWidget(cam_group)

        self.btn_open_webcam = QPushButton('🎥 Open Webcam')
        self.btn_open_webcam.clicked.connect(self.open_webcam_window)
        self.btn_open_webcam.setStyleSheet(self._btn_style())
        cam_layout.addWidget(self.btn_open_webcam)

        self.btn_close_webcam = QPushButton('❌ Close Webcam')
        self.btn_close_webcam.clicked.connect(self.close_webcam_window)
        self.btn_close_webcam.setStyleSheet(self._btn_style())
        self.btn_close_webcam.setEnabled(False)
        cam_layout.addWidget(self.btn_close_webcam)

        # Display toggles
        display_group = QGroupBox('👁 Display')
        display_layout = QVBoxLayout()
        display_group.setLayout(display_layout)
        right_layout.addWidget(display_group)

        self.cb_show_gaze = QCheckBox('Show Gaze Point')
        self.cb_show_gaze.setChecked(False)
        self.cb_show_gaze.stateChanged.connect(self.toggle_show_gaze)
        display_layout.addWidget(self.cb_show_gaze)

        self.cb_show_landmarks = QCheckBox('Show Eye Landmarks')
        self.cb_show_landmarks.setChecked(True)
        self.cb_show_landmarks.stateChanged.connect(self.toggle_show_landmarks)
        display_layout.addWidget(self.cb_show_landmarks)

        self.cb_show_heatmap = QCheckBox('Show Heatmap Overlay')
        self.cb_show_heatmap.stateChanged.connect(self.toggle_show_heatmap)
        display_layout.addWidget(self.cb_show_heatmap)

        self.cb_webcam_during_recording = QCheckBox('Show Webcam During Recording')
        self.cb_webcam_during_recording.setChecked(False)
        display_layout.addWidget(self.cb_webcam_during_recording)

        # Calibration controls
        cal_group = QGroupBox('🎯 Calibration')
        cal_layout = QVBoxLayout()
        cal_group.setLayout(cal_layout)
        right_layout.addWidget(cal_group)

        self.combo_calibration = QComboBox()
        self.combo_calibration.addItems(['5-point', '9-point', '13-point'])
        self.combo_calibration.setCurrentIndex(2)
        cal_layout.addWidget(QLabel('Calibration Type:'))
        cal_layout.addWidget(self.combo_calibration)

        self.btn_start_calibration = QPushButton('▶ Start Calibration')
        self.btn_start_calibration.clicked.connect(self.start_calibration)
        self.btn_start_calibration.setEnabled(False)
        self.btn_start_calibration.setStyleSheet(self._btn_style_primary())
        cal_layout.addWidget(self.btn_start_calibration)

        self.btn_cancel_calibration = QPushButton('✖ Cancel Calibration')
        self.btn_cancel_calibration.clicked.connect(self.cancel_calibration)
        self.btn_cancel_calibration.setEnabled(False)
        self.btn_cancel_calibration.setStyleSheet(self._btn_style_danger())
        cal_layout.addWidget(self.btn_cancel_calibration)

        manual_cal_layout = QHBoxLayout()
        self.btn_accept_calibration_point = QPushButton('Accept Point')
        self.btn_accept_calibration_point.clicked.connect(self.accept_calibration_point)
        self.btn_accept_calibration_point.setEnabled(False)
        self.btn_accept_calibration_point.setStyleSheet(self._btn_style())
        manual_cal_layout.addWidget(self.btn_accept_calibration_point)

        self.btn_retake_calibration_point = QPushButton('Restart Point')
        self.btn_retake_calibration_point.clicked.connect(self.retake_calibration_point)
        self.btn_retake_calibration_point.setEnabled(False)
        self.btn_retake_calibration_point.setStyleSheet(self._btn_style())
        manual_cal_layout.addWidget(self.btn_retake_calibration_point)
        cal_layout.addLayout(manual_cal_layout)

        self.calibration_diag_label = QLabel('Calibration: idle')
        self.calibration_diag_label.setWordWrap(True)
        self.calibration_diag_label.setStyleSheet('color: #f1c40f; font-size: 10px;')
        cal_layout.addWidget(self.calibration_diag_label)

        # Recording controls
        rec_group = QGroupBox('⏺ Recording')
        rec_layout = QVBoxLayout()
        rec_group.setLayout(rec_layout)
        right_layout.addWidget(rec_group)

        self.btn_start_recording = QPushButton('⏺ Start Recording')
        self.btn_start_recording.clicked.connect(self.start_recording)
        self.btn_start_recording.setEnabled(False)
        self.btn_start_recording.setStyleSheet(self._btn_style_primary())
        rec_layout.addWidget(self.btn_start_recording)

        self.btn_stop_recording = QPushButton('⏹ Stop Recording')
        self.btn_stop_recording.clicked.connect(self.stop_recording)
        self.btn_stop_recording.setEnabled(False)
        self.btn_stop_recording.setStyleSheet(self._btn_style())
        rec_layout.addWidget(self.btn_stop_recording)

        self.btn_generate_heatmap = QPushButton('🔥 Generate Heatmap')
        self.btn_generate_heatmap.clicked.connect(self.generate_heatmap)
        self.btn_generate_heatmap.setEnabled(False)
        self.btn_generate_heatmap.setStyleSheet(self._btn_style())
        rec_layout.addWidget(self.btn_generate_heatmap)

        # Camera selector
        cam_sel_group = QGroupBox('📐 Camera')
        cam_sel_layout = QVBoxLayout()
        cam_sel_group.setLayout(cam_sel_layout)
        right_layout.addWidget(cam_sel_group)

        self.combo_camera = QComboBox()
        self.combo_camera.addItem('Camera 0', 0)
        self.combo_camera.currentIndexChanged.connect(self.change_camera)
        cam_sel_layout.addWidget(QLabel('Select Camera:'))
        cam_sel_layout.addWidget(self.combo_camera)

        # Status bar
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage('Ready — Load an image to begin')

        # Real-time info display
        info_frame = QFrame()
        info_frame.setFrameStyle(QFrame.StyledPanel | QFrame.Sunken)
        info_layout = QHBoxLayout()
        info_frame.setLayout(info_layout)

        font = QFont('Courier', 10)
        self.fps_label = QLabel('FPS: --')
        self.fps_label.setFont(font)
        self.gaze_label = QLabel('Gaze: (--, --)')
        self.gaze_label.setFont(font)
        self.confidence_label = QLabel('Conf: --')
        self.confidence_label.setFont(font)
        self.blink_label = QLabel('Blink: --')
        self.blink_label.setFont(font)
        self.on_image_label = QLabel('On-Image: --')
        self.on_image_label.setFont(font)
        self.debug_gaze_label = QLabel('Raw: --')
        self.debug_gaze_label.setFont(font)

        info_layout.addWidget(self.fps_label)
        info_layout.addWidget(self.gaze_label)
        info_layout.addWidget(self.confidence_label)
        info_layout.addWidget(self.blink_label)
        info_layout.addWidget(self.on_image_label)
        info_layout.addWidget(self.debug_gaze_label)

        right_layout.addWidget(info_frame)

        # Log output
        log_group = QGroupBox('📋 Log')
        log_layout = QVBoxLayout()
        log_group.setLayout(log_layout)
        right_layout.addWidget(log_group)

        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setMaximumHeight(180)
        self.log_text.setStyleSheet('background: #1a1a2e; color: #4a90d9; font-size: 10px;')
        log_layout.addWidget(self.log_text)

        right_layout.addStretch()

        self.log('Application initialized.')
        self.log(
            f'Camera target: {CAMERA_WIDTH}x{CAMERA_HEIGHT} @ {TARGET_FPS}fps '
            f'backend={CAMERA_BACKEND} mirror={CAMERA_MIRROR}'
        )

    def _btn_style(self) -> str:
        return '''
            QPushButton {
                background-color: #2d3436; color: #dfe6e9;
                border: 1px solid #636e72; border-radius: 5px;
                padding: 8px; font-size: 12px;
            }
            QPushButton:hover { background-color: #636e72; }
            QPushButton:disabled { background-color: #1a1a2e; color: #555; }
        '''

    def _btn_style_primary(self) -> str:
        return '''
            QPushButton {
                background-color: #0984e3; color: white;
                border: none; border-radius: 5px;
                padding: 8px; font-size: 12px; font-weight: bold;
            }
            QPushButton:hover { background-color: #74b9ff; }
            QPushButton:disabled { background-color: #1a1a2e; color: #555; }
        '''

    def _btn_style_danger(self) -> str:
        return '''
            QPushButton {
                background-color: #d63031; color: white;
                border: none; border-radius: 5px;
                padding: 8px; font-size: 12px;
            }
            QPushButton:hover { background-color: #ff7675; }
        '''

    def _image_label_style(self, background: str = '#1a1a2e') -> str:
        return f'''
            border: 2px solid #4a90d9;
            background: {background};
            color: #ccc;
            font-size: 14px;
        '''

    def log(self, message: str):
        """Append a message to the log display."""
        timestamp = time.strftime('%H:%M:%S')
        self.log_text.append(f'[{timestamp}] {message}')
        self.log_text.verticalScrollBar().setValue(
            self.log_text.verticalScrollBar().maximum()
        )

    # =====================
    # Image loading
    # =====================

    def load_image(self):
        """Load image from file."""
        file_path, _ = QFileDialog.getOpenFileName(
            self, 'Select Image', '',
            'Images (*.png *.jpg *.jpeg *.bmp);;All Files (*)'
        )

        if not file_path:
            return

        self.current_image_path = file_path
        self.current_image = cv2.imread(file_path)

        if self.current_image is not None:
            self.current_image_size = (
                self.current_image.shape[1],
                self.current_image.shape[0]
            )
            # Reset gaze tracking for new image
            self.gaze_history.clear()
            self.on_image_count = 0
            self.off_image_count = 0
            self.gaze_estimator.reset()
            self.detector.clear_gaze_trail()

            self.display_image(self.current_image, self.image_label)
            self.ensure_camera_open()

            self.btn_start_calibration.setEnabled(True)
            self.btn_start_recording.setEnabled(True)
            self.btn_fullscreen.setEnabled(True)
            self.btn_generate_heatmap.setEnabled(self.data_logger.records_count() > 0)
            self.status_bar.showMessage(f'Image loaded: {os.path.basename(file_path)}')
            self.log(f'Loaded image: {os.path.basename(file_path)} ({self.current_image_size[0]}x{self.current_image_size[1]})')
        else:
            QMessageBox.warning(self, 'Warning', 'Failed to load image.')

    def ensure_camera_open(self):
        """Ensure camera is open for detection."""
        if not self.camera.is_opened:
            if not self.camera.open():
                self.log('Warning: Could not open camera')
            else:
                self.log(
                    f'Camera opened: {self.camera.width}x{self.camera.height} '
                    f'@ {self.camera.target_fps}fps ({self.camera.get_backend_info()})'
                )

    # =====================
    # Image display
    # =====================

    def display_image(self, image, label):
        """Display image in a QLabel widget."""
        if image is None or image.size == 0:
            return

        try:
            image_rgb = self._to_rgb_image(image)
            if image_rgb is None:
                return

            if label is self.image_label:
                pixmap, rect = self._create_image_canvas(image_rgb)
                self.image_display_rect = rect
                label.setPixmap(pixmap)
            else:
                h, w = image_rgb.shape[:2]
                q_image = QImage(image_rgb.data, w, h, w * 3, QImage.Format_RGB888)
                pixmap = QPixmap.fromImage(q_image)
                if w > DISPLAY_MAX_W or h > DISPLAY_MAX_H:
                    pixmap = pixmap.scaled(DISPLAY_MAX_W, DISPLAY_MAX_H, Qt.KeepAspectRatio, Qt.SmoothTransformation)
                label.setPixmap(pixmap)

        except Exception as e:
            self.log(f'Display error: {e}')

    def _to_rgb_image(self, image):
        """Convert OpenCV/PyQt image input to contiguous RGB ndarray."""
        if image is None or image.size == 0:
            return None
        if isinstance(image, np.ndarray) and image.dtype != np.uint8:
            image = image.astype(np.uint8)
        if len(image.shape) == 2:
            image_rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        elif len(image.shape) == 3 and image.shape[2] == 3:
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        elif len(image.shape) == 3 and image.shape[2] == 4:
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
        else:
            return None
        return np.ascontiguousarray(image_rgb)

    def _image_canvas_size(self, image_w: int, image_h: int):
        """Return the visible canvas size used for the main image label."""
        label_w = max(1, self.image_label.width())
        label_h = max(1, self.image_label.height())
        if label_w > 20 and label_h > 20:
            return label_w, label_h

        scale = min(DISPLAY_MAX_W / max(image_w, 1), DISPLAY_MAX_H / max(image_h, 1), 1.0)
        return max(1, int(image_w * scale)), max(1, int(image_h * scale))

    @staticmethod
    def _fit_rect(image_w: int, image_h: int, canvas_w: int, canvas_h: int) -> QRect:
        """Compute the exact displayed image rectangle inside a canvas."""
        scale = min(canvas_w / max(image_w, 1), canvas_h / max(image_h, 1))
        display_w = max(1, int(round(image_w * scale)))
        display_h = max(1, int(round(image_h * scale)))
        x = max(0, (canvas_w - display_w) // 2)
        y = max(0, (canvas_h - display_h) // 2)
        return QRect(x, y, display_w, display_h)

    def _create_image_canvas(self, image_rgb):
        """Render the main image on an explicit canvas and return its image rect."""
        h, w = image_rgb.shape[:2]
        q_image = QImage(image_rgb.data, w, h, w * 3, QImage.Format_RGB888)
        source = QPixmap.fromImage(q_image)
        canvas_w, canvas_h = self._image_canvas_size(w, h)
        rect = self._fit_rect(w, h, canvas_w, canvas_h)

        canvas = QPixmap(canvas_w, canvas_h)
        canvas.fill(QColor(0, 0, 0))
        painter = QPainter(canvas)
        painter.setRenderHint(QPainter.SmoothPixmapTransform, True)
        painter.drawPixmap(rect, source)
        painter.end()
        return canvas, rect

    @staticmethod
    def _map_normalized_to_display(x: float, y: float, rect: QRect):
        """Map normalized image coordinates to displayed canvas coordinates."""
        px = rect.x() + float(np.clip(x, 0.0, 1.0)) * rect.width()
        py = rect.y() + float(np.clip(y, 0.0, 1.0)) * rect.height()
        return px, py

    def display_image_with_overlay(self, image):
        """
        Display image with gaze overlay using QPainter for high-quality rendering.

        Draws gaze point, history trail, and calibration points if active.
        """
        if image is None or image.size == 0:
            return

        # Convert to QImage
        try:
            if self.is_calibrating:
                h, w = image.shape[:2]
                image_rgb = np.full((h, w, 3), 128, dtype=np.uint8)
            else:
                image_rgb = self._to_rgb_image(image)
            if image_rgb is None:
                return

            pixmap, image_rect = self._create_image_canvas(image_rgb)
            self.image_display_rect = image_rect

            # Use QPainter for overlay drawing (high quality, antialiased)
            painter = QPainter(pixmap)
            painter.setRenderHint(QPainter.Antialiasing, True)
            painter.setRenderHint(QPainter.SmoothPixmapTransform, True)

            draw_gaze = self.show_gaze and not self.is_calibrating

            # --- Draw gaze trail ---
            if draw_gaze and self.gaze_history:
                pen = QPen(QColor(0, 150, 255, 100), 2)
                painter.setPen(pen)
                brush = QBrush(QColor(0, 150, 255, 60))

                for i, (gx, gy) in enumerate(self.gaze_history):
                    px, py = self._map_normalized_to_display(gx, gy, image_rect)
                    alpha = (i + 1) / len(self.gaze_history)
                    radius = max(3, int(8 * alpha))

                    # Fade trail dots
                    color = QColor(0, 150, 255, int(180 * alpha))
                    painter.setBrush(QBrush(color))
                    painter.setPen(Qt.NoPen)
                    painter.drawEllipse(int(px - radius), int(py - radius), radius * 2, radius * 2)

                    # Connect consecutive dots
                    if i > 0:
                        prev_px, prev_py = self._map_normalized_to_display(
                            self.gaze_history[i - 1][0], self.gaze_history[i - 1][1], image_rect
                        )
                        painter.setPen(QPen(color, 1))
                        painter.drawLine(int(prev_px), int(prev_py), int(px), int(py))

            # --- Draw current gaze point ---
            if draw_gaze and self.last_gaze_point:
                gx, gy = self._map_normalized_to_display(
                    self.last_gaze_point.x, self.last_gaze_point.y, image_rect
                )
                confidence = self.last_gaze_point.confidence

                # Outer glow ring (confidence-based)
                glow_color = QColor(255, 0, 0, int(100 + 155 * confidence))
                painter.setBrush(QBrush(glow_color))
                painter.setPen(Qt.NoPen)
                painter.drawEllipse(
                    int(gx - 30), int(gy - 30), 60, 60
                )

                # Crosshair
                painter.setPen(QPen(QColor(255, 50, 50), 2, Qt.SolidLine))
                cross_len = 15
                painter.drawLine(int(gx - cross_len), int(gy), int(gx + cross_len), int(gy))
                painter.drawLine(int(gx), int(gy - cross_len), int(gx), int(gy + cross_len))

                # Center dot (green if high confidence, red if low)
                if confidence > GAZE_CONFIDENCE_THRESHOLD:
                    dot_color = QColor(0, 255, 0, 220)
                else:
                    dot_color = QColor(255, 50, 50, 220)

                painter.setBrush(QBrush(dot_color))
                painter.drawEllipse(int(gx - 5), int(gy - 5), 10, 10)

            # --- Draw calibration / validation points ---
            if (self.is_calibrating and self.calibration) or self.is_validating:
                point_pos = None
                if self.is_calibrating and self.calibration:
                    point_pos = self.calibration.get_current_point_position()
                elif self.is_validating and self.validation_index < len(self.validation_points):
                    point_pos = self.validation_points[self.validation_index]
                if point_pos:
                    px, py = self._map_normalized_to_display(point_pos[0], point_pos[1], image_rect)

                    # Animated pulse ring
                    if self.is_validating:
                        elapsed = time.time() - self.validation_start_time
                    else:
                        elapsed = time.time() - self.calibration.point_start_time
                    pulse = abs(np.sin(elapsed * 4)) * 10
                    ring_radius = 20 + int(pulse)

                    painter.setPen(QPen(QColor(255, 50, 50), 3))
                    painter.setBrush(QBrush(QColor(255, 0, 0, 128)))
                    painter.drawEllipse(int(px - ring_radius), int(py - ring_radius),
                                        ring_radius * 2, ring_radius * 2)

                    # Inner dot
                    painter.setBrush(QBrush(QColor(255, 255, 0)))
                    painter.drawEllipse(int(px - 6), int(py - 6), 12, 12)

                    # Progress text
                    painter.setPen(QPen(QColor(255, 255, 255), 2))
                    font = painter.font()
                    font.setPointSize(14)
                    painter.setFont(font)
                    if self.is_calibrating:
                        current_idx = self.calibration.current_point_index + 1
                        total = len(self.calibration.points)
                        sample_count = self.calibration.points[self.calibration.current_point_index].sample_count
                        target_samples = self.calibration.target_samples
                        label = 'Auto calibration'
                        help_text = 'Keep looking at the dot'
                    else:
                        current_idx = self.validation_index + 1
                        total = len(self.validation_points)
                        sample_count = len(self.validation_samples)
                        target_samples = VALIDATION_MIN_SAMPLES
                        label = 'Validation'
                        help_text = 'Keep looking at the validation dot'
                    painter.drawText(
                        10, 30,
                        f'{label}: {current_idx}/{total}  '
                        f'(samples: {sample_count}/{target_samples})'
                    )
                    painter.drawText(10, 55, help_text)

            painter.end()
            self.image_label.setPixmap(pixmap)

        except Exception as e:
            self.log(f'Overlay display error: {e}')

    # =====================
    # Calibration
    # =====================

    def _handle_calibration_advance(self, old_idx: int):
        """Finalize calibration or prepare the estimator for the next auto point."""
        if self.calibration.is_completed():
            pass
        elif self.calibration.is_failed():
            self.log('Calibration computation failed — not enough valid points')
            self.finish_calibration(False)
            return
        else:
            self.log(f'Calibration point {old_idx + 1} captured')
            self.gaze_estimator.reset()

        # Update progress bar
        progress = self.calibration.get_progress()
        self.calibration_progress.setValue(int(progress * 100))

        if self.calibration.is_completed():
            matrix = self.calibration.get_transformation_matrix()
            if matrix is not None:
                self.gaze_estimator.set_calibration_matrix(matrix)
                self.gaze_estimator.reset()
                if isinstance(matrix, dict):
                    model_label = matrix.get('type', 'unknown')
                    self.log(
                        f'Calibration model: {model_label} degree={matrix.get("degree", "?")} '
                        f'rms={matrix.get("rms_error", float("nan")):.4f} '
                        f'points={len(matrix.get("raw_points", []))}'
                    )
                    point_errors = matrix.get('point_errors')
                    if point_errors is not None:
                        err_text = ', '.join(f'{float(e):.3f}' for e in point_errors)
                        self.log(f'Calibration point residuals: [{err_text}]')
                    self._log_direction_diagnostics(matrix)
                self._log_calibration_quality()

                cal_data = self.calibration.get_all_samples()
                with np.errstate(all='ignore'):
                    if isinstance(matrix, dict) and matrix.get('type') == 'feature_ridge':
                        cal_error = float(matrix.get('rms_error', 0.0))
                    else:
                        cal_error = self.gaze_estimator.get_calibration_error(
                            cal_data,
                            calibration_type=self.calibration.calibration_type
                        )

                if cal_error != cal_error:  # NaN check
                    cal_error = 0.05
                self.start_validation(cal_error)
            else:
                self.finish_calibration(False)

    def _log_direction_diagnostics(self, matrix):
        """Log coarse direction checks that can reveal mirrored camera input."""
        if not isinstance(matrix, dict):
            return
        raw_points = matrix.get('raw_points')
        target_points = matrix.get('target_points')
        if raw_points is None or target_points is None:
            return
        raw = np.asarray(raw_points, dtype=np.float64)
        target = np.asarray(target_points, dtype=np.float64)
        if raw.ndim != 2 or target.ndim != 2 or len(raw) < 3:
            return
        corr_x = np.corrcoef(raw[:, 0], target[:, 0])[0, 1]
        corr_y = np.corrcoef(raw[:, 1], target[:, 1])[0, 1]
        if np.isfinite(corr_x) and corr_x < 0:
            self.log('Direction warning: raw_x is negatively correlated with target_x; check CAMERA_MIRROR.')
        if np.isfinite(corr_y) and corr_y < 0:
            self.log('Direction warning: raw_y is negatively correlated with target_y; check camera orientation.')
        if np.isfinite(corr_x) and np.isfinite(corr_y):
            self.log(f'Direction diagnostic: corr_x={corr_x:.2f}, corr_y={corr_y:.2f}')

    def _log_calibration_quality(self):
        """Log per-point sample quality so bad calibration rounds are diagnosable."""
        if not self.calibration:
            return
        report = self.calibration.get_calibration_quality_report()
        self.log(
            f'Calibration quality: {report["overall_quality"]} '
            f'({report["points_completed"]}/{report["total_points"]} good points)'
        )
        for item in report['per_point']:
            spread = item['spread']
            spread_text = 'inf' if not np.isfinite(spread) else f'{spread:.3f}'
            mean = item['mean_position']
            mean_text = '--' if mean is None else f'({mean[0]:.3f},{mean[1]:.3f})'
            self.log(
                f'  point {item["index"] + 1}: {item["quality"]}, '
                f'samples={item["sample_count"]}, conf={item["avg_confidence"]:.2f}, '
                f'spread={spread_text}, mean={mean_text}'
            )

    def start_validation(self, calibration_error: float):
        """Start a short post-calibration validation pass."""
        self.pending_calibration_error = calibration_error
        self.is_calibrating = False
        self.is_validating = True
        self.btn_accept_calibration_point.setEnabled(False)
        self.btn_retake_calibration_point.setEnabled(False)
        self.validation_index = 0
        self.validation_start_time = time.time()
        self.validation_samples = []
        self.validation_results = []
        self.status_bar.showMessage('Validation started — keep looking at each dot')
        self.log('Post-calibration validation started')
        self.display_image_with_overlay(self.current_image)

    def _handle_validation_sample(self, gaze_point: GazePoint):
        if not self.is_validating or self.validation_index >= len(self.validation_points):
            return
        elapsed = time.time() - self.validation_start_time
        if elapsed < 0.4:
            return
        if gaze_point.confidence < 0.2 or not gaze_point.stable:
            return
        self.validation_samples.append((gaze_point.record_x, gaze_point.record_y))
        if elapsed < VALIDATION_DURATION and len(self.validation_samples) < VALIDATION_MIN_SAMPLES:
            return

        target = self.validation_points[self.validation_index]
        if self.validation_samples:
            arr = np.array(self.validation_samples, dtype=np.float64)
            pred = np.median(arr, axis=0)
            error = float(np.linalg.norm(pred - np.array(target, dtype=np.float64)))
            self.validation_results.append({
                'target': target,
                'prediction': (float(pred[0]), float(pred[1])),
                'error': error,
                'samples': len(self.validation_samples),
            })
            self.log(
                f'Validation point {self.validation_index + 1}: '
                f'error={error:.4f}, pred=({pred[0]:.3f},{pred[1]:.3f}), '
                f'target=({target[0]:.3f},{target[1]:.3f})'
            )

        self.validation_index += 1
        self.validation_samples = []
        self.validation_start_time = time.time()
        if self.validation_index >= len(self.validation_points):
            self.finish_validation()

    def finish_validation(self):
        self.is_validating = False
        errors = [r['error'] for r in self.validation_results]
        mean_error = float(np.mean(errors)) if errors else float('inf')
        max_error = float(np.max(errors)) if errors else float('inf')
        self.log(f'Validation complete: mean={mean_error:.4f}, max={max_error:.4f}')
        self.finish_calibration(True, self.pending_calibration_error, mean_error, max_error)

    def start_calibration(self):
        """Start calibration process."""
        if self.current_image is None:
            QMessageBox.warning(self, 'Warning', 'Please load an image first')
            return

        QMessageBox.information(
            self,
            'Calibration Setup',
            'Before calibration:\n\n'
            '1. Keep your eyes about 50-70cm from the Mac webcam.\n'
            '2. Keep your face centered in the webcam preview.\n'
            '3. Use soft front lighting and avoid backlight/reflections.\n'
            '4. Keep your head still; move only your eyes to each dot.\n'
            '5. Look at the center of each dot, not at the gaze indicator.'
        )

        cal_type = self.combo_calibration.currentText().split('-')[0]
        self.calibration = CalibrationSystem(calibration_type=cal_type)
        self.gaze_estimator.set_calibration_matrix(None)
        self.gaze_estimator.reset()
        self.calibration.start()
        self.is_calibrating = True
        self.is_validating = False

        self.show_gaze_before_calibration = self.show_gaze
        self.show_gaze = False
        self.gaze_history.clear()
        self.detector.clear_gaze_trail()
        self.cb_show_gaze.setChecked(False)
        self.cb_show_gaze.setEnabled(False)

        self.ensure_camera_open()
        self.image_label.setStyleSheet(self._image_label_style('#808080'))
        self.display_image_with_overlay(self.current_image)
        self.showFullScreen()
        self.is_fullscreen = True
        self.calibration_progress.setVisible(True)
        self.calibration_progress.setValue(0)

        self.btn_start_calibration.setEnabled(False)
        self.btn_cancel_calibration.setEnabled(True)
        self.btn_accept_calibration_point.setEnabled(True)
        self.btn_retake_calibration_point.setEnabled(True)
        self.btn_start_recording.setEnabled(False)
        self.btn_fullscreen.setEnabled(False)
        self.status_bar.showMessage('Auto calibration started — keep your face visible and look at each dot')
        self.log('Auto calibration started — gaze point hidden during calibration')
        self._update_calibration_diagnostics()

    def cancel_calibration(self):
        """Cancel current calibration process."""
        self.calibration.reset()
        self.gaze_estimator.set_calibration_matrix(None)
        self.is_calibrating = False
        self.show_gaze = self.show_gaze_before_calibration
        self.cb_show_gaze.setEnabled(True)
        self.cb_show_gaze.setChecked(self.show_gaze)
        self.webcam_window.hide()

        self.calibration_progress.setVisible(False)
        self.btn_cancel_calibration.setEnabled(False)
        self.btn_accept_calibration_point.setEnabled(False)
        self.btn_retake_calibration_point.setEnabled(False)
        self.btn_start_calibration.setEnabled(True)
        self.btn_start_recording.setEnabled(True)
        self.btn_fullscreen.setEnabled(True)
        self.calibration_diag_label.setText('Calibration: cancelled')

        self.image_label.setStyleSheet(self._image_label_style())
        if self.current_image is not None:
            self.display_image_with_overlay(self.current_image)

        self.status_bar.showMessage('Calibration cancelled')
        self.log('Calibration cancelled')

    def finish_calibration(self, success: bool, error: float = None,
                           validation_mean: float = None, validation_max: float = None):
        """Finish calibration process and update UI."""
        self.is_calibrating = False
        self.is_validating = False
        self.show_gaze = self.show_gaze_before_calibration
        self.cb_show_gaze.setEnabled(True)
        self.cb_show_gaze.setChecked(self.show_gaze)
        self.webcam_window.hide()
        self.calibration_progress.setVisible(False)
        self.btn_cancel_calibration.setEnabled(False)
        self.btn_accept_calibration_point.setEnabled(False)
        self.btn_retake_calibration_point.setEnabled(False)

        if success:
            self.btn_start_calibration.setEnabled(True)
            self.btn_start_recording.setEnabled(True)
            self.btn_fullscreen.setEnabled(True)

            msg = f'Calibration completed!\n\n'
            if error is not None:
                msg += f'Reprojection error: {error:.4f}\n\n'
            if validation_mean is not None and validation_max is not None:
                msg += f'Validation mean error: {validation_mean:.4f}\n'
                msg += f'Validation max error: {validation_max:.4f}\n\n'
                if validation_mean > CALIBRATION_VALIDATION_WARN_ERROR:
                    msg += 'Validation error is high; recalibration is recommended before recording.\n\n'
                    msg += self._validation_tuning_advice(validation_mean, validation_max) + '\n\n'
            msg += 'System ready for gaze tracking.'
            QMessageBox.information(self, 'Calibration Complete', msg)
            status = f'Calibration completed (error: {error:.4f})'
            if validation_mean is not None:
                status += f', validation: {validation_mean:.4f}/{validation_max:.4f}'
                if validation_mean > CALIBRATION_VALIDATION_WARN_ERROR:
                    status += ' (recalibration recommended)'
            self.status_bar.showMessage(status + ' — Ready to record')
            self.log(status)
            if validation_mean is not None and validation_mean > CALIBRATION_VALIDATION_WARN_ERROR:
                self.log(self._validation_tuning_advice(validation_mean, validation_max))
            self.calibration_diag_label.setText(status)
        else:
            self.btn_start_calibration.setEnabled(True)
            self.btn_start_recording.setEnabled(True)
            self.btn_fullscreen.setEnabled(True)

            QMessageBox.warning(self, 'Calibration Failed', 'Calibration quality too poor. Please try again.')
            self.status_bar.showMessage('Calibration failed — please retry')
            self.log('Calibration FAILED — quality too low')
            self.calibration_diag_label.setText('Calibration failed — retry with steadier head position')

        self.image_label.setStyleSheet(self._image_label_style())
        if self.current_image is not None:
            self.display_image_with_overlay(self.current_image)

    def accept_calibration_point(self):
        """Manually accept the current calibration point if enough samples exist."""
        if not self.is_calibrating or not self.calibration:
            return
        old_idx = self.calibration.current_point_index
        diag = self.calibration.get_current_point_diagnostics()
        if diag.get('sample_count', 0) < diag.get('min_samples', 0):
            self.log(
                f'Cannot accept point {old_idx + 1}: '
                f'{diag.get("sample_count", 0)}/{diag.get("min_samples", 0)} minimum samples'
            )
            self._update_calibration_diagnostics()
            return
        if self.calibration.accept_current_point():
            self.log(f'Calibration point {old_idx + 1} manually accepted')
            self._handle_calibration_advance(old_idx)
        self._update_calibration_diagnostics()

    def retake_calibration_point(self):
        """Manually discard and recollect the current calibration point."""
        if not self.is_calibrating or not self.calibration:
            return
        idx = self.calibration.current_point_index
        if self.calibration.retake_current_point(reason='manual'):
            self.gaze_estimator.reset()
            self.log(f'Calibration point {idx + 1} restarted manually')
        self._update_calibration_diagnostics()

    def _update_calibration_diagnostics(self):
        """Refresh the visible calibration diagnostic label."""
        if not self.calibration:
            self.calibration_diag_label.setText('Calibration: idle')
            return
        diag = self.calibration.get_current_point_diagnostics()
        if not diag.get('running'):
            self.calibration_diag_label.setText(f'Calibration: {diag.get("reason", "idle")}')
            return

        spread = diag.get('spread', float('inf'))
        spread_text = 'inf' if not np.isfinite(spread) else f'{spread:.3f}'
        text = (
            f'Point {diag["point_index"] + 1}/{diag["total_points"]} | '
            f'accepted {diag["sample_count"]}/{diag["target_samples"]} '
            f'(min {diag["min_samples"]}) | '
            f'rejected {diag["rejected_samples"]} | '
            f'conf {diag["avg_confidence"]:.2f} | '
            f'spread {spread_text} | '
            f'retakes {diag["retakes"]}/{diag["max_retakes"]} | '
            f'{diag["reason"]} ({diag["last_sample_status"]})'
        )
        self.calibration_diag_label.setText(text)

    def _validation_tuning_advice(self, validation_mean: float, validation_max: float) -> str:
        """Return concise tuning guidance based on post-calibration error."""
        worst = None
        if self.validation_results:
            worst = max(self.validation_results, key=lambda item: item.get('error', 0.0))
        advice = (
            f'Validation is high (mean={validation_mean:.3f}, max={validation_max:.3f}). '
            'First retry calibration with the same head position, 50-70cm from the webcam, '
            'face centered, and only eye movement.'
        )
        if worst:
            target = worst.get('target', (0.0, 0.0))
            pred = worst.get('prediction', (0.0, 0.0))
            advice += (
                f' Worst point target=({target[0]:.2f},{target[1]:.2f}), '
                f'pred=({pred[0]:.2f},{pred[1]:.2f}).'
            )
        advice += ' If the point lags, lower output smoothing; if it jumps, increase smoothing.'
        return advice

    # =====================
    # Recording
    # =====================

    def start_recording(self):
        """Start recording gaze data."""
        if not self.gaze_estimator.is_calibrated():
            reply = QMessageBox.question(
                self, 'Warning',
                'Calibration not completed. Record anyway?',
                QMessageBox.Yes | QMessageBox.No
            )
            if reply == QMessageBox.No:
                return

        self.data_logger.start_recording(
            self.current_image_path,
            self.current_image_size
        )
        self.is_recording = True
        self.last_gaze_point = GazePoint(0.5, 0.5, 0.0, time.time())
        self.gaze_history.clear()
        self.detector.clear_gaze_trail()
        self.on_image_count = 0
        self.off_image_count = 0

        # Initialize recording stats
        self.recording_stats = {'total': 0, 'face': 0, 'valid': 0, 'conf_sum': 0.0}

        self.showFullScreen()
        self.is_fullscreen = True
        if not self.cb_webcam_during_recording.isChecked():
            self.webcam_window.hide()
        else:
            self.webcam_window.show()

        self.btn_start_recording.setEnabled(False)
        self.btn_stop_recording.setEnabled(True)
        self.btn_start_calibration.setEnabled(False)
        self.cb_show_gaze.setEnabled(True)
        self.status_bar.showMessage('Recording — press Stop to finish')
        self.log('Recording started')

    def stop_recording(self):
        """Stop recording gaze data."""
        self.is_recording = False
        self.data_logger.stop_recording()

        self.show_gaze = False
        self.cb_show_gaze.setChecked(False)
        self.btn_stop_recording.setEnabled(False)
        self.btn_start_recording.setEnabled(True)
        self.btn_start_calibration.setEnabled(True)
        self.btn_generate_heatmap.setEnabled(True)
        self.webcam_window.hide()

        self.showNormal()
        self.is_fullscreen = False

        # Show statistics
        stats = self.data_logger.get_statistics()
        on_img = stats.get('on_image_count', 0)
        off_img = stats.get('off_image_count', 0)

        # Log final recording stats
        if self.recording_stats:
            avg_conf = self.recording_stats['conf_sum'] / max(1, self.recording_stats['face'])
            self.log(f'Recording finished: {self.recording_stats["total"]} frames, {self.recording_stats["face"]} face detected, AvgConf={avg_conf:.2f}, Valid={self.recording_stats["valid"]}')
        msg = (
            f"Recording complete!\n\n"
            f"Total frames: {stats['total_points']}\n"
            f"On-image: {on_img}\n"
            f"Off-image: {off_img}\n"
            f"Duration: {stats['duration']:.1f}s\n"
            f"Avg confidence: {stats['avg_confidence']:.3f}"
        )
        QMessageBox.information(self, 'Recording Stats', msg)
        self.status_bar.showMessage(f'Recording stopped — {stats["total_points"]} points recorded')
        self.log(f'Recording stopped: {stats}')

    # =====================
    # Display toggles
    # =====================

    def toggle_show_gaze(self, state):
        """Toggle gaze visualization on/off."""
        self.show_gaze = (state == Qt.Checked)
        if not self.show_gaze:
            self.gaze_history.clear()
            self.detector.clear_gaze_trail()
        if self.current_image is not None:
            self.display_image_with_overlay(self.current_image)

    def toggle_show_landmarks(self, state):
        """Toggle eye landmarks on/off."""
        self.show_landmarks = (state == Qt.Checked)

    def toggle_show_heatmap(self, state):
        """Toggle real-time heatmap overlay."""
        self.show_heatmap_overlay = (state == Qt.Checked)

    # =====================
    # Webcam preview
    # =====================

    def open_webcam_window(self):
        """Open webcam preview window."""
        self.ensure_camera_open()
        self.webcam_window.show()
        self.webcam_window.raise_()
        self.btn_close_webcam.setEnabled(True)

    def close_webcam_window(self):
        """Close webcam preview window."""
        self.webcam_window.hide()
        self.btn_close_webcam.setEnabled(False)

    # =====================
    # Core update loop
    # =====================

    def update_frame(self):
        """
        Main frame update loop - called by QTimer.

        Process: Read camera → Detect face → Estimate gaze → Update overlays
        """
        start_time = time.time()

        # --- Read latest frame from camera ---
        ret, frame_rgb = self.camera.read()
        if not ret:
            # If webcam not opened yet, just update display image
            if self.current_image is not None and self.show_gaze:
                self.display_image_with_overlay(self.current_image)
            return

        frame_process_start = time.time()

        # --- Detect face and eyes ---
        eye_landmarks = self.detector.detect(frame_rgb)

        detection_time = time.time() - frame_process_start

        # --- Process detection results ---
        if eye_landmarks is not None:
            # --- Estimate gaze ---
            gaze_point = self.gaze_estimator.estimate(eye_landmarks)
            self.last_gaze_point = gaze_point

            # --- Update gaze history ---
            if not self.is_calibrating:
                self.gaze_history.append((gaze_point.x, gaze_point.y))
                max_history = max(GAZE_INDICATOR_HISTORY_DOTS, 50)
                if len(self.gaze_history) > max_history:
                    self.gaze_history = self.gaze_history[-max_history:]

            # --- Detect if gaze is on image ---
            on_image = False
            if self.current_image_size:
                on_image = (0 <= gaze_point.x <= 1 and 0 <= gaze_point.y <= 1)
                if on_image:
                    self.on_image_count += 1
                else:
                    self.off_image_count += 1

            # --- Record during recording mode ---
            if self.is_recording:
                conf = gaze_point.confidence
                record_on_image = (0 <= gaze_point.record_x <= 1 and 0 <= gaze_point.record_y <= 1)
                self.data_logger.add_gaze_record(
                    gaze_point.record_x, gaze_point.record_y, record_on_image, conf,
                    display_x=gaze_point.x, display_y=gaze_point.y,
                    raw_x=gaze_point.raw_x, raw_y=gaze_point.raw_y,
                    calibration_x=gaze_point.calibration_x, calibration_y=gaze_point.calibration_y,
                    stable=gaze_point.stable
                )

                # Update recording stats
                self.recording_stats['total'] += 1
                self.recording_stats['face'] += 1
                self.recording_stats['conf_sum'] += conf
                if record_on_image and conf >= 0.2:
                    self.recording_stats['valid'] += 1

                # Log stats every 30 frames (~1 second)
                if self.recording_stats['total'] % 30 == 0:
                    avg_conf = self.recording_stats['conf_sum'] / max(1, self.recording_stats['face'])
                    self.log(f'Stats: Frames={self.recording_stats["total"]} | Face={self.recording_stats["face"]} | AvgConf={avg_conf:.2f} | Valid={self.recording_stats["valid"]}')

            # --- Calibration mode ---
            if self.is_calibrating:
                old_idx = self.calibration.current_point_index
                self.calibration.add_sample(
                    gaze_point.calibration_x, gaze_point.calibration_y,
                    gaze_point.confidence, gaze_point.stable,
                    feature_vector=gaze_point.feature_vector
                )
                self.calibration_progress.setValue(int(self.calibration.get_progress() * 100))
                if self.calibration.auto_advance_if_ready():
                    self._handle_calibration_advance(old_idx)
                elif self.calibration.last_retake_message:
                    self.log(self.calibration.last_retake_message)
                    self.calibration.last_retake_message = None
                if self.is_calibrating:
                    self._update_calibration_diagnostics()

            if self.is_validating:
                self._handle_validation_sample(gaze_point)

            # --- Update webcam preview ---
            # Draw eye landmarks on webcam feed
            if self.show_landmarks:
                if not self.is_calibrating:
                    self.detector.record_gaze_position(
                        gaze_point.x, gaze_point.y,
                        (frame_rgb.shape[1], frame_rgb.shape[0])
                    )
                debug_frame = self.detector.draw_eye_landmarks(
                    frame_rgb, eye_landmarks,
                    show_gaze=self.show_gaze and not self.is_calibrating,
                    gaze_point=(gaze_point.x, gaze_point.y),
                    image_size=(frame_rgb.shape[1], frame_rgb.shape[0])
                )
            else:
                debug_frame = frame_rgb.copy()

            debug_frame_bgr = cv2.cvtColor(debug_frame, cv2.COLOR_RGB2BGR)
            self.display_image(debug_frame_bgr, self.webcam_label)

            # --- Update status labels ---
            if self.is_calibrating:
                self.gaze_label.setText('Gaze: hidden')
                self.debug_gaze_label.setText('Raw: hidden')
            else:
                self.gaze_label.setText(
                    f'Gaze: ({gaze_point.x:.3f}, {gaze_point.y:.3f})'
                )
                self.debug_gaze_label.setText(
                    f'Raw: ({gaze_point.raw_x:.3f}, {gaze_point.raw_y:.3f}) '
                    f'Cal: ({gaze_point.calibration_x:.3f}, {gaze_point.calibration_y:.3f}) '
                    f'{"stable" if gaze_point.stable else "hold"}'
                )
            self.confidence_label.setText(
                f'Conf: {gaze_point.confidence:.2f}'
            )

            is_blinking = eye_landmarks.is_blinking if hasattr(eye_landmarks, 'is_blinking') else False
            self.blink_label.setText(
                f'Blink: {"YES" if is_blinking else "No"}'
            )

            on_img_pct = self.on_image_count / max(1, self.on_image_count + self.off_image_count) * 100
            self.on_image_label.setText(
                f'On-Img: {on_img_pct:.0f}% ({self.on_image_count}/{self.on_image_count + self.off_image_count})'
            )

            if self.is_calibrating and self.frame_count % 30 == 0:
                point = self.calibration.points[self.calibration.current_point_index]
                self.log(
                    f'Cal sample {self.calibration.current_point_index + 1}: '
                    f'{point.sample_count}/{self.calibration.target_samples} | '
                    f'raw=({gaze_point.raw_x:.3f},{gaze_point.raw_y:.3f}) '
                    f'cal=({gaze_point.calibration_x:.3f},{gaze_point.calibration_y:.3f}) '
                    f'filtered=({gaze_point.x:.3f},{gaze_point.y:.3f}) '
                    f'conf={gaze_point.confidence:.2f} '
                    f'{"stable" if gaze_point.stable else "hold"}'
                )

        else:
            # No face detected
            self.confidence_label.setText('Conf: 0.00 (No face)')
            self.debug_gaze_label.setText('Raw: --')
            self.blink_label.setText('Blink: --')
            if self.show_landmarks:
                frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
                self.display_image(frame_bgr, self.webcam_label)

        # --- Update display image with gaze overlay ---
        if self.current_image is not None:
            # Create overlay image from current image
            overlay_image = self.current_image.copy()

            # Optional: real-time heatmap overlay
            if self.show_heatmap_overlay and len(self.gaze_history) > 5:
                try:
                    heatmap = self.heatmap_generator.generate_heatmap(
                        self.gaze_history, self.current_image_size
                    )
                    overlay = self.heatmap_generator.generate_overlay(
                        overlay_image, heatmap, alpha=0.35
                    )
                    overlay_image = overlay
                except Exception:
                    pass

            self.display_image_with_overlay(overlay_image)

        # --- FPS calculation ---
        self.frame_count += 1
        current_time = time.time()
        elapsed = current_time - self.last_fps_time

        processing_time = time.time() - start_time
        self.processing_times.append(processing_time)
        if len(self.processing_times) > 60:
            self.processing_times.pop(0)

        if self.frame_count % 15 == 0:
            fps = 15 / max(elapsed, 0.001)
            self.current_fps = fps
            self.last_fps_time = current_time

            avg_proc = np.mean(self.processing_times) if self.processing_times else 0
            self.fps_label.setText(
                f'FPS: {fps:.1f} | Proc: {avg_proc*1000:.1f}ms'
            )

    # =====================
    # Heatmap generation
    # =====================

    def generate_heatmap(self):
        """Generate and save heatmap from recorded gaze data."""
        if not self.current_image_path:
            QMessageBox.warning(self, 'Warning', 'No image loaded')
            return

        total_records = self.data_logger.records_count()
        gaze_points = self.data_logger.get_valid_points(
            confidence_threshold=0.2
        )

        if len(gaze_points) < 5:
            self.log(f'Heatmap: {total_records} recorded, only {len(gaze_points)} passed filter')
            reply = QMessageBox.question(
                self, 'Warning',
                f'Not enough gaze points (have {len(gaze_points)}, recommended at least 5)\n\n'
                f'Recorded: {total_records} frames\n'
                f'Passed filter: {len(gaze_points)} points\n\n'
                f'Heatmap quality may be poor. Generate anyway?',
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No
            )
            if reply == QMessageBox.No:
                return

        self._do_generate_heatmap(gaze_points)

    def _do_generate_heatmap(self, gaze_points):
        """Internal method to actually generate and save heatmap."""
        session_id = self.data_logger.session_id

        try:
            self.setCursor(Qt.WaitCursor)
            output_files = self.heatmap_generator.save_outputs(
                gaze_points, self.current_image_path, session_id
            )
            self.data_logger.save_all()

            msg = f'Heatmap generated successfully:\n\n'
            for key, path in output_files.items():
                msg += f'  {key}: {os.path.basename(path)}\n'
                msg += f'    → {path}\n'

            QMessageBox.information(self, 'Heatmap Generated', msg)
            self.status_bar.showMessage(f'Heatmap saved — {len(gaze_points)} points used')
            self.log(f'Heatmap generated: {len(gaze_points)} points')

        except Exception as e:
            QMessageBox.critical(self, 'Error', f'Failed to generate heatmap:\n{str(e)}')
            self.log(f'Heatmap generation error: {e}')

        finally:
            self.setCursor(Qt.ArrowCursor)

    # =====================
    # Camera management
    # =====================

    def change_camera(self, index):
        """Change active camera device."""
        camera_index = self.combo_camera.currentData()

        self.camera.release()
        self.detector.clear_gaze_trail()
        self.camera = Camera(
            camera_index=camera_index,
            width=CAMERA_WIDTH,
            height=CAMERA_HEIGHT,
            buffer_size=CAMERA_BUFF_SIZE,
            target_fps=TARGET_FPS,
            backend=CAMERA_BACKEND,
            mirror=CAMERA_MIRROR
        )

        if self.camera.open():
            self.log(
                f'Switched to camera {camera_index}: {self.camera.width}x{self.camera.height} '
                f'@ {self.camera.target_fps}fps ({self.camera.get_backend_info()})'
            )
        else:
            QMessageBox.warning(self, 'Error', f'Failed to open camera {camera_index}')
            self.log(f'Failed to open camera {camera_index}')

    def toggle_fullscreen(self):
        """Toggle fullscreen mode."""
        if self.is_fullscreen:
            self.showNormal()
            self.is_fullscreen = False
        else:
            self.showFullScreen()
            self.is_fullscreen = True

    def closeEvent(self, event):
        """Cleanup on close."""
        self.timer.stop()
        self.camera.release()
        self.detector.release()
        self.webcam_window.close()
        event.accept()


def main():
    """Main entry point."""
    app = QApplication(sys.argv)
    app.setStyle('Fusion')

    # Application stylesheet
    app.setStyleSheet('''
        QMainWindow { background-color: #0d1117; }
        QGroupBox {
            font-weight: bold;
            border: 1px solid #4a90d9;
            border-radius: 5px;
            margin-top: 10px;
            padding-top: 15px;
            color: #dfe6e9;
        }
        QGroupBox::title {
            subcontrol-origin: margin;
            left: 10px;
            padding: 0 3px;
        }
        QLabel { color: #ccc; }
        QProgressBar {
            border: 1px solid #4a90d9;
            border-radius: 3px;
            text-align: center;
            color: white;
            background-color: #1a1a2e;
            chunk { background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #4a90d9, stop:1 #7b68ee); }
        }
        QComboBox {
            background-color: #2d3436; color: #dfe6e9;
            border: 1px solid #636e72; border-radius: 3px;
            padding: 4px;
        }
        QTextEdit {
            background-color: #1a1a2e; color: #4a90d9;
            border: 1px solid #333; border-radius: 3px;
        }
    ''')

    window = EyeTrackingWindow()
    window.show()
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()
