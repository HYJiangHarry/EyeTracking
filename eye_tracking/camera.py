"""
Camera module - Threaded webcam capture handling

Uses a background thread for non-blocking, high-throughput frame capture.
This prevents frame drops caused by GUI event loop blocking.
"""

import cv2
import numpy as np
import threading
import time
import logging
import platform
from typing import Optional, Tuple

logger = logging.getLogger(__name__)


class Camera:
    """Threaded webcam capture handler with buffer management."""

    def __init__(self, camera_index: int = 0, width: int = 1280, height: int = 720,
                 buffer_size: int = 64, target_fps: int = 30,
                 backend: str = 'auto', mirror: bool = False):
        """
        Initialize camera.

        Args:
            camera_index: Camera device index
            width: Desired frame width
            height: Desired frame height
            buffer_size: Max frames in buffer (drops old frames if GUI lags)
            target_fps: Target FPS
        """
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.target_fps = target_fps
        self._buffer_size = buffer_size
        self.backend = backend
        self.mirror = mirror
        self.backend_used = 'default'

        self.cap: Optional[cv2.VideoCapture] = None
        self.is_opened = False
        self.is_running = False

        # Frame buffer (holds latest frame + timestamp)
        self._lock = threading.Lock()
        self._current_frame: Optional[np.ndarray] = None
        self._current_frame_rgb: Optional[np.ndarray] = None
        self._frame_timestamp = 0.0
        self._frame_id = 0

        # Background capture thread
        self._capture_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()

        # FPS tracking
        self._fps_counter = 0
        self._fps_last_time = time.time()
        self._actual_fps = 0.0

        # Properties backup for reconnection
        self._properties = {}

    def open(self) -> bool:
        """Open camera device and start background capture thread."""
        try:
            self.cap = self._open_capture()
            if not self.cap.isOpened():
                logger.error(f"Failed to open camera {self.camera_index}")
                return False

            # Set camera properties
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            self.cap.set(cv2.CAP_PROP_FPS, self.target_fps)

            # Try to set buffer size to minimize latency
            if hasattr(cv2, 'CAP_PROP_BUFFERSIZE'):
                self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            # Read actual resolution
            actual_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self.width = actual_width if actual_width > 0 else self.width
            self.height = actual_height if actual_height > 0 else self.height

            actual_fps = self.cap.get(cv2.CAP_PROP_FPS)
            if actual_fps > 0:
                self.target_fps = int(actual_fps)

            self.is_opened = True
            self._stop_event.clear()

            # Start background capture thread
            self._capture_thread = threading.Thread(
                target=self._capture_loop,
                daemon=True,
                name=f"CameraThread-{self.camera_index}"
            )
            self._capture_thread.start()

            logger.info(
                f"Camera {self.camera_index} opened via {self.backend_used}: "
                f"{self.width}x{self.height} @ {self.target_fps}fps, mirror={self.mirror}"
            )
            return True

        except Exception as e:
            logger.error(f"Camera open error: {e}")
            self.is_opened = False
            return False

    def _capture_loop(self):
        """Background thread: continuously grab latest frames."""
        self._fps_counter = 0
        self._fps_last_time = time.time()

        while not self._stop_event.is_set():
            if not self.is_opened or self.cap is None:
                time.sleep(0.01)
                continue

            ret, frame = self.cap.read()
            if not ret:
                logger.warning("Camera read failed, skipping frame")
                time.sleep(0.001)
                continue

            # Capture timestamp as early as possible
            timestamp = time.time()

            if self.mirror:
                frame = cv2.flip(frame, 1)

            # Convert to RGB once in the thread
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            with self._lock:
                self._current_frame = frame
                self._current_frame_rgb = frame_rgb
                self._frame_timestamp = timestamp
                self._frame_id += 1

            # FPS calculation
            self._fps_counter += 1
            elapsed = time.time() - self._fps_last_time
            if elapsed >= 1.0:
                self._actual_fps = self._fps_counter / elapsed
                self._fps_counter = 0
                self._fps_last_time = time.time()

            # Throttle to avoid spinning (small sleep)
            time.sleep(0.001)

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """
        Read latest frame from camera (thread-safe).

        Returns:
            Tuple of (success, frame_rgb)
        """
        if not self.is_opened:
            return False, None

        with self._lock:
            if self._current_frame_rgb is None:
                return False, None
            # Return a copy to prevent race conditions
            return True, self._current_frame_rgb.copy()

    def _open_capture(self) -> cv2.VideoCapture:
        """Open the capture device with a platform-appropriate backend."""
        backend = (self.backend or 'auto').lower()
        if backend in ('auto', 'avfoundation') and platform.system() == 'Darwin':
            cap = cv2.VideoCapture(self.camera_index, cv2.CAP_AVFOUNDATION)
            if cap.isOpened():
                self.backend_used = 'avfoundation'
                return cap
            cap.release()
            if backend == 'avfoundation':
                return cap

        self.backend_used = 'default'
        return cv2.VideoCapture(self.camera_index)

    def read_raw(self) -> Tuple[bool, Optional[np.ndarray]]:
        """
        Read latest raw BGR frame from camera (thread-safe).

        Returns:
            Tuple of (success, frame_bgr)
        """
        if not self.is_opened:
            return False, None

        with self._lock:
            if self._current_frame is None:
                return False, None
            return True, self._current_frame.copy()

    def get_current_frame(self) -> Optional[np.ndarray]:
        """Get the most recent RGB frame."""
        with self._lock:
            if self._current_frame_rgb is None:
                return None
            return self._current_frame_rgb.copy()

    def get_frame_size(self) -> Tuple[int, int]:
        """Get frame dimensions."""
        return self.width, self.height

    def get_frame_timestamp(self) -> float:
        """Get timestamp of the last captured frame."""
        with self._lock:
            return self._frame_timestamp

    def get_frame_id(self) -> int:
        """Get the last frame ID."""
        with self._lock:
            return self._frame_id

    def get_actual_fps(self) -> float:
        """Get actual measured FPS."""
        return self._actual_fps

    def get_backend_info(self) -> str:
        """Return a compact description of the active camera backend."""
        return f"{self.backend_used}, mirror={self.mirror}"

    def is_available(self) -> bool:
        """Check if a new frame is available since last read."""
        with self._lock:
            return self._current_frame_rgb is not None

    def release(self):
        """Release camera resources and stop capture thread."""
        self.is_opened = False
        self.is_running = False

        self._stop_event.set()
        if self._capture_thread is not None and self._capture_thread.is_alive():
            self._capture_thread.join(timeout=2.0)
        self._capture_thread = None

        if self.cap is not None:
            self.cap.release()
            self.cap = None

        logger.info("Camera released")

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()

    def get_available_cameras(self) -> list:
        """Probe for available cameras."""
        available = []
        for i in range(5):
            cap = cv2.VideoCapture(i)
            if cap.isOpened():
                available.append(i)
                cap.release()
        return available
