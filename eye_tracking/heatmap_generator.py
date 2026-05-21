"""
Heatmap generation module

Generates gaze heatmap, overlay, and scatter plot from gaze data.
Supports both batch (post-recording) and incremental (real-time) modes.
"""

import os
import numpy as np
import cv2
from PIL import Image
import matplotlib.pyplot as plt
from typing import List, Tuple, Optional, Dict
from scipy.ndimage import gaussian_filter
from collections import deque
import time

from config import HEATMAP_SIGMA, HEATMAP_ALPHA, HEATMAP_COLORMAP, HEATMAP_DPI, HEATMAP_DECAY_FACTOR, HEATMAP_DOWNSAMPLE_FACTOR


class HeatmapGenerator:
    """
    Heatmap generator for eye tracking data.

    Generates:
    - Raw heatmap from gaze points
    - Overlay heatmap on original image
    - Scatter plot of gaze points

    Supports both batch mode (post-recording) and incremental mode (real-time).
    """

    def __init__(self, output_dir: str = None):
        """
        Initialize heatmap generator.

        Args:
            output_dir: Directory for output files
        """
        if output_dir is None:
            from config import OUTPUT_DIR
            output_dir = OUTPUT_DIR

        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

        self.sigma = HEATMAP_SIGMA
        self.alpha = HEATMAP_ALPHA
        self.colormap = HEATMAP_COLORMAP
        self.dpi = HEATMAP_DPI
        self.downsample_factor = HEATMAP_DOWNSAMPLE_FACTOR
        self.decay_factor = HEATMAP_DECAY_FACTOR

        # Real-time incremental heatmap state
        self._realtime_heatmap: Optional[np.ndarray] = None
        self._realtime_image_size: Optional[Tuple[int, int]] = None
        self._realtime_gaze_history: deque = deque(maxlen=500)
        self._realtime_last_decay = time.time()

    def generate_heatmap(self, gaze_points: List[Tuple[float, float]],
                         image_size: Tuple[int, int]) -> np.ndarray:
        """
        Generate heatmap from gaze points.

        Args:
            gaze_points: List of (x, y) normalized coordinates (0-1)
            image_size: (width, height) of output image

        Returns:
            Heatmap array (height, width), values in [0, 1]
        """
        width, height = image_size

        if width <= 0 or height <= 0:
            return np.zeros((1, 1), dtype=np.float32)

        heatmap = np.zeros((height, width), dtype=np.float32)

        for x, y in gaze_points:
            px = int(x * width)
            py = int(y * height)
            if 0 <= px < width and 0 <= py < height:
                heatmap[py, px] += 1.0

        if heatmap.max() > 0:
            heatmap = heatmap / heatmap.max()

        heatmap = gaussian_filter(heatmap, sigma=self.sigma)

        if heatmap.max() > 0:
            heatmap = heatmap / heatmap.max()

        return heatmap

    def generate_heatmap_from_mask(self, gaze_mask: np.ndarray) -> np.ndarray:
        """
        Generate heatmap directly from a pre-computed accumulation mask.

        Faster than generate_heatmap for large point counts since
        we skip the per-point loop.
        """
        if gaze_mask.max() > 0:
            mask_normalized = gaze_mask / gaze_mask.max()
        else:
            mask_normalized = gaze_mask.astype(np.float32)

        heatmap = gaussian_filter(mask_normalized, sigma=self.sigma)

        if heatmap.max() > 0:
            heatmap = heatmap / heatmap.max()

        return heatmap

    def create_heatmap_image(self, heatmap: np.ndarray, colormap: str = None) -> np.ndarray:
        """
        Create colored heatmap image.

        Args:
            heatmap: Raw heatmap array (values 0-1)
            colormap: Matplotlib colormap name

        Returns:
            RGB heatmap image (uint8)
        """
        if colormap is None:
            colormap = self.colormap

        try:
            cmap = plt.colormaps[colormap]
        except (ValueError, KeyError):
            cmap = plt.colormaps['jet']

        # Handle edge case where heatmap is all zeros
        if heatmap.max() == 0:
            return np.zeros((heatmap.shape[0], heatmap.shape[1], 3), dtype=np.uint8)

        heatmap_normalized = (heatmap * 255).astype(np.uint8)

        colored = cmap(heatmap_normalized)
        colored = (colored[:, :, :3] * 255).astype(np.uint8)

        return colored

    def generate_overlay(self, original_image: np.ndarray, heatmap: np.ndarray,
                         alpha: float = None) -> np.ndarray:
        """
        Create overlay of heatmap on original image.

        Args:
            original_image: Original image array
            heatmap: Raw heatmap array
            alpha: Blend factor (0-1)

        Returns:
            Overlay image
        """
        if alpha is None:
            alpha = self.alpha

        heatmap_colored = self.create_heatmap_image(heatmap)

        if original_image.shape[:2] != heatmap_colored.shape[:2]:
            heatmap_colored = cv2.resize(heatmap_colored, (original_image.shape[1], original_image.shape[0]))

        if len(original_image.shape) == 2:
            original_image = cv2.cvtColor(original_image, cv2.COLOR_GRAY2RGB)
        elif original_image.shape[2] == 4:
            original_image = cv2.cvtColor(original_image, cv2.COLOR_BGRA2RGB)
        elif original_image.shape[2] == 3:
            original_image = cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB)

        overlay = cv2.addWeighted(original_image, 1 - alpha, heatmap_colored, alpha, 0)

        return overlay

    def generate_scatter_plot(self, gaze_points: List[Tuple[float, float]],
                              image_size: Tuple[int, int],
                              original_image: np.ndarray = None) -> np.ndarray:
        """
        Generate scatter plot of gaze points.

        Args:
            gaze_points: List of (x, y) normalized coordinates
            image_size: (width, height)
            original_image: Optional background image

        Returns:
            Scatter plot image
        """
        width, height = image_size

        if width <= 0 or height <= 0:
            return np.zeros((100, 100, 3), dtype=np.uint8)

        if original_image is not None:
            if len(original_image.shape) == 3 and original_image.shape[2] == 3:
                background = original_image.copy()
            else:
                background = cv2.cvtColor(original_image, cv2.COLOR_GRAY2RGB)
        else:
            background = np.ones((height, width, 3), dtype=np.uint8) * 255

        for i, (x, y) in enumerate(gaze_points):
            px = int(x * width)
            py = int(y * height)

            # Variable radius based on gaze density (more points = larger dot)
            cv2.circle(background, (px, py), 5, (255, 0, 0), -1)

            # Add subtle glow for each point
            if len(gaze_points) < 200:  # Only for sparse data
                cv2.circle(background, (px, py), 10, (0, 0, 255, 50), 1)

        return background

    def init_realtime_heatmap(self, image_size: Tuple[int, int]):
        """
        Initialize the real-time (incremental) heatmap.

        Args:
            image_size: (width, height) of target image
        """
        self._realtime_image_size = image_size
        width, height = image_size
        self._realtime_heatmap = np.zeros((height, width), dtype=np.float32)
        self._realtime_gaze_history.clear()
        self._realtime_last_decay = time.time()

    def update_realtime_heatmap(self, gaze_x: float, gaze_y: float,
                                 on_image: bool = True) -> Optional[np.ndarray]:
        """
        Incrementally update the real-time heatmap with a new gaze point.

        Applies decay periodically to fade old fixation points.

        Args:
            gaze_x: Normalized x (0-1)
            gaze_y: Normalized y (0-1)
            on_image: Whether gaze is within image bounds

        Returns:
            Updated RGB heatmap overlay, or None if not on image
        """
        if self._realtime_image_size is None:
            return None

        width, height = self._realtime_image_size

        # Apply periodic decay
        now = time.time()
        if now - self._realtime_last_decay > 2.0:
            self._realtime_heatmap *= self.decay_factor
            self._realtime_last_decay = now

        if not on_image:
            return self.create_heatmap_image(self._realtime_heatmap)

        px = int(np.clip(gaze_x, 0, 1) * width)
        py = int(np.clip(gaze_y, 0, 1) * height)

        if 0 <= px < width and 0 <= py < height:
            # Add a small Gaussian blob at gaze position for smoother heatmap
            y_start = max(0, py - self.sigma)
            y_end = min(height, py + self.sigma + 1)
            x_start = max(0, px - self.sigma)
            x_end = min(width, px + self.sigma + 1)

            for y in range(y_start, y_end):
                for x in range(x_start, x_end):
                    dist_sq = (x - px) ** 2 + (y - py) ** 2
                    contribution = np.exp(-dist_sq / (2 * self.sigma ** 2))
                    self._realtime_heatmap[y, x] += contribution

            self._realtime_gaze_history.append((px, py))

        return self.create_heatmap_image(self._realtime_heatmap)

    def get_heatmap_overlay(self, original_image: np.ndarray = None) -> Optional[np.ndarray]:
        """
        Get the current real-time heatmap as an overlay on the original image.

        Args:
            original_image: Optional background image

        Returns:
            Overlay image, or None if heatmap not initialized
        """
        if self._realtime_heatmap is None:
            return None

        if original_image is None:
            return self.create_heatmap_image(self._realtime_heatmap)

        return self.generate_overlay(original_image, self._realtime_heatmap)

    def reset_realtime_heatmap(self):
        """Reset the real-time heatmap to empty state."""
        if self._realtime_image_size is not None:
            width, height = self._realtime_image_size
            self._realtime_heatmap = np.zeros((height, width), dtype=np.float32)
        self._realtime_gaze_history.clear()
        self._realtime_last_decay = time.time()

    def save_outputs(self, gaze_points: List[Tuple[float, float]],
                     image_path: str, session_id: str) -> Dict[str, str]:
        """
        Generate and save all output images.

        Args:
            gaze_points: List of gaze points
            image_path: Path to original image
            session_id: Session identifier

        Returns:
            Dict with paths to saved files
        """
        original = cv2.imread(image_path)
        if original is None:
            original = np.array(Image.open(image_path))

        if len(original.shape) == 2:
            height, width = original.shape
        elif original.shape[2] == 4:
            original = cv2.cvtColor(original, cv2.COLOR_BGRA2BGR)
            height, width = original.shape[:2]
        else:
            height, width = original.shape[:2]

        image_size = (width, height)

        heatmap = self.generate_heatmap(gaze_points, image_size)

        heatmap_path = os.path.join(self.output_dir, f'heatmap_{session_id}.png')
        heatmap_img = self.create_heatmap_image(heatmap)
        cv2.imwrite(heatmap_path, cv2.cvtColor(heatmap_img, cv2.COLOR_RGB2BGR))

        overlay_path = os.path.join(self.output_dir, f'overlay_{session_id}.png')
        overlay = self.generate_overlay(original, heatmap)
        cv2.imwrite(overlay_path, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))

        scatter_path = os.path.join(self.output_dir, f'scatter_{session_id}.png')
        scatter = self.generate_scatter_plot(gaze_points, image_size, original)
        cv2.imwrite(scatter_path, cv2.cvtColor(scatter, cv2.COLOR_RGB2BGR))

        original_path = os.path.join(self.output_dir, f'original_{session_id}.png')
        cv2.imwrite(original_path, original)

        return {
            'heatmap': heatmap_path,
            'overlay': overlay_path,
            'scatter': scatter_path,
            'original': original_path
        }

    def save_heatmap_only(self, gaze_points: List[Tuple[float, float]],
                          image_size: Tuple[int, int], filename: str) -> str:
        """Save just the heatmap image"""
        heatmap = self.generate_heatmap(gaze_points, image_size)
        heatmap_img = self.create_heatmap_image(heatmap)

        filepath = os.path.join(self.output_dir, filename)
        cv2.imwrite(filepath, cv2.cvtColor(heatmap_img, cv2.COLOR_RGB2BGR))

        return filepath

    def save_overlay_only(self, original_image: np.ndarray,
                          gaze_points: List[Tuple[float, float]], filename: str) -> str:
        """Save overlay image"""
        if len(original_image.shape) == 3 and original_image.shape[2] == 3:
            img = original_image.copy()
        else:
            img = cv2.cvtColor(original_image, cv2.COLOR_GRAY2RGB)

        width, height = img.shape[1], img.shape[0]
        heatmap = self.generate_heatmap(gaze_points, (width, height))
        overlay = self.generate_overlay(img, heatmap)

        filepath = os.path.join(self.output_dir, filename)
        cv2.imwrite(filepath, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))

        return filepath