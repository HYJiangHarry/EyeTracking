"""
Data logging module - records and saves gaze data

Saves gaze data to CSV and JSON formats.
"""

import os
import json
import time
import pandas as pd
from typing import List, Dict, Optional
from dataclasses import dataclass
from datetime import datetime
import numpy as np


class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.bool_,)):
            return bool(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


@dataclass
class GazeRecord:
    """Single gaze record"""
    timestamp: float
    gaze_x: float
    gaze_y: float
    on_image: bool
    confidence: float
    frame_id: int = 0
    display_x: float = 0.5
    display_y: float = 0.5
    raw_x: float = 0.5
    raw_y: float = 0.5
    calibration_x: float = 0.5
    calibration_y: float = 0.5
    stable: bool = True


class DataLogger:
    """
    Data logger for gaze tracking

    Records gaze data during tracking session and saves to files.
    """

    def __init__(self, output_dir: str = None):
        """
        Initialize data logger

        Args:
            output_dir: Directory for output files
        """
        if output_dir is None:
            from config import OUTPUT_DIR
            output_dir = OUTPUT_DIR

        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

        self.session_id = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.records: List[GazeRecord] = []
        self.is_recording = False
        self.start_time = None
        self.frame_count = 0

        self.image_path: Optional[str] = None
        self.image_size: Optional[tuple] = None

    def start_recording(self, image_path: str = None, image_size: tuple = None):
        """Start recording session"""
        self.is_recording = True
        self.start_time = time.time()
        self.frame_count = 0
        self.records = []
        self.session_id = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.image_path = image_path
        self.image_size = image_size

    def stop_recording(self):
        """Stop recording session"""
        self.is_recording = False

    def add_gaze_record(self, gaze_x: float, gaze_y: float, on_image: bool, confidence: float,
                        display_x: float = None, display_y: float = None,
                        raw_x: float = None, raw_y: float = None,
                        calibration_x: float = None, calibration_y: float = None,
                        stable: bool = True):
        """
        Add a gaze record

        Args:
            gaze_x: Normalized gaze x (0-1)
            gaze_y: Normalized gaze y (0-1)
            on_image: Whether gaze is within image bounds
            confidence: Gaze estimation confidence
        """
        if not self.is_recording:
            return

        timestamp = time.time() - self.start_time if self.start_time else 0

        record = GazeRecord(
            timestamp=timestamp,
            gaze_x=gaze_x,
            gaze_y=gaze_y,
            on_image=on_image,
            confidence=confidence,
            frame_id=self.frame_count,
            display_x=gaze_x if display_x is None else display_x,
            display_y=gaze_y if display_y is None else display_y,
            raw_x=gaze_x if raw_x is None else raw_x,
            raw_y=gaze_y if raw_y is None else raw_y,
            calibration_x=gaze_x if calibration_x is None else calibration_x,
            calibration_y=gaze_y if calibration_y is None else calibration_y,
            stable=stable
        )

        self.records.append(record)
        self.frame_count += 1

    def get_records(self) -> List[GazeRecord]:
        """Get all recorded gaze records"""
        return self.records

    def get_gaze_points(self) -> List[tuple]:
        """Get list of (x, y) gaze points"""
        return [(r.gaze_x, r.gaze_y) for r in self.records if r.on_image and r.confidence > 0.5]

    def get_valid_points(self, confidence_threshold: float = 0.5) -> List[tuple]:
        """Get gaze points with confidence above threshold"""
        return [
            (r.gaze_x, r.gaze_y)
            for r in self.records
            if r.on_image and r.confidence >= confidence_threshold
        ]

    def get_all_points(self) -> List[tuple]:
        """Get all recorded gaze points regardless of confidence or on_image status"""
        return [(r.gaze_x, r.gaze_y) for r in self.records]

    def save_csv(self, filename: str = None) -> str:
        """
        Save gaze data to CSV file

        Args:
            filename: Optional custom filename

        Returns:
            Path to saved file
        """
        if filename is None:
            filename = f'gaze_data_{self.session_id}.csv'

        filepath = os.path.join(self.output_dir, filename)

        data = {
            'timestamp': [r.timestamp for r in self.records],
            'gaze_x': [r.gaze_x for r in self.records],
            'gaze_y': [r.gaze_y for r in self.records],
            'on_image': [r.on_image for r in self.records],
            'confidence': [r.confidence for r in self.records],
            'frame_id': [r.frame_id for r in self.records],
            'display_x': [r.display_x for r in self.records],
            'display_y': [r.display_y for r in self.records],
            'raw_x': [r.raw_x for r in self.records],
            'raw_y': [r.raw_y for r in self.records],
            'calibration_x': [r.calibration_x for r in self.records],
            'calibration_y': [r.calibration_y for r in self.records],
            'stable': [r.stable for r in self.records]
        }

        df = pd.DataFrame(data)
        df.to_csv(filepath, index=False)

        return filepath

    def save_json(self, filename: str = None) -> str:
        """
        Save gaze data to JSON file

        Args:
            filename: Optional custom filename

        Returns:
            Path to saved file
        """
        if filename is None:
            filename = f'gaze_data_{self.session_id}.json'

        filepath = os.path.join(self.output_dir, filename)

        metadata = {
            'session_id': self.session_id,
            'recording_start': datetime.fromtimestamp(self.start_time).isoformat() if self.start_time else None,
            'total_frames': self.frame_count,
            'total_records': len(self.records),
            'image_path': self.image_path,
            'image_size': self.image_size,
            'duration': self.records[-1].timestamp if self.records else 0
        }

        gaze_data = [
            {
                'timestamp': r.timestamp,
                'gaze_x': r.gaze_x,
                'gaze_y': r.gaze_y,
                'on_image': r.on_image,
                'confidence': r.confidence,
                'frame_id': r.frame_id,
                'display_x': r.display_x,
                'display_y': r.display_y,
                'raw_x': r.raw_x,
                'raw_y': r.raw_y,
                'calibration_x': r.calibration_x,
                'calibration_y': r.calibration_y,
                'stable': r.stable
            }
            for r in self.records
        ]

        output = {
            'metadata': metadata,
            'gaze_data': gaze_data
        }

        with open(filepath, 'w') as f:
            json.dump(output, f, indent=2, cls=NumpyEncoder)

        return filepath

    def save_all(self) -> Dict[str, str]:
        """
        Save all data to CSV and JSON

        Returns:
            Dict with paths to saved files
        """
        csv_path = self.save_csv()
        json_path = self.save_json()

        return {
            'csv': csv_path,
            'json': json_path
        }

    def get_statistics(self) -> Dict:
        """Get recording statistics"""
        if not self.records:
            return {
                'total_points': 0,
                'valid_points': 0,
                'on_image_count': 0,
                'off_image_count': 0,
                'duration': 0,
                'avg_confidence': 0,
                'fps': 0
            }

        valid_points = self.get_valid_points()
        on_img = sum(1 for r in self.records if r.on_image)
        off_img = len(self.records) - on_img

        return {
            'total_points': len(self.records),
            'valid_points': len(valid_points),
            'on_image_count': on_img,
            'off_image_count': off_img,
            'duration': self.records[-1].timestamp if self.records else 0,
            'avg_confidence': np.mean([r.confidence for r in self.records]) if self.records else 0,
            'fps': self.frame_count / (self.records[-1].timestamp if self.records else 1)
        }

    def clear(self):
        """Clear all records"""
        self.records = []
        self.frame_count = 0
        self.start_time = None
        self.session_id = datetime.now().strftime('%Y%m%d_%H%M%S')

    def records_count(self) -> int:
        """Get total number of records."""
        return len(self.records)
