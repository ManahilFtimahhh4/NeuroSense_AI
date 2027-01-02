"""
Pose detection module using MediaPipe Tasks Pose Landmarker.
Detects human body landmarks and provides pose analysis.
Uses the new MediaPipe Tasks API (1.5.0+).
"""

import time
import cv2
import numpy as np
import mediapipe as mp
from typing import Dict, Tuple
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision
from .data_structures import Landmark
from .model_manager import ensure_model_available


class PoseDetector:
    """
    Detects human body pose using MediaPipe Tasks Pose Landmarker.
    Extracts landmarks and provides access to pose data.
    """

    # MediaPipe Pose landmark names (subset relevant to posture analysis)
    LANDMARK_NAMES = {
        0: "nose",
        11: "left_shoulder",
        12: "right_shoulder",
        13: "left_elbow",
        14: "right_elbow",
        15: "left_wrist",
        16: "right_wrist",
        23: "left_hip",
        24: "right_hip",
        25: "left_knee",
        26: "right_knee",
        27: "left_ankle",
        28: "right_ankle",
    }

    # Essential landmarks for posture classification
    REQUIRED_LANDMARKS = {"nose", "left_shoulder", "right_shoulder", "left_hip", "right_hip"}

    # Optional landmarks for enhanced features
    OPTIONAL_LANDMARKS = {
        "left_elbow",
        "right_elbow",
        "left_wrist",
        "right_wrist",
        "left_knee",
        "right_knee",
        "left_ankle",
        "right_ankle",
    }

    def __init__(self, visibility_threshold: float = 0.5, model_name: str = "pose_landmarker_full.task"):
        """
        Initialize MediaPipe Tasks Pose Landmarker in VIDEO mode.

        VIDEO mode processes frames synchronously and uses timestamps to
        track the person between frames (smoother than IMAGE mode).

        Args:
            visibility_threshold: Confidence threshold for landmark visibility (0-1)
            model_name: Model file name in backend/computer_vision/models/
        """
        self.visibility_threshold = visibility_threshold

        # Ensure model is available (downloads if necessary)
        model_path = ensure_model_available(model_name)

        options = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_segmentation_masks=False,
        )
        self.detector = vision.PoseLandmarker.create_from_options(options)

        # VIDEO mode requires strictly increasing timestamps in milliseconds
        self._start_time = time.monotonic()
        self._last_timestamp_ms = -1

    def detect(self, frame: np.ndarray) -> Tuple[Dict[str, Landmark], bool]:
        """
        Detect pose landmarks in a frame using MediaPipe Tasks.
        
        Args:
            frame: Input image frame (BGR format from OpenCV)
            
        Returns:
            Tuple of (landmarks dict, person_detected bool)
            landmarks: Dict mapping landmark name to Landmark object
            person_detected: Whether a person was detected
        """
        # Convert BGR to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # MediaPipe needs a contiguous RGB array
        rgb_frame = np.ascontiguousarray(rgb_frame)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        # Strictly increasing timestamp required by VIDEO mode
        timestamp_ms = int((time.monotonic() - self._start_time) * 1000)
        if timestamp_ms <= self._last_timestamp_ms:
            timestamp_ms = self._last_timestamp_ms + 1
        self._last_timestamp_ms = timestamp_ms

        detection_result = self.detector.detect_for_video(mp_image, timestamp_ms)

        landmarks = {}
        if not detection_result.pose_landmarks:
            return landmarks, False

        # First (and only) detected person
        pose_landmarks = detection_result.pose_landmarks[0]

        for idx, lm in enumerate(pose_landmarks):
            if idx not in self.LANDMARK_NAMES:
                continue
            # Tasks API may return None for visibility; treat as 0
            visibility = lm.visibility if lm.visibility is not None else 0.0
            # Only keep landmarks the model is confident about, so the
            # classifier never uses unreliable points.
            if visibility < self.visibility_threshold:
                continue
            name = self.LANDMARK_NAMES[idx]
            landmarks[name] = Landmark(
                x=float(lm.x),
                y=float(lm.y),
                z=float(lm.z),
                visibility=float(visibility),
                name=name,
            )

        return landmarks, True

    def draw_skeleton(self, frame: np.ndarray, landmarks: Dict[str, Landmark]) -> np.ndarray:
        """
        Draw skeleton and landmarks on frame.
        
        Args:
            frame: Input image frame
            landmarks: Dict of detected landmarks
            
        Returns:
            Frame with drawn skeleton
        """
        if not landmarks:
            return frame

        frame_h, frame_w, _ = frame.shape

        # Define skeleton connections (pairs of landmark names to connect)
        skeleton_connections = [
            ("nose", "left_shoulder"),
            ("nose", "right_shoulder"),
            ("left_shoulder", "right_shoulder"),
            ("left_shoulder", "left_elbow"),
            ("left_elbow", "left_wrist"),
            ("right_shoulder", "right_elbow"),
            ("right_elbow", "right_wrist"),
            ("left_shoulder", "left_hip"),
            ("right_shoulder", "right_hip"),
            ("left_hip", "right_hip"),
            ("left_hip", "left_knee"),
            ("left_knee", "left_ankle"),
            ("right_hip", "right_knee"),
            ("right_knee", "right_ankle"),
        ]

        # Draw connections
        for start_name, end_name in skeleton_connections:
            if start_name in landmarks and end_name in landmarks:
                start = landmarks[start_name]
                end = landmarks[end_name]

                # Check visibility threshold
                if start.visibility >= self.visibility_threshold and end.visibility >= self.visibility_threshold:
                    start_pos = (int(start.x * frame_w), int(start.y * frame_h))
                    end_pos = (int(end.x * frame_w), int(end.y * frame_h))
                    cv2.line(frame, start_pos, end_pos, (0, 255, 0), 2)

        # Draw landmarks (circles)
        for lm in landmarks.values():
            if lm.visibility >= self.visibility_threshold:
                pos = (int(lm.x * frame_w), int(lm.y * frame_h))
                # Color based on visibility: green for high confidence, yellow for medium
                color = (0, 255, 0) if lm.visibility > 0.7 else (0, 255, 255)
                cv2.circle(frame, pos, 4, color, -1)

        return frame

    def get_visible_landmarks(self, landmarks: Dict[str, Landmark]) -> Dict[str, Landmark]:
        """
        Filter landmarks by visibility threshold.
        
        Args:
            landmarks: All detected landmarks
            
        Returns:
            Dict of landmarks above visibility threshold
        """
        return {
            name: lm
            for name, lm in landmarks.items()
            if lm.visibility >= self.visibility_threshold
        }

    def are_required_landmarks_visible(self, landmarks: Dict[str, Landmark]) -> bool:
        """
        Check if all required landmarks for posture classification are visible.
        
        Args:
            landmarks: Detected landmarks
            
        Returns:
            True if all required landmarks are visible
        """
        visible_names = set(landmarks.keys())
        return self.REQUIRED_LANDMARKS.issubset(visible_names)

    def are_all_landmarks_visible(self, landmarks: Dict[str, Landmark]) -> bool:
        """
        Check if all important landmarks are visible.
        
        Args:
            landmarks: Detected landmarks
            
        Returns:
            True if all defined landmarks are visible
        """
        visible_names = set(landmarks.keys())
        all_names = set(self.LANDMARK_NAMES.values())
        return all_names.issubset(visible_names)

    def release(self):
        """Clean up resources."""
        if self.detector is not None:
            self.detector.close()
            self.detector = None
