"""
Computer Vision module for NeuroSense AI.
Handles real-time body posture detection and analysis using MediaPipe Pose.
"""

from .pose_detector import PoseDetector
from .posture_classifier import PostureClassifier
from .data_structures import PostureReading

__all__ = ["PoseDetector", "PostureClassifier", "PostureReading"]
