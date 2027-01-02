"""
Posture classification module.
Implements rule-based posture classification with configurable thresholds.
Calculates posture features and classifies body posture into categories.
"""

import math
from typing import Dict, Optional
from .data_structures import Landmark, PostureFeatures


class PostureClassifier:
    """
    Classifies posture based on body landmarks.
    Uses configurable thresholds for rule-based classification.
    
    DISCLAIMER: These are heuristic estimates based on 2D video analysis,
    NOT medical measurements. Use for general monitoring only.
    """

    # Posture labels
    POSTURE_UPRIGHT = "Upright"
    POSTURE_SLOUCHING = "Slouching"
    POSTURE_LEANING_LEFT = "Leaning Left"
    POSTURE_LEANING_RIGHT = "Leaning Right"
    POSTURE_UNKNOWN = "Unknown"

    def __init__(
        self,
        shoulder_alignment_threshold: float = 0.03,
        head_offset_threshold: float = 0.08,
        torso_lean_threshold: float = 0.15,
    ):
        """
        Initialize posture classifier with configurable thresholds.
        
        Args:
            shoulder_alignment_threshold: Max difference between shoulders for upright (0-1 normalized)
            head_offset_threshold: Max horizontal offset for centered head (0-1 normalized)
            torso_lean_threshold: Max torso inclination angle for upright (degrees)
        """
        self.shoulder_alignment_threshold = shoulder_alignment_threshold
        self.head_offset_threshold = head_offset_threshold
        self.torso_lean_threshold = torso_lean_threshold

    def calculate_features(self, landmarks: Dict[str, Landmark]) -> PostureFeatures:
        """
        Calculate posture features from landmarks.
        
        Args:
            landmarks: Dict of detected landmarks
            
        Returns:
            PostureFeatures object with calculated values
        """
        # Check required landmarks
        required_names = {"nose", "left_shoulder", "right_shoulder", "left_hip", "right_hip"}
        visible_names = set(landmarks.keys())
        all_visible = False
        required_visible = required_names.issubset(visible_names)

        if not required_visible:
            return PostureFeatures(
                shoulder_alignment=None,
                head_offset_from_shoulders=None,
                torso_inclination=None,
                all_visible=all_visible,
                required_visible=required_visible,
            )

        # Calculate features
        shoulder_alignment = self._calculate_shoulder_alignment(landmarks)
        head_offset = self._calculate_head_offset(landmarks)
        torso_inclination = self._calculate_torso_inclination(landmarks)

        all_visible = visible_names == {"nose", "left_shoulder", "right_shoulder", "left_hip", "right_hip"}

        return PostureFeatures(
            shoulder_alignment=shoulder_alignment,
            head_offset_from_shoulders=head_offset,
            torso_inclination=torso_inclination,
            all_visible=all_visible,
            required_visible=required_visible,
        )

    def classify(self, landmarks: Dict[str, Landmark]) -> str:
        """
        Classify posture into categories based on landmarks.
        
        Args:
            landmarks: Dict of detected landmarks
            
        Returns:
            Posture label string
        """
        features = self.calculate_features(landmarks)

        # Cannot classify without required landmarks
        if not features.required_visible:
            return self.POSTURE_UNKNOWN

        # Rule-based classification
        # 1. Check shoulder alignment
        if features.shoulder_alignment is not None:
            if features.shoulder_alignment > self.shoulder_alignment_threshold:
                # Shoulders are misaligned, determine which side is higher
                left_shoulder = landmarks.get("left_shoulder")
                right_shoulder = landmarks.get("right_shoulder")
                if left_shoulder and right_shoulder:
                    if left_shoulder.y < right_shoulder.y:
                        return self.POSTURE_LEANING_LEFT
                    else:
                        return self.POSTURE_LEANING_RIGHT

        # 2. Check torso inclination (slouching detection)
        if features.torso_inclination is not None:
            if features.torso_inclination > self.torso_lean_threshold:
                return self.POSTURE_SLOUCHING

        # 3. Check head position relative to shoulders
        if features.head_offset_from_shoulders is not None:
            if features.head_offset_from_shoulders > self.head_offset_threshold:
                nose = landmarks.get("nose")
                if nose:
                    shoulders_center_x = (
                        landmarks["left_shoulder"].x + landmarks["right_shoulder"].x
                    ) / 2
                    if nose.x < shoulders_center_x:
                        return self.POSTURE_LEANING_LEFT
                    else:
                        return self.POSTURE_LEANING_RIGHT

        # Default to upright if no slouching detected and alignment is good
        return self.POSTURE_UPRIGHT

    def _calculate_shoulder_alignment(self, landmarks: Dict[str, Landmark]) -> float:
        """
        Calculate shoulder alignment (difference in Y position).
        
        Returns:
            Normalized difference (0-1) between shoulder heights
        """
        left_shoulder = landmarks.get("left_shoulder")
        right_shoulder = landmarks.get("right_shoulder")

        if not left_shoulder or not right_shoulder:
            return None

        # Absolute difference in Y (height)
        return abs(left_shoulder.y - right_shoulder.y)

    def _calculate_head_offset(self, landmarks: Dict[str, Landmark]) -> float:
        """
        Calculate horizontal head offset from shoulders center.
        
        Returns:
            Normalized distance (0-1) from shoulders midpoint
        """
        nose = landmarks.get("nose")
        left_shoulder = landmarks.get("left_shoulder")
        right_shoulder = landmarks.get("right_shoulder")

        if not all([nose, left_shoulder, right_shoulder]):
            return None

        # Calculate shoulders center
        shoulders_center_x = (left_shoulder.x + right_shoulder.x) / 2

        # Horizontal distance from nose to shoulders center
        return abs(nose.x - shoulders_center_x)

    def _calculate_torso_inclination(self, landmarks: Dict[str, Landmark]) -> Optional[float]:
        """
        Calculate torso inclination angle.
        Uses shoulders and hips to determine forward/backward lean.
        
        Returns:
            Inclination angle in degrees (0 = upright)
        """
        left_shoulder = landmarks.get("left_shoulder")
        right_shoulder = landmarks.get("right_shoulder")
        left_hip = landmarks.get("left_hip")
        right_hip = landmarks.get("right_hip")

        if not all([left_shoulder, right_shoulder, left_hip, right_hip]):
            return None

        # Calculate average shoulder position
        shoulders_center_y = (left_shoulder.y + right_shoulder.y) / 2
        hips_center_y = (left_hip.y + right_hip.y) / 2

        # Calculate average X positions (for horizontal reference)
        shoulders_center_x = (left_shoulder.x + right_shoulder.x) / 2
        hips_center_x = (left_hip.x + right_hip.x) / 2

        # Calculate angle: atan2(vertical_distance, horizontal_distance)
        # Positive angle = forward lean (slouching), negative = backward lean
        dy = hips_center_y - shoulders_center_y
        dx = hips_center_x - shoulders_center_x

        # Convert to degrees (atan2 returns -180 to 180)
        angle_rad = math.atan2(dy, dx)
        angle_deg = math.degrees(angle_rad)

        # For upright posture, shoulders and hips are vertically aligned
        # This corresponds to angle of 90 degrees (pointing straight down)
        # Slouching moves the angle toward 0-45 degrees (hips move forward)
        # We measure deviation from the ideal 90-degree alignment
        normalized_angle = abs(angle_deg - 90)

        return normalized_angle

    def get_config(self) -> Dict:
        """
        Get current classifier configuration.
        Useful for logging and debugging.
        
        Returns:
            Dict of configuration parameters
        """
        return {
            "shoulder_alignment_threshold": self.shoulder_alignment_threshold,
            "head_offset_threshold": self.head_offset_threshold,
            "torso_lean_threshold": self.torso_lean_threshold,
        }
