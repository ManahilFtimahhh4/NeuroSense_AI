"""
Standalone tests for posture classification.
Does not require cv2 or mediapipe, only tests business logic.
"""

import unittest
import math
import sys
from dataclasses import dataclass


@dataclass
class Landmark:
    """Represents a single pose landmark with position and visibility."""
    x: float
    y: float
    z: float
    visibility: float
    name: str = ""


class StandalonePostureClassifier:
    """Standalone version without external dependencies for testing."""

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
        self.shoulder_alignment_threshold = shoulder_alignment_threshold
        self.head_offset_threshold = head_offset_threshold
        self.torso_lean_threshold = torso_lean_threshold

    def _calculate_shoulder_alignment(self, landmarks: dict) -> float:
        """Calculate shoulder alignment (difference in Y position)."""
        left_shoulder = landmarks.get("left_shoulder")
        right_shoulder = landmarks.get("right_shoulder")

        if not left_shoulder or not right_shoulder:
            return None

        return abs(left_shoulder.y - right_shoulder.y)

    def _calculate_head_offset(self, landmarks: dict) -> float:
        """Calculate horizontal head offset from shoulders center."""
        nose = landmarks.get("nose")
        left_shoulder = landmarks.get("left_shoulder")
        right_shoulder = landmarks.get("right_shoulder")

        if not all([nose, left_shoulder, right_shoulder]):
            return None

        shoulders_center_x = (left_shoulder.x + right_shoulder.x) / 2
        return abs(nose.x - shoulders_center_x)

    def _calculate_torso_inclination(self, landmarks: dict) -> float:
        """Calculate torso inclination angle."""
        left_shoulder = landmarks.get("left_shoulder")
        right_shoulder = landmarks.get("right_shoulder")
        left_hip = landmarks.get("left_hip")
        right_hip = landmarks.get("right_hip")

        if not all([left_shoulder, right_shoulder, left_hip, right_hip]):
            return None

        shoulders_center_y = (left_shoulder.y + right_shoulder.y) / 2
        hips_center_y = (left_hip.y + right_hip.y) / 2
        shoulders_center_x = (left_shoulder.x + right_shoulder.x) / 2
        hips_center_x = (left_hip.x + right_hip.x) / 2

        dy = hips_center_y - shoulders_center_y
        dx = hips_center_x - shoulders_center_x

        angle_rad = math.atan2(dy, dx)
        angle_deg = math.degrees(angle_rad)

        # For upright posture, shoulders and hips are vertically aligned
        # This corresponds to angle of 90 degrees (pointing straight down)
        # Slouching moves the angle toward 0-45 degrees (hips move forward)
        normalized_angle = abs(angle_deg - 90)
        return normalized_angle

    def calculate_features(self, landmarks: dict) -> dict:
        """Calculate posture features from landmarks."""
        required_names = {"nose", "left_shoulder", "right_shoulder", "left_hip", "right_hip"}
        visible_names = set(landmarks.keys())
        required_visible = required_names.issubset(visible_names)

        if not required_visible:
            return {
                "shoulder_alignment": None,
                "head_offset_from_shoulders": None,
                "torso_inclination": None,
                "required_visible": False,
            }

        return {
            "shoulder_alignment": self._calculate_shoulder_alignment(landmarks),
            "head_offset_from_shoulders": self._calculate_head_offset(landmarks),
            "torso_inclination": self._calculate_torso_inclination(landmarks),
            "required_visible": True,
        }

    def classify(self, landmarks: dict) -> str:
        """Classify posture into categories."""
        features = self.calculate_features(landmarks)

        if not features["required_visible"]:
            return self.POSTURE_UNKNOWN

        if features["shoulder_alignment"] is not None:
            if features["shoulder_alignment"] > self.shoulder_alignment_threshold:
                left_shoulder = landmarks.get("left_shoulder")
                right_shoulder = landmarks.get("right_shoulder")
                if left_shoulder and right_shoulder:
                    if left_shoulder.y < right_shoulder.y:
                        return self.POSTURE_LEANING_LEFT
                    else:
                        return self.POSTURE_LEANING_RIGHT

        if features["torso_inclination"] is not None:
            if features["torso_inclination"] > self.torso_lean_threshold:
                return self.POSTURE_SLOUCHING

        if features["head_offset_from_shoulders"] is not None:
            if features["head_offset_from_shoulders"] > self.head_offset_threshold:
                nose = landmarks.get("nose")
                if nose:
                    shoulders_center_x = (
                        landmarks["left_shoulder"].x + landmarks["right_shoulder"].x
                    ) / 2
                    if nose.x < shoulders_center_x:
                        return self.POSTURE_LEANING_LEFT
                    else:
                        return self.POSTURE_LEANING_RIGHT

        return self.POSTURE_UPRIGHT


class TestPostureClassification(unittest.TestCase):
    """Test posture classification."""

    def setUp(self):
        self.classifier = StandalonePostureClassifier()

    def _create_landmark(self, x: float, y: float, name: str = "") -> Landmark:
        return Landmark(x=x, y=y, z=0.0, visibility=0.9, name=name)

    def _create_upright_landmarks(self) -> dict:
        return {
            "nose": self._create_landmark(0.5, 0.2),
            "left_shoulder": self._create_landmark(0.4, 0.3),
            "right_shoulder": self._create_landmark(0.6, 0.3),
            "left_hip": self._create_landmark(0.4, 0.6),
            "right_hip": self._create_landmark(0.6, 0.6),
        }

    def test_classify_upright(self):
        """Test classification of upright posture."""
        landmarks = self._create_upright_landmarks()
        posture = self.classifier.classify(landmarks)
        self.assertEqual(posture, "Upright")
        print(f"[PASS] Upright classification test: {posture}")

    def test_shoulder_alignment_calculation(self):
        """Test shoulder alignment calculation."""
        landmarks = self._create_upright_landmarks()
        alignment = self.classifier._calculate_shoulder_alignment(landmarks)
        self.assertAlmostEqual(alignment, 0.0, places=5)
        print(f"[PASS] Shoulder alignment test: {alignment:.4f}")

    def test_head_offset_calculation(self):
        """Test head offset from shoulders calculation."""
        landmarks = self._create_upright_landmarks()
        offset = self.classifier._calculate_head_offset(landmarks)
        self.assertAlmostEqual(offset, 0.0, places=5)
        print(f"[PASS] Head offset test: {offset:.4f}")

    def test_classify_leaning_left(self):
        """Test classification of leaning left."""
        landmarks = self._create_upright_landmarks()
        landmarks["left_shoulder"].y = 0.2
        posture = self.classifier.classify(landmarks)
        self.assertEqual(posture, "Leaning Left")
        print(f"[PASS] Leaning left classification test: {posture}")

    def test_classify_leaning_right(self):
        """Test classification of leaning right."""
        landmarks = self._create_upright_landmarks()
        landmarks["right_shoulder"].y = 0.2
        posture = self.classifier.classify(landmarks)
        self.assertEqual(posture, "Leaning Right")
        print(f"[PASS] Leaning right classification test: {posture}")

    def test_classify_missing_landmarks(self):
        """Test classification with insufficient landmarks."""
        landmarks = {
            "nose": self._create_landmark(0.5, 0.2),
            "left_shoulder": self._create_landmark(0.4, 0.3),
        }
        posture = self.classifier.classify(landmarks)
        self.assertEqual(posture, "Unknown")
        print(f"[PASS] Missing landmarks test: {posture}")

    def test_torso_inclination_upright(self):
        """Test torso inclination for upright posture."""
        landmarks = self._create_upright_landmarks()
        inclination = self.classifier._calculate_torso_inclination(landmarks)
        self.assertLess(inclination, 15, "Upright posture should have low inclination")
        print(f"[PASS] Torso inclination (upright) test: {inclination:.2f} deg")


def run_standalone_tests():
    """Run all tests."""
    print("=" * 70)
    print("NeuroSense Computer Vision - Standalone Posture Classification Tests")
    print("=" * 70)
    print()
    
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromTestCase(TestPostureClassification)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    print()
    print("=" * 70)
    if result.wasSuccessful():
        print("[PASS] ALL TESTS PASSED")
        print(f"  Tests run: {result.testsRun}")
    else:
        print("[FAIL] SOME TESTS FAILED")
        print(f"  Tests run: {result.testsRun}")
        print(f"  Failures: {len(result.failures)}")
        print(f"  Errors: {len(result.errors)}")
    print("=" * 70)
    
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(run_standalone_tests())
