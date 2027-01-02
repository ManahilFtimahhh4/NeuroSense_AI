"""
Unit tests for computer vision module.
Tests feature calculations and posture classification without requiring a webcam.
"""

import unittest
import math
from .data_structures import Landmark, PostureFeatures
from .posture_classifier import PostureClassifier


class TestPostureFeatureCalculations(unittest.TestCase):
    """Test posture feature calculations."""

    def setUp(self):
        """Set up test fixtures."""
        self.classifier = PostureClassifier()

    def _create_landmark(self, x: float, y: float, z: float = 0.0, visibility: float = 0.9, name: str = "") -> Landmark:
        """Helper to create a landmark."""
        return Landmark(x=x, y=y, z=z, visibility=visibility, name=name)

    def test_shoulder_alignment_calculation(self):
        """Test shoulder alignment calculation."""
        # Create landmarks with shoulders at same height
        landmarks = {
            "nose": self._create_landmark(0.5, 0.2),
            "left_shoulder": self._create_landmark(0.3, 0.3),
            "right_shoulder": self._create_landmark(0.7, 0.3),
            "left_hip": self._create_landmark(0.3, 0.6),
            "right_hip": self._create_landmark(0.7, 0.6),
        }

        alignment = self.classifier._calculate_shoulder_alignment(landmarks)
        self.assertAlmostEqual(alignment, 0.0, places=5)

        # Shoulders at different heights
        landmarks["right_shoulder"].y = 0.4
        alignment = self.classifier._calculate_shoulder_alignment(landmarks)
        self.assertAlmostEqual(alignment, 0.1, places=5)

    def test_head_offset_calculation(self):
        """Test head offset from shoulders calculation."""
        # Head centered between shoulders
        landmarks = {
            "nose": self._create_landmark(0.5, 0.2),
            "left_shoulder": self._create_landmark(0.3, 0.3),
            "right_shoulder": self._create_landmark(0.7, 0.3),
            "left_hip": self._create_landmark(0.3, 0.6),
            "right_hip": self._create_landmark(0.7, 0.6),
        }

        offset = self.classifier._calculate_head_offset(landmarks)
        self.assertAlmostEqual(offset, 0.0, places=5)

        # Head shifted left
        landmarks["nose"].x = 0.3
        offset = self.classifier._calculate_head_offset(landmarks)
        self.assertAlmostEqual(offset, 0.2, places=5)

    def test_torso_inclination_upright(self):
        """Test torso inclination for upright posture."""
        # Upright posture: shoulders and hips aligned vertically
        landmarks = {
            "nose": self._create_landmark(0.5, 0.2),
            "left_shoulder": self._create_landmark(0.4, 0.3),
            "right_shoulder": self._create_landmark(0.6, 0.3),
            "left_hip": self._create_landmark(0.4, 0.6),
            "right_hip": self._create_landmark(0.6, 0.6),
        }

        inclination = self.classifier._calculate_torso_inclination(landmarks)
        # Upright should have low inclination
        self.assertLess(inclination, 15, "Upright posture should have low inclination")

    def test_torso_inclination_slouching(self):
        """Test torso inclination for slouching posture."""
        # Slouching: hips moved forward relative to shoulders
        landmarks = {
            "nose": self._create_landmark(0.5, 0.2),
            "left_shoulder": self._create_landmark(0.4, 0.3),
            "right_shoulder": self._create_landmark(0.6, 0.3),
            "left_hip": self._create_landmark(0.5, 0.6),  # Hips forward
            "right_hip": self._create_landmark(0.7, 0.6),
        }

        inclination = self.classifier._calculate_torso_inclination(landmarks)
        self.assertIsNotNone(inclination)
        # Slouching should have higher inclination than upright

    def test_missing_landmarks(self):
        """Test handling of missing landmarks."""
        # Missing left shoulder
        landmarks = {
            "nose": self._create_landmark(0.5, 0.2),
            "right_shoulder": self._create_landmark(0.7, 0.3),
            "left_hip": self._create_landmark(0.3, 0.6),
            "right_hip": self._create_landmark(0.7, 0.6),
        }

        features = self.classifier.calculate_features(landmarks)
        self.assertFalse(features.required_visible)
        self.assertIsNone(features.shoulder_alignment)


class TestPostureClassification(unittest.TestCase):
    """Test posture classification."""

    def setUp(self):
        """Set up test fixtures."""
        self.classifier = PostureClassifier()

    def _create_landmark(self, x: float, y: float, z: float = 0.0, visibility: float = 0.9, name: str = "") -> Landmark:
        """Helper to create a landmark."""
        return Landmark(x=x, y=y, z=z, visibility=visibility, name=name)

    def _create_upright_landmarks(self) -> dict:
        """Create landmarks representing upright posture."""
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

    def test_classify_slouching(self):
        """Test classification of slouching posture."""
        landmarks = self._create_upright_landmarks()
        # Move hips forward to simulate slouching
        landmarks["left_hip"].x = 0.5
        landmarks["right_hip"].x = 0.7

        posture = self.classifier.classify(landmarks)
        # Should detect slouching due to forward hip position
        self.assertIn(posture, ["Slouching", "Leaning Right"])

    def test_classify_leaning_left(self):
        """Test classification of leaning left."""
        landmarks = self._create_upright_landmarks()
        # Raise left shoulder to simulate leaning left
        landmarks["left_shoulder"].y = 0.2

        posture = self.classifier.classify(landmarks)
        self.assertEqual(posture, "Leaning Left")

    def test_classify_leaning_right(self):
        """Test classification of leaning right."""
        landmarks = self._create_upright_landmarks()
        # Raise right shoulder to simulate leaning right
        landmarks["right_shoulder"].y = 0.2

        posture = self.classifier.classify(landmarks)
        self.assertEqual(posture, "Leaning Right")

    def test_classify_missing_landmarks(self):
        """Test classification with insufficient landmarks."""
        landmarks = {
            "nose": self._create_landmark(0.5, 0.2),
            "left_shoulder": self._create_landmark(0.4, 0.3),
            # Missing right_shoulder, hips
        }

        posture = self.classifier.classify(landmarks)
        self.assertEqual(posture, "Unknown")

    def test_classify_low_visibility(self):
        """Test classification with low visibility landmarks."""
        landmarks = {
            "nose": self._create_landmark(0.5, 0.2, visibility=0.3),  # Low visibility
            "left_shoulder": self._create_landmark(0.4, 0.3),
            "right_shoulder": self._create_landmark(0.6, 0.3),
            "left_hip": self._create_landmark(0.4, 0.6),
            "right_hip": self._create_landmark(0.6, 0.6),
        }

        # Landmark with low visibility should be filtered out by pose detector
        # This tests robustness of the classifier
        posture = self.classifier.classify(landmarks)
        # Should still return a classification or Unknown
        self.assertIsNotNone(posture)


class TestDataStructures(unittest.TestCase):
    """Test data structure conversion."""

    def test_landmark_to_dict(self):
        """Test Landmark.to_dict()."""
        landmark = Landmark(x=0.5, y=0.3, z=0.1, visibility=0.95, name="nose")
        d = landmark.to_dict()

        self.assertEqual(d["x"], 0.5)
        self.assertEqual(d["y"], 0.3)
        self.assertEqual(d["z"], 0.1)
        self.assertEqual(d["visibility"], 0.95)
        self.assertEqual(d["name"], "nose")

    def test_posture_reading_to_dict(self):
        """Test PostureReading.to_dict()."""
        from datetime import datetime
        from .data_structures import PostureReading

        landmarks = {
            "nose": Landmark(x=0.5, y=0.2, z=0.0, visibility=0.9, name="nose"),
        }

        reading = PostureReading(
            timestamp=datetime(2024, 1, 1, 12, 0, 0),
            posture_label="Upright",
            shoulder_alignment=0.01,
            head_offset_from_shoulders=0.02,
            torso_inclination=5.0,
            landmarks=landmarks,
            all_landmarks_visible=False,
            required_landmarks_visible=True,
        )

        d = reading.to_dict()

        self.assertEqual(d["posture_label"], "Upright")
        self.assertEqual(d["shoulder_alignment"], 0.01)
        self.assertEqual(d["torso_inclination"], 5.0)
        self.assertEqual(d["required_landmarks_visible"], True)
        self.assertIn("nose", d["landmarks"])


class TestClassifierConfiguration(unittest.TestCase):
    """Test classifier configuration."""

    def test_custom_thresholds(self):
        """Test creating classifier with custom thresholds."""
        classifier = PostureClassifier(
            shoulder_alignment_threshold=0.05,
            head_offset_threshold=0.1,
            torso_lean_threshold=20.0,
        )

        config = classifier.get_config()
        self.assertEqual(config["shoulder_alignment_threshold"], 0.05)
        self.assertEqual(config["head_offset_threshold"], 0.1)
        self.assertEqual(config["torso_lean_threshold"], 20.0)


def run_tests():
    """Run all tests."""
    unittest.main(argv=[""], verbosity=2, exit=False)


if __name__ == "__main__":
    run_tests()
