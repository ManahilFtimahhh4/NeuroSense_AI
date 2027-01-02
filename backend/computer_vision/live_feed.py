"""
Live webcam feed with real-time posture detection and display.
Main entry point for running the computer vision module.
"""

import cv2
import sys
from datetime import datetime
from typing import Optional
from .pose_detector import PoseDetector
from .posture_classifier import PostureClassifier
from .data_structures import PostureReading


class LivePostureMonitor:
    """
    Real-time posture monitoring system.
    Captures video, detects pose, classifies posture, and displays results.
    """

    def __init__(
        self,
        camera_id: int = 0,
        display_width: int = 1280,
        display_height: int = 720,
    ):
        """
        Initialize live monitor.
        
        Args:
            camera_id: Camera device ID (usually 0 for default)
            display_width: Display frame width
            display_height: Display frame height
        """
        self.camera_id = camera_id
        self.display_width = display_width
        self.display_height = display_height
        self.pose_detector = PoseDetector(visibility_threshold=0.5)
        self.posture_classifier = PostureClassifier()
        self.camera = None
        self.frame_count = 0

    def initialize_camera(self) -> bool:
        """
        Initialize camera connection.
        
        Returns:
            True if successful, False otherwise
        """
        try:
            self.camera = cv2.VideoCapture(self.camera_id)
            if not self.camera.isOpened():
                print("ERROR: Could not open webcam. Check Windows camera permissions or close other camera apps.")
                return False

            # Set camera resolution
            self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, self.display_width)
            self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, self.display_height)

            print(f"Camera initialized successfully (ID: {self.camera_id})")
            return True
        except Exception as e:
            print(f"ERROR: Failed to initialize camera: {e}")
            return False

    def run(self):
        """
        Main loop for live posture monitoring.
        Captures frames, detects pose, classifies posture, and displays.
        Press 'q' to exit.
        """
        if not self.initialize_camera():
            return

        print("NeuroSense Posture Monitor - Press q to quit")
        print("-" * 60)

        try:
            while True:
                ok, frame = self.camera.read()
                if not ok:
                    print("ERROR: Could not read webcam frame.")
                    break

                self.frame_count += 1

                # Detect pose landmarks
                landmarks, person_detected = self.pose_detector.detect(frame)

                # Draw skeleton
                frame = self.pose_detector.draw_skeleton(frame, landmarks)

                # Classify posture and extract features
                reading = self._create_posture_reading(landmarks, person_detected)

                # Display information on frame
                frame = self._draw_info(frame, reading)

                # Show frame
                cv2.imshow("NeuroSense Posture Monitor - press q to quit", frame)

                # Print periodic console output
                if self.frame_count % 10 == 0:
                    self._print_reading(reading)

                # Exit on 'q'
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    print("\nExiting...")
                    break

        except KeyboardInterrupt:
            print("\nInterrupted by user")
        finally:
            self.release()

    def _create_posture_reading(self, landmarks: dict, person_detected: bool) -> PostureReading:
        """
        Create a structured posture reading from detected landmarks.
        
        Args:
            landmarks: Dict of detected landmarks
            person_detected: Whether a person was detected
            
        Returns:
            PostureReading object
        """
        if not person_detected or not landmarks:
            return PostureReading(
                timestamp=datetime.now(),
                posture_label="No Person",
                shoulder_alignment=None,
                head_offset_from_shoulders=None,
                torso_inclination=None,
                landmarks={},
                all_landmarks_visible=False,
                required_landmarks_visible=False,
            )

        # Calculate features and classify
        features = self.posture_classifier.calculate_features(landmarks)
        posture_label = self.posture_classifier.classify(landmarks)

        return PostureReading(
            timestamp=datetime.now(),
            posture_label=posture_label,
            shoulder_alignment=features.shoulder_alignment,
            head_offset_from_shoulders=features.head_offset_from_shoulders,
            torso_inclination=features.torso_inclination,
            landmarks=landmarks,
            all_landmarks_visible=features.all_visible,
            required_landmarks_visible=features.required_visible,
        )

    def _draw_info(self, frame, reading: PostureReading) -> any:
        """
        Draw posture information on frame.
        
        Args:
            frame: Input frame
            reading: PostureReading with current posture data
            
        Returns:
            Frame with drawn information
        """
        h, w, _ = frame.shape

        # Determine color based on posture
        color_map = {
            "Upright": (0, 255, 0),  # Green
            "Slouching": (0, 165, 255),  # Orange
            "Leaning Left": (255, 0, 0),  # Blue
            "Leaning Right": (255, 0, 0),  # Blue
            "No Person": (0, 0, 255),  # Red
            "Unknown": (0, 255, 255),  # Yellow
        }
        color = color_map.get(reading.posture_label, (0, 255, 255))

        # Posture label
        cv2.putText(
            frame,
            f"Posture: {reading.posture_label}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            color,
            2,
        )

        # Features (if available)
        y_offset = 70
        if reading.required_landmarks_visible:
            if reading.shoulder_alignment is not None:
                cv2.putText(
                    frame,
                    f"Shoulder Align: {reading.shoulder_alignment:.3f}",
                    (10, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    1,
                )
                y_offset += 35

            if reading.head_offset_from_shoulders is not None:
                cv2.putText(
                    frame,
                    f"Head Offset: {reading.head_offset_from_shoulders:.3f}",
                    (10, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    1,
                )
                y_offset += 35

            if reading.torso_inclination is not None:
                cv2.putText(
                    frame,
                    f"Torso Incline: {reading.torso_inclination:.1f}°",
                    (10, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    1,
                )
        else:
            cv2.putText(
                frame,
                "Landmarks: Insufficient visibility",
                (10, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                1,
            )

        # Frame counter and timestamp
        cv2.putText(
            frame,
            f"Frame: {self.frame_count} | {reading.timestamp.strftime('%H:%M:%S')}",
            (10, h - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (200, 200, 200),
            1,
        )

        return frame

    def _print_reading(self, reading: PostureReading):
        """
        Print posture reading to console.
        
        Args:
            reading: PostureReading object
        """
        print(f"\n[Frame {self.frame_count}] {reading.timestamp.strftime('%H:%M:%S')}")
        print(f"  Posture: {reading.posture_label}")
        if reading.required_landmarks_visible:
            print(f"  Shoulder Alignment: {reading.shoulder_alignment:.4f}")
            print(f"  Head Offset: {reading.head_offset_from_shoulders:.4f}")
            print(f"  Torso Inclination: {reading.torso_inclination:.2f}°")
        else:
            print("  Status: Insufficient landmark visibility for classification")

    def release(self):
        """Clean up resources."""
        if self.camera:
            self.camera.release()
        self.pose_detector.release()
        cv2.destroyAllWindows()
        print("Resources released")


def main():
    """Entry point for live posture monitoring."""
    monitor = LivePostureMonitor()
    monitor.run()


if __name__ == "__main__":
    main()
