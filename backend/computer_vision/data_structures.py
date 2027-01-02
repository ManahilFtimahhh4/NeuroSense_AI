"""
Data structures for posture readings and landmark data.
"""

from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple
from datetime import datetime


@dataclass
class Landmark:
    """Represents a single pose landmark with position and visibility."""
    x: float
    y: float
    z: float
    visibility: float
    name: str = ""

    def to_dict(self) -> Dict:
        """Convert to dictionary format."""
        return asdict(self)


@dataclass
class PostureReading:
    """Structured posture reading for database and ML consumption."""
    timestamp: datetime
    posture_label: str
    shoulder_alignment: Optional[float]
    head_offset_from_shoulders: Optional[float]
    torso_inclination: Optional[float]
    landmarks: Dict[str, Landmark]
    all_landmarks_visible: bool
    required_landmarks_visible: bool

    def to_dict(self) -> Dict:
        """Convert to dictionary format, excluding unpickleable datetime for now."""
        return {
            "timestamp": self.timestamp.isoformat(),
            "posture_label": self.posture_label,
            "shoulder_alignment": self.shoulder_alignment,
            "head_offset_from_shoulders": self.head_offset_from_shoulders,
            "torso_inclination": self.torso_inclination,
            "landmarks": {k: v.to_dict() for k, v in self.landmarks.items()},
            "all_landmarks_visible": self.all_landmarks_visible,
            "required_landmarks_visible": self.required_landmarks_visible,
        }

    def to_json_serializable(self) -> Dict:
        """Convert to JSON-serializable format."""
        return self.to_dict()


@dataclass
class PostureFeatures:
    """Calculated posture features."""
    shoulder_alignment: Optional[float]
    head_offset_from_shoulders: Optional[float]
    torso_inclination: Optional[float]
    all_visible: bool
    required_visible: bool
