# NeuroSense Computer Vision Module

Real-time body posture detection and analysis using MediaPipe Pose and OpenCV.

## Overview

This module detects human body pose landmarks in real-time webcam feed and classifies posture into five categories:
- **Upright**: Good posture with aligned shoulders and minimal forward lean
- **Slouching**: Forward lean or excessive torso inclination
- **Leaning Left**: Right shoulder higher than left
- **Leaning Right**: Left shoulder higher than right
- **Unknown**: Insufficient landmark visibility

## Features

- Real-time pose detection using MediaPipe Pose Landmarker
- 2D skeleton drawing on live feed
- Heuristic-based posture classification with configurable thresholds
- Structured data output for database and ML module consumption
- Landmark visibility filtering (confidence-based)
- Clean resource management and error handling
- Unit tests for feature calculations (no webcam required)

## Important Disclaimer

**These measurements are heuristic estimates based on 2D video analysis, NOT medical measurements.** The posture labels and feature values are for general monitoring only and should not be used for medical diagnosis or clinical assessment.

## Module Structure

```
backend/computer_vision/
├── __init__.py                    # Module exports
├── data_structures.py             # Data classes (Landmark, PostureReading, PostureFeatures)
├── pose_detector.py               # MediaPipe Pose wrapper and landmark extraction
├── posture_classifier.py          # Rule-based posture classification and feature calculation
├── live_feed.py                   # Real-time webcam monitoring with visualization
├── run.py                         # Entry point for running the module
├── test_posture_standalone.py     # Unit tests (no dependencies on cv2)
├── tests.py                       # Full unit tests (requires cv2 and mediapipe)
└── README.md                      # This file
```

## Installation

### Prerequisites
- Python 3.11+ (tested on 3.13)
- Windows, macOS, or Linux
- Webcam access

### Step 1: Activate Virtual Environment

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1

# If blocked, run first:
# Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

### Step 2: Install Dependencies

```powershell
pip install -r backend\requirements.txt
```

Dependencies:
- `opencv-python` - Video capture and frame processing
- `mediapipe` - Pose landmark detection
- `numpy` - Numerical computations
- `fastapi`, `uvicorn` - Backend API
- `sqlalchemy`, `psycopg` - Database connectivity

## Running the Module

### Live Posture Monitoring (Webcam Feed)

```powershell
python -m backend.computer_vision.live_feed
```

Or:

```powershell
python backend\computer_vision\live_feed.py
```

**Controls:**
- Press `q` to quit
- Video window displays:
  - Current posture label (color-coded)
  - Shoulder alignment metric (0-1)
  - Head offset from shoulders (0-1)
  - Torso inclination angle (degrees)
  - Frame counter and timestamp

### Running Tests (No Webcam Required)

```powershell
# Standalone tests (only test logic, minimal dependencies)
python backend\computer_vision\test_posture_standalone.py

# Full tests (requires cv2, mediapipe, numpy)
python -m backend.computer_vision.tests
```

## Usage in Code

### Basic Usage

```python
from backend.computer_vision import PoseDetector, PostureClassifier
import cv2

# Initialize
detector = PoseDetector(visibility_threshold=0.5)
classifier = PostureClassifier()

# Capture frame from camera
camera = cv2.VideoCapture(0)
ok, frame = camera.read()

# Detect landmarks
landmarks, person_detected = detector.detect(frame)

# Classify posture
if person_detected:
    features = classifier.calculate_features(landmarks)
    posture_label = classifier.classify(landmarks)
    
    print(f"Posture: {posture_label}")
    print(f"Shoulder Alignment: {features.shoulder_alignment:.4f}")
    print(f"Torso Inclination: {features.torso_inclination:.2f}°")

camera.release()
```

### Accessing Posture Readings

```python
from backend.computer_vision.live_feed import LivePostureMonitor

monitor = LivePostureMonitor(camera_id=0, display_width=1280, display_height=720)
monitor.initialize_camera()
# ... monitoring loop would process PostureReading objects
```

## Data Structures

### Landmark
Represents a single pose landmark with 3D position and visibility confidence.

```python
@dataclass
class Landmark:
    x: float              # Normalized X coordinate (0-1)
    y: float              # Normalized Y coordinate (0-1)
    z: float              # Normalized Z coordinate (depth)
    visibility: float     # Confidence score (0-1)
    name: str            # Landmark name (e.g., "nose", "left_shoulder")
```

### PostureReading
Complete structured reading output by the monitoring system.

```python
@dataclass
class PostureReading:
    timestamp: datetime
    posture_label: str                      # "Upright", "Slouching", etc.
    shoulder_alignment: Optional[float]     # 0-1, difference between shoulders
    head_offset_from_shoulders: Optional[float]  # 0-1, horizontal offset
    torso_inclination: Optional[float]      # Degrees, forward lean angle
    landmarks: Dict[str, Landmark]          # All detected landmarks
    all_landmarks_visible: bool
    required_landmarks_visible: bool
```

### PostureFeatures
Feature calculations intermediate result.

```python
@dataclass
class PostureFeatures:
    shoulder_alignment: Optional[float]
    head_offset_from_shoulders: Optional[float]
    torso_inclination: Optional[float]
    all_visible: bool                # All 13 defined landmarks visible
    required_visible: bool           # Essential 5 landmarks visible
```

## Configuration

### Posture Classifier Thresholds

```python
classifier = PostureClassifier(
    shoulder_alignment_threshold=0.03,      # Max shoulder height difference (default)
    head_offset_threshold=0.08,             # Max head-to-shoulders offset (default)
    torso_lean_threshold=0.15,              # Max torso inclination in degrees (default, actually 20)
)
```

Adjust these based on your use case:
- **Stricter detection** (higher threshold): Fewer false positives, may miss subtle slouching
- **Looser detection** (lower threshold): More sensitive, may detect minor movements

### Pose Detector Visibility

```python
detector = PoseDetector(visibility_threshold=0.5)  # Only use landmarks with 50%+ confidence
```

Default threshold: `0.5` (50%). Higher values mean stricter landmark filtering.

## Landmarks Used

**Required for classification** (must be visible):
- `nose`
- `left_shoulder` / `right_shoulder`
- `left_hip` / `right_hip`

**Optional** (used for enhanced feature extraction if visible):
- `left_elbow`, `right_elbow`
- `left_wrist`, `right_wrist`
- `left_knee`, `right_knee`
- `left_ankle`, `right_ankle`

## Output Format

### Console Output (every 10 frames)
```
[Frame 100] 14:30:45
  Posture: Upright
  Shoulder Alignment: 0.0150
  Head Offset: 0.0280
  Torso Inclination: 5.42°
```

### Live Feed Display
- Color-coded posture label (green=upright, orange=slouching, blue=leaning)
- Real-time metrics overlay
- Skeleton visualization with confidence-based colors

### JSON Serializable Output
```python
reading.to_json_serializable()
# Returns dict ready for database storage or API transmission
```

## Error Handling

The module handles:
- **Camera not available**: Clear error message, graceful exit
- **Missing person in frame**: Returns `PostureReading` with `posture_label="No Person"`
- **Insufficient landmarks**: Classification returns `"Unknown"`, features are `None`
- **Low visibility**: Landmarks filtered automatically, only high-confidence data used

## Performance Notes

- **FPS**: Typically 25-30 FPS on modern hardware (depends on camera and system)
- **Latency**: ~30-50ms per frame (MediaPipe + drawing overhead)
- **GPU**: Currently CPU-based; GPU acceleration possible with CUDA-enabled OpenCV
- **Memory**: ~200-300MB for MediaPipe model loading

## Integration with Other Modules

### For Database Module
```python
reading = PostureReading(...)  # From live monitoring
data_dict = reading.to_dict()  # JSON-serializable
# Store in database with timestamp for time-series analysis
```

### For ML Module
```python
# Access raw features for model training
features = classifier.calculate_features(landmarks)
shoulder_alignment = features.shoulder_alignment
torso_inclination = features.torso_inclination
# ... feed to ML pipeline
```

### For Dashboard
```python
# Real-time JSON updates via WebSocket or REST API
json_data = reading.to_json_serializable()
# Send to frontend for visualization
```

## Troubleshooting

| Issue | Solution |
|-------|----------|
| Camera not found | Check Windows camera permissions (Settings → Privacy & Security) |
| Blurry skeleton | Ensure good lighting; move closer to camera |
| Inconsistent landmarks | Increase visibility threshold or improve lighting |
| "Unknown" posture frequently | Increase minimum pose detection confidence or adjust thresholds |
| Performance lag | Reduce frame resolution or increase pose detection threshold |

## Testing

**Run all tests** (requires all dependencies):
```powershell
python -m backend.computer_vision.tests
```

**Test coverage**:
- Feature calculations (shoulder alignment, head offset, torso inclination)
- Posture classification logic
- Data structure conversions
- Classifier configuration

**Test without webcam**:
```powershell
python backend\computer_vision\test_posture_standalone.py
```

## Future Enhancements

- [ ] GPU acceleration for faster inference
- [ ] Multi-person pose detection
- [ ] Historical trend analysis
- [ ] Calibration per user baseline
- [ ] Integration with 3D depth sensors for more accurate Z measurements
- [ ] Machine learning models trained on collected posture data
- [ ] Alert system for prolonged poor posture

## References

- [MediaPipe Pose Documentation](https://developers.google.com/mediapipe/solutions/vision/pose_landmarker)
- [OpenCV Documentation](https://docs.opencv.org/)
- [NumPy Documentation](https://numpy.org/doc/)

## Notes for Students

- The posture classification is **rule-based heuristic**, not ML-based
- Measurements are in **normalized coordinates** (0-1) for camera-independent analysis
- The module is designed to be **understandable and modular** for learning purposes
- Each class has clear separation of concerns (detection, classification, visualization)
- **Comment the code carefully** when modifying thresholds or adding new features
