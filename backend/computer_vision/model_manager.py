"""
Model manager for the MediaPipe Pose Landmarker model.
The Tasks API needs a .task model bundle; it is downloaded once into
backend/computer_vision/models/ and reused afterwards.
"""

import urllib.request
from pathlib import Path

MODEL_DIR = Path(__file__).parent / "models"

MODEL_URLS = {
    "pose_landmarker_full.task": (
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
        "pose_landmarker_full/float16/latest/pose_landmarker_full.task"
    ),
    "pose_landmarker_lite.task": (
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
        "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
    ),
}


def ensure_model_available(model_name: str = "pose_landmarker_full.task") -> str:
    """
    Return the path to the model file, downloading it if missing.

    Args:
        model_name: One of the keys in MODEL_URLS

    Returns:
        Absolute path to the model file as a string
    """
    if model_name not in MODEL_URLS:
        raise ValueError(f"Unknown model '{model_name}'. Choose from: {list(MODEL_URLS)}")

    MODEL_DIR.mkdir(exist_ok=True)
    model_path = MODEL_DIR / model_name

    if model_path.exists() and model_path.stat().st_size > 0:
        return str(model_path)

    url = MODEL_URLS[model_name]
    print(f"Downloading pose model from {url} ...")
    tmp_path = model_path.with_suffix(".part")
    try:
        urllib.request.urlretrieve(url, str(tmp_path))
        tmp_path.replace(model_path)
    except Exception as e:
        if tmp_path.exists():
            tmp_path.unlink()
        raise RuntimeError(
            f"Failed to download pose model: {e}. "
            f"Download it manually from {url} and save it as {model_path}"
        ) from e

    print(f"Model saved to {model_path}")
    return str(model_path)
