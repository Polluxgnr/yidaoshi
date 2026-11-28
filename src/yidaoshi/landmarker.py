"""MediaPipe hand landmarker for photos and webcam frames (Python side of the live demo).

Uses the MediaPipe Tasks model ``hand_landmarker.task``, the same one the browser demo loads,
downloaded once to ``data/external/models``.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np

from .config import DATA

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/"
             "float16/1/hand_landmarker.task")  # fmt: skip
MODEL_PATH = DATA / "external" / "models" / "hand_landmarker.task"


def model_path() -> Path:
    if not MODEL_PATH.exists():
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    return MODEL_PATH


def make(mode: str = "image", num_hands: int = 1, min_conf: float = 0.3):
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    running = {"image": vision.RunningMode.IMAGE, "video": vision.RunningMode.VIDEO}[mode]
    opts = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path())), running_mode=running,
        num_hands=num_hands, min_hand_detection_confidence=min_conf,
        min_hand_presence_confidence=min_conf,
    )  # fmt: skip
    return vision.HandLandmarker.create_from_options(opts), mp


def detect(landmarker, mp, rgb: np.ndarray, timestamp_ms: int | None = None) -> np.ndarray | None:
    """RGB image -> (21, 2) landmarks in pixels (isotropic, like training), or None."""
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
    res = (landmarker.detect(image) if timestamp_ms is None
           else landmarker.detect_for_video(image, timestamp_ms))  # fmt: skip
    if not res.hand_landmarks:
        return None
    h, w = rgb.shape[:2]
    return np.array([[p.x * w, p.y * h] for p in res.hand_landmarks[0]], dtype=np.float32)
