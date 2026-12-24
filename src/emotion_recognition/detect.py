"""Face detectors. Each returns integer boxes (x, y, w, h)."""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

Box = Tuple[int, int, int, int]


def pad_box(box: Box, shape, margin: float = 0.15) -> Box:
    """Expand a box by `margin` per side and clip to the image."""
    x, y, w, h = box
    dx, dy = int(w * margin), int(h * margin)
    x0, y0 = max(x - dx, 0), max(y - dy, 0)
    x1, y1 = min(x + w + dx, shape[1]), min(y + h + dy, shape[0])
    return x0, y0, x1 - x0, y1 - y0


class YuNetDetector:
    """OpenCV YuNet (cv2.FaceDetectorYN). Needs a local YuNet .onnx file."""
    name = "yunet"

    def __init__(self, model_path: str, score_threshold: float = 0.7):
        if not Path(model_path).is_file():
            raise FileNotFoundError(model_path)
        self.model_path, self.th = model_path, score_threshold
        self.det = cv2.FaceDetectorYN.create(model_path, "", (320, 320), score_threshold, 0.3, 5000)

    def detect(self, bgr: np.ndarray) -> List[Box]:
        h, w = bgr.shape[:2]
        self.det.setInputSize((w, h))
        _, faces = self.det.detect(bgr)
        if faces is None:
            return []
        return [tuple(int(v) for v in f[:4]) for f in faces]


_YUNET_FILE = "face_detection_yunet_2023mar.onnx"
# ./weights first, then the weights/ folder next to src/ (works for editable installs from any cwd)
DEFAULT_YUNET_PATHS = [Path("weights") / _YUNET_FILE, Path(__file__).resolve().parents[2] / "weights" / _YUNET_FILE]


def make_detector(yunet_path: Optional[str] = None) -> YuNetDetector:
    """YuNet from an explicit path, or ./weights/face_detection_yunet_2023mar.onnx."""
    path = yunet_path or next((str(c) for c in DEFAULT_YUNET_PATHS if c.is_file()), str(DEFAULT_YUNET_PATHS[0]))
    if not Path(path).is_file():
        raise FileNotFoundError(
            f"YuNet face detector not found at {path}. OpenCV 5 no longer ships Haar cascades; "
            "download face_detection_yunet_2023mar.onnx from the OpenCV Zoo (see README)."
        )
    return YuNetDetector(path)
