"""Face detectors. Each returns integer boxes (x, y, w, h)."""
from __future__ import annotations

from dataclasses import dataclass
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


@dataclass
class Face:
    """One detection: box, YuNet score and 5 landmarks (right eye, left eye, nose tip, right and left mouth corner)."""
    box: Box
    score: float
    landmarks: np.ndarray  # (5, 2), frame coordinates

    def yaw_ratio(self) -> float:
        """Head-turn proxy: nose offset from the eye midpoint along the eye axis, in inter-eye distances.
        About 0 for a frontal face and growing in magnitude as the head turns (roll is factored out)."""
        re, le, nose = self.landmarks[0], self.landmarks[1], self.landmarks[2]
        axis = le - re
        d = float(np.linalg.norm(axis))
        if d < 1e-6:
            return float("inf")
        return float(np.dot(nose - (re + le) / 2.0, axis / d) / d)

    def is_frontal(self, max_yaw: float = 0.45) -> bool:
        return abs(self.yaw_ratio()) <= max_yaw


def enhance_for_detection(bgr: np.ndarray) -> np.ndarray:
    """Lift dark or backlit faces: gamma for a dark frame, then CLAHE on lightness. Detection only; never used for classification."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l = lab[..., 0]
    if l.mean() < 110:
        gamma = max(0.45, l.mean() / 110.0 + 0.1)
        lut = (np.linspace(0, 1, 256) ** gamma * 255).astype(np.uint8)
        l = cv2.LUT(l, lut)
    l = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(l)
    lab[..., 0] = l
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


class YuNetDetector:
    """OpenCV YuNet (cv2.FaceDetectorYN). Needs a local YuNet .onnx file.

    Detects on a downscaled copy; if nothing is found, retries once on a brightness-corrected copy with a
    lower score threshold. Faces found only by the retry still have to clear `retry_threshold`.
    """
    name = "yunet"

    def __init__(self, model_path: str, score_threshold: float = 0.7, retry_threshold: float = 0.5,
                 max_side: int = 640, enhance_retry: bool = True):
        if not Path(model_path).is_file():
            raise FileNotFoundError(model_path)
        self.model_path, self.th, self.retry_th = model_path, score_threshold, retry_threshold
        self.max_side, self.enhance_retry = max_side, enhance_retry
        self.det = cv2.FaceDetectorYN.create(model_path, "", (320, 320), score_threshold, 0.3, 5000)

    def _run(self, img: np.ndarray, threshold: float) -> np.ndarray:
        h, w = img.shape[:2]
        self.det.setInputSize((w, h))
        self.det.setScoreThreshold(threshold)
        _, faces = self.det.detect(img)
        return np.empty((0, 15), np.float32) if faces is None else faces

    def detect_faces(self, bgr: np.ndarray) -> List[Face]:
        h, w = bgr.shape[:2]
        scale = min(1.0, self.max_side / max(h, w))
        small = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1.0 else bgr
        raw = self._run(small, self.th)
        if len(raw) == 0 and self.enhance_retry:
            raw = self._run(enhance_for_detection(small), self.retry_th)
        out = []
        for f in raw:
            x, y, bw, bh = (f[:4] / scale)
            lm = (f[4:14].reshape(5, 2) / scale).astype(np.float32)
            out.append(Face((int(x), int(y), int(bw), int(bh)), float(f[14]), lm))
        return out

    def detect(self, bgr: np.ndarray) -> List[Box]:
        return [f.box for f in self.detect_faces(bgr)]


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
