"""UI-independent pieces of the dashboard so they can be tested without Streamlit or a camera."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from ..viz import COLORS, draw


def hex_color(label: str) -> str:
    b, g, r = COLORS[label]
    return f"#{r:02x}{g:02x}{b:02x}"


class History:
    """Rolling window of per-frame probabilities for the timeline chart."""

    def __init__(self, labels: Sequence[str], maxlen: int = 300):
        self.labels = list(labels)
        self.rows: Deque[np.ndarray] = deque(maxlen=maxlen)

    def add(self, probs: Optional[np.ndarray]) -> None:
        self.rows.append(np.full(len(self.labels), np.nan) if probs is None else np.asarray(probs, dtype=float))

    def columns(self) -> Dict[str, List[float]]:
        if not self.rows:
            return {l: [] for l in self.labels}
        a = np.stack(self.rows)
        return {l: a[:, i].tolist() for i, l in enumerate(self.labels)}


def primary_face(readings):
    """The largest face that has a label, or None."""
    cand = [r for r in readings if r.label is not None]
    return max(cand, key=lambda r: r.box[2] * r.box[3]) if cand else None


def render_va_map(valence: Optional[float], arousal: Optional[float], trail: Sequence[Tuple[float, float]] = (),
                  color_bgr=(255, 255, 255), size: int = 240) -> np.ndarray:
    """RGB image of the valence/arousal plane with a fading trail and the current point.

    Quadrant captions are the usual circumplex examples (typical moods), not model outputs.
    """
    img = np.full((size, size, 3), 30, np.uint8)
    h = size // 2
    for (x0, y0), tint in (((h, 0), (45, 70, 45)), ((0, 0), (40, 40, 80)), ((0, h), (70, 55, 40)), ((h, h), (60, 70, 50))):
        img[y0:y0 + h, x0:x0 + h] = tint
    cv2.line(img, (0, h), (size - 1, h), (170, 170, 170), 1)
    cv2.line(img, (h, 0), (h, size - 1), (170, 170, 170), 1)
    f = cv2.FONT_HERSHEY_SIMPLEX
    for txt, pos in (("excited", (h + 8, 18)), ("tense / angry", (6, 18)), ("sad / bored", (6, size - 8)), ("calm / content", (h + 8, size - 8))):
        cv2.putText(img, txt, pos, f, 0.4, (210, 210, 210), 1, cv2.LINE_AA)
    cv2.putText(img, "valence +", (size - 70, h - 5), f, 0.35, (210, 210, 210), 1, cv2.LINE_AA)
    cv2.putText(img, "intense", (h + 4, 34), f, 0.35, (210, 210, 210), 1, cv2.LINE_AA)

    def to_px(v: float, a: float) -> Tuple[int, int]:
        return int(h + np.clip(v, -1, 1) * (h - 8)), int(h - np.clip(a, -1, 1) * (h - 8))

    pts = [to_px(v, a) for v, a in trail]
    for i in range(1, len(pts)):
        k = i / len(pts)
        cv2.line(img, pts[i - 1], pts[i], tuple(int(c * (0.25 + 0.75 * k)) for c in color_bgr), 2, cv2.LINE_AA)
    if valence is not None and arousal is not None:
        px = to_px(valence, arousal)
        cv2.circle(img, px, 8, color_bgr, -1, cv2.LINE_AA)
        cv2.circle(img, px, 8, (255, 255, 255), 1, cv2.LINE_AA)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


class FrameSource:
    """A webcam (index) or a video file (path). read() returns a BGR frame, or None at the end / on failure."""

    def __init__(self, camera: Optional[int] = None, path: Optional[str] = None):
        self.cap = cv2.VideoCapture(path if path is not None else (camera or 0))

    @property
    def ok(self) -> bool:
        return self.cap.isOpened()

    def read(self) -> Optional[np.ndarray]:
        ok, f = self.cap.read()
        return f if ok else None

    def release(self) -> None:
        self.cap.release()


@dataclass
class FrameUI:
    annotated: np.ndarray          # BGR, boxes/overlays drawn
    primary: Optional[object]      # FaceReading or None
    n_faces: int
    labels: List[str]


def process_frame(frame: np.ndarray, analyzer, overlays=None, history: Optional[History] = None,
                  trail: Optional[deque] = None, show_face_va: bool = True) -> FrameUI:
    readings = analyzer.analyze_frame(frame)
    primary = primary_face(readings)
    if history is not None:
        history.add(None if primary is None else primary.probs)
    if trail is not None and primary is not None and primary.valence is not None and primary.reliable:
        trail.append((primary.valence, primary.arousal))
    return FrameUI(draw(frame, readings, overlays, show_va=show_face_va), primary, len(readings), list(analyzer.labels))
