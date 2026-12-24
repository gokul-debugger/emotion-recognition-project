from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np

from .detect import Box, make_detector, pad_box
from .fusion import FusionResult, fuse
from .labels import EMOTIONS
from .models import DEFAULT_MODELS, Backend
from .track import FaceTracker


@dataclass
class FaceReading:
    track_id: int
    box: Box
    label: str                 # smoothed label
    probs: np.ndarray          # smoothed 7-class probabilities
    raw: FusionResult          # this frame's fused result before smoothing
    valence: Optional[float]
    arousal: Optional[float]


class EmotionAnalyzer:
    def __init__(self, models: Sequence[str] = DEFAULT_MODELS, detector=None, method: str = "geometric",
                 weights: Optional[Sequence[float]] = None, tracker: Optional[FaceTracker] = None,
                 backends: Optional[List] = None):
        self.backends = backends if backends is not None else [Backend(m) for m in models]
        self.detector = detector or make_detector()
        self.method, self.weights = method, weights
        self.tracker = tracker or FaceTracker()

    def classify_crops(self, crops):
        """Per-crop (FusionResult, valence, arousal), no tracking."""
        per_model, va = [], None
        for b in self.backends:
            p, v = b.predict(crops)
            per_model.append(p)
            if v is not None:
                va = v
        out = []
        for i in range(len(crops)):
            fr = fuse([p[i] for p in per_model], self.weights, self.method)
            out.append((fr, None if va is None else float(va[i, 0]), None if va is None else float(va[i, 1])))
        return out

    def analyze_frame(self, bgr: np.ndarray, aligned: bool = False) -> List[FaceReading]:
        """aligned=True treats the whole image as one pre-cropped face (no detection or tracking)."""
        if aligned:
            h, w = bgr.shape[:2]
            boxes = [(0, 0, w, h)]
            crops = [bgr]
        else:
            boxes = self.detector.detect(bgr)
            crops = []
            for b in boxes:
                x, y, w, h = pad_box(b, bgr.shape)
                crops.append(bgr[y:y + h, x:x + w])
        if not crops:
            self.tracker.associate([])
            return []
        results = self.classify_crops(crops)
        if aligned:
            fr, v, a = results[0]
            return [FaceReading(-1, boxes[0], fr.label, fr.probs, fr, v, a)]
        ids = self.tracker.associate(boxes)
        readings = []
        for box, tid, (fr, v, a) in zip(boxes, ids, results):
            t = self.tracker.update(box, tid, fr.probs, None if v is None else (v, a))
            readings.append(FaceReading(t.id, box, t.label, t.probs, fr,
                                        None if t.va is None else float(t.va[0]),
                                        None if t.va is None else float(t.va[1])))
        return readings
