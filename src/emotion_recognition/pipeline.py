from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np

from .detect import Box, Face, make_detector, pad_box
from .fusion import FusionResult, fuse
from .labels import EMOTIONS, LABELS8
from .models import DEFAULT_MODELS, Backend
from .track import FaceTracker


@dataclass
class FaceReading:
    track_id: int
    box: Box
    label: Optional[str]       # smoothed label; None for a turned face never classified yet
    probs: Optional[np.ndarray]  # smoothed 7-class probabilities (held from earlier frames if turned)
    raw: Optional[FusionResult]  # this frame's fused result before smoothing (None if not classified)
    valence: Optional[float]
    arousal: Optional[float]
    reliable: bool = True      # False = face turned away from the camera; the held label is not re-evaluated
    yaw: Optional[float] = None


class EmotionAnalyzer:
    def __init__(self, models: Sequence[str] = DEFAULT_MODELS, detector=None, method: str = "geometric",
                 weights: Optional[Sequence[float]] = None, tracker: Optional[FaceTracker] = None,
                 backends: Optional[List] = None, max_yaw: float = 0.45,
                 include_contempt: bool = True):
        self.backends = backends if backends is not None else [Backend(m) for m in models]
        self.detector = detector or make_detector()
        self.method, self.weights, self.max_yaw = method, weights, max_yaw
        self.include_contempt = include_contempt
        self.labels = list(LABELS8 if include_contempt else EMOTIONS)
        self.tracker = tracker or FaceTracker(labels=self.labels)

    def classify_crops(self, crops):
        """Per-crop (FusionResult, valence, arousal), no tracking."""
        per_model, va = [], None
        for b in self.backends:
            p, v = b.predict(crops, contempt=self.include_contempt)
            per_model.append(p)
            if v is not None:
                va = v
        out = []
        for i in range(len(crops)):
            fr = fuse([p[i] for p in per_model], self.weights, self.method, self.labels)
            out.append((fr, None if va is None else float(va[i, 0]), None if va is None else float(va[i, 1])))
        return out

    def analyze_frame(self, bgr: np.ndarray, aligned: bool = False) -> List[FaceReading]:
        """aligned=True treats the whole image as one pre-cropped face (no detection or tracking).

        Faces turned beyond `max_yaw` are tracked but not classified: they keep their last label and are flagged
        `reliable=False`, because these models are trained on near-frontal faces.
        """
        if aligned:
            h, w = bgr.shape[:2]
            fr, v, a = self.classify_crops([bgr])[0]
            return [FaceReading(-1, (0, 0, w, h), fr.label, fr.probs, fr, v, a)]
        det = getattr(self.detector, "detect_faces", None)
        faces = det(bgr) if det else [Face(b, 1.0, None) for b in self.detector.detect(bgr)]
        boxes = [f.box for f in faces]
        yaws = [None if f.landmarks is None else f.yaw_ratio() for f in faces]
        ok = [y is None or abs(y) <= self.max_yaw for y in yaws]
        ids = self.tracker.associate(boxes)
        crops, idx = [], [i for i, o in enumerate(ok) if o]
        for i in idx:
            x, y, w, h = pad_box(boxes[i], bgr.shape)
            crops.append(bgr[y:y + h, x:x + w])
        results = dict(zip(idx, self.classify_crops(crops))) if crops else {}
        readings = []
        for i, (box, tid) in enumerate(zip(boxes, ids)):
            if i in results:
                fr, v, a = results[i]
                t = self.tracker.update(box, tid, fr.probs, None if v is None else (v, a))
                readings.append(FaceReading(t.id, box, t.label, t.probs, fr,
                                            None if t.va is None else float(t.va[0]),
                                            None if t.va is None else float(t.va[1]), True, yaws[i]))
            elif tid is not None:  # turned face we already know: hold its last reading
                t = self.tracker.touch(box, tid)
                readings.append(FaceReading(t.id, box, t.label, t.probs, None,
                                            None if t.va is None else float(t.va[0]),
                                            None if t.va is None else float(t.va[1]), False, yaws[i]))
            else:                    # turned face never seen frontally: nothing to say yet
                readings.append(FaceReading(-1, box, None, None, None, None, None, False, yaws[i]))
        return readings
