"""IoU face tracker with exponential smoothing and label hysteresis."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from .labels import EMOTIONS


def iou(a, b) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


@dataclass
class Track:
    id: int
    box: Tuple[int, int, int, int]
    probs: np.ndarray
    va: Optional[np.ndarray] = None
    label: str = ""
    missing: int = 0
    age: int = 1
    history: List[str] = field(default_factory=list)


class FaceTracker:
    """Associates detections across frames and smooths their emotion estimates.

    alpha        EMA weight of the newest observation (lower = smoother).
    switch_margin  a new label only replaces the shown one when its smoothed
                 probability exceeds the shown label's by this margin (hysteresis).
    """

    def __init__(self, iou_threshold: float = 0.25, max_missing: int = 30,
                 alpha: float = 0.4, switch_margin: float = 0.08, labels=EMOTIONS):
        self.iou_threshold, self.max_missing = iou_threshold, max_missing
        self.alpha, self.switch_margin = alpha, switch_margin
        self.labels = list(labels)
        self.tracks: Dict[int, Track] = {}
        self._next = 0

    def associate(self, boxes) -> List[Optional[int]]:
        """Return a track id per box (creating new ones), without touching emotions."""
        pairs = sorted(((-iou(t.box, b), tid, j) for tid, t in self.tracks.items() for j, b in enumerate(boxes)))
        ids: List[Optional[int]] = [None] * len(boxes)
        used = set()
        for negs, tid, j in pairs:
            if -negs < self.iou_threshold:
                break
            if tid in used or ids[j] is not None:
                continue
            ids[j] = tid
            used.add(tid)
        # Re-attach faces that moved too far for any overlap (fast motion, a dropout): nearest lost track by centre.
        for j, b in sorted(enumerate(boxes), key=lambda t: -t[1][2] * t[1][3]):
            if ids[j] is not None:
                continue
            cx, cy = b[0] + b[2] / 2, b[1] + b[3] / 2
            best, bd = None, 1.2 * max(b[2], b[3])
            for tid, t in self.tracks.items():
                if tid in used or t.missing == 0:
                    continue
                d = ((t.box[0] + t.box[2] / 2 - cx) ** 2 + (t.box[1] + t.box[3] / 2 - cy) ** 2) ** 0.5
                if d < bd:
                    best, bd = tid, d
            if best is not None:
                ids[j] = best
                used.add(best)
        for tid in list(self.tracks):
            if tid not in used:
                self.tracks[tid].missing += 1
                if self.tracks[tid].missing > self.max_missing:
                    del self.tracks[tid]
        return ids

    def touch(self, box, track_id: int) -> Track:
        """Keep a track alive and move its box without changing its emotion (used when a face is seen but not classified)."""
        t = self.tracks[track_id]
        t.box, t.missing = tuple(box), 0
        return t

    def update(self, box, track_id: Optional[int], probs: np.ndarray, va=None) -> Track:
        probs = np.asarray(probs, dtype=np.float64)
        if track_id is None or track_id not in self.tracks:
            track_id = self._next
            self._next += 1
            t = Track(track_id, tuple(box), probs.copy(), None if va is None else np.asarray(va, float))
            t.label = self.labels[int(np.argmax(probs))]
            self.tracks[track_id] = t
        else:
            t = self.tracks[track_id]
            t.box, t.missing, t.age = tuple(box), 0, t.age + 1
            t.probs = (1 - self.alpha) * t.probs + self.alpha * probs
            if va is not None:
                v = np.asarray(va, float)
                t.va = v if t.va is None else (1 - self.alpha) * t.va + self.alpha * v
            best = int(np.argmax(t.probs))
            if self.labels[best] != t.label and t.probs[best] - t.probs[self.labels.index(t.label)] > self.switch_margin:
                t.label = self.labels[best]
        t.history.append(t.label)
        return t
