"""Pretrained backbones, run through EmotiEffLib's ONNX engine (Apache-2.0, sb-ai-lab).

Each backend maps a list of BGR face crops to canonical 7-class probabilities
and, for the multi-task model, valence/arousal.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import cv2
import numpy as np

from .labels import to_all8, to_canonical

DEFAULT_MODELS = ("enet_b0_8_best_vgaf", "enet_b2_8", "mbf_va_mtl")


class Backend:
    def __init__(self, name: str):
        from emotiefflib.facial_analysis import EmotiEffLibRecognizer  # heavy import, keep lazy
        self.name = name
        self.rec = EmotiEffLibRecognizer(engine="onnx", model_name=name)
        self.has_va = "_va_" in name

    def predict(self, bgr_faces: List[np.ndarray], contempt: bool = False) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Returns (probs, valence/arousal or None). probs has 7 columns, or 8 (with Contempt) if `contempt`."""
        rgb = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in bgr_faces]
        _, scores = self.rec.predict_emotions(rgb, logits=False)
        scores = np.asarray(scores, dtype=np.float64)
        probs = to_all8(scores[:, :8]) if contempt else to_canonical(scores[:, :8])
        va = scores[:, 8:10] if self.has_va and scores.shape[1] >= 10 else None
        return probs, va
