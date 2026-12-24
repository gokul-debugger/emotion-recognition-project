"""Label spaces. Canonical output = 7 basic emotions (the RAF-DB / FER standard set)."""
import numpy as np

EMOTIONS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
# Live mode can also show contempt (the 8th AffectNet class). Same order as the models' native output.
LABELS8 = ["angry", "contempt", "disgust", "fear", "happy", "neutral", "sad", "surprise"]

# EmotiEffLib's 8-class AffectNet order.
MODEL8 = ["Anger", "Contempt", "Disgust", "Fear", "Happiness", "Neutral", "Sadness", "Surprise"]
_M8_TO_CANON = {"Anger": "angry", "Disgust": "disgust", "Fear": "fear", "Happiness": "happy",
                "Neutral": "neutral", "Sadness": "sad", "Surprise": "surprise"}
# index in the 8-vector for each canonical emotion (Contempt, index 1, is dropped)
CANON_FROM_8 = [MODEL8.index(k) for k in
                [next(m for m, c in _M8_TO_CANON.items() if c == e) for e in EMOTIONS]]

# RAF-DB folder id -> canonical emotion
RAFDB = {"1": "surprise", "2": "fear", "3": "disgust", "4": "happy", "5": "sad", "6": "angry", "7": "neutral"}


def to_all8(p8: np.ndarray) -> np.ndarray:
    """(…, 8) AffectNet probabilities renormalised, keeping Contempt (order matches LABELS8)."""
    p = np.asarray(p8, dtype=np.float64)
    return p / np.clip(p.sum(axis=-1, keepdims=True), 1e-12, None)


def to_canonical(p8: np.ndarray) -> np.ndarray:
    """(…, 8) AffectNet probabilities -> (…, 7) canonical probabilities, Contempt removed and renormalised."""
    p = np.asarray(p8, dtype=np.float64)[..., CANON_FROM_8]
    return p / np.clip(p.sum(axis=-1, keepdims=True), 1e-12, None)
