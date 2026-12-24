import cv2
import numpy as np

from .labels import EMOTIONS

COLORS = {"angry": (0, 0, 220), "disgust": (0, 140, 60), "fear": (180, 0, 140), "happy": (0, 200, 255),
          "neutral": (200, 200, 200), "sad": (220, 120, 0), "surprise": (255, 180, 0)}


def draw(frame: np.ndarray, readings, overlays=None) -> np.ndarray:
    """overlays: optional OverlayManager; if given, an animation replaces each face's rectangle."""
    out = frame.copy()
    if overlays is not None:
        overlays.prune({r.track_id for r in readings})
    for r in readings:
        x, y, w, h = r.box
        if r.label is None:  # turned face with nothing to hold: grey box and a hint, no classification
            cv2.rectangle(out, (x, y), (x + w, y + h), (128, 128, 128), 2)
            cv2.putText(out, "turn to face the camera", (x, max(y - 8, 16)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1, cv2.LINE_AA)
            continue
        c = COLORS[r.label]
        if overlays is not None:
            from .overlay import composite
            composite(out, r.box, overlays.frame_for(r.track_id, r.label))
        else:
            cv2.rectangle(out, (x, y), (x + w, y + h), c, 2)
        txt = f"{r.label} {r.probs[EMOTIONS.index(r.label)]:.0%}" + ("" if r.reliable else " (held, face turned)")
        if r.track_id >= 0:
            txt = f"#{r.track_id} " + txt
        cv2.rectangle(out, (x, max(y - 22, 0)), (x + 10 + 9 * len(txt), max(y, 22)), c, -1)
        cv2.putText(out, txt, (x + 4, max(y - 6, 16)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
        for i, p in enumerate(r.probs):  # mini probability bars under the box
            cv2.rectangle(out, (x, y + h + 4 + i * 6), (x + int(60 * p), y + h + 8 + i * 6), COLORS[EMOTIONS[i]], -1)
    return out
