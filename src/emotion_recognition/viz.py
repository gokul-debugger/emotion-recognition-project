import cv2
import numpy as np

from .labels import EMOTIONS, LABELS8

COLORS = {"contempt": (170, 60, 150), "angry": (0, 0, 220), "disgust": (0, 140, 60), "fear": (180, 0, 140), "happy": (0, 200, 255),
          "neutral": (200, 200, 200), "sad": (220, 120, 0), "surprise": (255, 180, 0)}


def draw(frame: np.ndarray, readings, overlays=None, show_va: bool = True) -> np.ndarray:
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
        labels = LABELS8 if len(r.probs) == len(LABELS8) else EMOTIONS
        txt = f"{r.label} {r.probs[labels.index(r.label)]:.0%}" + ("" if r.reliable else " (held, face turned)")
        if r.track_id >= 0:
            txt = f"#{r.track_id} " + txt
        cv2.rectangle(out, (x, max(y - 22, 0)), (x + 10 + 9 * len(txt), max(y, 22)), c, -1)
        cv2.putText(out, txt, (x + 4, max(y - 6, 16)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
        for i, p in enumerate(r.probs):  # mini probability bars under the box
            cv2.rectangle(out, (x, y + h + 4 + i * 6), (x + int(60 * p), y + h + 8 + i * 6), COLORS[labels[i]], -1)
        if show_va and r.valence is not None and r.arousal is not None:
            draw_va(out, r.box, r.valence, r.arousal, c)
    return out


def draw_va(out: np.ndarray, box, valence: float, arousal: float, color=(255, 255, 255), size: int = 96) -> None:
    """Small valence/arousal map beside a face: x = valence (negative to positive), y = arousal (calm to intense).

    The model's outputs are roughly in [-1, 1]; values outside are clipped for display only.
    """
    x, y, w, h = box
    H, W = out.shape[:2]
    x0 = x + w + 8
    if x0 + size > W:
        x0 = x - size - 8
    x0 = int(min(max(x0, 0), max(W - size, 0)))
    y0 = int(min(max(y, 0), max(H - size - 16, 0)))
    roi = out[y0:y0 + size, x0:x0 + size]
    if roi.shape[0] < size or roi.shape[1] < size:
        return
    out[y0:y0 + size, x0:x0 + size] = (roi * 0.35).astype(np.uint8)          # darken the background
    cx, cy = x0 + size // 2, y0 + size // 2
    cv2.line(out, (x0, cy), (x0 + size - 1, cy), (160, 160, 160), 1)
    cv2.line(out, (cx, y0), (cx, y0 + size - 1), (160, 160, 160), 1)
    cv2.rectangle(out, (x0, y0), (x0 + size - 1, y0 + size - 1), (200, 200, 200), 1)
    for txt, pos in (("+", (x0 + size - 10, cy - 4)), ("-", (x0 + 3, cy - 4)), ("intense", (cx - 22, y0 + 11)), ("calm", (cx - 12, y0 + size - 4))):
        cv2.putText(out, txt, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.32, (200, 200, 200), 1, cv2.LINE_AA)
    px = int(cx + np.clip(valence, -1, 1) * (size // 2 - 6))
    py = int(cy - np.clip(arousal, -1, 1) * (size // 2 - 6))
    cv2.circle(out, (px, py), 6, color, -1, cv2.LINE_AA)
    cv2.circle(out, (px, py), 6, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(out, f"V {valence:+.2f} A {arousal:+.2f}", (x0, y0 + size + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
