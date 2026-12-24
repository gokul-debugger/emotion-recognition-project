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


# ------------------------------------------------------------------ colourful presentation (HTML/CSS helpers)
EMOJI = {"angry": "😠", "contempt": "😏", "disgust": "🤢", "fear": "😨", "happy": "😄",
         "neutral": "😐", "sad": "😢", "surprise": "😲"}
VALENCE_GRADIENT = "linear-gradient(90deg,#ff4d6d,#ffd166,#06d6a0)"
AROUSAL_GRADIENT = "linear-gradient(90deg,#4cc9f0,#7b2ff7,#ff3d00)"
THEME_FLAGS = ["--theme.base", "dark", "--theme.primaryColor", "#ff6bd6", "--theme.backgroundColor", "#0e0f24",
               "--theme.secondaryBackgroundColor", "#1a1c3d", "--theme.textColor", "#f4f4ff"]

CSS = """
<style>
.title{font-size:25px;font-weight:800;margin:0 0 4px 0;white-space:nowrap;background:linear-gradient(90deg,#ff6b6b,#feca57,#48dbfb,#ff9ff3);
 -webkit-background-clip:text;background-clip:text;color:transparent}
.hero{border-radius:18px;padding:14px 18px;color:#fff;box-shadow:0 6px 24px rgba(0,0,0,.45);display:flex;gap:14px;align-items:center}
.hero .emo{font-size:48px;line-height:1}.hero .lab{font-size:26px;font-weight:800;text-transform:capitalize;line-height:1.1}
.hero .sub{opacity:.9;font-size:13px}
.gbar{height:14px;border-radius:7px;position:relative;margin:6px 0 2px 0}
.gbar .mk{position:absolute;top:-5px;width:6px;height:24px;border-radius:3px;background:#fff;box-shadow:0 0 8px rgba(0,0,0,.7)}
.gcap{font-size:13px;opacity:.9;margin-top:6px}
.prow{display:flex;align-items:center;gap:10px;margin:6px 0;font-size:14px}
.prow .name{width:86px;text-transform:capitalize}.prow .pct{width:44px;text-align:right;font-variant-numeric:tabular-nums}
.ptrack{flex:1;background:rgba(255,255,255,.09);border-radius:9px;height:16px;overflow:hidden}
.pfill{height:100%;border-radius:9px;transition:width .15s}
.chips{display:flex;gap:10px;margin:8px 0}
.chip{flex:1;border-radius:14px;padding:8px 6px;text-align:center;color:#fff;font-weight:700;font-size:20px}
.chip small{display:block;font-weight:500;font-size:11px;opacity:.9;letter-spacing:.04em;text-transform:uppercase}
[data-testid="stHeader"]{background:transparent}
</style>
"""


BATMAN_CSS = """
<style>
.stApp{background:radial-gradient(circle at 75% 0%,#2a2a30,#09090b 62%)!important}
[data-testid="stSidebar"]{background:#101013!important;border-right:2px solid #f5c518}
.title{background:linear-gradient(90deg,#f5c518,#fff3b0,#f5c518)!important;-webkit-background-clip:text!important;background-clip:text!important;color:transparent!important}
.hero{background:linear-gradient(135deg,#141416,#2b2b30 55%,#f5c518)!important;border:1px solid #f5c518}
.chip{background:linear-gradient(135deg,#17171a,#34343a)!important;border:1px solid #f5c518;color:#f5c518!important}
</style>
"""


def _darken(hex_color_: str, k: float = 0.55) -> str:
    r, g, b = (int(hex_color_[i:i + 2], 16) for i in (1, 3, 5))
    return f"#{int(r * k):02x}{int(g * k):02x}{int(b * k):02x}"


def hero_html(label: Optional[str], confidence: Optional[float] = None, note: str = "") -> str:
    if label is None:
        return ('<div class="hero" style="background:linear-gradient(135deg,#3a3d6e,#23254a)"><div class="emo">🫥</div>'
                '<div><div class="lab">No face</div><div class="sub">waiting for a face</div></div></div>')
    c = hex_color(label)
    sub = ("" if confidence is None else f"{confidence:.0%} confident") + (f" · {note}" if note else "")
    return (f'<div class="hero" style="background:linear-gradient(135deg,{c},{_darken(c)})">'
            f'<div class="emo">{EMOJI.get(label, "🙂")}</div><div><div class="lab">{label}</div>'
            f'<div class="sub">{sub}</div></div></div>')


def gradient_bar_html(value: Optional[float], title: str, left: str, right: str, gradient: str) -> str:
    """A value in [-1, 1] on a coloured gradient with a marker; value=None shows the title only."""
    if value is None:
        return f'<div class="gcap"><b>{title}</b> -</div><div class="gbar" style="background:{gradient};opacity:.35"></div>'
    pos = (min(max(value, -1.0), 1.0) + 1) / 2 * 100
    return (f'<div class="gcap"><b>{title}</b> {value:+.2f} &nbsp;<span style="opacity:.7">({left} ↔ {right})</span></div>'
            f'<div class="gbar" style="background:{gradient}"><div class="mk" style="left:calc({pos:.1f}% - 3px)"></div></div>')


def prob_bars_html(labels: Sequence[str], probs: Sequence[float]) -> str:
    top = int(np.argmax(probs))
    rows = []
    for i, (l, p) in enumerate(zip(labels, probs)):
        w = float(min(max(p, 0.0), 1.0)) * 100
        c = hex_color(l)
        glow = f"box-shadow:0 0 10px {c};" if i == top else ""
        rows.append(f'<div class="prow"><span class="name">{EMOJI.get(l, "")} {l}</span><div class="ptrack">'
                    f'<div class="pfill" style="width:{w:.1f}%;background:linear-gradient(90deg,{_darken(c, .7)},{c});{glow}"></div></div>'
                    f'<span class="pct">{p:.0%}</span></div>')
    return "".join(rows)


def chips_html(fps: float, faces: int, agreement: Optional[float]) -> str:
    items = [("FPS", f"{fps:.0f}", "#ff9f1c,#ff6b6b"), ("Faces", str(faces), "#2ec4b6,#3a86ff"),
             ("Models agree", "-" if agreement is None else f"{agreement:.0%}", "#9b5de5,#f15bb5")]
    return '<div class="chips">' + "".join(
        f'<div class="chip" style="background:linear-gradient(135deg,{g})"><small>{n}</small>{v}</div>' for n, v, g in items) + "</div>"
