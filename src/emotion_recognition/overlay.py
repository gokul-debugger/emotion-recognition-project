"""Animated overlays drawn over each face, restarting whenever that face's emotion label changes.

Custom GIFs are loaded from a folder the user supplies (nothing is bundled). A GIF belongs to an emotion if
    - it sits in a subfolder named after the emotion, or
    - its file name contains the emotion name or a synonym (e.g. "sad batman.gif", "ugh-clip.gif" -> disgust).
Several GIFs for one emotion are chosen between at random each time the emotion changes.
    <dir>/default.gif     used for emotions without any GIF
Without any files, a built-in procedural cartoon face is used.
"""
from __future__ import annotations

import math
import random
import re
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .labels import LABELS8

KEYWORDS = {
    "contempt": ["contempt", "smirk", "scorn", "disdain", "sneer", "smug"],
    "angry": ["angry", "anger", "mad", "furious", "rage"],
    "disgust": ["disgust", "gross", "ugh", "eww", "yuck"],
    "fear": ["fear", "scared", "afraid", "terrified", "frightened"],
    "happy": ["happy", "happi", "joy", "laugh", "smile"],
    "neutral": ["neutral", "deadpan", "unimpressed"],
    "sad": ["sad", "cry", "crying", "lonely"],
    "surprise": ["surprise", "surprised", "shock", "shocked", "gasp"],
}
MAX_SIDE = 400  # custom GIFs are downscaled to this on load to keep compositing cheap


class Animation:
    """Looping sequence of BGRA frames."""

    def __init__(self, frames: List[np.ndarray], durations_ms: List[int]):
        if not frames or len(frames) != len(durations_ms):
            raise ValueError("an animation needs matching frames and durations")
        self.frames = frames
        self.durations = [max(int(d), 20) for d in durations_ms]
        self.total = sum(self.durations)

    def frame_at(self, t_ms: float) -> np.ndarray:
        t = t_ms % self.total
        for f, d in zip(self.frames, self.durations):
            if t < d:
                return f
            t -= d
        return self.frames[-1]


def load_gif(path) -> Animation:
    from PIL import Image, ImageSequence
    frames, durs = [], []
    with Image.open(path) as im:
        for fr in ImageSequence.Iterator(im):
            rgba = fr.convert("RGBA")
            scale = MAX_SIDE / max(rgba.size)
            if scale < 1:
                rgba = rgba.resize((max(int(rgba.width * scale), 1), max(int(rgba.height * scale), 1)))
            a = np.asarray(rgba)
            frames.append(cv2.cvtColor(a, cv2.COLOR_RGBA2BGRA))
            durs.append(fr.info.get("duration", im.info.get("duration", 80)) or 80)
    return Animation(frames, durs)


_STYLE = {  # face colour (BGR) per emotion for the built-in cartoon
    "contempt": (190, 110, 170), "angry": (60, 60, 230), "disgust": (80, 190, 110), "fear": (230, 170, 90), "happy": (60, 215, 255),
    "neutral": (190, 190, 190), "sad": (210, 140, 80), "surprise": (80, 180, 255),
}


def builtin_animation(emotion: str, size: int = 200, n: int = 12) -> Animation:
    """Original procedurally drawn cartoon face that bobs; expression depends on the emotion."""
    frames = []
    for i in range(n):
        img = np.zeros((size, size, 4), np.uint8)
        bob = int(6 * math.sin(2 * math.pi * i / n))
        c = (size // 2, size // 2 + bob)
        r = int(size * 0.42)
        col = (*_STYLE[emotion], 255)
        cv2.circle(img, c, r, col, -1, cv2.LINE_AA)
        cv2.circle(img, c, r, (30, 30, 30, 255), 4, cv2.LINE_AA)
        ex, ey, er = int(r * 0.42), int(r * 0.25), int(r * (0.22 if emotion in ("surprise", "fear") else 0.13))
        for sx in (-1, 1):
            cv2.circle(img, (c[0] + sx * ex, c[1] - ey), er, (255, 255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(img, (c[0] + sx * ex, c[1] - ey), max(er // 2, 2), (20, 20, 20, 255), -1, cv2.LINE_AA)
        mouth = (c[0], c[1] + int(r * 0.38))
        k = (30, 30, 30, 255)
        if emotion == "happy":
            cv2.ellipse(img, (c[0], c[1] + int(r * 0.15)), (int(r * 0.5), int(r * 0.4)), 0, 20, 160, k, 5, cv2.LINE_AA)
        elif emotion == "sad":
            cv2.ellipse(img, mouth, (int(r * 0.35), int(r * 0.25)), 0, 200, 340, k, 5, cv2.LINE_AA)
            cv2.circle(img, (c[0] + ex, c[1] - ey + er + 6 + (i * 3) % 14), 5, (255, 200, 120, 255), -1, cv2.LINE_AA)
        elif emotion == "contempt":  # smirk: one mouth corner up, one brow raised, eyes half closed
            cv2.line(img, (mouth[0] - 28, mouth[1] + 6), (mouth[0] + 10, mouth[1] + 6), k, 5, cv2.LINE_AA)
            cv2.line(img, (mouth[0] + 10, mouth[1] + 6), (mouth[0] + 30, mouth[1] - 8), k, 5, cv2.LINE_AA)
            cv2.line(img, (c[0] + ex - 14, c[1] - ey - er - 14), (c[0] + ex + 14, c[1] - ey - er - 20), k, 5, cv2.LINE_AA)
            for sx in (-1, 1):
                cv2.rectangle(img, (c[0] + sx * ex - er - 2, c[1] - ey - er - 1), (c[0] + sx * ex + er + 2, c[1] - ey - 1), col, -1)
        elif emotion == "surprise":
            cv2.ellipse(img, mouth, (int(r * 0.16), int(r * 0.22)), 0, 0, 360, k, -1, cv2.LINE_AA)
        elif emotion in ("angry", "disgust", "fear"):
            slope = {"angry": -1, "disgust": 0, "fear": 1}[emotion]  # angry: inner ends low; fear: inner ends high
            for sx in (-1, 1):
                cv2.line(img, (c[0] + sx * ex - 14, c[1] - ey - er - 8 - slope * sx * 8),
                         (c[0] + sx * ex + 14, c[1] - ey - er - 8 + slope * sx * 8), k, 5, cv2.LINE_AA)
            if emotion == "angry":
                cv2.ellipse(img, (mouth[0], mouth[1] + 12), (int(r * 0.35), int(r * 0.2)), 0, 200, 340, k, 5, cv2.LINE_AA)
                frames.append(img)
                continue
            pts = np.array([[mouth[0] + dx, mouth[1] + (6 if (j % 2) else -6)] for j, dx in enumerate(range(-30, 31, 15))], np.int32)
            cv2.polylines(img, [pts], False, k, 5, cv2.LINE_AA)
        else:
            cv2.line(img, (mouth[0] - 30, mouth[1]), (mouth[0] + 30, mouth[1]), k, 5, cv2.LINE_AA)
        frames.append(img)
    return Animation(frames, [80] * n)


class OverlayLibrary:
    def __init__(self, folder: Optional[str] = None):
        self.folder = Path(folder) if folder else None
        self._cache: Dict[Path, Animation] = {}
        self._files = self._scan()

    def _scan(self) -> Dict[str, List[Path]]:
        found: Dict[str, List[Path]] = {e: [] for e in LABELS8}
        self.unmatched: List[Path] = []
        self.default_file: Optional[Path] = None
        if not self.folder or not self.folder.is_dir():
            return found
        for e in LABELS8:
            sub = self.folder / e
            if sub.is_dir():
                found[e] += sorted(sub.glob("*.gif"))
        for f in sorted(self.folder.glob("*.gif")):
            stem = f.stem.lower()
            if stem == "default":
                self.default_file = f
                continue
            words = set(re.findall(r"[a-z]+", stem))
            hits = [e for e in LABELS8 if words & set(KEYWORDS[e])]
            if len(hits) == 1:
                found[hits[0]].append(f)
            else:  # no keyword, or ambiguous (matches several emotions): leave unused rather than guess
                self.unmatched.append(f)
        return found

    def count(self, emotion: str) -> int:
        files = self._files[emotion] or ([self.default_file] if self.default_file else [])
        return max(len(files), 1)

    def get(self, emotion: str, variant: int = 0) -> Animation:
        files = self._files[emotion] or ([self.default_file] if self.default_file else [])
        if not files:
            key = Path(f"<builtin:{emotion}>")
            if key not in self._cache:
                self._cache[key] = builtin_animation(emotion)
            return self._cache[key]
        f = files[variant % len(files)]
        if f not in self._cache:
            self._cache[f] = load_gif(f)
        return self._cache[f]

    def custom_emotions(self) -> List[str]:
        return [e for e in LABELS8 if self._files[e]]

    def preload(self) -> None:
        """Decode every GIF now so the first switch during live use does not stutter."""
        for e in LABELS8:
            for i in range(self.count(e)):
                self.get(e, i)


class OverlayManager:
    """Tracks, per face, which label is showing and when it started, so the animation restarts on each change."""

    def __init__(self, library: Optional[OverlayLibrary] = None, clock: Callable[[], float] = time.monotonic,
                 rng: Optional[random.Random] = None):
        self.library, self.clock = library or OverlayLibrary(), clock
        self.rng = rng or random.Random()
        self.state: Dict[int, Tuple[str, float, int]] = {}

    def frame_for(self, track_id: int, label: str) -> np.ndarray:
        now = self.clock()
        cur = self.state.get(track_id)
        if cur is None or cur[0] != label:
            self.state[track_id] = cur = (label, now, self.rng.randrange(self.library.count(label)))
        return self.library.get(label, cur[2]).frame_at((now - cur[1]) * 1000)

    def prune(self, active_ids) -> None:
        for tid in list(self.state):
            if tid not in active_ids:
                del self.state[tid]


def composite(frame: np.ndarray, box, overlay_bgra: np.ndarray, fill: float = 1.0) -> np.ndarray:
    """Alpha-blend the overlay, aspect-preserved and centred inside `box`, onto `frame` in place."""
    x, y, w, h = box
    oh, ow = overlay_bgra.shape[:2]
    s = min(w / ow, h / oh) * fill
    nw, nh = max(int(ow * s), 1), max(int(oh * s), 1)
    ov = cv2.resize(overlay_bgra, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    x0, y0 = x + (w - nw) // 2, y + (h - nh) // 2
    fx0, fy0 = max(x0, 0), max(y0, 0)
    fx1, fy1 = min(x0 + nw, frame.shape[1]), min(y0 + nh, frame.shape[0])
    if fx1 <= fx0 or fy1 <= fy0:
        return frame
    ov = ov[fy0 - y0:fy1 - y0, fx0 - x0:fx1 - x0]
    a = ov[..., 3:4].astype(np.float32) / 255.0
    roi = frame[fy0:fy1, fx0:fx1].astype(np.float32)
    frame[fy0:fy1, fx0:fx1] = (ov[..., :3] * a + roi * (1 - a)).astype(np.uint8)
    return frame
