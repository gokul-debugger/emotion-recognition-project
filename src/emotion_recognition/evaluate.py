"""Read-only evaluation on a RAF-DB style folder (test/<1..7>/*.jpg), comparing each model with the fusions."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np

from .fusion import fuse
from .labels import EMOTIONS, RAFDB
from .models import DEFAULT_MODELS, Backend

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def confusion(y_true, y_pred, n: int = len(EMOTIONS)) -> np.ndarray:
    m = np.zeros((n, n), dtype=int)
    for t, p in zip(y_true, y_pred):
        m[t, p] += 1
    return m


def metrics(y_true, y_pred) -> dict:
    cm = confusion(y_true, y_pred)
    tp = np.diag(cm).astype(float)
    prec = tp / np.clip(cm.sum(0), 1, None)
    rec = tp / np.clip(cm.sum(1), 1, None)
    f1 = np.where(prec + rec > 0, 2 * prec * rec / np.clip(prec + rec, 1e-12, None), 0.0)
    present = cm.sum(1) > 0
    return {"accuracy": float(tp.sum() / max(cm.sum(), 1)),
            "macro_f1": float(f1[present].mean()),
            "mean_class_recall": float(rec[present].mean()),
            "per_class_f1": {e: float(f) for e, f in zip(EMOTIONS, f1)},
            "confusion": cm.tolist()}


def list_samples(root: Path, limit_per_class: int = 0):
    samples = []
    for folder, emo in RAFDB.items():
        files = sorted(p for p in (root / folder).glob("*") if p.suffix.lower() in IMG_EXT)
        samples += [(p, EMOTIONS.index(emo)) for p in (files[:limit_per_class] if limit_per_class else files)]
    return samples


def collect_probs(root: str, models=DEFAULT_MODELS, limit_per_class: int = 0, batch: int = 32, progress=None):
    """Run every model over the folder. Returns (P[models, N, 7], y[N], paths)."""
    samples = list_samples(Path(root), limit_per_class)
    if not samples:
        raise FileNotFoundError(f"no images under {root}/<1..7>/")
    backends = [Backend(m) for m in models]
    y = np.array([t for _, t in samples])
    probs: List[List[np.ndarray]] = [[] for _ in backends]
    for i in range(0, len(samples), batch):
        imgs = [cv2.imread(str(p)) for p, _ in samples[i:i + batch]]
        if any(im is None for im in imgs):
            raise RuntimeError("an image could not be read")
        for k, b in enumerate(backends):
            probs[k].append(b.predict(imgs)[0])
        if progress:
            progress(min(i + batch, len(samples)), len(samples))
    return np.stack([np.concatenate(p) for p in probs]), y, [p.name for p, _ in samples]


def results_from_probs(P: np.ndarray, y: np.ndarray, models=DEFAULT_MODELS) -> Dict:
    res = {"n": int(len(y)), "models": list(models), "results": {}}
    for k, m in enumerate(models):
        res["results"][m] = metrics(y, P[k].argmax(1))
    for method in ("mean", "geometric"):
        pred = [EMOTIONS.index(fuse(P[:, i], method=method).label) for i in range(len(y))]
        res["results"][f"fusion_{method}"] = metrics(y, pred)
    return res


def evaluate(root: str, models=DEFAULT_MODELS, limit_per_class: int = 0, batch: int = 32, progress=None) -> Dict:
    P, y, _ = collect_probs(root, models, limit_per_class, batch, progress)
    return results_from_probs(P, y, models)


def summary_table(res: dict) -> str:
    rows = ["| system | accuracy | macro F1 | mean class recall |", "|---|---|---|---|"]
    for name, m in res["results"].items():
        rows.append(f"| {name} | {m['accuracy']:.3f} | {m['macro_f1']:.3f} | {m['mean_class_recall']:.3f} |")
    return "\n".join(rows)


def save(res: dict, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(res, indent=2))
