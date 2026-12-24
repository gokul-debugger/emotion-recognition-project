"""Fusion of per-model probability vectors into one prediction."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from .labels import EMOTIONS

EPS = 1e-9


@dataclass
class FusionResult:
    probs: np.ndarray      # (7,) or (8,) fused, sums to 1
    label: str
    confidence: float      # max fused probability
    agreement: float       # fraction of models whose argmax equals the fused label
    entropy: float         # normalised 0..1 (1 = completely uncertain)


def fuse(model_probs: Sequence[np.ndarray], weights: Optional[Sequence[float]] = None,
         method: str = "geometric", labels: Sequence[str] = EMOTIONS) -> FusionResult:
    """Combine (n_models, len(labels)) probabilities (7 by default, 8 with Contempt).

    method 'mean': weighted arithmetic mean (robust to one outlier model).
    method 'geometric': weighted log-probability mean (product of experts; rewards consensus).
    """
    p = np.clip(np.asarray(model_probs, dtype=np.float64), EPS, 1.0)
    if p.ndim != 2 or p.shape[1] != len(labels):
        raise ValueError(f"expected (n, {len(labels)}) probabilities, got {p.shape}")
    w = np.ones(len(p)) if weights is None else np.asarray(weights, dtype=np.float64)
    if w.shape != (len(p),) or (w < 0).any() or w.sum() <= 0:
        raise ValueError("weights must be non-negative, one per model, with positive sum")
    w = w / w.sum()
    if method == "mean":
        f = (w[:, None] * p).sum(axis=0)
    elif method == "geometric":
        f = np.exp((w[:, None] * np.log(p)).sum(axis=0))
    else:
        raise ValueError(f"unknown fusion method: {method!r}")
    f = f / f.sum()
    k = int(np.argmax(f))
    ent = float(-(f * np.log(f)).sum() / np.log(len(f)))
    agree = float(np.mean(np.argmax(p, axis=1) == k))
    return FusionResult(f, labels[k], float(f[k]), agree, ent)
