import os

import numpy as np
import pytest

from emotion_recognition import EmotionAnalyzer

pytestmark = pytest.mark.skipif(not os.path.isfile(os.path.expanduser("~/.emotiefflib/enet_b2_8.onnx")),
                                reason="pretrained weights not cached")


def test_end_to_end_aligned_face():
    an = EmotionAnalyzer(detector=object())
    face = np.random.default_rng(0).integers(0, 255, (120, 120, 3), dtype=np.uint8)
    (r,) = an.analyze_frame(face, aligned=True)
    assert abs(r.probs.sum() - 1) < 1e-6 and r.valence is not None and 0 <= r.raw.agreement <= 1
