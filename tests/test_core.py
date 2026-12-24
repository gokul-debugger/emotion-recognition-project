import numpy as np
import pytest

from emotion_recognition import EMOTIONS, FaceTracker, fuse
from emotion_recognition.evaluate import metrics
from emotion_recognition.labels import MODEL8, to_canonical
from emotion_recognition.track import iou


def onehot(i, conf=0.9):
    p = np.full(7, (1 - conf) / 6)
    p[i] = conf
    return p


def test_to_canonical_drops_contempt_and_normalises():
    p8 = np.full(8, 0.1)
    p8[MODEL8.index("Contempt")] = 0.3
    p8[MODEL8.index("Happiness")] = 0.2
    c = to_canonical(p8)
    assert c.shape == (7,) and abs(c.sum() - 1) < 1e-9
    assert EMOTIONS[int(c.argmax())] == "happy"


@pytest.mark.parametrize("method", ["mean", "geometric"])
def test_fuse_consensus(method):
    r = fuse([onehot(3), onehot(3), onehot(3)], method=method)
    assert r.label == "happy" and r.agreement == 1.0 and r.entropy < 0.5


def test_fuse_outvotes_single_outlier_and_reports_disagreement():
    r = fuse([onehot(3), onehot(3), onehot(5)])
    assert r.label == "happy" and abs(r.agreement - 2 / 3) < 1e-9


def test_fuse_weights_and_validation():
    assert fuse([onehot(3), onehot(5)], weights=[0.1, 0.9], method="mean").label == "sad"
    with pytest.raises(ValueError):
        fuse([onehot(3)], weights=[0.0])
    with pytest.raises(ValueError):
        fuse([np.ones(5) / 5])
    with pytest.raises(ValueError):
        fuse([onehot(3)], method="x")


def test_iou():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert iou((0, 0, 10, 10), (20, 20, 5, 5)) == 0.0


def test_tracker_identity_and_expiry():
    t = FaceTracker(max_missing=2)
    ids = t.associate([(10, 10, 50, 50)])
    t1 = t.update((10, 10, 50, 50), ids[0], onehot(3))
    ids = t.associate([(14, 12, 50, 50)])
    t2 = t.update((14, 12, 50, 50), ids[0], onehot(3))
    assert t1.id == t2.id
    for _ in range(4):
        t.associate([])
    assert t.tracks == {}


def test_smoothing_suppresses_single_frame_flicker_but_follows_real_change():
    t = FaceTracker(alpha=0.4, switch_margin=0.08)
    box = (0, 0, 40, 40)
    tid = None
    for _ in range(6):
        ids = t.associate([box]); tr = t.update(box, ids[0], onehot(3))
    ids = t.associate([box]); tr = t.update(box, ids[0], onehot(5))   # one-frame glitch
    assert tr.label == "happy"
    for _ in range(8):                                               # sustained change
        ids = t.associate([box]); tr = t.update(box, ids[0], onehot(5))
    assert tr.label == "sad"


def test_metrics():
    y = [0, 0, 1, 1, 3]
    m = metrics(y, [0, 1, 1, 1, 3])
    assert abs(m["accuracy"] - 0.8) < 1e-9
    assert 0 < m["macro_f1"] <= 1
