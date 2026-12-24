import numpy as np

from emotion_recognition import EMOTIONS, EmotionAnalyzer, FaceTracker
from emotion_recognition.labels import LABELS8
from emotion_recognition.detect import Face, enhance_for_detection


def lm(nose_dx=0.0, roll=0.0):
    """Landmarks for a face with inter-eye distance 40: eyes level, nose below the eye midpoint, shifted by nose_dx."""
    re, le = np.array([80.0, 100.0]), np.array([120.0, 100.0])
    nose = np.array([100.0 + nose_dx, 125.0])
    pts = np.array([re, le, nose, [85.0, 150.0], [115.0, 150.0]])
    if roll:
        c, s = np.cos(roll), np.sin(roll); R = np.array([[c, -s], [s, c]]); pts = (pts - [100, 125]) @ R.T + [100, 125]
    return pts.astype(np.float32)


def test_yaw_ratio_frontal_vs_turned_and_roll_invariant():
    assert abs(Face((0, 0, 1, 1), 1, lm()).yaw_ratio()) < 1e-6
    assert abs(Face((0, 0, 1, 1), 1, lm(30)).yaw_ratio()) > 0.6 and not Face((0, 0, 1, 1), 1, lm(30)).is_frontal()
    assert Face((0, 0, 1, 1), 1, lm(8)).is_frontal()
    assert abs(Face((0, 0, 1, 1), 1, lm(0, roll=0.4)).yaw_ratio()) < 0.05   # head tilt is not a turn


def test_enhance_lifts_dark_frames_and_keeps_shape():
    dark = np.full((120, 160, 3), 25, np.uint8); dark[40:80, 60:100] = 45
    out = enhance_for_detection(dark)
    assert out.shape == dark.shape and out.dtype == np.uint8 and out.mean() > dark.mean() * 1.5


def test_tracker_keeps_identity_across_a_dropout_and_a_jump():
    t = FaceTracker()
    ids = t.associate([(100, 100, 80, 80)]); t.update((100, 100, 80, 80), ids[0], np.eye(7)[3])
    for _ in range(20):                                    # face lost for 20 frames (< max_missing 30)
        t.associate([])
    ids = t.associate([(190, 110, 80, 80)])                # reappears 90 px away with no box overlap
    assert ids == [0]
    for _ in range(40):
        t.associate([])
    assert t.tracks == {}


def test_touch_moves_track_without_changing_emotion():
    t = FaceTracker(); ids = t.associate([(0, 0, 50, 50)]); tr = t.update((0, 0, 50, 50), ids[0], np.eye(7)[3])
    before = tr.probs.copy(); t.associate([(5, 5, 50, 50)]); t.touch((5, 5, 50, 50), 0)
    assert np.array_equal(t.tracks[0].probs, before) and t.tracks[0].box == (5, 5, 50, 50)


class FakeBackend:
    name = "fake"; has_va = False
    def __init__(self): self.calls = 0
    def predict(self, faces, contempt=False):
        self.calls += len(faces); n = 8 if contempt else 7; i = (LABELS8 if contempt else EMOTIONS).index("happy")
        return np.tile(np.eye(n)[i] * 0.9 + 0.1 / n, (len(faces), 1)), None


class FakeDetector:
    def __init__(self): self.faces = []
    def detect_faces(self, frame): return self.faces


def test_turned_face_is_held_not_reclassified_and_unseen_turned_face_is_unclassified():
    det, be = FakeDetector(), FakeBackend()
    an = EmotionAnalyzer(detector=det, backends=[be], max_yaw=0.45)
    frame = np.zeros((300, 300, 3), np.uint8)
    det.faces = [Face((60, 60, 120, 120), 0.9, lm(30) + [0, 0])]           # turned, never seen frontally
    (r,) = an.analyze_frame(frame)
    assert r.label is None and not r.reliable and be.calls == 0
    det.faces = [Face((60, 60, 120, 120), 0.9, lm(0))]                      # frontal -> classified
    (r,) = an.analyze_frame(frame)
    assert r.label == "happy" and r.reliable and be.calls == 1
    det.faces = [Face((62, 60, 120, 120), 0.9, lm(30))]                     # turns away -> held, no new inference
    (r,) = an.analyze_frame(frame)
    assert r.label == "happy" and not r.reliable and r.raw is None and be.calls == 1 and r.track_id == 0
