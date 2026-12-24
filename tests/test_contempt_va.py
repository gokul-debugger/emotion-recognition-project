import numpy as np
import pytest

from emotion_recognition import EMOTIONS, EmotionAnalyzer, FaceTracker, fuse
from emotion_recognition.detect import Face
from emotion_recognition.labels import LABELS8, MODEL8, to_all8, to_canonical
from emotion_recognition.overlay import OverlayLibrary, builtin_animation
from emotion_recognition.viz import draw, draw_va


def test_label_sets_and_conversions():
    assert LABELS8 == [m.lower().replace("anger", "angry").replace("happiness", "happy").replace("sadness", "sad") for m in MODEL8]
    p8 = np.full(8, 0.1); p8[1] = 0.3
    a = to_all8(p8); c = to_canonical(p8)
    assert a.shape == (8,) and abs(a.sum() - 1) < 1e-9 and LABELS8[int(a.argmax())] == "contempt"
    assert c.shape == (7,) and abs(c.sum() - 1) < 1e-9          # 7-class path (used for RAF-DB) still drops contempt


def test_fuse_with_eight_labels_and_default_still_seven():
    p = np.full(8, 0.02); p[1] = 0.86
    r = fuse([p, p, p], labels=LABELS8)
    assert r.label == "contempt" and r.probs.shape == (8,)
    with pytest.raises(ValueError):
        fuse([p, p])                                            # 8 columns without labels=LABELS8
    assert fuse([np.eye(7)[3] * .9 + .1 / 7] * 2).label == "happy"


def test_tracker_uses_its_label_list():
    t = FaceTracker(labels=LABELS8); box = (0, 0, 40, 40)
    ids = t.associate([box]); tr = t.update(box, ids[0], np.eye(8)[1] * .9 + .1 / 8)
    assert tr.label == "contempt"


class Backend8:
    name = "fake"; has_va = True
    def predict(self, faces, contempt=False):
        n = 8 if contempt else 7; p = np.full((len(faces), n), 0.01)
        p[:, LABELS8.index("contempt") if contempt else EMOTIONS.index("sad")] = 1
        return p / p.sum(1, keepdims=True), np.tile([-0.4, 0.3], (len(faces), 1))


class Det:
    def detect_faces(self, f):
        lm = np.array([[80, 100], [120, 100], [100, 125], [85, 150], [115, 150]], np.float32)
        return [Face((60, 60, 120, 120), 0.9, lm)]


def test_analyzer_eight_vs_seven_and_va_values():
    frame = np.zeros((240, 320, 3), np.uint8)
    (r8,) = EmotionAnalyzer(detector=Det(), backends=[Backend8()]).analyze_frame(frame)
    assert r8.label == "contempt" and len(r8.probs) == 8 and abs(r8.valence + 0.4) < 1e-9 and abs(r8.arousal - 0.3) < 1e-9
    (r7,) = EmotionAnalyzer(detector=Det(), backends=[Backend8()], include_contempt=False).analyze_frame(frame)
    assert r7.label == "sad" and len(r7.probs) == 7


def test_draw_shows_va_panel_and_handles_edges():
    frame = np.full((240, 320, 3), 200, np.uint8)
    (r,) = EmotionAnalyzer(detector=Det(), backends=[Backend8()]).analyze_frame(frame)
    out = draw(frame, [r])
    x, y, w, h = r.box; px0 = x + w + 8                          # panel sits right of the face
    assert out[y + 5, px0 + 5].mean() < 120 < frame[y + 5, px0 + 5].mean()
    right_edge = frame.copy(); draw_va(right_edge, (250, 60, 60, 60), 1.0, -1.0)  # no room on the right: goes left, no error
    draw_va(right_edge, (0, 0, 10, 10), 5.0, 5.0)                                  # out-of-range values are clipped
    tiny = np.zeros((40, 40, 3), np.uint8); draw_va(tiny, (0, 0, 10, 10), 0, 0)     # frame smaller than panel: silently skipped


def test_contempt_overlay_builtin_and_keywords(tmp_path):
    from PIL import Image
    a = builtin_animation("contempt"); assert len(a.frames) > 1 and a.frames[0][0, 0, 3] == 0
    Image.new("RGB", (20, 20), (9, 9, 9)).save(tmp_path / "smug smirk.gif")
    lib = OverlayLibrary(str(tmp_path))
    assert lib.count("contempt") == 1 and lib.custom_emotions() == ["contempt"] and not lib.unmatched
