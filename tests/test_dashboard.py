from collections import deque
from pathlib import Path

import cv2
import numpy as np
import pytest

from emotion_recognition.dashboard.core import FrameSource, History, hex_color, primary_face, process_frame, render_va_map
from emotion_recognition.labels import LABELS8
from emotion_recognition.pipeline import FaceReading


def reading(label="happy", box=(10, 10, 50, 50), v=0.5, a=-0.2, reliable=True, n=8):
    probs = np.full(n, 0.02); probs[LABELS8.index(label) if n == 8 else 3] = 0.9
    return FaceReading(0, box, label, probs / probs.sum(), None, v, a, reliable)


def test_history_window_and_columns():
    h = History(["a", "b"], maxlen=3)
    assert h.columns() == {"a": [], "b": []}
    for i in range(5):
        h.add(np.array([i, 1 - i]) if i != 2 else None)
    cols = h.columns()
    assert len(cols["a"]) == 3 and np.isnan(cols["a"][0]) and cols["a"][1:] == [3.0, 4.0]


def test_primary_face_picks_largest_labelled():
    small, big = reading(box=(0, 0, 20, 20)), reading("sad", box=(0, 0, 60, 60))
    unlabeled = FaceReading(-1, (0, 0, 200, 200), None, None, None, None, None, False)
    assert primary_face([small, big, unlabeled]) is big and primary_face([unlabeled]) is None and primary_face([]) is None


def test_va_map_point_lands_in_the_right_quadrant():
    size = 240
    colour = (0, 255, 0)  # BGR green; the map is RGB
    for v, a, quad in [(0.8, 0.8, "tr"), (-0.8, 0.8, "tl"), (-0.8, -0.8, "bl"), (0.8, -0.8, "br")]:
        img = render_va_map(v, a, color_bgr=colour, size=size)
        ys, xs = np.where((img[..., 1] == 255) & (img[..., 0] == 0) & (img[..., 2] == 0))
        assert len(xs) > 20, quad
        cx, cy = xs.mean(), ys.mean()
        assert (cx > size / 2) == (v > 0) and (cy < size / 2) == (a > 0), quad
    assert render_va_map(None, None).shape == (240, 240, 3)
    render_va_map(9, -9, trail=[(0, 0), (1, 1), (5, -5)])  # out-of-range values must not raise


def test_hex_color():
    assert hex_color("happy") == "#ffd73c" or hex_color("happy").startswith("#")
    assert all(len(hex_color(l)) == 7 for l in LABELS8)


def test_frame_source_reads_a_video_file_then_none(tmp_path):
    p = str(tmp_path / "t.mp4")
    w = cv2.VideoWriter(p, cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
    for i in range(5): w.write(np.full((48, 64, 3), i * 40, np.uint8))
    w.release()
    s = FrameSource(path=p)
    assert s.ok
    n = 0
    while s.read() is not None:
        n += 1
    assert n == 5
    s.release()
    assert not FrameSource(path=str(tmp_path / "missing.mp4")).ok


class FakeAnalyzer:
    labels = LABELS8
    def __init__(self, readings): self.r = readings
    def analyze_frame(self, frame): return self.r


def test_process_frame_updates_history_trail_and_skips_held_points():
    frame = np.zeros((120, 160, 3), np.uint8); h, t = History(LABELS8), deque(maxlen=5)
    ui = process_frame(frame, FakeAnalyzer([reading()]), None, h, t)
    assert ui.n_faces == 1 and ui.primary.label == "happy" and len(h.rows) == 1 and list(t) == [(0.5, -0.2)]
    process_frame(frame, FakeAnalyzer([reading(reliable=False)]), None, h, t)   # held reading: not added to the trail
    process_frame(frame, FakeAnalyzer([]), None, h, t)                          # no face: history gets a gap
    assert len(t) == 1 and len(h.rows) == 3 and np.isnan(h.rows[-1]).all()


def test_dashboard_app_renders_and_runs_a_loop_with_fakes(monkeypatch):
    streamlit_testing = pytest.importorskip("streamlit.testing.v1")
    import emotion_recognition.dashboard.core as core
    import emotion_recognition.detect as detect
    import emotion_recognition.pipeline as pipeline

    class FakeSource:
        def __init__(self, camera=None, path=None): self.n = 0; self.ok = True
        def read(self):
            self.n += 1
            return np.zeros((90, 120, 3), np.uint8) if self.n <= 6 else None
        def release(self): pass

    class FakeEA:
        labels = LABELS8
        def __init__(self, **kw): self.tracker = None
        def analyze_frame(self, frame): return [reading(v=0.4, a=0.6)]

    monkeypatch.setattr(core, "FrameSource", FakeSource)
    monkeypatch.setattr(pipeline, "EmotionAnalyzer", FakeEA)
    monkeypatch.setattr(detect, "make_detector", lambda *a, **k: object())
    app = str(Path(core.__file__).with_name("app.py"))
    at = streamlit_testing.AppTest.from_file(app, default_timeout=60).run()
    assert not at.exception and any("No face" in m.value for m in at.sidebar.markdown)   # idle: nothing running, no camera opened
    at.sidebar.toggle[0].set_value(True).run()
    assert not at.exception
    side = " ".join(m.value for m in at.sidebar.markdown)
    assert "happy" in side and "Valence</b> +0.40" in side and "Arousal</b> +0.60" in side
    assert "left:calc(70.0%" in side and "left:calc(80.0%" in side          # +0.40 -> 70%, +0.60 -> 80% along the gradient
    main = " ".join(m.value for m in at.main.markdown)
    assert "pfill" in main and "FPS" in main and "Models agree" in main
    assert any("End of video" in i.value for i in at.info)


def test_colour_helpers_html():
    from emotion_recognition.dashboard.core import CSS, chips_html, gradient_bar_html, hero_html, prob_bars_html
    h = hero_html("happy", 0.88, "held, face turned")
    assert "happy" in h and "88% confident" in h and "held, face turned" in h and hex_color("happy") in h and "😄" in h
    assert "No face" in hero_html(None)
    g = gradient_bar_html(-1.0, "Valence", "negative", "positive", "linear-gradient(red,blue)")
    assert "left:calc(0.0%" in g and "-1.00" in g
    assert "left:calc(100.0%" in gradient_bar_html(5.0, "A", "l", "r", "x")          # clipped to the bar
    assert "opacity:.35" in gradient_bar_html(None, "Valence", "l", "r", "x")
    probs = np.array([0.1, 0.05, 0.05, 0.05, 0.6, 0.05, 0.05, 0.05])
    b = prob_bars_html(LABELS8, probs)
    assert b.count('class="prow"') == 8 and "width:60.0%" in b and b.count("box-shadow") == 1   # only the top row glows
    c = chips_html(29.6, 2, 0.667)
    assert ">30<" in c and ">2<" in c and "67%" in c and "-" in chips_html(1, 0, None)
    assert "<style>" in CSS and "</style>" in CSS


def test_dashboard_launcher_exits_quietly_on_ctrl_c(monkeypatch, capsys):
    import subprocess

    from emotion_recognition import cli
    seen = {}
    def fake_call(cmd, *a, **k):
        seen["cmd"] = cmd; raise KeyboardInterrupt
    monkeypatch.setattr(subprocess, "call", fake_call)
    assert cli.main(["dashboard", "--port", "8123"]) == 130
    cmd = seen["cmd"]
    assert "--server.address" in cmd and cmd[cmd.index("--server.address") + 1] == "127.0.0.1"   # local only
    assert cmd[cmd.index("--browser.gatherUsageStats") + 1] == "false" and "8123" in cmd
    assert "Dashboard stopped." in capsys.readouterr().err


def test_batman_mode_toggle_changes_look_and_turns_overlays_on(monkeypatch):
    streamlit_testing = pytest.importorskip("streamlit.testing.v1")
    import emotion_recognition.dashboard.core as core
    import emotion_recognition.detect as detect
    import emotion_recognition.pipeline as pipeline

    class FakeSource:
        def __init__(self, camera=None, path=None): self.ok = True
        def read(self): return None
        def release(self): pass

    class FakeEA:
        labels = LABELS8
        def __init__(self, **kw): self.tracker = None
        def analyze_frame(self, frame): return []

    monkeypatch.setattr(core, "FrameSource", FakeSource)
    monkeypatch.setattr(pipeline, "EmotionAnalyzer", FakeEA)
    monkeypatch.setattr(detect, "make_detector", lambda *a, **k: object())
    app = str(Path(core.__file__).with_name("app.py"))
    at = streamlit_testing.AppTest.from_file(app, default_timeout=60).run()
    side = " ".join(m.value for m in at.sidebar.markdown)
    assert "🎭" in side and "#f5c518" not in side                      # off by default: normal look
    toggles = {t.label: t for t in at.sidebar.toggle}
    assert "🦇 Batman mode" in toggles
    toggles["🦇 Batman mode"].set_value(True).run()
    assert not at.exception
    side = " ".join(m.value for m in at.sidebar.markdown)
    assert "🦇 Emotion recognition" in side and "#f5c518" in side       # themed title and black-and-yellow CSS
    overlay_box = [c for c in at.sidebar.checkbox if c.label == "Animated overlays"][0]
    assert overlay_box.value is False                                   # the box itself is untouched, the mode forces overlays on


def test_batman_flag_enables_overlays_in_the_cli(monkeypatch, tmp_path):
    from emotion_recognition import cli
    (tmp_path / "overlays").mkdir()
    (tmp_path / "overlays" / "happy batman.gif").write_bytes(b"")      # matched by name; never decoded in this test
    monkeypatch.chdir(tmp_path)
    ns = type("A", (), {"overlays": None, "batman": True})()
    monkeypatch.setattr("emotion_recognition.overlay.OverlayLibrary.preload", lambda self: None)
    mgr = cli._overlays(ns)
    assert mgr is not None and mgr.library.count("happy") == 1
    assert cli._overlays(type("A", (), {"overlays": None, "batman": False})()) is None   # without the flag: no overlays


def test_dashboard_batman_flag_is_passed_to_streamlit(monkeypatch):
    import subprocess

    from emotion_recognition import cli
    seen = {}
    monkeypatch.setattr(subprocess, "call", lambda cmd, *a, **k: seen.setdefault("cmd", cmd) and 0)
    assert cli.main(["dashboard", "--batman"]) == 0
    assert seen["cmd"][-2:] == ["--", "--batman"]
    seen.clear()
    cli.main(["dashboard"])
    assert "--batman" not in seen["cmd"]
