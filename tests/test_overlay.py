import numpy as np
import pytest
from PIL import Image

from emotion_recognition.labels import EMOTIONS
from emotion_recognition.overlay import (Animation, OverlayLibrary, OverlayManager, builtin_animation,
                                         composite, load_gif)


def make_gif(path, colours=((255, 0, 0), (0, 0, 255)), size=(40, 30), duration=100):
    frames = [Image.new("RGB", size, c) for c in colours]
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=duration, loop=0)


def test_load_gif_frames_and_durations(tmp_path):
    p = tmp_path / "a.gif"; make_gif(p)
    a = load_gif(p)
    assert len(a.frames) == 2 and a.frames[0].shape == (30, 40, 4) and a.total >= 200
    assert a.frame_at(0) is a.frames[0] and a.frame_at(150) is a.frames[1] and a.frame_at(a.total + 1) is a.frames[0]


def test_library_lookup_order_and_builtin_fallback(tmp_path):
    make_gif(tmp_path / "happy.gif"); make_gif(tmp_path / "default.gif", ((0, 255, 0),))
    (tmp_path / "sad").mkdir(); make_gif(tmp_path / "sad" / "z.gif", ((9, 9, 9),)); make_gif(tmp_path / "sad" / "a.gif", ((1, 1, 1),))
    lib = OverlayLibrary(str(tmp_path))
    assert lib.get("happy").frames[0][0, 0, 2] == 255            # own file (red, BGRA)
    assert lib.get("sad", 0).frames[0][0, 0, 0] == 1 and lib.get("sad", 1).frames[0][0, 0, 0] == 9  # subfolder, sorted
    assert lib.get("angry").frames[0][0, 0, 1] == 255             # default.gif
    assert set(lib.custom_emotions()) == {"happy", "sad"}
    none = OverlayLibrary(str(tmp_path / "missing"))
    assert all(none.get(e).frames[0].shape[2] == 4 for e in EMOTIONS)  # builtin for all emotions


def test_manager_restarts_animation_only_when_label_changes():
    t = [0.0]
    a = Animation([np.full((4, 4, 4), 1, np.uint8), np.full((4, 4, 4), 2, np.uint8)], [100, 100])
    class Lib:
        def count(self, e): return 1
        def get(self, e, v=0): return a
    m = OverlayManager(Lib(), clock=lambda: t[0])
    assert m.frame_for(1, "happy")[0, 0, 0] == 1
    t[0] = 0.15; assert m.frame_for(1, "happy")[0, 0, 0] == 2     # same label keeps playing
    t[0] = 0.16; assert m.frame_for(1, "sad")[0, 0, 0] == 1       # change -> restart at frame 0
    t[0] = 0.17; assert m.frame_for(2, "sad")[0, 0, 0] == 1       # another face has its own clock
    m.prune({2}); assert 1 not in m.state and 2 in m.state


def test_composite_blends_clips_and_ignores_offscreen():
    frame = np.zeros((50, 50, 3), np.uint8)
    ov = np.zeros((10, 10, 4), np.uint8); ov[..., 2] = 255; ov[..., 3] = 255
    composite(frame, (10, 10, 20, 20), ov)
    assert frame[20, 20, 2] == 255 and frame[5, 5].sum() == 0
    composite(frame, (-15, -15, 20, 20), ov)            # partly off-screen: must not raise
    composite(frame, (200, 200, 20, 20), ov)            # fully off-screen: no-op
    half = ov.copy(); half[..., 3] = 128
    f2 = np.full((20, 20, 3), 100, np.uint8); composite(f2, (0, 0, 20, 20), half)
    assert 100 < f2[10, 10, 2] < 255


def test_builtin_animation_is_animated_and_transparent_outside_face():
    a = builtin_animation("happy")
    assert len(a.frames) > 1 and not np.array_equal(a.frames[0], a.frames[3])
    assert a.frames[0][0, 0, 3] == 0


def test_filename_keywords_synonyms_and_unmatched(tmp_path):
    for n in ["sad batman.gif", "surprised batman.gif", "ugh-batman.gif", "neutral batmann.gif", "maybe neutral ?.gif",
              "confused batman.gif", "warden-minecraft.gif", "happy but sad.gif"]:
        make_gif(tmp_path / n)
    lib = OverlayLibrary(str(tmp_path))
    assert lib.count("neutral") == 2 and lib.count("sad") == 1 and lib.count("disgust") == 1 and lib.count("surprise") == 1
    assert lib.custom_emotions() == ["disgust", "neutral", "sad", "surprise"]
    assert sorted(f.name for f in lib.unmatched) == ["confused batman.gif", "happy but sad.gif", "warden-minecraft.gif"]
    lib.preload()


def test_manager_picks_among_variants_when_label_changes(tmp_path):
    make_gif(tmp_path / "neutral a.gif", ((1, 1, 1),)); make_gif(tmp_path / "neutral b.gif", ((2, 2, 2),))
    import random
    m = OverlayManager(OverlayLibrary(str(tmp_path)), rng=random.Random(0))
    seen = set()
    for i in range(20):
        m.state.clear(); seen.add(int(m.frame_for(0, "neutral")[0, 0, 0]))
    assert seen == {1, 2}
