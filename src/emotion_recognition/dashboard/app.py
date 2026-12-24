"""Streamlit dashboard. Start with:  emotion-recognition dashboard

Runs entirely on this computer: the camera is read by this process, frames are never saved or sent anywhere.
"""
import os
import sys
import tempfile
import time
from collections import deque

import cv2
import pandas as pd
import streamlit as st

from emotion_recognition.dashboard.core import (AROUSAL_GRADIENT, BATMAN_CSS, CSS, VALENCE_GRADIENT, FrameSource, History, chips_html,
                                                 gradient_bar_html, hero_html, hex_color, prob_bars_html, process_frame,
                                                 render_va_map)
from emotion_recognition.detect import make_detector
from emotion_recognition.overlay import OverlayLibrary, OverlayManager
from emotion_recognition.pipeline import EmotionAnalyzer
from emotion_recognition.track import FaceTracker
from emotion_recognition.viz import COLORS

st.set_page_config(page_title="Emotion recognition", page_icon="🎭", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading the models (first run only)...")
def load_analyzer(contempt: bool, method: str, max_yaw: float) -> EmotionAnalyzer:
    return EmotionAnalyzer(detector=make_detector(), method=method, max_yaw=max_yaw, include_contempt=contempt)


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    title_ph = st.empty()
    run = st.toggle("Run", value=False, help="Starts the camera (or the video) and the live analysis.")
    batman = st.toggle("🦇 Batman mode", value="--batman" in sys.argv[1:],
                       help="Turns the animated overlays on and uses a black-and-yellow look. Uses your own GIFs from the overlay "
                            "folder; none are bundled.")
    title_ph.markdown(f'<div class="title">{"🦇" if batman else "🎭"} Emotion recognition</div>', unsafe_allow_html=True)
    if batman:
        st.markdown(BATMAN_CSS, unsafe_allow_html=True)
    source = st.radio("Source", ["Webcam", "Video file"], horizontal=True)
    cam_index = st.number_input("Camera index", 0, 9, 0) if source == "Webcam" else 0
    upload = st.file_uploader("Video file", type=["mp4", "mov", "avi", "mkv"]) if source == "Video file" else None
    with st.expander("Settings"):
        contempt = st.checkbox("Include contempt (8th emotion)", True)
        method = st.selectbox("Fusion", ["geometric", "mean"])
        max_yaw = st.slider("Ignore faces turned beyond", 0.2, 1.0, 0.45, 0.05, help="Head-turn estimate; ~0 is frontal.")
        alpha = st.slider("Smoothing responsiveness", 0.1, 1.0, 0.4, 0.05, help="Higher reacts faster but flickers more.")
        use_overlays = st.checkbox("Animated overlays", False) or batman
        overlay_dir = st.text_input("Overlay folder", "overlays", disabled=not use_overlays)
        face_va = st.checkbox("Valence/arousal map on the face", True)
    st.divider()
    st.subheader("Live readout")
    label_ph = st.empty()
    val_ph = st.empty()
    aro_ph = st.empty()
    map_ph = st.empty()
    st.caption("Valence: negative to positive. Arousal: calm to intense. Both come from one model, are roughly in "
               "[-1, 1], and are estimates, not measurements of feeling.")

# ---------------------------------------------------------------- main area
st.caption("Everything runs on this computer. Frames are not saved or sent anywhere.")
video_col, prob_col = st.columns([3, 2])
video_ph = video_col.empty()
with prob_col:
    st.markdown("**Probabilities (largest face)**")
    prob_ph = st.empty()
    chips_ph = st.empty()
    status_ph = st.empty()
st.markdown("**Timeline (last ~10 seconds)**")
timeline_ph = st.empty()


def show_idle():
    label_ph.markdown(hero_html(None), unsafe_allow_html=True)
    val_ph.markdown(gradient_bar_html(None, "Valence", "negative", "positive", VALENCE_GRADIENT), unsafe_allow_html=True)
    aro_ph.markdown(gradient_bar_html(None, "Arousal", "calm", "intense", AROUSAL_GRADIENT), unsafe_allow_html=True)
    map_ph.image(render_va_map(None, None), width="stretch")
    video_ph.info("Switch **Run** on in the sidebar to start." if not run else "Waiting for the video...")


if not run:
    show_idle()
    st.stop()

# ---------------------------------------------------------------- live loop
try:
    analyzer = load_analyzer(contempt, method, max_yaw)
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()
analyzer.tracker = FaceTracker(labels=analyzer.labels, alpha=alpha)

tmp_path = None
if source == "Video file":
    if upload is None:
        st.warning("Upload a video file first.")
        st.stop()
    with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(upload.name)[1]) as tf:
        tf.write(upload.getbuffer())
        tmp_path = tf.name
src = FrameSource(path=tmp_path) if tmp_path else FrameSource(camera=int(cam_index))
if not src.ok:
    st.error("Could not open the video source. For a webcam, allow camera access for the app that launched this "
             "dashboard (macOS: System Settings > Privacy & Security > Camera) and check the camera index.")
    st.stop()

overlays = OverlayManager(OverlayLibrary(overlay_dir)) if use_overlays else None
if overlays is not None:
    overlays.library.preload()
history = History(analyzer.labels, maxlen=150)
trail = deque(maxlen=40)
chart_colors = [hex_color(l) for l in analyzer.labels]
n, last, fps = 0, time.time(), 0.0
try:
    while True:
        frame = src.read()
        if frame is None:
            video_ph.info("End of video.")
            break
        ui = process_frame(frame, analyzer, overlays, history, trail, face_va)
        video_ph.image(ui.annotated, channels="BGR", width="stretch")
        now = time.time(); fps = 0.9 * fps + 0.1 / max(now - last, 1e-6) if n else 0.0; last = now
        p = ui.primary
        if p is None:
            label_ph.markdown(hero_html(None), unsafe_allow_html=True)
            val_ph.markdown(gradient_bar_html(None, "Valence", "negative", "positive", VALENCE_GRADIENT), unsafe_allow_html=True)
            aro_ph.markdown(gradient_bar_html(None, "Arousal", "calm", "intense", AROUSAL_GRADIENT), unsafe_allow_html=True)
            map_ph.image(render_va_map(None, None, list(trail)), width="stretch")
        else:
            label_ph.markdown(hero_html(p.label, float(p.probs[ui.labels.index(p.label)]),
                                        "" if p.reliable else "held, face turned"), unsafe_allow_html=True)
            if p.valence is not None:
                val_ph.markdown(gradient_bar_html(p.valence, "Valence", "negative", "positive", VALENCE_GRADIENT), unsafe_allow_html=True)
                aro_ph.markdown(gradient_bar_html(p.arousal, "Arousal", "calm", "intense", AROUSAL_GRADIENT), unsafe_allow_html=True)
            map_ph.image(render_va_map(p.valence, p.arousal, list(trail), COLORS[p.label]), width="stretch")
        if n % 4 == 0:
            if p is not None:
                prob_ph.markdown(prob_bars_html(ui.labels, p.probs), unsafe_allow_html=True)
            timeline_ph.area_chart(pd.DataFrame(history.columns()).fillna(0.0), color=chart_colors, height=240)
            chips_ph.markdown(chips_html(fps, ui.n_faces, None if p is None or p.raw is None else p.raw.agreement),
                              unsafe_allow_html=True)
            status_ph.caption("" if p is None or p.reliable else "Face turned away: showing the last reliable reading.")
        n += 1
finally:
    src.release()
    if tmp_path:
        os.unlink(tmp_path)
