# Changelog

All notable changes to this project are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). No release has been tagged yet.

## [Unreleased]

### Added
- Fusion of three pretrained emotion models (arithmetic or geometric mean) with agreement and entropy measures.
- YuNet face detection, IoU tracking, EMA smoothing with label hysteresis, and a RAF-DB evaluation harness with an executed analysis notebook.
- Animated per-emotion overlays that restart on each label change, matched from the user's own GIFs by file name, with built-in cartoon fallbacks.
- Robust live detection: low-light retry, head-turn gating from landmarks, and identity kept through short dropouts.
- Contempt as an eighth live emotion and a live valence/arousal map.
- Local Streamlit dashboard with a colourful theme, a sidebar readout (emotion card, valence and arousal bars, map), and a quiet Ctrl+C exit.
- Batman mode (`--batman` and a dashboard switch) using the user's own GIFs; no artwork is bundled.
- Packaging metadata, lint configuration (ruff), CI, contribution guide and issue and pull request templates.

### Changed
- CI uses `actions/checkout@v7` and `actions/setup-python@v7` (Node 24) instead of versions that run on the deprecated Node 20.

### Known limitations
- Live modes have been tried by hand on a webcam but not evaluated on labelled real footage; the head-turn threshold is uncalibrated.
- Contempt and valence/arousal are not evaluated; RAF-DB results are 7-class.
