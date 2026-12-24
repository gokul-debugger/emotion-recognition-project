from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2

from .evaluate import evaluate, save, summary_table
from .pipeline import EmotionAnalyzer
from .viz import draw


def _overlays(a):
    folder = getattr(a, "overlays", None)
    if folder is None and getattr(a, "batman", False):
        folder = "overlays"  # Batman mode always uses the animated overlays
    if folder is None:
        return None
    from .overlay import OverlayLibrary, OverlayManager
    lib = OverlayLibrary(folder)
    lib.preload()
    for e in lib.custom_emotions():
        print(f"overlay {e}: {lib.count(e)} gif(s)", file=sys.stderr)
    if lib.unmatched:
        print("overlay: not matched to any emotion (rename to include one): " + ", ".join(f.name for f in lib.unmatched), file=sys.stderr)
    return OverlayManager(lib)


def _analyzer(a) -> EmotionAnalyzer:
    from .detect import make_detector
    return EmotionAnalyzer(detector=make_detector(getattr(a, "yunet", None)), method=a.method, max_yaw=a.max_yaw,
                           include_contempt=not a.no_contempt)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="emotion-recognition", description="Fused, tracked, smoothed face emotion recognition.")
    sub = p.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--overlays", nargs="?", const="overlays", default=None, metavar="DIR",
                        help="draw an animation over each face that restarts on every emotion change; "
                             "optional folder of your own GIFs (default ./overlays, else built-in cartoon)")
    common.add_argument("--batman", action="store_true",
                        help="Batman mode: turn the overlays on and use your own Batman GIFs from ./overlays (none are bundled)")
    common.add_argument("--max-yaw", type=float, default=0.45,
                        help="faces turned more than this (nose offset in eye-distances; ~0 frontal) are not classified")
    common.add_argument("--no-contempt", action="store_true", help="show the 7 RAF-DB emotions only (drop contempt)")
    common.add_argument("--method", choices=["geometric", "mean"], default="geometric")
    common.add_argument("--yunet", help="path to the YuNet .onnx face detector (default: ./weights/face_detection_yunet_2023mar.onnx)")

    i = sub.add_parser("image", parents=[common], help="analyze an image")
    i.add_argument("path"); i.add_argument("-o", "--output"); i.add_argument("--aligned", action="store_true",
                   help="image is already a cropped face; skip detection")
    v = sub.add_parser("video", parents=[common], help="analyze a video; writes annotated video and per-frame CSV")
    v.add_argument("path"); v.add_argument("-o", "--output", default="output/annotated.mp4"); v.add_argument("--csv", default="output/timeline.csv")
    w = sub.add_parser("webcam", parents=[common], help="live webcam window (press q to quit)")
    w.add_argument("--camera", type=int, default=0)
    d = sub.add_parser("dashboard", help="open the local Streamlit dashboard in your browser")
    d.add_argument("--port", type=int, default=8501)
    d.add_argument("--batman", action="store_true", help="start with Batman mode switched on")
    e = sub.add_parser("eval", help="evaluate models and fusions on a RAF-DB style test folder (read-only)")
    e.add_argument("root", help="folder containing 1..7 subfolders"); e.add_argument("--limit", type=int, default=0, help="max images per class (0 = all)")
    e.add_argument("-o", "--output", default="output/eval.json")
    a = p.parse_args(argv)

    if a.cmd == "eval":
        res = evaluate(a.root, limit_per_class=a.limit, progress=lambda d, t: print(f"\r{d}/{t}", end="", file=sys.stderr))
        print(file=sys.stderr)
        save(res, a.output)
        print(f"n={res['n']}\n" + summary_table(res))
        return 0

    if a.cmd == "dashboard":
        import importlib.util
        import subprocess
        if importlib.util.find_spec("streamlit") is None:
            print('error: Streamlit is not installed. Run: pip install -e ".[dashboard]"', file=sys.stderr)
            return 2
        from .dashboard.core import THEME_FLAGS
        app = Path(__file__).parent / "dashboard" / "app.py"
        try:
            return subprocess.call([sys.executable, "-m", "streamlit", "run", str(app), "--server.address", "127.0.0.1",
                                    "--server.port", str(a.port), "--browser.gatherUsageStats", "false", *THEME_FLAGS,
                                    *(["--", "--batman"] if a.batman else [])])
        except KeyboardInterrupt:  # Ctrl+C is the normal way to stop the dashboard
            print("\nDashboard stopped.", file=sys.stderr)
            return 130

    an = _analyzer(a)
    ov = _overlays(a)
    if a.cmd == "image":
        img = cv2.imread(a.path)
        if img is None:
            print(f"error: cannot read {a.path}", file=sys.stderr); return 2
        rs = an.analyze_frame(img, aligned=a.aligned)
        for r in rs:
            if r.label is None:
                print("face turned away; not classified"); continue
            top = sorted(zip(an.labels, r.probs), key=lambda t: -t[1])[:3]
            va = "" if r.valence is None else f"  valence={r.valence:+.2f} arousal={r.arousal:+.2f}"
            print(f"{r.label}  agreement={'-' if r.raw is None else format(r.raw.agreement, '.2f')}  " + ", ".join(f"{k} {v:.2f}" for k, v in top) + va)
        if not rs:
            print("no face found")
        if a.output:
            Path(a.output).parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(a.output, draw(img, rs, _overlays(a)))
        return 0

    if a.cmd == "video":
        cap = cv2.VideoCapture(a.path)
        if not cap.isOpened():
            print(f"error: cannot open {a.path}", file=sys.stderr); return 2
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        Path(a.output).parent.mkdir(parents=True, exist_ok=True)
        wr = cv2.VideoWriter(a.output, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        with open(a.csv, "w", newline="") as fh:
            cw = csv.writer(fh)
            cw.writerow(["frame", "time_s", "track", "label", *an.labels, "valence", "arousal"])
            n = 0
            while True:
                ok, f = cap.read()
                if not ok:
                    break
                rs = an.analyze_frame(f)
                for r in rs:
                    if r.label is None:
                        continue
                    cw.writerow([n, f"{n / fps:.2f}", r.track_id, r.label, *[f"{x:.3f}" for x in r.probs],
                                 "" if r.valence is None else f"{r.valence:.3f}", "" if r.arousal is None else f"{r.arousal:.3f}"])
                wr.write(draw(f, rs, ov)); n += 1
        wr.release()
        print(f"{n} frames -> {a.output}, {a.csv}")
        return 0

    cap = cv2.VideoCapture(a.camera)
    if not cap.isOpened():
        print("error: cannot open camera", file=sys.stderr); return 2
    while True:
        ok, f = cap.read()
        if not ok:
            break
        cv2.imshow("emotion recognition (q to quit)", draw(f, an.analyze_frame(f), ov))
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release(); cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
