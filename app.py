"""Industrial Vision AI - real-time inference (command line).

Uses the shared predictor (``ivai.inference.Predictor``): same preprocessing as training,
default model chosen by the frozen Phase 3 rule (MobileNetV2 fine-tuned, seed-42 checkpoint).
The output is a PREDICTION, never a conformity decision (a quality operator decides).

Examples (from the project root, virtual environment activated):

    python app.py image path/to/part.jpg                 # one image
    python app.py image part.jpg --gradcam out/          # + Grad-CAM overlay saved as PNG
    python app.py folder path/to/images --csv preds.csv  # every image of a folder
    python app.py watch incoming/                        # production line: process new images as they arrive
    python app.py camera                                 # live camera: prediction, Grad-CAM, boxes, FPS, latency
    python app.py camera --source video.mp4 --no-window  # same on a video file, without display
    python app.py serve                                  # web application (API on http://localhost:8000)

Options: --model-run <run folder> to use another model, --device cuda|cpu.
Camera keys: q / Esc quit, g show or hide Grad-CAM, s save a snapshot (crop + prediction).
"""

from __future__ import annotations

import argparse
import csv
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "ai-engine"))  # works without `pip install -e ai-engine`

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def load_predictor(model_run: str | None, device: str):
    from backend.app.config import default_model_run
    from ivai.inference.predictor import Predictor

    run = Path(model_run) if model_run else default_model_run()
    t0 = time.perf_counter()
    predictor = Predictor.from_run(run, device)
    info = predictor.info
    print(f"model {info['experiment']} ({info['architecture']}, {info['run']}) loaded on {device} "
          f"in {time.perf_counter() - t0:.1f}s", file=sys.stderr)
    return predictor


def infer(predictor, path: Path, gradcam_dir: Path | None, probabilities: dict | None = None) -> dict:
    data = path.read_bytes()
    t0 = time.perf_counter()
    pred, gray = predictor.predict(data)
    latency_ms = 1000 * (time.perf_counter() - t0)
    if probabilities is not None:
        probabilities.update(pred.probabilities)
    row = {"file": path.name, "prediction": pred.predicted_class, "confidence": round(pred.confidence, 6),
           "latency_ms": round(latency_ms, 2), "warnings": " | ".join(pred.warnings)}
    if gradcam_dir is not None:
        gradcam_dir.mkdir(parents=True, exist_ok=True)
        out = gradcam_dir / f"{path.stem}_gradcam_{pred.predicted_class}.png"
        out.write_bytes(predictor.gradcam_png(gray, pred.class_index))
        row["gradcam"] = str(out)
    return row


def show(row: dict) -> None:
    warn = f"  [!] {row['warnings']}" if row["warnings"] else ""
    print(f"{row['file']:<32} {row['prediction']:<16} {100 * row['confidence']:7.2f} %  {row['latency_ms']:7.1f} ms{warn}", flush=True)


def summary(rows: list[dict]) -> None:
    if not rows:
        return
    lat = [r["latency_ms"] for r in rows]
    print(f"\n{len(rows)} image(s) | latency median {statistics.median(lat):.1f} ms, max {max(lat):.1f} ms "
          "(prediction only - the conformity status is set by a quality operator)")


def images_in(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)


def write_csv(rows: list[dict], path: Path) -> None:
    keys = sorted({k for r in rows for k in r}, key=["file", "prediction", "confidence", "latency_ms", "warnings", "gradcam"].index)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"-> {path}", file=sys.stderr)


def run_camera(predictor, args) -> int:
    """Live inference on a camera (or a video file). A centred square of the frame (the aiming
    zone) is converted to grey, resized to 200x200 and classified at every frame."""
    import cv2
    import numpy as np

    from ivai.explainability.gradcam import overlay

    src = int(args.source) if str(args.source).isdigit() else args.source
    cap = cv2.VideoCapture(src, cv2.CAP_DSHOW) if isinstance(src, int) and sys.platform == "win32" else cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"cannot open the camera / video source {args.source!r}")
    print("camera images differ from the NEU-CLS conditions the model was validated on: predictions are indicative "
          "only; place the surface inside the square", file=sys.stderr)
    if args.save:
        args.save.mkdir(parents=True, exist_ok=True)
    show_cam, frames, latencies, fps, t_prev, last = args.gradcam, 0, [], 0.0, time.perf_counter(), None
    win = "Industrial Vision AI - camera (q: quit, g: Grad-CAM, s: snapshot)"
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames += 1
            h, w = frame.shape[:2]
            side = int(min(h, w) * args.roi)
            y0, x0 = (h - side) // 2, (w - side) // 2
            crop = cv2.cvtColor(frame[y0:y0 + side, x0:x0 + side], cv2.COLOR_BGR2GRAY)
            gray = cv2.resize(crop, (200, 200), interpolation=cv2.INTER_AREA)
            t0 = time.perf_counter()
            p = predictor.predict_array(gray)
            k = int(p.argmax())
            latency = 1000 * (time.perf_counter() - t0)
            latencies.append(latency)
            if show_cam:
                cam = predictor.gradcam(gray, k)
                heat = cv2.cvtColor(overlay(gray, cam), cv2.COLOR_RGB2BGR)
                frame[y0:y0 + side, x0:x0 + side] = cv2.resize(heat, (side, side), interpolation=cv2.INTER_LINEAR)
                s = side / 200
                for b in predictor.localize(gray, k, cam=cam):
                    cv2.rectangle(frame, (x0 + int(b.x0 * s), y0 + int(b.y0 * s)), (x0 + int(b.x1 * s), y0 + int(b.y1 * s)),
                                  (255, 255, 255), 2)
            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 * (1 / max(now - t_prev, 1e-6)) if frames > 1 else 1 / max(now - t_prev, 1e-6)
            t_prev = now
            label = f"{predictor.classes[k]}  {100 * p[k]:.1f} %"
            cv2.rectangle(frame, (x0, y0), (x0 + side, y0 + side), (0, 200, 255), 2)
            cv2.rectangle(frame, (0, 0), (w, 70), (20, 26, 38), -1)
            cv2.putText(frame, label, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(frame, f"{fps:4.1f} FPS | model {latency:5.1f} ms | Grad-CAM {'on' if show_cam else 'off'}",
                        (12, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 200, 220), 1, cv2.LINE_AA)
            cv2.putText(frame, "Prediction only - the conformity decision belongs to the operator", (12, h - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1, cv2.LINE_AA)
            last = frame
            if args.no_window:
                print(f"frame {frames:5d}  {label:<28} {latency:6.1f} ms  {fps:5.1f} FPS", flush=True)
            else:
                cv2.imshow(win, frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("g"):
                    show_cam = not show_cam
                if key == ord("s") and args.save:
                    stamp = time.strftime("%Y%m%d_%H%M%S")
                    cv2.imwrite(str(args.save / f"camera_{stamp}_{frames}.png"), gray)
                    with (args.save / "snapshots.csv").open("a", encoding="utf-8") as f:
                        f.write(f"camera_{stamp}_{frames}.png,{predictor.classes[k]},{p[k]:.6f}\n")
                    print(f"snapshot saved ({predictor.classes[k]}, {100 * p[k]:.1f} %)", file=sys.stderr)
            if args.max_frames and frames >= args.max_frames:
                break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        if not args.no_window:
            cv2.destroyAllWindows()
    if args.save_frame and last is not None:
        cv2.imwrite(str(args.save_frame), last)
        print(f"last annotated frame -> {args.save_frame}", file=sys.stderr)
    if latencies:
        print(f"\n{frames} frame(s) | model latency median {statistics.median(latencies):.1f} ms | last FPS {fps:.1f}")
    return 0


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-run", help="run folder (run.json + checkpoint); default: Phase 3 default model")
    ap.add_argument("--device", default="cpu", help="cpu (default) or cuda")
    ap.add_argument("--threads", type=int, default=4, help="CPU threads (4 = setting of the E4 benchmark)")
    sub = ap.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("image", help="predict one image")
    p.add_argument("path", type=Path)
    p.add_argument("--gradcam", type=Path, metavar="DIR", help="save the Grad-CAM overlay in DIR")
    p = sub.add_parser("folder", help="predict every image of a folder")
    p.add_argument("path", type=Path)
    p.add_argument("--gradcam", type=Path, metavar="DIR")
    p.add_argument("--csv", type=Path, help="write the predictions to a CSV file")
    p = sub.add_parser("watch", help="process new images as they arrive in a folder (Ctrl+C to stop)")
    p.add_argument("path", type=Path)
    p.add_argument("--gradcam", type=Path, metavar="DIR")
    p.add_argument("--interval", type=float, default=0.5, help="polling interval in seconds")
    p = sub.add_parser("camera", help="live inference on a camera or a video file")
    p.add_argument("--source", default="0", help="camera index (0 = default camera) or path to a video file")
    p.add_argument("--roi", type=float, default=0.6, help="side of the central aiming square, as a fraction of the frame")
    p.add_argument("--gradcam", action=argparse.BooleanOptionalAction, default=True, help="Grad-CAM overlay and boxes")
    p.add_argument("--save", type=Path, default=Path("camera_snapshots"), help="folder for the snapshots (key s)")
    p.add_argument("--no-window", action="store_true", help="print the predictions instead of displaying the video")
    p.add_argument("--max-frames", type=int, default=0, help="stop after N frames (0 = until q / Ctrl+C)")
    p.add_argument("--save-frame", type=Path, help="write the last annotated frame to this image file at exit")
    p = sub.add_parser("serve", help="start the web API (FastAPI) - the React interface runs separately")
    p.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()

    if args.mode == "serve":
        import uvicorn
        uvicorn.run("backend.app.main:app", host="127.0.0.1", port=args.port)
        return 0

    if args.mode != "camera" and not args.path.exists():
        raise SystemExit(f"{args.path} does not exist")
    import torch
    torch.set_num_threads(args.threads)
    predictor = load_predictor(args.model_run, args.device)
    import numpy as np
    for _ in range(3):  # warm-up (the first calls are slower)
        predictor.predict_array(np.zeros((200, 200), dtype=np.uint8))

    if args.mode == "camera":
        return run_camera(predictor, args)

    if args.mode == "image":
        probs: dict = {}
        row = infer(predictor, args.path, args.gradcam, probs)
        show(row)
        for c, v in sorted(probs.items(), key=lambda kv: -kv[1]):
            print(f"    {c:<16} {100 * v:7.2f} %")
        if "gradcam" in row:
            print(f"Grad-CAM -> {row['gradcam']}")
        return 0

    if args.mode == "folder":
        rows = [infer(predictor, f, args.gradcam) for f in images_in(args.path)]
        for r in rows:
            show(r)
        summary(rows)
        if args.csv:
            write_csv(rows, args.csv)
        return 0

    # watch: a camera or acquisition system drops images in the folder
    seen = set(images_in(args.path))
    print(f"watching {args.path} ({len(seen)} existing image(s) ignored) - Ctrl+C to stop", file=sys.stderr)
    rows = []
    try:
        while True:
            for f in images_in(args.path):
                if f in seen:
                    continue
                size = -1
                while size != f.stat().st_size:   # wait until the file is completely written
                    size = f.stat().st_size
                    time.sleep(0.05)
                seen.add(f)
                try:
                    row = infer(predictor, f, args.gradcam)
                except ValueError as e:
                    print(f"{f.name}: skipped ({e})", file=sys.stderr)
                    continue
                rows.append(row)
                show(row)
            time.sleep(args.interval)
    except KeyboardInterrupt:
        summary(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
