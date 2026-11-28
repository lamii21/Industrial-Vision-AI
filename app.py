"""Industrial Vision AI - real-time inference (command line).

Uses the shared predictor (``ivai.inference.Predictor``): same preprocessing as training,
default model chosen by the frozen Phase 3 rule (MobileNetV2 fine-tuned, seed-42 checkpoint).
The output is a PREDICTION, never a conformity decision (a quality operator decides).

Examples (from the project root, virtual environment activated):

    python app.py image path/to/part.jpg                 # one image
    python app.py image part.jpg --gradcam out/          # + Grad-CAM overlay saved as PNG
    python app.py folder path/to/images --csv preds.csv  # every image of a folder
    python app.py watch incoming/                        # production line: process new images as they arrive
    python app.py serve                                  # web application (API on http://localhost:8000)

Options: --model-run <run folder> to use another model, --device cuda|cpu.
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
    p = sub.add_parser("serve", help="start the web API (FastAPI) - the React interface runs separately")
    p.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()

    if args.mode == "serve":
        import uvicorn
        uvicorn.run("backend.app.main:app", host="127.0.0.1", port=args.port)
        return 0

    if not args.path.exists():
        raise SystemExit(f"{args.path} does not exist")
    import torch
    torch.set_num_threads(args.threads)
    predictor = load_predictor(args.model_run, args.device)
    import numpy as np
    for _ in range(3):  # warm-up (the first calls are slower)
        predictor.predict_array(np.zeros((200, 200), dtype=np.uint8))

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
