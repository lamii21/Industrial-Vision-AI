"""Phase 6: Grad-CAM on the VALIDATION images (never the test split).

For each model (E1 experiments, seed-42 checkpoint by default):
* quantitative check against the NEU-DET boxes of Phase 1 (``neu_cls_boxes.csv``):
  energy-based pointing game = share of the CAM mass inside the defect boxes, for the
  true class, compared with the share of the image covered by the boxes (what a uniform
  map would get). Descriptive only.
* figures: 2 examples per class for every model, and every misclassified validation image.

Usage (from ai-engine/):  python scripts/explain_models.py [--device cuda] [--force]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from ivai.config import REPORTS_DIR, SPLITS_DIR, load_data_config
from ivai.data.dataset import NEU_PROCESSED_DIR, read_split
from ivai.data.index import load_gray
from ivai.explainability.gradcam import box_mask, energy_in_mask, overlay
from ivai.inference.predictor import Predictor

E1 = ["custom_cnn", "resnet50_ft", "mobilenetv2_ft"]


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiments", nargs="+", default=E1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", type=Path, default=REPORTS_DIR / "explainability" / "phase6")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if (args.out / "gradcam.json").exists() and not args.force:
        raise SystemExit(f"{args.out} already contains results (use --force)")
    args.out.mkdir(parents=True, exist_ok=True)

    classes = load_data_config().classes
    val = read_split("val").reset_index(drop=True)              # the test split is never read
    boxes = pd.read_csv(SPLITS_DIR / "neu_cls_boxes.csv")
    by_file = {f: list(g[["cx", "cy", "w", "h"]].itertuples(index=False, name=None)) for f, g in boxes.groupby("filename")}
    grays = {f: load_gray(NEU_PROCESSED_DIR / "val" / l / f) for f, l in zip(val["filename"], val["label"])}

    results, cams, preds = {}, {}, {}
    for exp in args.experiments:
        run_dir = REPORTS_DIR / "experiments" / exp / f"seed_{args.seed}"
        pred = Predictor.from_run(run_dir, args.device)
        rows = []
        for f, lbl, y in zip(val["filename"], val["label"], val["label_idx"]):
            g = grays[f]
            p = pred.predict_array(g)
            cam = pred.gradcam(g, int(y))                       # explains the TRUE class
            cams[(exp, f)] = cam
            preds[(exp, f)] = int(p.argmax())
            if f in by_file:
                m = box_mask(by_file[f], g.shape[0])
                rows.append({"filename": f, "label": lbl, "correct": int(p.argmax()) == int(y),
                             "energy_in_boxes": energy_in_mask(cam, m), "box_area": float(m.mean())})
        df = pd.DataFrame(rows)
        df.to_csv(args.out / f"{exp}_energy.csv", index=False)
        per_class = df.groupby("label")[["energy_in_boxes", "box_area"]].mean()
        results[exp] = {
            "run": str(run_dir.relative_to(REPORTS_DIR.parent)), "n_images_with_boxes": len(df),
            "n_without_boxes": int(len(val) - len(df)),
            "mean_energy_in_boxes": float(df["energy_in_boxes"].mean()),
            "mean_box_area": float(df["box_area"].mean()),
            "share_above_area": float((df["energy_in_boxes"] > df["box_area"]).mean()),
            "per_class": {c: {k: float(v) for k, v in per_class.loc[c].items()} for c in per_class.index},
            "n_errors": int(sum(preds[(exp, f)] != y for f, y in zip(val["filename"], val["label_idx"]))),
        }
        print(f"{exp}: energy in boxes {results[exp]['mean_energy_in_boxes']:.3f} vs box area "
              f"{results[exp]['mean_box_area']:.3f}; above area for {results[exp]['share_above_area']:.1%} of images")

    (args.out / "gradcam.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    # ---- figure 1: 2 examples per class (first files by name), every model
    ex = [f for c in classes for f in sorted(val.loc[val["label"] == c, "filename"])[:2]]
    fig, axes = plt.subplots(len(ex), 1 + len(args.experiments), figsize=(2.2 * (1 + len(args.experiments)), 2.2 * len(ex)))
    for i, f in enumerate(ex):
        lbl = val.loc[val["filename"] == f, "label"].item()
        axes[i, 0].imshow(grays[f], cmap="gray", vmin=0, vmax=255)
        _draw_boxes(axes[i, 0], by_file.get(f, []), grays[f].shape[0])
        axes[i, 0].set_title(f"{f}\n({lbl})", fontsize=7)
        for j, exp in enumerate(args.experiments, 1):
            axes[i, j].imshow(overlay(grays[f], cams[(exp, f)]))
            _draw_boxes(axes[i, j], by_file.get(f, []), grays[f].shape[0])
            axes[i, j].set_title(f"{exp}\npred: {classes[preds[(exp, f)]]}", fontsize=7)
    for a in axes.ravel():
        a.axis("off")
    fig.suptitle("Grad-CAM (true class), validation, seed 42; white = NEU-DET boxes", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(args.out / "gradcam_examples.png", dpi=110, facecolor="white")
    plt.close(fig)

    # ---- figure 2: every misclassified validation image (any model)
    errs = sorted({f for (exp, f), k in preds.items()
                   if k != int(val.loc[val["filename"] == f, "label_idx"].item())})
    if errs:
        fig, axes = plt.subplots(len(errs), 1 + len(args.experiments), squeeze=False,
                                 figsize=(2.2 * (1 + len(args.experiments)), 2.4 * len(errs)))
        for i, f in enumerate(errs):
            lbl = val.loc[val["filename"] == f, "label"].item()
            axes[i, 0].imshow(grays[f], cmap="gray", vmin=0, vmax=255)
            axes[i, 0].set_title(f"{f}\n(true: {lbl})", fontsize=7)
            for j, exp in enumerate(args.experiments, 1):
                axes[i, j].imshow(overlay(grays[f], cams[(exp, f)]))
                _draw_boxes(axes[i, j], by_file.get(f, []), grays[f].shape[0])
                axes[i, j].set_title(f"{exp}\npred: {classes[preds[(exp, f)]]}", fontsize=7)
        for a in axes.ravel():
            a.axis("off")
        fig.suptitle("Validation errors: Grad-CAM of the true class", fontsize=9)
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        fig.savefig(args.out / "gradcam_errors.png", dpi=110, facecolor="white")
        plt.close(fig)

    md = ["# Phase 6 - Grad-CAM on the validation set (descriptive)", "",
          "Energy-based pointing game: share of the Grad-CAM mass (true class) inside the NEU-DET boxes; "
          "a uniform map would score the box area.", "",
          "| Model | Images | Energy in boxes | Box area | Images above area | Val errors |", "|---|---|---|---|---|---|"]
    for exp, r in results.items():
        md.append(f"| {exp} | {r['n_images_with_boxes']} | {r['mean_energy_in_boxes']:.3f} | {r['mean_box_area']:.3f} | "
                  f"{r['share_above_area']:.1%} | {r['n_errors']} |")
    md += ["", "| Class | " + " | ".join(results) + " | Box area |", "|---|" + "---|" * (len(results) + 1)]
    for c in classes:
        cells = [f"{results[e]['per_class'][c]['energy_in_boxes']:.3f}" if c in results[e]["per_class"] else "-" for e in results]
        area = next((results[e]["per_class"][c]["box_area"] for e in results if c in results[e]["per_class"]), float("nan"))
        md.append(f"| {c} | " + " | ".join(cells) + f" | {area:.3f} |")
    (args.out / "gradcam.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    return 0


def _draw_boxes(ax, boxes, size):
    from matplotlib.patches import Rectangle
    for cx, cy, w, h in boxes:
        ax.add_patch(Rectangle(((cx - w / 2) * size, (cy - h / 2) * size), w * size, h * size,
                               fill=False, edgecolor="white", linewidth=0.8))


if __name__ == "__main__":
    raise SystemExit(main())
