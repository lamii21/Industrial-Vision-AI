"""Localisation of the defects by Grad-CAM boxes, measured on the VALIDATION set (never the test).

For each validation image, the Grad-CAM map of the TRUE class gives boxes (ivai.explainability.
localization); the strongest box is compared with the NEU-DET boxes of the image:
* best IoU between the predicted box and any annotated box;
* CorLoc: share of images whose predicted box reaches IoU >= 0.5 with an annotated box
  (the usual criterion for weakly-supervised localisation);
* the same scores for a naive baseline box covering the whole image, because many defects
  (textures) cover most of the image.
The 0.5 threshold of the map is the one used by the application; 0.3 and 0.7 are reported
for information only.

Usage (from ai-engine/):  python scripts/evaluate_localization.py [--device cuda] [--force]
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
from matplotlib.patches import Rectangle

from ivai.config import REPORTS_DIR, SPLITS_DIR, load_data_config
from ivai.data.dataset import NEU_PROCESSED_DIR, read_split
from ivai.data.index import load_gray
from ivai.explainability.gradcam import overlay
from ivai.explainability.localization import DEFAULT_THRESHOLD, cam_to_boxes, iou, yolo_to_pixels
from ivai.inference.predictor import Predictor

E1 = ["custom_cnn", "resnet50_ft", "mobilenetv2_ft"]
THRESHOLDS = (0.3, DEFAULT_THRESHOLD, 0.7)
SIZE = 200


def best_iou(box, gts) -> float:
    return max((iou(box, g) for g in gts), default=0.0)


def union_mask(boxes, size=SIZE) -> np.ndarray:
    m = np.zeros((size, size), dtype=bool)
    for x0, y0, x1, y1 in boxes:
        m[max(int(np.floor(y0)), 0):min(int(np.ceil(y1)), size), max(int(np.floor(x0)), 0):min(int(np.ceil(x1)), size)] = True
    return m


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    union = (a | b).sum()
    return float((a & b).sum() / union) if union else 0.0


def pointing_hit(cam: np.ndarray, gt_mask: np.ndarray) -> bool:
    """Pointing game (Zhang et al., 2016): is the maximum of the map inside an annotated box?"""
    y, x = np.unravel_index(int(np.argmax(cam)), cam.shape)
    return bool(gt_mask[y, x])


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiments", nargs="+", default=E1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", type=Path, default=REPORTS_DIR / "explainability" / "localization")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if (args.out / "localization.json").exists() and not args.force:
        raise SystemExit(f"{args.out} already contains results (use --force)")
    args.out.mkdir(parents=True, exist_ok=True)

    classes = list(load_data_config().classes)
    val = read_split("val").reset_index(drop=True)                    # the test split is never read
    boxes = pd.read_csv(SPLITS_DIR / "neu_cls_boxes.csv")
    gts = {f: [yolo_to_pixels(*r, SIZE) for r in g[["cx", "cy", "w", "h"]].itertuples(index=False, name=None)]
           for f, g in boxes.groupby("filename")}
    whole = (0, 0, SIZE, SIZE)

    results, examples = {}, {}
    for exp in args.experiments:
        pred = Predictor.from_run(REPORTS_DIR / "experiments" / exp / f"seed_{args.seed}", args.device)
        rows = []
        for f, lbl, y in zip(val["filename"], val["label"], val["label_idx"]):
            if f not in gts:
                continue
            gray = load_gray(NEU_PROCESSED_DIR / "val" / lbl / f)
            cam = pred.gradcam(gray, int(y))
            gt_mask = union_mask(gts[f])
            row = {"filename": f, "label": lbl, "baseline_iou": best_iou(whole, gts[f]),
                   "pointing_hit": pointing_hit(cam, gt_mask), "gt_area": float(gt_mask.mean()),
                   "union_iou": mask_iou(union_mask([(b.x0, b.y0, b.x1, b.y1) for b in cam_to_boxes(cam)]), gt_mask),
                   "baseline_union_iou": mask_iou(np.ones_like(gt_mask), gt_mask)}
            for t in THRESHOLDS:
                bs = cam_to_boxes(cam, threshold=t)
                row[f"iou@{t}"] = best_iou((bs[0].x0, bs[0].y0, bs[0].x1, bs[0].y1), gts[f]) if bs else 0.0
                row[f"nboxes@{t}"] = len(bs)
            rows.append(row)
            examples[(exp, f)] = (gray, cam)
        df = pd.DataFrame(rows)
        df.to_csv(args.out / f"{exp}_localization.csv", index=False)
        main_col = f"iou@{DEFAULT_THRESHOLD}"
        results[exp] = {
            "n_images": len(df), "map_threshold": DEFAULT_THRESHOLD,
            "mean_iou": float(df[main_col].mean()), "corloc_iou50": float((df[main_col] >= 0.5).mean()),
            "pointing_game": float(df["pointing_hit"].mean()), "pointing_game_chance": float(df["gt_area"].mean()),
            "union_iou": float(df["union_iou"].mean()),
            "baseline_whole_image": {"mean_iou": float(df["baseline_iou"].mean()),
                                     "corloc_iou50": float((df["baseline_iou"] >= 0.5).mean()),
                                     "union_iou": float(df["baseline_union_iou"].mean())},
            "other_thresholds": {str(t): {"mean_iou": float(df[f"iou@{t}"].mean()),
                                          "corloc_iou50": float((df[f"iou@{t}"] >= 0.5).mean())} for t in THRESHOLDS},
            "per_class": {c: {"mean_iou": float(g[main_col].mean()), "corloc_iou50": float((g[main_col] >= 0.5).mean()),
                              "baseline_corloc_iou50": float((g["baseline_iou"] >= 0.5).mean())}
                          for c, g in df.groupby("label")},
        }
        r = results[exp]
        print(f"{exp}: pointing game {r['pointing_game']:.1%} (chance {r['pointing_game_chance']:.1%}) | union IoU "
              f"{r['union_iou']:.3f} (whole image {r['baseline_whole_image']['union_iou']:.3f}) | CorLoc {r['corloc_iou50']:.1%} "
              f"(whole image {r['baseline_whole_image']['corloc_iou50']:.1%})")
    (args.out / "localization.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    # figure: 2 examples per class, default model only (green: NEU-DET, white: Grad-CAM box)
    exp = args.experiments[-1]
    ex = [f for c in classes for f in [x for x in sorted(val.loc[val["label"] == c, "filename"]) if x in gts][:2]]
    fig, axes = plt.subplots(2, 6, figsize=(15, 5.6))
    for a, f in zip(axes.T.ravel(), ex):
        gray, cam = examples[(exp, f)]
        a.imshow(overlay(gray, cam))
        for g in gts[f]:
            a.add_patch(Rectangle((g[0], g[1]), g[2] - g[0], g[3] - g[1], fill=False, edgecolor="#00e676", linewidth=1.4))
        for b in cam_to_boxes(cam):
            a.add_patch(Rectangle((b.x0, b.y0), b.x1 - b.x0, b.y1 - b.y0, fill=False, edgecolor="white", linewidth=1.8, linestyle="--"))
        a.set_title(f, fontsize=8)
        a.axis("off")
    fig.suptitle(f"{exp}: Grad-CAM boxes (white, dashed) vs NEU-DET boxes (green), validation", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(args.out / "localization_examples.png", dpi=110, facecolor="white")
    plt.close(fig)

    md = ["# Localisation by Grad-CAM boxes (validation, descriptive)", "",
          f"Map threshold {DEFAULT_THRESHOLD} of the maximum. Pointing game: maximum of the map inside an annotated box "
          "(chance = mean share of the image covered by the boxes). Union IoU: union of the Grad-CAM boxes vs union of the "
          "annotated boxes. CorLoc: strongest box with IoU >= 0.5 against one annotated box.", "",
          "| Model | Pointing game | (chance) | Union IoU | (whole image) | CorLoc | (whole image) | CorLoc @0.3 | CorLoc @0.7 |",
          "|---|---|---|---|---|---|---|---|---|"]
    for e, r in results.items():
        o = r["other_thresholds"]
        b = r["baseline_whole_image"]
        md.append(f"| {e} | {r['pointing_game']:.1%} | {r['pointing_game_chance']:.1%} | {r['union_iou']:.3f} | {b['union_iou']:.3f} | "
                  f"{r['corloc_iou50']:.1%} | {b['corloc_iou50']:.1%} | {o['0.3']['corloc_iou50']:.1%} | {o['0.7']['corloc_iou50']:.1%} |")
    md += ["", "| Class | " + " | ".join(results) + " | baseline |", "|---|" + "---|" * (len(results) + 1)]
    for c in classes:
        md.append(f"| {c} | " + " | ".join(f"{results[e]['per_class'][c]['corloc_iou50']:.1%}" for e in results)
                  + f" | {results[args.experiments[0]]['per_class'][c]['baseline_corloc_iou50']:.1%} |")
    (args.out / "localization.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
