"""Weakly-supervised localisation: bounding boxes derived from a Grad-CAM map.

The classifier is trained with image labels only (no boxes). Following the CAM localisation
procedure (Zhou et al., 2016), the map is thresholded at a fraction of its maximum, the
connected regions are extracted, and each region gives a box. The threshold is fixed a priori
(0.5 of the maximum); the quality of the boxes is measured on the VALIDATION set against the
NEU-DET boxes (scripts/evaluate_localization.py), never on the test set.

Boxes are returned in pixel coordinates of the 200x200 model input: (x0, y0, x1, y1), x1/y1
exclusive, with ``score`` = mean CAM value inside the region.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

DEFAULT_THRESHOLD = 0.5   # fraction of the map maximum (fixed a priori)
MIN_AREA_FRACTION = 0.01  # regions smaller than 1 % of the image are ignored
MAX_BOXES = 3


@dataclass(frozen=True)
class Box:
    x0: int
    y0: int
    x1: int
    y1: int
    score: float

    def to_dict(self) -> dict:
        return {"x0": self.x0, "y0": self.y0, "x1": self.x1, "y1": self.y1, "score": round(self.score, 4)}

    @property
    def area(self) -> int:
        return max(0, self.x1 - self.x0) * max(0, self.y1 - self.y0)


def cam_to_boxes(cam: np.ndarray, threshold: float = DEFAULT_THRESHOLD, min_area_fraction: float = MIN_AREA_FRACTION,
                 max_boxes: int = MAX_BOXES) -> list[Box]:
    """Grad-CAM map (H, W) in [0, 1] -> up to ``max_boxes`` boxes, strongest region first."""
    cam = np.asarray(cam, dtype=float)
    peak = float(cam.max()) if cam.size else 0.0
    if peak <= 0:
        return []
    mask = cam >= threshold * peak
    labels, n = ndimage.label(mask)
    boxes = []
    for i, sl in enumerate(ndimage.find_objects(labels), start=1):
        region = labels[sl] == i
        if region.sum() < min_area_fraction * cam.size:
            continue
        ys, xs = sl
        boxes.append(Box(xs.start, ys.start, xs.stop, ys.stop, float(cam[sl][region].mean())))
    boxes.sort(key=lambda b: b.score * b.area, reverse=True)  # strongest total activation first
    return boxes[:max_boxes]


def iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    """Intersection over union of two boxes (x0, y0, x1, y1)."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def yolo_to_pixels(cx: float, cy: float, w: float, h: float, size: int) -> tuple[float, float, float, float]:
    """YOLO-normalised box (centre x, centre y, width, height) -> pixel box (x0, y0, x1, y1)."""
    return ((cx - w / 2) * size, (cy - h / 2) * size, (cx + w / 2) * size, (cy + h / 2) * size)
