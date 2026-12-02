"""Weakly-supervised localisation from Grad-CAM maps (ivai.explainability.localization)."""

import numpy as np
import pytest

from ivai.explainability.localization import cam_to_boxes, iou, yolo_to_pixels


def blob(cam, y0, y1, x0, x1, v=1.0):
    cam[y0:y1, x0:x1] = v
    return cam


def test_single_region_gives_its_bounding_box():
    cam = blob(np.zeros((200, 200)), 50, 90, 20, 140)
    (b,) = cam_to_boxes(cam)
    assert (b.x0, b.y0, b.x1, b.y1) == (20, 50, 140, 90)
    assert b.score == pytest.approx(1.0)


def test_threshold_small_regions_and_order():
    cam = np.zeros((200, 200))
    blob(cam, 0, 20, 0, 20, 0.4)          # below 0.5 x max: ignored
    blob(cam, 100, 104, 100, 104, 1.0)    # 16 px < 1 % of the image: ignored
    blob(cam, 150, 190, 10, 60, 0.6)      # weaker but large
    blob(cam, 20, 60, 120, 190, 0.9)      # strongest total activation
    boxes = cam_to_boxes(cam)
    assert [(b.x0, b.y0) for b in boxes] == [(120, 20), (10, 150)]
    assert cam_to_boxes(np.zeros((200, 200))) == []


def test_max_boxes():
    cam = np.zeros((200, 200))
    for k in range(5):
        blob(cam, 10 + 38 * k, 40 + 38 * k, 10, 60)
    assert len(cam_to_boxes(cam)) == 3
    assert len(cam_to_boxes(cam, max_boxes=5)) == 5


def test_iou_and_yolo_conversion():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(50 / 150)
    assert yolo_to_pixels(0.5, 0.5, 0.5, 0.25, 200) == (50, 75, 150, 125)
