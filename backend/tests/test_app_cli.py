"""app.py (real-time CLI): camera mode on a generated video, image mode with localisation boxes.
Uses validation images only; skipped if the default model's checkpoint is not present."""

import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
CKPT = ROOT / "artifacts" / "models" / "mobilenetv2_ft" / "seed_42" / "best.pt"
VAL = ROOT / "ai-engine" / "datasets" / "processed" / "neu-cls" / "val"
pytestmark = pytest.mark.skipif(not (CKPT.exists() and VAL.exists()), reason="default checkpoint or data absent")


def run(*args):
    return subprocess.run([sys.executable, str(ROOT / "app.py"), *args], capture_output=True, text=True,
                          encoding="utf-8", cwd=ROOT, timeout=300)


def test_camera_mode_on_video(tmp_path):
    video = tmp_path / "line.avi"
    frames = [cv2.imread(str(p)) for p in sorted((VAL / "scratches").glob("*.jpg"))[:2] + sorted((VAL / "patches").glob("*.jpg"))[:2]]
    vw = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (400, 400))
    for f in frames:
        for _ in range(2):
            vw.write(cv2.resize(f, (400, 400)))
    vw.release()
    r = run("camera", "--source", str(video), "--no-window", "--roi", "0.99")
    assert r.returncode == 0, r.stderr
    preds = [line.split()[2] for line in r.stdout.splitlines() if line.startswith("frame")]
    assert preds == ["scratches"] * 4 + ["patches"] * 4
    assert "model latency median" in r.stdout


def test_camera_mode_bad_source():
    r = run("camera", "--source", "does_not_exist.avi", "--no-window")
    assert r.returncode != 0 and "cannot open" in r.stderr


def test_image_mode_with_gradcam(tmp_path):
    img = next((VAL / "patches").glob("*.jpg"))
    r = run("image", str(img), "--gradcam", str(tmp_path))
    assert r.returncode == 0, r.stderr
    assert "patches" in r.stdout.splitlines()[0]
    assert list(tmp_path.glob("*_gradcam_patches.png"))
    assert np.asarray(cv2.imread(str(next(tmp_path.glob("*.png"))))).shape == (200, 200, 3)
