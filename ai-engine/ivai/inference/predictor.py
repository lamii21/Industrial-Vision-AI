"""Shared predictor: the single inference path used by the scripts and by the backend.

* The model is rebuilt from a run folder (``run.json`` + checkpoint); ImageNet weights are
  never needed and nothing is downloaded.
* Preprocessing is **exactly** the evaluation transform of training (same normalisation,
  same channel convention), applied to a 200 x 200 grayscale image. Images of another size
  are resized (bilinear) and the response says so: NEU-CLS images are all 200 x 200, so a
  resized image is outside the conditions in which the model was validated.
* The output is a **prediction** (class + probabilities). It is never a conformity
  decision: that status is set or validated by a quality operator (README).
"""

from __future__ import annotations

import io
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, UnidentifiedImageError

from ivai.config import ENGINE_DIR, load_data_config
from ivai.data.dataset import build_transforms, resolve_normalization
from ivai.evaluation.comparison import model_from_run
from ivai.explainability.gradcam import GradCAM, overlay
from ivai.explainability.localization import Box, cam_to_boxes

INPUT_SIZE = 200
MAX_IMAGE_BYTES = 10 * 2**20
MAX_IMAGE_SIDE = 4096


class InvalidImageError(ValueError):
    """The uploaded content is not a decodable image within the accepted limits."""


@dataclass
class Prediction:
    predicted_class: str
    class_index: int
    confidence: float
    probabilities: dict[str, float]
    original_size: tuple[int, int]          # (width, height)
    resized: bool
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"predicted_class": self.predicted_class, "class_index": self.class_index,
                "confidence": self.confidence, "probabilities": self.probabilities,
                "original_size": list(self.original_size), "resized": self.resized, "warnings": self.warnings}


def decode_gray(data: bytes) -> tuple[np.ndarray, tuple[int, int], bool]:
    """Bytes -> (200x200 uint8 grey array, original (w, h), resized?)."""
    if not data:
        raise InvalidImageError("empty file")
    if len(data) > MAX_IMAGE_BYTES:
        raise InvalidImageError(f"file larger than {MAX_IMAGE_BYTES // 2**20} MB")
    try:
        with Image.open(io.BytesIO(data)) as im:
            if max(im.size) > MAX_IMAGE_SIDE:
                raise InvalidImageError(f"image larger than {MAX_IMAGE_SIDE} px")
            im.load()
            size = im.size
            gray = im.convert("L")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as e:
        raise InvalidImageError(f"not a readable image ({type(e).__name__})") from e
    resized = gray.size != (INPUT_SIZE, INPUT_SIZE)
    if resized:
        gray = gray.resize((INPUT_SIZE, INPUT_SIZE), Image.Resampling.BILINEAR)
    return np.asarray(gray, dtype=np.uint8).copy(), size, resized


class Predictor:
    def __init__(self, model: torch.nn.Module, arch: str, input_cfg: dict, classes: list[str],
                 info: dict | None = None, device: str | torch.device = "cpu"):
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.arch, self.classes, self.info = arch, list(classes), info or {}
        mean, std = resolve_normalization(input_cfg["normalization"])
        self.transform = build_transforms(train=False, mean=mean, std=std, channels=input_cfg["channels"])

    @classmethod
    def from_run(cls, run_dir: str | Path, device: str | torch.device = "cpu") -> "Predictor":
        run_dir = Path(run_dir)
        if not run_dir.is_absolute():
            run_dir = ENGINE_DIR / run_dir
        run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
        model, inp = model_from_run(run, device)
        m = run["best_validation_metrics"]
        info = {"experiment": run.get("experiment"), "run": run.get("run", run_dir.name), "seed": run.get("seed"),
                "architecture": run["architecture"]["config"]["name"],
                "parameters": run["architecture"]["parameters"]["total"],
                "checkpoint": run["checkpoint"], "best_epoch": run["training"]["best_epoch"],
                "validation_accuracy": m["accuracy"], "validation_f1_macro": m["f1_macro"],
                "input": inp}
        return cls(model, info["architecture"], inp, load_data_config().classes, info, device)

    def _tensor(self, gray: np.ndarray) -> torch.Tensor:
        return self.transform(torch.from_numpy(np.ascontiguousarray(gray).copy())[None])[None].to(self.device)

    @torch.no_grad()
    def predict_array(self, gray: np.ndarray) -> np.ndarray:
        """(200, 200) uint8 -> probabilities (K,), float64."""
        return torch.softmax(self.model(self._tensor(gray)).float(), 1)[0].double().cpu().numpy()

    def predict(self, data: bytes) -> tuple[Prediction, np.ndarray]:
        gray, size, resized = decode_gray(data)
        p = self.predict_array(gray)
        k = int(p.argmax())
        warnings = []
        if resized:
            warnings.append(f"image resized from {size[0]}x{size[1]} to {INPUT_SIZE}x{INPUT_SIZE}: outside the "
                            "validated conditions (NEU-CLS images are 200x200)")
        pred = Prediction(self.classes[k], k, float(p[k]), {c: float(v) for c, v in zip(self.classes, p)},
                          size, resized, warnings)
        return pred, gray

    def gradcam(self, gray: np.ndarray, class_index: int | None = None) -> np.ndarray:
        with GradCAM(self.model, self.arch) as cam:
            maps, _ = cam(self._tensor(gray), class_index)
        return maps[0].numpy()

    def localize(self, gray: np.ndarray, class_index: int | None = None, cam: np.ndarray | None = None) -> list[Box]:
        """Boxes of the regions that drive the class score (weakly supervised, from Grad-CAM)."""
        return cam_to_boxes(self.gradcam(gray, class_index) if cam is None else cam)

    def gradcam_png(self, gray: np.ndarray, class_index: int | None = None, boxes: bool = False) -> bytes:
        cam = self.gradcam(gray, class_index)
        img = Image.fromarray(overlay(gray, cam))
        if boxes:
            draw = ImageDraw.Draw(img)
            for b in cam_to_boxes(cam):
                draw.rectangle((b.x0, b.y0, b.x1 - 1, b.y1 - 1), outline=(255, 255, 255), width=2)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()
