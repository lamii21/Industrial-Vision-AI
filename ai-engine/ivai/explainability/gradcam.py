"""Grad-CAM (Selvaraju et al., 2017) for the three architectures of the project.

    alpha_k = mean_{i,j} d y_c / d A_k[i, j]          (one weight per feature map)
    CAM     = ReLU( sum_k alpha_k A_k )                (h x w), upsampled to the input size

``y_c`` is the **logit** (pre-softmax score) of the explained class, as in the paper.

Target layers (the last spatial feature map before global average pooling):

==============  ===================  ====================  =========
model           module               map at 200 px         cell size
==============  ===================  ====================  =========
custom_cnn      ``features[-1]``     256 x 12 x 12         ~16.7 px
resnet50        ``layer4``           2048 x 7 x 7          ~28.6 px
mobilenetv2     ``features``         1280 x 7 x 7          ~28.6 px
==============  ===================  ====================  =========

The coarse 7x7 maps of the pretrained models give blurrier heatmaps than the 12x12
map of the custom CNN: this is a resolution property of the layer, not of the model's
"attention". A Grad-CAM map shows which regions **increase the score of a class**;
it is not a segmentation and not a proof of correct reasoning.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

TARGET_LAYERS = {"custom_cnn": "features.-1", "resnet50": "layer4", "mobilenetv2": "features"}


def target_layer(model: nn.Module, arch: str) -> nn.Module:
    if arch not in TARGET_LAYERS:
        raise ValueError(f"No Grad-CAM target layer for {arch!r}")
    module = model
    for part in TARGET_LAYERS[arch].split("."):
        module = module[int(part)] if part.lstrip("-").isdigit() else getattr(module, part)
    return module


class GradCAM:
    """Context manager holding the hooks on the target layer.

    >>> with GradCAM(model, "custom_cnn") as cam:
    ...     maps, logits = cam(x)            # explains the predicted class
    """

    def __init__(self, model: nn.Module, arch: str):
        self.model, self.layer = model, target_layer(model, arch)
        self._acts: torch.Tensor | None = None
        self._grads: torch.Tensor | None = None
        self._handle = None

    def __enter__(self) -> "GradCAM":
        def hook(_module, _inp, out):
            self._acts = out
            if out.requires_grad:  # not the case for a forward pass run under no_grad
                out.register_hook(lambda g: setattr(self, "_grads", g))
        self._handle = self.layer.register_forward_hook(hook)
        return self

    def __exit__(self, *exc) -> None:
        if self._handle is not None:
            self._handle.remove()
        self._acts = self._grads = None

    def __call__(self, x: torch.Tensor, class_idx: int | list[int] | torch.Tensor | None = None):
        """``x``: (N, C, H, W) normalised input. Returns ``(cams, logits)``: cams (N, H, W)
        in [0, 1] (each map divided by its own maximum; an all-zero map stays zero)
        and the logits (N, K) of the forward pass."""
        if self._handle is None:
            raise RuntimeError("use GradCAM as a context manager")
        was_training = self.model.training
        self.model.eval()  # BatchNorm running statistics, no dropout
        try:
            with torch.enable_grad():
                x = x.detach().requires_grad_(True)  # also makes hooks fire for frozen backbones
                logits = self.model(x)
                if class_idx is None:
                    idx = logits.argmax(1)
                else:
                    idx = torch.as_tensor(class_idx, device=logits.device).reshape(-1).expand(len(x))
                self.model.zero_grad(set_to_none=True)
                logits.gather(1, idx[:, None]).sum().backward()
            acts, grads = self._acts.detach(), self._grads.detach()
            weights = grads.mean(dim=(2, 3), keepdim=True)                  # alpha_k
            cam = F.relu((weights * acts).sum(dim=1, keepdim=True))        # N,1,h,w
            cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
            peak = cam.flatten(1).max(1).values.clamp_min(1e-12)[:, None, None]
            cam = torch.where(peak > 1e-12, cam / peak, torch.zeros_like(cam))
            return cam.cpu(), logits.detach().cpu()
        finally:
            self.model.zero_grad(set_to_none=True)
            self.model.train(was_training)


def overlay(gray_uint8: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Grey image (H, W) uint8 + CAM (H, W) in [0, 1] -> RGB uint8 (H, W, 3), 'jet' colormap."""
    from matplotlib import colormaps
    heat = colormaps["jet"](np.clip(cam, 0, 1))[..., :3]
    base = np.repeat(gray_uint8[..., None] / 255.0, 3, axis=2)
    return (255 * ((1 - alpha) * base + alpha * heat)).round().clip(0, 255).astype(np.uint8)


def box_mask(boxes: list[tuple[float, float, float, float]], size: int) -> np.ndarray:
    """YOLO-normalised boxes (cx, cy, w, h) -> boolean mask (size, size)."""
    m = np.zeros((size, size), dtype=bool)
    for cx, cy, w, h in boxes:
        x0, x1 = int(np.floor((cx - w / 2) * size)), int(np.ceil((cx + w / 2) * size))
        y0, y1 = int(np.floor((cy - h / 2) * size)), int(np.ceil((cy + h / 2) * size))
        m[max(y0, 0):min(y1, size), max(x0, 0):min(x1, size)] = True
    return m


def energy_in_mask(cam: np.ndarray, mask: np.ndarray) -> float:
    """Energy-based pointing game (Wang et al., Score-CAM, 2020): share of the CAM mass
    inside the annotated defect boxes. To be compared with ``mask.mean()`` (the value a
    uniform map would get); NaN for an all-zero map."""
    total = float(cam.sum())
    return float(cam[mask].sum() / total) if total > 0 else float("nan")
