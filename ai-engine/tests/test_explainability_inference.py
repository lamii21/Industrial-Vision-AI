"""Phase 6 (Grad-CAM) and shared predictor. Runs on CPU; uses no test-split image."""

import io

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F
from PIL import Image

from ivai.config import ENGINE_DIR, REPORTS_DIR, load_data_config
from ivai.data.dataset import NEU_PROCESSED_DIR
from ivai.data.index import load_gray
from ivai.explainability.gradcam import GradCAM, box_mask, energy_in_mask, overlay, target_layer
from ivai.inference.predictor import InvalidImageError, Predictor, decode_gray
from ivai.models.custom_cnn import CustomCNN
from ivai.models.pretrained import build_torchvision_model

CLASSES = load_data_config().classes
SHAPES = {"custom_cnn": (256, 12, 12), "resnet50": (2048, 7, 7), "mobilenetv2": (1280, 7, 7)}


def scratch(arch):
    torch.manual_seed(0)
    if arch == "custom_cnn":
        return CustomCNN().eval(), 1
    return build_torchvision_model(arch, pretrained=False).eval(), 3


@pytest.mark.parametrize("arch", list(SHAPES))
def test_target_layer_and_cam_shape(arch):
    model, ch = scratch(arch)
    acts = {}
    h = target_layer(model, arch).register_forward_hook(lambda m, i, o: acts.update(a=o.shape))
    x = torch.randn(2, ch, 200, 200)
    model(x)
    h.remove()
    assert tuple(acts["a"][1:]) == SHAPES[arch]
    with GradCAM(model, arch) as cam:
        maps, logits = cam(x)
    assert maps.shape == (2, 200, 200) and logits.shape == (2, 6)
    assert float(maps.min()) >= 0 and float(maps.max()) <= 1 + 1e-6
    # hooks removed, gradients cleared, mode restored
    assert not target_layer(model, arch)._forward_hooks
    assert all(p.grad is None for p in model.parameters())
    assert not model.training


def test_gradcam_equals_cam_for_gap_linear_head():
    """With GAP + linear head, Grad-CAM reduces exactly to CAM (Zhou et al., 2016):
    alpha_k = w_ck / (h*w), so the map is ReLU(sum_k w_ck A_k) up to a positive factor."""
    model, _ = scratch("custom_cnn")
    with torch.no_grad():
        model.classifier.weight.abs_()  # random head weights can give an all-zero map
    x = torch.randn(3, 1, 200, 200)
    c = 2
    with GradCAM(model, "custom_cnn") as cam:
        maps, _ = cam(x, class_idx=c)
    with torch.no_grad():
        a = model.forward_features(x)
        ref = F.relu(torch.einsum("k,nkhw->nhw", model.classifier.weight[c], a))[:, None]
        ref = F.interpolate(ref, size=(200, 200), mode="bilinear", align_corners=False)[:, 0]
        ref = ref / ref.flatten(1).max(1).values[:, None, None]
    assert torch.allclose(maps, ref, atol=1e-5)


def test_explicit_class_and_frozen_backbone():
    model = build_torchvision_model("mobilenetv2", pretrained=False).eval()
    for p in model.parameters():
        p.requires_grad = False  # as in a linear probe: the hook must still receive gradients
    x = torch.randn(1, 3, 200, 200)
    with GradCAM(model, "mobilenetv2") as cam:
        m0, logits = cam(x, class_idx=0)
        m5, _ = cam(x, class_idx=5)
    assert m0.shape == m5.shape == (1, 200, 200)
    assert not torch.equal(m0, m5)


def test_overlay_and_boxes():
    img = np.full((200, 200), 128, np.uint8)
    out = overlay(img, np.zeros((200, 200)))
    assert out.shape == (200, 200, 3) and out.dtype == np.uint8
    m = box_mask([(0.5, 0.5, 0.5, 0.5)], 200)
    assert m.sum() == 100 * 100 and m[100, 100] and not m[0, 0]
    cam = m.astype(float)
    assert energy_in_mask(cam, m) == 1.0
    assert energy_in_mask(np.ones((200, 200)), m) == pytest.approx(m.mean())
    assert np.isnan(energy_in_mask(np.zeros((200, 200)), m))


def png(arr, mode="L"):
    buf = io.BytesIO()
    Image.fromarray(arr, mode=mode).save(buf, format="PNG")
    return buf.getvalue()


def test_decode_gray():
    g, size, resized = decode_gray(png(np.zeros((200, 200), np.uint8)))
    assert g.shape == (200, 200) and size == (200, 200) and not resized
    g, size, resized = decode_gray(png(np.zeros((300, 250, 3), np.uint8), "RGB"))
    assert g.shape == (200, 200) and size == (250, 300) and resized
    for bad in (b"", b"not an image", b"\x89PNG\r\n\x1a\n broken"):
        with pytest.raises(InvalidImageError):
            decode_gray(bad)


RUN = REPORTS_DIR / "experiments" / "custom_cnn" / "seed_42"
CKPT = ENGINE_DIR.parent / "artifacts" / "models" / "custom_cnn" / "seed_42" / "best.pt"


@pytest.mark.skipif(not (RUN.exists() and CKPT.exists()), reason="Phase 2 checkpoint absent")
def test_predictor_reproduces_validation_predictions():
    """Same preprocessing as training: the predictor (fp32) reproduces val_predictions.csv
    (computed under AMP fp16 at training time) on validation images, read from the val folder."""
    pred = Predictor.from_run(RUN)
    df = pd.read_csv(RUN / "val_predictions.csv").head(40)
    for _, row in df.iterrows():
        data = (NEU_PROCESSED_DIR / "val" / row["true"] / row["filename"]).read_bytes()
        p, gray = pred.predict(data)
        assert p.predicted_class == row["pred"] and not p.resized and not p.warnings
        ref = row[[f"p_{c}" for c in CLASSES]].to_numpy(dtype=float)
        assert np.abs(np.array(list(p.probabilities.values())) - ref).max() < 2e-3
    assert pred.info["architecture"] == "custom_cnn" and pred.info["seed"] == 42
    png_bytes = pred.gradcam_png(gray)
    assert Image.open(io.BytesIO(png_bytes)).size == (200, 200)


@pytest.mark.skipif(not (RUN.exists() and CKPT.exists()), reason="Phase 2 checkpoint absent")
def test_gradcam_sanity_model_randomization():
    """Adebayo et al. (2018): maps of a trained model must differ from those of the same
    architecture with random weights (otherwise the method would only reflect the input)."""
    pred = Predictor.from_run(RUN)
    df = pd.read_csv(RUN / "val_predictions.csv").head(12)
    rand = Predictor(scratch("custom_cnn")[0], "custom_cnn", pred.info["input"], CLASSES)
    corr = []
    for _, row in df.iterrows():
        gray = load_gray(NEU_PROCESSED_DIR / "val" / row["true"] / row["filename"])
        a, b = pred.gradcam(gray, 0).ravel(), rand.gradcam(gray, 0).ravel()
        if a.std() > 0 and b.std() > 0:
            corr.append(np.corrcoef(a, b)[0, 1])
    assert np.median(corr) < 0.5
