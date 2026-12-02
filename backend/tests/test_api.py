"""API tests: temporary SQLite database and storage, model = CustomCNN with random weights
(the API behaviour does not depend on the weights). No test-split image is used."""

import io

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from backend.app.config import Settings
from backend.app.main import create_app
from ivai.config import load_data_config
from ivai.inference.predictor import Predictor
from ivai.models.custom_cnn import CustomCNN

CLASSES = list(load_data_config().classes)


@pytest.fixture()
def client(tmp_path):
    torch.manual_seed(0)
    predictor = Predictor(CustomCNN(), "custom_cnn", {"channels": 1, "normalization": "dataset"}, CLASSES,
                          info={"experiment": "test_model", "run": "seed_0"})
    settings = Settings(database_url=f"sqlite:///{(tmp_path / 'db.sqlite').as_posix()}",
                        storage_dir=tmp_path / "images", model_run=None, device="cpu", cors_origins=["*"])
    with TestClient(create_app(settings, predictor)) as c:
        yield c


def png(size=(200, 200), seed=0):
    arr = np.random.default_rng(seed).integers(0, 256, (size[1], size[0]), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="L").save(buf, format="PNG")
    return buf.getvalue()


def upload(client, data=None, name="part.png"):
    return client.post("/api/inspections", files={"file": (name, data or png(), "image/png")})


def test_health_and_model(client):
    assert client.get("/api/health").json() == {"status": "ok"}
    m = client.get("/api/model").json()
    assert m["classes"] == CLASSES and "not a conformity decision" in m["disclaimer"]


def test_prediction_never_sets_conformity(client):
    r = upload(client)
    assert r.status_code == 201
    body = r.json()
    assert body["status"] == "pending_review" and body["reviewer"] is None
    assert body["predicted_class"] in CLASSES
    assert abs(sum(body["probabilities"].values()) - 1) < 1e-6
    assert body["confidence"] == max(body["probabilities"].values())
    assert body["model_experiment"] == "test_model" and not body["resized"]


def test_image_gradcam_and_resize_warning(client):
    i = upload(client, png((320, 240))).json()
    assert i["resized"] and i["width"] == 320 and i["height"] == 240 and i["warnings"]
    img = client.get(f"/api/inspections/{i['id']}/image")
    assert img.status_code == 200 and Image.open(io.BytesIO(img.content)).size == (320, 240)
    cam = client.get(f"/api/inspections/{i['id']}/gradcam", params={"class_name": CLASSES[3]})
    assert cam.status_code == 200 and cam.headers["content-type"] == "image/png"
    assert Image.open(io.BytesIO(cam.content)).size == (200, 200)
    assert client.get(f"/api/inspections/{i['id']}/gradcam", params={"class_name": "nope"}).status_code == 422


def test_invalid_uploads(client):
    assert upload(client, b"not an image", "x.png").status_code == 422
    assert client.post("/api/inspections").status_code == 422
    assert client.get("/api/inspections/999").status_code == 404


def test_review_workflow(client):
    i = upload(client).json()
    bad = client.put(f"/api/inspections/{i['id']}/review", json={"status": "pending_review",
                                                                  "reviewed_class": CLASSES[0], "reviewer": "op"})
    assert bad.status_code == 422                       # an operator cannot set "pending"
    assert client.put(f"/api/inspections/{i['id']}/review", json={"status": "compliant", "reviewed_class": "x",
                                                                   "reviewer": "op"}).status_code == 422
    assert client.put(f"/api/inspections/{i['id']}/review", json={"status": "compliant",
                                                                   "reviewed_class": CLASSES[0], "reviewer": ""}).status_code == 422
    ok = client.put(f"/api/inspections/{i['id']}/review",
                    json={"status": "non_compliant", "reviewed_class": i["predicted_class"], "reviewer": "op1",
                          "comment": "visible defect"})
    assert ok.status_code == 200
    b = ok.json()
    assert b["status"] == "non_compliant" and b["reviewer"] == "op1" and b["reviewed_at"]
    assert b["predicted_class"] == i["predicted_class"] and b["probabilities"] == i["probabilities"]  # unchanged
    again = client.put(f"/api/inspections/{i['id']}/review",
                       json={"status": "compliant", "reviewed_class": CLASSES[0], "reviewer": "op2"})
    assert again.status_code == 409                     # decisions are never overwritten


def test_list_filters_and_stats(client):
    ids = [upload(client, png(seed=s)).json() for s in range(4)]
    other = next(c for c in CLASSES if c != ids[0]["predicted_class"])
    client.put(f"/api/inspections/{ids[0]['id']}/review",
               json={"status": "compliant", "reviewed_class": ids[0]["predicted_class"], "reviewer": "op"})
    client.put(f"/api/inspections/{ids[1]['id']}/review",
               json={"status": "non_compliant", "reviewed_class": other if ids[1]["predicted_class"] != other
                     else CLASSES[0] if other != CLASSES[0] else CLASSES[1], "reviewer": "op"})
    lst = client.get("/api/inspections", params={"status": "pending_review"}).json()
    assert lst["total"] == 2 and all(x["status"] == "pending_review" for x in lst["items"])
    assert client.get("/api/inspections", params={"limit": 1}).json()["total"] == 4
    assert client.get("/api/inspections", params={"status": "bad"}).status_code == 422
    s = client.get("/api/stats").json()
    assert s["total"] == 4 and s["reviewed"] == 2 and s["by_status"]["pending_review"] == 2
    assert s["agreement_rate"] == 0.5


def test_localization_and_gradcam_boxes(client):
    i = upload(client).json()
    r = client.get(f"/api/inspections/{i['id']}/localization", params={"class_name": CLASSES[0]})
    assert r.status_code == 200
    body = r.json()
    assert body["class_name"] == CLASSES[0] and body["image_size"] == 200 and "approximate" in body["method"]
    for b in body["boxes"]:
        assert 0 <= b["x0"] < b["x1"] <= 200 and 0 <= b["y0"] < b["y1"] <= 200
    assert client.get(f"/api/inspections/{i['id']}/localization", params={"class_name": "x"}).status_code == 422
    cam = client.get(f"/api/inspections/{i['id']}/gradcam", params={"boxes": "true"})
    assert cam.status_code == 200 and cam.headers["content-type"] == "image/png"


def test_quality_reports(client):
    ids = [upload(client, png(seed=s), name=f"piece_{s}.png").json() for s in range(3)]
    client.put(f"/api/inspections/{ids[0]['id']}/review",
               json={"status": "non_compliant", "reviewed_class": ids[0]["predicted_class"], "reviewer": "Opérateur é"})
    csv_r = client.get("/api/reports/quality.csv")
    assert csv_r.status_code == 200 and "attachment" in csv_r.headers["content-disposition"]
    lines = csv_r.content.decode("utf-8-sig").strip().splitlines()
    assert lines[0].startswith("id,created_at") and len(lines) == 4 and "Opérateur é" in csv_r.content.decode("utf-8-sig")
    only = client.get("/api/reports/quality.csv", params={"status": "non_compliant"}).content.decode("utf-8-sig")
    assert len(only.strip().splitlines()) == 2
    page = client.get("/api/reports/quality.html", params={"date_from": "2000-01-01", "date_to": "2999-12-31"})
    assert page.status_code == 200 and "Rapport de contrôle qualité" in page.text and "piece_2.png" in page.text
    assert "n'est pas une décision de conformité" in page.text
    assert "piece_0.png" in client.get("/api/reports/quality.html", params={"status": "non_compliant"}).text
    assert client.get("/api/reports/quality.csv", params={"date_from": "28/11/2026"}).status_code == 422
    assert client.get("/api/reports/quality.csv", params={"status": "bad"}).status_code == 422
