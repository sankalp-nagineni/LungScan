"""Code checks that use random weights and a made-up image.

They show that the files work together. They say nothing about accuracy.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
from fastapi.testclient import TestClient
from PIL import Image
from torchvision.models import resnet18

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "api"), str(ROOT / "scripts")]

import app as api
import inference
from make_clean_split import groups_in, make_clean_splits


@pytest.fixture
def client(tmp_path, monkeypatch):
    torch.manual_seed(0)
    model = resnet18(weights=None)
    model.fc = nn.Linear(512, 1)
    torch.save(model.state_dict(), tmp_path / "model.pth")

    pixels = np.random.default_rng(0).integers(0, 256, (300, 400), dtype=np.uint8)
    for sample in api.demo_samples:
        path = tmp_path / sample["path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(pixels).save(path)

    monkeypatch.setenv("LUNGSCAN_CHECKPOINT", str(tmp_path / "model.pth"))
    monkeypatch.setenv("LUNGSCAN_DATA_DIR", str(tmp_path))
    inference.load_model.cache_clear()
    yield TestClient(api.app)
    inference.load_model.cache_clear()


def test_information_routes(client):
    assert client.get("/").json()["status"] == "running"
    info = client.get("/model-info").json()
    assert info["clinically_validated"] is False and info["threshold"] == 0.5
    assert info["calibration_assessed"] is False
    assert "not measured from the loaded checkpoint" in info["historical_results"]["note"]


def test_demo_matches_direct_inference(client, tmp_path):
    for i, sample in enumerate(api.demo_samples):
        body = client.get(f"/demo/{i}").json()
        with Image.open(tmp_path / sample["path"]) as image:
            score, prediction = inference.predict_image(image)
        assert body["model_score"] == score and body["predicted_class"] == prediction
        assert body["actual_label"] == sample["label"]


@pytest.mark.parametrize("sample,status", [("5", 404), ("-1", 404), ("abc", 422)])
def test_invalid_samples(client, sample, status):
    assert client.get(f"/demo/{sample}").status_code == status


def test_missing_files_give_clear_errors(client, monkeypatch):
    monkeypatch.setenv("LUNGSCAN_CHECKPOINT", "missing.pth")
    inference.load_model.cache_clear()
    response = client.get("/demo/0")
    assert response.status_code == 503 and "checkpoint" in response.json()["detail"]
    monkeypatch.setenv("LUNGSCAN_DATA_DIR", "missing")
    assert client.get("/demo/0").status_code == 503


def test_no_upload_route():
    assert {m for r in api.app.routes for m in (r.methods or [])} <= {"GET", "HEAD"}


def test_clean_split_matches_saved_file():
    read = lambda name: json.loads((ROOT / "results" / name).read_text())
    clean = make_clean_splits(read("dataset_splits.json"))
    assert clean == read("clean_dataset_splits.json")
    assert [len(clean[k]) for k in ("train", "val", "test")] == [3732, 933, 624]
    groups = {k: groups_in(v) for k, v in clean.items()}
    assert not groups["train"] & groups["val"]
    assert not (groups["train"] | groups["val"]) & groups["test"]
    demo = [[s["path"], s["label"]] for s in api.demo_samples]
    assert all(s in clean["val"] for s in demo)
