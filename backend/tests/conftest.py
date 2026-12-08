import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ["PAVEMENT_DATA_DIR"] = tempfile.mkdtemp(prefix="pavement-tests-")
os.environ["PAVEMENT_RETENTION_DAYS"] = "0"

import cv2
import numpy as np
import pytest


@pytest.fixture(scope="session")
def bev_image() -> np.ndarray:
    path = ROOT / "datasets" / "homographed" / "img13_bev.jpg"
    image = cv2.imread(str(path))
    assert image is not None, f"Missing test image {path}"
    return image


@pytest.fixture(scope="session")
def crack_bev_image() -> np.ndarray:
    path = ROOT / "datasets" / "homographed" / "img32_bev.jpg"
    image = cv2.imread(str(path))
    assert image is not None, f"Missing test image {path}"
    return image


@pytest.fixture()
def tiny_jpeg() -> bytes:
    image = np.zeros((120, 160, 3), dtype=np.uint8)
    cv2.rectangle(image, (20, 20), (140, 100), (200, 200, 200), -1)
    success, buffer = cv2.imencode(".jpg", image)
    assert success
    return buffer.tobytes()


@pytest.fixture()
def client(monkeypatch):
    from fastapi.testclient import TestClient

    from backend.app import main
    from backend.app.main import app

    monkeypatch.setattr(
        main,
        "device_status",
        lambda: {"cuda_available": False, "device_description": "cpu"},
    )
    monkeypatch.setattr(main, "sam_status", lambda: {"checkpoint_present": False})

    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture()
def uploaded_analysis(client, tiny_jpeg):
    response = client.post(
        "/api/upload",
        files={"file": ("road.jpg", tiny_jpeg, "image/jpeg")},
    )
    assert response.status_code == 200, response.text
    return response.json()
