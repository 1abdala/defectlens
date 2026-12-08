"""API tests with a fake inspector (no model weights needed)."""

import base64

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from defectlens.api.app import create_app
from defectlens.inference import Prediction


class FakeInspector:
    """Score = mean brightness; heatmap = brightness map."""

    threshold = 0.5

    def predict(self, img: np.ndarray, with_heatmap: bool = True) -> Prediction:
        gray = img.mean(axis=2) / 255.0
        score = float(gray.mean())
        heat = cv2.resize(gray.astype(np.float32), (64, 64)) if with_heatmap else None
        return Prediction(score, int(score >= self.threshold), heat)


def _png(value: int, size: int = 100) -> bytes:
    ok, buf = cv2.imencode(".png", np.full((size, size, 3), value, np.uint8))
    assert ok
    return buf.tobytes()


@pytest.fixture()
def client() -> TestClient:
    return TestClient(create_app(["screw"], lambda cat: FakeInspector()))


def _post(client: TestClient, data: bytes, ctype: str = "image/png", **params):
    return client.post(
        "/inspect", params={"category": "screw", **params}, files={"file": ("x.png", data, ctype)}
    )


def test_health(client: TestClient) -> None:
    assert client.get("/health").json()["status"] == "ok"


def test_inspect_good_and_defective(client: TestClient) -> None:
    good = _post(client, _png(20))
    assert good.status_code == 200
    body = good.json()
    assert body["label"] == "good" and body["score"] < 0.5 and body["threshold"] == 0.5
    bad = _post(client, _png(240)).json()
    assert bad["label"] == "defective" and bad["score"] > 0.5


def test_heatmap_is_a_valid_png(client: TestClient) -> None:
    body = _post(client, _png(200)).json()
    raw = base64.b64decode(body["heatmap_png_base64"])
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    assert img is not None and img.shape == (64, 64, 3)
    assert "heatmap_png_base64" not in _post(client, _png(200), heatmap="false").json()


def test_rejects_unknown_category(client: TestClient) -> None:
    r = client.post(
        "/inspect", params={"category": "banana"}, files={"file": ("x.png", _png(10), "image/png")}
    )
    assert r.status_code == 422


def test_rejects_wrong_content_type(client: TestClient) -> None:
    assert _post(client, b"hello", ctype="text/plain").status_code == 415


def test_rejects_corrupt_image(client: TestClient) -> None:
    assert _post(client, b"\x89PNG not really").status_code == 400


def test_rejects_tiny_image(client: TestClient) -> None:
    assert _post(client, _png(10, size=8)).status_code == 400


def test_missing_file_is_422(client: TestClient) -> None:
    assert client.post("/inspect", params={"category": "screw"}).status_code == 422
