import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from intentlite.serve import create_app  # noqa: E402


@pytest.fixture()
def client(bundle):
    with TestClient(create_app(str(bundle), quantized=True)) as c:
        yield c


def test_health_and_intents(client):
    assert client.get("/health").json()["status"] == "ok"
    assert client.get("/intents").json() == ["a", "b", "c"]


def test_predict_shape_and_routing(client):
    r = client.post("/predict", json={"texts": ["my card has not arrived", "top up"], "top_k": 2})
    assert r.status_code == 200
    assert float(r.headers["X-Process-Time-Ms"]) >= 0
    body = r.json()
    assert len(body["predictions"]) == 2
    for p in body["predictions"]:
        assert len(p["top_k"]) == 2
        assert p["intent"] == p["top_k"][0]["intent"]
        expected = "bot" if p["confidence"] >= body["threshold"] else "human"
        assert p["route"] == expected


@pytest.mark.parametrize(
    "payload",
    [{"texts": []}, {"texts": ["x"] * 65}, {"texts": ["x"], "top_k": 0}, {"text": "x"}],
)
def test_rejects_invalid_requests(client, payload):
    assert client.post("/predict", json=payload).status_code == 422
