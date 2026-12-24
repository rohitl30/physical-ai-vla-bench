from fastapi.testclient import TestClient

from vla_bench.api import app

client = TestClient(app)


def test_health_endpoint() -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["service"] == "physical-ai-vla-bench"


def test_models_endpoint() -> None:
    resp = client.get("/models")
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["models"]) >= 5
    assert len(body["hardware"]) >= 6


def test_edge_fit_valid_and_not_found() -> None:
    resp = client.post(
        "/edge-fit",
        json={
            "model_id": "smolvla-base",
            "hardware_id": "jetson_orin_nano_8gb",
            "precision": "fp16",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["evidence_type"] == "analytical_estimate"
    assert body["fit_status"] == "FIT"

    missing = client.post(
        "/edge-fit",
        json={"model_id": "unknown-model", "hardware_id": "nvidia_t4_16gb", "precision": "fp16"},
    )
    assert missing.status_code == 404


def test_results_endpoint() -> None:
    resp = client.get("/results")
    assert resp.status_code == 200
    body = resp.json()
    assert "count" in body
    assert isinstance(body["records"], list)
