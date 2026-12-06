"""
Automated GPU & API verification tests for the SKDR-ViT FastAPI backend.
"""

import io
import json
import numpy as np
from PIL import Image
import pytest
from fastapi.testclient import TestClient

from app.main import app


def _make_gradient_png_bytes(width: int = 300, height: int = 300) -> bytes:
    x = np.linspace(0, 255, width, dtype=np.uint8)
    y = np.linspace(0, 255, height, dtype=np.uint8)
    xv, yv = np.meshgrid(x, y)
    rgb = np.stack([xv, yv, ((xv.astype(np.uint16) + yv.astype(np.uint16)) // 2).astype(np.uint8)], axis=-1)
    img = Image.fromarray(rgb, mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as tc:
        yield tc


def test_health_reports_cuda(client: TestClient):
    res = client.get("/api/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "ok"
    assert data["cuda_available"] is True
    assert data["device"] == "cuda"
    assert data["vram_total_mb"] > 0
    assert len(data["loaded_domains"]) == 4


def test_domains_lists_three_entries(client: TestClient):
    res = client.get("/api/domains")
    assert res.status_code == 200
    domains = res.json()["domains"]
    keys = [d["key"] for d in domains]
    assert keys == ["general_in21k", "pathmnist224", "dermamnist224", "cifar100"]

    derma = next(d for d in domains if d["key"] == "dermamnist224")
    assert derma["default_preset"] == "SKDR-ViT Oncology Safe"
    assert derma["presets"]["SKDR-ViT Oncology Safe"]["source"] == "paper operating point"
    assert derma["presets"]["SKDR-ViT High-Safety"]["source"] == "paper operating point"
    assert derma["presets"]["SKDR-ViT Zero-Drop (dVal<=0.0%)"]["source"] == "router bundle (val-tuned)"


@pytest.mark.parametrize("domain_key", ["general_in21k", "pathmnist224", "dermamnist224", "cifar100"])
def test_predict_all_domains_gpu_and_flops(client: TestClient, domain_key: str):
    domains_map = {d["key"]: d for d in client.get("/api/domains").json()["domains"]}
    dom_info = domains_map[domain_key]
    flops_map = {int(k): float(v) for k, v in dom_info["flops_map"].items()}
    router_mflops = float(dom_info["router_mflops"])
    head_mflops = float(dom_info["head_mflops"])

    png_bytes = _make_gradient_png_bytes(300, 300)
    res = client.post(
        "/api/predict",
        files={"file": ("gradient.png", png_bytes, "image/png")},
        data={"domain": domain_key},
    )
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["domain"] == domain_key
    assert body["attempt"] == 0
    assert body["max_attempts"] == 5
    assert body["attempts_remaining"] == 5
    assert body["session_id"]

    results = body["results"]
    assert set(results.keys()) == {"standard", "dynamic", "skdr"}

    # Standard checks
    std = results["standard"]
    assert std["metrics"]["blocks_executed"] == 12
    assert std["metrics"]["flops_saved_pct"] == 0.0
    assert std["metrics"]["executed_mflops"] == round(flops_map[12], 2)
    assert std["metrics"]["gpu_latency_ms"] > 0

    # Dynamic checks
    dyn = results["dynamic"]
    dyn_m = dyn["metrics"]
    assert 0.0 <= dyn_m["flops_saved_pct"] < 100.0
    expected_dyn_mflops = round(flops_map[dyn_m["exit_depth"]] + dyn_m["rejected_head_checks"] * head_mflops, 2)
    assert dyn_m["executed_mflops"] == pytest.approx(expected_dyn_mflops, abs=0.02)
    assert dyn_m["gpu_latency_ms"] > 0

    # SKDR checks
    skdr = results["skdr"]
    skdr_m = skdr["metrics"]
    assert 0.0 <= skdr_m["flops_saved_pct"] < 100.0
    assert len(skdr_m["survival_curve"]) == 6
    expected_skdr_mflops = round(
        flops_map[skdr_m["final_depth"]] + router_mflops + skdr_m["failed_checks"] * head_mflops, 2
    )
    assert skdr_m["executed_mflops"] == pytest.approx(expected_skdr_mflops, abs=0.02)
    assert skdr_m["gpu_latency_ms"] > 0


def test_reprocess_abuse_cap_enforced(client: TestClient):
    png_bytes = _make_gradient_png_bytes(256, 256)
    init_res = client.post(
        "/api/predict",
        files={"file": ("cap_test.png", png_bytes, "image/png")},
        data={"domain": "pathmnist224"},
    )
    assert init_res.status_code == 200
    session_id = init_res.json()["session_id"]

    for expected_attempt in range(1, 6):
        # Test single-model reprocess on odd attempts, all models on even attempts
        payload = {"session_id": session_id, "domain": "pathmnist224"}
        if expected_attempt % 2 == 1:
            payload["models"] = ["skdr"]
        r = client.post("/api/reprocess", json=payload)
        assert r.status_code == 200, f"Attempt {expected_attempt} failed: {r.text}"
        data = r.json()
        assert data["attempt"] == expected_attempt
        assert data["attempts_remaining"] == 5 - expected_attempt
        if expected_attempt % 2 == 1:
            assert list(data["results"].keys()) == ["skdr"]
        else:
            assert set(data["results"].keys()) == {"standard", "dynamic", "skdr"}

    # 6th call must be rejected with HTTP 429 and top-level capped=True
    r6 = client.post("/api/reprocess", json={"session_id": session_id, "domain": "pathmnist224"})
    assert r6.status_code == 429
    cap_data = r6.json()
    assert cap_data["capped"] is True
    assert cap_data["attempts_used"] == 5
    assert cap_data["max_attempts"] == 5
    assert "5/5" in cap_data["detail"]


def test_research_metrics_csv_backed(client: TestClient):
    res = client.get("/api/research-metrics")
    assert res.status_code == 200
    data = res.json()
    serialized = json.dumps(data)

    # Revised plan required CSV-backed assertions: 61.38 (PathMNIST Ultra-Safe), 58.7 (DermaMNIST Zero-Drop), 47.55 (CIFAR-10 MLP)
    assert data["headline"]["pathmnist"]["flops_saved_pct"] == 61.38
    assert data["headline"]["dermamnist"]["flops_saved_pct"] == 58.7
    assert data["headline"]["cifar10"]["exact_depth_acc_pct"] == 47.55
    assert "61.38" in serialized
    assert "58.7" in serialized
    assert "47.55" in serialized
