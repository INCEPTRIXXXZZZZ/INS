"""Tests verifying the isolated integrations catalog, adapters, and training manifests."""

from __future__ import annotations

import json
from pathlib import Path

from integrations.adapters import get_integrations_status
from integrations.adapters.audio_vad_adapter import AudioVADAdapter
from integrations.adapters.fast_alpr_adapter import FastALPRAdapter
from integrations.adapters.ppe_adapter import PPEAdapter
from integrations.adapters.privacy_blur_adapter import PrivacyBlurAdapter
from integrations.adapters.semantic_search_adapter import SemanticSearchAdapter
from integrations.adapters.weapon_adapter import WeaponAdapter
from integrations.adapters.zero_dce_adapter import ZeroDCEAdapter

ROOT = Path(__file__).resolve().parents[1]


def test_registry_has_all_pillars_and_valid_entries():
    reg_path = ROOT / "integrations" / "registry.json"
    data = json.loads(reg_path.read_text(encoding="utf-8"))
    items = data["integrations"]
    assert len(items) >= 30

    ids = [i["id"] for i in items]
    assert len(ids) == len(set(ids)), "Duplicate integration IDs found"

    pillars = {i["pillar"] for i in items}
    expected_pillars = {
        "streaming_nvr",
        "tracking_analytics",
        "night_vision",
        "safety_hazards",
        "anpr_identity_privacy",
        "audio_intelligence",
        "vlm_video_search",
    }
    assert expected_pillars.issubset(pillars)
    for item in items:
        assert item["repo_url"].startswith("https://github.com/")


def test_status_loader_never_crashes():
    status = get_integrations_status()
    assert status["total"] >= 30
    assert isinstance(status["integrations"], list)


def test_all_adapters_initialize_safely_without_optional_deps():
    adapters = [
        FastALPRAdapter(),
        ZeroDCEAdapter(ROOT / "models" / "missing_zero_dce.onnx"),
        PPEAdapter(),
        WeaponAdapter(ROOT / "models" / "missing_weapon.pt"),
        PrivacyBlurAdapter(),
        AudioVADAdapter(),
        SemanticSearchAdapter(),
    ]
    for adapter in adapters:
        st = adapter.status()
        assert "id" in st and st["id"]
        assert isinstance(st["available"], bool)


def test_datasets_manifest_valid():
    manifest_path = ROOT / "training" / "datasets_manifest.json"
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert len(data["datasets"]) >= 9
    assert all(d.get("id") and d.get("classes") for d in data["datasets"])


def test_ai_plugin_hub_exposes_all_adapters():
    from ai.plugins import plugin_hub

    statuses = plugin_hub.adapter_statuses()
    assert len(statuses) == 36
    required = {
        "fast_alpr",
        "zero_dce",
        "ppe_detection",
        "weapon_yolov11",
        "egoblur",
        "silero_vad",
        "semantic_video_search",
        "go2rtc",
        "mediamtx",
        "frigate",
        "boxmot",
        "supervision",
        "retinexformer",
        "darkir",
        "compreface",
        "panns",
    }
    assert required.issubset(statuses.keys())
    full = plugin_hub.full_registry_status()
    assert full["total"] == 36
    assert full["adapter_count"] == 36


def test_cloud_app_integrations_and_datasets_endpoints():
    from fastapi.testclient import TestClient
    import cloud_app

    client = TestClient(cloud_app.app)
    r1 = client.get("/integrations")
    assert r1.status_code == 200
    body = r1.json()
    assert body["total"] >= 30
    assert len(body["integrations"]) == body["total"]

    r2 = client.get("/training/datasets")
    assert r2.status_code == 200
    assert len(r2.json()["datasets"]) >= 9

    # Toggle a module ON then check status, then toggle back OFF
    t1 = client.post("/integrations/fast_alpr/toggle", json={"enabled": True})
    assert t1.status_code == 200
    assert t1.json()["enabled"] is True

    chk = client.post("/integrations/fast_alpr/check")
    assert chk.status_code == 200
    assert chk.json()["id"] == "fast_alpr"
    assert chk.json()["enabled"] is True

    t2 = client.post("/integrations/fast_alpr/toggle", json={"enabled": False})
    assert t2.status_code == 200
    assert t2.json()["enabled"] is False

    # Natural-language search endpoint works
    sr = client.get("/search?q=")
    assert sr.status_code == 200
    assert "results" in sr.json()
    assert sr.json()["mode"] in {"indexed_keyword", "siglip_qdrant"}

