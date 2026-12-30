"""Unit and integration tests for QR phone camera pairing."""

from __future__ import annotations

import pytest

from backend.app.qr_pair import (
    QRPairStore,
    _build_qr_matrix,
    _format_bits_l,
    is_jpeg_bytes,
    make_qr_svg,
    resolve_pair_base_url,
)

# Minimal valid-header JPEG bytes for unit tests
SAMPLE_JPEG = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00\xff\xd9"


def test_qr_matrix_dimensions_and_finders():
    matrix = _build_qr_matrix("http://192.168.1.10:8000/mobile-cam/abc123")
    size = len(matrix)
    assert size in {21, 25, 29, 33, 37, 41}
    assert all(len(row) == size for row in matrix)
    # Top-left finder corners are dark
    assert matrix[0][0] is True
    assert matrix[0][6] is True
    assert matrix[6][0] is True
    assert matrix[6][6] is True
    # Inner 3x3 of top-left finder is dark
    assert matrix[3][3] is True
    # Top-right finder top-right corner is dark
    assert matrix[0][size - 1] is True
    # Bottom-left finder bottom-left corner is dark
    assert matrix[size - 1][0] is True


def test_make_qr_svg_output():
    svg = make_qr_svg("https://example.run.app/mobile-cam/token12345")
    assert svg.startswith("<svg ")
    assert svg.endswith("</svg>")
    assert "viewBox=" in svg
    assert "<path " in svg


def test_make_qr_svg_long_url_v6():
    url = "https://some-very-long-cloud-run-service-name-123456.a.run.app/mobile-cam/abc1234567"
    svg = make_qr_svg(url)
    assert svg.startswith("<svg ")
    assert "viewBox=" in svg


def test_make_qr_svg_rejects_oversized_payload():
    with pytest.raises(ValueError):
        make_qr_svg("x" * 200)


def test_is_jpeg_bytes():
    assert is_jpeg_bytes(SAMPLE_JPEG) is True
    assert is_jpeg_bytes(b"not a jpeg") is False
    assert is_jpeg_bytes(b"\xff\xd8") is False


def test_resolve_pair_base_url_preserves_external_host():
    assert resolve_pair_base_url("https", "ibvap.run.app") == "https://ibvap.run.app"
    assert resolve_pair_base_url("http", "192.168.1.42:8000") == "http://192.168.1.42:8000"


def test_qr_pair_store_lifecycle():
    store = QRPairStore(ttl_seconds=300)
    created = store.create_session("https://ibvap.run.app", name="Phone Test", camera_id="phone_1")
    token = created["token"]
    assert created["status"] == "waiting"
    assert created["pair_url"] == f"https://ibvap.run.app/mobile-cam/{token}"
    assert created["qr_svg"].startswith("<svg ")

    # Unknown token returns None
    assert store.get_session("missing") is None

    # Push invalid frame raises ValueError
    with pytest.raises(ValueError):
        store.push_frame(token, b"not-jpeg")

    # Push valid JPEG frame
    updated = store.push_frame(token, SAMPLE_JPEG, width=640, height=480)
    assert updated is not None
    assert updated["status"] == "streaming"
    assert updated["frame_count"] == 1
    assert updated["resolution"] == "640x480"
    assert updated["has_frame"] is True
    assert store.get_latest_frame(token) == SAMPLE_JPEG

    # Bind camera and fetch frame by camera_id
    bound = store.bind_camera(token, "phone_1")
    assert bound is not None
    assert bound["bound_camera_id"] == "phone_1"
    assert store.get_frame_by_camera("phone_1") == SAMPLE_JPEG


def test_qr_pair_store_stream_url_validation():
    store = QRPairStore(ttl_seconds=300)
    token = store.create_session("https://ibvap.run.app")["token"]

    with pytest.raises(ValueError):
        store.set_stream_url(token, "ftp://192.168.1.5/live")
    with pytest.raises(ValueError):
        store.set_stream_url(token, "http://169.254.169.254/latest/meta-data/")

    updated = store.set_stream_url(token, "http://192.168.1.50:8080/video")
    assert updated is not None
    assert updated["status"] == "url_received"
    assert updated["rtsp_url"] == "http://192.168.1.50:8080/video"


def test_qr_format_bits_match_iso_spec():
    # ISO/IEC 18004 standard value: ECC Level L, Mask 0 -> 111011111000100 (0x77C4)
    assert _format_bits_l(0) == 0b111011111000100


def test_qr_dark_module_position():
    matrix = _build_qr_matrix("http://192.168.1.10:8000/mobile-cam/abc123")
    size = len(matrix)
    assert matrix[size - 8][8] is True


def test_cloud_app_qr_pair_end_to_end():
    from fastapi.testclient import TestClient
    import cloud_app

    client = TestClient(cloud_app.app)
    created = client.post("/cameras/qr-pair", json={"name": "QR Phone", "camera_id": "qr_test_cam"})
    assert created.status_code == 200
    data = created.json()
    token = data["token"]
    assert data["qr_svg"].startswith("<svg ")

    # Mobile page loads
    page = client.get(f"/mobile-cam/{token}")
    assert page.status_code == 200
    assert "IBVAP Phone Cam" in page.text

    # Phone uploads JPEG frame
    up = client.post(
        f"/cameras/qr-pair/{token}/frame?width=640&height=480",
        content=SAMPLE_JPEG,
        headers={"Content-Type": "image/jpeg"},
    )
    assert up.status_code == 200
    assert up.json()["status"] == "streaming"

    # Dashboard polls preview frame
    prev = client.get(f"/cameras/qr-pair/{token}/frame")
    assert prev.status_code == 200
    assert prev.content == SAMPLE_JPEG

    # Save camera bound to QR stream
    cam_id = f"qr_e2e_{token[:6]}"
    saved = client.post(
        "/cameras",
        json={
            "camera_id": cam_id,
            "name": "QR E2E Phone",
            "source_type": "rtsp",
            "source_uri": f"qr_stream://{token}",
        },
    )
    assert saved.status_code == 200

    # Dashboard /live/frame/{camera_id} serves the real phone JPEG
    live = client.get(f"/live/frame/{cam_id}")
    assert live.status_code == 200
    assert live.headers["content-type"] == "image/jpeg"
    assert live.content == SAMPLE_JPEG

    # Cleanup camera from cloud store
    client.delete(f"/cameras/{cam_id}")

