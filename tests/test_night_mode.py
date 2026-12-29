import numpy as np

from ai.night_mode import LowLightProcessor


def test_normal_frame_is_not_changed():
    frame = np.full((80, 100, 3), 160, dtype=np.uint8)
    result = LowLightProcessor({"enabled": True, "brightness_threshold": 55}).enhance(frame)
    assert result.applied is False
    assert result.method == "none"
    assert np.array_equal(result.frame, frame)


def test_dark_frame_is_enhanced_when_quality_guard_accepts_it():
    gradient = np.tile(np.linspace(10, 45, 120, dtype=np.uint8), (80, 1))
    frame = np.dstack((gradient, gradient, gradient))
    result = LowLightProcessor({"enabled": True, "method": "clahe", "brightness_threshold": 55}).enhance(frame)
    assert result.applied is True
    assert result.brightness_after > result.brightness_before
    assert result.contrast_after >= result.contrast_before * 0.85


def test_disabled_mode_never_changes_dark_frame():
    frame = np.full((40, 40, 3), 12, dtype=np.uint8)
    result = LowLightProcessor({"enabled": False}).enhance(frame)
    assert result.applied is False
    assert np.array_equal(result.frame, frame)


def test_supported_methods_are_safe_on_noise_heavy_frame():
    rng = np.random.default_rng(2026)
    frame = rng.integers(0, 40, size=(72, 96, 3), dtype=np.uint8)
    for method in ("clahe", "gamma", "normalize"):
        result = LowLightProcessor({"enabled": True, "method": method}).enhance(frame)
        assert result.frame.shape == frame.shape
        assert result.frame.dtype == np.uint8
