import numpy as np
import pytest

from pipelines.uniform_swap.quality_validator import validate_sampled_bottom


@pytest.mark.parametrize("missing", [0, 15, 40])
def test_sampled_bottom_keeps_internal_geometry_failures(missing):
    background = (211, 211, 211)
    rgb = np.full((200, 160, 3), background, dtype=np.uint8)
    alpha = np.zeros(rgb.shape[:2], dtype=np.uint8)
    valid = np.zeros_like(alpha, dtype=bool)
    valid[:164, 12:] = True
    rgb[24:164-missing, 34:130] = (78, 71, 92)
    alpha[24:164-missing, 34:130] = 255
    assert np.all(rgb[~valid] == background)
    assert not alpha[~valid].any()
    corrected = validate_sampled_bottom(rgb, background, alpha, valid)
    full = validate_sampled_bottom(rgb, background, alpha, np.ones_like(valid))
    assert full["bottom_foreground_gap"]["status"] == "FAIL"
    assert corrected["floating_torso"]["status"] == ("FAIL" if missing else "PASS")
    assert corrected["bottom_foreground_gap"]["status"] == ("FAIL" if missing == 40 else "PASS")
    assert corrected["bottom_foreground_gap"]["score"] == (missing + 1 if missing else 0)
