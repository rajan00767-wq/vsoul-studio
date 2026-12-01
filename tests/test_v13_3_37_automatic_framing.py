from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_v13_3_37_automatic_framing as trial


def test_exposure_keeps_black_highlights_and_channel_order():
    rgb = np.array([[[0, 0, 0], [80, 60, 40], [255, 230, 200]]], dtype=np.uint8)
    adjusted = trial.mild_exposure(rgb)
    np.testing.assert_array_equal(adjusted[:, (0, 2)], rgb[:, (0, 2)])
    assert (adjusted[0, 1] > rgb[0, 1]).all()
    assert adjusted[0, 1, 0] > adjusted[0, 1, 1] > adjusted[0, 1, 2]


def test_fallback_holds_when_original_head_band_support_would_be_lost(monkeypatch):
    face = SimpleNamespace(box=(30, 20, 40, 60),
                           landmarks=np.array([[42, 35], [58, 35], [50, 48], [45, 58], [55, 58]]))
    baseline = {"status": "review_required", "reasons": ["incompatible_headroom_or_centering"],
                "head_envelope": [0, 1, 80, 75]}
    candidate = {"status": "framing_pass", "crop_box": [1, 0, 99, 95]}
    plans = iter((baseline, candidate))
    monkeypatch.setattr(trial, "adaptive_plan", lambda *args, **kwargs: next(plans))
    alpha = np.zeros((100, 100), dtype=np.uint8)
    alpha[70, 0] = 255
    result, route = trial.automatic_candidate(alpha, face, (100, 100), trial.SchoolFrame())
    assert result == baseline
    assert route["reason"] == "head_band_support_would_be_cut"
