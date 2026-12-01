from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from school_id_photographic_enhancement import Enhancement, edge_trial, enhance
from v13_3_28_qwen import professional_uniform_prompt


def test_enhancement_does_not_touch_matte_edge_or_background():
    rgb = np.full((20, 24, 3), (95, 70, 45), np.uint8)
    alpha = np.zeros(rgb.shape[:2], np.uint16)
    alpha[:, 2:21] = 65535
    alpha[:, 2] = 32768
    before = alpha.copy()
    corrected, _ = enhance(rgb, Enhancement(exposure=.20), alpha=alpha)
    assert np.array_equal(alpha, before)
    assert np.array_equal(corrected[:, :5], rgb[:, :5])
    assert np.array_equal(corrected[:, 18:], rgb[:, 18:])
    assert (corrected[10, 10] > rgb[10, 10]).all()


def test_white_balance_requires_near_neutral_evidence():
    rgb = np.full((20, 20, 3), (95, 70, 45), np.uint8)
    opts = Enhancement(white_balance=.04)
    absent, _ = enhance(rgb, opts)
    assert np.array_equal(absent, rgb)
    with pytest.raises(ValueError, match="neutral"):
        enhance(rgb, opts, neutral_rgb=(180, 110, 20))


def test_edge_trial_limits_changes_to_supported_transition():
    rgb = np.full((20, 20, 3), (40, 90, 150), np.uint8)
    alpha = np.zeros(rgb.shape[:2], np.uint8)
    alpha[:, :9] = 255
    alpha[:, 9] = 128
    rgb[:, 10:] = (200, 100, 60)
    rgb[:, 9] = (120, 95, 105)
    before = alpha.copy()
    changed, count = edge_trial(rgb, alpha)
    assert count == 20
    assert np.array_equal(before, alpha)
    assert np.array_equal(changed[:, :9], rgb[:, :9])
    assert np.array_equal(changed[:, 10:], rgb[:, 10:])
    assert changed[10, 9, 0] < rgb[10, 9, 0]


def test_targeted_layers_clause_does_not_change_existing_prompt():
    profile = {"tie": "reference", "badge": "absent", "neck_accessories": "REMOVE"}
    old = professional_uniform_prompt(profile)
    clause = ("Use only the approved target school uniform. Do not add undershirts, inner T-shirts, "
              "white neckline inserts, additional collars, unapproved ties or any garment layers absent "
              "from the reference. Maintain natural exposed neck skin. ")
    assert clause not in old
    target = professional_uniform_prompt({**profile, "strict_uniform_layers": True})
    assert target.replace(clause, "") == old

def test_joint_crop_recovers_request_wider_than_raw():
    from types import SimpleNamespace

    import cv2

    from school_id_adaptive_framing import SchoolFrame, adaptive_plan
    from school_id_photographic_enhancement import feasible_crop

    alpha = np.zeros((512, 368), dtype=np.uint8)
    cv2.ellipse(alpha, (185, 138), (104, 115), 0, 0, 360, 255, -1)
    alpha[230:, 132:241] = 255
    alpha[305:, 35:333] = 255
    face = SimpleNamespace(status="observed", count=1, box=(99, 72, 172, 240),
                           landmarks=np.array(((145, 172), (224, 171), (185, 207),
                                               (152, 245), (220, 246))))
    profile = SchoolFrame()
    legacy = adaptive_plan(alpha, face, (368, 512), profile, context_reviewed=True)
    assert legacy["status"] == "review_required"
    candidate = feasible_crop(alpha, face, (368, 512), profile)
    assert candidate["status"] == "framing_pass"
    assert candidate["accessory_review_required"]
    left, top, right, bottom = candidate["crop_box"]
    assert 0 <= left < right <= 368 and top < 23 and bottom > 370
