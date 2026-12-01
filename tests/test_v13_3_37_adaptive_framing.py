from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from school_id_adaptive_framing import SchoolFrame, adaptive_plan, save_preview, source_geometry


def observation(face_height):
    return SimpleNamespace(status="observed", count=1, box=(148, 65, 135, face_height),
                           landmarks=np.array(((183, 139), (248, 139))))


def test_intake_distinguishes_original_shortfall_from_resize_shortfall():
    source = Image.new("RGB", (512, 640))
    for original, conditioned, expected in (
        (171, 141, "SOURCE_REVIEW_REQUIRED"), (141, 168, "SOURCE_REJECTED"), (180, 184, "GEOMETRY_PASS"),
    ):
        detections = iter((observation(original), observation(conditioned)))
        result = source_geometry(source, SimpleNamespace(inspect=lambda rgb: next(detections)), SchoolFrame())
        assert result["status"] == expected
        assert result["conditioning_size"] == (416, 512)


def test_peripheral_braids_can_extend_below_crop_but_split_tie_requires_review():
    alpha = np.zeros((512, 400), dtype=np.uint8)
    cv2.ellipse(alpha, (211, 131), (74, 111), 0, 0, 360, 255, -1)
    alpha[186:, 132:287] = 255
    alpha[310:, 85:325] = 255
    profile = SchoolFrame()
    face = observation(182)
    plan = adaptive_plan(alpha, face, (390, 508), profile, context_reviewed=True)
    assert plan["status"] == "framing_pass"
    left, top, right, bottom = plan["crop_box"]
    assert top < 20 and bottom < 512
    split = adaptive_plan(alpha, face, (390, 508), profile, context_reviewed=True,
                          accessory_boxes=(("tie", (left + 5, bottom - 3, right - 5, bottom + 3)),))
    assert split["reasons"] == ["crop_splits_visible_accessory"]
    assert adaptive_plan(alpha, face, (390, 508), profile, context_reviewed=False)["status"] == "review_required"
    alpha[:135, 180:237] = 255
    crown_clipped = adaptive_plan(alpha, face, (390, 508), profile, context_reviewed=True)
    assert "head_envelope_reaches_input_edge" in crown_clipped["reasons"]


def test_transparent_preview_preserves_filename_and_profile(tmp_path):
    master = Image.new("RGBA", (100, 120), (80, 90, 100, 255))
    profile = SchoolFrame((80, 100), 300)
    path = save_preview(master, {"status": "framing_pass", "crop_box": [10, -10, 90, 90]},
                        "transparent", profile, tmp_path, "student.original.png")
    with Image.open(path) as image:
        assert path.name == "student.original.png"
        assert image.size == profile.size
        assert image.getpixel((0, 0))[3] == 0
