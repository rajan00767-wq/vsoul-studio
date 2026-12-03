"""Adaptive wide-hair framing must widen the crop, never clip protected hair.

Q02 generated correctly but was rejected by head_exceeds_requested_crop: its
hairstyle spanned 375 of 432 canvas pixels while the eye-to-crown crop was
only 352 wide. The planner now enlarges the crop (lowering magnification)
instead of cutting the hair, and still rejects when no aspect-preserving
crop fits.
"""

import numpy as np
import pytest
from PIL import Image

from pipelines import school_id_framing
from pipelines.school_id_framing import plan_school_id_crop

SIZE = (600, 800)
ASPECT = SIZE[0] / SIZE[1]


class _Face:
    def __init__(self, eye_y, cx, half):
        # kps: left eye, right eye, nose, mouth corners
        self.kps = np.array([[cx - half * .35, eye_y], [cx + half * .35, eye_y],
                             [cx, eye_y + half * .5], [cx - half * .3, eye_y + half * .9],
                             [cx + half * .3, eye_y + half * .9]], dtype=np.float32)
        self.bbox = np.array([cx - half, eye_y - half * .6, cx + half, eye_y + half * 1.3],
                             dtype=np.float32)


def _subject(canvas, hair_half, face_half, crown=48, eye_y=189, bottom=None):
    """Opaque subject: a wide hair band above the nose, body below."""
    w, h = canvas
    rgba = np.zeros((h, w, 4), np.uint8)
    cx = w // 2
    nose_y = int(eye_y + face_half * .5)
    rgba[crown:nose_y + 1, cx - hair_half:cx + hair_half + 1] = 255
    rgba[nose_y + 1:(bottom or h), cx - face_half:cx + face_half + 1] = 255
    return Image.fromarray(rgba), _Face(eye_y, cx, face_half)


@pytest.fixture
def fake_face(monkeypatch):
    holder = {}

    class App:
        def get(self, _bgr):
            return [holder["face"]] if holder.get("face") else []

    monkeypatch.setattr("pipelines.phase2_planner.get_admitted_face_app", lambda: App())
    return holder


def test_wide_hair_widens_crop_instead_of_clipping(fake_face):
    """The Q02 geometry: hair wider than the preferred crop."""
    image, face = _subject((432, 576), hair_half=187, face_half=70)
    fake_face["face"] = face
    result = plan_school_id_crop(image, SIZE)
    assert result["status"] == "framed", result
    assert result["widened_for_hairstyle"] is True
    box = result["crop_box"]
    assert box[0] <= 432 // 2 - 187 and box[2] > 432 // 2 + 187, "protected hair was clipped"
    assert result["hair_clearance_px"] >= 0


def test_narrow_hair_framing_is_unchanged(fake_face):
    """A narrow hairstyle must not be widened or re-magnified."""
    image, face = _subject((432, 576), hair_half=90, face_half=70)
    fake_face["face"] = face
    result = plan_school_id_crop(image, SIZE)
    assert result["status"] == "framed"
    assert result["widened_for_hairstyle"] is False
    assert .30 <= result["eye_y_ratio"] <= .42


def test_crop_preserves_requested_aspect_ratio(fake_face):
    for hair_half in (70, 120, 170, 187):
        image, face = _subject((432, 576), hair_half=hair_half, face_half=68)
        fake_face["face"] = face
        result = plan_school_id_crop(image, SIZE)
        if result["crop_box"] is None:
            continue
        x0, y0, x1, y1 = result["crop_box"]
        assert abs((x1 - x0) / (y1 - y0) - ASPECT) < .02, f"nonuniform scaling at {hair_half}"


def test_headroom_stays_near_six_percent(fake_face):
    for hair_half in (90, 150, 187):
        image, face = _subject((432, 576), hair_half=hair_half, face_half=68)
        fake_face["face"] = face
        result = plan_school_id_crop(image, SIZE)
        if result["crop_box"] is not None:
            assert .045 <= result["headroom"] <= .075, (hair_half, result["headroom"])


def test_impossible_framing_is_still_rejected(fake_face):
    """Hair spanning the whole canvas has no aspect-preserving crop."""
    image, face = _subject((432, 576), hair_half=215, face_half=60)
    fake_face["face"] = face
    result = plan_school_id_crop(image, SIZE)
    assert result["status"] == "head_exceeds_requested_crop"
    assert result["crop_box"] is None


def test_gate_rejects_when_face_is_unavailable(fake_face):
    image, _ = _subject((432, 576), hair_half=90, face_half=70)
    fake_face["face"] = None
    assert plan_school_id_crop(image, SIZE)["crop_box"] is None


def test_clearance_constant_is_not_a_relaxed_threshold():
    """The gate compares against raw head extent; clearance only adds margin."""
    assert 0 < school_id_framing.HAIR_CLEARANCE < .1


def test_edge_contact_below_nose_is_reported_for_review(fake_face):
    """Hair already touching the canvas edge is flagged, not silently cropped."""
    image, face = _subject((432, 576), hair_half=150, face_half=68)
    rgba = np.asarray(image).copy()
    # Long hair spanning the full width between the nose and the chin, joined
    # to the body so it is one connected component as a real matte would be.
    nose_y = int(face.kps[2][1])
    chin = int(face.bbox[3])
    rgba[nose_y + 2:chin - 2, :] = 255
    fake_face["face"] = face
    result = plan_school_id_crop(Image.fromarray(rgba), SIZE)
    assert result["status"] == "framed"
    assert result["subject_meets_canvas_edge_below_nose"] is True
    assert result["below_nose_review_required"] is True


def test_clear_sides_do_not_raise_review(fake_face):
    image, face = _subject((432, 576), hair_half=120, face_half=68)
    fake_face["face"] = face
    result = plan_school_id_crop(image, SIZE)
    assert result["status"] == "framed"
    assert result["subject_meets_canvas_edge_below_nose"] is False


def test_framing_module_is_bound_by_the_admitted_application_bundle():
    """A change to final crop geometry must invalidate the runtime admission."""
    from pipelines.qwen_uniform_qualification import _APP_FILES

    assert "pipelines/school_id_framing.py" in _APP_FILES
