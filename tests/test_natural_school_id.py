import numpy as np
import pytest
from PIL import Image
from types import SimpleNamespace

from pipelines import phase2_planner
from pipelines.qwen_studio_admission import require_studio_uniform_admission
from pipelines.school_id_framing import plan_school_id_crop


@pytest.mark.parametrize("crown", [0, 14])
def test_school_id_distinguishes_clipped_and_intact_crowns(monkeypatch, crown):
    rgba = np.zeros((200, 150, 4), dtype=np.uint8)
    rgba[crown:, 20:130] = (30, 40, 50, 255)
    face = SimpleNamespace(
        bbox=np.array([40, 48, 110, 115]),
        kps=np.array([[60, 68], [90, 68], [75, 85], [65, 100], [85, 100]]),
    )
    monkeypatch.setattr(phase2_planner, "get_admitted_face_app", lambda: SimpleNamespace(get=lambda _: [face]))
    result = plan_school_id_crop(Image.fromarray(rgba), (600, 800))
    if crown == 0:
        assert result == {"status": "crown_intersects_source_boundary", "crop_box": None, "crown_y": 0}
    else:
        assert result["status"] == "framed"
        assert result["headroom"] == pytest.approx(0.06, abs=0.005)
        assert result["eye_x_ratio"] == pytest.approx(0.5, abs=0.005)


def test_reference_crop_never_extends_back_up_into_the_face(monkeypatch, tmp_path):
    detector = tmp_path / "yunet.onnx"
    detector.touch()
    monkeypatch.setattr(phase2_planner, "_YUNET_PATH", detector)
    monkeypatch.setattr(phase2_planner, "_SFACE_PATH", detector)
    monkeypatch.setattr(
        phase2_planner, "classify_uniform_reference",
        lambda _: {"ref_class": "PERSON_WEARING_UNIFORM", "bbox": [10, 20, 60, 90]},
    )
    with pytest.raises(RuntimeError, match="insufficient garment below face"):
        phase2_planner.extract_uniform_garment_only(np.zeros((110, 80, 3), dtype=np.uint8))


def test_missing_commercial_review_fails_closed(monkeypatch, tmp_path):
    from pipelines import qwen_studio_admission
    monkeypatch.setattr(qwen_studio_admission, "_REVIEW", tmp_path / "absent.json")
    with pytest.raises(RuntimeError, match="COMMERCIAL_RELEASE_BLOCKED"):
        require_studio_uniform_admission()


def test_uniform_abstains_before_qwen_on_reported_extraction_failure(monkeypatch):
    from pipelines import qwen_studio_admission
    from pipelines.qwen_studio_background import run_studio_uniform

    reference = Image.new("RGB", (60, 90))
    monkeypatch.setattr(
        phase2_planner, "extract_uniform_garment_only",
        lambda rgb: (rgb, {"ref_class": "PERSON_WEARING_UNIFORM", "extracted": False}),
    )

    def admission_must_not_run():
        pytest.fail("failed extraction reached model admission")

    monkeypatch.setattr(qwen_studio_admission, "require_studio_uniform_admission", admission_must_not_run)
    with pytest.raises(RuntimeError, match="garment extraction failed"):
        run_studio_uniform(
            reference, reference, job_id="extraction-failure", background="white",
            collar_type="MANDARIN", size=(600, 800), progress_callback=None,
        )
