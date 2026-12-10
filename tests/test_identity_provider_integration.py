"""Regression tests for admitted YuNet/SFace identity provider integration."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from pipelines.photo_restoration import _get_insight_app
from pipelines.uniform_review import check_uniform_identity


def test_insightface_stub_remains_blocked():
    with pytest.raises(RuntimeError, match="COMMERCIAL_LICENSE_BLOCKED"):
        _get_insight_app()


def test_qwen_edit_pipeline_has_no_undefined_person_faces():
    text = Path("pipelines/qwen_edit_pipeline.py").read_text(encoding="utf-8")
    assert "person_faces" not in text


def test_uniform_review_uses_admitted_face_app():
    text = Path("pipelines/uniform_review.py").read_text(encoding="utf-8")
    assert "from pipelines.phase2_planner import get_admitted_face_app" in text
    assert "from pipelines.photo_restoration import _get_insight_app" not in text


def test_check_uniform_identity_rejects_blank_images():
    blank = Image.fromarray(np.full((256, 256, 3), 255, dtype=np.uint8))
    res = check_uniform_identity(blank, blank)
    assert res["accepted"] is False
    assert res.get("source_face_count", 0) == 0


def test_check_uniform_identity_on_recovered_pa11_decoder():
    src_path = Path("test_dataset/extra_images/blue_bg_boy.png")
    dec_path = Path("outputs/debug/benchmark_immutable_pa11_decoder_unmodified.png")
    if not (src_path.exists() and dec_path.exists()):
        pytest.skip("PA_11 source or recovered decoder not present")
    res = check_uniform_identity(
        Image.open(src_path).convert("RGB"),
        Image.open(dec_path).convert("RGB"),
    )
    assert res["accepted"] is True
    assert res["similarity"] >= 0.7
    assert res["geometry_rmse"] <= 0.055
