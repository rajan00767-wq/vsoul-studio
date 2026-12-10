"""Permanent negative regression test for defective uniform candidate rejection."""

from pathlib import Path

import numpy as np
from PIL import Image

from pipelines.uniform_review import validate_uniform_candidate_quality


def test_defective_candidate_with_dark_facial_marks_and_uneven_bg_is_rejected():
    src_path = Path("test_dataset/extra_images/blue_bg_boy.png")
    src = Image.open(src_path).convert("RGB")
    # Simulate a defective candidate with uneven background and artificial black cheek marks
    arr = np.asarray(src.resize((800, 1024)), dtype=np.uint8).copy()
    arr[:, :200] = (4, 150, 220)  # uneven background patch
    arr[400:520, 300:500] = (0, 0, 0)  # artificial black marks on face
    cand = Image.fromarray(arr)

    res = validate_uniform_candidate_quality(src, cand)
    assert res["classification"] == "AUTOMATIC_REJECTION"
    assert res["accepted"] is False
    assert len(res["reasons"]) >= 1
