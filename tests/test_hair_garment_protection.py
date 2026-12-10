"""Regression tests for hair, braid, and accessory protection during garment mask preparation."""

from pathlib import Path
import numpy as np
import pytest

from pipelines.uniform_review import compute_editable_garment_mask


@pytest.mark.parametrize(
    "case_name",
    [
        "short_hair",
        "long_loose_hair",
        "single_side_braid",
        "double_braids",
        "ponytail",
        "chest_overlapping_hair",
        "disconnected_hair_component",
    ],
)
def test_protected_hair_and_accessories_excluded_from_editable_garment(case_name):
    garment = np.zeros((128, 128), dtype=bool)
    garment[64:120, 24:104] = True  # upper-chest garment region

    hair = np.zeros((128, 128), dtype=bool)
    hair[10:64, 32:96] = True  # scalp hair
    if case_name in {"single_side_braid", "chest_overlapping_hair", "disconnected_hair_component"}:
        hair[70:115, 72:88] = True  # disconnected/chest-overlapping braid on viewer's right
    elif case_name == "double_braids":
        hair[70:115, 34:48] = True
        hair[70:115, 80:94] = True
    elif case_name in {"long_loose_hair", "ponytail"}:
        hair[64:105, 30:50] = True

    accessories = np.zeros((128, 128), dtype=bool)
    accessories[55:68, 28:34] = True  # left earring
    accessories[55:68, 94:100] = True  # right earring
    accessories[92:102, 74:86] = True  # floral bow on braid

    editable = compute_editable_garment_mask(garment, hair, accessories)
    assert not np.any(editable & hair), f"{case_name}: hair pixels leaked into editable garment"
    assert not np.any(editable & accessories), f"{case_name}: accessory pixels leaked into editable garment"


def test_qwen_edit_pipeline_wires_compute_editable_garment_mask():
    text = Path("pipelines/qwen_edit_pipeline.py").read_text(encoding="utf-8")
    assert "edit_region = compute_editable_garment_mask(" in text
