import numpy as np

from pipelines.uniform_swap.config import UniformSwapConfig
from pipelines.uniform_swap.source_first_transfer import fit_collar, transfer


def test_target_warp_holes_do_not_delete_source_face_or_hair():
    source = np.full((32, 32, 3), 190, np.uint8)
    target = np.full_like(source, 100)
    matte = np.full(source.shape[:2], 250, np.uint8)
    face = np.zeros_like(matte, dtype=bool)
    face[3:15, 6:18] = True
    hair = np.zeros_like(face)
    hair[4:20, 18:28] = True
    no_mask = np.zeros_like(face)
    result = transfer(source, target, matte, face, no_mask, hair, no_mask, matte,
                      no_mask, matte, no_mask, 15, 24, np.zeros_like(source))
    np.testing.assert_array_equal(result["flat"][8, 10], source[8, 10])
    assert result["alpha"][8, 21] == 250
    assert result["alpha"][22, 21] == 0
    assert not UniformSwapConfig().v13_3_16_source_first


def test_collar_fit_requires_paired_supported_neck_rows():
    rgb = np.zeros((60, 60, 3), np.uint8)
    neck = np.zeros(rgb.shape[:2], bool)
    source = neck.copy()
    source[20:45, 20:36] = True
    neck[20:45, 16:32] = True
    matte = np.full(neck.shape, 255, np.uint8)
    result, geometry = fit_collar(rgb, matte, neck, matte, matte > 0, source, 20, 40)
    assert geometry["applied"]
    assert 0 < geometry["shift_px"] <= 2.4
    assert result[2].dtype == bool
    _, insufficient = fit_collar(rgb, matte, neck, matte, matte == 0, source, 20, 40)
    assert not insufficient["applied"]


def test_collar_transition_does_not_require_exact_target_alpha_255():
    source = np.full((80, 80, 3), 150, np.uint8)
    target = np.full_like(source, 145)
    matte = np.full(source.shape[:2], 254, np.uint8)
    neck = np.zeros_like(matte, dtype=bool)
    neck[20:51, 28:52] = True
    target_neck = np.zeros_like(neck)
    target_neck[20:59, 28:52] = True
    fabric = np.zeros_like(matte)
    fabric[59:, 26:54] = 255
    empty = np.zeros_like(neck)
    result = transfer(source, target, matte, empty, neck, empty, empty, fabric, target_neck,
                      matte, matte > 0, 21, 45, np.zeros_like(source), adaptive=True)
    assert np.count_nonzero(result["transition"]) > 0
    np.testing.assert_array_equal(result["alpha"][neck], matte[neck])
    assert result["target_skin_alpha"][54, 40] == 254


def test_garment_fragment_rule_preserves_hair_attached_and_contested_components():
    from pipelines.uniform_swap.source_first_transfer import separated_garment_fragments

    accessory = np.zeros((20, 20), bool)
    accessory[2:4, 3:6] = True
    accessory[9:11, 3:6] = True
    accessory[15:17, 3:6] = True
    hair = np.zeros_like(accessory)
    hair[8, 3] = True
    schp = np.full(accessory.shape, 5, np.uint8)
    bisenet = np.full(accessory.shape, 16, np.uint8)
    bisenet[15, 3] = 0
    rejected = separated_garment_fragments(accessory, hair, schp, bisenet, 40)
    assert rejected.sum() == 6
    assert np.all(rejected[2:4, 3:6])
