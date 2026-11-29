import numpy as np

from pipelines.uniform_swap.hybrid_protection import conservative_regions, expand, restore_native_boundary


def test_full_token_ownership_without_fractional_neck_protection():
    face = np.ones((32, 48), bool)
    empty = np.zeros_like(face)
    cloth = empty.copy()
    neck = empty.copy()
    uncertain = empty.copy()
    cloth[3, 17] = True
    neck[18, 5] = True
    uncertain[25, 37] = True
    _, _, editable, weight = conservative_regions(
        face, empty, empty, neck, cloth, uncertain, empty, face,
    )
    np.testing.assert_array_equal(weight, [[1, 0, 1], [0, 1, 0]])
    assert not (expand(weight).astype(bool) & editable).any()


def test_native_restoration_never_changes_blocked_or_held_pixels():
    alpha = np.full((2, 4), 255, np.uint8)
    source = np.full((2, 4, 3), 80, np.uint8)
    generated = np.full_like(source, 95)
    head = alpha > 0
    held = np.zeros_like(head)
    held[0, 0] = True
    blocked = np.zeros_like(head)
    blocked[:, 2] = True
    alpha[:, 3] = 128
    result, layer_alpha, _ = restore_native_boundary(
        source, generated, alpha, head, head, ~head, blocked, held, np.full(3, 180),
    )
    assert np.all(result[held | blocked] == generated[held | blocked])
    assert not layer_alpha[held | blocked].any()
    assert np.all(result[:, 1] == source[:, 1])
    assert np.all(layer_alpha[:, 3] == 128)


def test_native_restoration_abstains_when_retained_head_disagrees():
    alpha = np.full((2, 2), 255, np.uint8)
    source = np.zeros((2, 2, 3), np.uint8)
    generated = np.full_like(source, 180)
    full = alpha > 0
    blocked = ~full
    result, contribution, _ = restore_native_boundary(
        source, generated, alpha, full, full, blocked, blocked, full, None,
    )
    np.testing.assert_array_equal(result, generated)
    assert not contribution.any()
