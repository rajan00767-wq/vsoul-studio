import numpy as np

from pipelines.uniform_swap.foreground_stabilization import align_skin_overlap, compose_foreground


def test_foreground_keeps_background_out_of_reusable_rgba():
    lower = (np.array([[[200, 0, 0], [240, 150, 100]]], np.uint8), np.array([[128, 255]], np.uint8))
    top = (np.array([[[0, 0, 200], [0, 0, 0]]], np.uint8), np.array([[128, 0]], np.uint8))
    flat, straight, alpha = compose_foreground((lower, top), np.full((1, 2, 3), 255, np.uint8))
    np.testing.assert_array_equal(alpha, [[192, 255]])
    np.testing.assert_array_equal(straight, [[[66, 0, 134], [240, 150, 100]]])
    np.testing.assert_array_equal(flat, [[[113, 63, 164], [240, 150, 100]]])


def test_skin_alignment_protects_face_and_unbacked_alpha():
    target = np.full((48, 48, 3), 100, np.uint8)
    source = target + 18
    source_alpha = np.zeros((48, 48), np.uint8)
    source_alpha[:27] = 255
    underlay = np.full_like(source_alpha, 255)
    underlay[:, :8] = 224
    face = np.zeros_like(source_alpha, dtype=bool)
    face[:15] = True
    neck = ~face
    adjusted, alpha, overlap, transition, _ = align_skin_overlap(
        source, target, target, underlay, source_alpha, face, neck, 100,
    )
    assert overlap[22, 24]
    np.testing.assert_array_equal(adjusted[22, 24], source[22, 24])
    np.testing.assert_array_equal(alpha[face], source_alpha[face])
    np.testing.assert_array_equal(alpha[:, :8], source_alpha[:, :8])
    assert transition[26, 24] > 0

def test_opaque_contact_leaves_partially_transparent_hair_unchanged():
    from pipelines.uniform_swap.foreground_stabilization import match_opaque_source_contact

    skin_alpha = np.array([[130, 130, 0, 130]], np.uint8)
    hair_alpha = np.array([[125, 125, 125, 125]], np.uint8)
    matte = np.array([[255, 230, 255, 255]], np.uint8)
    support = np.array([[True, True, True, False]])
    result, contact = match_opaque_source_contact(skin_alpha, hair_alpha, matte, support, support)
    np.testing.assert_array_equal(result, [[255, 125, 125, 125]])
    np.testing.assert_array_equal(contact, [[True, False, False, False]])
