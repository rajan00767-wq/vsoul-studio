import numpy as np

from pipelines.uniform_swap.pixel_garment_edit import garment_edit


def test_pixel_contract_preserves_protected_pixels_and_rejects_disconnected_skin():
    shape = (7, 7)
    source = np.zeros((*shape, 3), np.uint8)
    proposal = np.full_like(source, 255)
    cloth = np.zeros(shape, bool)
    cloth[3:, :] = True
    neck = np.zeros(shape, bool)
    neck[2, 2:4] = True
    target_cloth = cloth.copy()
    target_cloth[3, 2:4] = False
    target_cloth[6, 6] = False
    target_neck = neck.copy()
    target_neck[3, 2:4] = True
    target_neck[6, 6] = True
    protected = np.zeros(shape, bool)
    protected[3, 2] = True
    edited, masks = garment_edit(source, proposal, cloth, neck, protected,
                                  np.zeros(shape, bool), target_cloth, target_neck)
    assert edited[3, 2, 0] == 0
    assert edited[3, 3, 0] == 255
    assert edited[6, 6, 0] == 0
    assert masks["unresolved_cloth"][6, 6]
    assert np.array_equal(edited[~masks["editable"]], source[~masks["editable"]])
