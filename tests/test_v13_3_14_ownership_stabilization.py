import numpy as np

from pipelines.uniform_swap.config import UniformSwapConfig
from pipelines.uniform_swap.ownership_stabilization import classified_source_garment, supported_garment_transfer, supported_neckline


def test_only_corroborated_replaceable_cloth_is_withheld():
    schp = np.array([[5, 5, 2, 5, 5, 5]])
    bisenet = np.array([[16, 17, 16, 16, 16, 16]])
    replaceable = np.array([[1, 1, 1, 1, 1, 0]], dtype=bool)
    source_skin = np.array([[0, 0, 0, 1, 0, 0]], dtype=bool)
    accessories = np.array([[0, 0, 0, 0, 1, 0]], dtype=bool)
    withheld = classified_source_garment(schp, bisenet, replaceable, source_skin, accessories)
    np.testing.assert_array_equal(withheld, [[True, False, False, False, False, False]])
    assert not UniformSwapConfig().v13_3_14_ownership
    assert UniformSwapConfig.from_job_metadata({"v13_3_14_ownership": True}).v13_3_14_ownership
    assert not UniformSwapConfig.from_job_metadata({"v13_3_14_ownership": "true"}).v13_3_14_ownership


def test_registered_neck_underlay_preserves_fabric_jaw_hair_and_padding():
    shape = (50, 50)
    source = np.full((*shape, 3), [146, 96, 74], np.uint8)
    target = np.full((*shape, 3), [139, 90, 70], np.uint8)
    skin = np.zeros(shape, bool)
    skin[17:39, 11:37] = True
    skin[40:46, 40:47] = True  # Unsupported isolated component.
    authentic = np.zeros(shape, bool)
    authentic[16:29, 14:36] = True
    fabric = np.zeros(shape, bool)
    fabric[37:, :38] = True
    hair = np.zeros(shape, bool)
    hair[27:40, 11:13] = True
    valid = np.ones(shape, bool)
    valid[:, :15] = False
    matte = np.full(shape, 255, np.float32)
    matte[30, 30] = 224
    plate, alpha = supported_neckline(source, target, authentic, 22, skin, fabric, matte, hair, valid)

    assert alpha[35, 24] == 255
    np.testing.assert_array_equal(plate[35, 24], source[35, 24])
    assert alpha[30, 30] == 0
    assert not alpha[:22].any()
    assert not alpha[fabric | hair | ~valid].any()
    assert not alpha[40:46, 40:47].any()
    np.testing.assert_array_equal(plate[alpha == 0], target[alpha == 0])

    # A mismatched generated colour cannot be used to bridge the opening.
    bad = np.zeros_like(target)
    _, rejected = supported_neckline(source, bad, authentic, 22, skin, fabric, matte, hair, valid)
    assert not rejected.any()


def test_source_garment_transfer_requires_opaque_registered_fabric():
    cloth=np.array([[True, True, True, False]])
    joint=np.array([[180,180,0,180]],dtype=np.uint8)
    lower=np.array([[255,10,255,255]],dtype=np.uint8)
    transferred,uncertain=supported_garment_transfer(cloth,joint,lower)
    np.testing.assert_array_equal(transferred,[[True,False,False,False]])
    np.testing.assert_array_equal(uncertain,[[False,True,False,False]])
