"""Synthetic resolver inputs isolate ownership from segmentation errors."""
from unittest import TestCase

import cv2
import numpy as np

from pipelines.uniform_swap.experimental_hair_ownership import (
    Ownership, _stabilize_joint, apply_ownership_alpha,
)


class JointOwnershipTests(TestCase):
    def staged_case(self):
        shape = (46, 68)
        blank = np.zeros(shape, bool)
        rgb = np.full((*shape, 3), (225, 105, 148), np.uint8)
        # The garment and bow share their palette, with a distinct woven
        # boundary and a connected dress pattern outside the source claims.
        rgb[:, 34:37] = (72, 37, 79)
        rgb[::4, 37:] = (188, 59, 122)
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        core = blank.copy()
        core[21:26, 10:14] = True
        core[23, 14:28] = True  # fine strand through a ribbon opening
        accessory = blank.copy()
        accessory[14:32, 15:26] = True
        accessory[22:25, 23:26] = False
        legacy = accessory.copy()
        legacy[16:21, 25:31] = True
        hair = core.copy()
        hair[16:21, 25:32] = True   # genuine ribbon misclassified as hair
        hair[16:21, 38:44] = True   # dress claimed as hair before D
        outside = blank.copy()
        outside[:, 37:] = True
        outside[hair] = False
        rejected_skin = blank.copy()
        rejected_skin[17:19, 27:29] = True
        d_accessory = accessory.copy()
        d_accessory[16:21, 38:44] = True
        d_hair = hair & ~(d_accessory | rejected_skin)
        d = Ownership(d_hair, d_accessory, rejected_skin, blank.copy(), blank.copy())
        args = dict(lab=lab, hair=hair, accessory=accessory, legacy_accessory=legacy,
                    core=core, hair_like=core, hard_skin=blank, garment_proposal=blank,
                    outside_cloth=outside, subject=~blank, face=blank, near_skin=blank, skin_like=blank, supported_cloth=outside | d_accessory & hair)
        return d, args

    def test_safeguard_does_not_transfer_dress_to_hair_or_accessory(self):
        d, kwargs = self.staged_case()
        result = _stabilize_joint(d, **kwargs, safeguard_transfer=True, recover_accessory=False)
        self.assertFalse(result.accessory[18, 40])
        self.assertFalse(result.hair[18, 40])

    def test_ribbon_hair_claim_and_skin_rejection_resolved_with_accessory_evidence(self):
        d, kwargs = self.staged_case()
        result = _stabilize_joint(d, **kwargs, safeguard_transfer=True, recover_accessory=True)
        self.assertTrue(result.accessory[17, 29])
        self.assertFalse(result.hair[17, 29])
        self.assertTrue(result.accessory[17, 28])
        self.assertFalse(result.reject_skin[17, 28])

    def test_uncertain_boundary_preserves_fine_hair_and_ribbon_gaps(self):
        d, kwargs = self.staged_case()
        result = _stabilize_joint(d, **kwargs, safeguard_transfer=True, recover_accessory=True)
        self.assertTrue(result.hair[23, 24])
        self.assertFalse(result.accessory[23, 24])
        self.assertFalse(result.accessory[22, 25])
        self.assertFalse(result.hair[22, 25])

    def test_enclosed_foreground_needs_ribbon_support_and_excludes_hair(self):
        d, kwargs = self.staged_case()
        for point in ((17, 19), (28, 19)):
            kwargs["accessory"][point] = False
            d.accessory[point] = False
        kwargs["hair_like"] = kwargs["hair_like"].copy()
        kwargs["hair_like"][28, 19] = True
        result = _stabilize_joint(d, **kwargs, safeguard_transfer=True, recover_accessory=True)
        self.assertTrue(result.accessory[17, 19])
        self.assertFalse(result.accessory[28, 19])

    def test_hard_skin_is_not_recovered_and_garment_cannot_return_via_skin(self):
        d, kwargs = self.staged_case()
        kwargs["hard_skin"] = d.reject_skin.copy()
        result = _stabilize_joint(d, **kwargs, safeguard_transfer=True, recover_accessory=True)
        self.assertFalse(result.accessory[17, 28])
        self.assertTrue(result.reject_skin[17, 28])
        mask = kwargs["hair"] | kwargs["accessory"]
        opaque = np.full(mask.shape, 255, np.uint8)
        empty = np.zeros_like(mask)
        skin, joint = apply_ownership_alpha(result, opaque, empty, mask, opaque, opaque,
                                           mode="D", block_garment_skin=True)
        self.assertTrue(result.garment[18, 40])
        self.assertEqual((skin[18, 40], joint[18, 40]), (0, 0))
