"""Frozen-replay and independent-anatomy regressions without model inference."""
from pathlib import Path
import sys
import unittest

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
from stabilize_v13_3_13_p2 import (
    FROZEN, PRESENCE, Ownership, prior_inputs, protect_anatomy, read, render,
    replay_owner, weights,
)


class P2AnatomyTests(unittest.TestCase):
    def scene(self):
        shape = (20, 24)
        blank = np.zeros(shape, bool)
        face = blank.copy()
        face[7:16, 8:17] = True
        scalp = blank.copy()
        scalp[3:7, 8:17] = True
        established = scalp.copy()
        established[6] = False
        rim = scalp & ~established
        source = np.full((*shape, 3), 30, np.uint8)
        source[face] = (180, 130, 100)
        skin_alpha = face.astype(np.uint8)*255
        cache = dict(
            source=source, source_rgb=source, garment_rgb=np.zeros_like(source),
            face=face, head_neck=face, hair=scalp, accessory=blank, schp=np.where(established,2,13),
            bisenet=np.where(scalp,17,1), matte=np.where(scalp | face,255,0).astype(np.uint8),
            skin_alpha=skin_alpha, joint_alpha=scalp.astype(np.uint8)*255,
            garment_alpha=np.zeros(shape, np.uint8),
        )
        baseline = Ownership(established, blank, blank, blank, blank)
        return cache, baseline, scalp, rim, blank

    def test_rejected_accessory_overlap_is_reassigned_to_independent_scalp(self):
        cache, baseline, _, rim, blank = self.scene()
        rejected = replay_owner(cache, baseline, blank)
        fixed, claimed = protect_anatomy(cache, baseline, rejected)
        self.assertTrue(claimed[rim].all())
        self.assertTrue(fixed.hair[rim].all())
        self.assertFalse(fixed.accessory[rim].any())

    def test_rejected_face_accessory_never_removes_skin_alpha(self):
        cache, baseline, _, _, blank = self.scene()
        face = cache["face"]
        owner = Ownership(baseline.hair, face, face, face, blank)
        fixed, _ = protect_anatomy(cache, baseline, owner)
        photograph, _ = render(cache, fixed)
        self.assertFalse(fixed.accessory[face].any())
        np.testing.assert_array_equal(photograph[0][face],cache["source"][face])

    def test_scalp_coverage_is_identical_with_or_without_accessory(self):
        cache, baseline, scalp, rim, blank = self.scene()
        a, _ = protect_anatomy(cache, baseline, replay_owner(cache, baseline, rim))
        b, _ = protect_anatomy(cache, baseline, replay_owner(cache, baseline, blank))
        np.testing.assert_array_equal(render(cache,a)[0][0][scalp],render(cache,b)[0][0][scalp])

    def test_no_bow_keeps_genuine_hair_and_no_accessory(self):
        cache, baseline, scalp, _, blank = self.scene()
        fixed, _ = protect_anatomy(cache, baseline, replay_owner(cache, baseline, blank))
        self.assertTrue(fixed.hair[scalp].all())
        self.assertFalse(fixed.accessory.any())

    def test_protected_interior_has_no_white_canvas(self):
        cache, baseline, scalp, _, blank = self.scene()
        fixed, _ = protect_anatomy(cache, baseline, replay_owner(cache, baseline, blank))
        result, _ = render(cache, fixed)
        protected = cache["face"] | scalp
        self.assertFalse(np.any(weights(result)[...,3][protected] > .5))
        self.assertFalse(np.any((result[0][protected] == 211).all(axis=1)))

    @unittest.skipUnless((FROZEN / "shared_inputs.npz").exists(), "local frozen PA_04 cache unavailable")
    def test_p0_exact_cached_rgb_and_alpha(self):
        cases, baseline = prior_inputs()
        cache = cases["PA_04"][0]
        mask = read(PRESENCE/"PA_04/P0_mask.png")>0
        result, _ = render(cache, replay_owner(cache,baseline,mask))
        np.testing.assert_array_equal(result[0],read(PRESENCE/"P0_frozen_S2_composite.png"))
        from stabilize_v13_3_13_p2 import accessory_benchmark
        for suffix, alpha in zip(("garment_alpha","skin_alpha","joint_alpha"),result[1:]):
            np.testing.assert_array_equal(alpha,read(accessory_benchmark.OUT/f"S2_{suffix}.png"))
