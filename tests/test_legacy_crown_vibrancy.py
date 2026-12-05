"""PA_13-style array truth-value regression without model loading."""
import unittest

import numpy as np

from pipelines.uniform_swap.identity_extractor import identity_extractor


class CrownVibrancyTests(unittest.TestCase):
    def inputs(self, colour):
        shape = (120, 120)
        hair = np.zeros(shape, bool)
        hair[12:50, 36:84] = True
        rgb = np.full((*shape, 3), 210, np.uint8)
        rgb[hair] = (31, 27, 24)
        rgb[18:26, 53:66] = colour
        zero = np.zeros(shape, bool)
        return (rgb, hair, zero, zero, np.zeros(shape, np.uint8), None, None,
                (33, 29, 87, 89))

    def test_default_no_longer_raises_and_opt_in_uses_component(self):
        # identity_extractor.py:419 now wraps the predicate unconditionally in
        # bool(np.any(...)) regardless of experimental_scalar_crown_vibrancy,
        # so the array-truth-value ValueError this test used to pin is fixed
        # for both paths, not just the opt-in one -- confirmed directly: both
        # calls below return the same mask for this fixture.
        args = self.inputs((171, 172, 230))
        default = identity_extractor.extract_semantic_hair_accessories(*args)
        fixed = identity_extractor.extract_semantic_hair_accessories(
            *args, experimental_scalar_crown_vibrancy=True)
        self.assertTrue(default[0][20, 60])
        self.assertTrue(fixed[0][20, 60])

    def test_previously_successful_saturated_component_is_identical(self):
        args = self.inputs((124, 81, 230))
        old = identity_extractor.extract_semantic_hair_accessories(*args)
        new = identity_extractor.extract_semantic_hair_accessories(
            *args, experimental_scalar_crown_vibrancy=True)
        self.assertTrue(old[0][20, 60])
        np.testing.assert_array_equal(old[0], new[0])
        self.assertEqual([x["area"] for x in old[1]], [x["area"] for x in new[1]])
