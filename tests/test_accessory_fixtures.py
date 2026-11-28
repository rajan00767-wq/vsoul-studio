"""Sanity checks on the V13.3.13 accessory fixtures themselves.

A fixture suite that is silently malformed would make every later measurement
meaningless, so the fixtures are validated before anything is measured against
them.
"""
import unittest

import numpy as np

from pipelines.uniform_swap.mask_perturbation import apply_suite, iou, standard_suite
from tests.fixtures_accessory import NEGATIVES, POSITIVES, all_fixtures


class FixtureIntegrityTests(unittest.TestCase):
    def test_suite_covers_the_spec_cases(self):
        self.assertGreaterEqual(len(POSITIVES), 6, "spec §7 lists 6 positive cases")
        self.assertGreaterEqual(len(NEGATIVES), 6, "spec §7 lists 6 negative cases")

    def test_positives_have_truth_negatives_have_none(self):
        for f in all_fixtures():
            if f.kind == "positive":
                self.assertGreater(int(f.accessory_truth.sum()), 200,
                                   f"{f.name}: positive has too little accessory truth")
            else:
                self.assertEqual(int(f.accessory_truth.sum()), 0,
                                 f"{f.name}: negative must have zero accessory truth")

    def test_truth_never_overlaps_forbidden(self):
        """Ground truth must be self-consistent, or precision is unmeasurable."""
        for f in all_fixtures():
            overlap = int((f.accessory_truth & f.forbidden).sum())
            self.assertEqual(overlap, 0, f"{f.name}: truth overlaps forbidden by {overlap}px")

    def test_negatives_have_garment_adjacent_to_hair(self):
        """Each negative must actually pose the contamination risk it claims."""
        import cv2
        for f in (g() for g in NEGATIVES):
            hair_dil = cv2.dilate(f.hair_mask.astype(np.uint8),
                                  np.ones((9, 9), np.uint8), iterations=1) > 0
            contact = int((hair_dil & f.garment_mask).sum())
            self.assertGreater(contact, 50,
                               f"{f.name}: garment does not touch hair, so it tests nothing")

    def test_shapes_and_dtypes_are_consistent(self):
        for f in all_fixtures():
            h, w = f.rgb.shape[:2]
            self.assertEqual(f.rgb.dtype, np.uint8)
            for name in ("hair_mask", "garment_mask", "face_mask", "accessory_truth", "forbidden"):
                m = getattr(f, name)
                self.assertEqual(m.shape, (h, w), f"{f.name}.{name} shape")
                self.assertEqual(m.dtype, np.bool_, f"{f.name}.{name} dtype")

    def test_face_geometry_is_derivable(self):
        for f in all_fixtures():
            cx, cy = f.face_center
            self.assertTrue(0 < cx < f.rgb.shape[1], f.name)
            self.assertTrue(0 < cy < f.rgb.shape[0], f.name)
            self.assertGreater(f.face_height, 10, f.name)


class PerturbationTests(unittest.TestCase):
    def test_suite_is_deterministic(self):
        f = POSITIVES[0]()
        a = apply_suite(f.hair_mask, seed=99)
        b = apply_suite(f.hair_mask, seed=99)
        for k in a:
            self.assertTrue(np.array_equal(a[k], b[k]), f"{k} is not reproducible")

    def test_different_seeds_differ_for_random_perturbations(self):
        f = POSITIVES[0]()
        a = apply_suite(f.hair_mask, seed=1)
        b = apply_suite(f.hair_mask, seed=2)
        self.assertFalse(np.array_equal(a["dropout_12x24px"], b["dropout_12x24px"]))
        # Deterministic ones must not depend on the seed at all.
        self.assertTrue(np.array_equal(a["erode_4px"], b["erode_4px"]))

    def test_identity_is_a_true_control(self):
        f = POSITIVES[0]()
        out = apply_suite(f.hair_mask)
        self.assertTrue(np.array_equal(out["identity"], f.hair_mask))

    def test_perturbations_actually_perturb(self):
        f = POSITIVES[0]()
        out = apply_suite(f.hair_mask)
        for name, m in out.items():
            if name == "identity":
                continue
            self.assertLess(iou(f.hair_mask, m), 0.999,
                            f"{name} left the mask unchanged — it tests nothing")

    def test_perturbations_are_plausible_not_destructive(self):
        """A perturbation that destroys the mask would test nothing useful."""
        f = POSITIVES[0]()
        out = apply_suite(f.hair_mask)
        for name, m in out.items():
            self.assertGreater(int(m.sum()), 0.25 * int(f.hair_mask.sum()),
                               f"{name} destroyed the hair mask")

    def test_suite_names_are_unique(self):
        names = [p.name for p in standard_suite()]
        self.assertEqual(len(names), len(set(names)))


if __name__ == "__main__":
    unittest.main()
