"""V13.3.13 §3 — deterministic conservation tests for candidate partitioning.

The directive requires proof that every pixel entering partitioning is assigned
exactly once or explicitly rejected by a documented stage, and that output
subregions do not overlap. These are the regression guards for that property.
"""
import unittest

import cv2
import numpy as np

from pipelines.uniform_swap.candidate_partitioning import (
    MIN_SPLIT_AREA,
    partition_candidates,
    partition_component,
)

H, W = 320, 320


def _two_objects_touching():
    """An ornament lying ON a patterned field — one connected component.

    Mirrors the real PA_04 geometry: the ornament is painted OVER the field so
    there is a genuine colour boundary at its outline, which is the evidence
    partitioning is meant to use. An earlier version drew the shapes as
    overlapping regions of the same pattern, which produced no boundary at the
    junction and so was not a test of splitting at all.
    """
    rgb = np.full((H, W, 3), (60, 70, 120), np.uint8)
    for y in range(0, H, 18):
        rgb[y:y + 8] = (190, 198, 226)
    mask = np.zeros((H, W), np.uint8)
    cv2.rectangle(mask, (60, 100), (290, 210), 255, -1)
    # Ornament drawn on top: distinct colour, distinct outline.
    cv2.circle(rgb, (110, 155), 44, (235, 110, 150), -1)
    cv2.circle(mask, (110, 155), 44, 255, -1)
    return rgb, mask > 0


class ConservationTests(unittest.TestCase):
    def test_subregions_do_not_overlap(self):
        rgb, cand = _two_objects_touching()
        subs, _ = partition_candidates(rgb, cand, min_component_area=60)
        acc = np.zeros(cand.shape, np.int32)
        for s in subs:
            acc += s.mask.astype(np.int32)
        self.assertEqual(int((acc > 1).sum()), 0, "subregions overlap")

    def test_every_entering_pixel_is_assigned_exactly_once(self):
        rgb, cand = _two_objects_touching()
        n, labels, stats, _ = cv2.connectedComponentsWithStats(cand.astype(np.uint8))
        entering = np.zeros(cand.shape, bool)
        for i in range(1, n):
            if int(stats[i, cv2.CC_STAT_AREA]) >= 60:
                entering |= labels == i

        subs, diag = partition_candidates(rgb, cand, min_component_area=60)
        assigned = np.zeros(cand.shape, bool)
        for s in subs:
            assigned |= s.mask

        self.assertEqual(int((entering & ~assigned).sum()), 0,
                         "entering pixels went missing")
        self.assertEqual(int((assigned & ~entering).sum()), 0,
                         "partitioning invented pixels")
        self.assertEqual(diag["pixels_out"], int(entering.sum()))

    def test_excluded_pixels_are_only_below_min_size(self):
        """The input/output gap must be exactly the documented size filter."""
        rgb, cand = _two_objects_touching()
        # Add specks below the 60px threshold.
        for cx in (20, 40, 60):
            cv2.circle(cand.astype(np.uint8), (cx, 300), 2, 255, -1)
        cand = cand.copy()
        cand[300:303, 20:23] = True

        n, labels, stats, _ = cv2.connectedComponentsWithStats(cand.astype(np.uint8))
        small = sum(int(stats[i, cv2.CC_STAT_AREA]) for i in range(1, n)
                    if int(stats[i, cv2.CC_STAT_AREA]) < 60)
        subs, diag = partition_candidates(rgb, cand, min_component_area=60)
        self.assertEqual(diag["pixels_in"] - diag["pixels_out"], small,
                         "gap is not explained by the minimum-size filter alone")

    def test_homogeneous_component_is_returned_unchanged(self):
        """Partitioning may refine but must never fragment a plain object."""
        rgb = np.full((H, W, 3), (120, 120, 120), np.uint8)
        cv2.circle(rgb, (160, 160), 70, (200, 90, 90), -1)
        comp = np.zeros((H, W), np.uint8)
        cv2.circle(comp, (160, 160), 70, 255, -1)
        pieces = partition_component(rgb, comp > 0, 1)
        self.assertEqual(len(pieces), 1)
        self.assertFalse(pieces[0].was_split)
        self.assertEqual(int(pieces[0].mask.sum()), int((comp > 0).sum()))

    def test_small_component_is_never_split(self):
        rgb = np.full((H, W, 3), (100, 100, 100), np.uint8)
        comp = np.zeros((H, W), np.uint8)
        cv2.circle(comp, (60, 60), 12, 255, -1)
        self.assertLess(int((comp > 0).sum()), MIN_SPLIT_AREA)
        pieces = partition_component(rgb, comp > 0, 1)
        self.assertEqual(len(pieces), 1)
        self.assertFalse(pieces[0].was_split)

    def test_partitioning_is_deterministic(self):
        rgb, cand = _two_objects_touching()
        a, _ = partition_candidates(rgb, cand, min_component_area=60)
        b, _ = partition_candidates(rgb, cand, min_component_area=60)
        self.assertEqual(len(a), len(b))
        for x, y in zip(a, b):
            self.assertTrue(np.array_equal(x.mask, y.mask))

    def test_touching_objects_do_separate(self):
        """The capability the whole stage exists for."""
        rgb, cand = _two_objects_touching()
        subs, diag = partition_candidates(rgb, cand, min_component_area=60)
        self.assertGreater(diag["components_split"], 0,
                           "two touching objects were not separated")


if __name__ == "__main__":
    unittest.main()
