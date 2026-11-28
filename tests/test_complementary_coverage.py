"""V13.3.13 §8 — guards for complementary coverage at compositor layer seams.

This is the one V13.3.13 change that touches the PRODUCTION compositor, so its
behaviour is pinned: it must close interior cracks between layers without
altering genuine silhouette edges or inventing coverage.
"""
import unittest

import numpy as np

from pipelines.uniform_swap.compositor import _apply_complementary_coverage


def _layers(h=64, w=64):
    return (np.zeros((h, w), np.uint8),) * 3


class ComplementaryCoverageTests(unittest.TestCase):
    def test_interior_seam_is_closed(self):
        """Garment and skin meet with a soft crack: background must not leak."""
        g = np.zeros((64, 64), np.uint8)
        s = np.zeros((64, 64), np.uint8)
        j = np.zeros((64, 64), np.uint8)
        g[:, :30] = 255
        s[:, 34:] = 255
        # Soft overlap in between, neither reaching opacity.
        g[:, 30:32] = 120
        s[:, 32:34] = 120

        g2, s2, j2, seam = _apply_complementary_coverage(g, s, j)
        self.assertGreater(seam, 0, "no seam detected")
        total = (g2.astype(float) + s2.astype(float) + j2.astype(float)) / 255.0
        crack = total[:, 30:34]
        self.assertGreater(float(crack.min()), 0.95,
                           f"crack still transparent: min total alpha {crack.min():.3f}")

    def test_genuine_silhouette_edge_is_untouched(self):
        """A lone soft edge against background is not a seam and must not grow."""
        g = np.zeros((64, 64), np.uint8)
        s = np.zeros((64, 64), np.uint8)
        j = np.zeros((64, 64), np.uint8)
        g[:, :30] = 255
        g[:, 30:34] = 90          # fading into background, nothing beyond
        before = g.copy()

        g2, _s2, _j2, _seam = _apply_complementary_coverage(g, s, j)
        # The outermost column of the fade has no solid neighbour beyond it.
        self.assertLessEqual(int(g2[:, 33].max()), int(before[:, 33].max()) + 1,
                             "silhouette edge was hardened")

    def test_fully_opaque_layers_are_unchanged(self):
        g = np.full((32, 32), 255, np.uint8)
        s, j = np.zeros((32, 32), np.uint8), np.zeros((32, 32), np.uint8)
        g2, s2, j2, seam = _apply_complementary_coverage(g, s, j)
        self.assertEqual(seam, 0)
        self.assertTrue(np.array_equal(g, g2))
        self.assertTrue(np.array_equal(s, s2))
        self.assertTrue(np.array_equal(j, j2))

    def test_empty_input_is_safe(self):
        g, s, j = _layers()
        g2, s2, j2, seam = _apply_complementary_coverage(g, s, j)
        self.assertEqual(seam, 0)
        self.assertEqual(int(g2.sum()) + int(s2.sum()) + int(j2.sum()), 0)

    def test_never_exceeds_opacity(self):
        rng = np.random.default_rng(13)
        g = rng.integers(0, 256, (48, 48), dtype=np.uint8)
        s = rng.integers(0, 256, (48, 48), dtype=np.uint8)
        j = rng.integers(0, 256, (48, 48), dtype=np.uint8)
        g2, s2, j2, _ = _apply_complementary_coverage(g, s, j)
        for a in (g2, s2, j2):
            self.assertLessEqual(int(a.max()), 255)
            self.assertGreaterEqual(int(a.min()), 0)

    def test_coverage_is_never_invented_from_nothing(self):
        """A pixel with zero coverage must stay at zero."""
        g = np.zeros((32, 32), np.uint8)
        s = np.zeros((32, 32), np.uint8)
        j = np.zeros((32, 32), np.uint8)
        g[:, :10] = 255
        s[:, 22:] = 255          # a wide genuine gap, not a crack
        g2, s2, j2, _ = _apply_complementary_coverage(g, s, j)
        gap_total = (g2[:, 13:19].astype(float) + s2[:, 13:19].astype(float)
                     + j2[:, 13:19].astype(float))
        self.assertEqual(float(gap_total.max()), 0.0,
                         "coverage invented across a genuine gap")

    def test_relative_layer_proportions_are_preserved(self):
        """Renormalisation must not change which layer dominates a pixel."""
        g = np.zeros((16, 16), np.uint8)
        s = np.zeros((16, 16), np.uint8)
        j = np.zeros((16, 16), np.uint8)
        g[:, :6] = 255
        s[:, 10:] = 255
        g[:, 6:8] = 180
        s[:, 8:10] = 60
        g2, s2, _j2, _ = _apply_complementary_coverage(g, s, j)
        # Where garment led before, it still leads.
        self.assertGreater(int(g2[8, 6]), int(s2[8, 6]))


if __name__ == "__main__":
    unittest.main()
