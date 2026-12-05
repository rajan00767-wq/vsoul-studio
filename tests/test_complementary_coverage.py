"""V13.3.13 §3-§4 — guards for complementary coverage at compositor layer seams.

Tests the EFFECTIVE Porter-Duff opacity, not the alpha sum. A sum of 1.0 does
not imply opacity of 1.0: with alphas 0.40/0.35/0.25 the sum is exactly 1.0
while the true background weight is (0.60)(0.65)(0.75) = 0.2925, so 29% of the
background still shows. The first implementation normalised the sum and was
therefore a no-op on exactly the pixels that needed fixing.

Also verifies production isolation: with the feature flag off, output must be
byte-identical to the inputs.
"""
import unittest

import numpy as np

from pipelines.uniform_swap.compositor import (
    ENABLE_COMPLEMENTARY_COVERAGE,
    _apply_complementary_coverage,
    _blend_straight_rgba,
)

BG = (211, 211, 211)


def bg_weight(ga, sa, ja):
    """True Porter-Duff background survival weight."""
    return (1.0 - ga) * (1.0 - sa) * (1.0 - ja)


def seam_patch(ga, sa, ja, n=21):
    """A soft centre pixel surrounded by solid coverage: an interior seam."""
    G = np.full((n, n), 255, np.uint8)
    S = np.zeros((n, n), np.uint8)
    J = np.zeros((n, n), np.uint8)
    c = n // 2
    for arr, v in ((G, ga), (S, sa), (J, ja)):
        arr[c - 1:c + 2, c - 1:c + 2] = int(round(v * 255))
    return G, S, J, c


class ProductionIsolationTests(unittest.TestCase):
    """§2 — the correction must be invisible when disabled."""

    def test_default_flag_is_enabled(self):
        # Enabled for production per explicit user authorization
        # (2026-12-05): CLASS_E_FIXTURE_TRIAGE.md Round N+3 confirmed on real
        # production-acceptance data (PA_13/14) that the seam this function
        # closes was tripping jaw_to_neck_continuity on 6 of 7 affected
        # cases, with no regression on the disabled-path/parity guards
        # below (those still verify correctness independent of the default).
        self.assertTrue(ENABLE_COMPLEMENTARY_COVERAGE,
                        "production default was enabled 2026-12-05; update this "
                        "test deliberately, not incidentally, if reverting")

    def test_disabled_path_is_byte_identical(self):
        G, S, J, _ = seam_patch(0.40, 0.35, 0.25)
        g2, s2, j2, seam = _apply_complementary_coverage(G, S, J, enabled=False)
        self.assertEqual(seam, 0)
        self.assertTrue(np.array_equal(G, g2))
        self.assertTrue(np.array_equal(S, s2))
        self.assertTrue(np.array_equal(J, j2))

    def test_disabled_path_final_rgb_parity(self):
        """Disabled output must match a composite built without the function."""
        G, S, J, c = seam_patch(0.40, 0.35, 0.25)
        src = np.full((21, 21, 3), (200, 150, 120), np.uint8)
        cand = np.full((21, 21, 3), (40, 50, 90), np.uint8)
        bgc = np.full((21, 21, 3), BG, np.uint8)

        def build(g, s, j):
            rgb, a = _blend_straight_rgba(bgc, np.full((21, 21), 255, np.uint8), cand, g)
            rgb, a = _blend_straight_rgba(rgb, a, src, s)
            rgb, a = _blend_straight_rgba(rgb, a, src, j)
            return rgb

        ref = build(G, S, J)
        g2, s2, j2, _ = _apply_complementary_coverage(G, S, J, enabled=False)
        self.assertTrue(np.array_equal(ref, build(g2, s2, j2)))


class EffectiveOpacityTests(unittest.TestCase):
    """§3 — the correction must target real opacity, not the alpha sum."""

    def test_directive_counterexample_is_fixed(self):
        """alphas summing to exactly 1.0 still leak 29% without a real fix."""
        ga, sa, ja = 0.40, 0.35, 0.25
        self.assertAlmostEqual(ga + sa + ja, 1.0, places=6)
        self.assertAlmostEqual(bg_weight(ga, sa, ja), 0.2925, places=4)

        G, S, J, c = seam_patch(ga, sa, ja)
        g2, s2, j2, seam = _apply_complementary_coverage(G, S, J, enabled=True)
        self.assertGreater(seam, 0, "seam not detected")
        after = bg_weight(g2[c, c] / 255, s2[c, c] / 255, j2[c, c] / 255)
        self.assertLess(after, 0.02,
                        f"background still {after:.4f} after correction")

    def test_opacity_reached_across_many_combinations(self):
        rng = np.random.default_rng(1313)
        for _ in range(40):
            ga, sa, ja = (float(x) for x in rng.uniform(0.02, 0.6, 3))
            G, S, J, c = seam_patch(ga, sa, ja)
            g2, s2, j2, seam = _apply_complementary_coverage(G, S, J, enabled=True)
            if not seam:
                continue
            after = bg_weight(g2[c, c] / 255, s2[c, c] / 255, j2[c, c] / 255)
            self.assertLess(after, 0.03, f"alphas {ga:.2f}/{sa:.2f}/{ja:.2f} -> bg {after:.4f}")

    def test_actual_final_rgb_has_no_background_tint(self):
        """§4 — validate RGB, not only alpha statistics."""
        G, S, J, c = seam_patch(0.07, 0.12, 0.25)
        src = np.full((21, 21, 3), (205, 150, 120), np.uint8)   # skin
        cand = np.full((21, 21, 3), (40, 50, 90), np.uint8)     # navy garment
        bgc = np.full((21, 21, 3), BG, np.uint8)

        g2, s2, j2, _ = _apply_complementary_coverage(G, S, J, enabled=True)
        rgb, a = _blend_straight_rgba(bgc, np.full((21, 21), 255, np.uint8), cand, g2)
        rgb, a = _blend_straight_rgba(rgb, a, src, s2)
        rgb, a = _blend_straight_rgba(rgb, a, src, j2)

        # The seam pixel must not read as background grey.
        d_bg = int(np.abs(rgb[c, c].astype(int) - np.array(BG)).max())
        self.assertGreater(d_bg, 60, f"seam pixel still background-tinted: {rgb[c, c]}")

    def test_already_opaque_is_untouched(self):
        G, S, J, c = seam_patch(0.99, 0.0, 0.0)
        g2, s2, j2, seam = _apply_complementary_coverage(G, S, J, enabled=True)
        self.assertEqual(seam, 0)
        self.assertTrue(np.array_equal(G, g2))


class BoundaryPreservationTests(unittest.TestCase):
    def test_genuine_silhouette_edge_is_untouched(self):
        g = np.zeros((64, 64), np.uint8)
        s = np.zeros((64, 64), np.uint8)
        j = np.zeros((64, 64), np.uint8)
        g[:, :30] = 255
        g[:, 30:34] = 90          # fades into background, nothing beyond
        before = g.copy()
        g2, _s2, _j2, _ = _apply_complementary_coverage(g, s, j, enabled=True)
        self.assertLessEqual(int(g2[:, 33].max()), int(before[:, 33].max()) + 1,
                             "silhouette edge was hardened")

    def test_coverage_is_never_invented_across_a_real_gap(self):
        g = np.zeros((32, 32), np.uint8)
        s = np.zeros((32, 32), np.uint8)
        j = np.zeros((32, 32), np.uint8)
        g[:, :10] = 255
        s[:, 22:] = 255
        g2, s2, j2, _ = _apply_complementary_coverage(g, s, j, enabled=True)
        gap = (g2[:, 13:19].astype(float) + s2[:, 13:19].astype(float)
               + j2[:, 13:19].astype(float))
        self.assertEqual(float(gap.max()), 0.0, "coverage invented across a gap")

    def test_fine_hair_strand_transparency_survives(self):
        """§4 — genuinely transparent fine detail must not be forced opaque."""
        g = np.zeros((48, 48), np.uint8)
        s = np.zeros((48, 48), np.uint8)
        j = np.zeros((48, 48), np.uint8)
        j[:, 20] = 70            # one isolated soft strand over background
        j2 = _apply_complementary_coverage(g, s, j, enabled=True)[2]
        self.assertLessEqual(int(j2[:, 20].max()), 75,
                             "isolated hair strand was forced opaque")

    def test_zero_alpha_layers_are_safe(self):
        z = np.zeros((32, 32), np.uint8)
        g2, s2, j2, seam = _apply_complementary_coverage(z, z, z, enabled=True)
        self.assertEqual(seam, 0)
        self.assertEqual(int(g2.sum()) + int(s2.sum()) + int(j2.sum()), 0)

    def test_layer_ordering_does_not_change_opacity(self):
        """Porter-Duff opacity is order-invariant; the fix must be too."""
        G, S, J, c = seam_patch(0.3, 0.2, 0.15)
        a = _apply_complementary_coverage(G, S, J, enabled=True)
        b = _apply_complementary_coverage(J, S, G, enabled=True)
        oa = 1 - bg_weight(a[0][c, c] / 255, a[1][c, c] / 255, a[2][c, c] / 255)
        ob = 1 - bg_weight(b[0][c, c] / 255, b[1][c, c] / 255, b[2][c, c] / 255)
        self.assertAlmostEqual(oa, ob, places=3)

    def test_relative_proportions_are_preserved(self):
        G, S, J, c = seam_patch(0.4, 0.1, 0.05)
        g2, s2, _j2, _ = _apply_complementary_coverage(G, S, J, enabled=True)
        self.assertGreater(int(g2[c, c]), int(s2[c, c]),
                           "dominant layer changed after renormalisation")

    def test_alpha_never_exceeds_valid_range(self):
        rng = np.random.default_rng(7)
        g = rng.integers(0, 256, (48, 48), dtype=np.uint8)
        s = rng.integers(0, 256, (48, 48), dtype=np.uint8)
        j = rng.integers(0, 256, (48, 48), dtype=np.uint8)
        for a in _apply_complementary_coverage(g, s, j, enabled=True)[:3]:
            self.assertLessEqual(int(a.max()), 255)
            self.assertGreaterEqual(int(a.min()), 0)

    def test_empty_input_is_safe(self):
        z = np.zeros((16, 16), np.uint8)
        self.assertEqual(_apply_complementary_coverage(z, z, z, enabled=True)[3], 0)


if __name__ == "__main__":
    unittest.main()
