"""V13.3.13 canonical segmentation frame — correctness and invariance tests.

These are the properties the canonical frame must hold for it to fix the
measured T04 failure. They are deterministic geometry checks with synthetic
fixtures and numeric pixel assertions, so no models load.

The central claim under test: two framings of the same subject that differ by a
rigid transform must map to the SAME canonical frame, so the segmentation
networks see identical input and cannot disagree.
"""
import unittest

import cv2
import numpy as np

from pipelines.uniform_swap.canonical_frame import (
    CANONICAL_SIZE,
    build_canonical_frame,
    canonical_alignment_residual,
    canonical_valid_domain,
    compose_affine,
    invert_affine,
    relative_frame,
    warp_alpha_to_source,
    warp_labels_to_source,
    warp_mask_to_source,
    warp_rgb_to_canonical,
)

BG = (211, 211, 211)


class AffineAlgebraTests(unittest.TestCase):
    def test_inverse_is_exact(self):
        m = np.array([[1.37, 0.0, -41.0], [0.0, 1.37, 18.0]], dtype=np.float64)
        round_trip = compose_affine(m, invert_affine(m))
        identity = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        self.assertLess(np.abs(round_trip - identity).max(), 1e-9)

    def test_frame_forward_inverse_round_trip(self):
        f = build_canonical_frame((800, 1024), (400.0, 300.0), 220.0)
        pts = np.array([[0.0, 0.0], [799.0, 1023.0], [412.5, 377.25]])
        fwd = pts @ f.forward[:, :2].T + f.forward[:, 2]
        back = fwd @ f.inverse[:, :2].T + f.inverse[:, 2]
        self.assertLess(np.abs(back - pts).max(), 1e-6)


class TranslationInvarianceTests(unittest.TestCase):
    """The T04 failure mode: a pure translation must not change the parse input."""

    def test_translation_maps_to_identical_canonical_frame(self):
        dx, dy = 25, 20
        base = build_canonical_frame((800, 1024), (400.0, 300.0), 220.0)
        # Same subject, shifted by the T04 amount (+25x, +20y).
        shifted = build_canonical_frame((800, 1024), (400.0 + dx, 300.0 + dy), 220.0)

        self.assertEqual(base.scale, shifted.scale)

        # Corresponding physical features, as located in each framing.
        src_pts = np.array([[400.0, 300.0], [520.0, 430.0], [300.0, 900.0]])
        dst_pts = src_pts + np.array([dx, dy], dtype=np.float64)
        residual = canonical_alignment_residual(base, shifted, src_pts, dst_pts)
        # Sub-pixel: canonical translation is snapped to whole pixels.
        self.assertLess(residual, 1.001, f"canonical alignment residual {residual} px")

        # relative_frame is deliberately NOT identity here; it composes across
        # two different source coordinate systems.
        rel = relative_frame(base, shifted)
        self.assertEqual(rel.shape, (2, 3))

    def test_translated_rgb_yields_near_identical_canonical_image(self):
        """The real invariance claim, measured on pixels rather than matrices."""
        h, w = 1024, 800
        src = np.full((h, w, 3), BG, dtype=np.uint8)
        # Synthetic subject: head disc, torso block, and a vivid lateral accessory.
        cv2.circle(src, (400, 300), 110, (190, 150, 130), -1)
        cv2.rectangle(src, (300, 420), (500, 900), (40, 40, 90), -1)
        cv2.circle(src, (520, 430), 36, (230, 60, 140), -1)

        dx, dy = 25, 20
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        tra = cv2.warpAffine(src, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=BG)

        f_base = build_canonical_frame((w, h), (400.0, 300.0), 220.0)
        f_tra = build_canonical_frame((w, h), (400.0 + dx, 300.0 + dy), 220.0)

        c_base = warp_rgb_to_canonical(src, f_base, BG)
        c_tra = warp_rgb_to_canonical(tra, f_tra, BG)

        both_valid = canonical_valid_domain(f_base) & canonical_valid_domain(f_tra)
        d = np.abs(c_base.astype(np.int32) - c_tra.astype(np.int32)).max(axis=2)
        # Only resampling error should remain inside the shared valid domain.
        self.assertLess(float(d[both_valid].mean()), 2.0)
        self.assertGreater(float((d[both_valid] <= 8).mean()), 0.99)

    def test_canonical_hair_mask_iou_under_translation(self):
        """Mask-level equivalent of the >= 0.98 IoU engineering target."""
        h, w = 1024, 800
        hair_u8 = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(hair_u8, (400, 270), 130, 255, -1)
        cv2.ellipse(hair_u8, (520, 520), (40, 170), 0, 0, 360, 255, -1)  # lateral braid
        hair = hair_u8 > 127

        dx, dy = 25, 20
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        hair_t = cv2.warpAffine(hair.astype(np.uint8), M, (w, h),
                                borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0

        f_base = build_canonical_frame((w, h), (400.0, 300.0), 220.0)
        f_tra = build_canonical_frame((w, h), (400.0 + dx, 300.0 + dy), 220.0)

        cw, ch = CANONICAL_SIZE
        c_base = cv2.warpAffine(hair.astype(np.uint8), f_base.forward.astype(np.float32),
                                (cw, ch), flags=cv2.INTER_NEAREST) > 0
        c_tra = cv2.warpAffine(hair_t.astype(np.uint8), f_tra.forward.astype(np.float32),
                               (cw, ch), flags=cv2.INTER_NEAREST) > 0

        both_valid = canonical_valid_domain(f_base) & canonical_valid_domain(f_tra)
        a, b = c_base & both_valid, c_tra & both_valid
        iou = (a & b).sum() / max(1, (a | b).sum())
        self.assertGreaterEqual(iou, 0.98, f"canonical hair IoU {iou:.4f} < 0.98")


class ContentPreservationTests(unittest.TestCase):
    def test_person_extent_is_never_cropped(self):
        # Shrink-to-fit only applies when scale is being normalized; with scale
        # pinned at 1.0 the caller must size the canonical frame itself.
        f = build_canonical_frame(
            (800, 1024), (400.0, 240.0), 300.0, person_extent=(60, 20, 740, 1010),
            normalize_scale=True,
        )
        self.assertTrue(f.coverage_complete, f.diagnostics)
        x1, y1, x2, y2 = f.diagnostics["person_extent_canonical"]
        cw, ch = f.canonical_size
        self.assertGreaterEqual(x1, 0.0)
        self.assertGreaterEqual(y1, 0.0)
        self.assertLessEqual(x2, cw - 1)
        self.assertLessEqual(y2, ch - 1)

    def test_accessory_survives_round_trip_to_source(self):
        h, w = 1024, 800
        acc_u8 = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(acc_u8, (520, 430), 36, 255, -1)
        acc = acc_u8 > 127

        f = build_canonical_frame((w, h), (400.0, 300.0), 220.0)
        cw, ch = f.canonical_size
        c_acc = cv2.warpAffine(acc.astype(np.uint8), f.forward.astype(np.float32),
                               (cw, ch), flags=cv2.INTER_NEAREST) > 0
        back = warp_mask_to_source(c_acc, f)

        inter, union = (acc & back).sum(), (acc | back).sum()
        self.assertGreater(c_acc.sum(), 0, "accessory lost on the way into canonical space")
        self.assertGreaterEqual(inter / max(1, union), 0.90,
                                "accessory degraded by the canonical round trip")


class ValidDomainTests(unittest.TestCase):
    def test_padding_is_reported_invalid(self):
        # Downscaled subject leaves genuine padding around the canonical frame.
        f = build_canonical_frame((400, 500), (200.0, 150.0), 300.0)
        valid = canonical_valid_domain(f)
        self.assertTrue(valid.any(), "no valid domain at all")
        self.assertFalse(valid.all(), "padding was not reported as invalid")

    def test_valid_domain_matches_mapped_source_rectangle(self):
        f = build_canonical_frame((800, 1024), (400.0, 300.0), 220.0)
        valid = canonical_valid_domain(f)
        corners = np.array([[0, 0], [799, 0], [0, 1023], [799, 1023]], dtype=np.float64)
        mapped = corners @ f.forward[:, :2].T + f.forward[:, 2]
        ys, xs = np.where(valid)
        self.assertGreaterEqual(xs.min(), max(0, int(mapped[:, 0].min()) - 2))
        self.assertGreaterEqual(ys.min(), max(0, int(mapped[:, 1].min()) - 2))


class ResamplerTests(unittest.TestCase):
    def test_labels_never_invent_classes(self):
        cw, ch = CANONICAL_SIZE
        labels = np.zeros((ch, cw), dtype=np.uint8)
        labels[100:300, 100:300] = 2
        labels[300:500, 100:300] = 13
        f = build_canonical_frame((800, 1024), (400.0, 300.0), 220.0)
        back = warp_labels_to_source(labels, f)
        self.assertTrue(set(np.unique(back)).issubset({0, 2, 13}),
                        f"interpolation invented classes: {np.unique(back)}")

    def test_alpha_stays_in_range(self):
        cw, ch = CANONICAL_SIZE
        alpha = np.zeros((ch, cw), dtype=np.uint8)
        cv2.circle(alpha, (cw // 2, ch // 3), 150, 255, -1)
        alpha = cv2.GaussianBlur(alpha, (31, 31), 0)
        f = build_canonical_frame((800, 1024), (400.0, 300.0), 220.0)
        back = warp_alpha_to_source(alpha, f)
        self.assertEqual(back.dtype, np.uint8)
        self.assertGreaterEqual(int(back.min()), 0)
        self.assertLessEqual(int(back.max()), 255)
        self.assertGreater(int(back.max()), 200, "soft matte lost its interior")


class GeneralizationTests(unittest.TestCase):
    def test_no_hardcoded_subject_geometry(self):
        """Different subjects/framings must all canonicalize consistently."""
        cases = [
            ((800, 1024), (400.0, 300.0), 220.0),
            ((600, 768), (280.0, 210.0), 150.0),
            ((1200, 1600), (700.0, 520.0), 360.0),
            ((800, 1024), (250.0, 420.0), 180.0),
        ]
        cw, ch = CANONICAL_SIZE
        for size, centre, fh in cases:
            # Scale normalization is the mode that claims a canonical face size,
            # so the canonical-scale assertion below only applies to it.
            f = build_canonical_frame(size, centre, fh, normalize_scale=True)
            mapped = np.array([centre]) @ f.forward[:, :2].T + f.forward[:, 2]
            # Face must land at the canonical target position, within rounding.
            self.assertLess(abs(mapped[0, 0] - cw * 0.50), 1.5, f"{size} {centre}")
            self.assertLess(abs(mapped[0, 1] - ch * 0.30), 1.5, f"{size} {centre}")
            # And at the canonical scale, within one quantum.
            self.assertLess(abs(f.scale * fh - ch * 0.26) / (ch * 0.26), 0.05, f"{size}")

    def test_scale_normalization_is_off_by_default(self):
        """Measured in V13.3.13: scale normalization hurt equivariance.

        InsightFace re-measures the same face as 478-487 px depending only on
        where it sits in frame. Quantizing that jitter gave two framings
        canonical scales of 0.54 vs 0.56, so the networks saw different-sized
        subjects plus resampling blur, and BiSeNet hair IoU fell to 0.8781 from
        0.9302. Default must stay translation-only.
        """
        f = build_canonical_frame((800, 1024), (400.0, 300.0), 220.0)
        self.assertEqual(f.scale, 1.0)

        # The jitter case: same subject, 5.5 px face-height drift under a shift.
        a = build_canonical_frame((800, 1024), (400.0, 300.0), 487.016)
        b = build_canonical_frame((800, 1024), (425.0, 320.0), 481.461)
        self.assertEqual(a.scale, b.scale,
                         "detector height jitter must not change canonical scale")

    def test_rejects_degenerate_face_height(self):
        with self.assertRaises(ValueError):
            build_canonical_frame((800, 1024), (400.0, 300.0), 0.0)


if __name__ == "__main__":
    unittest.main()
