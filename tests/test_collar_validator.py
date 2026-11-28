"""V13.3.13 §6/§10 — the seven collar fixtures, plus availability semantics.

Cases required by the spec:
  1. correct collar                  -> PASS
  2. partially occluded collar       -> PASS (occlusion must not cause failure)
  3. fully occluded collar           -> reported UNAVAILABLE, not scored
  4. misregistered collar            -> FAIL
  5. missing collar                  -> FAIL
  6. collar overlapping chin         -> FAIL
  7. incorrect V-neck geometry       -> FAIL

Synthetic masks with exact geometry; no model inference. Geometry is expressed
relative to a synthetic face height, so nothing is PA_04-specific.
"""
import unittest

import cv2
import numpy as np

from pipelines.uniform_swap.collar_validator import (
    OCCLUDED,
    UNAVAILABLE,
    expected_visible_collar,
    validate_visible_collar,
)

H, W = 400, 320
FACE_H = 120.0
CHIN_Y = 150
CX = W // 2


def _collar(dy: int = 0, dx: int = 0, width: int = 110, thick: int = 34) -> np.ndarray:
    """A collar band sitting just below the chin."""
    m = np.zeros((H, W), dtype=np.uint8)
    y = CHIN_Y + 12 + dy
    cv2.rectangle(m, (CX - width // 2 + dx, y), (CX + width // 2 + dx, y + thick), 255, -1)
    return m > 0


def _opening(dy: int = 0, depth: int = 40) -> np.ndarray:
    """Triangular throat opening between the lapels (the V)."""
    m = np.zeros((H, W), dtype=np.uint8)
    y0 = CHIN_Y + 12 + dy
    pts = np.array([[CX - 26, y0], [CX + 26, y0], [CX, y0 + depth]], dtype=np.int32)
    cv2.fillPoly(m, [pts], 255)
    return m > 0


def _hair(coverage: str) -> np.ndarray:
    """Authentic foreground occluding the collar to a controlled degree."""
    m = np.zeros((H, W), dtype=np.uint8)
    if coverage == "none":
        return m > 0
    if coverage == "partial":
        # A braid over the left third of the collar.
        cv2.rectangle(m, (CX - 60, CHIN_Y), (CX - 18, CHIN_Y + 70), 255, -1)
    elif coverage == "full":
        cv2.rectangle(m, (0, CHIN_Y - 10), (W, CHIN_Y + 90), 255, -1)
    return m > 0


class CollarFixtureTests(unittest.TestCase):
    def test_1_correct_collar_passes(self):
        reg = _collar()
        v = validate_visible_collar(
            rendered_collar=reg, registered_collar=reg,
            authentic_foreground=_hair("none"), face_height=FACE_H,
            rendered_opening=_opening(), expected_opening=_opening(),
        )
        self.assertTrue(v.passed, v.to_dict())
        self.assertEqual(v.sub_metrics["visible_completeness"]["score"], 1.0)

    def test_2_partially_occluded_collar_passes(self):
        """Occlusion by authentic hair must not be scored as a collar defect."""
        reg = _collar()
        hair = _hair("partial")
        # The renderer correctly draws only the unoccluded part.
        rendered = reg & ~hair
        v = validate_visible_collar(
            rendered_collar=rendered, registered_collar=reg,
            authentic_foreground=hair, face_height=FACE_H,
            rendered_opening=_opening(), expected_opening=_opening(),
        )
        self.assertTrue(v.passed, v.to_dict())
        # And the expectation itself must have been occlusion-corrected.
        self.assertLess(int(expected_visible_collar(reg, hair).sum()), int(reg.sum()))

    def test_3_fully_occluded_collar_is_reported_unavailable(self):
        reg = _collar()
        hair = _hair("full")
        v = validate_visible_collar(
            rendered_collar=reg & ~hair, registered_collar=reg,
            authentic_foreground=hair, face_height=FACE_H,
        )
        self.assertEqual(v.status, OCCLUDED, v.to_dict())
        for k in ("visible_completeness", "boundary_alignment", "apex_alignment"):
            self.assertEqual(v.sub_metrics[k]["status"], OCCLUDED)
            self.assertIsNone(v.sub_metrics[k]["score"],
                              "an unmeasurable quantity must not carry a score")

    def test_4_misregistered_collar_fails(self):
        reg = _collar()
        rendered = _collar(dy=26, dx=22)  # displaced well beyond tolerance
        v = validate_visible_collar(
            rendered_collar=rendered, registered_collar=reg,
            authentic_foreground=_hair("none"), face_height=FACE_H,
            rendered_opening=_opening(dy=26), expected_opening=_opening(),
        )
        self.assertFalse(v.passed, v.to_dict())

    def test_5_missing_collar_fails(self):
        reg = _collar()
        v = validate_visible_collar(
            rendered_collar=np.zeros((H, W), dtype=bool), registered_collar=reg,
            authentic_foreground=_hair("none"), face_height=FACE_H,
        )
        self.assertFalse(v.passed, v.to_dict())
        self.assertEqual(v.sub_metrics["visible_completeness"]["score"], 0.0)

    def test_6_collar_overlapping_chin_fails(self):
        reg = _collar()
        rendered = _collar(dy=-30)  # pushed up over the chin
        v = validate_visible_collar(
            rendered_collar=rendered, registered_collar=reg,
            authentic_foreground=_hair("none"), face_height=FACE_H,
            rendered_opening=_opening(dy=-30), expected_opening=_opening(),
        )
        self.assertFalse(v.passed, v.to_dict())

    def test_7_incorrect_vneck_geometry_fails(self):
        """Collar band right, but the V apex is far too deep."""
        reg = _collar()
        v = validate_visible_collar(
            rendered_collar=reg, registered_collar=reg,
            authentic_foreground=_hair("none"), face_height=FACE_H,
            rendered_opening=_opening(depth=95), expected_opening=_opening(depth=40),
        )
        self.assertFalse(v.passed, v.to_dict())
        self.assertEqual(v.sub_metrics["apex_alignment"]["status"], "FAIL")


class AvailabilitySemanticsTests(unittest.TestCase):
    def test_missing_registered_collar_is_unavailable_not_pass(self):
        v = validate_visible_collar(
            rendered_collar=_collar(),
            registered_collar=np.zeros((H, W), dtype=bool),
            authentic_foreground=_hair("none"), face_height=FACE_H,
        )
        self.assertEqual(v.status, UNAVAILABLE)
        self.assertFalse(v.passed)

    def test_absent_opening_masks_are_reported_not_silently_passed(self):
        reg = _collar()
        v = validate_visible_collar(
            rendered_collar=reg, registered_collar=reg,
            authentic_foreground=_hair("none"), face_height=FACE_H,
        )
        self.assertEqual(v.sub_metrics["apex_alignment"]["status"], UNAVAILABLE)
        self.assertEqual(v.sub_metrics["anchor_residual"]["status"], UNAVAILABLE)
        self.assertIn("Unavailable", v.details)

    def test_degenerate_face_height_is_unavailable(self):
        reg = _collar()
        v = validate_visible_collar(
            rendered_collar=reg, registered_collar=reg,
            authentic_foreground=_hair("none"), face_height=0.0,
        )
        self.assertEqual(v.status, UNAVAILABLE)
        self.assertFalse(v.passed)

    def test_thresholds_are_resolution_independent(self):
        """Scaling the whole scene must not change the verdict."""
        reg = _collar()
        base = validate_visible_collar(
            rendered_collar=_collar(dy=26, dx=22), registered_collar=reg,
            authentic_foreground=_hair("none"), face_height=FACE_H,
        )
        s = 2
        big_reg = cv2.resize(reg.astype(np.uint8), (W * s, H * s),
                             interpolation=cv2.INTER_NEAREST) > 0
        big_ren = cv2.resize(_collar(dy=26, dx=22).astype(np.uint8), (W * s, H * s),
                             interpolation=cv2.INTER_NEAREST) > 0
        big = validate_visible_collar(
            rendered_collar=big_ren, registered_collar=big_reg,
            authentic_foreground=np.zeros((H * s, W * s), dtype=bool),
            face_height=FACE_H * s,
        )
        self.assertEqual(base.passed, big.passed)
        self.assertAlmostEqual(
            base.sub_metrics["boundary_alignment"]["score"],
            big.sub_metrics["boundary_alignment"]["score"], places=2,
        )

    def test_anchor_residual_is_measured_when_anchors_exist(self):
        reg = _collar()
        a = np.array([[CX - 50, CHIN_Y + 14], [CX + 50, CHIN_Y + 14]], dtype=float)
        v = validate_visible_collar(
            rendered_collar=reg, registered_collar=reg,
            authentic_foreground=_hair("none"), face_height=FACE_H,
            anchors_expected=a, anchors_rendered=a + 1.0,
        )
        self.assertEqual(v.sub_metrics["anchor_residual"]["status"], "MEASURED")
        self.assertTrue(v.passed, v.to_dict())


if __name__ == "__main__":
    unittest.main()
