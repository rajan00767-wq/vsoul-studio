"""V13.3.13 §4 — pattern-aware seam detector against the twelve fixtures.

Pins the measured 12/12 and, importantly, the cases that distinguish real
pattern-awareness from a "repeated edges are safe" shortcut: a genuine seam
inside striped fabric, inside checked fabric, and a pattern phase break.
"""
import unittest

from pipelines.uniform_swap.texture_evidence import detect_discontinuity
from tests.fixtures_seam_v2 import NEGATIVES, POSITIVES, all_fixtures

THRESHOLD = 38.0


class PatternAwareSeamTests(unittest.TestCase):
    def test_all_negatives_pass(self):
        for f in NEGATIVES:
            fx = f()
            d = detect_discontinuity(fx.rgb, gradient_threshold=THRESHOLD)
            self.assertFalse(d.detected, f"{fx.name} false-positived: {d.reason}")

    def test_all_positives_detected(self):
        for f in POSITIVES:
            fx = f()
            d = detect_discontinuity(fx.rgb, gradient_threshold=THRESHOLD)
            self.assertTrue(d.detected, f"{fx.name} missed: {d.reason}")

    def test_seam_inside_striped_fabric_is_found(self):
        """A repeating pattern must not make a real seam invisible."""
        fx = next(f() for f in POSITIVES if f.__name__ == "pos_seam_in_striped_fabric")
        d = detect_discontinuity(fx.rgb, gradient_threshold=THRESHOLD)
        self.assertTrue(d.detected)
        self.assertTrue(d.rows)
        self.assertLessEqual(min(abs(r - fx.truth_rows[0]) for r in d.rows), 4)

    def test_seam_inside_checked_fabric_is_found(self):
        fx = next(f() for f in POSITIVES if f.__name__ == "pos_seam_in_checked_fabric")
        d = detect_discontinuity(fx.rgb, gradient_threshold=THRESHOLD)
        self.assertTrue(d.detected)
        self.assertLessEqual(min(abs(r - fx.truth_rows[0]) for r in d.rows), 4)

    def test_phase_discontinuity_is_found(self):
        fx = next(f() for f in POSITIVES if f.__name__ == "pos_pattern_phase_discontinuity")
        d = detect_discontinuity(fx.rgb, gradient_threshold=THRESHOLD)
        self.assertTrue(d.detected)
        self.assertLessEqual(min(abs(r - fx.truth_rows[0]) for r in d.rows), 6)

    def test_multiple_seams_all_localised(self):
        fx = next(f() for f in POSITIVES if f.__name__ == "pos_multiple_seams")
        d = detect_discontinuity(fx.rgb, gradient_threshold=THRESHOLD)
        self.assertTrue(d.detected)
        for t in fx.truth_rows:
            self.assertLessEqual(min(abs(r - t) for r in d.rows), 4,
                                 f"seam at {t} not localised; got {d.rows}")

    def test_striped_garment_is_not_flagged(self):
        """The legacy detector's false positive at every threshold."""
        fx = next(f() for f in NEGATIVES if f.__name__ == "neg_horizontal_stripes")
        d = detect_discontinuity(fx.rgb, gradient_threshold=THRESHOLD)
        self.assertFalse(d.detected, d.reason)
        self.assertGreater(d.diagnostics.get("detected_row_period", 0), 0,
                           "a stripe period should have been detected")

    def test_perfect_score_on_the_twelve(self):
        wrong = []
        for fx in all_fixtures():
            d = detect_discontinuity(fx.rgb, gradient_threshold=THRESHOLD)
            if (fx.kind == "positive") != d.detected:
                wrong.append(fx.name)
        self.assertEqual(wrong, [], f"misclassified: {wrong}")

    def test_detector_reports_coordinates(self):
        """§4 requires exportable seam coordinates."""
        fx = next(f() for f in POSITIVES if f.__name__ == "pos_rectangular_crop_boundary")
        d = detect_discontinuity(fx.rgb, gradient_threshold=THRESHOLD)
        self.assertTrue(all(isinstance(r, int) for r in d.rows))
        self.assertIn("qualifying_rows", d.diagnostics)


if __name__ == "__main__":
    unittest.main()
