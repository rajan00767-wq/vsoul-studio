"""V13.3.13 §7 — pin the measured seam-detector behaviour.

These tests record what the detector's statistic actually does, including the
two defects the measurement exposed. They are written to FAIL if someone
"improves" the threshold without making the statistic discriminative, and to
keep passing once a periodicity cue is added.
"""
import unittest

from tests.fixtures_seam import (
    NEGATIVES,
    POSITIVES,
    all_fixtures,
    measure_seam_statistic,
)

CURRENT_THRESHOLD = 95.0


class SeamStatisticTests(unittest.TestCase):
    def test_classes_are_not_separable_by_gradient_alone(self):
        """Documents the core finding: no threshold on this statistic works."""
        negs = [measure_seam_statistic(f().rgb)[0] for f in NEGATIVES]
        poss = [measure_seam_statistic(f().rgb)[0] for f in POSITIVES]
        self.assertGreater(
            max(negs), min(poss),
            "If this now passes, the statistic became separable — update "
            "V13_3_13_SEAM_VALIDATOR_REPORT.md, the finding has changed.",
        )

    def test_row_count_does_separate_the_classes(self):
        """The discriminative cue the fixtures revealed: patterns repeat.

        Every genuine seam yields a couple of isolated qualifying rows; a
        striped pattern yields a whole family of them. This is the basis of the
        recommended fix.
        """
        neg_counts = [measure_seam_statistic(f().rgb)[1] for f in NEGATIVES]
        pos_counts = [measure_seam_statistic(f().rgb)[1] for f in POSITIVES]
        # Positives are few-and-isolated.
        for c in pos_counts:
            self.assertLessEqual(c, 5, "a genuine seam should be a few isolated rows")
        # The one negative that fires does so prolifically.
        firing = [c for c in neg_counts if c > 0]
        self.assertTrue(firing, "expected the striped negative to fire")
        self.assertGreater(max(firing), 4 * max(pos_counts) if pos_counts else 4,
                           "periodic pattern should produce many more rows than a seam")

    def test_striped_garment_is_a_false_positive_at_current_threshold(self):
        stripes = next(f() for f in NEGATIVES if "stripes" in f().name)
        stat, _ = measure_seam_statistic(stripes.rgb)
        self.assertGreater(
            stat, CURRENT_THRESHOLD,
            "Striped garment no longer false-positives — if a periodicity cue "
            "was added, update the report and this test.",
        )

    def test_partial_discontinuity_is_missed_at_95_but_caught_at_45(self):
        """The regression the 45 -> 95 change introduced."""
        fx = next(f() for f in POSITIVES if "partial" in f().name)
        stat, _ = measure_seam_statistic(fx.rgb)
        self.assertGreater(stat, 45.0, "should be caught by the old threshold")
        self.assertLessEqual(stat, CURRENT_THRESHOLD,
                             "should be missed by the current threshold")

    def test_quiet_negatives_never_fire(self):
        """Folds, checks, shadows and plackets must produce no qualifying rows."""
        for f in NEGATIVES:
            fx = f()
            if "stripes" in fx.name:
                continue
            stat, rows = measure_seam_statistic(fx.rgb)
            self.assertEqual(rows, 0, f"{fx.name} produced {rows} qualifying rows")
            self.assertEqual(stat, 0.0, f"{fx.name} gradient {stat}")

    def test_fixture_suite_covers_spec_cases(self):
        names = {f.name for f in all_fixtures()}
        for required in ("neg_fabric_folds", "neg_checked_pattern",
                         "pos_hard_composite_seam", "pos_rectangular_crop_boundary",
                         "pos_partial_discontinuity"):
            self.assertIn(required, names)


if __name__ == "__main__":
    unittest.main()
