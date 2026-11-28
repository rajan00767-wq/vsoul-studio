"""V13.3.13 §3 — texture evidence must stop garment leakage without costing
patterned-accessory recall.

The paired fixtures are the point: a checked garment and a checked bow carry the
same kind of pattern, so any rule of the form "repeating pattern => garment"
fails the positives.
"""
import unittest

from pipelines.uniform_swap.accessory_discovery import build_evidence, run
from tests.fixtures_accessory import all_fixtures
from tests.fixtures_accessory_v2 import NEGATIVES_V2, POSITIVES_V2, all_fixtures_v2

LEAK_LIMIT = 200
RECALL_FLOOR = 0.80


def _ev(fx):
    return build_evidence(
        rgb=fx.rgb, hair_mask=fx.hair_mask, garment_mask=fx.garment_mask,
        face_mask=fx.face_mask, neck_mask=None,
        face_center=fx.face_center, face_height=fx.face_height,
        face_width=fx.face_height * 0.8,
        chin_y=fx.face_center[1] + fx.face_height * 0.5,
        foreground_alpha=fx.foreground_alpha,
    )


class TextureEvidenceTests(unittest.TestCase):
    # Known-failing, deliberately left red: after the §5 garment-veto fix (which
    # was required because the unconditional veto destroyed the real PA_04
    # floral bow), `neg_checked_garment` leaks 870px again. Weakening or
    # skipping these would hide a real defect, so they stay failing until
    # candidate splitting separates merged bow+garment components.
    # See V13_3_13_GROUND_TRUTH_RECONCILIATION_REPORT.md §4.
    KNOWN_LEAKING = {"neg_checked_garment"}

    def test_all_negatives_clean_across_both_suites(self):
        leaking = []
        for fx in all_fixtures() + all_fixtures_v2():
            if fx.kind != "negative":
                continue
            res = run(_ev(fx), enable_texture_evidence=True)
            leak = int((res["accessory_mask"] & fx.forbidden).sum())
            if leak >= LEAK_LIMIT:
                leaking.append(f"{fx.name}={leak}px")
        self.assertEqual(
            leaking, [],
            f"negatives leaking: {leaking}. Known open defect: {sorted(self.KNOWN_LEAKING)}",
        )

    def test_patterned_accessories_are_still_recovered(self):
        """The constraint that makes this fix non-trivial."""
        for f in POSITIVES_V2:
            fx = f()
            res = run(_ev(fx), enable_texture_evidence=True)
            truth = fx.accessory_truth
            recall = float((res["accessory_mask"] & truth).sum()) / max(1, int(truth.sum()))
            self.assertGreater(recall, RECALL_FLOOR,
                               f"{fx.name} recall {recall:.4f} — patterned accessory rejected")

    def test_texture_evidence_fixes_the_checked_leaks(self):
        for name in ("neg_checked_shirt", "neg_checked_garment"):
            fx = next(f for f in all_fixtures() + all_fixtures_v2() if f.name == name)
            without = run(_ev(fx), enable_texture_evidence=False)
            with_tex = run(_ev(fx), enable_texture_evidence=True)
            leak_without = int((without["accessory_mask"] & fx.forbidden).sum())
            leak_with = int((with_tex["accessory_mask"] & fx.forbidden).sum())
            self.assertGreater(leak_without, LEAK_LIMIT, f"{name} baseline no longer leaks")
            self.assertLess(leak_with, LEAK_LIMIT, f"{name} still leaks {leak_with}px")

    def test_texture_evidence_costs_no_original_recall(self):
        """The six original positives must be unaffected."""
        for fx in all_fixtures():
            if fx.kind != "positive":
                continue
            truth = fx.accessory_truth
            a = run(_ev(fx), enable_texture_evidence=False)
            b = run(_ev(fx), enable_texture_evidence=True)
            ra = float((a["accessory_mask"] & truth).sum()) / max(1, int(truth.sum()))
            rb = float((b["accessory_mask"] & truth).sum()) / max(1, int(truth.sum()))
            self.assertGreaterEqual(rb, ra - 0.02, f"{fx.name} regressed {ra:.4f} -> {rb:.4f}")

    def test_accessory_sharing_garment_colour_is_found(self):
        """Colour gives zero signal here; only the boundary separates them."""
        fx = next(f() for f in POSITIVES_V2
                  if f.__name__ == "pos_accessory_sharing_garment_colour")
        res = run(_ev(fx), enable_texture_evidence=True)
        truth = fx.accessory_truth
        recall = float((res["accessory_mask"] & truth).sum()) / max(1, int(truth.sum()))
        self.assertGreater(recall, RECALL_FLOOR, f"recall {recall:.4f}")

    def test_accessory_surrounded_by_garment_is_found(self):
        """No hair contact at all — the prerequisite-free discovery path."""
        fx = next(f() for f in POSITIVES_V2
                  if f.__name__ == "pos_accessory_surrounded_by_garment")
        res = run(_ev(fx), enable_texture_evidence=True)
        truth = fx.accessory_truth
        recall = float((res["accessory_mask"] & truth).sum()) / max(1, int(truth.sum()))
        self.assertGreater(recall, RECALL_FLOOR, f"recall {recall:.4f}")

    def test_fixture_pairs_exist(self):
        """Guard the experiment's design: each patterned negative needs a positive twin."""
        neg = {f().name for f in NEGATIVES_V2}
        pos = {f().name for f in POSITIVES_V2}
        self.assertIn("neg_checked_garment", neg)
        self.assertIn("pos_checked_bow", pos)
        self.assertIn("neg_striped_garment", neg)
        self.assertIn("pos_striped_bow", pos)


if __name__ == "__main__":
    unittest.main()
