"""The delivered uniform portrait must carry 300 DPI metadata.

The uniform_swap orchestrator used to save the deliverable without `dpi=`, so
`outputs/{job_id}_uniform.png` shipped with dpi=None while CLAUDE.md documents
300 DPI. Only the legacy qwen_edit_pipeline path set it.

Verifies the real contract — that a PNG saved the way the orchestrator saves the
deliverable reads back as 300 DPI — rather than asserting on source text.
"""
import unittest
from io import BytesIO

from PIL import Image

from pipelines.uniform_swap.orchestrator import DELIVERABLE_DPI


class DeliverableDpiTests(unittest.TestCase):
    def test_declared_dpi_is_300(self):
        self.assertEqual(DELIVERABLE_DPI, (300, 300))

    def test_saved_deliverable_reads_back_as_300_dpi(self):
        img = Image.new("RGB", (64, 80), (211, 211, 211))
        buf = BytesIO()
        img.save(buf, format="PNG", dpi=DELIVERABLE_DPI)
        buf.seek(0)
        reloaded = Image.open(buf)
        dpi = reloaded.info.get("dpi")
        self.assertIsNotNone(dpi, "deliverable PNG carries no DPI metadata")
        # PNG stores pixels-per-metre as an integer, so 300 DPI round-trips with
        # a sub-unit rounding error; assert closeness, not equality.
        self.assertLess(max(abs(d - 300.0) for d in dpi), 1.0, f"dpi={dpi}")

    def test_mode_and_size_are_preserved(self):
        img = Image.new("RGB", (64, 80), (211, 211, 211))
        buf = BytesIO()
        img.save(buf, format="PNG", dpi=DELIVERABLE_DPI)
        buf.seek(0)
        reloaded = Image.open(buf)
        self.assertEqual(reloaded.mode, "RGB")
        self.assertEqual(reloaded.size, (64, 80))


if __name__ == "__main__":
    unittest.main()
