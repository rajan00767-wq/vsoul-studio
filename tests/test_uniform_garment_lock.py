import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from pipelines.qwen_edit_pipeline import QwenEditPipeline


def _schp_stub(*returns):
    """Stub the SCHP parse that _lock_uniform_garment_from_rough still imports.

    Unlike the other matte call sites, this method was never migrated: it
    imports ``pipelines.schp_service.parse`` directly (qwen_edit_pipeline.py
    :8249). SCHP is retired and that call now always raises, so in production
    this method silently returns the generation unchanged -- see
    ``test_retired_vl_architecture.GarmentLockUnderRestriction``. These tests
    stub the parse so they can still exercise the locking algorithm itself;
    each asserts the stub was reached, so the day the import is migrated the
    test fails loudly instead of quietly testing nothing.
    """
    return Mock(side_effect=list(returns)) if len(returns) > 1 else Mock(return_value=returns[0])


class UniformGarmentLockTests(unittest.TestCase):
    def test_restores_exact_rough_fabric_without_touching_face(self):
        height, width = 80, 60
        rough = np.full((height, width, 3), 255, dtype=np.uint8)
        generated = np.full((height, width, 3), 255, dtype=np.uint8)
        rough[10:40, 18:42] = (95, 70, 55)
        generated[10:40, 18:42] = (105, 80, 62)

        # The fitted guide has a red/blue check shirt. Qwen incorrectly
        # produced a plain beige sweater in the same garment region.
        rough[42:78, 8:52] = (220, 25, 35)
        rough[42:78:4, 8:52] = (30, 55, 110)
        rough[42:78, 8:52:5] = (245, 245, 245)
        generated[40:78, 5:55] = (165, 150, 130)

        rough_labels = np.zeros((height, width), dtype=np.uint8)
        rough_labels[40:78, 5:55] = 5
        parser = _schp_stub({"labels": rough_labels})
        with patch("pipelines.schp_service.parse", parser):
            result = QwenEditPipeline._lock_uniform_garment_from_rough(
                Image.fromarray(generated), Image.fromarray(rough),
            )
        self.assertGreater(parser.call_count, 0, "garment-lock parser was never consulted")

        output = np.asarray(result)
        np.testing.assert_array_equal(output[50:70, 15:45], rough[50:70, 15:45])
        np.testing.assert_array_equal(output[15:25, 20:40], generated[15:25, 20:40])

    def test_converts_rough_canvas_to_selected_backdrop_during_lock(self):
        height, width = 80, 60
        rough = np.full((height, width, 3), 255, dtype=np.uint8)
        generated = np.full((height, width, 3), (20, 120, 230), dtype=np.uint8)
        rough[42:78, 8:52] = (210, 25, 35)
        rough_labels = np.zeros((height, width), dtype=np.uint8)
        rough_labels[42:78, 8:52] = 5

        parser = _schp_stub({"labels": rough_labels})
        with patch("pipelines.schp_service.parse", parser):
            result = QwenEditPipeline._lock_uniform_garment_from_rough(
                Image.fromarray(generated),
                Image.fromarray(rough),
                background_rgb=(20, 120, 230),
            )
        self.assertGreater(parser.call_count, 0, "garment-lock parser was never consulted")

        output = np.asarray(result)
        np.testing.assert_allclose(output[65, 2], (20, 120, 230), atol=1)
        np.testing.assert_allclose(output[55:70, 15:45], rough[55:70, 15:45], atol=1)

    def test_arm_label_does_not_protect_a_patterned_sleeve(self):
        height, width = 100, 80
        rough = np.full((height, width, 3), 255, dtype=np.uint8)
        generated = np.full((height, width, 3), 255, dtype=np.uint8)
        rough[45:95, 8:72] = (35, 55, 100)
        rough[45:95:5, 8:72] = (235, 235, 240)
        generated[45:95, 8:72] = (145, 120, 95)

        rough_labels = np.zeros((height, width), dtype=np.uint8)
        rough_labels[45:95, 8:72] = 5
        output_labels = rough_labels.copy()
        output_labels[55:85, 8:22] = 14
        output_labels[55:85, 58:72] = 15

        parser = _schp_stub({"labels": output_labels}, {"labels": rough_labels})
        with patch("pipelines.schp_service.parse", parser):
            result = QwenEditPipeline._lock_uniform_garment_from_rough(
                Image.fromarray(generated), Image.fromarray(rough),
            )
        self.assertGreater(parser.call_count, 0, "garment-lock parser was never consulted")

        output = np.asarray(result)
        np.testing.assert_allclose(output[62:76, 10:20], rough[62:76, 10:20], atol=1)
        np.testing.assert_allclose(output[62:76, 60:70], rough[62:76, 60:70], atol=1)

    def test_measured_neck_skin_is_not_covered_by_locked_fabric(self):
        height, width = 120, 90
        rough = np.full((height, width, 3), 255, dtype=np.uint8)
        generated = np.full((height, width, 3), 255, dtype=np.uint8)
        skin = (120, 78, 62)
        generated[18:55, 30:60] = skin
        generated[50:75, 36:54] = skin
        rough[48:115, 8:82] = (28, 48, 92)
        generated[48:115, 8:82] = (145, 125, 100)
        generated[50:75, 36:54] = skin

        rough_labels = np.zeros((height, width), dtype=np.uint8)
        rough_labels[48:115, 8:82] = 5
        output_labels = rough_labels.copy()
        output_labels[18:55, 30:60] = 13
        # Reproduce the parser failure from the real portrait: the lower neck
        # is labelled as clothing despite matching the generated face skin.
        output_labels[55:75, 36:54] = 5

        parser = _schp_stub({"labels": output_labels}, {"labels": rough_labels})
        with patch("pipelines.schp_service.parse", parser):
            result = QwenEditPipeline._lock_uniform_garment_from_rough(
                Image.fromarray(generated), Image.fromarray(rough),
            )
        self.assertGreater(parser.call_count, 0, "garment-lock parser was never consulted")

        output = np.asarray(result)
        np.testing.assert_array_equal(output[56:64, 39:51], generated[56:64, 39:51])


class GarmentLockFailureIsLoud(unittest.TestCase):
    """An unusable mask must raise, not return the generation unchanged.

    These two paths used to `return generated` on a degenerate mask, which is
    indistinguishable from a successful lock whose warp happened to be a no-op.
    """

    def _blank_pair(self):
        blank = np.full((80, 60, 3), 255, dtype=np.uint8)
        return Image.fromarray(blank), Image.fromarray(blank.copy())

    def test_empty_garment_mask_raises(self):
        gen, rough = self._blank_pair()
        empty = np.zeros((80, 60), dtype=np.uint8)   # no clothing label anywhere
        parser = _schp_stub({"labels": empty})
        with patch("pipelines.schp_service.parse", parser):
            with self.assertRaises(RuntimeError) as ctx:
                QwenEditPipeline._lock_uniform_garment_from_rough(gen, rough)
        self.assertIn("UNIFORM_GARMENT_LOCK_REVIEW_REQUIRED", str(ctx.exception))
        self.assertGreater(parser.call_count, 0, "garment-lock parser was never consulted")

    def test_undersized_garment_mask_raises(self):
        gen, rough = self._blank_pair()
        tiny = np.zeros((80, 60), dtype=np.uint8)
        tiny[70:74, 20:24] = 5                       # 16 px, far below the 256 floor
        parser = _schp_stub({"labels": tiny})
        with patch("pipelines.schp_service.parse", parser):
            with self.assertRaises(RuntimeError) as ctx:
                QwenEditPipeline._lock_uniform_garment_from_rough(gen, rough)
        self.assertIn("UNIFORM_GARMENT_LOCK_REVIEW_REQUIRED", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
