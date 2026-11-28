"""Regression coverage for opt-in ownership and source-alpha rejection."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from PIL import Image

from pipelines.uniform_swap.accessory_discovery import run
from pipelines.uniform_swap.compositor import uniform_compositor
from pipelines.uniform_swap.config import UniformSwapConfig
from pipelines.uniform_swap.experimental_hair_ownership import (
    Ownership, apply_ownership_alpha, resolve_hair_ownership,
)
from pipelines.uniform_swap.garment_registrar import garment_registrar
from pipelines.uniform_swap.semantic_parser import semantic_parser
from tests.fixtures_accessory_v2 import neg_checked_garment, pos_checked_bow
from tests.test_accessory_v2 import _ev


class ExperimentalHairOwnershipTests(TestCase):
    def test_checked_garment_and_checked_bow(self):
        for fixture in (neg_checked_garment(), pos_checked_bow()):
            for followup in (False, True):
                with self.subTest(fixture=fixture.name, followup=followup):
                    self.assert_checked_fixture(fixture, followup)

    def assert_checked_fixture(self, fixture, followup):
        hair, garment, face = fixture.hair_mask, fixture.garment_mask, fixture.face_mask
        accessory = run(_ev(fixture), enable_texture_evidence=True)["accessory_mask"]
        corrected = resolve_hair_ownership(
            fixture.rgb, hair=hair, accessory=accessory, legacy_accessory=accessory,
            schp=np.where(face, 13, np.where(hair, 2, np.where(garment, 5, 0))),
            bisenet=np.where(face, 1, np.where(hair, 17, np.where(garment, 16, 0))),
            matte=fixture.foreground_alpha, head_neck=face, face=face,
            garment_alpha=garment.astype(np.uint8) * 255, mode="D",
            safeguard_transfer=followup, recover_accessory=followup)
        if fixture.kind == "negative":
            self.assertTrue((accessory & fixture.forbidden).any())
            self.assertFalse(((corrected.hair | corrected.accessory) & fixture.forbidden).any())
        else:
            self.assertTrue(np.array_equal(corrected.accessory & fixture.accessory_truth,
                                           accessory & fixture.accessory_truth))
        self.assertTrue(np.array_equal(corrected.hair, hair))

    def test_skin_cannot_return_after_alpha_blur(self):
        mask = np.ones((11, 11), bool)
        empty = np.zeros_like(mask)
        reject = empty.copy()
        reject[5, 5] = True
        keep = mask & ~reject
        opaque = np.full(mask.shape, 255, np.uint8)
        ownership = Ownership(keep, empty, reject, empty, empty)
        skin, joint = apply_ownership_alpha(ownership, opaque, empty, mask, opaque, opaque, mode="D")
        self.assertEqual((skin[5, 5], joint[5, 5]), (0, 0))
        self.assertEqual((skin[5, 1], joint[5, 1]), (255, 255))

    def test_compositor_opt_in_rejects_skin_and_preserves_face(self):
        shape = (64, 64)
        face = np.zeros(shape, bool)
        face[8:28, 20:44] = True
        hair = np.zeros(shape, bool)
        hair[5:8, 20:44] = True
        hair[32:39, 40:47] = True
        schp = np.full(shape, 5, np.uint8)
        bisenet = np.full(shape, 16, np.uint8)
        schp[face], bisenet[face] = 13, 1
        schp[5:8, 20:44], bisenet[5:8, 20:44] = 2, 17
        matte = np.full(shape, 255, np.uint8)
        source = np.tile(np.array([70, 75, 115], np.uint8), (*shape, 1))
        source[face | hair] = [190, 146, 121]
        source[5:8, 20:44] = [39, 28, 23]
        raw = np.tile(np.array([22, 30, 61], np.uint8), (*shape, 1))
        empty = np.zeros(shape, bool)
        base = {
            "original_hair_mask": hair, "original_accessory_mask": empty,
            "authentic_head_neck_mask": face, "original_face_mask": face,
            "birefnet_alpha": matte, "enable_complementary_coverage": True,
        }
        candidate_parse = {
            "schp_labels": np.full(shape, 5, np.uint8),
            "bisenet_res": {"parsing": np.full(shape, 16, np.uint8)},
            "birefnet_alpha": matte,
        }
        config = UniformSwapConfig(compositor_version="v13_3_10",
                                   output_resolution=(64, 64), background_color=(211, 211, 211))
        with (TemporaryDirectory() as temp,
              patch.object(semantic_parser, "parse_source", return_value=candidate_parse),
              patch.object(garment_registrar, "_get_app", return_value=None),
              patch.object(garment_registrar, "compute_registration_matrix",
                           return_value=(np.eye(2, 3), 1.0, 0.0, 0.0))):
            def render(layer):
                result = uniform_compositor.composite(
                    Image.fromarray(raw), Image.fromarray(source), layer, {}, config,
                    debug_dir=Path(temp))
                return np.asarray(result["composite_img"]), result["actions"]

            baseline, baseline_actions = render(dict(base))
            corrected, actions = render({
                **base, "experimental_hair_ownership": {
                    "mode": "D", "schp": schp, "bisenet": bisenet,
                    "legacy_accessory": empty,
                },
            })
        self.assertNotIn("experimental_hair_ownership", baseline_actions)
        self.assertIn("experimental_hair_ownership", actions)
        self.assertTrue(np.array_equal(baseline[face], corrected[face]))
        self.assertTrue(np.array_equal(baseline[35, 43], source[35, 43]))
        self.assertTrue(np.array_equal(corrected[35, 43], raw[35, 43]))
