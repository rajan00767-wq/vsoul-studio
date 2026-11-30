"""Weightless tests for the isolated FASHN build and commercial allowlist."""

import ast
import hashlib
import importlib.abc
import logging
import os
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from build_v13_3_22_fashn_parser_free import PREFIX, build, replace_block, upstream_file
from commercial_model_admission import AdmissionError, Artifact, admit, offline_environment

UPSTREAM = ROOT / "outputs/production_acceptance/v13_3_20_lab/upstream"


class AdmissionTests(unittest.TestCase):
    def test_fail_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "weights").write_bytes(b"test artifact")
            (root / "LICENSE").write_bytes(b"test notice")
            entry = Artifact(
                "weights", hashlib.sha256(b"test artifact").hexdigest(), "approved",
                "Apache-2.0", "https://example.org/license", "LICENSE",
                hashlib.sha256(b"test notice").hexdigest(),
            )
            self.assertEqual(admit(root, ("test",), {"test": entry}), {"test": root / "weights"})
            for invalid, message in (
                (replace(entry, status="restricted"), "not approved"),
                (replace(entry, status="unverified"), "not approved"),
                (replace(entry, license_url=""), "license evidence"),
                (replace(entry, sha256="0" * 64), "SHA-256 mismatch"),
                (replace(entry, path="missing"), "missing"),
                (replace(entry, notice_path="missing"), "missing"),
                (replace(entry, path="../weights"), "relative package path"),
            ):
                with self.subTest(message=message), self.assertRaisesRegex(AdmissionError, message):
                    admit(root, ("test",), {"test": invalid})
            with self.assertRaisesRegex(AdmissionError, "not approved"):
                admit(root, ("CodeFormer",), {})
            self.assertEqual(offline_environment()["HF_HUB_OFFLINE"], "1")


class RestrictedImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith(("fashn_human_parser", "fashn_vton.preprocessing.agnostic")):
            raise AssertionError(f"Restricted import attempted: {fullname}")


class UnreadableSegmentation:
    def __getattribute__(self, name):
        raise AssertionError(f"Disabled upstream masking accessed segmentation: {name}")


@unittest.skipUnless(UPSTREAM.is_dir(), "Pinned upstream checkout required")
class ConditioningTests(unittest.TestCase):
    def test_exact_conditioning(self):
        import numpy as np
        import torch
        from PIL import Image

        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "fork"
            build(UPSTREAM, destination)
            sys.path.insert(0, str(destination / "src"))
            blocker = RestrictedImports()
            sys.meta_path.insert(0, blocker)
            audit_active = True

            def forbid_restricted_open(event, args):
                if audit_active and event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
                    path = os.fsdecode(args[0]).lower().replace("-", "_").replace("\\", "/")
                    if "fashn_human_parser" in path or "/human_parser/" in path:
                        raise AssertionError(f"Restricted file accessed: {path}")

            sys.addaudithook(forbid_restricted_open)
            try:
                from fashn_vton import pipeline
                from fashn_vton.admission import AdmissionError as ForkAdmissionError
                from fashn_vton.utils import load_checkpoint
                self.assertTrue(Path(pipeline.__file__).is_relative_to(destination))

                with self.assertRaisesRegex(FileNotFoundError, "Local safetensors"):
                    load_checkpoint("fashn-ai/fashn-vton-1.5")
                with self.assertRaisesRegex(ForkAdmissionError, "not approved"):
                    pipeline.TryOnPipeline(str(destination / "missing"), device="cpu", reviewed={})

                upstream = upstream_file(UPSTREAM, f"{PREFIX}/pipeline.py")
                masking = ast.parse(upstream_file(UPSTREAM, f"{PREFIX}/preprocessing/agnostic.py"))
                names = {"_default", "create_clothing_agnostic_image", "create_garment_image"}
                functions = ast.Module(body=[node for node in masking.body
                                             if isinstance(node, ast.FunctionDef) and node.name in names], type_ignores=[])
                reference = {**vars(pipeline), "List": List, "Optional": Optional,
                             "unreadable": UnreadableSegmentation()}
                exec(compile(functions, "<upstream disabled masking>", "exec"), reference)
                source = replace_block(
                    upstream, "        # Human parsing", "        # Resize/pad for model input",
                    "        ca_image = create_clothing_agnostic_image(\n"
                    "            person_image_np.copy(), unreadable, unreadable, unreadable,\n"
                    "            disable_masking=segmentation_free, logger=self.logger)\n"
                    "        garment_image_processed = create_garment_image(\n"
                    "            garment_image_np, unreadable, unreadable,\n"
                    "            disable_masking=garment_photo_type == 'flat-lay')\n\n",
                )
                klass = next(node for node in ast.parse(source).body
                             if isinstance(node, ast.ClassDef) and node.name == "TryOnPipeline")
                call = next(node for node in klass.body if isinstance(node, ast.FunctionDef) and node.name == "__call__")
                exec(compile(ast.Module(body=[call], type_ignores=[]), "<upstream conditioning>", "exec"), reference)

                inputs = (Image.fromarray(np.arange(129 * 71 * 3, dtype=np.uint8).reshape(129, 71, 3)),
                          Image.fromarray(np.arange(59 * 113 * 3, dtype=np.uint8).reshape(59, 113, 3)))
                kwargs = dict(category="tops", garment_photo_type="flat-lay", num_samples=2, seed=42)
                for dtype in (torch.float32, torch.bfloat16):
                    captured = []

                    def sample(**values):
                        captured.append(values)
                        return [Image.new("RGB", (64, 96))] * 2

                    instance = pipeline.TryOnPipeline.__new__(pipeline.TryOnPipeline)
                    # Independent fixture pose for the source person, shared by both calls.
                    def pose(_image):
                        result = pipeline.get_dummy_dw_keypoints()
                        result["bodies"]["candidate"] += 0.1
                        return result

                    instance.__dict__.update(vars(SimpleNamespace(
                        device=torch.device("cpu"), inference_dtype=dtype, logger=logging.getLogger(__name__),
                        pre_resize=pipeline.AspectPreserveResize((96, 96), mode="fit", backend="pil"),
                        resize_pad_fn=pipeline.ResizePad((64, 96), backend="opencv"),
                        pose_model=pose, _sample=sample,
                    )))
                    expected = reference["__call__"](instance, *inputs, **kwargs)
                    actual = instance(*inputs, **kwargs)
                    self.assertEqual(set(captured[0]), set(captured[1]))
                    for name, value in captured[0].items():
                        if isinstance(value, torch.Tensor):
                            self.assertEqual(value.dtype, captured[1][name].dtype)
                            self.assertEqual(value.shape, captured[1][name].shape)
                            self.assertTrue(torch.equal(value.contiguous().view(torch.uint8),
                                                        captured[1][name].contiguous().view(torch.uint8)), name)
                        else:
                            self.assertEqual(value, captured[1][name])
                    self.assertEqual([im.size for im in expected.images], [im.size for im in actual.images])
                    for overrides in ({"category": "bottoms"}, {"garment_photo_type": "model"},
                                      {"segmentation_free": False}, {"segmentation_free": 1}):
                        with self.assertRaisesRegex(ValueError, "requires"):
                            instance(*inputs, **(kwargs | overrides))
                    self.assertEqual(len(captured), 2)
            finally:
                audit_active = False
                sys.meta_path.remove(blocker)
                sys.path.remove(str(destination / "src"))


if __name__ == "__main__":
    unittest.main()
