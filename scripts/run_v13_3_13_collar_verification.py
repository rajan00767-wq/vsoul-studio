"""V13.3.13 §6 — collar visibility verification on real PA_04.

Separates AUTHENTIC SOURCE OWNERSHIP from TARGET GARMENT VISIBILITY:

    expected_visible_collar = registered_collar AND NOT legitimate_occluder

where a legitimate occluder is genuine hair/braid or a genuine accessory —
NOT original chest skin and NOT original dress fragments. Those are exactly the
things that must never count as occlusion, because the replacement garment is
supposed to cover them.

Runs the seven collar fixtures and the real PA_04 case, and traces final RGB
ownership wherever the collar is interrupted.
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from typing import Any, Dict

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import transformers.utils.import_utils as _tiu  # noqa: E402

_tiu.is_kernels_available = lambda *a, **k: False

from pipelines.uniform_swap.collar_validator import validate_visible_collar  # noqa: E402

OUT = ROOT / "outputs" / "production_acceptance" / "pa04_v13_3_13" / "collar"
OUT.mkdir(parents=True, exist_ok=True)

PKG = ROOT / "outputs" / "production_acceptance" / "pa04_v13_3_13" / "evidence_package"
DEBUG = ROOT / "outputs" / "production_acceptance" / "PA_04_NoBows_Vest_debug"
SRC = DEBUG / "02_normalized_source.png"
RAW = DEBUG / "raw_candidate_resized.png"
BG = (211, 211, 211)


def run_fixtures() -> Dict[str, Any]:
    """The seven synthetic collar fixtures (§6)."""
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromName("tests.test_collar_validator")
    buf = []

    class Collect(unittest.TextTestResult):
        def addSuccess(self, test):
            super().addSuccess(test)
            buf.append((str(test), "PASS"))

        def addFailure(self, test, err):
            super().addFailure(test, err)
            buf.append((str(test), "FAIL"))

        def addError(self, test, err):
            super().addError(test, err)
            buf.append((str(test), "ERROR"))

    runner = unittest.TextTestRunner(
        stream=open(ROOT / "scratch" / "collar_fixtures.log", "w", encoding="utf-8"),
        resultclass=Collect, verbosity=0)
    res = runner.run(suite)
    return {
        "tests_run": res.testsRun,
        "failures": len(res.failures),
        "errors": len(res.errors),
        "results": [{"test": t, "status": s} for t, s in buf],
        "all_passed": res.wasSuccessful(),
    }


def main() -> None:
    from pipelines.uniform_swap.garment_registrar import garment_registrar
    from pipelines.uniform_swap.identity_extractor import identity_extractor
    from pipelines.uniform_swap.ontology_registry import (
        BISENET_CLOTH, SCHP_CLOTHING_CLASSES,
    )
    from pipelines.uniform_swap.semantic_parser import semantic_parser

    report: Dict[str, Any] = {}
    report["fixtures"] = run_fixtures()

    src = np.array(Image.open(SRC).convert("RGB"))
    raw = np.array(Image.open(RAW).convert("RGB"))
    comp = np.array(Image.open(PKG / "composite_H.png").convert("RGB"))
    acc = np.array(Image.open(PKG / "mask_H.png").convert("L")) > 127
    h, w = src.shape[:2]

    parse = semantic_parser.parse_source(src, job_id="collar", force_refresh=True)
    layer = identity_extractor.extract(
        src, job_id="collar_l",
        parse_data={**parse, "experimental_accessory_discovery": False})
    hair = layer["original_hair_mask"].astype(bool)
    head_neck = layer.get("authentic_head_neck_mask", np.zeros((h, w), bool)).astype(bool)

    src_garment = np.isin(parse["schp_labels"], tuple(SCHP_CLOTHING_CLASSES))
    bis = parse.get("bisenet_parsing")
    if bis is not None:
        src_garment |= np.isin(bis, tuple(BISENET_CLOTH))

    # ── TARGET garment geometry, from the registered candidate ──
    cand_parse = semantic_parser.parse_generated(raw, job_id="collar_cand", force_refresh=True)
    cand_cloth = np.isin(cand_parse["schp_labels"], tuple(SCHP_CLOTHING_CLASSES))
    cbis = cand_parse.get("bisenet_parsing")
    if cbis is not None:
        cand_cloth |= np.isin(cbis, tuple(BISENET_CLOTH))

    try:
        M = garment_registrar.compute_registration_matrix(src, raw)
        if isinstance(M, dict):
            M = M.get("matrix", M.get("M"))
        M = np.asarray(M, dtype=np.float32)[:2, :]
    except Exception:
        M = np.float32([[1, 0, 0], [0, 1, 0]])
    registered_garment = cv2.warpAffine(
        cand_cloth.astype(np.float32), M, (w, h),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0) > 0.4

    # Collar band.
    #
    # A first version took the whole registered garment within a horizontal
    # band below the chin. That measured 245,759 px — the entire shirt and
    # vest across the full frame width — and counted the subject's NECK as
    # "interrupted collar", since the neck is correctly skin and not garment.
    # The resulting 0.4792 completeness was a harness artifact, not a defect.
    #
    # The collar is the garment immediately AROUND the neck opening: within a
    # bounded horizontal span of the face centre, and only where the garment
    # actually is. Authentic head/neck is excluded outright, because skin there
    # is correct and is not the collar failing to render.
    m = layer.get("metrics", {})
    chin_y = float(m.get("chin_y", h * 0.42))
    fh = float(m.get("face_height", h * 0.26))
    fw = float(m.get("face_width", w * 0.30))
    fcx = float(m.get("face_center_x", w * 0.5))

    band = np.zeros((h, w), bool)
    y_lo = int(chin_y)
    y_hi = int(min(h, chin_y + 0.60 * fh))
    x_lo = int(max(0, fcx - 1.15 * fw))
    x_hi = int(min(w, fcx + 1.15 * fw))
    band[y_lo:y_hi, x_lo:x_hi] = True
    registered_collar = registered_garment & band & ~head_neck

    # ── Legitimate vs illegitimate occluders (§6) ──
    legitimate = (hair | acc) & ~head_neck          # genuine braid + accessories
    # Illegitimate: original chest skin and original dress that are NOT
    # authentic head/neck. These must never prevent the collar from rendering.
    ycc = cv2.cvtColor(src, cv2.COLOR_RGB2YCrCb)
    Y, Cr, Cb = ycc[:, :, 0], ycc[:, :, 1], ycc[:, :, 2]
    src_skin = (Y > 90) & (Y < 225) & (Cr >= 142) & (Cr <= 175) & (Cb >= 85) & (Cb <= 118)
    illegitimate = ((src_skin & ~head_neck) | src_garment) & ~legitimate

    expected_visible = registered_collar & ~legitimate

    # ── OBSERVED: where does the composite actually show target garment? ──
    #
    # A nearest-source test (`d_raw < d_src`) was wrong: the compositor
    # tone-finishes the candidate, so correctly-rendered collar fabric is not
    # numerically closest to the raw candidate and the real collar was reported
    # "interrupted". What actually matters is whether the pixel shows GARMENT
    # rather than retained original content, so test semantic identity instead:
    # the composite is parsed, and a pixel counts as observed collar when the
    # composite itself renders clothing there.
    comp_parse = semantic_parser.parse_generated(comp, job_id="collar_comp",
                                                 force_refresh=True)
    comp_cloth = np.isin(comp_parse["schp_labels"], tuple(SCHP_CLOTHING_CLASSES))
    pbis = comp_parse.get("bisenet_parsing")
    if pbis is not None:
        comp_cloth |= np.isin(pbis, tuple(BISENET_CLOTH))
    # Retained original content: composite still matches the SOURCE closely and
    # differs from what the garment should be.
    retained_source = (np.abs(comp.astype(int) - src.astype(int)).max(axis=2) <= 8)
    observed_collar = registered_collar & comp_cloth & ~retained_source

    interrupted = expected_visible & ~observed_collar
    illegit_interrupt = interrupted & illegitimate

    stats = {
        "registered_collar_px": int(registered_collar.sum()),
        "legitimate_occlusion_px": int((registered_collar & legitimate).sum()),
        "expected_visible_px": int(expected_visible.sum()),
        "observed_visible_px": int(observed_collar.sum()),
        "visible_completeness": round(
            float((expected_visible & observed_collar).sum())
            / max(1, int(expected_visible.sum())), 4),
        "interrupted_px": int(interrupted.sum()),
        "interrupted_by_illegitimate_px": int(illegit_interrupt.sum()),
        "interrupted_by_original_skin_px": int(
            (interrupted & src_skin & ~head_neck).sum()),
        "interrupted_by_original_dress_px": int(
            (interrupted & src_garment & ~legitimate).sum()),
    }

    verdict = validate_visible_collar(
        rendered_collar=observed_collar,
        registered_collar=registered_collar,
        authentic_foreground=legitimate,
        face_height=fh,
    )
    report["pa04"] = {"measurements": stats, "validator": verdict.to_dict()}

    for nm, mk in (("registered_collar", registered_collar),
                   ("legitimate_occlusion", registered_collar & legitimate),
                   ("expected_visible", expected_visible),
                   ("observed_visible", observed_collar),
                   ("interrupted", interrupted),
                   ("interrupted_illegitimate", illegit_interrupt)):
        Image.fromarray((mk.astype(np.uint8) * 255)).save(OUT / f"mask_{nm}.png")

    # Overlay: green expected, red interrupted.
    ov = (comp * 0.55).astype(np.uint8)
    ov[..., 1] = np.maximum(ov[..., 1], (expected_visible & observed_collar) * 220)
    ov[..., 0] = np.maximum(ov[..., 0], interrupted * 255)
    Image.fromarray(ov).save(OUT / "overlay_collar_visibility.png")
    Image.fromarray(ov[y_lo:y_hi, x_lo:x_hi]).save(OUT / "crop_collar_visibility.png")

    (OUT / "collar_verification.json").write_text(
        json.dumps(report, indent=2, default=str), encoding="utf-8")

    f = report["fixtures"]
    print("\n=== §6 COLLAR FIXTURES ===")
    print(f"  {f['tests_run']} tests, {f['failures']} failures, "
          f"{f['errors']} errors -> all_passed={f['all_passed']}")

    print("\n=== §6 PA_04 COLLAR VISIBILITY ===")
    for k, v in stats.items():
        print(f"  {k:<38}{v}")
    print(f"\n  validator: passed={verdict.passed} status={verdict.status}")
    for k, v in verdict.sub_metrics.items():
        print(f"    {k:<26}{v['status']:<14}score={v['score']}")
    print(f"\nWrote {OUT / 'collar_verification.json'}")


if __name__ == "__main__":
    main()
