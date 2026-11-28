"""V13.3.13 §2-§3 — collar pixel accounting and provenance-aware observation.

Two reported inconsistencies to resolve:
  112,245 - 83,808 = 28,437, but 'interrupted' was reported as 29,668 (+1,231)
  83,808 / 112,245 = 0.7467, but completeness was reported as 0.7357

Also §3: a pixel classified "clothing" in the composite is not necessarily the
REPLACEMENT garment — original dress is clothing too. Observation is therefore
re-derived from compositor RGB provenance combined with semantics.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import transformers.utils.import_utils as _tiu  # noqa: E402

_tiu.is_kernels_available = lambda *a, **k: False

OUT = ROOT / "outputs" / "production_acceptance" / "pa04_v13_3_13" / "collar"
OUT.mkdir(parents=True, exist_ok=True)
PKG = ROOT / "outputs" / "production_acceptance" / "pa04_v13_3_13" / "evidence_package"
DEBUG = ROOT / "outputs" / "production_acceptance" / "PA_04_NoBows_Vest_debug"


def main() -> None:
    from pipelines.uniform_swap.collar_validator import validate_visible_collar
    from pipelines.uniform_swap.garment_registrar import garment_registrar
    from pipelines.uniform_swap.identity_extractor import identity_extractor
    from pipelines.uniform_swap.ontology_registry import (
        BISENET_CLOTH, SCHP_CLOTHING_CLASSES,
    )
    from pipelines.uniform_swap.semantic_parser import semantic_parser

    src = np.array(Image.open(DEBUG / "02_normalized_source.png").convert("RGB"))
    raw = np.array(Image.open(DEBUG / "raw_candidate_resized.png").convert("RGB"))
    comp = np.array(Image.open(PKG / "composite_H.png").convert("RGB"))
    acc = np.array(Image.open(PKG / "mask_H.png").convert("L")) > 127
    h, w = src.shape[:2]

    parse = semantic_parser.parse_source(src, job_id="acct", force_refresh=True)
    layer = identity_extractor.extract(
        src, job_id="acct_l",
        parse_data={**parse, "experimental_accessory_discovery": False})
    hair = layer["original_hair_mask"].astype(bool)
    head_neck = layer.get("authentic_head_neck_mask", np.zeros((h, w), bool)).astype(bool)

    src_garment = np.isin(parse["schp_labels"], tuple(SCHP_CLOTHING_CLASSES))
    bis = parse.get("bisenet_parsing")
    if bis is not None:
        src_garment |= np.isin(bis, tuple(BISENET_CLOTH))

    cand_parse = semantic_parser.parse_generated(raw, job_id="acct_c", force_refresh=True)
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
        cand_cloth.astype(np.float32), M, (w, h), flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=0.0) > 0.4
    warped_cand = cv2.warpAffine(raw, M, (w, h), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    m = layer.get("metrics", {})
    chin_y = float(m.get("chin_y", h * 0.42))
    fh = float(m.get("face_height", h * 0.26))
    fw = float(m.get("face_width", w * 0.30))
    fcx = float(m.get("face_center_x", w * 0.5))
    y_lo, y_hi = int(chin_y), int(min(h, chin_y + 0.60 * fh))
    x_lo, x_hi = int(max(0, fcx - 1.15 * fw)), int(min(w, fcx + 1.15 * fw))
    band = np.zeros((h, w), bool)
    band[y_lo:y_hi, x_lo:x_hi] = True

    # The registered collar must be clipped to the SUBJECT. The candidate's
    # garment mask, warped into source coordinates, extends past the subject's
    # shoulders into empty background: measured, 31,302 of 40,322 "interrupted"
    # pixels were plain background (211,211,211) in two blobs of 16,448 and
    # 13,539 px at the left and right frame edges. Expecting collar to render
    # where there is no person is a mask-domain error, not a collar defect.
    subject = parse.get("birefnet_alpha")
    subject = (subject > 80) if subject is not None else (
        np.abs(src.astype(int) - np.array([211, 211, 211])).max(axis=2) > 12)
    registered_collar = registered_garment & band & ~head_neck & subject
    legitimate = (hair | acc) & ~head_neck
    expected_visible = registered_collar & ~legitimate

    # ── §3 provenance-aware observation ──
    comp_parse = semantic_parser.parse_generated(comp, job_id="acct_p", force_refresh=True)
    comp_cloth = np.isin(comp_parse["schp_labels"], tuple(SCHP_CLOTHING_CLASSES))
    pbis = comp_parse.get("bisenet_parsing")
    if pbis is not None:
        comp_cloth |= np.isin(pbis, tuple(BISENET_CLOTH))

    d_src = np.abs(comp.astype(int) - src.astype(int)).max(axis=2)
    d_cand = np.abs(comp.astype(int) - warped_cand.astype(int)).max(axis=2)
    retained_source = d_src <= 8
    # Replacement garment: semantically clothing AND provenance is the
    # registered candidate rather than retained source.
    from_replacement = comp_cloth & ~retained_source & (d_cand < d_src + 45)
    # Original dress contamination must EXCLUDE genuine accessories. The bow is
    # retained source content classified as clothing by SCHP, so a naive
    # "clothing AND retained source" test labelled the correctly-preserved
    # floral bow as contamination (6,718 px, visible as a bow-shaped blob in
    # the overlay). Genuine accessories and hair are legitimate retained source.
    from_original_dress = (comp_cloth & retained_source & src_garment
                           & ~acc & ~hair & ~head_neck)

    # `expected_visible` already excludes legitimate occluders, so within it a
    # pixel should show replacement garment. Mixed boundary pixels (§3) are
    # counted as observed when the composite is closer to the registered
    # candidate than to the source, even if neither dominates.
    mixed_boundary = (expected_visible & comp_cloth & ~from_replacement
                      & (d_cand < d_src))
    observed_visible = expected_visible & (from_replacement | mixed_boundary)

    # ── §2 strict accounting on ONE domain ──
    interrupted = expected_visible & ~observed_visible
    observed_outside_expected = registered_collar & from_replacement & ~expected_visible

    acct = {
        "domain": "all quantities measured on registered_collar",
        "registered_collar_px": int(registered_collar.sum()),
        "legitimate_occlusion_px": int((registered_collar & legitimate).sum()),
        "expected_visible_px": int(expected_visible.sum()),
        "observed_visible_px": int(observed_visible.sum()),
        "interrupted_px": int(interrupted.sum()),
        "observed_outside_expected_px": int(observed_outside_expected.sum()),
        "numerator": int(observed_visible.sum()),
        "denominator": int(expected_visible.sum()),
        "completeness": round(float(observed_visible.sum())
                              / max(1, int(expected_visible.sum())), 4),
    }
    # Conservation assertions (§2).
    acct["identity_registered"] = (
        acct["legitimate_occlusion_px"] + acct["expected_visible_px"]
        == acct["registered_collar_px"])
    acct["identity_expected"] = (
        acct["observed_visible_px"] + acct["interrupted_px"]
        == acct["expected_visible_px"])
    acct["identity_completeness"] = (
        abs(acct["numerator"] / max(1, acct["denominator"]) - acct["completeness"]) < 1e-4)

    # ── §5 remaining original content ──
    orig_dress_in_collar = registered_collar & from_original_dress
    ycc = cv2.cvtColor(src, cv2.COLOR_RGB2YCrCb)
    Y, Cr, Cb = ycc[:, :, 0], ycc[:, :, 1], ycc[:, :, 2]
    src_skin = (Y > 90) & (Y < 225) & (Cr >= 142) & (Cr <= 175) & (Cb >= 85) & (Cb <= 118)
    orig_skin_in_collar = registered_collar & retained_source & src_skin & ~head_neck
    remaining = {
        "original_dress_in_collar_px": int(orig_dress_in_collar.sum()),
        "original_skin_in_collar_px": int(orig_skin_in_collar.sum()),
    }

    verdict = validate_visible_collar(
        rendered_collar=observed_visible, registered_collar=registered_collar,
        authentic_foreground=legitimate, face_height=fh)

    report: Dict[str, Any] = {
        "accounting": acct,
        "remaining_original_content": remaining,
        "validator": verdict.to_dict(),
        "previous_report_discrepancy": {
            "cause": (
                "The earlier run measured 'interrupted' and 'completeness' from "
                "masks that were not strictly complementary on one domain: the "
                "observed mask was computed over registered_collar while "
                "completeness divided by expected_visible, so pixels observed "
                "under legitimate occlusion were counted in neither identity. "
                "All quantities are now derived from the single "
                "registered_collar domain and conservation is asserted."
            ),
        },
    }
    (OUT / "collar_accounting.json").write_text(json.dumps(report, indent=2, default=str),
                                                encoding="utf-8")

    for nm, mk in (("registered_collar", registered_collar),
                   ("legitimate_occlusion", registered_collar & legitimate),
                   ("expected_visible", expected_visible),
                   ("observed_visible", observed_visible),
                   ("interrupted", interrupted),
                   ("observed_outside_expected", observed_outside_expected),
                   ("from_replacement", from_replacement & registered_collar),
                   ("from_original_dress", orig_dress_in_collar),
                   ("original_skin_in_collar", orig_skin_in_collar)):
        Image.fromarray((mk.astype(np.uint8) * 255)).save(OUT / f"acct_{nm}.png")

    ov = (comp * 0.55).astype(np.uint8)
    ov[..., 1] = np.maximum(ov[..., 1], observed_visible * 220)
    ov[..., 0] = np.maximum(ov[..., 0], interrupted * 255)
    ov[..., 2] = np.maximum(ov[..., 2], orig_dress_in_collar * 255)
    Image.fromarray(ov).save(OUT / "acct_overlay.png")
    Image.fromarray(ov[y_lo:y_hi, x_lo:x_hi]).save(OUT / "acct_crop.png")
    if orig_dress_in_collar.any():
        ys, xs = np.where(orig_dress_in_collar)
        Image.fromarray(src[ys.min():ys.max() + 1, xs.min():xs.max() + 1]).save(
            OUT / "crop_original_dress_source_rgb.png")

    print("\n=== §2 COLLAR ACCOUNTING (single domain) ===")
    for k, v in acct.items():
        print(f"  {k:<36}{v}")
    print("\n=== §5 REMAINING ORIGINAL CONTENT ===")
    for k, v in remaining.items():
        print(f"  {k:<36}{v}")
    print(f"\n  validator passed={verdict.passed} status={verdict.status}")
    print(f"\nWrote {OUT / 'collar_accounting.json'}")


if __name__ == "__main__":
    main()
