"""V13.3.13 §3 — trace the final RGB provenance of the skin-coloured patch.

Does NOT assume a cause. For every pixel in the affected region, determine which
layer its final RGB actually came from by comparing the composite against each
candidate source, then cross-reference the ownership masks that could have put
it there.
"""
from __future__ import annotations

import json
import logging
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

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("skin_patch")

PKG = ROOT / "outputs" / "production_acceptance" / "pa04_v13_3_13" / "evidence_package"
OUT = ROOT / "outputs" / "production_acceptance" / "pa04_v13_3_13" / "skin_patch"
OUT.mkdir(parents=True, exist_ok=True)

DEBUG = ROOT / "outputs" / "production_acceptance" / "PA_04_NoBows_Vest_debug"
SRC = DEBUG / "02_normalized_source.png"
RAW = DEBUG / "raw_candidate_resized.png"

# Region where the collar/vest should be but skin appears (from right_collar crop).
PATCH_ROI = (540, 760, 400, 660)


def skin_like(rgb: np.ndarray) -> np.ndarray:
    """YCrCb skin detection, the same family the pipeline uses elsewhere."""
    y = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
    cr, cb = y[:, :, 1], y[:, :, 2]
    return (cr >= 130) & (cr <= 180) & (cb >= 70) & (cb <= 135)


def main() -> None:
    from pipelines.uniform_swap.identity_extractor import identity_extractor
    from pipelines.uniform_swap.ontology_registry import (
        BISENET_CLOTH, SCHP_CLOTHING_CLASSES,
    )
    from pipelines.uniform_swap.semantic_parser import semantic_parser

    src = np.array(Image.open(SRC).convert("RGB"))
    raw = np.array(Image.open(RAW).convert("RGB"))
    comp_g = np.array(Image.open(PKG / "composite_G.png").convert("RGB"))
    comp_l = np.array(Image.open(PKG / "composite_legacy.png").convert("RGB"))
    mask_g = np.array(Image.open(PKG / "mask_G.png").convert("L")) > 127
    h, w = src.shape[:2]

    y1, y2, x1, x2 = PATCH_ROI
    roi = np.zeros((h, w), bool)
    roi[y1:y2, x1:x2] = True

    parse = semantic_parser.parse_source(src, job_id="skin", force_refresh=True)
    layer = identity_extractor.extract(
        src, job_id="skin_l",
        parse_data={**parse, "experimental_accessory_discovery": False})
    garment = np.isin(parse["schp_labels"], tuple(SCHP_CLOTHING_CLASSES))
    bis = parse.get("bisenet_parsing")
    if bis is not None:
        garment |= np.isin(bis, tuple(BISENET_CLOTH))

    hair = layer["original_hair_mask"].astype(bool)
    face = layer.get("original_face_mask", np.zeros((h, w), bool)).astype(bool)
    neck = layer.get("original_neck_mask", np.zeros((h, w), bool)).astype(bool)
    head_neck = layer.get("authentic_head_neck_mask", np.zeros((h, w), bool)).astype(bool)

    # Where does the composite differ from the raw candidate (i.e. source was
    # pasted over the generated uniform)?
    d_src = np.abs(comp_g.astype(int) - src.astype(int)).max(axis=2)
    d_raw = np.abs(comp_g.astype(int) - raw.astype(int)).max(axis=2)
    from_source = (d_src <= 8) & (d_raw > 20)
    from_raw = (d_raw <= 8) & (d_src > 20)
    from_both = (d_src <= 8) & (d_raw <= 8)
    from_neither = (d_src > 8) & (d_raw > 20)

    skin_comp = skin_like(comp_g)
    # The defect: skin-coloured in the composite, where the raw candidate had
    # garment, inside the region the uniform should cover.
    raw_garment_like = ~skin_like(raw)
    defect = roi & skin_comp & raw_garment_like & ~head_neck

    report: Dict[str, Any] = {
        "patch_roi": list(PATCH_ROI),
        "roi_px": int(roi.sum()),
        "defect_px": int(defect.sum()),
        "provenance_of_defect_px": {
            "from_original_source": int((defect & from_source).sum()),
            "from_raw_candidate": int((defect & from_raw).sum()),
            "identical_in_both": int((defect & from_both).sum()),
            "from_neither_blended": int((defect & from_neither).sum()),
        },
        "ownership_of_defect_px": {
            "in_accessory_mask_G": int((defect & mask_g).sum()),
            "in_hair_mask": int((defect & hair).sum()),
            "in_face_mask": int((defect & face).sum()),
            "in_neck_mask": int((defect & neck).sum()),
            "in_authentic_head_neck": int((defect & head_neck).sum()),
            "in_semantic_garment": int((defect & garment).sum()),
            "in_no_mask_at_all": int((defect & ~mask_g & ~hair & ~face
                                      & ~neck & ~head_neck & ~garment).sum()),
        },
        "source_was_skin_there": int((defect & skin_like(src)).sum()),
        "legacy_has_same_defect_px": int(
            (roi & skin_like(comp_l) & raw_garment_like & ~head_neck).sum()),
    }

    # Exports
    for name, m in (("defect", defect), ("roi", roi), ("from_source", from_source & roi),
                    ("from_raw", from_raw & roi), ("accessory_G", mask_g & roi),
                    ("authentic_head_neck", head_neck & roi),
                    ("semantic_garment", garment & roi)):
        Image.fromarray((m.astype(np.uint8) * 255)).save(OUT / f"mask_{name}.png")

    # Provenance map: red = source, green = raw candidate, blue = blended.
    prov = np.zeros((h, w, 3), np.uint8)
    prov[..., 0] = (from_source * 255).astype(np.uint8)
    prov[..., 1] = (from_raw * 255).astype(np.uint8)
    prov[..., 2] = (from_neither * 255).astype(np.uint8)
    Image.fromarray(prov).save(OUT / "provenance_map_full.png")
    Image.fromarray(prov[y1:y2, x1:x2]).save(OUT / "provenance_map_roi.png")

    for name, img in (("source", src), ("raw_candidate", raw),
                      ("composite_G", comp_g), ("composite_legacy", comp_l)):
        Image.fromarray(img[y1:y2, x1:x2]).save(OUT / f"crop_{name}.png")
    Image.fromarray((defect[y1:y2, x1:x2].astype(np.uint8) * 255)).save(
        OUT / "crop_defect_mask.png")

    (OUT / "skin_patch_trace.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== SKIN PATCH RGB PROVENANCE ===")
    print(f"ROI {PATCH_ROI}  ({report['roi_px']} px)")
    print(f"defect pixels (skin-coloured where uniform expected): {report['defect_px']}")
    print("\n  final RGB came from:")
    for k, v in report["provenance_of_defect_px"].items():
        print(f"    {k:<28}{v:>8}")
    print("\n  which mask claimed them:")
    for k, v in report["ownership_of_defect_px"].items():
        print(f"    {k:<28}{v:>8}")
    print(f"\n  source was skin there: {report['source_was_skin_there']}")
    print(f"  legacy same-defect px : {report['legacy_has_same_defect_px']}")
    print(f"\nWrote {OUT / 'skin_patch_trace.json'}")


if __name__ == "__main__":
    main()
