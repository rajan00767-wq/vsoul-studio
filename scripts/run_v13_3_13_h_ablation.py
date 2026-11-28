"""V13.3.13 §5 — controlled ablation of the three Configuration H corrections.

  A  G unchanged (no skin evidence, unconditional hair protection)
  B  G + skin evidence only
  C  G + evidence-based hair protection only
  D  G + active skin removal in refinement only
  E  H (all three)

Attributes the 4,727 px skin-patch removal and the dress-contamination removal
to specific operations rather than assuming skin evidence did everything.

Toggles are applied by monkeypatching module-level state, so one code path is
measured throughout.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import transformers.utils.import_utils as _tiu  # noqa: E402

_tiu.is_kernels_available = lambda *a, **k: False

import pipelines.uniform_swap.accessory_discovery as AD  # noqa: E402
import pipelines.uniform_swap.ownership_boundary_refinement as OBR  # noqa: E402

OUT = ROOT / "outputs" / "production_acceptance" / "pa04_v13_3_13" / "h_ablation"
OUT.mkdir(parents=True, exist_ok=True)

DEBUG = ROOT / "outputs" / "production_acceptance" / "PA_04_NoBows_Vest_debug"
SRC = DEBUG / "02_normalized_source.png"
# The diagnosed skin patch, from the provenance trace.
SKIN_PATCH = (790, 923, 439, 552)
BOW_ROI = (700, 980, 520, 720)


def real_evidence():
    from pipelines.uniform_swap.identity_extractor import identity_extractor
    from pipelines.uniform_swap.ontology_registry import BISENET_CLOTH, SCHP_CLOTHING_CLASSES
    from pipelines.uniform_swap.semantic_parser import semantic_parser

    rgb = np.array(Image.open(SRC).convert("RGB"))
    h, w = rgb.shape[:2]
    parse = semantic_parser.parse_source(rgb, job_id="hab", force_refresh=True)
    layer = identity_extractor.extract(
        rgb, job_id="hab_b", parse_data={**parse, "experimental_accessory_discovery": False})
    garment = np.isin(parse["schp_labels"], tuple(SCHP_CLOTHING_CLASSES))
    bis = parse.get("bisenet_parsing")
    if bis is not None:
        garment |= np.isin(bis, tuple(BISENET_CLOTH))
    return rgb, parse, layer, garment


def build(rgb, parse, layer, garment, skin_evidence: bool):
    """Evidence with the skin cue optionally neutralised."""
    h, w = rgb.shape[:2]
    m = layer.get("metrics", {})
    ev = AD.build_evidence(
        rgb=rgb, hair_mask=layer["original_hair_mask"].astype(bool), garment_mask=garment,
        face_mask=layer.get("original_face_mask", np.zeros((h, w), bool)).astype(bool),
        neck_mask=layer.get("original_neck_mask", np.zeros((h, w), bool)).astype(bool),
        face_center=(float(m.get("face_center_x", w * .5)), h * .28),
        face_height=float(m.get("face_height", h * .26)),
        face_width=float(m.get("face_width", w * .3)),
        chin_y=float(m.get("chin_y", h * .42)),
        hair_prob=parse.get("schp_hair_prob"),
        garment_prob=parse.get("schp_clothing_prob"),
        foreground_alpha=parse.get("birefnet_alpha"))
    if not skin_evidence:
        # Pre-fix behaviour: no skin mask at all.
        ev.skin = np.zeros(rgb.shape[:2], dtype=bool)
    return ev


def main() -> None:
    rgb, parse, layer, garment = real_evidence()
    h, w = rgb.shape[:2]
    hair = layer["original_hair_mask"].astype(bool)
    legacy = layer["original_accessory_mask"].astype(bool)

    patch = np.zeros((h, w), bool)
    patch[SKIN_PATCH[0]:SKIN_PATCH[1], SKIN_PATCH[2]:SKIN_PATCH[3]] = True
    bow = np.zeros((h, w), bool)
    bow[BOW_ROI[0]:BOW_ROI[1], BOW_ROI[2]:BOW_ROI[3]] = True

    orig_skin_removal = OBR.refine_region

    arms = {
        "A_G_unchanged": dict(skin_ev=False, hair_evidence=False, skin_removal=False),
        "B_skin_evidence_only": dict(skin_ev=True, hair_evidence=False, skin_removal=False),
        "C_hair_evidence_only": dict(skin_ev=False, hair_evidence=True, skin_removal=False),
        "D_skin_removal_only": dict(skin_ev=False, hair_evidence=False, skin_removal=True),
        "E_config_H_all": dict(skin_ev=True, hair_evidence=True, skin_removal=True),
    }

    results: Dict[str, Any] = {}
    for name, cfg in arms.items():
        # Hair protection / skin removal toggles inside the refinement module.
        OBR.ABLATE_UNCONDITIONAL_HAIR = not cfg["hair_evidence"]
        OBR.ABLATE_SKIN_REMOVAL = not cfg["skin_removal"]

        ev = build(rgb, parse, layer, garment, cfg["skin_ev"])
        t0 = time.perf_counter()
        res = AD.run(ev, enable_texture_evidence=True, enable_partitioning=True)
        ref = OBR.refine_ownership(rgb, res["accessory_mask"], garment, hair,
                                   foreground=ev.foreground)
        dt = time.perf_counter() - t0
        mask = ref.accessory_mask

        results[name] = {
            "accessory_px": int(mask.sum()),
            "garment_overlap_px": int((mask & garment).sum()),
            "skin_patch_px": int((mask & patch).sum()),
            "bow_roi_px": int((mask & bow).sum()),
            "hair_protected_px": int(
                (mask & garment & (cv2.dilate(hair.astype(np.uint8),
                                              np.ones((9, 9), np.uint8)) > 0)).sum()),
            "uncertain_px": int(ref.uncertain_mask.sum()),
            "runtime_s": round(dt, 3),
        }
        Image.fromarray((mask.astype(np.uint8) * 255)).save(OUT / f"mask_{name}.png")
        y1, y2, x1, x2 = SKIN_PATCH
        Image.fromarray(rgb[y1:y2, x1:x2] * mask[y1:y2, x1:x2, None]).save(
            OUT / f"patch_{name}.png")

    OBR.ABLATE_UNCONDITIONAL_HAIR = False
    OBR.ABLATE_SKIN_REMOVAL = False

    base = results["A_G_unchanged"]
    attribution = {}
    for name in ("B_skin_evidence_only", "C_hair_evidence_only", "D_skin_removal_only"):
        r = results[name]
        attribution[name] = {
            "skin_patch_removed_px": base["skin_patch_px"] - r["skin_patch_px"],
            "skin_patch_removed_pct": round(
                100.0 * (base["skin_patch_px"] - r["skin_patch_px"])
                / max(1, base["skin_patch_px"]), 1),
            "garment_overlap_removed_px": base["garment_overlap_px"] - r["garment_overlap_px"],
        }

    report = {
        "legacy_reference": {
            "accessory_px": int(legacy.sum()),
            "skin_patch_px": int((legacy & patch).sum()),
            "bow_roi_px": int((legacy & bow).sum()),
        },
        "arms": results,
        "attribution_vs_A": attribution,
        "skin_patch_roi": list(SKIN_PATCH),
    }
    (OUT / "h_ablation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== §5 CONFIGURATION H ABLATION ===")
    print(f"legacy: acc={report['legacy_reference']['accessory_px']} "
          f"skin_patch={report['legacy_reference']['skin_patch_px']} "
          f"bow={report['legacy_reference']['bow_roi_px']}\n")
    print(f"{'arm':<24}{'acc_px':>9}{'garment':>9}{'skin_patch':>12}{'bow_roi':>9}{'hair_prot':>11}{'sec':>7}")
    for k, v in results.items():
        print(f"{k:<24}{v['accessory_px']:>9}{v['garment_overlap_px']:>9}"
              f"{v['skin_patch_px']:>12}{v['bow_roi_px']:>9}"
              f"{v['hair_protected_px']:>11}{v['runtime_s']:>7.2f}")
    print("\nattribution vs A (which operation does what):")
    for k, v in attribution.items():
        print(f"  {k:<24} skin_patch -{v['skin_patch_removed_px']:>6} "
              f"({v['skin_patch_removed_pct']:>5.1f}%)   "
              f"garment_overlap -{v['garment_overlap_removed_px']:>6}")
    print(f"\nWrote {OUT / 'h_ablation.json'}")


if __name__ == "__main__":
    main()
