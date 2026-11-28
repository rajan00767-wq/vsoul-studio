"""V13.3.13 §8 — hair-layer provenance ablation, and the residual skin wedge.

The dress fragments were traced to the HAIR layer, not the accessory mask. This
isolates each protected-identity layer's actual RGB contribution:

  A  Configuration H (hair + accessories preserved)
  B  hair preservation DISABLED, accessories retained
  C  accessories DISABLED, hair retained
  D  both disabled (diagnostic floor)

Arms B, C and D are DIAGNOSTIC ONLY — none is a production candidate.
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

import pipelines.uniform_swap.compositor as COMP  # noqa: E402
from pipelines.uniform_swap.accessory_discovery import build_evidence, run  # noqa: E402
from pipelines.uniform_swap.config import UniformSwapConfig  # noqa: E402
from pipelines.uniform_swap.identity_extractor import identity_extractor  # noqa: E402
from pipelines.uniform_swap.ontology_registry import (  # noqa: E402
    BISENET_CLOTH, SCHP_CLOTHING_CLASSES,
)
from pipelines.uniform_swap.ownership_boundary_refinement import refine_ownership  # noqa: E402
from pipelines.uniform_swap.semantic_parser import semantic_parser  # noqa: E402

OUT = ROOT / "outputs" / "production_acceptance" / "pa04_v13_3_13" / "hair_layer_ablation"
OUT.mkdir(parents=True, exist_ok=True)
DEBUG = ROOT / "outputs" / "production_acceptance" / "PA_04_NoBows_Vest_debug"
SRC, RAW = DEBUG / "02_normalized_source.png", DEBUG / "raw_candidate_resized.png"
BG = (211, 211, 211)
# The residual skin wedge, between collar and braid.
WEDGE = (760, 900, 470, 600)


def pinkish(rgb: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    H, S, V = hsv[:, :, 0].astype(int), hsv[:, :, 1].astype(int), hsv[:, :, 2].astype(int)
    R, G, B = rgb[:, :, 0].astype(int), rgb[:, :, 1].astype(int), rgb[:, :, 2].astype(int)
    ycc = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
    Y, Cr, Cb = ycc[:, :, 0], ycc[:, :, 1], ycc[:, :, 2]
    skin = (Y > 90) & (Y < 225) & (Cr >= 142) & (Cr <= 175) & (Cb >= 85) & (Cb <= 118)
    return (((H <= 12) | (H >= 145)) & (S > 50) & (V > 110)
            & (R - G > 45) & (B > G + 5)) & ~skin


def skinlike(rgb: np.ndarray) -> np.ndarray:
    ycc = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
    Y, Cr, Cb = ycc[:, :, 0], ycc[:, :, 1], ycc[:, :, 2]
    return (Y > 90) & (Y < 225) & (Cr >= 142) & (Cr <= 175) & (Cb >= 85) & (Cb <= 118)


def main() -> None:
    src = np.array(Image.open(SRC).convert("RGB"))
    raw = np.array(Image.open(RAW).convert("RGB"))
    h, w = src.shape[:2]

    parse = semantic_parser.parse_source(src, job_id="hla", force_refresh=True)
    layer = identity_extractor.extract(
        src, job_id="hla_l", parse_data={**parse, "experimental_accessory_discovery": False})
    garment = np.isin(parse["schp_labels"], tuple(SCHP_CLOTHING_CLASSES))
    bis = parse.get("bisenet_parsing")
    if bis is not None:
        garment |= np.isin(bis, tuple(BISENET_CLOTH))
    hair = layer["original_hair_mask"].astype(bool)

    m = layer.get("metrics", {})
    ev = build_evidence(
        rgb=src, hair_mask=hair, garment_mask=garment,
        face_mask=layer.get("original_face_mask", np.zeros((h, w), bool)).astype(bool),
        neck_mask=layer.get("original_neck_mask", np.zeros((h, w), bool)).astype(bool),
        face_center=(float(m.get("face_center_x", w * .5)), h * .28),
        face_height=float(m.get("face_height", h * .26)),
        face_width=float(m.get("face_width", w * .3)),
        chin_y=float(m.get("chin_y", h * .42)),
        hair_prob=parse.get("schp_hair_prob"),
        garment_prob=parse.get("schp_clothing_prob"),
        foreground_alpha=parse.get("birefnet_alpha"))
    res = run(ev, enable_texture_evidence=True, enable_partitioning=True)
    acc = refine_ownership(src, res["accessory_mask"], garment, hair,
                           foreground=ev.foreground).accessory_mask

    wy1, wy2, wx1, wx2 = WEDGE
    wedge = np.zeros((h, w), bool)
    wedge[wy1:wy2, wx1:wx2] = True

    arms = {
        "A_config_H": (True, True),
        "B_hair_disabled": (False, True),
        "C_accessories_disabled": (True, False),
        "D_both_disabled": (False, False),
    }
    report: Dict[str, Any] = {"note": "arms B, C, D are DIAGNOSTIC ONLY"}

    for name, (keep_hair, keep_acc) in arms.items():
        idl = dict(layer)
        hm = hair.copy() if keep_hair else np.zeros((h, w), bool)
        am = acc.copy() if keep_acc else np.zeros((h, w), bool)
        idl["original_hair_mask"] = hm | am
        idl["original_accessory_mask"] = am
        idl["cues"] = {"ref_type": "vest", "has_vest": True}
        idl["expected_accessory_pixels"] = int(am.sum())
        idl["enable_complementary_coverage"] = True
        cfg = UniformSwapConfig(compositor_version="v13_3_10", background_color=BG,
                                output_resolution=(w, h))
        comp = np.array(COMP.uniform_compositor.composite(
            raw_vae_img=Image.fromarray(raw), normalized_source_img=Image.fromarray(src),
            identity_layer=idl, raw_quality={}, config=cfg, job_id=f"hla_{name}"
        )["composite_img"])

        d_src = np.abs(comp.astype(int) - src.astype(int)).max(axis=2)
        from_source = d_src <= 8
        pink = pinkish(comp)
        report[name] = {
            "pink_px": int(pink.sum()),
            "pink_from_source_px": int((pink & from_source).sum()),
            "source_contribution_px": int(from_source.sum()),
            "skin_in_wedge_px": int((skinlike(comp) & wedge).sum()),
            "hair_layer_px": int(hm.sum()),
            "accessory_layer_px": int(am.sum()),
        }
        Image.fromarray(comp).save(OUT / f"composite_{name}.png")
        Image.fromarray(comp[wy1:wy2, wx1:wx2]).save(OUT / f"wedge_{name}.png")
        Image.fromarray((pink.astype(np.uint8) * 255)).save(OUT / f"pink_{name}.png")
        contrib = np.zeros((h, w, 3), np.uint8)
        contrib[..., 0] = (from_source * 255).astype(np.uint8)
        contrib[..., 1] = ((~from_source) * 160).astype(np.uint8)
        Image.fromarray(contrib).save(OUT / f"layer_contribution_{name}.png")

    a, b = report["A_config_H"], report["B_hair_disabled"]
    report["attribution"] = {
        "pink_removed_by_disabling_hair": a["pink_px"] - b["pink_px"],
        "pink_removed_pct": round(100.0 * (a["pink_px"] - b["pink_px"])
                                  / max(1, a["pink_px"]), 1),
        "skin_wedge_change": a["skin_in_wedge_px"] - b["skin_in_wedge_px"],
    }
    (OUT / "hair_layer_ablation.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== §8 HAIR-LAYER PROVENANCE ABLATION ===")
    print(f"{'arm':<26}{'pink':>8}{'pink_src':>10}{'src_px':>10}{'wedge_skin':>12}")
    for k in arms:
        v = report[k]
        print(f"{k:<26}{v['pink_px']:>8}{v['pink_from_source_px']:>10}"
              f"{v['source_contribution_px']:>10}{v['skin_in_wedge_px']:>12}")
    print(f"\nattribution: {report['attribution']}")
    print(f"\nWrote {OUT / 'hair_layer_ablation.json'}")


if __name__ == "__main__":
    main()
