"""V13.3.13 §8 — trace actual per-layer alpha contribution at the neck.

Does not assume a cause. Reconstructs the compositor's own layer stack for the
neck/collar band and measures, per pixel, how much of the final RGB came from
the background canvas. Where skin and garment together cover a pixel, the
background contribution must be zero; anywhere it is not, that is the pale
outline.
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

OUT = ROOT / "outputs" / "production_acceptance" / "pa04_v13_3_13" / "neck_alpha"
OUT.mkdir(parents=True, exist_ok=True)

DEBUG = ROOT / "outputs" / "production_acceptance" / "PA_04_NoBows_Vest_debug"
SRC = DEBUG / "02_normalized_source.png"
RAW = DEBUG / "raw_candidate_resized.png"
BG = (211, 211, 211)
NECK_ROI = (470, 720, 230, 580)


def main() -> None:
    import pipelines.uniform_swap.compositor as COMP
    from pipelines.uniform_swap.config import UniformSwapConfig
    from pipelines.uniform_swap.identity_extractor import identity_extractor
    from pipelines.uniform_swap.semantic_parser import semantic_parser

    rgb = np.array(Image.open(SRC).convert("RGB"))
    raw = np.array(Image.open(RAW).convert("RGB"))
    h, w = rgb.shape[:2]

    parse = semantic_parser.parse_source(rgb, job_id="neck", force_refresh=True)
    layer = identity_extractor.extract(
        rgb, job_id="neck_l", parse_data={**parse, "experimental_accessory_discovery": False})
    layer["cues"] = {"ref_type": "vest", "has_vest": True}
    # §2: measure the Configuration H path, which enables the correction
    # explicitly. Production default remains disabled.
    layer["enable_complementary_coverage"] = True

    # Capture the compositor's internal alphas by instrumenting the blend.
    captured: Dict[str, Any] = {}
    orig_blend = COMP._blend_straight_rgba
    call = {"n": 0}

    def spy(base_rgb, base_alpha, top_rgb, top_alpha):
        call["n"] += 1
        captured[f"layer_{call['n']}_top_alpha"] = top_alpha.copy()
        captured[f"layer_{call['n']}_top_rgb"] = top_rgb.copy()
        return orig_blend(base_rgb, base_alpha, top_rgb, top_alpha)

    COMP._blend_straight_rgba = spy
    try:
        cfg = UniformSwapConfig(compositor_version="v13_3_10", background_color=BG,
                                output_resolution=(w, h))
        res = COMP.uniform_compositor.composite(
            raw_vae_img=Image.fromarray(raw), normalized_source_img=Image.fromarray(rgb),
            identity_layer=layer, raw_quality={}, config=cfg, job_id="neck_trace")
    finally:
        COMP._blend_straight_rgba = orig_blend

    comp = np.array(res["composite_img"])
    y1, y2, x1, x2 = NECK_ROI
    roi = np.zeros((h, w), bool)
    roi[y1:y2, x1:x2] = True

    # Layer 1 = garment, 2 = visible skin, 3 = hair/accessory (if present).
    g_a = captured.get("layer_1_top_alpha", np.zeros((h, w), np.uint8)).astype(np.float32) / 255
    s_a = captured.get("layer_2_top_alpha", np.zeros((h, w), np.uint8)).astype(np.float32) / 255
    j_a = captured.get("layer_3_top_alpha", np.zeros((h, w), np.uint8)).astype(np.float32) / 255

    # Porter-Duff: background survives with weight (1-g)(1-s)(1-j).
    bg_contrib = (1 - g_a) * (1 - s_a) * (1 - j_a)
    covered = (g_a > 0.02) | (s_a > 0.02) | (j_a > 0.02)
    # Defect: a pixel the subject covers, yet background still contributes.
    leak = covered & (bg_contrib > 0.05)

    # Pale outline: is the leak actually visible as background colour?
    d_bg = np.abs(comp.astype(int) - np.array(BG)).max(axis=2)
    pale = leak & (d_bg < 60)

    report: Dict[str, Any] = {
        "neck_roi": list(NECK_ROI),
        "blend_calls": call["n"],
        "whole_frame": {
            "covered_px": int(covered.sum()),
            "background_leak_px": int(leak.sum()),
            "pale_outline_px": int(pale.sum()),
            "max_bg_contribution_on_covered": round(float(bg_contrib[covered].max()), 4),
            "mean_bg_contribution_on_leak": round(
                float(bg_contrib[leak].mean()) if leak.any() else 0.0, 4),
        },
        "neck_roi_stats": {
            "covered_px": int((covered & roi).sum()),
            "background_leak_px": int((leak & roi).sum()),
            "pale_outline_px": int((pale & roi).sum()),
            "garment_alpha_mean": round(float(g_a[roi].mean()), 4),
            "skin_alpha_mean": round(float(s_a[roi].mean()), 4),
            "both_partial_px": int((roi & (g_a > 0.02) & (g_a < 0.98)
                                    & (s_a > 0.02) & (s_a < 0.98)).sum()),
        },
    }

    # Where both skin and garment are PARTIAL — the double-attenuation signature.
    double_atten = covered & (g_a > 0.02) & (g_a < 0.98) & (s_a > 0.02) & (s_a < 0.98)
    report["double_attenuation_px"] = int(double_atten.sum())
    report["double_attenuation_in_neck_px"] = int((double_atten & roi).sum())

    for nm, arr in (("garment_alpha", g_a), ("skin_alpha", s_a), ("joint_alpha", j_a),
                    ("background_contribution", bg_contrib)):
        Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8)).save(OUT / f"{nm}.png")
        Image.fromarray((np.clip(arr[y1:y2, x1:x2], 0, 1) * 255).astype(np.uint8)).save(
            OUT / f"crop_{nm}.png")
    for nm, mk in (("leak", leak), ("pale_outline", pale), ("double_attenuation", double_atten)):
        Image.fromarray((mk.astype(np.uint8) * 255)).save(OUT / f"mask_{nm}.png")
        Image.fromarray((mk[y1:y2, x1:x2].astype(np.uint8) * 255)).save(OUT / f"crop_{nm}.png")
    Image.fromarray(comp[y1:y2, x1:x2]).save(OUT / "crop_composite_before.png")
    Image.fromarray(rgb[y1:y2, x1:x2]).save(OUT / "crop_source.png")
    Image.fromarray(comp).save(OUT / "composite_before.png")

    (OUT / "neck_alpha_trace.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== §8 NECK ALPHA TRACE ===")
    print(f"blend layers captured: {call['n']}")
    print("\nwhole frame:")
    for k, v in report["whole_frame"].items():
        print(f"  {k:<36}{v}")
    print("\nneck ROI:")
    for k, v in report["neck_roi_stats"].items():
        print(f"  {k:<36}{v}")
    print(f"\ndouble attenuation px (frame): {report['double_attenuation_px']}")
    print(f"double attenuation px (neck)  : {report['double_attenuation_in_neck_px']}")
    print(f"\nWrote {OUT / 'neck_alpha_trace.json'}")


if __name__ == "__main__":
    main()
