"""V13.3.13 §3, §8 — whole-image dress contamination and metrics reconciliation.

Two things the review demands:

  §3  The "16 px original dress" figure was measured ONLY inside the collar
      evaluation domain. Visible fragments exist around the lower braid, well
      below that domain. Measure contamination over the WHOLE IMAGE.

  §8  Reconcile 15,646 vs 15,505 accessory px, 6,947 vs 6,806 garment overlap,
      and the 21,157 px collar-domain difference, then emit ONE authoritative
      metrics JSON generated from the exact final composite.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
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

import torch  # noqa: E402

from pipelines.uniform_swap.accessory_discovery import build_evidence, run  # noqa: E402
from pipelines.uniform_swap.config import UniformSwapConfig  # noqa: E402
from pipelines.uniform_swap.identity_extractor import identity_extractor  # noqa: E402
from pipelines.uniform_swap.ontology_registry import (  # noqa: E402
    BISENET_CLOTH, SCHP_CLOTHING_CLASSES,
)
from pipelines.uniform_swap.ownership_boundary_refinement import refine_ownership  # noqa: E402
from pipelines.uniform_swap.semantic_parser import semantic_parser  # noqa: E402
import pipelines.uniform_swap.compositor as COMP  # noqa: E402

BASE = ROOT / "outputs" / "production_acceptance" / "pa04_v13_3_13"
OUT = BASE / "dress_contamination"
OUT.mkdir(parents=True, exist_ok=True)

DEBUG = ROOT / "outputs" / "production_acceptance" / "PA_04_NoBows_Vest_debug"
SRC = DEBUG / "02_normalized_source.png"
RAW = DEBUG / "raw_candidate_resized.png"
BG = (211, 211, 211)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    return sha256_bytes(p.read_bytes())


def git(*a: str) -> str:
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True,
                          text=True, check=False).stdout.strip()


def main() -> None:
    src = np.array(Image.open(SRC).convert("RGB"))
    raw = np.array(Image.open(RAW).convert("RGB"))
    h, w = src.shape[:2]

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    parse = semantic_parser.parse_source(src, job_id="dress", force_refresh=True)
    layer = identity_extractor.extract(
        src, job_id="dress_l",
        parse_data={**parse, "experimental_accessory_discovery": False})
    hair = layer["original_hair_mask"].astype(bool)
    head_neck = layer.get("authentic_head_neck_mask", np.zeros((h, w), bool)).astype(bool)
    garment = np.isin(parse["schp_labels"], tuple(SCHP_CLOTHING_CLASSES))
    bis = parse.get("bisenet_parsing")
    if bis is not None:
        garment |= np.isin(bis, tuple(BISENET_CLOTH))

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
    pre_refine = res["accessory_mask"]
    ref = refine_ownership(src, pre_refine, garment, hair,
                           foreground=ev.foreground, prune_detached=True)
    acc = ref.accessory_mask

    # Final composite, exactly as the package builds it.
    id_layer = dict(layer)
    id_layer["original_accessory_mask"] = acc
    id_layer["original_hair_mask"] = hair | acc
    id_layer["cues"] = {"ref_type": "vest", "has_vest": True}
    id_layer["expected_accessory_pixels"] = int(acc.sum())
    id_layer["enable_complementary_coverage"] = True
    cfg = UniformSwapConfig(compositor_version="v13_3_10", background_color=BG,
                            output_resolution=(w, h))
    cres = COMP.uniform_compositor.composite(
        raw_vae_img=Image.fromarray(raw), normalized_source_img=Image.fromarray(src),
        identity_layer=id_layer, raw_quality={}, config=cfg, job_id="dress_final")
    comp = np.array(cres["composite_img"])

    # ── §3 WHOLE-IMAGE dress contamination ──
    # A contaminating pixel: the composite retained ORIGINAL SOURCE content that
    # is original garment, is not authentic head/neck, and is not genuine hair.
    d_src = np.abs(comp.astype(int) - src.astype(int)).max(axis=2)
    retained = d_src <= 8
    contamination = retained & garment & ~head_neck & ~hair
    # Split by whether the accessory mask claimed it.
    contam_in_acc = contamination & acc
    contam_outside_acc = contamination & ~acc

    n, lbl, st, _ = cv2.connectedComponentsWithStats(contamination.astype(np.uint8))
    blobs = []
    for i in range(1, n):
        a = int(st[i, cv2.CC_STAT_AREA])
        if a < 60:
            continue
        mk = lbl == i
        blobs.append({
            "area": a,
            "bbox_xywh": [int(st[i, cv2.CC_STAT_LEFT]), int(st[i, cv2.CC_STAT_TOP]),
                          int(st[i, cv2.CC_STAT_WIDTH]), int(st[i, cv2.CC_STAT_HEIGHT])],
            "source_rgb_median": np.median(src[mk], axis=0).astype(int).tolist(),
            "claimed_by_accessory_px": int((mk & acc).sum()),
            "touches_hair": bool((cv2.dilate(mk.astype(np.uint8),
                                             np.ones((9, 9), np.uint8)) > 0) [hair].any()),
        })
    blobs.sort(key=lambda d: -d["area"])

    collar_domain_px = 0
    cacct = BASE / "collar" / "collar_accounting.json"
    if cacct.exists():
        collar_domain_px = json.loads(cacct.read_text(encoding="utf-8"))[
            "accounting"]["registered_collar_px"]

    report: Dict[str, Any] = {
        "whole_image_dress_contamination": {
            "total_px": int(contamination.sum()),
            "claimed_by_accessory_mask_px": int(contam_in_acc.sum()),
            "outside_accessory_mask_px": int(contam_outside_acc.sum()),
            "blobs_over_60px": len(blobs),
            "largest_blobs": blobs[:12],
            "note": (
                "The previously reported 16 px was measured ONLY inside the "
                "collar evaluation domain (registered_collar). This figure is "
                "the whole image and is the correct basis for the visible "
                "fragments around the lower braid."
            ),
            "collar_domain_px_for_reference": collar_domain_px,
        },
        "authoritative_metrics": {
            "accessory_px": int(acc.sum()),
            "accessory_px_before_refinement": int(pre_refine.sum()),
            "refinement_removed_px": int((pre_refine & ~acc).sum()),
            "semantic_garment_overlap_px": int((acc & garment).sum()),
            "hair_px": int(hair.sum()),
            "uncertain_px": int(ref.uncertain_mask.sum()),
        },
        "provenance": {
            "git_commit": git("rev-parse", "HEAD"),
            "git_branch": git("rev-parse", "--abbrev-ref", "HEAD"),
            "working_tree_clean": git("status", "--porcelain") == "",
            "source_sha256": sha256_file(SRC),
            "candidate_sha256": sha256_file(RAW),
            "final_composite_sha256": sha256_bytes(comp.tobytes()),
            "output_dimensions": [w, h],
            "inference_mode": "cached candidate (NOT fresh diffusion)",
            "flags": {
                "enable_complementary_coverage": True,
                "enable_partitioning": True,
                "enable_texture_evidence": True,
                "production_defaults_changed": False,
            },
            "peak_torch_allocated_gb": (
                round(torch.cuda.max_memory_allocated() / 2 ** 30, 3)
                if torch.cuda.is_available() else None),
        },
    }
    (OUT / "authoritative_metrics.json").write_text(
        json.dumps(report, indent=2, default=str), encoding="utf-8")

    Image.fromarray(comp).save(OUT / "final_composite.png")
    Image.fromarray((contamination.astype(np.uint8) * 255)).save(
        OUT / "mask_whole_image_dress_contamination.png")
    ov = (comp * 0.5).astype(np.uint8)
    ov[..., 0] = np.maximum(ov[..., 0], contamination * 255)
    ov[..., 1] = np.maximum(ov[..., 1], (acc & ~contamination) * 200)
    Image.fromarray(ov).save(OUT / "overlay_dress_contamination_red_accessory_green.png")
    if blobs:
        x, y, bw, bh = blobs[0]["bbox_xywh"]
        pad = 40
        y1, y2 = max(0, y - pad), min(h, y + bh + pad)
        x1, x2 = max(0, x - pad), min(w, x + bw + pad)
        Image.fromarray(comp[y1:y2, x1:x2]).save(OUT / "crop_largest_contamination.png")
        Image.fromarray(src[y1:y2, x1:x2]).save(OUT / "crop_largest_contamination_source.png")

    wi = report["whole_image_dress_contamination"]
    print("\n=== §3 WHOLE-IMAGE DRESS CONTAMINATION ===")
    print(f"  total px                      {wi['total_px']}")
    print(f"  claimed by accessory mask     {wi['claimed_by_accessory_mask_px']}")
    print(f"  outside accessory mask        {wi['outside_accessory_mask_px']}")
    print(f"  blobs > 60px                  {wi['blobs_over_60px']}")
    print(f"  (collar domain was only       {collar_domain_px} px)")
    print("\n  largest contamination blobs:")
    for b in blobs[:8]:
        print(f"    area={b['area']:>6} at {b['bbox_xywh']} rgb={b['source_rgb_median']} "
              f"acc_claimed={b['claimed_by_accessory_px']:>5} hair={b['touches_hair']}")
    am = report["authoritative_metrics"]
    print("\n=== §8 AUTHORITATIVE METRICS (from the exact final composite) ===")
    for k, v in am.items():
        print(f"  {k:<36}{v}")
    print(f"\nWrote {OUT / 'authoritative_metrics.json'}")


if __name__ == "__main__":
    main()
