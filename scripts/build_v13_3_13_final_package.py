"""V13.3.13 §7, §10 — consolidated Configuration H photographic evidence package.

Builds every composite through the PRODUCTION compositor on an identical cached
Qwen candidate, exports native-resolution crops, provenance overlays and a
comparison sheet, then packages everything as
V13_3_13_CONFIGURATION_H_EVIDENCE.zip.

Cached-candidate comparison. This is NOT fresh diffusion verification.
"""
from __future__ import annotations

import json
import logging
import shutil
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import transformers.utils.import_utils as _tiu  # noqa: E402

_tiu.is_kernels_available = lambda *a, **k: False

import torch  # noqa: E402

import pipelines.uniform_swap.compositor as COMP  # noqa: E402
from pipelines.uniform_swap.accessory_discovery import build_evidence, run  # noqa: E402
from pipelines.uniform_swap.config import UniformSwapConfig  # noqa: E402
from pipelines.uniform_swap.identity_extractor import identity_extractor  # noqa: E402
from pipelines.uniform_swap.ontology_registry import (  # noqa: E402
    BISENET_CLOTH, SCHP_CLOTHING_CLASSES,
)
from pipelines.uniform_swap.ownership_boundary_refinement import refine_ownership  # noqa: E402
from pipelines.uniform_swap.semantic_parser import semantic_parser  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("v13_3_13_package")

BASE = ROOT / "outputs" / "production_acceptance" / "pa04_v13_3_13"
PKG = BASE / "CONFIGURATION_H_EVIDENCE"
COMPOSITES = PKG / "01_composites"
CROPS = PKG / "02_crops_native_resolution"
OVERLAYS = PKG / "03_provenance_overlays"
METRICS = PKG / "04_metrics_and_reports"
for d in (COMPOSITES, CROPS, OVERLAYS, METRICS):
    d.mkdir(parents=True, exist_ok=True)

DEBUG = ROOT / "outputs" / "production_acceptance" / "PA_04_NoBows_Vest_debug"
SRC = DEBUG / "02_normalized_source.png"
RAW = DEBUG / "raw_candidate_resized.png"
REF = ROOT / "test_dataset" / "uniform_references" / "REF004_vest.png"
PREFIX_G = BASE / "evidence_package" / "composite_G_prefix_6200009.png"
BG = (211, 211, 211)

# Native-resolution crop regions (y1, y2, x1, x2), verified against the
# composite. Labels match the actual anatomy shown.
CROP_REGIONS: Dict[str, Tuple[int, int, int, int]] = {
    "neck_to_collar_transition": (600, 740, 280, 540),
    "left_collar": (620, 790, 170, 390),
    "right_collar": (620, 790, 420, 640),
    "vneck_apex": (650, 820, 320, 500),
    "previous_skin_patch_region": (780, 935, 425, 565),
    "complete_floral_bow": (700, 980, 520, 720),
    "upper_braid": (300, 560, 520, 700),
    "lower_braid": (620, 900, 560, 740),
    "detached_pink_fragment": (850, 1000, 640, 780),
    "bottom_torso_boundary": (900, 1024, 240, 640),
    "jaw_to_neck": (520, 660, 300, 520),
}


def semantic_context(rgb: np.ndarray, job: str):
    parse = semantic_parser.parse_source(rgb, job_id=job, force_refresh=True)
    layer = identity_extractor.extract(
        rgb, job_id=f"{job}_l",
        parse_data={**parse, "experimental_accessory_discovery": False})
    garment = np.isin(parse["schp_labels"], tuple(SCHP_CLOTHING_CLASSES))
    bis = parse.get("bisenet_parsing")
    if bis is not None:
        garment |= np.isin(bis, tuple(BISENET_CLOTH))
    return parse, layer, garment


def accessory_mask(cfg: str, rgb, parse, layer, garment):
    """Accessory mask per configuration."""
    h, w = rgb.shape[:2]
    hair = layer["original_hair_mask"].astype(bool)
    if cfg == "legacy":
        return layer["original_accessory_mask"].astype(bool)
    m = layer.get("metrics", {})
    ev = build_evidence(
        rgb=rgb, hair_mask=hair, garment_mask=garment,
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
    ref = refine_ownership(rgb, res["accessory_mask"], garment, hair,
                           foreground=ev.foreground,
                           prune_detached=True)
    return ref.accessory_mask


def composite(rgb, raw, layer, accessory, job, coverage: bool) -> np.ndarray:
    h, w = rgb.shape[:2]
    id_layer = dict(layer)
    id_layer["original_accessory_mask"] = accessory
    id_layer["original_hair_mask"] = layer["original_hair_mask"].astype(bool) | accessory
    id_layer["cues"] = {"ref_type": "vest", "has_vest": True}
    id_layer["expected_accessory_pixels"] = int(accessory.sum())
    id_layer["enable_complementary_coverage"] = coverage
    cfg = UniformSwapConfig(compositor_version="v13_3_10", background_color=BG,
                            output_resolution=(w, h))
    res = COMP.uniform_compositor.composite(
        raw_vae_img=Image.fromarray(raw), normalized_source_img=Image.fromarray(rgb),
        identity_layer=id_layer, raw_quality={}, config=cfg, job_id=job)
    return np.array(res["composite_img"])


def labelled(img: np.ndarray, text: str) -> Image.Image:
    im = Image.fromarray(img).copy()
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, im.size[0], 30], fill=(18, 18, 18))
    d.text((8, 9), text, fill=(245, 245, 245))
    return im


def main() -> None:
    t_start = time.time()
    src = np.array(Image.open(SRC).convert("RGB"))
    raw = np.array(Image.open(RAW).convert("RGB"))
    ref_img = np.array(Image.open(REF).convert("RGB"))
    h, w = src.shape[:2]

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    parse, layer, garment = semantic_context(src, "pkg")
    hair = layer["original_hair_mask"].astype(bool)

    acc_legacy = accessory_mask("legacy", src, parse, layer, garment)
    acc_h = accessory_mask("H", src, parse, layer, garment)

    panels: Dict[str, np.ndarray] = {}
    panels["01_source_photograph"] = src
    panels["02_uniform_reference"] = cv2.resize(ref_img, (w, h), interpolation=cv2.INTER_AREA)
    panels["03_raw_qwen_candidate"] = raw
    panels["04_legacy_composite"] = composite(
        src, raw, layer, acc_legacy, "pkg_legacy", coverage=False)
    if PREFIX_G.exists():
        panels["05_configuration_G"] = np.array(Image.open(PREFIX_G).convert("RGB"))
    panels["06_H_before_neck_correction"] = composite(
        src, raw, layer, acc_h, "pkg_h_nocov", coverage=False)
    panels["07_H_corrected_porter_duff"] = composite(
        src, raw, layer, acc_h, "pkg_h_cov", coverage=True)
    panels["08_H_latest"] = panels["07_H_corrected_porter_duff"]

    for name, img in panels.items():
        Image.fromarray(img).save(COMPOSITES / f"{name}.png")

    comp_h = panels["08_H_latest"]

    # ── comparison sheet ──
    tw, th = 400, 512
    items = list(panels.items())
    cols = 4
    rows = (len(items) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * (tw + 6), rows * (th + 6)), (22, 22, 22))
    for i, (name, img) in enumerate(items):
        thumb = labelled(img, name.replace("_", " ")).resize((tw, th), Image.LANCZOS)
        sheet.paste(thumb, ((i % cols) * (tw + 6), (i // cols) * (th + 6)))
    sheet.save(PKG / "COMPARISON_SHEET.png")

    # ── native-resolution crops ──
    crop_index: Dict[str, Any] = {}
    for cname, (y1, y2, x1, x2) in CROP_REGIONS.items():
        y1, y2 = max(0, y1), min(h, y2)
        x1, x2 = max(0, x1), min(w, x2)
        if y2 <= y1 or x2 <= x1:
            continue
        Image.fromarray(src[y1:y2, x1:x2]).save(CROPS / f"{cname}__00_source_rgb.png")
        Image.fromarray(raw[y1:y2, x1:x2]).save(CROPS / f"{cname}__01_candidate_rgb.png")
        Image.fromarray(panels["04_legacy_composite"][y1:y2, x1:x2]).save(
            CROPS / f"{cname}__02_legacy.png")
        Image.fromarray(panels["06_H_before_neck_correction"][y1:y2, x1:x2]).save(
            CROPS / f"{cname}__03_H_before_neck.png")
        Image.fromarray(comp_h[y1:y2, x1:x2]).save(CROPS / f"{cname}__04_H_final.png")
        crop_index[cname] = {"y1x1y2x2": [y1, x1, y2, x2],
                             "size_wh": [x2 - x1, y2 - y1]}

    # ── provenance overlays ──
    d_src = np.abs(comp_h.astype(int) - src.astype(int)).max(axis=2)
    d_raw = np.abs(comp_h.astype(int) - raw.astype(int)).max(axis=2)
    prov = np.zeros((h, w, 3), np.uint8)
    prov[..., 0] = ((d_src <= 8) * 255).astype(np.uint8)        # red: source
    prov[..., 1] = ((d_raw <= 8) * 255).astype(np.uint8)        # green: candidate
    prov[..., 2] = (((d_src > 8) & (d_raw > 8)) * 255).astype(np.uint8)  # blue: blended
    Image.fromarray(prov).save(OVERLAYS / "final_rgb_provenance.png")

    own = (comp_h * 0.5).astype(np.uint8)
    own[..., 1] = np.maximum(own[..., 1], acc_h * 230)
    own[..., 2] = np.maximum(own[..., 2], hair * 180)
    Image.fromarray(own).save(OVERLAYS / "ownership_accessory_green_hair_blue.png")
    Image.fromarray((acc_h.astype(np.uint8) * 255)).save(OVERLAYS / "mask_H_accessory.png")
    Image.fromarray((acc_legacy.astype(np.uint8) * 255)).save(
        OVERLAYS / "mask_legacy_accessory.png")

    for src_dir, names in (
        (BASE / "neck_alpha", ["mask_residual_leak.png", "mask_residual_interior.png",
                               "background_contribution.png", "garment_alpha.png",
                               "skin_alpha.png", "joint_alpha.png"]),
        (BASE / "collar", ["acct_overlay.png", "acct_crop.png",
                           "acct_expected_visible.png", "acct_observed_visible.png",
                           "acct_interrupted.png", "acct_registered_collar.png"]),
    ):
        for n in names:
            p = src_dir / n
            if p.exists():
                shutil.copy(p, OVERLAYS / f"{src_dir.name}_{n}")

    # ── metrics + reports ──
    metrics: Dict[str, Any] = {
        "provenance": "cached Qwen candidate; NOT fresh diffusion verification",
        "configuration": "H (experimental, all flags opt-in, production defaults unchanged)",
        "accessory_px": {"legacy": int(acc_legacy.sum()), "H": int(acc_h.sum())},
        "garment_overlap_px": {
            "legacy": int((acc_legacy & garment).sum()),
            "H": int((acc_h & garment).sum())},
        "crops": crop_index,
        "build_runtime_s": round(time.time() - t_start, 1),
    }
    if torch.cuda.is_available():
        metrics["peak_torch_allocated_gb"] = round(
            torch.cuda.max_memory_allocated() / 2 ** 30, 3)
    for j in ("collar/collar_accounting.json", "neck_alpha/neck_alpha_trace.json",
              "alpha_math/alpha_math_verification.json",
              "alpha_math/alpha_quantization.json",
              "h_ablation/h_ablation.json",
              "evidence_package/configuration_g_checkpoint.json"):
        p = BASE / j
        if p.exists():
            metrics[Path(j).stem] = json.loads(p.read_text(encoding="utf-8"))
            shutil.copy(p, METRICS / p.name)
    (METRICS / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str),
                                          encoding="utf-8")

    for rpt in sorted((ROOT / "docs/reports").glob("V13_3_13_*.md")):
        shutil.copy(rpt, METRICS / rpt.name)

    # ── zip ──
    zpath = BASE / "V13_3_13_CONFIGURATION_H_EVIDENCE.zip"
    if zpath.exists():
        zpath.unlink()
    n_files = 0
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(PKG.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(PKG))
                n_files += 1

    print("\n=== V13.3.13 CONFIGURATION H EVIDENCE PACKAGE ===")
    print(f"  composites      : {len(panels)}")
    print(f"  crop regions    : {len(crop_index)} x 5 images = {5*len(crop_index)}")
    print(f"  accessory px    : legacy {metrics['accessory_px']['legacy']}, "
          f"H {metrics['accessory_px']['H']}")
    print(f"  garment overlap : legacy {metrics['garment_overlap_px']['legacy']}, "
          f"H {metrics['garment_overlap_px']['H']}")
    print(f"  files in zip    : {n_files}")
    print(f"  zip size        : {zpath.stat().st_size / 1e6:.1f} MB")
    print(f"  build runtime   : {metrics['build_runtime_s']} s")
    print(f"\n  ZIP: {zpath}")


if __name__ == "__main__":
    main()
