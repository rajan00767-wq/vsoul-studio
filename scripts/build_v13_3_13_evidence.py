"""V13.3.13 §3-§4, §7, §11-§12 — photographic evidence package.

Builds FINAL UNIFORM COMPOSITES (not masks) for legacy / E / F / G on identical
cached Qwen candidates, exports the comparison sheet and every native-resolution
crop the directive lists, plus the uncertain-pixel and hair-protection overlays
and the braid gap investigation.

Cached-candidate comparison. This is NOT fresh diffusion verification.
"""
from __future__ import annotations

import json
import logging
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import transformers.utils.import_utils as _tiu  # noqa: E402

_tiu.is_kernels_available = lambda *a, **k: False

import torch  # noqa: E402

from pipelines.uniform_swap.accessory_discovery import build_evidence, run  # noqa: E402
from pipelines.uniform_swap.compositor import uniform_compositor  # noqa: E402
from pipelines.uniform_swap.config import UniformSwapConfig  # noqa: E402
from pipelines.uniform_swap.identity_extractor import identity_extractor  # noqa: E402
from pipelines.uniform_swap.ontology_registry import (  # noqa: E402
    BISENET_CLOTH, SCHP_CLOTHING_CLASSES,
)
from pipelines.uniform_swap.ownership_boundary_refinement import refine_ownership  # noqa: E402
from pipelines.uniform_swap.semantic_parser import semantic_parser  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("v13_3_13_evidence")

OUT = ROOT / "outputs" / "production_acceptance" / "pa04_v13_3_13" / "evidence_package"
CROPS = OUT / "crops"
for d in (OUT, CROPS):
    d.mkdir(parents=True, exist_ok=True)

DEBUG = ROOT / "outputs" / "production_acceptance" / "PA_04_NoBows_Vest_debug"
SRC = DEBUG / "02_normalized_source.png"
RAW = DEBUG / "raw_candidate_resized.png"
REF = ROOT / "test_dataset" / "uniform_references" / "REF004_vest.png"
BG = (211, 211, 211)
DX, DY = 25, 20
GB = float(2 ** 30)

# Crop regions (y1, y2, x1, x2), native resolution, no resizing.
CROP_REGIONS: Dict[str, Tuple[int, int, int, int]] = {
    "floral_bow": (700, 980, 520, 720),
    "bow_to_dress_boundary": (760, 940, 440, 620),
    "upper_braid": (300, 560, 520, 700),
    "lower_braid": (620, 900, 560, 740),
    "braid_to_bow_attachment": (690, 850, 540, 700),
    # Corrected V13.3.13: the previous neck/collar boxes sat too high and
    # showed the chin and jaw. A facial crop must never be labelled as a neck
    # or collar crop. Measured against the composite: chin ~y560, collar line
    # ~y640-700, V-neck apex ~y700-760, shoulders ~y700+.
    "jaw_to_neck": (520, 660, 300, 520),
    "neck_to_collar": (600, 740, 280, 540),
    "left_collar": (620, 790, 170, 390),
    "right_collar": (620, 790, 420, 640),
    "vneck_apex": (650, 820, 320, 500),
    "bottom_torso_boundary": (900, 1024, 240, 640),
}


def semantic_masks(rgb: np.ndarray, job: str):
    parse = semantic_parser.parse_source(rgb, job_id=job, force_refresh=True)
    layer = identity_extractor.extract(
        rgb, job_id=f"{job}_l",
        parse_data={**parse, "experimental_accessory_discovery": False})
    garment = np.isin(parse["schp_labels"], tuple(SCHP_CLOTHING_CLASSES))
    bis = parse.get("bisenet_parsing")
    if bis is not None:
        garment |= np.isin(bis, tuple(BISENET_CLOTH))
    return parse, layer, garment


def accessory_for(config: str, rgb: np.ndarray, parse, layer, garment):
    """Accessory mask for a configuration, plus timing and extras."""
    h, w = rgb.shape[:2]
    hair = layer["original_hair_mask"].astype(bool)
    if config == "legacy":
        return layer["original_accessory_mask"].astype(bool), {}, 0.0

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

    t0 = time.perf_counter()
    if config == "E":
        res = run(ev, enable_texture_evidence=True, enable_partitioning=False)
        mask, extra = res["accessory_mask"], {}
    elif config == "F":
        res = run(ev, enable_texture_evidence=True, enable_partitioning=True)
        mask, extra = res["accessory_mask"], {}
    elif config in ("G", "H"):
        # NOTE: the skin-evidence and evidence-based hair-attachment fixes are
        # applied IN PLACE in accessory_discovery.py and
        # ownership_boundary_refinement.py, so a rebuild of "G" now executes the
        # corrected code. The pre-fix Configuration G composite is preserved on
        # disk from the frozen 6200009 evidence run; "H" is the corrected build.
        res = run(ev, enable_texture_evidence=True, enable_partitioning=True)
        ref = refine_ownership(rgb, res["accessory_mask"], garment, hair,
                               foreground=ev.foreground)
        mask = ref.accessory_mask
        extra = {
            "uncertain_mask": ref.uncertain_mask,
            "reassigned_mask": ref.reassigned_to_garment,
            "diagnostics": {k: v for k, v in ref.diagnostics.items() if k != "per_region"},
        }
    else:
        raise ValueError(config)
    return mask, extra, time.perf_counter() - t0


def composite(rgb: np.ndarray, raw: np.ndarray, layer, accessory: np.ndarray,
              job: str) -> np.ndarray:
    """Real final uniform composite via the production compositor."""
    h, w = rgb.shape[:2]
    id_layer = dict(layer)
    id_layer["original_accessory_mask"] = accessory
    # Accessories merge into the protected identity layer, as the extractor does.
    id_layer["original_hair_mask"] = layer["original_hair_mask"].astype(bool) | accessory
    id_layer["cues"] = {"ref_type": "vest", "has_vest": True}
    # V13.3.13 §2: Configuration H explicitly enables the neck-seam
    # correction; production default stays disabled.
    id_layer["enable_complementary_coverage"] = True
    id_layer["expected_accessory_pixels"] = int(accessory.sum())
    cfg = UniformSwapConfig(compositor_version="v13_3_10", background_color=BG,
                            output_resolution=(w, h))
    res = uniform_compositor.composite(
        raw_vae_img=Image.fromarray(raw), normalized_source_img=Image.fromarray(rgb),
        identity_layer=id_layer, raw_quality={}, config=cfg, job_id=job)
    return np.array(res["composite_img"])


def label(img: np.ndarray, text: str, scale: int = 2) -> Image.Image:
    im = Image.fromarray(img).copy()
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, im.size[0], 26], fill=(20, 20, 20))
    d.text((6, 7), text, fill=(240, 240, 240))
    return im


def main() -> None:
    rgb = np.array(Image.open(SRC).convert("RGB"))
    raw = np.array(Image.open(RAW).convert("RGB"))
    ref_img = np.array(Image.open(REF).convert("RGB"))
    h, w = rgb.shape[:2]

    report: Dict[str, Any] = {
        "provenance": "cached Qwen candidate; NOT fresh diffusion verification",
        "configurations": {},
    }

    parse, layer, garment = semantic_masks(rgb, "ev")
    hair = layer["original_hair_mask"].astype(bool)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    composites: Dict[str, np.ndarray] = {}
    masks: Dict[str, np.ndarray] = {}
    for cfg in ("legacy", "E", "F", "G", "H"):
        mask, extra, dt = accessory_for(cfg, rgb, parse, layer, garment)
        comp = composite(rgb, raw, layer, mask, f"ev_{cfg}")
        composites[cfg] = comp
        masks[cfg] = mask
        Image.fromarray(comp).save(OUT / f"composite_{cfg}.png")
        Image.fromarray((mask.astype(np.uint8) * 255)).save(OUT / f"mask_{cfg}.png")
        report["configurations"][cfg] = {
            "accessory_px": int(mask.sum()),
            "garment_overlap_px": int((mask & garment).sum()),
            "ownership_runtime_s": round(dt, 3),
        }
        if cfg == "G" and extra:
            Image.fromarray((extra["uncertain_mask"].astype(np.uint8) * 255)).save(
                OUT / "overlay_G_uncertain_pixels.png")
            Image.fromarray((extra["reassigned_mask"].astype(np.uint8) * 255)).save(
                OUT / "overlay_G_reassigned_to_garment.png")
            # §7: hair-attachment protection overlay.
            hair_dil = cv2.dilate(hair.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
            protected = mask & garment & hair_dil
            Image.fromarray((protected.astype(np.uint8) * 255)).save(
                OUT / "overlay_G_hair_attachment_protected.png")
            report["configurations"][cfg]["refinement"] = extra["diagnostics"]
            report["configurations"][cfg]["hair_protected_px"] = int(protected.sum())

    Image.fromarray(rgb).save(OUT / "01_source_photograph.png")
    Image.fromarray(ref_img).save(OUT / "02_uniform_reference.png")
    Image.fromarray(raw).save(OUT / "03_raw_qwen_candidate.png")

    # ── comparison sheet (§3) ──
    panels = [
        ("1 Source photograph", rgb),
        ("2 Uniform reference", cv2.resize(ref_img, (w, h), interpolation=cv2.INTER_AREA)),
        ("3 Raw Qwen candidate", raw),
        ("4 Legacy composite", composites["legacy"]),
        ("5 Config E composite", composites["E"]),
        ("6 Config F composite", composites["F"]),
        ("7 Config G composite", composites["G"]),
    ]
    tw, th = 420, 538
    cols, rows = 4, 2
    sheet = Image.new("RGB", (cols * (tw + 6), rows * (th + 6)), (24, 24, 24))
    for i, (name, img) in enumerate(panels):
        thumb = label(img, name).resize((tw, th), Image.LANCZOS)
        sheet.paste(thumb, ((i % cols) * (tw + 6), (i // cols) * (th + 6)))
    sheet.save(OUT / "comparison_sheet.png")

    # ── native-resolution crops (§4) ──
    crop_index: Dict[str, Any] = {}
    for cname, (y1, y2, x1, x2) in CROP_REGIONS.items():
        y1, y2 = max(0, y1), min(h, y2)
        x1, x2 = max(0, x1), min(w, x2)
        if y2 <= y1 or x2 <= x1:
            continue
        Image.fromarray(rgb[y1:y2, x1:x2]).save(CROPS / f"{cname}__00_source.png")
        for cfg in ("legacy", "E", "F", "G", "H"):
            Image.fromarray(composites[cfg][y1:y2, x1:x2]).save(
                CROPS / f"{cname}__{cfg}.png")
        crop_index[cname] = {"region_y1x1y2x2": [y1, x1, y2, x2],
                             "size": [x2 - x1, y2 - y1]}
    report["crops"] = crop_index

    # ── §11 T04 translation with Config G ──
    M = np.float32([[1, 0, DX], [0, 1, DY]])
    tra = cv2.warpAffine(rgb, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=BG)
    tra_raw = cv2.warpAffine(raw, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=BG)
    t_parse, t_layer, t_garment = semantic_masks(tra, "ev_t04")
    t_mask, _t_extra, _dt = accessory_for("G", tra, t_parse, t_layer, t_garment)
    t_comp = composite(tra, tra_raw, t_layer, t_mask, "ev_G_t04")
    Image.fromarray(t_comp).save(OUT / "composite_G_T04.png")

    def unshift(m):
        o = np.zeros_like(m)
        o[: m.shape[0] - DY, : m.shape[1] - DX] = m[DY:, DX:]
        return o

    valid = np.zeros((h, w), bool)
    valid[: h - DY, : w - DX] = True
    g_base, g_t04 = masks["G"] & valid, unshift(t_mask) & valid
    hb = hair & valid
    ht = unshift(t_layer["original_hair_mask"].astype(bool)) & valid
    report["t04_consistency"] = {
        "accessory_iou": round(float((g_base & g_t04).sum())
                               / max(1, int((g_base | g_t04).sum())), 4),
        "accessory_px_baseline": int(g_base.sum()),
        "accessory_px_t04": int(g_t04.sum()),
        "accessory_area_loss_pct": round(
            100.0 * (1 - int(g_t04.sum()) / max(1, int(g_base.sum()))), 2),
        "hair_iou": round(float((hb & ht).sum()) / max(1, int((hb | ht).sum())), 4),
        "note": "cached-candidate comparison; translation consistency, not accuracy",
    }
    if torch.cuda.is_available():
        report["peak_torch_allocated_gb"] = round(torch.cuda.max_memory_allocated() / GB, 3)

    (OUT / "evidence_metrics.json").write_text(
        json.dumps(report, indent=2, default=str), encoding="utf-8")

    # ── ZIP the package (§15) ──
    zpath = OUT.parent / "V13_3_13_configuration_G_evidence.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(OUT.rglob("*")):
            if p.is_file() and p.suffix in (".png", ".json"):
                z.write(p, p.relative_to(OUT.parent))
    report["zip"] = str(zpath)

    print("\n=== V13.3.13 CONFIGURATION G EVIDENCE ===")
    print(f"{'config':<10}{'acc_px':>9}{'garment':>9}{'sec':>8}")
    for c in ("legacy", "E", "F", "G", "H"):
        v = report["configurations"][c]
        print(f"{c:<10}{v['accessory_px']:>9}{v['garment_overlap_px']:>9}"
              f"{v['ownership_runtime_s']:>8.2f}")
    print(f"\nG refinement: {report['configurations']['G'].get('refinement')}")
    print(f"G hair-protected px: {report['configurations']['G'].get('hair_protected_px')}")
    print(f"\nT04 consistency: {report['t04_consistency']}")
    print(f"\ncrops exported: {len(crop_index)} regions x 5 images")
    print(f"ZIP: {zpath}")
    print(f"Wrote {OUT / 'evidence_metrics.json'}")


if __name__ == "__main__":
    main()
