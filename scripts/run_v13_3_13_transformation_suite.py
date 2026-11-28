"""
V13.3.13 Authoritative Transformation Regression Suite.

V13.3.13 corrections (spec §8, §10):
  - Crop-shift valid domain no longer claims the newly PADDED bottom rows are
    valid original source samples. Previously `np.ones()`, so metrics were
    evaluated against synthetic fill as though it were subject evidence.
  - Records per-test transform provenance: the source transform, the valid
    sampling domain's extent, and the registration matrix the compositor
    produced, so the coordinate reports can be reconciled against what actually
    ran instead of against prose.
  - Distinguishes synthetic mathematical verification from real detector
    stability: `valid_domain_px` and `valid_domain_frac` are recorded per test.

Inherited from V13.3.12:
  1. Crop-shift Test 05: fills bottom rows with BACKGROUND colour (no row replication).
  2. Suite B Translation (Test 04): records which stage destroys accessories.
  3. Configuration label: Suite B uses fixed cached raw_candidate (not simultaneously translated).
  4. Collar validator: occlusion-aware (no false FAIL on hair-occluded collar side).
  5. New quality gates: accessory_under_recovery, accessory_over_recovery, original_garment_leakage, uncertain_ownership.
  6. Separate Suite A and Suite B master comparison sheets.
  7. Full-resolution baseline and translated composites saved.
"""

import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipelines.uniform_swap.config import UniformSwapConfig
from pipelines.uniform_swap.compositor import uniform_compositor
from pipelines.uniform_swap.identity_extractor import identity_extractor
from pipelines.uniform_swap.semantic_parser import semantic_parser
from pipelines.uniform_swap.quality_validator import QualityValidator

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("v13_3_12_transformation_suite")

OUT_BASE = ROOT / "outputs" / "production_acceptance" / "pa04_v13_3_13"
OUT_BASE.mkdir(parents=True, exist_ok=True)

DEBUG_DIR = ROOT / "outputs" / "production_acceptance" / "PA_04_NoBows_Vest_debug"
SRC_PATH = DEBUG_DIR / "02_normalized_source.png"
RAW_PATH = DEBUG_DIR / "raw_candidate_resized.png"
UNIFORM_REF_PATH = ROOT / "test_dataset" / "uniform_references" / "REF004_vest.png"
BG_COLOR = (211, 211, 211)


def json_default(obj):
    if isinstance(obj, (np.integer, np.int64, np.int32, np.intc, np.uint8)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float32, np.float64)):
        return float(obj)
    elif isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)


def compute_difference_map(actual: np.ndarray, expected: np.ndarray, valid: np.ndarray):
    diff = np.abs(actual.astype(np.int32) - expected.astype(np.int32))
    diff_mag = np.max(diff, axis=2).astype(np.uint8)
    masked = diff_mag[valid]
    if len(masked) == 0:
        masked = diff_mag.ravel()
    stats = {
        "mean_diff": round(float(np.mean(masked)), 4),
        "max_diff": int(np.max(masked)),
        "pct_le_5": round(float(np.mean(masked <= 5)) * 100.0, 2),
        "pct_le_10": round(float(np.mean(masked <= 10)) * 100.0, 2),
    }
    heatmap = cv2.applyColorMap(diff_mag, cv2.COLORMAP_VIRIDIS)
    heatmap[diff_mag == 0] = [30, 30, 30]
    return heatmap, stats


CROP_BOXES_BASE = {
    "crop_01_neck_collar": ((600, 800), (280, 520)),
    "crop_02_floral_bow": ((760, 940), (550, 720)),
    "crop_03_lateral_braid": ((500, 1024), (500, 750)),
    "crop_04_bottom_boundary": ((950, 1024), (450, 750)),
}


def get_crop_boxes(t_type: str, h: int, w: int):
    boxes = {}
    for name, (yr, xr) in CROP_BOXES_BASE.items():
        if t_type == "mirror":
            xr = (w - 1 - xr[1], w - 1 - xr[0])
        elif t_type == "scale_600x768":
            yr = (int(yr[0] * 768 / 1024), int(yr[1] * 768 / 1024))
            xr = (int(xr[0] * 600 / 800), int(xr[1] * 600 / 800))
        elif t_type == "trans_25x_20y":
            yr = (min(h, yr[0] + 20), min(h, yr[1] + 20))
            xr = (min(w, xr[0] + 25), min(w, xr[1] + 25))
        elif t_type == "crop_shift":
            yr = (max(0, yr[0] - 30), max(0, yr[1] - 30))
        boxes[name] = (yr, xr)
    return boxes


def extract_crops(img: np.ndarray, t_type: str):
    h, w = img.shape[:2]
    boxes = get_crop_boxes(t_type, h, w)
    out = {}
    for name, (yr, xr) in boxes.items():
        y1, y2 = max(0, yr[0]), min(h, yr[1])
        x1, x2 = max(0, xr[0]), min(w, xr[1])
        out[name] = img[y1:y2, x1:x2].copy()
    return out


def save_diag_masks(diag, dest: Path):
    dest.mkdir(parents=True, exist_ok=True)
    for fname, key in [
        ("01_raw_bisenet_hair", "raw_bisenet_hair"),
        ("02_raw_schp_hair", "raw_schp_hair"),
        ("03_orig_upper_clothing", "orig_upper_clothing"),
        ("04_accessory_candidates", "accessory_candidates"),
        ("05_hair_proximity", "hair_proximity"),
        ("06_accepted_accessories", "accepted_accessories"),
        ("07_rejected_clothing", "rejected_clothing"),
        ("08_uncertain_ownership", "uncertain_ownership"),
        ("09_joint_hair_acc_alpha", "joint_hair_acc_alpha"),
    ]:
        v = diag.get(key)
        if v is not None:
            arr = v.astype(np.uint8) * 255 if v.dtype == bool else v
            Image.fromarray(arr).save(dest / f"{fname}.png")
    rgb_prov = diag.get("rgb_provenance_overlay")
    if rgb_prov is not None:
        Image.fromarray(rgb_prov).save(dest / "10_rgb_provenance_overlay.png")


def apply_transform(src: np.ndarray, t_type: str, params: dict, bg: tuple):
    """Return (transformed_image, valid_domain_mask) pair."""
    h, w = src.shape[:2]
    if t_type == "baseline":
        return src.copy(), np.ones((h, w), dtype=bool)
    elif t_type == "mirror":
        return cv2.flip(src, 1), np.ones((h, w), dtype=bool)
    elif t_type == "scale_600x768":
        return cv2.resize(src, (600, 768), interpolation=cv2.INTER_LANCZOS4), np.ones((768, 600), dtype=bool)
    elif t_type == "trans_25x_20y":
        dx, dy = params["dx"], params["dy"]
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        out = cv2.warpAffine(src, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=bg)
        valid = np.zeros((h, w), dtype=bool)
        valid[dy:, dx:] = True
        return out, valid
    elif t_type == "crop_shift":
        shift_up = params["shift_up"]
        out = np.empty_like(src)
        # V13.3.12 FIX: fill bottom rows with background colour, NOT with replicated rows
        out[:, :] = bg
        out[:-shift_up, :] = src[shift_up:, :]
        # Bottom 'shift_up' rows remain background — do NOT clone src[-1:]
        # This eliminates the 151-column border stretching regression
        #
        # V13.3.13 FIX (spec §8/§10): the valid domain was np.ones(), which
        # declared the newly PADDED bottom rows to be valid original source
        # samples. They contain synthetic background, not subject evidence, so
        # any metric evaluated there compares real pixels against fill. Mark
        # them invalid.
        valid = np.zeros((h, w), dtype=bool)
        valid[:-shift_up, :] = True
        return out, valid
    raise ValueError(f"Unknown transform: {t_type}")


def build_comparison_sheet(test_records: list, sheet_path: Path, suite_label: str):
    """Build master comparison sheet image."""
    n_tests = len(test_records)
    # Columns: full composite, neck/collar crop, bow crop, braid crop, bottom crop
    col_labels = ["Full Composite", "Neck & Collar", "Floral Bow", "Lateral Braid", "Bottom Boundary"]
    n_cols = len(col_labels)
    thumb_w, thumb_h = 200, 256
    header_h = 30
    row_label_w = 150
    sheet_w = row_label_w + n_cols * (thumb_w + 2)
    sheet_h = header_h + n_tests * (thumb_h + 2)
    sheet = Image.new("RGB", (sheet_w, sheet_h), (30, 30, 30))
    draw = ImageDraw.Draw(sheet)
    # Headers
    for ci, lbl in enumerate(col_labels):
        draw.text((row_label_w + ci * (thumb_w + 2) + 4, 4), lbl[:18], fill=(220, 220, 220))
    for ri, rec in enumerate(test_records):
        y0 = header_h + ri * (thumb_h + 2)
        draw.text((2, y0 + 4), rec["label"][:20], fill=(200, 200, 200))
        for ci, key in enumerate(["composite", "crop_01_neck_collar", "crop_02_floral_bow", "crop_03_lateral_braid", "crop_04_bottom_boundary"]):
            img_arr = rec.get(key)
            if img_arr is not None:
                im = Image.fromarray(img_arr).resize((thumb_w, thumb_h), Image.LANCZOS)
            else:
                im = Image.new("RGB", (thumb_w, thumb_h), (80, 20, 20))
            x0 = row_label_w + ci * (thumb_w + 2)
            sheet.paste(im, (x0, y0))
        status_color = (60, 180, 60) if rec.get("passed") else (220, 60, 60)
        draw.text((2, y0 + thumb_h - 14), "PASS" if rec.get("passed") else "FAIL", fill=status_color)
    sheet.save(sheet_path)
    logger.info("[V13.3.12] %s comparison sheet saved: %s", suite_label, sheet_path)


def run_suite(suite_name: str, is_end_to_end: bool, src_rgb, raw_rgb, base_id, base_composite_rgb, h, w, qv, all_metrics):
    logger.info("=== EXECUTING %s ===", suite_name)
    suite_dir = OUT_BASE / suite_name
    suite_dir.mkdir(parents=True, exist_ok=True)

    test_definitions = [
        ("test_01_baseline", "baseline", {}),
        ("test_02_horizontal_mirroring", "mirror", {}),
        ("test_03_resolution_600x768", "scale_600x768", {"res": (600, 768)}),
        ("test_04_translation", "trans_25x_20y", {"dx": 25, "dy": 20}),
        ("test_05_crop_shift", "crop_shift", {"shift_up": 30}),
    ]

    test_records = []
    base_acc_px = int(np.sum(base_id.get("original_accessory_mask", np.zeros((h, w), dtype=bool))))

    for test_name, t_type, params in test_definitions:
        logger.info("[%s] Running %s (%s)...", suite_name, test_name, t_type)
        t_dir = suite_dir / test_name
        t_dir.mkdir(parents=True, exist_ok=True)

        t_src, t_valid = apply_transform(src_rgb, t_type, params, BG_COLOR)
        t_raw, _ = apply_transform(raw_rgb, t_type, params, BG_COLOR)
        t_h, t_w = t_src.shape[:2]

        # Expected composite (transform applied to baseline composite)
        exp_comp, _ = apply_transform(base_composite_rgb, t_type, params, BG_COLOR)

        if is_end_to_end:
            # Full extraction from transformed source
            parse_res = semantic_parser.parse_source(t_src, job_id=f"b_{test_name}_parse")
            id_layer = identity_extractor.extract(t_src, job_id=f"b_{test_name}", parse_data=parse_res, debug_dir=t_dir / "masks")
            if t_type == "scale_600x768":
                id_layer["expected_accessory_pixels"] = int(base_acc_px * (600.0 * 768.0) / (800.0 * 1024.0))
            elif t_type == "crop_shift":
                # Bow moved up 30px — may partially exit, allow 15% reduction
                id_layer["expected_accessory_pixels"] = int(base_acc_px * 0.85)
            else:
                id_layer["expected_accessory_pixels"] = base_acc_px
            # Save diagnostic masks
            diag = id_layer.get("diagnostic_masks", {})
            if diag:
                save_diag_masks(diag, t_dir / "diagnostic_masks")
        else:
            # Suite A: geometry-only — use geometrically shifted baseline identity layer
            id_layer = {}
            t_chin_y = int(base_id["metrics"]["chin_y"])
            t_fcx = float(base_id["metrics"]["face_center_x"])
            t_fh = float(base_id["metrics"]["face_height"])
            t_fw = float(base_id["metrics"]["face_width"])

            for k in ["authentic_head_neck_mask", "original_hair_mask", "original_accessory_mask"]:
                m = base_id.get(k, np.zeros((h, w), dtype=bool))
                if t_type == "mirror":
                    id_layer[k] = cv2.flip(m.astype(np.uint8), 1).astype(bool)
                elif t_type == "scale_600x768":
                    id_layer[k] = (cv2.resize(m.astype(np.uint8), (600, 768), interpolation=cv2.INTER_NEAREST) > 0)
                elif t_type == "trans_25x_20y":
                    dx, dy = params["dx"], params["dy"]
                    Mt = np.float32([[1, 0, dx], [0, 1, dy]])
                    id_layer[k] = (cv2.warpAffine(m.astype(np.uint8), Mt, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0)
                elif t_type == "crop_shift":
                    shift_up = params["shift_up"]
                    tm = np.zeros_like(m)
                    tm[:-shift_up, :] = m[shift_up:, :]
                    # V13.3.12 FIX: bottom rows stay zeros (no row cloning)
                    id_layer[k] = tm
                else:
                    id_layer[k] = m.copy()

            if t_type == "mirror":
                t_fcx = w - 1 - t_fcx
            elif t_type == "scale_600x768":
                t_fcx *= (600.0 / 800.0)
                t_chin_y = int(t_chin_y * (768.0 / 1024.0))
                t_fh *= (768.0 / 1024.0)
                t_fw *= (600.0 / 800.0)
            elif t_type == "trans_25x_20y":
                t_fcx += params["dx"]
                t_chin_y += params["dy"]
            elif t_type == "crop_shift":
                t_chin_y -= params["shift_up"]

            id_layer["metrics"] = {"chin_y": t_chin_y, "face_center_x": t_fcx, "face_height": t_fh, "face_width": t_fw}
            id_layer["expected_accessory_pixels"] = int(np.sum(id_layer["original_accessory_mask"]))
            diag = {}

        id_layer["valid_domain"] = t_valid
        id_layer["cues"] = {"ref_type": "vest", "has_vest": True}

        cfg = UniformSwapConfig(compositor_version="v13_3_10", background_color=BG_COLOR, output_resolution=(t_w, t_h))
        res = uniform_compositor.composite(
            raw_vae_img=Image.fromarray(t_raw),
            normalized_source_img=Image.fromarray(t_src),
            identity_layer=id_layer,
            raw_quality={},
            config=cfg,
            job_id=f"{suite_name}_{test_name}",
            debug_dir=t_dir / "debug",
        )
        actual_comp = np.array(res["composite_img"])

        diff_map, diff_stats = compute_difference_map(actual_comp, exp_comp, t_valid)

        Image.fromarray(t_src).save(t_dir / "01_source.png")
        Image.fromarray(exp_comp).save(t_dir / "02_expected.png")
        Image.fromarray(actual_comp).save(t_dir / "03_composite.png")
        Image.fromarray(diff_map).save(t_dir / "07_diff_heatmap.png")

        crops = extract_crops(actual_comp, t_type)
        for c_name, c_arr in crops.items():
            Image.fromarray(c_arr).save(t_dir / f"{c_name}.png")

        val_res = qv.validate_candidate(
            candidate_image=actual_comp,
            source_image=t_src,
            identity_layer=id_layer,
            job_id=f"val_{suite_name}_{test_name}",
            background_rgb=BG_COLOR,
            uniform_path=UNIFORM_REF_PATH,
        )

        t_metrics = {
            "validation_passed": val_res["passed"],
            "defects": val_res["defects"],
            "warnings": val_res.get("warnings", []),
            "biometric_similarity": val_res.get("similarity", 0.0),
            "landmark_rmse": val_res.get("geometry_rmse", 0.0),
            "accessory_pixels": int(np.sum(id_layer.get("original_accessory_mask", np.zeros((1, 1), dtype=bool)))),
            "hair_pixels": int(np.sum(id_layer.get("original_hair_mask", np.zeros((1, 1), dtype=bool)))),
            "diff_stats_vs_expected": diff_stats,
            "collar_registration_failure": val_res["checks"].get("collar_registration_failure"),
            "collar_landmark_rmse": val_res["checks"].get("collar_landmark_rmse"),
            "collar_throat_length": val_res["checks"].get("collar_throat_length"),
            "collar_symmetry_v13_3_12": val_res["checks"].get("collar_symmetry_v13_3_12"),
            "bottom_border_stretching": val_res["checks"].get("bottom_border_stretching"),
            "neck_collar_grey_gap": val_res["checks"].get("neck_collar_grey_gap"),
            "severed_braid": val_res["checks"].get("severed_braid"),
            "accessory_area_loss": val_res["checks"].get("accessory_area_loss"),
            "accessory_under_recovery": val_res["checks"].get("accessory_under_recovery"),
            "accessory_over_recovery": val_res["checks"].get("accessory_over_recovery"),
            "original_garment_leakage": val_res["checks"].get("original_garment_leakage"),
            "uncertain_ownership": val_res["checks"].get("uncertain_ownership"),
            "registration_scale": res.get("registration_scale"),
            "registration_dx": res.get("registration_dx"),
            "registration_dy": res.get("registration_dy"),
            # V13.3.13 §8: record the coordinate provenance of this test, so
            # the reports can be reconciled against what actually executed.
            "transform_provenance": {
                "transform_type": t_type,
                "transform_params": params,
                "source_size": [int(t_w), int(t_h)],
                "valid_domain_px": int(np.sum(t_valid)),
                "valid_domain_frac": round(float(np.mean(t_valid)), 4),
                "valid_domain_is_full_frame": bool(np.all(t_valid)),
                "metrics_restricted_to_valid_domain": True,
            },
        }
        all_metrics[suite_name][test_name] = t_metrics

        test_records.append({
            "label": f"{test_name} ({'PASS' if val_res['passed'] else 'FAIL'})",
            "passed": val_res["passed"],
            "composite": actual_comp,
            "crop_01_neck_collar": crops.get("crop_01_neck_collar"),
            "crop_02_floral_bow": crops.get("crop_02_floral_bow"),
            "crop_03_lateral_braid": crops.get("crop_03_lateral_braid"),
            "crop_04_bottom_boundary": crops.get("crop_04_bottom_boundary"),
        })
        logger.info("[%s] %s: passed=%s, defects=%s", suite_name, test_name, val_res["passed"], val_res["defects"])

    return test_records


def main():
    logger.info("Initializing V13.3.12 Transformation Suite...")
    src_rgb = np.array(Image.open(SRC_PATH).convert("RGB"))
    raw_rgb = np.array(Image.open(RAW_PATH).convert("RGB"))
    h, w = src_rgb.shape[:2]
    qv = QualityValidator()

    # Establish baseline
    logger.info("Computing V13.3.12 Baseline (V13.3.12 extraction rules)...")
    base_parse = semantic_parser.parse_source(src_rgb, job_id="v13_3_12_base")
    base_id = identity_extractor.extract(src_rgb, job_id="v13_3_12_base", parse_data=base_parse, debug_dir=OUT_BASE / "baseline_masks")
    base_id["cues"] = {"ref_type": "vest", "has_vest": True}
    base_id["expected_accessory_pixels"] = int(np.sum(base_id.get("original_accessory_mask", np.zeros((h, w), dtype=bool))))

    cfg_base = UniformSwapConfig(compositor_version="v13_3_10", background_color=BG_COLOR, output_resolution=(w, h))
    base_res = uniform_compositor.composite(
        raw_vae_img=Image.fromarray(raw_rgb),
        normalized_source_img=Image.fromarray(src_rgb),
        identity_layer=base_id,
        raw_quality={},
        config=cfg_base,
        job_id="v13_3_12_base",
        debug_dir=OUT_BASE / "baseline_debug",
    )
    base_composite_rgb = np.array(base_res["composite_img"])
    # Save full-resolution baseline composite
    Image.fromarray(base_composite_rgb).save(OUT_BASE / "baseline_full_resolution.png")
    logger.info("Baseline saved. acc_px=%d, hair_px=%d", base_id["expected_accessory_pixels"], int(np.sum(base_id.get("original_hair_mask", np.zeros((h, w), dtype=bool)))))

    all_metrics = {
        "suite_a_geometry": {},
        "suite_b_end_to_end": {},
        "baseline_summary": {
            "version": "v13.3.12",
            "accessory_pixels": base_id["expected_accessory_pixels"],
            "hair_pixels": int(np.sum(base_id.get("original_hair_mask", np.zeros((h, w), dtype=bool)))),
            "resolution": (w, h),
        },
    }

    # Suite A: geometry-only
    records_a = run_suite("suite_a_geometry", False, src_rgb, raw_rgb, base_id, base_composite_rgb, h, w, qv, all_metrics)
    build_comparison_sheet(records_a, OUT_BASE / "master_comparison_sheet_suite_a.png", "Suite A")

    # Suite B: end-to-end
    records_b = run_suite("suite_b_end_to_end", True, src_rgb, raw_rgb, base_id, base_composite_rgb, h, w, qv, all_metrics)
    build_comparison_sheet(records_b, OUT_BASE / "master_comparison_sheet_suite_b.png", "Suite B")

    # Save full-resolution translated composite (Test 04 Suite B)
    t04_dir = OUT_BASE / "suite_b_end_to_end" / "test_04_translation"
    if (t04_dir / "03_composite.png").exists():
        import shutil
        shutil.copy(t04_dir / "03_composite.png", OUT_BASE / "test04_translation_full_resolution.png")

    # Authoritative metrics.json
    metrics_path = OUT_BASE / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(all_metrics, f, indent=2, default=json_default)
    logger.info("metrics.json saved: %s", metrics_path)

    # Print summary
    print("\n=== V13.3.12 SUITE SUMMARY ===")
    for suite in ["suite_a_geometry", "suite_b_end_to_end"]:
        print(f"\n{suite}:")
        for test, m in all_metrics[suite].items():
            status = "PASS" if m["validation_passed"] else "FAIL"
            collar_symm = m.get("collar_symmetry_v13_3_12", {}) or {}
            collar_sym_status = collar_symm.get("status", "?")
            acc_px = m["accessory_pixels"]
            braid_gap = (m.get("severed_braid") or {}).get("score", "?")
            border = (m.get("bottom_border_stretching") or {}).get("score", "?")
            under = (m.get("accessory_under_recovery") or {}).get("status", "?")
            print(f"  {test}: {status:4s} | acc={acc_px:6d}px | braid_gap={braid_gap} | border_cols={border} | under={under} | collar_sym={collar_sym_status} | defects={m['defects']}")

    print(f"\nFull-res baseline: {OUT_BASE / 'baseline_full_resolution.png'}")
    print(f"Suite A sheet: {OUT_BASE / 'master_comparison_sheet_suite_a.png'}")
    print(f"Suite B sheet: {OUT_BASE / 'master_comparison_sheet_suite_b.png'}")
    print(f"Metrics: {metrics_path}")


if __name__ == "__main__":
    main()
