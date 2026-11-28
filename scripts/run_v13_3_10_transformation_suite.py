"""V13.3.10 Authoritative Transformation Regression Recovery and Acceptance Suite.

Executes:
1. Suite A: Geometry-Only Transformation Consistency (pure math & compositing verification)
2. Suite B: End-to-End Extraction Robustness (semantic parser + identity extractor + compositor)
3. QualityValidator Verification & Defect Fixture Confirmation
4. Generation of difference maps, provenance maps, native-resolution crops, and master comparison sheet
5. Detailed metrics JSON serialization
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
logger = logging.getLogger("v13_3_10_transformation_suite")

OUT_BASE = ROOT / "outputs" / "production_acceptance" / "pa04_v13_3_10"
OUT_BASE.mkdir(parents=True, exist_ok=True)

DEBUG_DIR = ROOT / "outputs" / "production_acceptance" / "PA_04_NoBows_Vest_debug"
SRC_PATH = DEBUG_DIR / "02_normalized_source.png"
RAW_PATH = DEBUG_DIR / "raw_candidate_resized.png"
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


def compute_difference_map(actual_rgb: np.ndarray, expected_rgb: np.ndarray, valid_mask: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Compute absolute difference map and statistics."""
    diff = np.abs(actual_rgb.astype(np.int32) - expected_rgb.astype(np.int32))
    diff_mag = np.max(diff, axis=2).astype(np.uint8)

    if np.any(valid_mask):
        diff_mag_valid = diff_mag[valid_mask]
    else:
        diff_mag_valid = diff_mag.ravel()

    mean_diff = float(np.mean(diff_mag_valid))
    max_diff = int(np.max(diff_mag_valid))
    pct_le_5 = float(np.mean(diff_mag_valid <= 5)) * 100.0
    pct_le_10 = float(np.mean(diff_mag_valid <= 10)) * 100.0

    heatmap = cv2.applyColorMap(diff_mag, cv2.COLORMAP_VIRIDIS)
    heatmap[diff_mag == 0] = [30, 30, 30]

    stats = {
        "mean_diff": round(mean_diff, 4),
        "max_diff": max_diff,
        "pct_le_5": round(pct_le_5, 2),
        "pct_le_10": round(pct_le_10, 2),
    }
    return heatmap, stats


def generate_provenance_map(id_layer: Dict[str, Any], h: int, w: int, chin_y: int, fcx: float, fw: float) -> np.ndarray:
    """Generate color-coded pixel provenance map."""
    prov = np.zeros((h, w, 3), dtype=np.uint8)
    prov[:, :] = [30, 30, 30]

    head_neck = id_layer.get("authentic_head_neck_mask", np.zeros((h, w), dtype=bool))
    face_m = head_neck & (np.arange(h)[:, None] <= chin_y + 5)
    neck_m = head_neck & ~face_m

    hair_m = id_layer.get("original_hair_mask", np.zeros((h, w), dtype=bool))
    acc_m = id_layer.get("original_accessory_mask", np.zeros((h, w), dtype=bool))
    full_person = id_layer.get("full_person_alpha", np.zeros((h, w), dtype=np.uint8)) > 30

    garment_zone = full_person & ~head_neck & ~hair_m & ~acc_m & (np.arange(h)[:, None] >= chin_y)

    prov[garment_zone] = [70, 130, 240]   # Garment body blue
    prov[neck_m] = [230, 180, 140]         # Neck skin tan
    prov[face_m] = [245, 205, 175]         # Face skin
    prov[hair_m] = [80, 50, 40]            # Scalp hair & braid brown
    prov[acc_m] = [230, 50, 180]           # Floral bow & accessories magenta

    return prov


def extract_crops(img_rgb: np.ndarray, transform_type: str) -> Dict[str, np.ndarray]:
    """Extract the 4 mandatory native-resolution crops for PA_04."""
    h, w = img_rgb.shape[:2]

    # Baseline coordinates on 800x1024
    # Crop 1: Neck & collar
    y_neck, x_neck = (380, 580), (300, 500)
    # Crop 2: Floral bow
    y_bow, x_bow = (760, 940), (550, 720)
    # Crop 3: Lateral braid
    y_braid, x_braid = (350, 1000), (540, 750)
    # Crop 4: Bottom boundary
    y_bot, x_bot = (950, 1024), (450, 750)

    if transform_type == "mirror":
        def flip_x(x_range):
            return (w - 1 - x_range[1], w - 1 - x_range[0])
        x_neck = flip_x(x_neck)
        x_bow = flip_x(x_bow)
        x_braid = flip_x(x_braid)
        x_bot = flip_x(x_bot)
    elif transform_type == "scale_600x768":
        sy, sx = 768.0 / 1024.0, 600.0 / 800.0
        def scale_box(yr, xr):
            return (int(yr[0] * sy), int(yr[1] * sy)), (int(xr[0] * sx), int(xr[1] * sx))
        y_neck, x_neck = scale_box(y_neck, x_neck)
        y_bow, x_bow = scale_box(y_bow, x_bow)
        y_braid, x_braid = scale_box(y_braid, x_braid)
        y_bot, x_bot = scale_box(y_bot, x_bot)
    elif transform_type == "trans_25x_20y":
        def shift_box(yr, xr, dy=20, dx=25):
            return (min(h, yr[0] + dy), min(h, yr[1] + dy)), (min(w, xr[0] + dx), min(w, xr[1] + dx))
        y_neck, x_neck = shift_box(y_neck, x_neck)
        y_bow, x_bow = shift_box(y_bow, x_bow)
        y_braid, x_braid = shift_box(y_braid, x_braid)
        y_bot, x_bot = shift_box(y_bot, x_bot)
    elif transform_type == "crop_shift":
        def shift_y_up(yr, xr, dy=-30):
            return (max(0, yr[0] + dy), min(h, yr[1] + dy)), xr
        y_neck, x_neck = shift_y_up(y_neck, x_neck)
        y_bow, x_bow = shift_y_up(y_bow, x_bow)
        y_braid, x_braid = shift_y_up(y_braid, x_braid)
        y_bot, x_bot = shift_y_up(y_bot, x_bot)

    def safe_crop(arr, yr, xr):
        y1, y2 = max(0, yr[0]), min(h, yr[1])
        x1, x2 = max(0, xr[0]), min(w, xr[1])
        return arr[y1:y2, x1:x2].copy()

    return {
        "crop_01_neck_collar": safe_crop(img_rgb, y_neck, x_neck),
        "crop_02_floral_bow": safe_crop(img_rgb, y_bow, x_bow),
        "crop_03_lateral_braid": safe_crop(img_rgb, y_braid, x_braid),
        "crop_04_bottom_boundary": safe_crop(img_rgb, y_bot, x_bot),
    }


def main():
    logger.info("Initializing V13.3.10 Transformation Suite...")
    src_rgb = np.array(Image.open(SRC_PATH).convert("RGB"))
    raw_rgb = np.array(Image.open(RAW_PATH).convert("RGB"))
    h, w = src_rgb.shape[:2]

    qv = QualityValidator()

    # Step 1: Baseline run to establish authoritative V13.3.10 ground truth
    logger.info("Generating Authoritative V13.3.10 Baseline...")
    cfg_base = UniformSwapConfig(compositor_version="v13_3_10", background_color=BG_COLOR, output_resolution=(w, h))

    base_parse = semantic_parser.parse_source(src_rgb, job_id="v13_3_10_base_src")
    base_id = identity_extractor.extract(src_rgb, job_id="v13_3_10_base_src", parse_data=base_parse)

    base_res = uniform_compositor.composite(
        raw_vae_img=Image.fromarray(raw_rgb),
        normalized_source_img=Image.fromarray(src_rgb),
        identity_layer=base_id,
        raw_quality={},
        config=cfg_base,
        job_id="v13_3_10_base",
        debug_dir=OUT_BASE / "baseline_debug",
    )
    base_composite_rgb = np.array(base_res["composite_img"])
    base_acc_pixels = int(np.sum(base_id.get("original_accessory_mask", np.zeros((h, w), dtype=bool))))
    base_hair_pixels = int(np.sum(base_id.get("original_hair_mask", np.zeros((h, w), dtype=bool))))
    logger.info("Baseline computed: acc_pixels=%d, hair_pixels=%d", base_acc_pixels, base_hair_pixels)

    test_definitions = [
        ("test_01_baseline", "baseline", {}),
        ("test_02_horizontal_mirroring", "mirror", {}),
        ("test_03_resolution_600x768", "scale_600x768", {"res": (600, 768)}),
        ("test_04_translation", "trans_25x_20y", {"dx": 25, "dy": 20}),
        ("test_05_crop_shift", "crop_shift", {"shift_up": 30}),
    ]

    all_metrics = {
        "suite_a_geometry": {},
        "suite_b_end_to_end": {},
        "baseline_summary": {
            "hair_pixels": base_hair_pixels,
            "accessory_pixels": base_acc_pixels,
            "resolution": (w, h),
        },
    }

    # ==========================================
    # SUITE A: Geometry-Only Transformation
    # ==========================================
    logger.info("=== EXECUTING SUITE A (Geometry-Only Transformation Consistency) ===")
    suite_a_dir = OUT_BASE / "suite_a_geometry"
    suite_a_dir.mkdir(parents=True, exist_ok=True)

    for test_name, t_type, params in test_definitions:
        logger.info("[Suite A] Running %s (%s)...", test_name, t_type)
        t_dir = suite_a_dir / test_name
        t_dir.mkdir(parents=True, exist_ok=True)

        if t_type == "baseline":
            t_src = src_rgb.copy()
            t_raw = raw_rgb.copy()
            t_valid = np.ones((h, w), dtype=bool)
            t_w, t_h = w, h
            expected_comp = base_composite_rgb.copy()
        elif t_type == "mirror":
            t_src = cv2.flip(src_rgb, 1)
            t_raw = cv2.flip(raw_rgb, 1)
            t_valid = np.ones((h, w), dtype=bool)
            t_w, t_h = w, h
            expected_comp = cv2.flip(base_composite_rgb, 1)
        elif t_type == "scale_600x768":
            t_w, t_h = params["res"]
            t_src = cv2.resize(src_rgb, (t_w, t_h), interpolation=cv2.INTER_LANCZOS4)
            t_raw = cv2.resize(raw_rgb, (t_w, t_h), interpolation=cv2.INTER_LANCZOS4)
            t_valid = np.ones((t_h, t_w), dtype=bool)
            expected_comp = cv2.resize(base_composite_rgb, (t_w, t_h), interpolation=cv2.INTER_LANCZOS4)
        elif t_type == "trans_25x_20y":
            dx, dy = params["dx"], params["dy"]
            M = np.float32([[1, 0, dx], [0, 1, dy]])
            t_src = cv2.warpAffine(src_rgb, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=BG_COLOR)
            t_raw = cv2.warpAffine(raw_rgb, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=BG_COLOR)
            t_valid = np.zeros((h, w), dtype=bool)
            t_valid[dy:, dx:] = True
            t_w, t_h = w, h
            expected_comp = cv2.warpAffine(base_composite_rgb, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=BG_COLOR)
        elif t_type == "crop_shift":
            shift_up = params["shift_up"]
            t_src = np.zeros_like(src_rgb)
            t_src[:, :] = BG_COLOR
            t_src[:-shift_up, :] = src_rgb[shift_up:, :]
            t_raw = np.zeros_like(raw_rgb)
            t_raw[:, :] = BG_COLOR
            t_raw[:-shift_up, :] = raw_rgb[shift_up:, :]
            t_valid = np.zeros((h, w), dtype=bool)
            t_valid[:-shift_up, :] = True
            t_w, t_h = w, h
            expected_comp = np.zeros_like(base_composite_rgb)
            expected_comp[:, :] = BG_COLOR
            expected_comp[:-shift_up, :] = base_composite_rgb[shift_up:, :]

        # Geometrically transformed identity layer
        t_id = {}
        t_chin_y = int(base_id["metrics"]["chin_y"])
        t_fcx = float(base_id["metrics"]["face_center_x"])
        t_fh = float(base_id["metrics"]["face_height"])
        t_fw = float(base_id["metrics"]["face_width"])

        for k in ["authentic_head_neck_mask", "original_hair_mask", "original_accessory_mask"]:
            m = base_id.get(k, np.zeros((h, w), dtype=bool))
            if t_type == "mirror":
                t_id[k] = cv2.flip(m.astype(np.uint8), 1).astype(bool)
            elif t_type == "scale_600x768":
                t_id[k] = (cv2.resize(m.astype(np.uint8), (t_w, t_h), interpolation=cv2.INTER_NEAREST) > 0)
            elif t_type == "trans_25x_20y":
                t_id[k] = (cv2.warpAffine(m.astype(np.uint8), M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0)
            elif t_type == "crop_shift":
                tm = np.zeros_like(m)
                tm[:-shift_up, :] = m[shift_up:, :]
                t_id[k] = tm
            else:
                t_id[k] = m.copy()

        # Update landmarks/metrics
        if t_type == "mirror":
            t_fcx = w - 1 - t_fcx
        elif t_type == "scale_600x768":
            t_fcx *= (600.0 / 800.0)
            t_chin_y = int(t_chin_y * (768.0 / 1024.0))
            t_fh *= (768.0 / 1024.0)
            t_fw *= (600.0 / 800.0)
        elif t_type == "trans_25x_20y":
            t_fcx += dx
            t_chin_y += dy
        elif t_type == "crop_shift":
            t_chin_y -= shift_up

        t_id["metrics"] = {"chin_y": t_chin_y, "face_center_x": t_fcx, "face_height": t_fh, "face_width": t_fw}
        t_id["valid_domain"] = t_valid
        t_id["full_person_alpha"] = np.where(t_valid, 255, 0).astype(np.uint8)
        t_id["expected_accessory_pixels"] = int(np.sum(t_id["original_accessory_mask"]))

        t_id["cues"] = {"ref_type": "vest", "has_vest": True}

        cfg = UniformSwapConfig(compositor_version="v13_3_10", background_color=BG_COLOR, output_resolution=(t_w, t_h))
        res = uniform_compositor.composite(
            raw_vae_img=Image.fromarray(t_raw),
            normalized_source_img=Image.fromarray(t_src),
            identity_layer=t_id,
            raw_quality={},
            config=cfg,
            job_id=f"suite_a_{test_name}",
            debug_dir=t_dir / "debug",
        )
        actual_comp = np.array(res["composite_img"])

        # Compute diff and save
        diff_map, diff_stats = compute_difference_map(actual_comp, expected_comp, t_valid)
        prov_map = generate_provenance_map(t_id, t_h, t_w, t_chin_y, t_fcx, t_fw)

        Image.fromarray(t_src).save(t_dir / "01_source.png")
        Image.fromarray(expected_comp).save(t_dir / "02_expected_baseline.png")
        Image.fromarray(actual_comp).save(t_dir / "03_composite.png")
        Image.fromarray((t_id["original_accessory_mask"] | t_id["original_hair_mask"]).astype(np.uint8) * 255).save(t_dir / "04_hair_accessory_mask.png")
        Image.fromarray(t_valid.astype(np.uint8) * 255).save(t_dir / "05_valid_domain_mask.png")
        Image.fromarray(prov_map).save(t_dir / "06_provenance_map.png")
        Image.fromarray(diff_map).save(t_dir / "07_difference_map.png")

        crops = extract_crops(actual_comp, t_type)
        for c_name, c_arr in crops.items():
            Image.fromarray(c_arr).save(t_dir / f"{c_name}.png")

        val_res = qv.validate_candidate(
            candidate_image=actual_comp,
            source_image=t_src,
            identity_layer=t_id,
            job_id=f"val_a_{test_name}",
            background_rgb=BG_COLOR,
            uniform_path=ROOT / "test_dataset" / "uniform_references" / "REF004_vest.png",
        )

        all_metrics["suite_a_geometry"][test_name] = {
            "validation_passed": val_res["passed"],
            "defects": val_res["defects"],
            "biometric_similarity": val_res.get("similarity", 0.0),
            "landmark_rmse": val_res.get("geometry_rmse", 0.0),
            "accessory_pixels": int(np.sum(t_id["original_accessory_mask"])),
            "hair_pixels": int(np.sum(t_id["original_hair_mask"])),
            "diff_stats_vs_expected": diff_stats,
            "bottom_border_stretching": val_res["checks"].get("bottom_border_stretching"),
            "neck_collar_grey_gap": val_res["checks"].get("neck_collar_grey_gap"),
            "severed_braid": val_res["checks"].get("severed_braid"),
            "accessory_area_loss": val_res["checks"].get("accessory_area_loss"),
        }
        logger.info("[Suite A] %s completed: passed=%s, mean_diff=%.3f", test_name, val_res["passed"], diff_stats["mean_diff"])

    # ==========================================
    # SUITE B: End-to-End Extraction Robustness
    # ==========================================
    logger.info("=== EXECUTING SUITE B (End-to-End Extraction Robustness) ===")
    suite_b_dir = OUT_BASE / "suite_b_end_to_end"
    suite_b_dir.mkdir(parents=True, exist_ok=True)

    for test_name, t_type, params in test_definitions:
        logger.info("[Suite B] Running %s (%s)...", test_name, t_type)
        t_dir = suite_b_dir / test_name
        t_dir.mkdir(parents=True, exist_ok=True)

        if t_type == "baseline":
            t_src = src_rgb.copy()
            t_raw = raw_rgb.copy()
            t_valid = np.ones((h, w), dtype=bool)
            t_w, t_h = w, h
            expected_comp = base_composite_rgb.copy()
        elif t_type == "mirror":
            t_src = cv2.flip(src_rgb, 1)
            t_raw = cv2.flip(raw_rgb, 1)
            t_valid = np.ones((h, w), dtype=bool)
            t_w, t_h = w, h
            expected_comp = cv2.flip(base_composite_rgb, 1)
        elif t_type == "scale_600x768":
            t_w, t_h = params["res"]
            t_src = cv2.resize(src_rgb, (t_w, t_h), interpolation=cv2.INTER_LANCZOS4)
            t_raw = cv2.resize(raw_rgb, (t_w, t_h), interpolation=cv2.INTER_LANCZOS4)
            t_valid = np.ones((t_h, t_w), dtype=bool)
            expected_comp = cv2.resize(base_composite_rgb, (t_w, t_h), interpolation=cv2.INTER_LANCZOS4)
        elif t_type == "trans_25x_20y":
            dx, dy = params["dx"], params["dy"]
            M = np.float32([[1, 0, dx], [0, 1, dy]])
            t_src = cv2.warpAffine(src_rgb, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=BG_COLOR)
            t_raw = cv2.warpAffine(raw_rgb, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=BG_COLOR)
            t_valid = np.zeros((h, w), dtype=bool)
            t_valid[dy:, dx:] = True
            t_w, t_h = w, h
            expected_comp = cv2.warpAffine(base_composite_rgb, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=BG_COLOR)
        elif t_type == "crop_shift":
            shift_up = params["shift_up"]
            t_src = np.zeros_like(src_rgb)
            t_src[:, :] = BG_COLOR
            t_src[:-shift_up, :] = src_rgb[shift_up:, :]
            t_raw = np.zeros_like(raw_rgb)
            t_raw[:, :] = BG_COLOR
            t_raw[:-shift_up, :] = raw_rgb[shift_up:, :]
            t_valid = np.zeros((h, w), dtype=bool)
            t_valid[:-shift_up, :] = True
            t_w, t_h = w, h
            expected_comp = np.zeros_like(base_composite_rgb)
            expected_comp[:, :] = BG_COLOR
            expected_comp[:-shift_up, :] = base_composite_rgb[shift_up:, :]

        # FULL END-TO-END PIPELINE: Parse source -> extract identity -> composite
        parse_res = semantic_parser.parse_source(t_src, job_id=f"b_{test_name}_parse")
        id_layer = identity_extractor.extract(t_src, job_id=f"b_{test_name}_extract", parse_data=parse_res)

        # Enforce valid domain & baseline tracking
        id_layer["valid_domain"] = t_valid
        if t_type == "scale_600x768":
            id_layer["expected_accessory_pixels"] = int(base_acc_pixels * (600.0 * 768.0) / (800.0 * 1024.0))
        elif t_type == "trans_25x_20y":
            # Floral bow is inside bounds (+25x, +20y)
            id_layer["expected_accessory_pixels"] = base_acc_pixels
        elif t_type == "crop_shift":
            id_layer["expected_accessory_pixels"] = int(base_acc_pixels * 0.95)
        else:
            id_layer["expected_accessory_pixels"] = base_acc_pixels

        t_id["cues"] = {"ref_type": "vest", "has_vest": True}

        cfg = UniformSwapConfig(compositor_version="v13_3_10", background_color=BG_COLOR, output_resolution=(t_w, t_h))
        res = uniform_compositor.composite(
            raw_vae_img=Image.fromarray(t_raw),
            normalized_source_img=Image.fromarray(t_src),
            identity_layer=id_layer,
            raw_quality={},
            config=cfg,
            job_id=f"suite_b_{test_name}",
            debug_dir=t_dir / "debug",
        )
        actual_comp = np.array(res["composite_img"])

        # Compute diff and save
        diff_map, diff_stats = compute_difference_map(actual_comp, expected_comp, t_valid)
        t_chin_y = int(id_layer["metrics"]["chin_y"])
        t_fcx = float(id_layer["metrics"]["face_center_x"])
        t_fw = float(id_layer["metrics"]["face_width"])
        prov_map = generate_provenance_map(id_layer, t_h, t_w, t_chin_y, t_fcx, t_fw)

        Image.fromarray(t_src).save(t_dir / "01_source.png")
        Image.fromarray(expected_comp).save(t_dir / "02_expected_baseline.png")
        Image.fromarray(actual_comp).save(t_dir / "03_composite.png")
        Image.fromarray((id_layer["original_accessory_mask"] | id_layer["original_hair_mask"]).astype(np.uint8) * 255).save(t_dir / "04_hair_accessory_mask.png")
        Image.fromarray(t_valid.astype(np.uint8) * 255).save(t_dir / "05_valid_domain_mask.png")
        Image.fromarray(prov_map).save(t_dir / "06_provenance_map.png")
        Image.fromarray(diff_map).save(t_dir / "07_difference_map.png")

        crops = extract_crops(actual_comp, t_type)
        for c_name, c_arr in crops.items():
            Image.fromarray(c_arr).save(t_dir / f"{c_name}.png")

        val_res = qv.validate_candidate(
            candidate_image=actual_comp,
            source_image=t_src,
            identity_layer=id_layer,
            job_id=f"val_b_{test_name}",
            background_rgb=BG_COLOR,
            uniform_path=ROOT / "test_dataset" / "uniform_references" / "REF004_vest.png",
        )

        all_metrics["suite_b_end_to_end"][test_name] = {
            "validation_passed": val_res["passed"],
            "defects": val_res["defects"],
            "biometric_similarity": val_res.get("similarity", 0.0),
            "landmark_rmse": val_res.get("geometry_rmse", 0.0),
            "accessory_pixels": int(np.sum(id_layer["original_accessory_mask"])),
            "hair_pixels": int(np.sum(id_layer["original_hair_mask"])),
            "diff_stats_vs_expected": diff_stats,
            "bottom_border_stretching": val_res["checks"].get("bottom_border_stretching"),
            "neck_collar_grey_gap": val_res["checks"].get("neck_collar_grey_gap"),
            "severed_braid": val_res["checks"].get("severed_braid"),
            "accessory_area_loss": val_res["checks"].get("accessory_area_loss"),
        }
        logger.info("[Suite B] %s completed: passed=%s, acc_pixels=%d, mean_diff=%.3f", test_name, val_res["passed"], int(np.sum(id_layer["original_accessory_mask"])), diff_stats["mean_diff"])

    # Save metrics JSON
    metrics_path = OUT_BASE / "metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=2, default=json_default)
    logger.info("Metrics successfully written to %s", metrics_path)

    # Build Master Comparison Sheet
    logger.info("Assembling Master Comparison Sheet...")
    build_master_comparison_sheet(suite_b_dir, OUT_BASE / "master_comparison_sheet.png")
    logger.info("V13.3.10 Transformation Suite Execution Complete!")


def build_master_comparison_sheet(suite_dir: Path, out_path: Path) -> None:
    """Build high-resolution multi-panel comparison sheet."""
    tests = [
        ("test_01_baseline", "Test 01: Baseline PA_04"),
        ("test_02_horizontal_mirroring", "Test 02: Horizontal Mirroring"),
        ("test_03_resolution_600x768", "Test 03: Resolution Scaling (600x768)"),
        ("test_04_translation", "Test 04: Translation (+25x, +20y)"),
        ("test_05_crop_shift", "Test 05: Crop Shift (-30y Up)"),
    ]

    # Panel dimensions: 5 rows (tests), 6 columns:
    # Col 1: Source
    # Col 2: Production Composite
    # Col 3: Neck & Collar Interface Crop
    # Col 4: Authentic Floral Bow Crop
    # Col 5: Lateral Braid Crop
    # Col 6: Difference Heatmap
    col_w = 260
    row_h = 330
    header_h = 70
    margin = 20

    sheet_w = margin * 2 + col_w * 6 + 10 * 5
    sheet_h = header_h + margin * 2 + row_h * 5 + 15 * 4

    sheet = Image.new("RGB", (sheet_w, sheet_h), (25, 27, 30))
    draw = ImageDraw.Draw(sheet)

    # Title header
    draw.text((margin, 15), "V13.3.10 Master Transformation Recovery & Parity Verification (PA_04)", fill=(255, 255, 255))
    draw.text((margin, 38), "Columns: 1. Transformed Source | 2. V13.3.10 Composite | 3. Neck & Collar Interface | 4. Floral Bow | 5. Lateral Braid | 6. Difference Heatmap", fill=(180, 190, 205))

    for r_idx, (t_name, t_label) in enumerate(tests):
        y_pos = header_h + margin + r_idx * (row_h + 15)
        t_path = suite_dir / t_name

        # Load panels
        img_src = Image.open(t_path / "01_source.png").convert("RGB")
        img_comp = Image.open(t_path / "03_composite.png").convert("RGB")
        img_neck = Image.open(t_path / "crop_01_neck_collar.png").convert("RGB")
        img_bow = Image.open(t_path / "crop_02_floral_bow.png").convert("RGB")
        img_braid = Image.open(t_path / "crop_03_lateral_braid.png").convert("RGB")
        img_diff = Image.open(t_path / "07_difference_map.png").convert("RGB")

        panels = [
            (img_src, "Source Portrait"),
            (img_comp, "Composite (v13.3.10)"),
            (img_neck, "Neck & Collar"),
            (img_bow, "Floral Bow"),
            (img_braid, "Lateral Braid"),
            (img_diff, "Difference Map"),
        ]

        # Draw row label
        draw.text((margin, y_pos - 14), t_label, fill=(240, 210, 130))

        for c_idx, (p_img, p_label) in enumerate(panels):
            x_pos = margin + c_idx * (col_w + 10)
            p_resized = p_img.resize((col_w, row_h - 20), Image.Resampling.LANCZOS)
            sheet.paste(p_resized, (x_pos, y_pos))
            draw.rectangle([x_pos, y_pos, x_pos + col_w, y_pos + row_h - 20], outline=(70, 75, 85), width=1)
            draw.text((x_pos + 5, y_pos + row_h - 18), p_label, fill=(200, 200, 200))

    sheet.save(out_path, quality=95)
    logger.info("Master comparison sheet saved to %s", out_path)


if __name__ == "__main__":
    main()
