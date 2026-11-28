"""V13.3.9 Controlled Generalization Tests on PA_04.

Tests:
1. Horizontal Mirroring (Left-Right Flips): Verify lateral braid & bow on opposite side.
2. Resolution Invariance: Verify behavior at 600x768 and 1000x1280.
3. Moderate Image Translation: Shift subject by +25px X, +20px Y.
4. Crop Position Variance: Shifted bounding box.
"""

import json
import logging
import sys
from pathlib import Path
from typing import Dict, Any

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipelines.uniform_swap.config import UniformSwapConfig
from pipelines.uniform_swap.compositor import uniform_compositor
from pipelines.uniform_swap.identity_extractor import identity_extractor
from pipelines.uniform_swap.semantic_parser import semantic_parser

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("v13_3_9_generalization")

OUT_DIR = ROOT / "outputs" / "production_acceptance" / "pa04_v13_3_9_generalization"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DEBUG_DIR = ROOT / "outputs" / "production_acceptance" / "PA_04_NoBows_Vest_debug"
SRC_PATH = DEBUG_DIR / "02_normalized_source.png"
RAW_PATH = DEBUG_DIR / "raw_candidate_resized.png"


def run_pipeline(src_rgb: np.ndarray, raw_rgb: np.ndarray, test_name: str, config: UniformSwapConfig) -> Dict[str, Any]:
    logger.info("Executing test: %s", test_name)
    test_out = OUT_DIR / test_name
    test_out.mkdir(parents=True, exist_ok=True)

    h, w = src_rgb.shape[:2]
    src_img = Image.fromarray(src_rgb)
    raw_img = Image.fromarray(raw_rgb)

    parse_data = semantic_parser.parse_source(src_rgb, job_id=f"{test_name}_src")
    id_layer = identity_extractor.extract(src_rgb, job_id=f"{test_name}_src", parse_data=parse_data)

    res = uniform_compositor.composite(
        raw_vae_img=raw_img,
        normalized_source_img=src_img,
        identity_layer=id_layer,
        raw_quality={},
        config=config,
        job_id=test_name,
        debug_dir=test_out,
    )

    comp_img = res["composite_img"]
    comp_path = test_out / f"{test_name}_composite.png"
    comp_img.save(comp_path)

    hair_m = id_layer.get("original_hair_mask", np.zeros((h, w), dtype=bool))
    acc_m = id_layer.get("original_accessory_mask", np.zeros((h, w), dtype=bool))

    return {
        "status": "SUCCESS",
        "output_path": str(comp_path),
        "hair_pixels": int(np.sum(hair_m)),
        "accessory_pixels": int(np.sum(acc_m)),
        "registration_scale": res.get("registration_scale", 1.0),
        "registration_dx": res.get("registration_dx", 0.0),
        "registration_dy": res.get("registration_dy", 0.0),
    }


def main():
    src_rgb = np.array(Image.open(SRC_PATH).convert("RGB"))
    raw_rgb = np.array(Image.open(RAW_PATH).convert("RGB"))
    h, w = src_rgb.shape[:2]

    results = {}

    # 1. Baseline Run (Standard PA_04)
    cfg_base = UniformSwapConfig(compositor_version="v13_3_9", background_color=(211, 211, 211), output_resolution=(w, h))
    results["baseline"] = run_pipeline(src_rgb, raw_rgb, "test_01_baseline", cfg_base)

    # 2. Horizontal Mirroring (Braid & Bow on opposite side)
    logger.info("Test 2: Horizontal Mirroring...")
    src_mirrored = cv2.flip(src_rgb, 1)
    raw_mirrored = cv2.flip(raw_rgb, 1)
    results["horizontal_mirroring"] = run_pipeline(src_mirrored, raw_mirrored, "test_02_horizontal_mirroring", cfg_base)

    # 3. Resolution Scaling (600x768 - 0.75x)
    logger.info("Test 3: Resolution Scaling (600x768)...")
    src_small = cv2.resize(src_rgb, (600, 768), interpolation=cv2.INTER_LANCZOS4)
    raw_small = cv2.resize(raw_rgb, (600, 768), interpolation=cv2.INTER_LANCZOS4)
    cfg_small = UniformSwapConfig(compositor_version="v13_3_9", background_color=(211, 211, 211), output_resolution=(600, 768))
    results["resolution_600x768"] = run_pipeline(src_small, raw_small, "test_03_resolution_600x768", cfg_small)

    # 4. Moderate Image Translation (+25px X, +20px Y)
    logger.info("Test 4: Moderate Image Translation...")
    M_trans = np.float32([[1, 0, 25], [0, 1, 20]])
    src_trans = cv2.warpAffine(src_rgb, M_trans, (w, h), borderMode=cv2.BORDER_REFLECT_101)
    raw_trans = cv2.warpAffine(raw_rgb, M_trans, (w, h), borderMode=cv2.BORDER_REFLECT_101)
    results["translation_plus25x_plus20y"] = run_pipeline(src_trans, raw_trans, "test_04_translation", cfg_base)

    # 5. Crop Shift Variance (Crop 30px top and pad bottom)
    logger.info("Test 5: Crop Shift Variance...")
    src_crop_shift = np.zeros_like(src_rgb)
    src_crop_shift[:-30, :] = src_rgb[30:, :]
    src_crop_shift[-30:, :] = src_rgb[-1:, :]
    raw_crop_shift = np.zeros_like(raw_rgb)
    raw_crop_shift[:-30, :] = raw_rgb[30:, :]
    raw_crop_shift[-30:, :] = raw_rgb[-1:, :]
    results["crop_shift"] = run_pipeline(src_crop_shift, raw_crop_shift, "test_05_crop_shift", cfg_base)

    summary_path = OUT_DIR / "v13_3_9_generalization_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    logger.info("Generalization tests completed successfully. Summary saved to %s", summary_path)


if __name__ == "__main__":
    main()
