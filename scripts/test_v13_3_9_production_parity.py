"""Test V13.3.9 Production Pipeline Parity with Ablation Stage G6."""

import sys
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipelines.uniform_swap.config import UniformSwapConfig
from pipelines.uniform_swap.compositor import uniform_compositor
from pipelines.uniform_swap.identity_extractor import identity_extractor
from pipelines.uniform_swap.semantic_parser import semantic_parser

def main():
    debug_dir = ROOT / "outputs" / "production_acceptance" / "PA_04_NoBows_Vest_debug"
    src_path = debug_dir / "02_normalized_source.png"
    raw_path = debug_dir / "raw_candidate_resized.png"
    g6_path = ROOT / "outputs" / "production_acceptance" / "pa04_v13_3_8" / "PA_04_ablation_G6_final_composite.png"

    assert src_path.exists(), f"Source image missing: {src_path}"
    assert raw_path.exists(), f"Raw candidate missing: {raw_path}"
    assert g6_path.exists(), f"G6 reference missing: {g6_path}"

    src_img = Image.open(src_path).convert("RGB")
    raw_img = Image.open(raw_path).convert("RGB")
    g6_ref = np.array(Image.open(g6_path).convert("RGB"))

    config = UniformSwapConfig(
        compositor_version="v13_3_9",
        background_color=(211, 211, 211),
        output_resolution=(800, 1024),
    )

    print("Running production identity extractor...")
    src_rgb = np.array(src_img)
    parse_data = semantic_parser.parse_source(src_rgb, job_id="parity_test_src")
    id_layer = identity_extractor.extract(
        src_rgb,
        job_id="parity_test_src",
        parse_data=parse_data,
    )

    print("Running production uniform compositor (v13_3_9)...")
    res = uniform_compositor.composite(
        raw_vae_img=raw_img,
        normalized_source_img=src_img,
        identity_layer=id_layer,
        raw_quality={},
        config=config,
        job_id="parity_test",
        debug_dir=ROOT / "outputs" / "production_acceptance" / "pa04_v13_3_9_parity",
    )

    prod_composite = np.array(res["composite_img"])

    diff = np.abs(prod_composite.astype(int) - g6_ref.astype(int))
    max_diff = np.max(diff)
    mean_diff = np.mean(diff)
    px_diff_gt5 = np.sum(diff.max(axis=-1) > 5)

    print(f"Comparison with Stage G6:")
    print(f"Max pixel channel diff: {max_diff}")
    print(f"Mean pixel channel diff: {mean_diff:.4f}")
    print(f"Pixels with diff > 5: {px_diff_gt5} / {800*1024} ({px_diff_gt5 / (800*1024) * 100:.2f}%)")
    
    # Save output for inspection
    out_dir = ROOT / "outputs" / "production_acceptance" / "pa04_v13_3_9_parity"
    out_dir.mkdir(parents=True, exist_ok=True)
    res["composite_img"].save(out_dir / "PA_04_production_v13_3_9_composite.png")
    print(f"Saved production composite to {out_dir / 'PA_04_production_v13_3_9_composite.png'}")

if __name__ == "__main__":
    main()
