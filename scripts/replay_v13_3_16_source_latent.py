"""One archived Qwen prompt/seed replay with explicit source latent protection."""

import argparse
from functools import partial
import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--saved", type=Path, required=True)
    parser.add_argument("--job", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timeout-seconds", type=int, default=1200)
    args = parser.parse_args()
    if args.timeout_seconds <= 0:
        parser.error("--timeout-seconds must be positive")

    def artifact(label, suffix):
        return args.saved / f"{args.job}_{label}.{suffix}"

    def read(label):
        return Image.open(artifact(label, "png")).convert("RGB")

    from pipelines.uniform_swap.config import UniformSwapConfig
    from pipelines.uniform_swap.uniform_generator import uniform_generator
    from pipelines.qwen_edit_pipeline import qwen_service

    previous = json.loads(artifact("20_effective_generation_config", "json").read_text())
    prompts = json.loads(artifact("05_prompt_and_tokens", "json").read_text())
    config = UniformSwapConfig(
        generation_resolution=tuple(previous["generation_resolution"]),
        output_resolution=tuple(previous["output_resolution"]),
        background_color=tuple(previous["background_color"]),
        steps=previous["steps"], seed=previous["seed"],
        true_cfg_scale=previous["true_cfg_scale"], latent_identity_lock="hard",
        positive_prompt=prompts["positive_prompt"], negative_prompt=prompts["negative_prompt"],
    )
    edit = np.asarray(read("12_edit_mask_actual"))[..., 0] > 127
    protect = np.asarray(read("13_hard_protection_mask_actual"))[..., 0] > 127
    args.output.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    bounded_service = SimpleNamespace(qwen_edit_enhancer=partial(
        qwen_service.qwen_edit_enhancer, timeout_seconds=args.timeout_seconds
    ))
    result = uniform_generator.generate(
        qwen_pipeline_instance=bounded_service, conditioning_image=read("10_qwen_image_1_actual"),
        uniform_reference_image=read("11_qwen_image_2_actual"), config=config,
        edit_region=edit, hard_protect=protect, job_id="v13_3_16_source_latent",
        debug_dir=args.output,
    )
    result["raw_vae_decoder_img"].save(args.output / "source_guided_candidate.png")
    (args.output / "generation_metrics.json").write_text(json.dumps({
        "elapsed_seconds": time.perf_counter() - start, "seed": config.seed,
        "archive": args.job, "latent_lock": "hard", "steps": config.steps,
        "edit_pixels": int(edit.sum()), "protected_pixels": int(protect.sum()),
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
