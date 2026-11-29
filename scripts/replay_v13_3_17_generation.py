"""Run a bounded V13.3.17 archived-portrait generation trial."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    strategy = parser.add_mutually_exclusive_group()
    strategy.add_argument("--weighted", action="store_true")
    strategy.add_argument("--conservative", action="store_true")
    parser.add_argument("--preflight", action="store_true", help="Export regions without loading Qwen")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False if not args.worker else True)
    if not args.worker and not args.preflight:
        command = [sys.executable, "-X", "faulthandler", __file__, str(args.output), "--worker"]
        if args.weighted:
            command.append("--weighted")
        if args.conservative:
            command.append("--conservative")
        start = time.monotonic()
        reason = None
        pressure_samples = 0
        with (args.output / "run.log").open("w", encoding="utf-8") as log:
            with subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT) as worker:
                while worker.poll() is None:
                    if time.monotonic() - start > 680 or pressure_samples >= 2:
                        reason = "device_memory_guard" if pressure_samples >= 2 else "wall_deadline"
                        worker.kill()
                        worker.wait()
                        break
                    with (args.output / "gpu_samples.csv").open("a", encoding="utf-8") as output:
                        sample = subprocess.run(
                            ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu",
                             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=8
                        )
                        output.write(f"{time.monotonic()-start:.2f},{sample.stdout.strip()}\n")
                        usage = sample.stdout.partition(",")[0].strip()
                        pressure_samples = pressure_samples + 1 if usage.isdigit() and int(usage) >= 7300 else 0
                    time.sleep(5)
        (args.output / "completion.json").write_text(json.dumps({
            "elapsed_wall_seconds": time.monotonic() - start,
            "worker_exit": worker.returncode, "decoded": (args.output / "08_raw_qwen_output.png").exists(),
            "stop_reason": reason,
        }, indent=2))
        if worker.returncode:
            raise SystemExit(1)
        return

    from pipelines.uniform_swap.config import UniformSwapConfig
    from pipelines.uniform_swap.generation_protection import semantic_regions, event
    from pipelines.uniform_swap.ontology_registry import BISENET_CLOTH, SCHP_CLOTHING_CLASSES
    from pipelines.uniform_swap.uniform_generator import uniform_generator

    job = "qwen_uniform_65f1b367"
    saved = Path("outputs/debug_phases")
    cached = Path("outputs/production_acceptance/v13_3_15/3ae415e")
    old = cached / "foreground"

    def read(label):
        return Image.open(saved / f"{job}_{label}.png").convert("RGB")

    def mask(label, folder=old):
        return np.asarray(Image.open(folder / f"{label}.png")) > 0

    def save_mask(label, values):
        Image.fromarray(values.astype(np.uint8) * 255).save(args.output / f"{label}.png")

    start = time.perf_counter()
    with np.load(cached / "source_parsing.npz") as data:
        schp, bisenet = data["schp"], data["bisenet"]
    cloth_a = np.isin(schp, tuple(SCHP_CLOTHING_CLASSES))
    cloth_b = np.isin(bisenet, tuple(BISENET_CLOTH))
    cloth = cloth_a & cloth_b
    face = mask("source_face")
    hair = mask("source_hair") & ((bisenet == 17) | (schp == 2))
    neck = mask("source_neck_semantic")
    ears = np.isin(bisenet, (7, 8)) & mask("source_matte")
    uncertain = mask("source_accessory_candidates", cached)
    editable = np.asarray(read("12_edit_mask_actual"))[..., 0] > 127
    hard, transition, edit, weights = semantic_regions(face, hair, ears, neck, cloth, uncertain,
                                                        editable, args.weighted)
    if args.conservative:
        from pipelines.uniform_swap.hybrid_protection import conservative_regions, expand
        opaque = np.asarray(Image.open(old / "source_matte.png")) >= 230
        valid = ~mask("invalid_registration")
        cloth = cloth_a | cloth_b
        hard, transition, edit, weights = conservative_regions(
            face & opaque, hair & opaque, ears & opaque, neck, cloth, uncertain, editable, valid
        )
        protected = expand(weights) > 0
        save_mask("08a_native_protected_footprint", protected)
        if np.any(protected & (cloth | neck | editable)):
            raise RuntimeError("Conservative mask unexpectedly overlaps editable anatomy")
    source = read("02_normalized_source")
    uniform = read("11_qwen_image_2_actual")
    conditioning = read("10_qwen_image_1_actual")
    for label, img in (("01_original_source", source), ("02_target_uniform", uniform),
                       ("03_qwen_conditioning_input", conditioning)):
        img.save(args.output / f"{label}.png")
    save_mask("04_hard_protection_mask", hard)
    save_mask("05_adaptive_transition_mask", transition)
    save_mask("06_editable_region", edit)
    Image.fromarray(np.rint(weights * 255).astype(np.uint8)).resize(
        source.size, Image.Resampling.NEAREST).save(args.output / "07_latent_protection_mask.png")
    event(args.output / "performance.jsonl", "semantic_mask_setup", start)
    prompts = json.loads((saved / f"{job}_05_prompt_and_tokens.json").read_text())
    baseline = json.loads((saved / f"{job}_20_effective_generation_config.json").read_text())
    config = UniformSwapConfig(
        generation_resolution=tuple(baseline["generation_resolution"]),
        output_resolution=tuple(baseline["output_resolution"]), background_color=tuple(baseline["background_color"]),
        steps=baseline["steps"], seed=baseline["seed"], true_cfg_scale=baseline["true_cfg_scale"],
        positive_prompt=prompts["positive_prompt"], negative_prompt=prompts["negative_prompt"],
    )
    (args.output / "metrics.json").write_text(json.dumps({
        "strategy": "D" if args.conservative else ("C" if args.weighted else "B"), "revision":
        subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "seed": config.seed, "steps": config.steps, "resolution": source.size,
        "hard_pixels": int(hard.sum()), "transition_pixels": int(transition.sum()),
        "editable_pixels": int(edit.sum()), "grid_tokens": int(weights.size),
        "fully_protected_tokens": int((weights == 1).sum()), "weighted_tokens": int(((weights > 0) & (weights < 1)).sum()),
        "garment_conflicting_protected_pixels": int((hard & cloth).sum()),
    }, indent=2))

    if args.preflight:
        return

    from pipelines.qwen_edit_pipeline import qwen_service
    import torch

    def experimental_call(**options):
        options.update(latent_keep_mask_tensor=torch.from_numpy(weights).reshape(1, -1, 1),
                       latent_identity_mode="semantic", timeout_seconds=640,
                       experimental_stream_blocks=5, generation_profile=args.output / "performance.jsonl")
        return qwen_service.qwen_edit_enhancer(**options)

    result = uniform_generator.generate(
        qwen_pipeline_instance=SimpleNamespace(qwen_edit_enhancer=experimental_call),
        conditioning_image=conditioning, uniform_reference_image=uniform, config=config,
        job_id=("v13_3_18_conservative" if args.conservative else
                ("v13_3_17_weighted" if args.weighted else "v13_3_17_hard")), debug_dir=args.output,
    )
    result["raw_vae_decoder_native_img"].save(args.output / "08_raw_qwen_output.png")


if __name__ == "__main__":
    main()
