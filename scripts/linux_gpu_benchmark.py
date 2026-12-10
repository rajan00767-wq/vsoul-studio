"""Executable Linux GPU benchmark harness for VSoul Studio V13.3 (Modes A/B/C/D)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> int:
    parser = argparse.ArgumentParser(description="VSoul Studio Linux GPU Benchmark")
    parser.add_argument("--mode", choices=["A_encoder", "B_immutable_stream", "C_resident", "D_resident_bg_v3"], required=True)
    parser.add_argument("--source", default="test_dataset/extra_images/blue_bg_boy.png")
    parser.add_argument("--ref", default="outputs/uniform_references/REF002_navy_collar_badge_free.png")
    args = parser.parse_args()

    os.environ["VSOUL_DIRECT_EXPORT"] = "1"
    os.environ["VSOUL_QWEN_IMMUTABLE_CPU_STREAMING"] = "1" if args.mode == "B_immutable_stream" else "0"
    os.environ["VSOUL_BG_LATENT_LOCK"] = "1" if args.mode == "D_resident_bg_v3" else "0"

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()

def run_a_encoder_benchmark(pipe, runs: int = 5) -> list[dict]:
    """Run `runs` consecutive uncached encoding operations and record per-run metrics."""
    results = []
    for idx in range(runs):
        run_t0 = time.perf_counter()
        res = pipe.encode_conditioning_once(cache_bypass=True, run_index=idx)
        elapsed = round(time.perf_counter() - run_t0, 3)
        vram_peak = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2) if torch.cuda.is_available() else 0.0
        results.append({
            "run": idx + 1,
            "backend": res.get("backend", "unknown"),
            "native_success": bool(res.get("native_success", False)),
            "fallback_activated": bool(res.get("fallback_activated", False)),
            "cold_or_warm": "cold" if idx == 0 else "warm",
            "cache_status": "bypass",
            "elapsed_s": elapsed,
            "vram_peak_mib": vram_peak,
            "tensor_shape": list(res.get("tensor_shape", [])),
        })
    return results


    if args.mode == "A_encoder":
        from pipelines.qwen_edit_pipeline import QwenEditPipeline
        pipe = QwenEditPipeline()
        runs = run_a_encoder_benchmark(pipe, runs=5)
        print(json.dumps({"mode": args.mode, "runs": runs, "elapsed_s": round(time.perf_counter() - t0, 3)}, indent=2))
        return 0

    from pipelines.qwen_edit_pipeline import QwenEditPipeline
    out = QwenEditPipeline().qwen_vl_image_edit_uniform_swap(
        person_input=Path(args.source),
        uniform_template_path=Path(args.ref),
        job_id=f"linux_bench_{args.mode}",
        steps=4,
        target_badge_policy="REMOVE",
    )
    elapsed = round(time.perf_counter() - t0, 2)
    vram_peak = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2) if torch.cuda.is_available() else 0.0
    print(json.dumps({"mode": args.mode, "elapsed_s": elapsed, "vram_peak_mib": vram_peak, "output": str(out)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
