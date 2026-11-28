"""V13.3.13 §11 — consumer-side overhead of the new quality-stabilization code.

Measures CPU cost of the modules added in V13.3.13, separately from GPU model
inference, on real PA_04-sized data (800x1024). None of these modules load a
model or add a diffusion pass, so this is pure consumer-side cost against the
~367 s full production runtime and the 11.65 s segmentation stage.
"""
from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path
from typing import Callable, Dict

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipelines.uniform_swap.accessory_discovery import build_evidence, run as run_discovery  # noqa: E402
from pipelines.uniform_swap.collar_validator import validate_visible_collar  # noqa: E402
from pipelines.uniform_swap.mask_perturbation import apply_suite  # noqa: E402

OUT = ROOT / "outputs" / "production_acceptance" / "pa04_v13_3_13"
OUT.mkdir(parents=True, exist_ok=True)

SRC = ROOT / "outputs" / "production_acceptance" / "PA_04_NoBows_Vest_debug" / "02_normalized_source.png"
MASK_DIR = ROOT / "outputs" / "production_acceptance" / "pa04_v13_3_12" / "baseline_masks"
REPEATS = 5
FULL_RUNTIME_S = 367.36
SEGMENTATION_S = 11.65


def timed(fn: Callable[[], object], repeats: int = REPEATS) -> Dict[str, float]:
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return {
        "mean_ms": round(1000 * statistics.mean(ts), 2),
        "min_ms": round(1000 * min(ts), 2),
        "max_ms": round(1000 * max(ts), 2),
        "repeats": repeats,
    }


def load_mask(name: str, shape) -> np.ndarray:
    p = MASK_DIR / name
    if not p.exists():
        return np.zeros(shape, dtype=bool)
    return np.array(Image.open(p).convert("L")) > 127


def main() -> None:
    rgb = np.array(Image.open(SRC).convert("RGB"))
    h, w = rgb.shape[:2]

    hair = load_mask("01_raw_bisenet_hair.png", (h, w))
    garment = load_mask("03_orig_upper_clothing.png", (h, w))
    if not hair.any():
        raise SystemExit(f"no real masks under {MASK_DIR}; run the V13.3.12 suite first")

    # Face/neck stand-ins derived from geometry, since this measures COST not accuracy.
    face = np.zeros((h, w), dtype=bool)
    face[int(h * 0.16):int(h * 0.42), int(w * 0.34):int(w * 0.66)] = True
    fg = (hair | garment | face).astype(np.uint8) * 255

    results: Dict[str, Dict] = {
        "context": {
            "resolution": [int(w), int(h)],
            "full_production_runtime_s": FULL_RUNTIME_S,
            "segmentation_stage_s": SEGMENTATION_S,
            "models_loaded_by_these_modules": 0,
            "additional_diffusion_passes": 0,
        }
    }

    def _evidence():
        return build_evidence(
            rgb=rgb, hair_mask=hair, garment_mask=garment, face_mask=face, neck_mask=None,
            face_center=(w * 0.5, h * 0.28), face_height=h * 0.26, face_width=w * 0.30,
            chin_y=h * 0.42, foreground_alpha=fg,
        )

    results["stage_1_build_evidence"] = timed(_evidence)

    ev = _evidence()
    results["stages_2_to_5_full_discovery"] = timed(lambda: run_discovery(ev))

    collar = np.zeros((h, w), dtype=bool)
    collar[int(h * 0.43):int(h * 0.50), int(w * 0.33):int(w * 0.67)] = True
    results["collar_validation"] = timed(lambda: validate_visible_collar(
        rendered_collar=collar, registered_collar=collar,
        authentic_foreground=hair, face_height=h * 0.26,
    ))

    results["perturbation_suite_15x"] = timed(lambda: apply_suite(hair), repeats=2)

    disc = results["stages_2_to_5_full_discovery"]["mean_ms"]
    ev_ms = results["stage_1_build_evidence"]["mean_ms"]
    collar_ms = results["collar_validation"]["mean_ms"]
    per_image_ms = ev_ms + disc + collar_ms

    results["summary"] = {
        "per_image_consumer_overhead_ms": round(per_image_ms, 2),
        "per_image_consumer_overhead_s": round(per_image_ms / 1000.0, 3),
        "pct_of_full_runtime": round(100.0 * (per_image_ms / 1000.0) / FULL_RUNTIME_S, 4),
        "pct_of_segmentation_stage": round(100.0 * (per_image_ms / 1000.0) / SEGMENTATION_S, 3),
        "note": (
            "CPU only. These modules consume already-computed semantic evidence; "
            "they load no models and add no diffusion passes. The perturbation "
            "suite is a test harness and does not run in production."
        ),
    }

    (OUT / "runtime_overhead.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\n=== V13.3.13 §11 CONSUMER-SIDE OVERHEAD (CPU, 800x1024) ===\n")
    print(f"{'component':<34}{'mean ms':>10}{'min':>9}{'max':>9}")
    for k, v in results.items():
        if k in ("context", "summary"):
            continue
        print(f"{k:<34}{v['mean_ms']:>10.2f}{v['min_ms']:>9.2f}{v['max_ms']:>9.2f}")
    s = results["summary"]
    print(f"\nper-image consumer overhead : {s['per_image_consumer_overhead_s']} s")
    print(f"  as % of 367.36 s full run : {s['pct_of_full_runtime']}%")
    print(f"  as % of 11.65 s segment.  : {s['pct_of_segmentation_stage']}%")
    print(f"\nmodels loaded: 0   extra diffusion passes: 0")
    print(f"Wrote {OUT / 'runtime_overhead.json'}")


if __name__ == "__main__":
    main()
