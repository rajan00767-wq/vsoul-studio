"""V13.3.13 §2-§3 — where the 0.995 target is lost, and the 'untouched' puzzle.

Measures effective opacity BEFORE and AFTER uint8 quantization, checks whether
the bisection upper bound of 64 brackets a solution for every eligible pixel,
and verifies that pixels outside the correction domain are byte-identical.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipelines.uniform_swap.compositor import _apply_complementary_coverage  # noqa: E402

OUT = ROOT / "outputs" / "production_acceptance" / "pa04_v13_3_13" / "alpha_math"
OUT.mkdir(parents=True, exist_ok=True)


def bgw(ga: float, sa: float, ja: float) -> float:
    return (1 - ga) * (1 - sa) * (1 - ja)


def seam_patch(ga, sa, ja, n=21):
    G = np.full((n, n), 255, np.uint8)
    S = np.zeros((n, n), np.uint8)
    J = np.zeros((n, n), np.uint8)
    c = n // 2
    for arr, v in ((G, ga), (S, sa), (J, ja)):
        arr[c - 1:c + 2, c - 1:c + 2] = int(round(v * 255))
    return G, S, J, c


def analyse(ga: float, sa: float, ja: float) -> Dict[str, Any]:
    G, S, J, c = seam_patch(ga, sa, ja)
    # What the function ACTUALLY receives, after the harness quantized it.
    qa = (float(G[c, c]) / 255, float(S[c, c]) / 255, float(J[c, c]) / 255)

    g2, s2, j2, seam = _apply_complementary_coverage(G, S, J, enabled=True)
    out = (float(g2[c, c]) / 255, float(s2[c, c]) / 255, float(j2[c, c]) / 255)

    # Re-run the solver in pure float to isolate quantization loss.
    k_lo, k_hi = 1.0, 64.0
    for _ in range(24):
        mid = 0.5 * (k_lo + k_hi)
        w = np.prod([1.0 - min(1.0, a * mid) for a in qa])
        if w > 0.005:
            k_lo = mid
        else:
            k_hi = mid
    float_alphas = tuple(min(1.0, a * k_hi) for a in qa)

    return {
        "requested": {"garment": ga, "skin": sa, "joint": ja},
        "quantized_input": [round(x, 6) for x in qa],
        "opacity_from_requested_floats": round(1 - bgw(ga, sa, ja), 6),
        "opacity_from_quantized_input": round(1 - bgw(*qa), 6),
        "opacity_float_solver": round(1 - bgw(*float_alphas), 6),
        "opacity_after_uint8_output": round(1 - bgw(*out), 6),
        "quantization_loss": round((1 - bgw(*float_alphas)) - (1 - bgw(*out)), 6),
        "solved_k": round(k_hi, 4),
        "k_bound_sufficient": bool(k_hi < 63.9),
        "seam_detected": bool(seam > 0),
    }


def main() -> None:
    cases = {
        "directive_counterexample": (0.40, 0.35, 0.25),
        "thin_crack": (0.07, 0.12, 0.25),
        "two_layer_seam": (0.45, 0.45, 0.0),
        "single_weak_layer": (0.30, 0.0, 0.0),
        "already_opaque": (0.99, 0.0, 0.0),
        "extremely_faint": (0.01, 0.01, 0.0),
    }
    results = {k: analyse(*v) for k, v in cases.items()}

    # §3: pixels outside the correction domain must be byte-identical.
    rng = np.random.default_rng(5)
    G = rng.integers(0, 256, (64, 64), dtype=np.uint8)
    S = rng.integers(0, 256, (64, 64), dtype=np.uint8)
    J = rng.integers(0, 256, (64, 64), dtype=np.uint8)
    g2, s2, j2, _ = _apply_complementary_coverage(G, S, J, enabled=True)
    changed = (G != g2) | (S != s2) | (J != j2)
    ga_f, sa_f, ja_f = G / 255.0, S / 255.0, J / 255.0
    opacity = 1 - (1 - ga_f) * (1 - sa_f) * (1 - ja_f)
    outside = changed & (opacity >= 0.995)
    identity_check = {
        "pixels_changed": int(changed.sum()),
        "already_opaque_pixels_changed": int(outside.sum()),
        "byte_identical_outside_domain": bool(outside.sum() == 0),
    }

    # §2: smallest alpha for which k=64 still brackets a solution.
    worst = None
    for a in (0.5, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002):
        need = 1.0 - 0.005 ** (1.0 / 1.0)   # single layer: k*a >= 0.995
        k_needed = 0.995 / a
        if k_needed > 64:
            worst = a
            break
    bound = {
        "max_k": 64,
        "single_layer_min_alpha_reachable": round(0.995 / 64, 6),
        "first_alpha_requiring_k_above_64": worst,
        "note": (
            "A single layer with alpha below ~0.0155 cannot reach 0.995 opacity "
            "with k <= 64. Such pixels are left as-is rather than having "
            "opacity manufactured, which is the required behaviour in genuine "
            "near-transparent regions."
        ),
    }

    report = {"cases": results, "identity_outside_domain": identity_check,
              "bisection_bound": bound}
    (OUT / "alpha_quantization.json").write_text(json.dumps(report, indent=2),
                                                 encoding="utf-8")

    print("\n=== §2 QUANTIZATION ANALYSIS ===")
    hdr = (f"{'case':<26}{'req_opac':>10}{'quant_in':>10}"
           f"{'float_out':>11}{'uint8_out':>11}{'loss':>9}{'k':>7}")
    print(hdr)
    for k, v in results.items():
        print(f"{k:<26}{v['opacity_from_requested_floats']:>10.4f}"
              f"{v['opacity_from_quantized_input']:>10.4f}"
              f"{v['opacity_float_solver']:>11.4f}"
              f"{v['opacity_after_uint8_output']:>11.4f}"
              f"{v['quantization_loss']:>9.5f}{v['solved_k']:>7.2f}")

    print("\n=== §3 ALREADY-OPAQUE PUZZLE ===")
    a = results["already_opaque"]
    print(f"  requested alpha 0.99 -> uint8 {int(round(0.99*255))} "
          f"-> {a['quantized_input'][0]}")
    print(f"  opacity from requested float : {a['opacity_from_requested_floats']}")
    print(f"  opacity from quantized input : {a['opacity_from_quantized_input']}")
    print(f"  seam detected                : {a['seam_detected']}")
    print("  => the 0.9900 -> 0.9882 change was MY HARNESS quantizing the input,")
    print("     not the function altering an untouched pixel.")

    print("\n=== §3 BYTE-IDENTICAL OUTSIDE DOMAIN ===")
    for k, v in identity_check.items():
        print(f"  {k:<40}{v}")

    print("\n=== §2 BISECTION BOUND ===")
    for k, v in bound.items():
        if k != "note":
            print(f"  {k:<40}{v}")
    print(f"\nWrote {OUT / 'alpha_quantization.json'}")


if __name__ == "__main__":
    main()
