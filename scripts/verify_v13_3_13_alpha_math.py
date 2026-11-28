"""V13.3.13 §3 — mathematical verification of _apply_complementary_coverage.

Demonstrates numerically that the corrected implementation drives EFFECTIVE
Porter-Duff opacity to 1, not merely the alpha sum, and that the directive's
worked counterexample is now handled.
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


def bg_weight(ga: float, sa: float, ja: float) -> float:
    return (1 - ga) * (1 - sa) * (1 - ja)


def run_case(ga: float, sa: float, ja: float) -> Dict[str, Any]:
    """Apply the real function to a seam pixel with these alphas."""
    # Build a patch where the centre has the test alphas and the surround is
    # solid, so the context test recognises it as an interior seam.
    n = 21
    G = np.full((n, n), 255, np.uint8)
    S = np.zeros((n, n), np.uint8)
    J = np.zeros((n, n), np.uint8)
    c = n // 2
    for arr, v in ((G, ga), (S, sa), (J, ja)):
        arr[c - 1:c + 2, c - 1:c + 2] = int(round(v * 255))

    g2, s2, j2, seam = _apply_complementary_coverage(G, S, J, enabled=True)
    ga2 = float(g2[c, c]) / 255
    sa2 = float(s2[c, c]) / 255
    ja2 = float(j2[c, c]) / 255

    before_bg = bg_weight(ga, sa, ja)
    after_bg = bg_weight(ga2, sa2, ja2)
    return {
        "input": {"garment": ga, "skin": sa, "joint": ja},
        "alpha_sum_before": round(ga + sa + ja, 4),
        "background_weight_before": round(before_bg, 4),
        "effective_opacity_before": round(1 - before_bg, 4),
        "output": {"garment": round(ga2, 4), "skin": round(sa2, 4), "joint": round(ja2, 4)},
        "alpha_sum_after": round(ga2 + sa2 + ja2, 4),
        "background_weight_after": round(after_bg, 4),
        "effective_opacity_after": round(1 - after_bg, 4),
        "seam_detected": bool(seam > 0),
        "ratio_preserved": (
            round(ga2 / max(1e-9, sa2), 3) if sa2 > 0 else None,
            round(ga / max(1e-9, sa), 3) if sa > 0 else None,
        ),
    }


def main() -> None:
    cases: List[Dict[str, Any]] = []

    # The directive's worked counterexample: sum == 1.0 yet opacity == 0.7075.
    cases.append({"name": "directive_counterexample", **run_case(0.40, 0.35, 0.25)})
    # A thin crack: all three layers weak.
    cases.append({"name": "thin_crack", **run_case(0.07, 0.12, 0.25)})
    # Two layers only.
    cases.append({"name": "two_layer_seam", **run_case(0.45, 0.45, 0.0)})
    # Single weak layer.
    cases.append({"name": "single_weak_layer", **run_case(0.30, 0.0, 0.0)})
    # Already effectively opaque: must be left alone.
    cases.append({"name": "already_opaque", **run_case(0.99, 0.0, 0.0)})

    report = {
        "formula": "bg_weight = (1-ga)(1-sa)(1-ja);  opacity = 1 - bg_weight",
        "old_implementation": "scaled alphas so ga+sa+ja == 1 (WRONG)",
        "new_implementation": (
            "bisection for scale k such that prod(1 - k*a_i) <= 0.005, i.e. "
            "effective opacity >= 0.995"
        ),
        "cases": cases,
    }
    (OUT / "alpha_math_verification.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== §3 ALPHA MATHEMATICAL VERIFICATION ===")
    print(f"formula: {report['formula']}\n")
    hdr = (f"{'case':<26}{'sum_b4':>8}{'opac_before':>13}"
           f"{'sum_after':>11}{'opac_after':>12}{'seam':>6}")
    print(hdr)
    for c in cases:
        print(f"{c['name']:<26}{c['alpha_sum_before']:>7.3f}"
              f"{c['effective_opacity_before']:>13.4f}"
              f"{c['alpha_sum_after']:>11.3f}{c['effective_opacity_after']:>12.4f}"
              f"{str(c['seam_detected']):>6}")

    d = cases[0]
    print(f"\ndirective counterexample ga=0.40 sa=0.35 ja=0.25:")
    print(f"   alpha sum was already {d['alpha_sum_before']} -> old code was a NO-OP")
    print(f"   true background weight {d['background_weight_before']} "
          f"(= {100*d['background_weight_before']:.2f}% background visible)")
    print(f"   after correction: background weight {d['background_weight_after']}, "
          f"opacity {d['effective_opacity_after']}")
    print(f"\nWrote {OUT / 'alpha_math_verification.json'}")


if __name__ == "__main__":
    main()
