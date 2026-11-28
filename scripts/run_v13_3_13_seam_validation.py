"""V13.3.13 §7 — measure where the seam threshold actually separates.

Tests the asserted claim that true crop seams exceed ~120 while internal fabric
gradients are 45-90, and reports which thresholds (45 old, 95 new) classify all
fixtures correctly. Also measures the two PA_04 scratch images that motivated
the change, so the production claim is checked against real pixels too.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tests.fixtures_seam import all_fixtures, measure_seam_statistic  # noqa: E402

OUT = ROOT / "outputs" / "production_acceptance" / "pa04_v13_3_13"
OUT.mkdir(parents=True, exist_ok=True)

CANDIDATE_THRESHOLDS = [45.0, 60.0, 75.0, 95.0, 110.0, 120.0]


def main() -> None:
    rows = []
    for fx in all_fixtures():
        stat, n = measure_seam_statistic(fx.rgb)
        rows.append({
            "name": fx.name, "kind": fx.kind, "description": fx.description,
            "max_row_mean_gradient": round(stat, 2), "qualifying_rows": n,
        })
        Image.fromarray(fx.rgb).save(OUT / f"seam_fixture_{fx.name}.png")

    # Real images that motivated the 45 -> 95 change.
    real = {}
    for p in (ROOT / "scratch_seam_y907.png", ROOT / "scratch_seam_y991.png"):
        if p.exists():
            arr = np.array(Image.open(p).convert("RGB"))
            stat, n = measure_seam_statistic(arr)
            real[p.name] = {"max_row_mean_gradient": round(stat, 2), "qualifying_rows": n}

    negatives = [r for r in rows if r["kind"] == "negative"]
    positives = [r for r in rows if r["kind"] == "positive"]
    worst_neg = max((r["max_row_mean_gradient"] for r in negatives), default=0.0)
    weakest_pos = min((r["max_row_mean_gradient"] for r in positives), default=0.0)

    sweep = {}
    for t in CANDIDATE_THRESHOLDS:
        fp = [r["name"] for r in negatives if r["max_row_mean_gradient"] > t]
        fn = [r["name"] for r in positives if r["max_row_mean_gradient"] <= t]
        sweep[str(t)] = {
            "false_positives": fp, "false_negatives": fn,
            "correct": len(rows) - len(fp) - len(fn), "total": len(rows),
        }

    report = {
        "fixtures": rows,
        "real_scratch_images": real,
        "worst_negative_gradient": round(worst_neg, 2),
        "weakest_positive_gradient": round(weakest_pos, 2),
        "separable": bool(weakest_pos > worst_neg),
        "valid_threshold_range": (
            [round(worst_neg, 2), round(weakest_pos, 2)] if weakest_pos > worst_neg else None
        ),
        "threshold_sweep": sweep,
        "claim_under_test": "true seams > 120, internal fabric gradients 45-90",
    }
    (OUT / "seam_validation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== V13.3.13 §7 SEAM DETECTOR VALIDATION ===\n")
    print(f"{'fixture':<34}{'kind':<10}{'max_grad':>10}{'rows':>7}")
    for r in rows:
        print(f"{r['name']:<34}{r['kind']:<10}{r['max_row_mean_gradient']:>10.2f}{r['qualifying_rows']:>7}")

    if real:
        print("\nreal PA_04 scratch images that motivated the 45 -> 95 change:")
        for k, v in real.items():
            print(f"  {k:<30}{v['max_row_mean_gradient']:>10.2f}{v['qualifying_rows']:>7} rows")

    print(f"\nworst negative : {worst_neg:.2f}")
    print(f"weakest positive: {weakest_pos:.2f}")
    print(f"separable      : {report['separable']}  valid range: {report['valid_threshold_range']}")

    print(f"\n{'threshold':>10}{'correct':>10}  false positives / false negatives")
    for t, v in sweep.items():
        print(f"{t:>10}{v['correct']}/{v['total']:<7}  "
              f"FP={v['false_positives']} FN={v['false_negatives']}")
    print(f"\nWrote {OUT / 'seam_validation.json'}")


if __name__ == "__main__":
    main()
