"""V13.3.13 §4 — evaluate the pattern-aware seam detector on 12 fixtures.

Compares, on identical inputs:
  legacy_45   gradient-only at the old threshold
  legacy_95   gradient-only at the current production threshold
  pattern_38  pattern-aware detection at a threshold BELOW the legacy 45,
              since pattern membership rather than magnitude now rejects a
              garment's own stripes

Reports precision, recall, FP and FN per configuration, and exports detected
seam coordinates plus RGB crops (§4).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipelines.uniform_swap.texture_evidence import detect_discontinuity  # noqa: E402
from tests.fixtures_seam_v2 import all_fixtures  # noqa: E402

OUT = ROOT / "outputs" / "production_acceptance" / "pa04_v13_3_13" / "seam_v2"
OUT.mkdir(parents=True, exist_ok=True)


def legacy_detect(rgb: np.ndarray, threshold: float) -> Dict[str, object]:
    """Gradient-only detection, replicating the production gate's statistic."""
    import cv2

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    step = np.abs(gray[2:, :].astype(float) - gray[:-2, :].astype(float))
    min_span = int(0.30 * rgb.shape[1])
    rows: List[int] = []
    for ry in range(step.shape[0]):
        row_s = step[ry] > 35.0
        if not np.any(row_s):
            continue
        runs = np.diff(
            np.where(np.concatenate(([row_s[0]], row_s[:-1] != row_s[1:], [True])))[0]
        )[::2]
        if len(runs) and max(runs) >= min_span and float(np.mean(step[ry, row_s])) > threshold:
            rows.append(ry)
    return {"detected": bool(rows), "rows": rows}


def main() -> None:
    fixtures = all_fixtures()
    configs = {
        "legacy_45": lambda r: legacy_detect(r, 45.0),
        "legacy_95": lambda r: legacy_detect(r, 95.0),
        "pattern_38": lambda r: (lambda d: {
            "detected": d.detected, "rows": d.rows,
            "reason": d.reason, "diagnostics": d.diagnostics,
        })(detect_discontinuity(r, gradient_threshold=38.0)),
    }

    report: Dict[str, object] = {"fixtures": {}, "configs": {}}

    for fx in fixtures:
        Image.fromarray(fx.rgb).save(OUT / f"fixture_{fx.name}.png")
        report["fixtures"][fx.name] = {
            "kind": fx.kind, "description": fx.description, "truth_rows": fx.truth_rows,
        }

    for cname, fn in configs.items():
        rows_out: Dict[str, object] = {}
        tp = fp = tn = fn_ = 0
        for fx in fixtures:
            res = fn(fx.rgb)
            det = bool(res["detected"])
            correct = det if fx.kind == "positive" else not det
            if fx.kind == "positive":
                if det:
                    tp += 1
                else:
                    fn_ += 1
            else:
                if det:
                    fp += 1
                else:
                    tn += 1

            # Localisation accuracy: nearest detected row to each truth row.
            loc = None
            if fx.kind == "positive" and det and fx.truth_rows:
                d = [min(abs(r - t) for r in res["rows"]) for t in fx.truth_rows]
                loc = [int(x) for x in d]

            rows_out[fx.name] = {
                "kind": fx.kind, "detected": det, "correct": correct,
                "n_rows": len(res["rows"]),
                "detected_rows": res["rows"][:12],
                "truth_rows": fx.truth_rows,
                "localisation_error_px": loc,
                "reason": res.get("reason"),
            }

            # Export an RGB crop around each detection (§4).
            if det and res["rows"] and cname == "pattern_38":
                r0 = int(res["rows"][0])
                y1, y2 = max(0, r0 - 24), min(fx.rgb.shape[0], r0 + 26)
                Image.fromarray(fx.rgb[y1:y2]).save(
                    OUT / f"detection_{fx.name}_row{r0}.png"
                )

        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn_)
        report["configs"][cname] = {
            "per_fixture": rows_out,
            "summary": {
                "true_positives": tp, "false_positives": fp,
                "true_negatives": tn, "false_negatives": fn_,
                "precision": round(prec, 4), "recall": round(rec, 4),
                "f1": round(2 * prec * rec / max(1e-9, prec + rec), 4),
                "correct": tp + tn, "total": len(fixtures),
                "false_positive_names": [k for k, v in rows_out.items()
                                         if v["kind"] == "negative" and v["detected"]],
                "false_negative_names": [k for k, v in rows_out.items()
                                         if v["kind"] == "positive" and not v["detected"]],
            },
        }

    (OUT / "seam_v2_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== V13.3.13 §4 SEAM DETECTOR — 12 FIXTURES ===\n")
    print(f"{'config':<13}{'correct':>9}{'prec':>8}{'recall':>8}{'F1':>8}   FP / FN")
    for c, blk in report["configs"].items():
        s = blk["summary"]
        print(f"{c:<13}{str(s['correct']) + '/' + str(s['total']):>9}"
              f"{s['precision']:>8.3f}{s['recall']:>8.3f}{s['f1']:>8.3f}   "
              f"FP={s['false_positive_names']} FN={s['false_negative_names']}")

    print("\nper-fixture (pattern_38):")
    for k, v in report["configs"]["pattern_38"]["per_fixture"].items():
        mark = "ok " if v["correct"] else "BAD"
        print(f"  {mark} {v['kind']:<9}{k:<34} det={str(v['detected']):<5} "
              f"rows={v['n_rows']:<4} loc_err={v['localisation_error_px']}")
    print(f"\nWrote {OUT / 'seam_v2_results.json'}")


if __name__ == "__main__":
    main()
