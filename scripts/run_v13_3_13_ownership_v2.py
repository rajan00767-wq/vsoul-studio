"""V13.3.13 §3 — ownership evaluation across all 22 accessory fixtures.

Configurations:
  D  refined ownership (V13.3.13 as committed), no texture evidence
  E  D + pattern continuity and lattice membership

The decisive question is not whether E fixes the checked-shirt leak, but whether
it does so WITHOUT rejecting patterned accessories. Hence the paired fixtures:
checked/striped/floral garments against checked/striped/patterned accessories.

Also re-measures the 0.8178 worst-case dark-bow recall under perturbation (§3).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipelines.uniform_swap.accessory_discovery import build_evidence, run  # noqa: E402
from pipelines.uniform_swap.mask_perturbation import apply_suite  # noqa: E402
from tests.fixtures_accessory import all_fixtures  # noqa: E402
from tests.fixtures_accessory_v2 import all_fixtures_v2  # noqa: E402

OUT = ROOT / "outputs" / "production_acceptance" / "pa04_v13_3_13" / "ownership_v2"
OUT.mkdir(parents=True, exist_ok=True)

CONFIGS = {
    "D_no_texture": dict(enable_confidence_fusion=True, enable_independent_discovery=True,
                         enable_refined_ownership=True, enable_texture_evidence=False),
    "E_texture_evidence": dict(enable_confidence_fusion=True, enable_independent_discovery=True,
                               enable_refined_ownership=True, enable_texture_evidence=True),
}


def evidence_for(fx, hair_override=None):
    hair = hair_override if hair_override is not None else fx.hair_mask
    return build_evidence(
        rgb=fx.rgb, hair_mask=hair, garment_mask=fx.garment_mask,
        face_mask=fx.face_mask, neck_mask=None,
        face_center=fx.face_center, face_height=fx.face_height,
        face_width=fx.face_height * 0.8,
        chin_y=fx.face_center[1] + fx.face_height * 0.5,
        hair_prob=None, garment_prob=None, foreground_alpha=fx.foreground_alpha,
    )


def score(fx, res) -> Dict[str, Any]:
    pred, truth = res["accessory_mask"], fx.accessory_truth
    tp = float((pred & truth).sum())
    truth_px = float(truth.sum())
    leak = float((pred & fx.forbidden).sum())
    return {
        "kind": fx.kind,
        "recall": round(tp / truth_px, 4) if truth_px else None,
        "iou": round(tp / max(1.0, float((pred | truth).sum())), 4) if truth_px else None,
        "leak_px": int(leak),
        "predicted_px": int(pred.sum()),
    }


def main() -> None:
    fixtures = all_fixtures() + all_fixtures_v2()
    report: Dict[str, Any] = {"n_fixtures": len(fixtures), "configs": {}}

    for cname, flags in CONFIGS.items():
        per: Dict[str, Any] = {}
        for fx in fixtures:
            res = run(evidence_for(fx), **flags)
            per[fx.name] = score(fx, res)
            if cname == "E_texture_evidence":
                Image.fromarray(
                    (res["accessory_mask"].astype(np.uint8) * 255)
                ).save(OUT / f"accepted_{fx.name}.png")
                Image.fromarray(
                    (res["rejected_mask"].astype(np.uint8) * 255)
                ).save(OUT / f"rejected_{fx.name}.png")
                Image.fromarray(
                    (res["candidates"].astype(np.uint8) * 255)
                ).save(OUT / f"candidates_{fx.name}.png")

        pos = [v for v in per.values() if v["kind"] == "positive"]
        neg = [v for v in per.values() if v["kind"] == "negative"]
        report["configs"][cname] = {
            "per_fixture": per,
            "summary": {
                "positive_mean_recall": round(float(np.mean([v["recall"] for v in pos])), 4),
                "positive_mean_iou": round(float(np.mean([v["iou"] for v in pos])), 4),
                "positives_found": int(sum(1 for v in pos if v["recall"] > 0.5)),
                "positives_total": len(pos),
                "negatives_clean": int(sum(1 for v in neg if v["leak_px"] < 200)),
                "negatives_total": len(neg),
                "total_leak_px": int(sum(v["leak_px"] for v in per.values())),
                "worst_positive": min(pos, key=lambda v: v["recall"])["recall"],
            },
        }

    # §3: the 0.8178 worst-case dark-bow recall, investigated separately.
    dark = next(f for f in all_fixtures() if f.name == "pos_dark_bow")
    pert: Dict[str, Any] = {}
    for cname, flags in CONFIGS.items():
        rows = {}
        for pname, pmask in apply_suite(dark.hair_mask).items():
            r = run(evidence_for(dark, hair_override=pmask), **flags)
            rows[pname] = score(dark, r)["recall"]
        vals = [v for v in rows.values() if v is not None]
        pert[cname] = {
            "per_perturbation": rows,
            "min": round(float(np.min(vals)), 4),
            "mean": round(float(np.mean(vals)), 4),
            "worst_perturbations": sorted(rows, key=lambda k: rows[k])[:3],
        }
    report["dark_bow_perturbation"] = pert

    (OUT / "ownership_v2_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\n=== V13.3.13 §3 OWNERSHIP — {len(fixtures)} FIXTURES ===\n")
    print(f"{'config':<22}{'recall':>8}{'IoU':>8}{'pos_ok':>9}{'neg_clean':>11}{'leak_px':>9}{'worst_pos':>11}")
    for c, blk in report["configs"].items():
        s = blk["summary"]
        print(f"{c:<22}{s['positive_mean_recall']:>8.4f}{s['positive_mean_iou']:>8.4f}"
              f"{str(s['positives_found']) + '/' + str(s['positives_total']):>9}"
              f"{str(s['negatives_clean']) + '/' + str(s['negatives_total']):>11}"
              f"{s['total_leak_px']:>9}{s['worst_positive']:>11.4f}")

    print("\nper-fixture leak comparison (D -> E):")
    d, e = report["configs"]["D_no_texture"]["per_fixture"], report["configs"]["E_texture_evidence"]["per_fixture"]
    for k in d:
        if d[k]["kind"] != "negative":
            continue
        flag = "  <-- fixed" if d[k]["leak_px"] >= 200 > e[k]["leak_px"] else ""
        print(f"  {k:<40}{d[k]['leak_px']:>7} -> {e[k]['leak_px']:<7}{flag}")

    print("\npositive recall comparison (D -> E), patterned accessories must survive:")
    for k in d:
        if d[k]["kind"] != "positive":
            continue
        warn = "  <-- REGRESSED" if (e[k]["recall"] or 0) < (d[k]["recall"] or 0) - 0.05 else ""
        print(f"  {k:<40}{d[k]['recall']} -> {e[k]['recall']}{warn}")

    print("\ndark-bow perturbation recall:")
    for c, v in pert.items():
        print(f"  {c:<22} min={v['min']:.4f} mean={v['mean']:.4f} worst={v['worst_perturbations']}")
    print(f"\nWrote {OUT / 'ownership_v2_results.json'}")


if __name__ == "__main__":
    main()
