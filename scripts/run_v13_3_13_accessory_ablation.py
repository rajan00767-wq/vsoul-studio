"""V13.3.13 §6-§7 — configuration ablation on the synthetic fixture suite.

Configurations (§6):
  A  legacy-equivalent: hair-contact prerequisite + contact-only ownership
  B  confidence fusion only (evidence bands), legacy discovery prerequisite
  C  independent candidate discovery + confidence fusion
  D  C + refined component ownership (evidence scoring)

Measured per §9: candidate recall BEFORE ownership filtering, then final
precision / recall / IoU, plus garment leakage — the §7 veto metric.

No model inference: fixtures carry exact ground truth, so these numbers are
deterministic and reproducible on CPU.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipelines.uniform_swap.accessory_discovery import build_evidence, run  # noqa: E402
from pipelines.uniform_swap.mask_perturbation import apply_suite  # noqa: E402
from tests.fixtures_accessory import all_fixtures  # noqa: E402

OUT = ROOT / "outputs" / "production_acceptance" / "pa04_v13_3_13"
OUT.mkdir(parents=True, exist_ok=True)

CONFIGS = {
    "A_legacy_equivalent": dict(
        enable_confidence_fusion=False,
        enable_independent_discovery=False,
        enable_refined_ownership=False,
    ),
    "B_confidence_fusion": dict(
        enable_confidence_fusion=True,
        enable_independent_discovery=False,
        enable_refined_ownership=False,
    ),
    "C_independent_discovery": dict(
        enable_confidence_fusion=True,
        enable_independent_discovery=True,
        enable_refined_ownership=False,
    ),
    "D_refined_ownership": dict(
        enable_confidence_fusion=True,
        enable_independent_discovery=True,
        enable_refined_ownership=True,
    ),
}


def evidence_for(fx, hair_override: np.ndarray | None = None):
    hair = hair_override if hair_override is not None else fx.hair_mask
    return build_evidence(
        rgb=fx.rgb,
        hair_mask=hair,
        garment_mask=fx.garment_mask,
        face_mask=fx.face_mask,
        neck_mask=None,
        face_center=fx.face_center,
        face_height=fx.face_height,
        face_width=fx.face_height * 0.8,
        chin_y=fx.face_center[1] + fx.face_height * 0.5,
        # Fixtures have no model probabilities; morphological bands are used and
        # `probabilities_available` records that honestly.
        hair_prob=None,
        garment_prob=None,
        foreground_alpha=fx.foreground_alpha,
    )


def score(fx, res: Dict[str, Any]) -> Dict[str, float]:
    pred = res["accessory_mask"]
    truth = fx.accessory_truth
    cand = res["candidates"]

    tp = float((pred & truth).sum())
    fp_total = float((pred & ~truth).sum())
    leak = float((pred & fx.forbidden).sum())
    truth_px = float(truth.sum())
    garment_px = float(max(1, fx.garment_mask.sum()))

    out = {
        "candidate_recall": round(float((cand & truth).sum()) / truth_px, 4) if truth_px else None,
        "recall": round(tp / truth_px, 4) if truth_px else None,
        "precision": round(tp / max(1.0, tp + fp_total), 4) if (tp + fp_total) else None,
        "iou": round(tp / max(1.0, float((pred | truth).sum())), 4) if truth_px else None,
        "garment_leakage_px": int(leak),
        "garment_leakage_frac": round(leak / garment_px, 5),
        "predicted_px": int(pred.sum()),
        "accepted": res["counts"]["accepted"],
        "rejected": res["counts"]["rejected"],
        "uncertain": res["counts"]["uncertain"],
    }
    return out


def main() -> None:
    fixtures = all_fixtures()
    report: Dict[str, Any] = {"configs": {}, "perturbation": {}}

    for cfg_name, flags in CONFIGS.items():
        per_fx: Dict[str, Any] = {}
        for fx in fixtures:
            res = run(evidence_for(fx), **flags)
            per_fx[fx.name] = {"kind": fx.kind, **score(fx, res)}

        pos = [v for v in per_fx.values() if v["kind"] == "positive"]
        neg = [v for v in per_fx.values() if v["kind"] == "negative"]
        report["configs"][cfg_name] = {
            "per_fixture": per_fx,
            "summary": {
                "positive_mean_candidate_recall": round(
                    float(np.mean([v["candidate_recall"] for v in pos])), 4),
                "positive_mean_recall": round(float(np.mean([v["recall"] for v in pos])), 4),
                "positive_mean_iou": round(float(np.mean([v["iou"] for v in pos])), 4),
                "positives_found": int(sum(1 for v in pos if v["recall"] and v["recall"] > 0.5)),
                "positives_total": len(pos),
                "negative_total_leakage_px": int(sum(v["garment_leakage_px"] for v in neg)),
                "negatives_clean": int(sum(1 for v in neg if v["garment_leakage_px"] < 200)),
                "negatives_total": len(neg),
                "all_leakage_px": int(sum(v["garment_leakage_px"] for v in per_fx.values())),
            },
        }

    # §5 robustness: perturb the hair mask, re-run the best config, check stability.
    best = "D_refined_ownership"
    for fx in fixtures:
        if fx.kind != "positive":
            continue
        rows: Dict[str, Any] = {}
        for pname, pmask in apply_suite(fx.hair_mask).items():
            res = run(evidence_for(fx, hair_override=pmask), **CONFIGS[best])
            s = score(fx, res)
            rows[pname] = {"recall": s["recall"], "iou": s["iou"],
                           "leak": s["garment_leakage_px"]}
        recalls = [r["recall"] for r in rows.values() if r["recall"] is not None]
        report["perturbation"][fx.name] = {
            "config": best,
            "per_perturbation": rows,
            "recall_min": round(float(np.min(recalls)), 4),
            "recall_mean": round(float(np.mean(recalls)), 4),
            "recall_std": round(float(np.std(recalls)), 4),
            "max_leak_px": int(max(r["leak"] for r in rows.values())),
        }

    (OUT / "accessory_ablation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== V13.3.13 §6 ACCESSORY CONFIGURATION ABLATION (synthetic fixtures) ===")
    hdr = f"{'config':<26}{'cand_rec':>9}{'recall':>8}{'IoU':>8}{'pos_ok':>8}{'neg_clean':>11}{'leak_px':>9}"
    print(hdr)
    for name, blk in report["configs"].items():
        s = blk["summary"]
        print(f"{name:<26}{s['positive_mean_candidate_recall']:>9.4f}"
              f"{s['positive_mean_recall']:>8.4f}{s['positive_mean_iou']:>8.4f}"
              f"{str(s['positives_found']) + '/' + str(s['positives_total']):>8}"
              f"{str(s['negatives_clean']) + '/' + str(s['negatives_total']):>11}"
              f"{s['all_leakage_px']:>9}")

    print("\n=== §5 ROBUSTNESS UNDER MASK PERTURBATION (config D) ===")
    print(f"{'fixture':<30}{'recall_min':>11}{'recall_mean':>12}{'std':>8}{'max_leak':>10}")
    for name, blk in report["perturbation"].items():
        print(f"{name:<30}{blk['recall_min']:>11.4f}{blk['recall_mean']:>12.4f}"
              f"{blk['recall_std']:>8.4f}{blk['max_leak_px']:>10}")

    print(f"\nWrote {OUT / 'accessory_ablation.json'}")


if __name__ == "__main__":
    main()
