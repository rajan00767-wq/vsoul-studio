"""V13.3.13 §4-§5 — does object-level partitioning recover the PA_04 bow?

Compares on the real image and on all 22 fixtures:
  E  component-level ownership (post-veto-fix)
  F  E + object-level candidate partitioning

Reports bow-ROI recovery, garment leakage, fixture scores and partitioning
runtime (§12).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import transformers.utils.import_utils as _tiu  # noqa: E402

_tiu.is_kernels_available = lambda *a, **k: False

from pipelines.uniform_swap.accessory_discovery import build_evidence, run  # noqa: E402
from pipelines.uniform_swap.candidate_partitioning import (  # noqa: E402
    partition_candidates, visualize,
)
from tests.fixtures_accessory import all_fixtures  # noqa: E402
from tests.fixtures_accessory_v2 import all_fixtures_v2  # noqa: E402

OUT = ROOT / "outputs" / "production_acceptance" / "pa04_v13_3_13" / "partitioning"
OUT.mkdir(parents=True, exist_ok=True)

SRC = ROOT / "outputs" / "production_acceptance" / "PA_04_NoBows_Vest_debug" / "02_normalized_source.png"
BOW_ROI = (700, 980, 520, 720)

CONFIGS = {
    "E_component_level": dict(enable_texture_evidence=True, enable_partitioning=False),
    "F_partitioned": dict(enable_texture_evidence=True, enable_partitioning=True),
}


def fixture_ev(fx):
    return build_evidence(
        rgb=fx.rgb, hair_mask=fx.hair_mask, garment_mask=fx.garment_mask,
        face_mask=fx.face_mask, neck_mask=None,
        face_center=fx.face_center, face_height=fx.face_height,
        face_width=fx.face_height * 0.8,
        chin_y=fx.face_center[1] + fx.face_height * 0.5,
        foreground_alpha=fx.foreground_alpha,
    )


def real_evidence():
    from pipelines.uniform_swap.identity_extractor import identity_extractor
    from pipelines.uniform_swap.ontology_registry import BISENET_CLOTH, SCHP_CLOTHING_CLASSES
    from pipelines.uniform_swap.semantic_parser import semantic_parser

    rgb = np.array(Image.open(SRC).convert("RGB"))
    h, w = rgb.shape[:2]
    parse = semantic_parser.parse_source(rgb, job_id="part", force_refresh=True)
    layer = identity_extractor.extract(
        rgb, job_id="part_base",
        parse_data={**parse, "experimental_accessory_discovery": False})
    garment = np.isin(parse["schp_labels"], tuple(SCHP_CLOTHING_CLASSES))
    bis = parse.get("bisenet_parsing")
    if bis is not None:
        garment |= np.isin(bis, tuple(BISENET_CLOTH))
    m = layer.get("metrics", {})
    ev = build_evidence(
        rgb=rgb, hair_mask=layer["original_hair_mask"].astype(bool), garment_mask=garment,
        face_mask=layer.get("original_face_mask", np.zeros((h, w), bool)).astype(bool),
        neck_mask=layer.get("original_neck_mask", np.zeros((h, w), bool)).astype(bool),
        face_center=(float(m.get("face_center_x", w * .5)), h * .28),
        face_height=float(m.get("face_height", h * .26)),
        face_width=float(m.get("face_width", w * .3)),
        chin_y=float(m.get("chin_y", h * .42)),
        hair_prob=parse.get("schp_hair_prob"),
        garment_prob=parse.get("schp_clothing_prob"),
        foreground_alpha=parse.get("birefnet_alpha"))
    legacy = layer["original_accessory_mask"].astype(bool)
    return rgb, ev, garment, legacy


def main() -> None:
    report: Dict[str, Any] = {}

    # ── real image ──
    rgb, ev, garment, legacy = real_evidence()
    h, w = rgb.shape[:2]
    roi = np.zeros((h, w), bool)
    roi[BOW_ROI[0]:BOW_ROI[1], BOW_ROI[2]:BOW_ROI[3]] = True

    real: Dict[str, Any] = {"legacy_bow_roi_px": int((legacy & roi).sum())}
    for cname, flags in CONFIGS.items():
        t0 = time.perf_counter()
        res = run(ev, **flags)
        dt = time.perf_counter() - t0
        acc = res["accessory_mask"]
        real[cname] = {
            "accessory_px": int(acc.sum()),
            "bow_roi_px": int((acc & roi).sum()),
            "bow_roi_recovery_vs_legacy": round(
                float((acc & roi).sum()) / max(1, int((legacy & roi).sum())), 4),
            "garment_overlap_px": int((acc & garment).sum()),
            "accepted": res["counts"]["accepted"],
            "rejected": res["counts"]["rejected"],
            "uncertain": res["counts"]["uncertain"],
            "runtime_s": round(dt, 3),
            "partitioning": res["diagnostics"].get("partitioning"),
        }
        Image.fromarray((acc.astype(np.uint8) * 255)).save(OUT / f"real_{cname}_accessory.png")
        y1, y2, x1, x2 = BOW_ROI
        Image.fromarray(rgb[y1:y2, x1:x2] * acc[y1:y2, x1:x2, None]).save(
            OUT / f"crop_bow_{cname}.png")
    report["real_image"] = real

    # Partition visualisation (§14 deliverable).
    t0 = time.perf_counter()
    cand_res = run(ev, enable_texture_evidence=True, enable_partitioning=False)
    subs, pdiag = partition_candidates(rgb, cand_res["candidates"],
                                       min_component_area=60)
    report["partition_runtime_s"] = round(time.perf_counter() - t0, 3)
    report["partition_diagnostics"] = pdiag
    Image.fromarray(visualize((h, w), subs)).save(OUT / "real_partition_map.png")

    # ── fixtures ──
    fixtures = all_fixtures() + all_fixtures_v2()
    fx_report: Dict[str, Any] = {}
    for cname, flags in CONFIGS.items():
        per: Dict[str, Any] = {}
        for fx in fixtures:
            r = run(fixture_ev(fx), **flags)
            pred, truth = r["accessory_mask"], fx.accessory_truth
            tp = float((pred & truth).sum())
            per[fx.name] = {
                "kind": fx.kind,
                "recall": round(tp / float(truth.sum()), 4) if truth.sum() else None,
                "iou": round(tp / max(1.0, float((pred | truth).sum())), 4) if truth.sum() else None,
                "leak_px": int((pred & fx.forbidden).sum()),
            }
        pos = [v for v in per.values() if v["kind"] == "positive"]
        neg = [v for v in per.values() if v["kind"] == "negative"]
        fx_report[cname] = {
            "per_fixture": per,
            "summary": {
                "positive_mean_recall": round(float(np.mean([v["recall"] for v in pos])), 4),
                "positive_mean_iou": round(float(np.mean([v["iou"] for v in pos])), 4),
                "positives_found": int(sum(1 for v in pos if v["recall"] > 0.5)),
                "positives_total": len(pos),
                "negatives_clean": int(sum(1 for v in neg if v["leak_px"] < 200)),
                "negatives_total": len(neg),
                "total_leak_px": int(sum(v["leak_px"] for v in per.values())),
            },
        }
    report["fixtures"] = fx_report

    (OUT / "partitioning_results.json").write_text(
        json.dumps(report, indent=2, default=str), encoding="utf-8")

    print("\n=== V13.3.13 §4 OBJECT-LEVEL PARTITIONING ===")
    print(f"\nREAL PA_04 (legacy bow ROI = {real['legacy_bow_roi_px']} px)")
    print(f"{'config':<20}{'acc_px':>9}{'bow_roi':>9}{'recovery':>10}{'garment':>9}{'a/r/u':>12}{'sec':>7}")
    for c in CONFIGS:
        v = real[c]
        print(f"{c:<20}{v['accessory_px']:>9}{v['bow_roi_px']:>9}"
              f"{v['bow_roi_recovery_vs_legacy']:>10.3f}{v['garment_overlap_px']:>9}"
              f"{str(v['accepted']) + '/' + str(v['rejected']) + '/' + str(v['uncertain']):>12}"
              f"{v['runtime_s']:>7.2f}")
    print(f"\npartitioning: {pdiag}")

    print(f"\nFIXTURES ({len(fixtures)})")
    print(f"{'config':<20}{'recall':>8}{'IoU':>8}{'pos':>8}{'neg_clean':>11}{'leak_px':>9}")
    for c, blk in fx_report.items():
        s = blk["summary"]
        print(f"{c:<20}{s['positive_mean_recall']:>8.4f}{s['positive_mean_iou']:>8.4f}"
              f"{str(s['positives_found']) + '/' + str(s['positives_total']):>8}"
              f"{str(s['negatives_clean']) + '/' + str(s['negatives_total']):>11}"
              f"{s['total_leak_px']:>9}")
    print(f"\nWrote {OUT / 'partitioning_results.json'}")


if __name__ == "__main__":
    main()
