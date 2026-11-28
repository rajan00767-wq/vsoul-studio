"""V13.3.13 §5, §10, §12 — evaluate local ownership boundary refinement.

Measures Configuration G (= F + local refinement) on the real PA_04 image and
on all 22 fixtures, exports native-resolution crops, and benchmarks partitioning
and refinement runtime (median / p95) per §12.
"""
from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import transformers.utils.import_utils as _tiu  # noqa: E402

_tiu.is_kernels_available = lambda *a, **k: False

from pipelines.uniform_swap.accessory_discovery import build_evidence, run  # noqa: E402
from pipelines.uniform_swap.candidate_partitioning import partition_candidates  # noqa: E402
from pipelines.uniform_swap.ownership_boundary_refinement import refine_ownership  # noqa: E402
from tests.fixtures_accessory import all_fixtures  # noqa: E402
from tests.fixtures_accessory_v2 import all_fixtures_v2  # noqa: E402

OUT = ROOT / "outputs" / "production_acceptance" / "pa04_v13_3_13" / "refinement"
OUT.mkdir(parents=True, exist_ok=True)

SRC = ROOT / "outputs" / "production_acceptance" / "PA_04_NoBows_Vest_debug" / "02_normalized_source.png"
BOW_ROI = (700, 980, 520, 720)
REPEATS = 5


def real_evidence():
    from pipelines.uniform_swap.identity_extractor import identity_extractor
    from pipelines.uniform_swap.ontology_registry import BISENET_CLOTH, SCHP_CLOTHING_CLASSES
    from pipelines.uniform_swap.semantic_parser import semantic_parser

    rgb = np.array(Image.open(SRC).convert("RGB"))
    h, w = rgb.shape[:2]
    parse = semantic_parser.parse_source(rgb, job_id="ref", force_refresh=True)
    layer = identity_extractor.extract(
        rgb, job_id="ref_b", parse_data={**parse, "experimental_accessory_discovery": False})
    garment = np.isin(parse["schp_labels"], tuple(SCHP_CLOTHING_CLASSES))
    bis = parse.get("bisenet_parsing")
    if bis is not None:
        garment |= np.isin(bis, tuple(BISENET_CLOTH))
    hair = layer["original_hair_mask"].astype(bool)
    m = layer.get("metrics", {})
    ev = build_evidence(
        rgb=rgb, hair_mask=hair, garment_mask=garment,
        face_mask=layer.get("original_face_mask", np.zeros((h, w), bool)).astype(bool),
        neck_mask=layer.get("original_neck_mask", np.zeros((h, w), bool)).astype(bool),
        face_center=(float(m.get("face_center_x", w * .5)), h * .28),
        face_height=float(m.get("face_height", h * .26)),
        face_width=float(m.get("face_width", w * .3)),
        chin_y=float(m.get("chin_y", h * .42)),
        hair_prob=parse.get("schp_hair_prob"),
        garment_prob=parse.get("schp_clothing_prob"),
        foreground_alpha=parse.get("birefnet_alpha"))
    return rgb, ev, garment, hair, layer["original_accessory_mask"].astype(bool)


def main() -> None:
    rgb, ev, garment, hair, legacy = real_evidence()
    h, w = rgb.shape[:2]
    roi = np.zeros((h, w), bool)
    roi[BOW_ROI[0]:BOW_ROI[1], BOW_ROI[2]:BOW_ROI[3]] = True
    y1b, y2b, x1b, x2b = BOW_ROI

    report: Dict[str, Any] = {"legacy_bow_roi_px": int((legacy & roi).sum())}

    res_f = run(ev, enable_texture_evidence=True, enable_partitioning=True)
    f_mask = res_f["accessory_mask"]

    ref = refine_ownership(rgb, f_mask, garment, hair,
                           foreground=ev.foreground)
    g_mask = ref.accessory_mask

    for tag, m in (("F_partitioned", f_mask), ("G_refined", g_mask),
                   ("legacy", legacy)):
        Image.fromarray((m.astype(np.uint8) * 255)).save(OUT / f"mask_{tag}.png")
        Image.fromarray(rgb[y1b:y2b, x1b:x2b] * m[y1b:y2b, x1b:x2b, None]).save(
            OUT / f"crop_bow_{tag}.png")
    Image.fromarray((ref.uncertain_mask.astype(np.uint8) * 255)).save(
        OUT / "mask_G_uncertain.png")
    Image.fromarray((ref.reassigned_to_garment.astype(np.uint8) * 255)).save(
        OUT / "mask_G_reassigned_to_garment.png")
    Image.fromarray(rgb[y1b:y2b, x1b:x2b]).save(OUT / "crop_bow_source.png")

    for tag, m in (("F_partitioned", f_mask), ("G_refined", g_mask)):
        report[tag] = {
            "accessory_px": int(m.sum()),
            "bow_roi_px": int((m & roi).sum()),
            "recovery_vs_legacy": round(
                float((m & roi).sum()) / max(1, int((legacy & roi).sum())), 4),
            "garment_overlap_px": int((m & garment).sum()),
            "hair_attached_px": int((m & hair).sum()),
        }
    report["refinement_diagnostics"] = {
        k: v for k, v in ref.diagnostics.items() if k != "per_region"
    }
    report["refinement_per_region"] = ref.diagnostics["per_region"][:12]

    # ── fixtures ──
    fixtures = all_fixtures() + all_fixtures_v2()
    per: Dict[str, Any] = {}
    for fx in fixtures:
        e = build_evidence(
            rgb=fx.rgb, hair_mask=fx.hair_mask, garment_mask=fx.garment_mask,
            face_mask=fx.face_mask, neck_mask=None,
            face_center=fx.face_center, face_height=fx.face_height,
            face_width=fx.face_height * 0.8,
            chin_y=fx.face_center[1] + fx.face_height * 0.5,
            foreground_alpha=fx.foreground_alpha)
        r = run(e, enable_texture_evidence=True, enable_partitioning=True)
        gm = refine_ownership(fx.rgb, r["accessory_mask"], fx.garment_mask,
                              fx.hair_mask, foreground=e.foreground).accessory_mask
        truth = fx.accessory_truth
        tp = float((gm & truth).sum())
        per[fx.name] = {
            "kind": fx.kind,
            "recall": round(tp / float(truth.sum()), 4) if truth.sum() else None,
            "iou": round(tp / max(1.0, float((gm | truth).sum())), 4) if truth.sum() else None,
            "leak_px": int((gm & fx.forbidden).sum()),
        }
    pos = [v for v in per.values() if v["kind"] == "positive"]
    neg = [v for v in per.values() if v["kind"] == "negative"]
    report["fixtures_G"] = {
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

    # ── §12 runtime, median and p95 ──
    def bench(fn, n=REPEATS):
        ts = []
        for _ in range(n):
            t0 = time.perf_counter()
            fn()
            ts.append(time.perf_counter() - t0)
        ts.sort()
        return {
            "median_ms": round(1000 * statistics.median(ts), 1),
            "p95_ms": round(1000 * ts[min(len(ts) - 1, int(0.95 * len(ts)))], 1),
            "min_ms": round(1000 * ts[0], 1),
            "runs": n,
        }

    cands = res_f["candidates"]
    report["runtime"] = {
        "partitioning": bench(lambda: partition_candidates(rgb, cands, min_component_area=60)),
        "refinement": bench(lambda: refine_ownership(rgb, f_mask, garment, hair)),
        "target_ms": 500,
    }

    (OUT / "refinement_results.json").write_text(
        json.dumps(report, indent=2, default=str), encoding="utf-8")

    print(f"\n=== §5 LOCAL BOUNDARY REFINEMENT (legacy bow ROI = {report['legacy_bow_roi_px']}) ===")
    print(f"{'config':<16}{'acc_px':>9}{'bow_roi':>9}{'recovery':>10}{'garment':>9}{'hair':>8}")
    for t in ("F_partitioned", "G_refined"):
        v = report[t]
        print(f"{t:<16}{v['accessory_px']:>9}{v['bow_roi_px']:>9}"
              f"{v['recovery_vs_legacy']:>10.3f}{v['garment_overlap_px']:>9}"
              f"{v['hair_attached_px']:>8}")
    print(f"\nrefinement: {report['refinement_diagnostics']}")

    s = report["fixtures_G"]["summary"]
    print(f"\nFIXTURES (G): recall={s['positive_mean_recall']} IoU={s['positive_mean_iou']} "
          f"pos={s['positives_found']}/{s['positives_total']} "
          f"neg_clean={s['negatives_clean']}/{s['negatives_total']} leak={s['total_leak_px']}")

    print("\n=== §12 RUNTIME ===")
    for k in ("partitioning", "refinement"):
        v = report["runtime"][k]
        print(f"  {k:<14}median={v['median_ms']:>8.1f} ms  p95={v['p95_ms']:>8.1f} ms "
              f"(target {report['runtime']['target_ms']} ms)")
    print(f"\nWrote {OUT / 'refinement_results.json'}")


if __name__ == "__main__":
    main()
