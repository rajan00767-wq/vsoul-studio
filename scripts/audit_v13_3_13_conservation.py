"""V13.3.13 §3 + §4 — partitioning conservation audit and configuration ablation.

§3: reconcile 71,036 candidate px in vs 67,909 out. Every pixel entering the
partitioning operation must be assigned exactly once or explicitly rejected by
a documented stage.

§4: isolate what actually produced the bow recovery. The partitioning report
noted that watershed ALONE left the bow at 316 px, so the corrected lattice cue
may be doing all the work. Four arms on identical inputs settle it.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import transformers.utils.import_utils as _tiu  # noqa: E402

_tiu.is_kernels_available = lambda *a, **k: False

import pipelines.uniform_swap.candidate_partitioning as CP  # noqa: E402
import pipelines.uniform_swap.texture_evidence as TE  # noqa: E402
from pipelines.uniform_swap.accessory_discovery import (  # noqa: E402
    build_evidence, discover_candidates, run,
)

OUT = ROOT / "outputs" / "production_acceptance" / "pa04_v13_3_13" / "conservation"
OUT.mkdir(parents=True, exist_ok=True)

SRC = ROOT / "outputs" / "production_acceptance" / "PA_04_NoBows_Vest_debug" / "02_normalized_source.png"
BOW_ROI = (700, 980, 520, 720)


def real_evidence():
    from pipelines.uniform_swap.identity_extractor import identity_extractor
    from pipelines.uniform_swap.ontology_registry import BISENET_CLOTH, SCHP_CLOTHING_CLASSES
    from pipelines.uniform_swap.semantic_parser import semantic_parser

    rgb = np.array(Image.open(SRC).convert("RGB"))
    h, w = rgb.shape[:2]
    parse = semantic_parser.parse_source(rgb, job_id="cons", force_refresh=True)
    layer = identity_extractor.extract(
        rgb, job_id="cons_b", parse_data={**parse, "experimental_accessory_discovery": False})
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
    return rgb, ev, garment, layer["original_accessory_mask"].astype(bool)


def conservation_audit(rgb: np.ndarray, candidates: np.ndarray) -> Dict[str, Any]:
    """Account for every candidate pixel through the partitioning operation."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(candidates.astype(np.uint8))

    raw_px = int(candidates.sum())
    excluded_small_px = 0
    excluded_small_components = 0
    entering_px = 0
    for i in range(1, n):
        a = int(stats[i, cv2.CC_STAT_AREA])
        if a < 60:
            excluded_small_px += a
            excluded_small_components += 1
        else:
            entering_px += a

    subs, diag = CP.partition_candidates(rgb, candidates, min_component_area=60)

    # Overlap check: subregions must be disjoint.
    acc = np.zeros(candidates.shape, dtype=np.int32)
    for s in subs:
        acc += s.mask.astype(np.int32)
    overlap_px = int((acc > 1).sum())
    assigned_px = int((acc > 0).sum())

    # Which entering pixels never landed in any subregion?
    entering_mask = np.zeros(candidates.shape, dtype=bool)
    for i in range(1, n):
        if int(stats[i, cv2.CC_STAT_AREA]) >= 60:
            entering_mask |= labels == i
    unassigned = entering_mask & (acc == 0)

    audit = {
        "raw_candidate_px": raw_px,
        "components_total": int(n - 1),
        "components_excluded_min_size": excluded_small_components,
        "px_excluded_min_size": excluded_small_px,
        "px_entering_partitioning": entering_px,
        "px_assigned_to_subregions": assigned_px,
        "px_unassigned_after_partitioning": int(unassigned.sum()),
        "subregion_overlap_px": overlap_px,
        "output_subregions": len(subs),
        "reported_pixels_out": int(sum(s.area for s in subs)),
        "conservation_holds": (
            int(unassigned.sum()) == 0 and overlap_px == 0
            and assigned_px == entering_px
        ),
        "identity_raw_equals_excluded_plus_entering": (
            excluded_small_px + entering_px == raw_px),
    }
    Image.fromarray((unassigned.astype(np.uint8) * 255)).save(OUT / "unassigned_px.png")
    Image.fromarray(((acc > 1).astype(np.uint8) * 255)).save(OUT / "overlap_px.png")
    return audit


def main() -> None:
    rgb, ev, garment, legacy = real_evidence()
    h, w = rgb.shape[:2]
    roi = np.zeros((h, w), bool)
    roi[BOW_ROI[0]:BOW_ROI[1], BOW_ROI[2]:BOW_ROI[3]] = True

    report: Dict[str, Any] = {}

    # ── §3 conservation ──
    cand, _ = discover_candidates(ev)
    report["conservation"] = conservation_audit(rgb, cand)

    # ── §4 ablation ──
    # Toggle the corrected lattice cue by monkeypatching the interior-periodicity
    # requirement back off, so the two improvements are genuinely separable.
    original_lm = TE.lattice_membership

    def legacy_lattice(gray, region, garment_m, tol=0.22):
        r = original_lm(gray, region, garment_m, tol)
        if r.get("measurable"):
            # Pre-fix behaviour: position on the lattice alone was membership.
            r = dict(r)
            r["membership"] = r.get("on_lattice_position", r["membership"])
        return r

    arms = {
        "A_veto_fixed_only": dict(partition=False, lattice_fixed=False),
        "B_watershed_only": dict(partition=True, lattice_fixed=False),
        "C_lattice_only": dict(partition=False, lattice_fixed=True),
        "D_both_config_F": dict(partition=True, lattice_fixed=True),
    }
    abl: Dict[str, Any] = {}
    for name, cfg in arms.items():
        TE.lattice_membership = original_lm if cfg["lattice_fixed"] else legacy_lattice
        import pipelines.uniform_swap.accessory_discovery as AD
        AD.lattice_membership = TE.lattice_membership  # if imported by name

        t0 = time.perf_counter()
        res = run(ev, enable_texture_evidence=True,
                  enable_partitioning=cfg["partition"])
        dt = time.perf_counter() - t0
        a = res["accessory_mask"]
        abl[name] = {
            "candidate_px": int(res["candidates"].sum()),
            "accepted_accessory_px": int(a.sum()),
            "bow_roi_px": int((a & roi).sum()),
            "bow_recovery_vs_legacy": round(
                float((a & roi).sum()) / max(1, int((legacy & roi).sum())), 4),
            "garment_overlap_px": int((a & garment).sum()),
            "components_accepted": res["counts"]["accepted"],
            "components_rejected": res["counts"]["rejected"],
            "components_uncertain": res["counts"]["uncertain"],
            "runtime_s": round(dt, 3),
        }
        Image.fromarray((a.astype(np.uint8) * 255)).save(OUT / f"ablation_{name}.png")
    TE.lattice_membership = original_lm
    report["ablation"] = abl
    report["legacy_bow_roi_px"] = int((legacy & roi).sum())

    (OUT / "conservation_ablation.json").write_text(
        json.dumps(report, indent=2, default=str), encoding="utf-8")

    c = report["conservation"]
    print("\n=== §3 PARTITIONING CONSERVATION ===")
    for k, v in c.items():
        print(f"  {k:<46}{v}")

    print(f"\n=== §4 ABLATION (legacy bow ROI = {report['legacy_bow_roi_px']} px) ===")
    print(f"{'arm':<22}{'cand':>8}{'acc_px':>9}{'bow_roi':>9}{'recov':>8}{'garment':>9}{'sec':>7}")
    for k, v in abl.items():
        print(f"{k:<22}{v['candidate_px']:>8}{v['accepted_accessory_px']:>9}"
              f"{v['bow_roi_px']:>9}{v['bow_recovery_vs_legacy']:>8.3f}"
              f"{v['garment_overlap_px']:>9}{v['runtime_s']:>7.2f}")
    print(f"\nWrote {OUT / 'conservation_ablation.json'}")


if __name__ == "__main__":
    main()
