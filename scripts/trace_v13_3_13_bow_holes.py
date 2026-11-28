"""V13.3.13 §6-§7 — what makes the holes inside the floral bow?

Finds enclosed holes in the accepted bow region, then attributes each to the
stage that removed it: skin false positive, hair ownership, partitioning,
garment classification, or boundary refinement. Exports the source RGB beneath
every hole so genuine ribbon gaps can be told from artefacts.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import transformers.utils.import_utils as _tiu  # noqa: E402

_tiu.is_kernels_available = lambda *a, **k: False

import pipelines.uniform_swap.accessory_discovery as AD  # noqa: E402
import pipelines.uniform_swap.ownership_boundary_refinement as OBR  # noqa: E402

OUT = ROOT / "outputs" / "production_acceptance" / "pa04_v13_3_13" / "bow_holes"
OUT.mkdir(parents=True, exist_ok=True)

DEBUG = ROOT / "outputs" / "production_acceptance" / "PA_04_NoBows_Vest_debug"
SRC = DEBUG / "02_normalized_source.png"
BOW_ROI = (700, 980, 520, 720)


def main() -> None:
    from pipelines.uniform_swap.identity_extractor import identity_extractor
    from pipelines.uniform_swap.ontology_registry import BISENET_CLOTH, SCHP_CLOTHING_CLASSES
    from pipelines.uniform_swap.semantic_parser import semantic_parser

    rgb = np.array(Image.open(SRC).convert("RGB"))
    h, w = rgb.shape[:2]
    parse = semantic_parser.parse_source(rgb, job_id="holes", force_refresh=True)
    layer = identity_extractor.extract(
        rgb, job_id="holes_b", parse_data={**parse, "experimental_accessory_discovery": False})
    garment = np.isin(parse["schp_labels"], tuple(SCHP_CLOTHING_CLASSES))
    bis = parse.get("bisenet_parsing")
    if bis is not None:
        garment |= np.isin(bis, tuple(BISENET_CLOTH))
    hair = layer["original_hair_mask"].astype(bool)
    m = layer.get("metrics", {})

    ev = AD.build_evidence(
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

    cand, _ = AD.discover_candidates(ev)
    res = AD.run(ev, enable_texture_evidence=True, enable_partitioning=True)
    pre_refine = res["accessory_mask"]
    ref = OBR.refine_ownership(rgb, pre_refine, garment, hair, foreground=ev.foreground)
    final = ref.accessory_mask

    y1, y2, x1, x2 = BOW_ROI
    roi = np.zeros((h, w), bool)
    roi[y1:y2, x1:x2] = True

    # Holes = enclosed background inside the bow's filled outline.
    bow = final & roi
    filled = cv2.morphologyEx(bow.astype(np.uint8), cv2.MORPH_CLOSE,
                              np.ones((31, 31), np.uint8)) > 0
    # Fill the outline properly via contour fill, so only true interiors count.
    cont, _ = cv2.findContours(bow.astype(np.uint8), cv2.RETR_EXTERNAL,
                               cv2.CHAIN_APPROX_SIMPLE)
    solid = np.zeros((h, w), np.uint8)
    cv2.drawContours(solid, cont, -1, 1, thickness=cv2.FILLED)
    holes = (solid > 0) & ~bow & roi

    n, lbl, st, _ = cv2.connectedComponentsWithStats(holes.astype(np.uint8))
    hole_list = []
    for i in range(1, n):
        a = int(st[i, cv2.CC_STAT_AREA])
        if a < 40:
            continue
        hm = lbl == i
        hole_list.append({
            "area": a,
            "bbox": [int(st[i, cv2.CC_STAT_LEFT]), int(st[i, cv2.CC_STAT_TOP]),
                     int(st[i, cv2.CC_STAT_WIDTH]), int(st[i, cv2.CC_STAT_HEIGHT])],
            "source_rgb_median": np.median(rgb[hm], axis=0).astype(int).tolist(),
            # Attribution: which stage is responsible?
            "was_candidate": int((hm & cand).sum()),
            "accepted_pre_refinement": int((hm & pre_refine).sum()),
            "removed_by_refinement": int((hm & pre_refine & ~final).sum()),
            "is_skin_evidence": int((hm & ev.skin).sum()),
            "is_hair": int((hm & hair).sum()),
            "is_semantic_garment": int((hm & garment).sum()),
            "never_a_candidate": int((hm & ~cand).sum()),
        })
    hole_list.sort(key=lambda d: -d["area"])

    totals = {
        "holes_total_px": int(holes.sum()),
        "holes_count": len(hole_list),
        "attributed": {
            "skin_false_positive_px": int((holes & ev.skin).sum()),
            "hair_owned_px": int((holes & hair).sum()),
            "removed_by_refinement_px": int((holes & pre_refine & ~final).sum()),
            "never_candidate_px": int((holes & ~cand).sum()),
            "candidate_but_rejected_px": int((holes & cand & ~pre_refine).sum()),
            "semantic_garment_px": int((holes & garment).sum()),
        },
    }

    for name, mk in (("holes", holes), ("bow_final", bow), ("bow_pre_refine", pre_refine & roi),
                     ("skin_in_roi", ev.skin & roi), ("hair_in_roi", hair & roi)):
        Image.fromarray((mk[y1:y2, x1:x2].astype(np.uint8) * 255)).save(OUT / f"{name}.png")
    Image.fromarray(rgb[y1:y2, x1:x2]).save(OUT / "source_roi.png")
    # Source RGB beneath the holes (§6).
    vis = (rgb[y1:y2, x1:x2] * 0.15).astype(np.uint8)
    hm_roi = holes[y1:y2, x1:x2]
    vis[hm_roi] = rgb[y1:y2, x1:x2][hm_roi]
    Image.fromarray(vis).save(OUT / "source_rgb_beneath_holes.png")

    report: Dict[str, Any] = {"totals": totals, "holes": hole_list[:20],
                              "bow_roi": list(BOW_ROI)}
    (OUT / "bow_holes.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== §6 BOW INTERIOR HOLES ===")
    print(f"total hole px: {totals['holes_total_px']}  ({totals['holes_count']} holes >= 40px)")
    print("\nattribution:")
    for k, v in totals["attributed"].items():
        print(f"  {k:<30}{v:>8}")
    print("\nlargest holes:")
    for d in hole_list[:8]:
        print(f"  area={d['area']:>5} rgb={d['source_rgb_median']} "
              f"skin={d['is_skin_evidence']:>4} hair={d['is_hair']:>4} "
              f"garment={d['is_semantic_garment']:>4} "
              f"never_cand={d['never_a_candidate']:>4} "
              f"refine_removed={d['removed_by_refinement']:>4}")
    print(f"\nWrote {OUT / 'bow_holes.json'}")


if __name__ == "__main__":
    main()
