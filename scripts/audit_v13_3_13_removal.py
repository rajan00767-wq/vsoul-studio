"""V13.3.13 §4-§5 — audit the 15,841 -> 5,929 px reduction.

Two questions, both now urgent because the source verification confirmed PA_04
DOES carry a floral bow:

  §4  What exactly did Configuration E remove? Genuine bow, original dress,
      hair reclassification, or uncertain boundary?
  §5  Is "zero garment overlap" an independently measured ownership result, or
      an artefact of subtracting / vetoing on the semantic garment mask?

Exports every mask and evidence layer the directive lists.
"""
from __future__ import annotations

import json
import logging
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

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("v13_3_13_removal")

OUT = ROOT / "outputs" / "production_acceptance" / "pa04_v13_3_13" / "removal_audit"
OUT.mkdir(parents=True, exist_ok=True)

SRC = ROOT / "outputs" / "production_acceptance" / "PA_04_NoBows_Vest_debug" / "02_normalized_source.png"

# The bow's approximate extent, read off the verified photograph. Used ONLY to
# label evidence for human review — never as an inference input, and never as
# ground truth for a pass/fail claim.
BOW_ROI = (700, 980, 520, 720)  # y1, y2, x1, x2


def save(mask: np.ndarray, name: str) -> None:
    Image.fromarray((mask.astype(np.uint8) * 255)).save(OUT / f"{name}.png")


def save_rgb_under(rgb: np.ndarray, mask: np.ndarray, name: str) -> None:
    """Original RGB beneath a mask, elsewhere dimmed — §4 requirement."""
    vis = (rgb * 0.18).astype(np.uint8)
    vis[mask] = rgb[mask]
    Image.fromarray(vis).save(OUT / f"rgb_{name}.png")


def main() -> None:
    from pipelines.uniform_swap.identity_extractor import identity_extractor
    from pipelines.uniform_swap.ontology_registry import BISENET_CLOTH, SCHP_CLOTHING_CLASSES
    from pipelines.uniform_swap.semantic_parser import semantic_parser

    rgb = np.array(Image.open(SRC).convert("RGB"))
    h, w = rgb.shape[:2]
    Image.fromarray(rgb).save(OUT / "00_source.png")

    parse = semantic_parser.parse_source(rgb, job_id="rm_audit", force_refresh=True)

    # Evidence layers the directive asks for.
    hair_prob = parse.get("schp_hair_prob")
    cloth_prob = parse.get("schp_clothing_prob")
    bis = parse.get("bisenet_parsing")
    alpha = parse.get("birefnet_alpha")
    if hair_prob is not None:
        Image.fromarray((np.clip(hair_prob, 0, 1) * 255).astype(np.uint8)).save(
            OUT / "ev_schp_hair_prob.png")
    if cloth_prob is not None:
        Image.fromarray((np.clip(cloth_prob, 0, 1) * 255).astype(np.uint8)).save(
            OUT / "ev_schp_clothing_prob.png")
    if bis is not None:
        Image.fromarray((bis.astype(np.float32) / max(1, bis.max()) * 255).astype(np.uint8)).save(
            OUT / "ev_bisenet_labels.png")
    if alpha is not None:
        Image.fromarray(alpha.astype(np.uint8)).save(OUT / "ev_birefnet_alpha.png")

    schp_cloth = np.isin(parse["schp_labels"], tuple(SCHP_CLOTHING_CLASSES))
    bis_cloth = np.isin(bis, tuple(BISENET_CLOTH)) if bis is not None else np.zeros((h, w), bool)
    garment = schp_cloth | bis_cloth
    save(garment, "ev_semantic_garment_mask")

    # Both extraction paths on the identical source.
    legacy = identity_extractor.extract(
        rgb, job_id="rm_legacy",
        parse_data={**parse, "experimental_accessory_discovery": False})
    expd = identity_extractor.extract(
        rgb, job_id="rm_exp",
        parse_data={**parse, "experimental_accessory_discovery": True})

    L = legacy.get("original_accessory_mask", np.zeros((h, w), bool)).astype(bool)
    E = expd.get("original_accessory_mask", np.zeros((h, w), bool)).astype(bool)
    ediag = expd.get("diagnostic_masks", {}) or {}
    cand = ediag.get("exp_candidates")
    cand = cand.astype(bool) if cand is not None else np.zeros((h, w), bool)
    rej = ediag.get("exp_rejected")
    rej = rej.astype(bool) if rej is not None else np.zeros((h, w), bool)
    unc = ediag.get("exp_uncertain")
    unc = unc.astype(bool) if unc is not None else np.zeros((h, w), bool)
    hair_e = expd.get("original_hair_mask", np.zeros((h, w), bool)).astype(bool)

    both = L & E
    legacy_only = L & ~E
    exp_only = E & ~L

    for m, n in ((L, "01_legacy_accessory"), (cand, "02_expE_candidates"),
                 (E, "03_expE_final_accessory"), (both, "04_intersection"),
                 (legacy_only, "05_legacy_only_REMOVED"), (exp_only, "06_expE_only_ADDED"),
                 (rej, "07_expE_rejected"), (unc, "08_expE_uncertain")):
        save(m, n)
    for m, n in ((L, "01_legacy_accessory"), (E, "03_expE_final_accessory"),
                 (legacy_only, "05_legacy_only_REMOVED"), (exp_only, "06_expE_only_ADDED")):
        save_rgb_under(rgb, m, n)

    # §4: classify the REMOVED pixels by what they became.
    removed = legacy_only
    classes = {
        "removed_total": int(removed.sum()),
        "removed_now_hair": int((removed & hair_e).sum()),
        "removed_explicitly_rejected": int((removed & rej).sum()),
        "removed_uncertain": int((removed & unc).sum()),
        "removed_never_candidate": int((removed & ~cand).sum()),
        "removed_candidate_but_dropped": int((removed & cand & ~E).sum()),
        "removed_inside_semantic_garment": int((removed & garment).sum()),
        "removed_outside_semantic_garment": int((removed & ~garment).sum()),
    }
    save(removed & hair_e, "09_removed_became_hair")
    save(removed & garment, "10_removed_inside_garment")
    save(removed & ~garment, "11_removed_outside_garment")

    # Bow ROI accounting — labelled evidence for human review only.
    by1, by2, bx1, bx2 = BOW_ROI
    roi = np.zeros((h, w), dtype=bool)
    roi[by1:by2, bx1:bx2] = True
    save(roi, "12_bow_roi_for_review")
    bow = {
        "roi": list(BOW_ROI),
        "legacy_px_in_roi": int((L & roi).sum()),
        "expE_px_in_roi": int((E & roi).sum()),
        "removed_px_in_roi": int((removed & roi).sum()),
        "candidates_px_in_roi": int((cand & roi).sum()),
        "rejected_px_in_roi": int((rej & roi).sum()),
        "semantic_garment_px_in_roi": int((garment & roi).sum()),
    }
    for nm, m in (("bow_roi_legacy", L & roi), ("bow_roi_expE", E & roi),
                  ("bow_roi_removed", removed & roi)):
        Image.fromarray(rgb[by1:by2, bx1:bx2] * m[by1:by2, bx1:bx2, None]).save(
            OUT / f"crop_{nm}.png")
    Image.fromarray(rgb[by1:by2, bx1:bx2]).save(OUT / "crop_bow_roi_source.png")

    # §5: is zero garment overlap measured, or a subtraction artefact?
    # If Config E simply vetoed garment-labelled pixels, then no accepted
    # component should ever contain one. Check the ownership decisions.
    comps = []
    for obj in expd.get("accessory_objects", []) or []:
        m = obj.get("mask")
        if m is None:
            continue
        m = m.astype(bool)
        comps.append({
            "area": int(m.sum()),
            "centroid": obj.get("centroid"),
            "median_rgb": obj.get("median_rgb"),
            "score": obj.get("ownership_score"),
            "cues": obj.get("ownership_cues"),
            "garment_overlap_px": int((m & garment).sum()),
            "garment_overlap_frac": round(float((m & garment).sum()) / max(1, int(m.sum())), 4),
            "in_bow_roi_px": int((m & roi).sum()),
        })
    comps.sort(key=lambda c: -c["area"])

    overlap_analysis = {
        "expE_accessory_in_garment_px": int((E & garment).sum()),
        "accepted_components": len(comps),
        "components_with_any_garment_overlap": sum(1 for c in comps if c["garment_overlap_px"] > 0),
        "max_component_garment_overlap_frac": max((c["garment_overlap_frac"] for c in comps), default=0.0),
        "candidates_inside_garment_px": int((cand & garment).sum()),
        "rejected_inside_garment_px": int((rej & garment).sum()),
        "interpretation_hint": (
            "If candidates_inside_garment_px is large but no accepted component "
            "retains garment pixels, ownership is effectively vetoing on semantic "
            "garment membership rather than measuring ownership independently."
        ),
    }

    report: Dict[str, Any] = {
        "source": str(SRC),
        "legacy_accessory_px": int(L.sum()),
        "expE_accessory_px": int(E.sum()),
        "reduction_px": int(L.sum()) - int(E.sum()),
        "intersection_px": int(both.sum()),
        "legacy_only_px": int(legacy_only.sum()),
        "expE_only_px": int(exp_only.sum()),
        "removal_classification": classes,
        "bow_roi_accounting": bow,
        "garment_overlap_analysis": overlap_analysis,
        "top_components": comps[:12],
        "note": (
            "BOW_ROI is a coarse rectangle read off the verified photograph, used "
            "only to label evidence for human review. It is NOT ground truth and "
            "is never supplied to inference."
        ),
    }
    (OUT / "removal_audit.json").write_text(json.dumps(report, indent=2, default=str),
                                            encoding="utf-8")

    print("\n=== §4 REMOVAL AUDIT ===")
    print(f"legacy {int(L.sum())} px -> Config E {int(E.sum())} px "
          f"(reduction {report['reduction_px']} px)")
    print(f"  intersection       {int(both.sum())}")
    print(f"  legacy-only REMOVED{int(legacy_only.sum()):>8}")
    print(f"  Config-E-only ADDED{int(exp_only.sum()):>8}")
    print("\n  removed pixels became:")
    for k, v in classes.items():
        print(f"    {k:<36}{v:>8}")

    print("\n=== BOW ROI (labelled for review, not ground truth) ===")
    for k, v in bow.items():
        print(f"  {k:<32}{v}")

    print("\n=== §5 ZERO-OVERLAP ANALYSIS ===")
    for k, v in overlap_analysis.items():
        if k != "interpretation_hint":
            print(f"  {k:<40}{v}")

    print("\n=== accepted components ===")
    for c in comps[:8]:
        print(f"  area={c['area']:>6} rgb={c['median_rgb']} score={c['score']} "
              f"garment={c['garment_overlap_frac']:.2f} in_bow_roi={c['in_bow_roi_px']}")
    print(f"\nWrote {OUT / 'removal_audit.json'}")


if __name__ == "__main__":
    main()
