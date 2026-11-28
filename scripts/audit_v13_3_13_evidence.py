"""V13.3.13 §2 + §3/§6 prerequisite audit.

Two questions must be answered with measurements before the accessory redesign:

  §2  Recompute the "95.7% of lost pixels never became candidates" attribution
      using the CORRECT BiSeNet class mapping (17, not 13) and the SHARED VALID
      DOMAIN. The spec explicitly forbids assuming the old number still holds.

  §3/§6  Establish what semantic probability evidence actually exists. The spec
      forbids inventing confidence scores from hard labels, so this must be
      verified rather than assumed.

Writes outputs/production_acceptance/pa04_v13_3_13/evidence_audit.json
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
logger = logging.getLogger("v13_3_13_evidence")

OUT = ROOT / "outputs" / "production_acceptance" / "pa04_v13_3_13"
OUT.mkdir(parents=True, exist_ok=True)

SRC = ROOT / "outputs" / "production_acceptance" / "PA_04_NoBows_Vest_debug" / "02_normalized_source.png"
BG = (211, 211, 211)
DX, DY = 25, 20
SCHP_HAIR = 2
BISENET_HAIR = 17


def unshift(m: np.ndarray) -> np.ndarray:
    out = np.zeros_like(m)
    out[: m.shape[0] - DY, : m.shape[1] - DX] = m[DY:, DX:]
    return out


def audit_probability_availability(rgb: np.ndarray) -> Dict[str, Any]:
    """What confidence evidence is genuinely available from each model?"""
    rep: Dict[str, Any] = {}

    # --- SCHP ---
    from pipelines.schp_service import parse as parse_schp

    # As the pipeline currently calls it (semantic_parser.parse_source).
    as_called = parse_schp(rgb, return_probabilities=True, use_cache=False)
    rep["schp_as_currently_called"] = {
        "keys": sorted(k for k in as_called if not k.startswith("_")),
        "has_full_probabilities": as_called.get("probabilities") is not None,
        "has_hair_prob": as_called.get("hair_prob") is not None,
        "has_clothing_prob": as_called.get("clothing_prob") is not None,
    }
    # With all classes requested.
    full = parse_schp(rgb, return_probabilities=True, return_all_classes=True, use_cache=False)
    probs = full.get("probabilities")
    rep["schp_with_all_classes"] = {
        "has_full_probabilities": probs is not None,
        "shape": list(probs.shape) if probs is not None else None,
        "dtype": str(probs.dtype) if probs is not None else None,
        "is_true_softmax": (
            bool(abs(float(probs.sum(axis=0).mean()) - 1.0) < 0.01) if probs is not None else None
        ),
    }
    if probs is not None:
        hp = probs[SCHP_HAIR]
        rep["schp_hair_prob_stats"] = {
            "min": round(float(hp.min()), 4),
            "max": round(float(hp.max()), 4),
            "frac_gt_0.9": round(float((hp > 0.9).mean()), 4),
            "frac_in_0.1_0.9_uncertain": round(float(((hp > 0.1) & (hp < 0.9)).mean()), 4),
        }

    # --- BiSeNet ---
    # The pipeline argmaxes inside deduct_neck_and_shoulders_bisenet and returns
    # only hard labels. Check whether raw logits are reachable at all.
    try:
        from pipelines.qwen_edit_pipeline import QwenEditPipeline

        h, w = rgb.shape[:2]
        res = QwenEditPipeline.deduct_neck_and_shoulders_bisenet(
            Image.fromarray(rgb), face_bbox=(w * 0.25, h * 0.15, w * 0.75, h * 0.55)
        )
        rep["bisenet_returned_keys"] = sorted(
            k for k, v in res.items() if not isinstance(v, (np.ndarray,)) or True
        )
        rep["bisenet_exposes_probabilities"] = any(
            k in res for k in ("probabilities", "probs", "logits", "hair_prob")
        )
    except Exception as e:  # noqa: BLE001
        rep["bisenet_error"] = f"{type(e).__name__}: {e}"

    # --- BiRefNet ---
    from pipelines.birefnet_service import extract_matte

    alpha = extract_matte(Image.fromarray(rgb))
    rep["birefnet_alpha"] = {
        "dtype": str(alpha.dtype),
        "min": int(alpha.min()),
        "max": int(alpha.max()),
        "frac_soft_1_254": round(float(((alpha > 0) & (alpha < 255)).mean()), 4),
        "note": "continuous matte; foreground support only, NOT accessory ownership",
    }
    return rep


def recompute_attribution(rgb: np.ndarray) -> Dict[str, Any]:
    """§2: redo the upstream-vs-downstream loss split, correctly this time."""
    from pipelines.uniform_swap.identity_extractor import identity_extractor
    from pipelines.uniform_swap.semantic_parser import semantic_parser

    h, w = rgb.shape[:2]
    M = np.float32([[1, 0, DX], [0, 1, DY]])
    tra = cv2.warpAffine(rgb, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=BG)

    p_b = semantic_parser.parse_source(rgb, job_id="ev_base", force_refresh=True)
    id_b = identity_extractor.extract(rgb, job_id="ev_base", parse_data=p_b)
    p_t = semantic_parser.parse_source(tra, job_id="ev_tra", force_refresh=True)
    id_t = identity_extractor.extract(tra, job_id="ev_tra", parse_data=p_t)

    # Shared valid domain: the overlap after undoing the shift.
    valid = np.zeros((h, w), dtype=bool)
    valid[: h - DY, : w - DX] = True

    d_b = id_b.get("diagnostic_masks", {}) or {}
    d_t = id_t.get("diagnostic_masks", {}) or {}

    def grab(d: Dict[str, Any], key: str) -> np.ndarray:
        v = d.get(key)
        if v is None:
            return np.zeros((h, w), dtype=bool)
        return v.astype(bool) if v.dtype != bool else v

    acc_b = id_b.get("original_accessory_mask", np.zeros((h, w), bool)).astype(bool)
    acc_t = unshift(id_t.get("original_accessory_mask", np.zeros((h, w), bool)).astype(bool))
    cand_b = grab(d_b, "accessory_candidates")
    cand_t = unshift(grab(d_t, "accessory_candidates"))

    lost = acc_b & ~acc_t & valid
    never_cand = lost & ~cand_t
    was_cand = lost & cand_t
    n_lost = int(lost.sum())

    res: Dict[str, Any] = {
        "valid_domain_px": int(valid.sum()),
        "accessory_baseline_px": int((acc_b & valid).sum()),
        "accessory_translated_px": int((acc_t & valid).sum()),
        "accessory_lost_px": n_lost,
        "lost_never_candidate_px": int(never_cand.sum()),
        "lost_was_candidate_px": int(was_cand.sum()),
        "pct_never_candidate": round(100.0 * never_cand.sum() / max(1, n_lost), 1),
        "pct_was_candidate": round(100.0 * was_cand.sum() / max(1, n_lost), 1),
        "candidate_recall_baseline": round(
            float((acc_b & cand_b & valid).sum()) / max(1, int((acc_b & valid).sum())), 4
        ),
        "candidate_recall_translated": round(
            float((acc_b & cand_t & valid).sum()) / max(1, int((acc_b & valid).sum())), 4
        ),
    }

    # Correct-class hair IoU inside the shared valid domain.
    for name, key, cls in (
        ("schp_hair", "schp_labels", SCHP_HAIR),
        ("bisenet_hair", "bisenet_parsing", BISENET_HAIR),
    ):
        mb = p_b.get(key)
        mt = p_t.get(key)
        if mb is None or mt is None:
            res[f"{name}_iou"] = None
            continue
        a = (mb == cls) & valid
        b = unshift(mt == cls) & valid
        union = int((a | b).sum())
        res[f"{name}_iou"] = round(float((a & b).sum()) / union, 4) if union else 1.0
        res[f"{name}_px"] = [int(a.sum()), int(b.sum())]

    # Overlays for the report.
    def ov(a: np.ndarray, b: np.ndarray, path: Path) -> None:
        vis = (rgb * 0.4).astype(np.uint8)
        vis[..., 0] = np.maximum(vis[..., 0], (a & ~b) * 255)
        vis[..., 1] = np.maximum(vis[..., 1], (b & ~a) * 255)
        bo = a & b
        vis[..., 0] = np.maximum(vis[..., 0], bo * 220)
        vis[..., 1] = np.maximum(vis[..., 1], bo * 220)
        Image.fromarray(vis).save(path)

    ov(acc_b & valid, acc_t & valid, OUT / "attribution_accessory_base_vs_translated.png")
    ov(cand_b & valid, cand_t & valid, OUT / "attribution_candidates_base_vs_translated.png")
    Image.fromarray((never_cand * 255).astype(np.uint8)).save(
        OUT / "attribution_lost_never_candidate.png"
    )
    return res


def main() -> None:
    rgb = np.array(Image.open(SRC).convert("RGB"))
    report: Dict[str, Any] = {
        "case": "PA_04_NoBows_Vest",
        "transform": {"dx": DX, "dy": DY},
        "class_mapping": {"schp_hair": SCHP_HAIR, "bisenet_hair": BISENET_HAIR},
    }
    logger.info("Auditing probability-map availability...")
    report["probability_availability"] = audit_probability_availability(rgb)
    logger.info("Recomputing §2 attribution with correct classes + shared valid domain...")
    report["attribution_recomputed"] = recompute_attribution(rgb)

    (OUT / "evidence_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    a = report["attribution_recomputed"]
    print("\n=== V13.3.13 §2 RECOMPUTED ATTRIBUTION (correct classes, shared valid domain) ===")
    print(f"accessory baseline      : {a['accessory_baseline_px']} px")
    print(f"accessory translated    : {a['accessory_translated_px']} px")
    print(f"accessory lost          : {a['accessory_lost_px']} px")
    print(f"  never a candidate     : {a['lost_never_candidate_px']} px  ({a['pct_never_candidate']}%)")
    print(f"  was candidate, dropped: {a['lost_was_candidate_px']} px  ({a['pct_was_candidate']}%)")
    print(f"candidate recall base   : {a['candidate_recall_baseline']}")
    print(f"candidate recall transl : {a['candidate_recall_translated']}")
    print(f"schp_hair IoU           : {a.get('schp_hair_iou')}  px={a.get('schp_hair_px')}")
    print(f"bisenet_hair IoU        : {a.get('bisenet_hair_iou')}  px={a.get('bisenet_hair_px')}")

    p = report["probability_availability"]
    print("\n=== §3/§6 PROBABILITY EVIDENCE AVAILABILITY ===")
    print(f"SCHP as currently called : {p['schp_as_currently_called']}")
    print(f"SCHP with all classes    : {p['schp_with_all_classes']}")
    print(f"SCHP hair prob stats     : {p.get('schp_hair_prob_stats')}")
    print(f"BiSeNet exposes probs    : {p.get('bisenet_exposes_probabilities')}")
    print(f"BiRefNet alpha           : {p['birefnet_alpha']}")
    print(f"\nWrote {OUT / 'evidence_audit.json'}")


if __name__ == "__main__":
    main()
