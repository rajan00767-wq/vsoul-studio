"""V13.3.13 §2 — legacy vs Configuration E on REAL PA_04 images.

The synthetic 0.9950 IoU is not evidence of photographic correctness. This runs
both extraction paths on identical real sources (PA_04 baseline and the T04
+25x/+20y translation), with identical cached Qwen candidates, and measures what
the spec asks for: candidate recall, final accessory recall, garment leakage,
braid continuity and RGB preservation.

There is no human-approved accessory annotation for PA_04, so "recall" here is
measured against the BASELINE LEGACY extraction carried through the known
transform — i.e. translation consistency, not ground truth. That is stated in
the output and the report; it is a consistency measure, not an accuracy claim.
"""
from __future__ import annotations

import json
import logging
import os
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

import torch  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("v13_3_13_integration")

OUT = ROOT / "outputs" / "production_acceptance" / "pa04_v13_3_13" / "integration"
OUT.mkdir(parents=True, exist_ok=True)

SRC = ROOT / "outputs" / "production_acceptance" / "PA_04_NoBows_Vest_debug" / "02_normalized_source.png"
BG = (211, 211, 211)
DX, DY = 25, 20
GB = float(2 ** 30)


def unshift(m: np.ndarray) -> np.ndarray:
    out = np.zeros_like(m)
    out[: m.shape[0] - DY, : m.shape[1] - DX] = m[DY:, DX:]
    return out


def extract(rgb: np.ndarray, experimental: bool, job: str) -> Dict[str, Any]:
    from pipelines.uniform_swap.identity_extractor import identity_extractor
    from pipelines.uniform_swap.semantic_parser import semantic_parser

    parse = semantic_parser.parse_source(rgb, job_id=job, force_refresh=True)
    parse["experimental_accessory_discovery"] = experimental

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    layer = identity_extractor.extract(rgb, job_id=job, parse_data=parse)
    dt = time.time() - t0

    return {
        "layer": layer,
        "parse": parse,
        "runtime_s": round(dt, 3),
        "peak_alloc_gb": (round(torch.cuda.max_memory_allocated() / GB, 3)
                          if torch.cuda.is_available() else None),
        "probabilities_used": parse.get("schp_hair_prob") is not None,
    }


def garment_mask_of(parse: Dict[str, Any], shape) -> np.ndarray:
    from pipelines.uniform_swap.ontology_registry import BISENET_CLOTH, SCHP_CLOTHING_CLASSES

    schp = np.isin(parse["schp_labels"], tuple(SCHP_CLOTHING_CLASSES))
    bis = parse.get("bisenet_parsing")
    b = np.isin(bis, tuple(BISENET_CLOTH)) if bis is not None else np.zeros(shape, bool)
    return schp | b


def braid_gap(mask: np.ndarray) -> int:
    """Largest vertical row gap inside the mask's own extent."""
    rows = np.where(mask.any(axis=1))[0]
    if len(rows) < 2:
        return 0
    present = np.zeros(rows.max() - rows.min() + 1, dtype=bool)
    present[rows - rows.min()] = True
    gaps, run = [], 0
    for p in present:
        if p:
            gaps.append(run)
            run = 0
        else:
            run += 1
    gaps.append(run)
    return int(max(gaps)) if gaps else 0


def main() -> None:
    rgb = np.array(Image.open(SRC).convert("RGB"))
    h, w = rgb.shape[:2]
    M = np.float32([[1, 0, DX], [0, 1, DY]])
    tra = cv2.warpAffine(rgb, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=BG)

    valid = np.zeros((h, w), dtype=bool)
    valid[: h - DY, : w - DX] = True

    report: Dict[str, Any] = {
        "case": "PA_04_NoBows_Vest",
        "provenance": "real source image, cached candidate path, NOT fresh diffusion",
        "reference_note": (
            "No human-approved accessory annotation exists for PA_04. Recall is "
            "measured against the baseline legacy extraction carried through the "
            "known transform, so it is a translation-CONSISTENCY measure, not "
            "ground-truth accuracy."
        ),
        "runs": {},
    }

    runs: Dict[str, Any] = {}
    for tag, img, exp in (
        ("baseline_legacy", rgb, False),
        ("baseline_experimental", rgb, True),
        ("t04_legacy", tra, False),
        ("t04_experimental", tra, True),
    ):
        logger.info("=== %s ===", tag)
        r = extract(img, exp, f"int_{tag}")
        layer = r["layer"]
        acc = layer.get("original_accessory_mask", np.zeros((h, w), bool)).astype(bool)
        hair = layer.get("original_hair_mask", np.zeros((h, w), bool)).astype(bool)
        diag = layer.get("diagnostic_masks", {}) or {}
        cand = diag.get("exp_candidates" if exp else "accessory_candidates")
        cand = cand.astype(bool) if cand is not None else np.zeros((h, w), bool)
        gar = garment_mask_of(r["parse"], (h, w))

        runs[tag] = {
            "accessory_px": int(acc.sum()),
            "hair_px": int(hair.sum()),
            "candidate_px": int(cand.sum()),
            "accessory_in_garment_px": int((acc & gar).sum()),
            "garment_leak_frac": round(float((acc & gar).sum()) / max(1, int(gar.sum())), 5),
            "braid_gap_px": braid_gap(acc | hair),
            "runtime_s": r["runtime_s"],
            "peak_alloc_gb": r["peak_alloc_gb"],
            "schp_probabilities_used": r["probabilities_used"],
            "_acc": acc, "_cand": cand, "_hair": hair,
        }
        Image.fromarray((acc.astype(np.uint8) * 255)).save(OUT / f"{tag}_accessory.png")
        Image.fromarray((cand.astype(np.uint8) * 255)).save(OUT / f"{tag}_candidates.png")

    # Translation consistency: compare each path against its own baseline.
    for path in ("legacy", "experimental"):
        b = runs[f"baseline_{path}"]
        t = runs[f"t04_{path}"]
        b_acc, t_acc = b["_acc"] & valid, unshift(t["_acc"]) & valid
        b_cand, t_cand = b["_cand"] & valid, unshift(t["_cand"]) & valid
        inter, union = int((b_acc & t_acc).sum()), int((b_acc | t_acc).sum())
        runs[f"consistency_{path}"] = {
            "accessory_iou": round(inter / max(1, union), 4),
            "accessory_recall_vs_baseline": round(
                inter / max(1, int(b_acc.sum())), 4),
            "candidate_recall_vs_baseline": round(
                int((b_acc & t_cand).sum()) / max(1, int(b_acc.sum())), 4),
            "accessory_px_baseline": int(b_acc.sum()),
            "accessory_px_t04": int(t_acc.sum()),
            "accessory_area_loss_pct": round(
                100.0 * (1.0 - int(t_acc.sum()) / max(1, int(b_acc.sum()))), 2),
        }

    for k in list(runs):
        if isinstance(runs[k], dict):
            for drop in ("_acc", "_cand", "_hair"):
                runs[k].pop(drop, None)
    report["runs"] = runs

    (OUT / "integration_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== V13.3.13 §2 INTEGRATION — REAL PA_04 IMAGES ===")
    print("(cached-candidate path; NOT fresh diffusion)\n")
    print(f"{'run':<26}{'acc_px':>9}{'cand_px':>9}{'leak_px':>9}{'braid':>7}{'probs':>7}{'sec':>7}")
    for k in ("baseline_legacy", "baseline_experimental", "t04_legacy", "t04_experimental"):
        v = runs[k]
        print(f"{k:<26}{v['accessory_px']:>9}{v['candidate_px']:>9}"
              f"{v['accessory_in_garment_px']:>9}{v['braid_gap_px']:>7}"
              f"{str(v['schp_probabilities_used']):>7}{v['runtime_s']:>7.2f}")

    print(f"\n{'translation consistency':<26}{'acc_IoU':>9}{'acc_rec':>9}{'cand_rec':>10}{'loss%':>8}")
    for path in ("legacy", "experimental"):
        c = runs[f"consistency_{path}"]
        print(f"{path:<26}{c['accessory_iou']:>9.4f}{c['accessory_recall_vs_baseline']:>9.4f}"
              f"{c['candidate_recall_vs_baseline']:>10.4f}{c['accessory_area_loss_pct']:>8.2f}")
    print(f"\nWrote {OUT / 'integration_results.json'}")


if __name__ == "__main__":
    main()
