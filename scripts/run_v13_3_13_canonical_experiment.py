"""V13.3.13 §1-2 — isolated canonical segmentation experiment.

Measures whether canonical normalization actually makes the REAL segmentation
networks translation-equivariant. Synthetic matrix algebra cannot answer this;
only running BiSeNet / SCHP / BiRefNet can.

Configurations compared (V13.3.13 §2):

  A  current V13.3.12 segmentation — networks see the raw framing
  B  canonical normalization      — networks see the canonical frame
  C  canonical + limited TTA      — only evaluated if B misses the 0.98 target
  D  SAM 2 Tiny refinement        — only if necessary; not attempted here

Protocol: take the PA_04 normalized source, apply a pure +25x/+20y translation
(the T04 transform), segment both framings under each configuration, undo the
shift, and measure IoU inside the SHARED VALID DOMAIN only. A perfectly
equivariant segmenter scores 1.0; the V13.3.12 baseline measured 0.9081
(BiSeNet) and 0.9268 (SCHP).

Writes outputs/production_acceptance/pa04_v13_3_13/canonical_experiment.json
plus before/after overlays.
"""
from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import transformers.utils.import_utils as _tiu  # noqa: E402

_tiu.is_kernels_available = lambda *a, **k: False

import torch  # noqa: E402

from pipelines.uniform_swap.canonical_frame import (  # noqa: E402
    CANONICAL_SIZE,
    build_canonical_frame,
    canonical_valid_domain,
    warp_mask_to_source,
    warp_rgb_to_canonical,
)
from pipelines.uniform_swap.semantic_parser import semantic_parser  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("v13_3_13_canonical")

OUT = ROOT / "outputs" / "production_acceptance" / "pa04_v13_3_13"
OUT.mkdir(parents=True, exist_ok=True)

SRC_PATH = (
    ROOT / "outputs" / "production_acceptance" / "PA_04_NoBows_Vest_debug" / "02_normalized_source.png"
)
BG = (211, 211, 211)
DX, DY = 25, 20
IOU_TARGET = 0.98
GB = float(2 ** 30)

# SCHP LIP-20 hair class, and the BiSeNet CelebAMask-HQ hair classes, as already
# used elsewhere in the pipeline.
SCHP_HAIR = 2
BISENET_HAIR = 17


def iou(a: np.ndarray, b: np.ndarray, valid: np.ndarray) -> float:
    a, b = a & valid, b & valid
    union = int((a | b).sum())
    return float((a & b).sum()) / union if union else 1.0


def unshift(m: np.ndarray) -> np.ndarray:
    """Undo the +DX/+DY translation so masks compare in baseline coordinates."""
    out = np.zeros_like(m)
    out[: m.shape[0] - DY, : m.shape[1] - DX] = m[DY:, DX:]
    return out


def face_metrics(rgb: np.ndarray) -> Tuple[Tuple[float, float], float]:
    """Face centre and height via the same InsightFace path the pipeline uses."""
    from pipelines.photo_restoration import _get_insight_app

    app = _get_insight_app()
    faces = app.get(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not faces:
        raise RuntimeError("no face detected; canonical frame needs landmarks")
    f = max(faces, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
    b = f.bbox.astype(float)
    return ((float(b[0] + b[2]) * 0.5, float(b[1] + b[3]) * 0.5), float(b[3] - b[1]))


def extract_hair(parse: Dict[str, Any]) -> Dict[str, np.ndarray]:
    """Pull the hair masks and person alpha out of a parse result."""
    schp_hair = parse["schp_labels"] == SCHP_HAIR
    bis = parse.get("bisenet_parsing")
    if bis is not None:
        # BiSeNet hair is class 17 in this pipeline's CelebAMask-HQ mapping, as
        # used by identity_extractor (`bisenet_parsing == 17`). Class 13 is a
        # different structure entirely and yielded ~2.8k px instead of ~125k.
        bisenet_hair = bis == BISENET_HAIR
    else:
        bisenet_hair = np.zeros_like(schp_hair)
    alpha = parse.get("birefnet_alpha")
    return {
        "schp_hair": schp_hair,
        "bisenet_hair": bisenet_hair,
        "person_alpha": (alpha > 80) if alpha is not None else np.zeros_like(schp_hair),
    }


def person_extent(rgb: np.ndarray) -> Tuple[int, int, int, int]:
    """Bounding box of non-background content, so nothing genuine is cropped."""
    d = np.abs(rgb.astype(np.int32) - np.array(BG, dtype=np.int32)).max(axis=2)
    fg = d > 12
    ys, xs = np.where(fg)
    if len(xs) == 0:
        h, w = rgb.shape[:2]
        return (0, 0, w - 1, h - 1)
    return (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))


def config_a(base: np.ndarray, tra: np.ndarray) -> Dict[str, Any]:
    """Current V13.3.12 behaviour: segment the raw framings directly."""
    t0 = time.time()
    p_base = semantic_parser.parse_source(base, job_id="c13_a_base", force_refresh=True)
    p_tra = semantic_parser.parse_source(tra, job_id="c13_a_tra", force_refresh=True)
    dt = time.time() - t0

    m_base, m_tra = extract_hair(p_base), extract_hair(p_tra)
    h, w = base.shape[:2]
    valid = np.zeros((h, w), dtype=bool)
    valid[: h - DY, : w - DX] = True  # shared domain after unshifting

    res: Dict[str, Any] = {
        "config": "A_current_v13_3_12",
        "runtime_seconds": round(dt, 2),
        "ious": {},
        "ious_canonical_space": {},
        "pixels": {},
        "masks": {},
        "coverage_complete": True,  # no reframing applied, so nothing can be cropped
    }
    for k in ("schp_hair", "bisenet_hair", "person_alpha"):
        b, t = m_base[k], unshift(m_tra[k])
        res["ious"][k] = round(iou(b, t, valid), 4)
        res["ious_canonical_space"][k] = None  # not applicable: no canonical frame
        res["pixels"][k] = [int(b.sum()), int(t.sum())]
        res["masks"][k] = (b, t)
    return res


def config_b(
    base: np.ndarray, tra: np.ndarray, normalize_scale: bool = False, tag: str = "B_canonical"
) -> Dict[str, Any]:
    """Canonical normalization: segment in the canonical frame, map masks back.

    `normalize_scale=False` canonicalizes translation only (integer-pixel shift,
    no resampling). `True` also normalizes face size, which the first run of this
    experiment measured to be harmful — kept as an explicit comparison arm.
    """
    t0 = time.time()
    fc_b, fh_b = face_metrics(base)
    fc_t, fh_t = face_metrics(tra)
    ext_b, ext_t = person_extent(base), person_extent(tra)

    # Translation-only canonicalization keeps scale at 1.0, so the canonical
    # frame must be large enough to hold the subject after re-centring. Pad the
    # source size; a frame equal to the source could clip a shifted subject.
    sh, sw = base.shape[:2]
    canon = CANONICAL_SIZE if normalize_scale else (sw + 2 * 64, sh + 2 * 64)

    fr_b = build_canonical_frame(
        base.shape[1::-1], fc_b, fh_b, person_extent=ext_b,
        canonical_size=canon, normalize_scale=normalize_scale,
    )
    fr_t = build_canonical_frame(
        tra.shape[1::-1], fc_t, fh_t, person_extent=ext_t,
        canonical_size=canon, normalize_scale=normalize_scale,
    )

    c_base = warp_rgb_to_canonical(base, fr_b, BG)
    c_tra = warp_rgb_to_canonical(tra, fr_t, BG)
    Image.fromarray(c_base).save(OUT / f"canonical_input_baseline_{tag}.png")
    Image.fromarray(c_tra).save(OUT / f"canonical_input_translated_{tag}.png")

    p_base = semantic_parser.parse_source(c_base, job_id=f"c13_{tag}_base", force_refresh=True)
    p_tra = semantic_parser.parse_source(c_tra, job_id=f"c13_{tag}_tra", force_refresh=True)
    dt = time.time() - t0

    cm_base, cm_tra = extract_hair(p_base), extract_hair(p_tra)
    cv_base, cv_tra = canonical_valid_domain(fr_b), canonical_valid_domain(fr_t)

    h, w = base.shape[:2]
    src_valid = np.zeros((h, w), dtype=bool)
    src_valid[: h - DY, : w - DX] = True
    # Only compare where BOTH canonical frames sampled real source pixels.
    src_valid &= warp_mask_to_source(cv_base, fr_b)
    src_valid &= unshift(warp_mask_to_source(cv_tra, fr_t))

    res: Dict[str, Any] = {
        "config": tag,
        "normalize_scale": bool(normalize_scale),
        "runtime_seconds": round(dt, 2),
        "ious": {},
        "ious_canonical_space": {},
        "pixels": {},
        "masks": {},
        "frame_baseline": fr_b.to_dict(),
        "frame_translated": fr_t.to_dict(),
        "coverage_complete": bool(fr_b.coverage_complete and fr_t.coverage_complete),
    }
    both_canon = cv_base & cv_tra
    for k in ("schp_hair", "bisenet_hair", "person_alpha"):
        # Measured directly in canonical space: the networks' own agreement.
        res["ious_canonical_space"][k] = round(iou(cm_base[k], cm_tra[k], both_canon), 4)
        # And after mapping back to source, which is what the pipeline consumes.
        b = warp_mask_to_source(cm_base[k], fr_b)
        t = unshift(warp_mask_to_source(cm_tra[k], fr_t))
        res["ious"][k] = round(iou(b, t, src_valid), 4)
        res["pixels"][k] = [int(b.sum()), int(t.sum())]
        res["masks"][k] = (b, t)
    return res


def overlay(base_rgb: np.ndarray, a: np.ndarray, b: np.ndarray, path: Path, title: str) -> None:
    """Red = baseline only, green = translated only, yellow = agreement."""
    vis = (base_rgb * 0.45).astype(np.uint8)
    vis[..., 0] = np.maximum(vis[..., 0], (a & ~b) * 255)
    vis[..., 1] = np.maximum(vis[..., 1], (b & ~a) * 255)
    both = a & b
    vis[..., 0] = np.maximum(vis[..., 0], both * 230)
    vis[..., 1] = np.maximum(vis[..., 1], both * 230)
    img = Image.fromarray(vis)
    from PIL import ImageDraw

    ImageDraw.Draw(img).text((8, 8), title, fill=(255, 255, 255))
    img.save(path)


def main() -> None:
    if not SRC_PATH.exists():
        raise SystemExit(f"missing source: {SRC_PATH}")
    base = np.array(Image.open(SRC_PATH).convert("RGB"))
    h, w = base.shape[:2]
    M = np.float32([[1, 0, DX], [0, 1, DY]])
    tra = cv2.warpAffine(base, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=BG)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    results: Dict[str, Any] = {
        "case": "PA_04_NoBows_Vest",
        "transform": {"type": "pure_translation", "dx": DX, "dy": DY},
        "iou_target": IOU_TARGET,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "configs": [],
    }

    arms = [
        ("A_current_v13_3_12", lambda: config_a(base, tra)),
        ("B_canonical_translation_only", lambda: config_b(
            base, tra, normalize_scale=False, tag="B_canonical_translation_only")),
        ("B2_canonical_scale_normalized", lambda: config_b(
            base, tra, normalize_scale=True, tag="B2_canonical_scale_normalized")),
    ]
    for _name, fn in arms:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        r = fn()
        masks = r.pop("masks")
        if torch.cuda.is_available():
            r["peak_torch_allocated_gb"] = round(torch.cuda.max_memory_allocated() / GB, 3)
        tag = r["config"]
        for k, (mb, mt) in masks.items():
            overlay(base, mb, mt, OUT / f"overlay_{tag}_{k}.png",
                    f"{tag} {k} IoU={r['ious'][k]}")
        results["configs"].append(r)
        logger.info("%s IoUs: %s", tag, r["ious"])

    by = {c["config"]: c for c in results["configs"]}
    a = by["A_current_v13_3_12"]
    b = by["B_canonical_translation_only"]
    b2 = by["B2_canonical_scale_normalized"]
    results["comparison"] = {
        k: {
            "A": a["ious"][k],
            "B_translation_only": b["ious"][k],
            "B_in_canonical_space": b["ious_canonical_space"][k],
            "B2_scale_normalized": b2["ious"][k],
            "delta_B_vs_A": round(b["ious"][k] - a["ious"][k], 4),
            "delta_B2_vs_A": round(b2["ious"][k] - a["ious"][k], 4),
            "best": max(
                (("A", a["ious"][k]), ("B", b["ious"][k]), ("B2", b2["ious"][k])),
                key=lambda t: t[1],
            )[0],
            "meets_target": b["ious"][k] >= IOU_TARGET,
        }
        for k in a["ious"]
    }
    results["b_meets_target"] = all(v["meets_target"] for v in results["comparison"].values())
    results["c_tta_required"] = not results["b_meets_target"]
    results["incremental_runtime_seconds"] = round(
        b["runtime_seconds"] - a["runtime_seconds"], 2
    )

    (OUT / "canonical_experiment.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )

    print("\n=== V13.3.13 CANONICAL SEGMENTATION EXPERIMENT ===")
    print(f"transform: pure translation +{DX}x/+{DY}y | target IoU >= {IOU_TARGET}\n")
    print(f"{'mask':<16}{'A current':>11}{'B trans-only':>14}{'B in-canon':>12}"
          f"{'B2 scaled':>11}{'dB':>9}{'dB2':>9}  best  target")
    for k, v in results["comparison"].items():
        print(f"{k:<16}{v['A']:>11.4f}{v['B_translation_only']:>14.4f}"
              f"{v['B_in_canonical_space']:>12.4f}{v['B2_scale_normalized']:>11.4f}"
              f"{v['delta_B_vs_A']:>+9.4f}{v['delta_B2_vs_A']:>+9.4f}"
              f"  {v['best']:<5} {'PASS' if v['meets_target'] else 'FAIL'}")
    print(f"\nB meets >= {IOU_TARGET} on all masks: {results['b_meets_target']}")
    print(f"config C (TTA) required: {results['c_tta_required']}")
    print(f"incremental runtime B vs A: {results['incremental_runtime_seconds']:+} s")
    print(f"canonical coverage complete (nothing cropped): {b['coverage_complete']}")
    print(f"\nWrote {OUT / 'canonical_experiment.json'}")


if __name__ == "__main__":
    main()
