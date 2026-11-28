"""V13.3.13 §5 — evaluation-only provisional annotations for PA_04.

EVALUATION ONLY. These masks are never supplied to inference. They exist so
that bow-versus-dress ownership can be measured against something other than
the algorithm's own output.

Derivation (§5: "directly from the original photograph", not from predictions):
every region is grown from seeds I placed by VISUALLY INSPECTING the source
photograph at native resolution, using only source-image colour and texture
statistics. No SCHP, BiSeNet, BiRefNet, legacy or Configuration H mask is read
by this script — it imports no pipeline module at all.

What inspection established, and what the separation rests on:
  BOW   dense, saturated multicolour print (magenta/blue/yellow), a visible
        knot, high local colour variance
  DRESS pale white ground with SPARSE pink florals, low mean saturation
  BRAID near-black, very low saturation and luminance
Bow and dress share a pink palette, so saturation DENSITY and local variance —
not hue — carry the separation.

Seeds are the only hand-placed input; extents come from the image.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "production_acceptance" / "pa04_v13_3_13" / "annotations"
MASKS = OUT / "masks"
CROPS = OUT / "crops"
for d in (OUT, MASKS, CROPS):
    d.mkdir(parents=True, exist_ok=True)

SRC_NORM = (ROOT / "outputs" / "production_acceptance" / "PA_04_NoBows_Vest_debug"
            / "02_normalized_source.png")
SRC_ORIG = ROOT / "test_dataset" / "test_images" / "T016-T020" / "no_bows.png"

# Seeds placed by visual inspection of the source photograph (normalized
# 800x1024 coordinates). Each is a point I confirmed by eye in the zoom crops.
SEEDS: Dict[str, List[Tuple[int, int]]] = {
    "bow_knot":        [(628, 826), (635, 818)],
    "bow_loops":       [(596, 800), (668, 806), (600, 860), (666, 855)],
    "ribbon_tails":    [(585, 880), (655, 878)],
    "braid_upper":     [(600, 640), (612, 700), (585, 580)],
    "braid_lower":     [(640, 930), (655, 980), (628, 900)],
    "scalp_hair":      [(400, 160), (300, 220), (500, 200)],
    "original_dress":  [(300, 880), (250, 950), (430, 980), (730, 900), (180, 820),
                        (220, 790), (480, 930), (700, 980), (140, 900), (360, 1000)],
    "exposed_skin":    [(400, 620), (350, 660), (470, 640), (400, 560), (330, 600),
                        (460, 580), (400, 690), (300, 500), (500, 500)],
    "background":      [(40, 100), (760, 120), (30, 950), (770, 950), (40, 500),
                        (765, 500), (400, 30), (120, 60), (680, 60)],
}

LABEL_COLOURS: Dict[str, Tuple[int, int, int]] = {
    "bow_knot":       (255, 0, 160),
    "bow_loops":      (255, 90, 200),
    "ribbon_tails":   (255, 170, 220),
    "braid_upper":    (0, 120, 255),
    "braid_lower":    (0, 200, 255),
    "scalp_hair":     (0, 70, 180),
    "original_dress": (255, 215, 0),
    "exposed_skin":   (0, 220, 120),
    "background":     (90, 90, 90),
    "ambiguous":      (255, 60, 60),
}


def feature_stack(rgb: np.ndarray) -> Dict[str, np.ndarray]:
    """Source-image features only. No model output anywhere."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    S = hsv[:, :, 1].astype(np.float32)
    V = hsv[:, :, 2].astype(np.float32)
    # Local saturation density: the bow is densely saturated, the dress is a
    # pale ground with sparse florals, so a mean over a window separates them
    # where a per-pixel hue test cannot.
    sat_density = cv2.boxFilter(S, -1, (15, 15))
    # Local colour variance: dense multicolour print vs sparse print.
    lab_var = np.zeros(rgb.shape[:2], np.float32)
    for c in range(3):
        ch = lab[:, :, c]
        mean = cv2.boxFilter(ch, -1, (11, 11))
        lab_var += cv2.boxFilter(ch * ch, -1, (11, 11)) - mean * mean
    return {"lab": lab, "S": S, "V": V,
            "sat_density": sat_density, "lab_var": np.sqrt(np.maximum(lab_var, 0))}


def grow(rgb: np.ndarray, feats: Dict[str, np.ndarray],
         seeds: List[Tuple[int, int]], tol_lab: float, tol_sat: float,
         tol_var: float, roi: np.ndarray | None = None,
         max_radius: int = 170) -> np.ndarray:
    """Region-grow from seeds using source colour + texture similarity.

    Growth is bounded by `max_radius` around each seed. Without that bound,
    colour similarity propagates across the whole frame: a first version let
    the dress label flood the background and the neck (403,015 px of "dress",
    19 px of "background"), because the pale dress ground and the pale backdrop
    are genuinely similar in LAB. Connectivity alone did not stop it, since
    dress and backdrop touch at the shoulders.
    """
    h, w = rgb.shape[:2]
    lab, satd, var = feats["lab"], feats["sat_density"], feats["lab_var"]
    yy, xx = np.mgrid[0:h, 0:w]
    acc = np.zeros((h, w), bool)
    for (sx, sy) in seeds:
        if not (0 <= sx < w and 0 <= sy < h):
            continue
        # Reference statistics from a small patch at the seed.
        y1, y2 = max(0, sy - 4), min(h, sy + 5)
        x1, x2 = max(0, sx - 4), min(w, sx + 5)
        ref_lab = np.median(lab[y1:y2, x1:x2].reshape(-1, 3), axis=0)
        ref_sat = float(np.median(satd[y1:y2, x1:x2]))
        ref_var = float(np.median(var[y1:y2, x1:x2]))

        d_lab = np.linalg.norm(lab - ref_lab[None, None, :], axis=2)
        near = ((xx - sx) ** 2 + (yy - sy) ** 2) <= max_radius ** 2
        ok = (d_lab <= tol_lab) & (np.abs(satd - ref_sat) <= tol_sat) \
            & (np.abs(var - ref_var) <= tol_var) & near
        if roi is not None:
            ok &= roi
        ok = cv2.morphologyEx(ok.astype(np.uint8), cv2.MORPH_OPEN,
                              np.ones((3, 3), np.uint8)) > 0
        # Keep only the component containing the seed.
        n, lbl = cv2.connectedComponents(ok.astype(np.uint8))
        if lbl[sy, sx] > 0:
            acc |= lbl == lbl[sy, sx]
    return acc


def main() -> None:
    rgb = np.array(Image.open(SRC_NORM).convert("RGB"))
    h, w = rgb.shape[:2]
    feats = feature_stack(rgb)

    orig = Image.open(SRC_ORIG)
    ow, oh = orig.size

    # Bow search region, from inspection: the bow sits on the braid at the
    # right shoulder. Generous box; the growth decides the actual extent.
    bow_roi = np.zeros((h, w), bool)
    bow_roi[740:910, 545:720] = True

    masks: Dict[str, np.ndarray] = {}
    masks["bow_knot"] = grow(rgb, feats, SEEDS["bow_knot"], 26, 26, 14, bow_roi)
    masks["bow_loops"] = grow(rgb, feats, SEEDS["bow_loops"], 34, 34, 20, bow_roi)
    tails_roi = np.zeros((h, w), bool)
    tails_roi[840:960, 540:710] = True
    masks["ribbon_tails"] = grow(rgb, feats, SEEDS["ribbon_tails"], 30, 30, 18, tails_roi)

    dark_roi = np.zeros((h, w), bool)
    dark_roi[:, :] = True
    masks["braid_upper"] = grow(rgb, feats, SEEDS["braid_upper"], 30, 40, 24, dark_roi)
    masks["braid_lower"] = grow(rgb, feats, SEEDS["braid_lower"], 30, 40, 24, dark_roi)
    masks["scalp_hair"] = grow(rgb, feats, SEEDS["scalp_hair"], 32, 40, 26, dark_roi)
    # Dress: tight tolerance and a modest radius. The pale dress ground and the
    # pale backdrop are genuinely similar in LAB and touch at the shoulders, so
    # a loose dress label floods the background.
    masks["original_dress"] = grow(rgb, feats, SEEDS["original_dress"],
                                   22, 20, 16, max_radius=120)
    masks["exposed_skin"] = grow(rgb, feats, SEEDS["exposed_skin"],
                                 24, 26, 18, max_radius=150)
    # Background is flat, so a tight colour tolerance and a large radius are
    # safe, and it is claimed FIRST in the priority order below.
    masks["background"] = grow(rgb, feats, SEEDS["background"],
                               14, 16, 10, max_radius=420)

    # Enforce exclusivity in a fixed priority: accessory, then hair, then skin,
    # then dress, then background. Overlaps become 'ambiguous'.
    # Background is claimed FIRST: it is the most reliably identified region
    # (flat, tight tolerance), and claiming it early prevents the pale dress
    # label from flooding into the backdrop they resemble.
    order = ["background", "bow_knot", "bow_loops", "ribbon_tails",
             "braid_upper", "braid_lower", "scalp_hair", "exposed_skin",
             "original_dress"]
    claimed = np.zeros((h, w), bool)
    overlap = np.zeros((h, w), bool)
    exclusive: Dict[str, np.ndarray] = {}
    for name in order:
        m = masks[name]
        overlap |= m & claimed
        excl = m & ~claimed
        exclusive[name] = excl
        claimed |= excl

    # Ambiguous: contested overlaps plus unlabelled foreground near boundaries.
    boundary = cv2.morphologyEx(claimed.astype(np.uint8), cv2.MORPH_GRADIENT,
                                np.ones((5, 5), np.uint8)) > 0
    exclusive["ambiguous"] = (overlap | (boundary & ~claimed))

    bow_complete = (exclusive["bow_knot"] | exclusive["bow_loops"]
                    | exclusive["ribbon_tails"])
    exclusive["bow_complete"] = bow_complete

    # Legitimate interior gaps: holes enclosed by the bow that are braid.
    cont, _ = cv2.findContours(bow_complete.astype(np.uint8), cv2.RETR_EXTERNAL,
                               cv2.CHAIN_APPROX_SIMPLE)
    solid = np.zeros((h, w), np.uint8)
    cv2.drawContours(solid, cont, -1, 1, thickness=cv2.FILLED)
    exclusive["legitimate_gaps"] = (solid > 0) & ~bow_complete

    for name, m in exclusive.items():
        Image.fromarray((m.astype(np.uint8) * 255)).save(MASKS / f"{name}.png")

    # Colour-coded + transparent overlays.
    colour = np.zeros((h, w, 3), np.uint8)
    for name, col in LABEL_COLOURS.items():
        if name in exclusive:
            colour[exclusive[name]] = col
    Image.fromarray(colour).save(OUT / "annotation_colour_coded.png")
    blend = (rgb * 0.45 + colour * 0.55).astype(np.uint8)
    blend[colour.sum(axis=2) == 0] = rgb[colour.sum(axis=2) == 0]
    Image.fromarray(blend).save(OUT / "annotation_overlay_on_source.png")
    rgba = np.dstack([colour, (colour.sum(axis=2) > 0).astype(np.uint8) * 170])
    Image.fromarray(rgba, "RGBA").save(OUT / "annotation_transparent.png")
    Image.fromarray(rgb).save(OUT / "source_normalized.png")

    for cname, (y1, y2, x1, x2) in {
        "bow_region": (730, 920, 540, 730),
        "lower_braid": (860, 1024, 560, 760),
        "dress_left": (820, 1010, 180, 420),
        "neck_and_collar": (560, 760, 260, 560),
    }.items():
        Image.fromarray(rgb[y1:y2, x1:x2]).save(CROPS / f"{cname}__source.png")
        Image.fromarray(blend[y1:y2, x1:x2]).save(CROPS / f"{cname}__annotated.png")

    stats = {k: int(v.sum()) for k, v in exclusive.items()}
    manifest: Dict[str, Any] = {
        "status": "PROVISIONAL — awaiting independent approval",
        "usage": "EVALUATION ONLY. Never supplied to inference.",
        "derivation": (
            "Seeds placed by visual inspection of the source photograph; regions "
            "grown using source LAB colour, local saturation density and local "
            "colour variance only. This script imports NO pipeline module and "
            "reads NO model output, legacy mask or Configuration H prediction."
        ),
        "separation_basis": (
            "Bow and dress share a pink palette, so hue cannot separate them. "
            "The bow is a dense saturated multicolour print with a visible knot; "
            "the dress is a pale ground with sparse florals. Local saturation "
            "density and local colour variance carry the separation."
        ),
        "coordinate_mapping": {
            "annotation_space": "normalized 800x1024 (02_normalized_source.png)",
            "original_source": f"{ow}x{oh} (test_dataset/.../no_bows.png)",
            "note": (
                "Annotations are in NORMALIZED space, which is the space the "
                "pipeline operates in. Mapping to the original is the pipeline's "
                "own aspect-preserving normalization; it is not re-derived here."
            ),
        },
        "seeds": {k: [list(p) for p in v] for k, v in SEEDS.items()},
        "pixel_counts": stats,
    }
    (OUT / "annotation_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8")

    print("\n=== V13.3.13 §5 PROVISIONAL ANNOTATIONS (evaluation only) ===")
    for k in ("bow_knot", "bow_loops", "ribbon_tails", "bow_complete",
              "legitimate_gaps", "braid_upper", "braid_lower", "scalp_hair",
              "exposed_skin", "original_dress", "background", "ambiguous"):
        print(f"  {k:<20}{stats.get(k, 0):>8} px")
    print(f"\n  derived from the source photograph only; no model output read")
    print(f"  Wrote {OUT / 'annotation_manifest.json'}")


if __name__ == "__main__":
    main()
