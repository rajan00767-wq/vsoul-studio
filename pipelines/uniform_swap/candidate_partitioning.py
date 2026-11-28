"""V13.3.13 §4 — object-level candidate partitioning (experimental).

The confirmed architectural defect: on PA_04 the genuine floral bow and the
original dress merge into ONE 42,454 px candidate component, which then receives
a SINGLE ownership decision. The blob spans the torso, so it is correctly
medial, correctly lattice-like and correctly garment-continuous — and is
rejected at -0.240, taking the bow with it. No weight assignment can fix that,
because a merged component has no single owner.

This stage splits mixed-ownership components into independently classifiable
subregions BEFORE ownership scoring.

Approach, simplest viable first (§4)
------------------------------------
**Edge-aware watershed.** Chosen over superpixels, graph-cut and RAG merging
because it needs no extra dependency, is a single vectorised OpenCV call, and
directly encodes the evidence that actually separates a bow from the dress it
rests on: a closed-ish boundary of locally strong gradient. Superpixels would
oversegment uniformly without regard to boundary strength; graph-cut needs
seeds we do not reliably have; RAG merging is a post-step we can add later if
watershed proves insufficient. Alternatives are benchmarked only where this
fails, per the directive.

Critically, watershed does NOT require a closed boundary: it floods from
interior seeds and meets at ridges, so a bow whose outline is interrupted by
overlapping hair or low contrast still separates, as long as the ridge is
stronger than the interior. That matches the "do not assume a perfectly closed
visible boundary" constraint.

Guarantees
----------
- No new model, no segmentation re-run, no diffusion pass.
- Operates only on the candidate mask's bounding box, not the whole frame.
- Vectorised; no per-pixel Python loops.
- Nothing PA_04-specific: no coordinates, no colours, no side assumptions.
- A component that shows no internal structure is returned unchanged, so
  partitioning can only ever refine, never merge.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# A component smaller than this is already object-scale; splitting it would
# fragment a genuine ornament.
MIN_SPLIT_AREA = 1500
# Subregions below this are merged back into their strongest neighbour rather
# than scored alone, since tiny fragments carry no reliable evidence.
MIN_SUBREGION_AREA = 150
# Gradient percentile defining a "ridge" worth splitting on. High so that only
# genuinely strong internal boundaries partition a component.
RIDGE_PERCENTILE = 88.0
# A component is only split when its interior actually contains such ridges.
MIN_RIDGE_FRACTION = 0.015


@dataclass
class Subregion:
    """One independently classifiable piece of a candidate component."""

    parent_index: int
    local_index: int
    mask: np.ndarray
    area: int
    centroid: Tuple[float, float]
    was_split: bool
    diagnostics: Dict[str, Any] = field(default_factory=dict)


def _gradient_magnitude(rgb: np.ndarray) -> np.ndarray:
    """Boundary strength from LAB, which separates hue changes that RGB blurs.

    A floral bow on a floral dress shares a palette; the boundary survives in
    LAB chroma even where luminance barely changes.
    """
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    mag = np.zeros(rgb.shape[:2], dtype=np.float32)
    for c in range(3):
        gx = cv2.Sobel(lab[:, :, c], cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(lab[:, :, c], cv2.CV_32F, 0, 1, ksize=3)
        mag = np.maximum(mag, np.sqrt(gx * gx + gy * gy))
    return mag


def partition_component(
    rgb: np.ndarray,
    comp: np.ndarray,
    parent_index: int,
    gradient: Optional[np.ndarray] = None,
    hair_mask: Optional[np.ndarray] = None,
) -> List[Subregion]:
    """Split one candidate component at strong internal boundaries.

    Returns the component unchanged (a single Subregion with was_split False)
    when it is small, or shows no meaningful internal ridge structure.
    """
    comp = comp.astype(bool)
    area = int(comp.sum())
    if area < MIN_SPLIT_AREA:
        ys, xs = np.where(comp)
        return [Subregion(parent_index, 0, comp, area,
                          (float(xs.mean()), float(ys.mean())), False,
                          {"reason": "below minimum split area"})]

    ys, xs = np.where(comp)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1

    # Work on the bounding box only (§12: process contested regions, not the
    # whole image).
    sub = comp[y0:y1, x0:x1]
    rgb_sub = rgb[y0:y1, x0:x1]
    grad = (gradient[y0:y1, x0:x1] if gradient is not None
            else _gradient_magnitude(rgb_sub))

    interior = grad[sub]
    if interior.size == 0:
        return [Subregion(parent_index, 0, comp, area,
                          (float(xs.mean()), float(ys.mean())), False,
                          {"reason": "empty interior"})]

    thresh = float(np.percentile(interior, RIDGE_PERCENTILE))
    ridges = (grad >= thresh) & sub
    ridge_frac = float(ridges.sum()) / max(1, int(sub.sum()))

    if ridge_frac < MIN_RIDGE_FRACTION or thresh <= 1e-3:
        return [Subregion(parent_index, 0, comp, area,
                          (float(xs.mean()), float(ys.mean())), False,
                          {"reason": "no significant internal ridges",
                           "ridge_fraction": round(ridge_frac, 5)})]

    # Seeds: interior areas far from any ridge. Each becomes one object.
    #
    # The seed threshold must NOT be a single global fraction of dist.max(). A
    # large open region raises dist.max() until smaller neighbouring objects
    # fall below the bar and receive no seed, so the component reports a
    # "single seed basin" and is never split — measured on a synthetic fixture
    # where a 56px-radius blob abutting a wide field produced exactly one seed.
    # Descend the threshold until more than one basin appears, which finds the
    # coarsest split the evidence supports rather than assuming a scale.
    non_ridge = (sub & ~ridges).astype(np.uint8)
    dist = cv2.distanceTransform(non_ridge, cv2.DIST_L2, 5)
    dmax = float(dist.max())
    # Try the default scale first, then descend only if it yields a single
    # basin. Starting coarse and breaking at the first multi-basin threshold
    # was measured to REGRESS the real case: 0.55 fragments differently from
    # 0.28 and lost the recovered bow entirely (21,624 px -> 316 px). The
    # default is the operating point validated on real data; the descent exists
    # solely to rescue components a large neighbour would otherwise starve of
    # seeds.
    n_seeds, seed_labels, seed_thresh = 0, None, 0.0
    for frac in (0.28, 0.22, 0.17, 0.13, 0.10):
        t = max(2.0, frac * dmax)
        n, lbl = cv2.connectedComponents((dist >= t).astype(np.uint8))
        if n > n_seeds:
            n_seeds, seed_labels, seed_thresh = n, lbl, t
        if n > 2:  # background + at least two basins
            break

    if n_seeds <= 2 or seed_labels is None:
        return [Subregion(parent_index, 0, comp, area,
                          (float(xs.mean()), float(ys.mean())), False,
                          {"reason": "single seed basin",
                           "ridge_fraction": round(ridge_frac, 5),
                           "dist_max": round(dmax, 2)})]

    # Watershed over the boundary-strength surface. Markers: seeds as objects,
    # outside-component as background, ridges as unknown.
    markers = np.zeros(sub.shape, dtype=np.int32)
    markers[seed_labels > 0] = seed_labels[seed_labels > 0] + 1
    markers[~sub] = 1  # background
    ws_input = cv2.cvtColor(
        cv2.normalize(grad, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8),
        cv2.COLOR_GRAY2BGR,
    )
    cv2.watershed(ws_input, markers)

    out: List[Subregion] = []
    small: List[np.ndarray] = []
    for lbl in range(2, int(markers.max()) + 1):
        piece_sub = (markers == lbl) & sub
        pa = int(piece_sub.sum())
        if pa == 0:
            continue
        if pa < MIN_SUBREGION_AREA:
            small.append(piece_sub)
            continue
        full = np.zeros_like(comp)
        full[y0:y1, x0:x1] = piece_sub
        pys, pxs = np.where(full)
        out.append(Subregion(
            parent_index, len(out), full, pa,
            (float(pxs.mean()), float(pys.mean())), True,
            {"ridge_fraction": round(ridge_frac, 5),
             "ridge_threshold": round(thresh, 2),
             "n_seeds": int(n_seeds - 1)},
        ))

    if not out:
        return [Subregion(parent_index, 0, comp, area,
                          (float(xs.mean()), float(ys.mean())), False,
                          {"reason": "watershed produced no viable subregion"})]

    # Fragments and watershed ridge lines go to their nearest kept subregion,
    # so partitioning conserves pixels: no candidate is silently dropped.
    leftover = comp.copy()
    for s in out:
        leftover &= ~s.mask
    if leftover.any():
        idx_map = np.full(comp.shape, -1, dtype=np.int32)
        for i, s in enumerate(out):
            idx_map[s.mask] = i
        known = (idx_map >= 0).astype(np.uint8)
        _d, nearest = cv2.distanceTransformWithLabels(
            1 - known, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
        )
        flat_idx = np.zeros(nearest.max() + 1, dtype=np.int32)
        kys, kxs = np.where(known > 0)
        flat_idx[nearest[kys, kxs]] = idx_map[kys, kxs]
        assign = flat_idx[nearest]
        for i, s in enumerate(out):
            s.mask |= leftover & (assign == i)
            s.area = int(s.mask.sum())

    logger.debug(
        "[CANDIDATE_PARTITION] component %d (%d px) -> %d subregions",
        parent_index, area, len(out),
    )
    return out


def partition_candidates(
    rgb: np.ndarray,
    candidates: np.ndarray,
    hair_mask: Optional[np.ndarray] = None,
    min_component_area: int = 60,
) -> Tuple[List[Subregion], Dict[str, Any]]:
    """Partition every candidate component into independently ownable pieces."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(candidates.astype(np.uint8))
    gradient = _gradient_magnitude(rgb)

    subs: List[Subregion] = []
    split_count = 0
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < min_component_area:
            continue
        pieces = partition_component(rgb, labels == i, i, gradient, hair_mask)
        if len(pieces) > 1:
            split_count += 1
        subs.extend(pieces)

    diag = {
        "input_components": int(n - 1),
        "components_split": split_count,
        "output_subregions": len(subs),
        "pixels_in": int(candidates.sum()),
        "pixels_out": int(sum(s.area for s in subs)),
    }
    return subs, diag


def visualize(shape: Tuple[int, int], subs: List[Subregion]) -> np.ndarray:
    """Colour-coded partition map for the required visualisation deliverable."""
    rng = np.random.default_rng(1313)
    vis = np.zeros((shape[0], shape[1], 3), dtype=np.uint8)
    for s in subs:
        vis[s.mask] = rng.integers(60, 255, size=3)
    return vis
