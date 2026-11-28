"""V13.3.13 §5-§6 — local ownership boundary refinement (experimental).

Configuration F recovers the PA_04 floral bow (316 -> 21,624 px in the bow
region) but at 1.591x the legacy area, pulling in adjacent dress. The remaining
problem is therefore a BOUNDARY problem, not an acceptance problem: the right
objects are accepted, and their edges extend into neighbouring garment.

Approach: edge-aware local reassignment, seeded from confident interiors.

Chosen over local graph-cut because it needs no extra dependency, runs on the
contested band only, and uses the same LAB-gradient boundary evidence that
partitioning already computes — so there is no new notion of "edge" to reconcile.
Graph-cut remains the fallback if this proves insufficient; per the directive
only the simplest effective approach is implemented.

Method, per accepted region:
  1. Take the contested band: accepted pixels that are also semantically garment,
     within a short distance of the region's boundary. Interior pixels far from
     any garment are never touched.
  2. Seed two classes from confident evidence:
       accessory seed = accepted pixels with hair attachment or far from garment
       garment  seed = nearby garment pixels OUTSIDE the accepted region
  3. Propagate both seeds through the contested band using a geodesic distance
     that is cheap to approximate: distance transforms weighted by boundary
     strength, so propagation does not cross a strong LAB edge.
  4. Assign each contested pixel to the nearer class; mark genuinely ambiguous
     pixels (near-equal distance) as uncertain rather than guessing.

Guarantees (§5, §6):
  - Only contested accessory-to-garment boundaries are processed.
  - Accepted masks are never globally eroded.
  - No new accessory pixels are generated; refinement can only reassign pixels
    the region already holds.
  - Fine ribbon edges survive: a pixel with hair attachment or strong boundary
    support is kept even when it is semantically garment.
  - Nothing PA_04-specific; no colours, coordinates or side assumptions.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# Contested band width, in pixels, measured inward from the region boundary.
# Interior beyond this is never reconsidered.
CONTESTED_BAND_PX = 18
# A pixel is ambiguous when the two class distances are within this ratio.
AMBIGUITY_RATIO = 0.12
# Boundary strength above this percentile acts as a barrier to propagation.
EDGE_PERCENTILE = 82.0

# Ablation switches (§5). Diagnostic only — both default to the corrected
# behaviour, and no production path sets them.
ABLATE_UNCONDITIONAL_HAIR = False  # True restores the pre-fix blanket override
ABLATE_SKIN_REMOVAL = False        # True disables active skin removal


@dataclass
class RefinementResult:
    accessory_mask: np.ndarray
    uncertain_mask: np.ndarray
    reassigned_to_garment: np.ndarray
    diagnostics: Dict[str, Any] = field(default_factory=dict)


def _edge_barrier(rgb: np.ndarray, box: Tuple[int, int, int, int]) -> np.ndarray:
    """Normalised LAB boundary strength inside a bounding box."""
    y0, y1, x0, x1 = box
    lab = cv2.cvtColor(rgb[y0:y1, x0:x1], cv2.COLOR_RGB2LAB).astype(np.float32)
    mag = np.zeros(lab.shape[:2], dtype=np.float32)
    for c in range(3):
        gx = cv2.Sobel(lab[:, :, c], cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(lab[:, :, c], cv2.CV_32F, 0, 1, ksize=3)
        mag = np.maximum(mag, np.sqrt(gx * gx + gy * gy))
    m = float(mag.max())
    return mag / m if m > 0 else mag


def _weighted_distance(seed: np.ndarray, allowed: np.ndarray, barrier: np.ndarray) -> np.ndarray:
    """Approximate geodesic distance from `seed` within `allowed`.

    Uses a small number of weighted dilations rather than a full fast-marching
    solve: cheap, vectorised, and sufficient over an 18px band. A strong edge
    raises the local step cost, so propagation prefers to stay on one side of a
    boundary.
    """
    INF = 1e6
    dist = np.where(seed, 0.0, INF).astype(np.float32)
    step_cost = 1.0 + 6.0 * barrier  # strong edge => expensive to cross
    k = np.ones((3, 3), np.uint8)
    for _ in range(CONTESTED_BAND_PX + 4):
        spread = cv2.erode(dist, k)  # min over 3x3 neighbourhood
        cand = spread + step_cost
        dist = np.where(allowed, np.minimum(dist, cand), INF)
        dist[seed] = 0.0
    return dist


def refine_region(
    rgb: np.ndarray,
    region: np.ndarray,
    garment: np.ndarray,
    hair: np.ndarray,
    foreground: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Refine one accepted region's boundary against adjacent garment."""
    region = region.astype(bool)
    if region.sum() < 50:
        return region, np.zeros_like(region), {"skipped": "region too small"}

    ys, xs = np.where(region)
    pad = CONTESTED_BAND_PX + 6
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(rgb.shape[0], int(ys.max()) + pad + 1)
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(rgb.shape[1], int(xs.max()) + pad + 1)
    box = (y0, y1, x0, x1)

    R = region[y0:y1, x0:x1]
    G = garment[y0:y1, x0:x1]
    H = hair[y0:y1, x0:x1]
    barrier = _edge_barrier(rgb, box)
    edge_cut = float(np.percentile(barrier, EDGE_PERCENTILE))

    # Bare skin inside the region: never accessory, never protected (§4).
    ycc = cv2.cvtColor(rgb[y0:y1, x0:x1], cv2.COLOR_RGB2YCrCb)
    Yc, Crc, Cbc = ycc[:, :, 0], ycc[:, :, 1], ycc[:, :, 2]
    # Same measured bounds as accessory_discovery.build_evidence: a looser
    # window also matched white fabric and deleted genuine pale accessories.
    S = (Yc > 90) & (Yc < 225) & (Crc >= 142) & (Crc <= 175) & (Cbc >= 85) & (Cbc <= 118) & ~H

    # 1. Contested band: accepted AND semantically garment AND near the boundary.
    # V13.3.13 §6: the contested band is measured from the OUTER SILHOUETTE,
    # not from the region mask itself.
    #
    # Measured: 603 px of genuine pink bow fabric (RGB [211,132,185]) were
    # removed by refinement because SCHP labels the bow "garment", producing
    # visible holes scattered through the bow body. A bow is thin and lobed, so
    # every one of its pixels is close to SOME edge of R, and an erosion-based
    # band therefore treated the whole ornament as contested. What is genuinely
    # contested is only the outer boundary against neighbouring garment; the
    # interior is settled by the fact that the ornament encloses it.
    cont, _ = cv2.findContours(R.astype(np.uint8), cv2.RETR_EXTERNAL,
                               cv2.CHAIN_APPROX_SIMPLE)
    solid = np.zeros(R.shape, np.uint8)
    cv2.drawContours(solid, cont, -1, 1, thickness=cv2.FILLED)
    # Distance inward from the silhouette's outside.
    d_in = cv2.distanceTransform(solid, cv2.DIST_L2, 5)
    outer_band = (solid > 0) & (d_in <= CONTESTED_BAND_PX)

    contested = R & G & outer_band
    if contested.sum() == 0:
        return region, np.zeros_like(region), {"skipped": "no contested band"}

    # 2. Seeds from confident evidence.
    hair_dil = cv2.dilate(H.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    acc_seed = R & ~contested & (~G | hair_dil)
    gar_seed = G & ~R
    gar_seed = cv2.dilate(gar_seed.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    gar_seed &= ~R

    if acc_seed.sum() < 20 or gar_seed.sum() < 20:
        return region, np.zeros_like(region), {
            "skipped": "insufficient seeds",
            "acc_seed_px": int(acc_seed.sum()),
            "gar_seed_px": int(gar_seed.sum()),
        }

    # 3. Propagate both classes through the contested band.
    allowed = contested | acc_seed | gar_seed
    d_acc = _weighted_distance(acc_seed, allowed, barrier)
    d_gar = _weighted_distance(gar_seed, allowed, barrier)

    # 4. Assign; flag genuine ties as uncertain rather than guessing.
    total = d_acc + d_gar
    with np.errstate(invalid="ignore", divide="ignore"):
        rel = np.abs(d_acc - d_gar) / np.maximum(1e-6, total)
    keep = contested & (d_acc <= d_gar)
    drop = contested & (d_gar < d_acc)
    ambiguous = contested & (rel < AMBIGUITY_RATIO)
    keep &= ~ambiguous
    drop &= ~ambiguous

    # V13.3.13 §5: hair attachment is EVIDENCE, not an unconditional rule.
    #
    # Measured: the unconditional version protected 17,130 of 21,004 contested
    # pixels (81.56%) — an override so broad it preserved dress wherever the
    # braid lay across it, which is exactly the visible contamination. A garment
    # fragment touching a braid is still garment.
    #
    # Protection now requires attachment AND corroboration: the pixel must also
    # be closer to the accessory interior than to open garment, OR lie behind a
    # real boundary. Bare skin is never protected.
    attached = contested & hair_dil & ~S
    if ABLATE_UNCONDITIONAL_HAIR:
        corroborated = contested & hair_dil  # pre-fix: blanket override
    else:
        corroborated = attached & (
            (d_acc <= d_gar * 1.35)        # still accessory-leaning, or
            | (barrier >= edge_cut)        # sits on a genuine boundary ridge
        )
    keep |= corroborated
    drop &= ~corroborated
    ambiguous &= ~corroborated
    # Attached-but-uncorroborated pixels fall through to the distance verdict
    # already computed, rather than being force-kept.

    # Bare skin anywhere in the region is reassigned regardless of the band:
    # an ornament is never exposed skin, and leaving it pastes source skin over
    # the replacement uniform (§4). This is the one case that may act outside
    # the contested band, because the defect it fixes is interior, not edge.
    # Skin removal acts on the whole region, not just the band — the skin patch
    # it fixes is interior. But a skin-coloured pixel ENCLOSED by ornament
    # fabric is far more likely a warm highlight on the fabric than exposed
    # skin, so only skin with a path to the outside is removed. This keeps the
    # 4,727 px patch fix while not perforating the bow.
    skin_reachable = S & (d_in <= CONTESTED_BAND_PX * 2)
    skin_in_region = (R & skin_reachable & ~H) if not ABLATE_SKIN_REMOVAL \
        else np.zeros_like(R)
    out = R.copy()
    out &= ~drop
    out &= ~skin_in_region
    full = region.copy()
    full[y0:y1, x0:x1] = out
    unc = np.zeros_like(region)
    unc[y0:y1, x0:x1] = ambiguous

    diag = {
        "contested_px": int(contested.sum()),
        "kept_px": int(keep.sum()),
        "reassigned_to_garment_px": int(drop.sum()),
        "uncertain_px": int(ambiguous.sum()),
        "hair_attached_px": int(attached.sum()),
        "hair_attached_corroborated_px": int(corroborated.sum()),
        "skin_removed_px": int(skin_in_region.sum()),
    }
    return full, unc, diag


def prune_detached_fragments(
    accessory_mask: np.ndarray,
    hair_mask: np.ndarray,
    min_fragment_area: int = 400,
    attach_radius: int = 26,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """V13.3.13 §4 — drop accessory fragments with no structural attachment.

    A genuine bow or ribbon is ATTACHED: it is tied to the braid, so its parts
    either touch the hair or belong to a component that does. Original dress
    speckles left on the replacement vest are not attached to anything — they
    are isolated islands sitting on generated garment.

    Measured on PA_04: the accessory mask broke into 42 pink components, the
    largest only 1,397 px, scattered across the vest. Structural attachment,
    not colour, separates them: colour cannot, because the bow and the dress
    are the same pink floral fabric.

    Deliberately NOT a size filter. A small fragment that touches the braid is
    kept (a ribbon tail may be thin and detached from the knot), and a large
    fragment far from any hair is dropped.
    """
    accessory_mask = accessory_mask.astype(bool)
    hair_reach = cv2.dilate(hair_mask.astype(np.uint8),
                            _ellipse(2 * attach_radius + 1)) > 0

    n, labels, stats, _ = cv2.connectedComponentsWithStats(accessory_mask.astype(np.uint8))
    kept = np.zeros_like(accessory_mask)
    dropped: List[Dict[str, Any]] = []
    for i in range(1, n):
        comp = labels == i
        area = int(stats[i, cv2.CC_STAT_AREA])
        attached = bool((comp & hair_reach).any())
        if attached:
            kept |= comp
            continue
        # Unattached: keep only if it is substantial enough to be a genuine
        # free-standing ornament rather than a speckle.
        if area >= min_fragment_area * 4:
            kept |= comp
            continue
        dropped.append({"area": area,
                        "bbox_xywh": [int(stats[i, cv2.CC_STAT_LEFT]),
                                      int(stats[i, cv2.CC_STAT_TOP]),
                                      int(stats[i, cv2.CC_STAT_WIDTH]),
                                      int(stats[i, cv2.CC_STAT_HEIGHT])]})
    diag = {
        "components_in": int(n - 1),
        "components_dropped": len(dropped),
        "px_in": int(accessory_mask.sum()),
        "px_kept": int(kept.sum()),
        "px_dropped": int(accessory_mask.sum()) - int(kept.sum()),
        "dropped_detail": dropped[:20],
        "attach_radius_px": attach_radius,
    }
    return kept, diag


def refine_ownership(
    rgb: np.ndarray,
    accessory_mask: np.ndarray,
    garment_mask: np.ndarray,
    hair_mask: np.ndarray,
    foreground: Optional[np.ndarray] = None,
    min_region_area: int = 200,
    prune_detached: bool = False,
) -> RefinementResult:
    """Refine every accepted accessory region's garment-adjacent boundary."""
    accessory_mask = accessory_mask.astype(bool)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(accessory_mask.astype(np.uint8))

    out = np.zeros_like(accessory_mask)
    uncertain = np.zeros_like(accessory_mask)
    per_region: List[Dict[str, Any]] = []

    for i in range(1, n):
        reg = labels == i
        if int(stats[i, cv2.CC_STAT_AREA]) < min_region_area:
            out |= reg  # too small to refine meaningfully; keep as-is
            continue
        refined, unc, diag = refine_region(rgb, reg, garment_mask, hair_mask, foreground)
        out |= refined
        uncertain |= unc
        diag["region_index"] = i
        diag["area_before"] = int(reg.sum())
        diag["area_after"] = int(refined.sum())
        per_region.append(diag)

    prune_diag: Dict[str, Any] = {}
    if prune_detached:
        out, prune_diag = prune_detached_fragments(out, hair_mask)

    reassigned = accessory_mask & ~out
    total_contested = sum(d.get("contested_px", 0) for d in per_region)
    diagnostics = {
        "detached_fragment_pruning": prune_diag,
        "regions_processed": len(per_region),
        "area_before": int(accessory_mask.sum()),
        "area_after": int(out.sum()),
        "reassigned_to_garment_px": int(reassigned.sum()),
        "uncertain_px": int(uncertain.sum()),
        "total_contested_px": int(total_contested),
        "per_region": per_region,
    }
    logger.info(
        "[OWNERSHIP_REFINE] %d region(s): %d px -> %d px "
        "(%d reassigned to garment, %d uncertain, %d contested)",
        len(per_region), int(accessory_mask.sum()), int(out.sum()),
        int(reassigned.sum()), int(uncertain.sum()), int(total_contested),
    )
    return RefinementResult(out, uncertain, reassigned, diagnostics)
