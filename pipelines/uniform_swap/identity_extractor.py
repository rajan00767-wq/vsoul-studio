"""Clean Garment-Free Identity Layer Extractor (V11).

Extracts independent verified semantic regions (face, ears, visible neck, hair, accessories)
from immutable original RGB without garment contamination.

Implements:
- FIX 1: Preserves visible neck skin using connectivity & confidence; clothing labels cannot override.
- FIX 2: Dynamic neck visibility classification (fully_visible, partially_visible, occluded, uncertain).
- FIX 3: Separates missing neck (Region A) from occluded neck (Region B).
- Section 8: Semantic hair accessory & bow preservation WITHOUT hardcoded blue HSV detection:
  - Detects bows, ribbons, hair bands, and clips by topological hair/braid connectivity and spatial context.
  - Preserves complete objects with loop and tail geometry.
  - Validates object completeness, size, shape, and original color distribution.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from pipelines.uniform_swap.semantic_parser import semantic_parser
from pipelines.uniform_swap.ontology_registry import (
    BISENET_FACIAL_SKIN,
    BISENET_FACIAL_FEATURES,
    BISENET_EARS,
    BISENET_NECK,
    BISENET_ACCESSORIES,
    BISENET_CLOTH,
    BISENET_ALL_SKIN,
    BISENET_PROTECTED_FACE,
    SCHP_CLOTHING_CLASSES,
    SCHP_HAIR,
    SCHP_COMPOSITE_HEAD_NECK,
)

logger = logging.getLogger(__name__)


def _is_sprawling_shape(bbox: Tuple[int, int, int, int], threshold: float = 0.30) -> bool:
    """True when a candidate accessory's bbox is wide/sprawling rather than
    bow-tail-narrow (V13.3 Round N+5: background bleeding through gaps in a
    loose hair silhouette produces wide, low-aspect blobs -- measured on real
    production-acceptance photos at aspect >= ~0.30, see
    CLASS_E_FIXTURE_TRIAGE.md Round N+5).

    This is a REVIEW signal, not a rejection: a leave-one-fixture-out check
    against the one real bow fixture available (PA_13, narrow ribbon tails,
    aspect 0.12-0.25) separated cleanly from 25 confirmed-fake background-
    bleed components (aspect 0.30-10.0) at this threshold, but the only round/
    oval bow shape this codebase models in tests
    (tests/test_v13_3_2_bow_and_seam.py's cv2.ellipse bow, aspect ~1.6) would
    also cross it. There is no evidence either way for round bows in real
    production data, so a sprawling shape is routed to `uncertain_ownership`
    for human review rather than dropped -- it still contributes to
    `accessory_mask`/`accessory_objects` exactly as before.
    """
    _x, _y, bw, bh = bbox
    aspect = bw / max(1, bh)
    return aspect >= threshold


def _is_dominated_by_unsupported_saturation(
    comp_mask: np.ndarray, sat85_hue_unsupported: np.ndarray, threshold: float = 0.5,
) -> bool:
    """True when most of a candidate's pixels were admitted only through
    `is_vibrant`'s unconditional `sat >= 85` clause, with no hue-distance
    support from the local hair colour (V13.3 Round N+6).

    A genuine bow's saturation is driven by its own pigment and is usually
    hue-distinct from hair; a specular highlight on dark/glossy hair reaches
    the same saturation purely from gloss, at the hair's own hue. Measured on
    real photos (CLASS_E_FIXTURE_TRIAGE.md Round N+6): a confirmed false
    positive (PA_14's hair-parting highlight) was 97%/99% dominated by this
    clause; PA_13's real bows were mostly under 0.32, with one small 67px
    fragment at 0.94 (below the area floor that drives defect scoring).
    Like `_is_sprawling_shape`, this routes to review rather than rejecting,
    since the evidence is suggestive, not a clean separation.
    """
    total = int(comp_mask.sum())
    if total == 0:
        return False
    return float(sat85_hue_unsupported[comp_mask].sum()) / total >= threshold


def _experimental_discovery_enabled(parse_data: Optional[Dict[str, Any]]) -> bool:
    """Is the V13.3.13 experimental accessory discovery path switched on?

    Explicit opt-in only, so production behaviour is unchanged unless asked for.
    `parse_data` wins over the environment, so a harness can enable it per call
    without mutating global state.
    """
    if isinstance(parse_data, dict) and "experimental_accessory_discovery" in parse_data:
        return bool(parse_data["experimental_accessory_discovery"])
    return os.environ.get("UNIFORM_SWAP_EXPERIMENTAL_ACCESSORY_DISCOVERY", "") == "1"


class IdentityExtractor:
    """Manages clean garment-free identity layer extraction and validation."""

    def __init__(self) -> None:
        pass

    def _run_experimental_accessory_discovery(
        self,
        rgb: np.ndarray,
        hair_mask: np.ndarray,
        garment_mask: np.ndarray,
        face_mask: np.ndarray,
        neck_mask: np.ndarray,
        parse_data: Dict[str, Any],
        birefnet_alpha: Optional[np.ndarray],
        face_center: Tuple[float, float],
        face_height: float,
        face_width: float,
        chin_y: float,
    ) -> Optional[Dict[str, Any]]:
        """Configuration E discovery, reusing the existing semantic parse.

        No model is loaded and no segmentation is re-run: SCHP's real softmax
        maps come from `parse_data`, BiSeNet contributes hard labels only (it
        exposes no probabilities — a measured §6 limitation, never faked), and
        BiRefNet alpha is foreground support only.
        """
        try:
            from pipelines.uniform_swap.accessory_discovery import build_evidence, run as run_disc
        except Exception as exc:  # noqa: BLE001 - experimental path must never break production
            logger.warning("[IDENTITY_EXTRACTOR][EXPERIMENTAL_D] unavailable: %s", exc)
            return None

        # Real SCHP probabilities when the parse carried them; otherwise the
        # module falls back to morphological bands and records that it did.
        hair_prob = parse_data.get("schp_hair_prob")
        garment_prob = parse_data.get("schp_clothing_prob")
        schp_probs = parse_data.get("schp_probs")
        if hair_prob is None and schp_probs is not None:
            hair_prob = schp_probs[SCHP_HAIR]
        if garment_prob is None and schp_probs is not None:
            garment_prob = np.sum(schp_probs[list(SCHP_CLOTHING_CLASSES)], axis=0)

        try:
            ev = build_evidence(
                rgb=rgb,
                hair_mask=hair_mask,
                garment_mask=garment_mask,
                face_mask=face_mask,
                neck_mask=neck_mask,
                face_center=face_center,
                face_height=face_height,
                face_width=face_width,
                chin_y=chin_y,
                hair_prob=hair_prob,
                garment_prob=garment_prob,
                foreground_alpha=birefnet_alpha,
            )
            res = run_disc(
                ev,
                enable_confidence_fusion=True,
                enable_independent_discovery=True,
                enable_refined_ownership=True,
                enable_texture_evidence=True,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "[IDENTITY_EXTRACTOR][EXPERIMENTAL_D] discovery failed, keeping legacy: %s", exc
            )
            return None

        objects: List[Dict[str, Any]] = []
        for c in res["components"]:
            if c.verdict != "accepted":
                continue
            objects.append({
                "id": c.index,
                "area": int(np.sum(c.mask)),
                "centroid": c.centroid,
                "bbox": c.bbox,
                "median_rgb": list(c.median_rgb),
                "mask": c.mask,
                "ownership_score": c.score,
                "ownership_cues": c.cues,
                "source": "experimental_config_e",
            })

        return {
            "accessory_mask": res["accessory_mask"],
            "accessory_objects": objects,
            "counts": res["counts"],
            "legacy_mask": np.zeros(rgb.shape[:2], dtype=bool),
            "diagnostic_masks": {
                "exp_candidates": res["candidates"],
                "exp_accepted": res["accessory_mask"],
                "exp_rejected": res["rejected_mask"],
                "exp_uncertain": res["uncertain_mask"],
                "exp_alpha": res["accessory_alpha"],
                "exp_diagnostics": res["diagnostics"],
            },
        }

    def extract_semantic_hair_accessories(
        self,
        rgb: np.ndarray,
        hair_mask: np.ndarray,
        face_mask: np.ndarray,
        neck_mask: np.ndarray,
        schp_labels: np.ndarray,
        bisenet_parsing: Optional[np.ndarray],
        birefnet_alpha: Optional[np.ndarray],
        face_bbox: Tuple[int, int, int, int],
        *,
        experimental_scalar_crown_vibrancy: bool = False,
    ) -> Tuple[np.ndarray, List[Dict[str, Any]], np.ndarray, List[Dict[str, Any]]]:
        """Section 6 & 8: Semantic hair accessory detection without hardcoded color thresholds.
        
        Strictly distinguishes authentic hair bows, ribbons, hairbands and clips from
        school badges, emblems, and uniform fabric using spatial, anatomical, and semantic context.
        """
        h, w = rgb.shape[:2]
        fx1, fy1, fx2, fy2 = face_bbox
        fw = max(1.0, float(fx2 - fx1))
        fh = max(1.0, float(fy2 - fy1))
        fcx = float(fx1 + fx2) * 0.5
        chin_y = int(fy1 + fh * 0.85)

        # Clothing regions according to audited ontology
        schp_cloth = np.isin(schp_labels, tuple(SCHP_CLOTHING_CLASSES))
        bisenet_cloth = np.isin(bisenet_parsing, tuple(BISENET_CLOTH)) if bisenet_parsing is not None else np.zeros((h, w), dtype=bool)
        all_garment = schp_cloth | bisenet_cloth

        # Hair proximity zone: accessories sit directly on or touching the hair/braid silhouette.
        # Scaled anatomically to 0.12*fh (approx 45px) to bridge opaque accessory gaps.
        k_h = max(25, int(0.12 * fh))
        hair_dil = cv2.dilate(
            hair_mask.astype(np.uint8),
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_h, k_h)),
        ).astype(bool)
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        sat = hsv[:, :, 1]
        val = hsv[:, :, 2]
        hue = hsv[:, :, 0]

        corner_bg = np.concatenate([rgb[:30, :30], rgb[:30, -30:], rgb[-30:, :30], rgb[-30:, -30:]])
        bg_rgb_est = np.median(corner_bg.reshape(-1, 3), axis=0)
        bg_hsv_est = cv2.cvtColor(np.array([[bg_rgb_est.astype(np.uint8)]], np.uint8), cv2.COLOR_RGB2HSV)[0, 0]
        is_colored_bg = (bg_hsv_est[1] >= 40)

        if is_colored_bg:
            bg_h_diff = np.abs(hue.astype(float) - float(bg_hsv_est[0]))
            bg_h_diff = np.minimum(bg_h_diff, 180.0 - bg_h_diff)
            bg_dist_px = np.linalg.norm(rgb.astype(float) - bg_rgb_est[None, None, :], axis=2)
            is_ambient_bg = (bg_h_diff <= 18.0) & (sat >= 30) & (bg_dist_px < 65.0)
        else:
            is_ambient_bg = (np.linalg.norm(rgb.astype(float) - bg_rgb_est[None, None, :], axis=2) < 40.0) | ((val > 195) & (sat < 35))

        # Distinguish garment fabric from accessories resting on the torso:
        g_core = all_garment & ~hair_dil
        if np.sum(g_core) > 500:
            g_med = np.median(rgb[g_core], axis=0)
            g_diff = np.linalg.norm(rgb.astype(float) - g_med[None, None, :], axis=2)
            # Accessories contrasting with garment by delta > 25, or along braid line
            valid_acc_zone = ~all_garment | (g_diff > 25.0) | hair_dil
        else:
            valid_acc_zone = ~all_garment | hair_dil

        acc_corridor = hair_dil & ~face_mask & ~neck_mask & valid_acc_zone & ~is_ambient_bg

        # 1. Semantic parsing indicators
        sem_acc = np.isin(schp_labels, (4, 18))

        if np.any(hair_mask):
            hair_h = float(np.median(hue[hair_mask]))
            hair_sat = float(np.median(sat[hair_mask]))
            hair_v = float(np.median(val[hair_mask]))
        else:
            hair_h, hair_sat, hair_v = 0.0, 0.0, 0.0

        color_diff = np.abs(hue.astype(float) - hair_h)
        color_diff = np.minimum(color_diff, 180.0 - color_diff)

        # Colored accessories (vibrant ribbons, bows, and pastel/dusty rose/mauve floral pins):
        is_vibrant = ((color_diff > 25.0) & (sat >= 55)) | (sat >= 85)
        is_pastel_floral = (sat >= 25) & (val >= 45) & (color_diff > 18.0) & (val <= 235)
        is_chromatic_diff = is_vibrant | is_pastel_floral
        chromatic_cand = is_chromatic_diff & (val >= 35) & acc_corridor
        bright_cand = (val >= 210) & ((val - hair_v) > 65.0) & (sat < 45) & hair_mask & ~is_ambient_bg

        # V13.3 Round N+6: is_vibrant's `sat >= 85` clause alone (no hue
        # support) also fires on glossy specular highlights on dark hair
        # (measured: a real hair-parting/scalp highlight on PA_14 reached
        # sat 100-143 purely from gloss, no accessory present) -- raising
        # the threshold would equally reject real bows, which reach the
        # same sat range from pigment (PA_13: sat up to 254). A component
        # dominated by this unsupported clause is flagged for review
        # (see `_is_dominated_by_unsupported_saturation` below) rather than
        # confidently accepted, same pattern as `_is_sprawling_shape`.
        sat85_hue_unsupported = (sat >= 85) & ~((color_diff > 25.0) & (sat >= 55))

        if birefnet_alpha is not None:
            fg = (birefnet_alpha > 80)
            candidate_map = (sem_acc | chromatic_cand | bright_cand) & fg & valid_acc_zone
        else:
            candidate_map = (sem_acc | chromatic_cand | bright_cand) & valid_acc_zone

        # Connected component analysis for object completeness
        num_c, labels, stats, centroids = cv2.connectedComponentsWithStats(candidate_map.astype(np.uint8))
        accessory_mask = np.zeros((h, w), dtype=bool)
        accessory_objects: List[Dict[str, Any]] = []
        badge_mask = np.zeros((h, w), dtype=bool)
        badge_objects: List[Dict[str, Any]] = []
        rejected_clothing_mask = np.zeros((h, w), dtype=bool)
        uncertain_ownership_mask = np.zeros((h, w), dtype=bool)
        dist_to_hair = cv2.distanceTransform((~hair_mask).astype(np.uint8), cv2.DIST_L2, 5)

        for idx in range(1, num_c):
            comp = (labels == idx)
            area = stats[idx, cv2.CC_STAT_AREA]
            if area < 40 or area > 35000:
                continue

            cx = centroids[idx][0]
            cy = centroids[idx][1]

            is_central_torso = (abs(cx - fcx) < 0.16 * fw) and (cy > chin_y + fh * 0.20)
            if is_central_torso:
                continue

            # Apply morphological closure to capture complete loop and tail geometry.
            # V13.3.12: this MUST be computed before `touches_hair`. It used to be
            # assigned below, so `touches_hair`'s third clause read the PREVIOUS
            # component's `closed_comp` — accessory ownership then depended on the
            # connected-component label order, which changes under translation. That
            # is a transformation-dependent misclassification, not a PA_04 quirk.
            closed_comp = cv2.morphologyEx(
                comp.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)
            ).astype(bool)

            # Must touch hair or braid
            touches_hair = np.any(comp & hair_mask) or np.any(comp & hair_dil) or np.any(closed_comp & hair_dil)
            # Lateral accessories (|cx - fcx| >= 0.16*fw) or top-of-head barrettes
            is_lateral = abs(cx - fcx) >= 0.16 * fw
            is_crown = cy < fy1 + fh * 0.20
            is_near_head = cy <= chin_y + fh * 0.28

            comp_rgb = rgb[closed_comp]
            med_rgb = np.median(comp_rgb, axis=0).astype(np.uint8) if len(comp_rgb) > 0 else np.array([0, 0, 0], dtype=np.uint8)

            # Filter out ambient backdrop, matting fringe, or natural dull scalp hair:
            comp_hsv = cv2.cvtColor(np.array([[med_rgb]], np.uint8), cv2.COLOR_RGB2HSV)[0, 0]
            if is_colored_bg:
                h_diff_bg = min(abs(int(comp_hsv[0]) - int(bg_hsv_est[0])), 180 - abs(int(comp_hsv[0]) - int(bg_hsv_est[0])))
                comp_dist_bg = float(np.linalg.norm(med_rgb.astype(float) - bg_rgb_est))
                if h_diff_bg <= 18 and comp_dist_bg < 65.0:
                    continue  # Backdrop spill / hair fringe
            else:
                if float(np.linalg.norm(med_rgb.astype(float) - bg_rgb_est)) < 40.0:
                    continue
                if comp_hsv[1] < 35 and comp_hsv[2] > 185:
                    continue  # White/light backdrop

            # Filter natural scalp hair (low saturation dull brown/black/grey hair):
            r_c, g_c, b_c = int(med_rgb[0]), int(med_rgb[1]), int(med_rgb[2])
            max_c, min_c = max(r_c, g_c, b_c), min(r_c, g_c, b_c)
            sat_ratio = (max_c - min_c) / max(1, max_c)
            is_dull_scalp_hair = (max_c < 125) and (sat_ratio < 0.52) and (r_c - g_c < 32) and (g_c - b_c < 25)
            if is_dull_scalp_hair:
                continue

            obj_entry = {
                "id": idx,
                "area": int(np.sum(closed_comp)),
                "centroid": (float(cx), float(cy)),
                "bbox": (
                    int(stats[idx, cv2.CC_STAT_LEFT]),
                    int(stats[idx, cv2.CC_STAT_TOP]),
                    int(stats[idx, cv2.CC_STAT_WIDTH]),
                    int(stats[idx, cv2.CC_STAT_HEIGHT]),
                ),
                "median_rgb": med_rgb.tolist(),
                "mask": closed_comp,
            }

            # Distinguish genuine hair accessories from chest badges / garment details:
            # Hair bows, ribbons, clips, and braid accessories touch hair and are located at crown or lateral braids
            if touches_hair and (is_crown or is_lateral):
                # V13.3.13: Treat vibrant (HSV-S > 60), large (> 200px) components as
                # braid accessories even when they are not strictly lateral.
                # A floral bow that shifts toward the face centre after a horizontal
                # translation passes all evidence tests for a genuine bow but fails
                # is_lateral (|cx - fcx| < 0.16*fw). The crown path would then reject
                # it because its centroid overlaps the vest. Use the braid-accessory
                # ownership rules (which handle garment overlap correctly) for any
                # large vibrant component that touches the hair proximity band.
                is_vibrant_comp = int(comp_hsv[1]) > 60
                is_braid_accessory = (is_lateral and (cy > chin_y)) or (
                    is_vibrant_comp and int(np.sum(comp)) > 200 and np.any(comp & hair_dil)
                )
                if is_braid_accessory:
                    # Braid accessory (floral bow, ribbons, hair ties):
                    # Multi-cue constrained ownership (V13.3.12):
                    # Separation: candidate discovery, semantic ownership, boundary refinement.
                    #
                    # Rule: A genuine bow may COVER hair and extend beyond its silhouette.
                    # Do NOT reject solely on direct core-hair overlap failure.
                    # Instead apply evidence scoring: positives (touches dilated hair, semantic acc,
                    # vibrant colour, small area) vs negatives (medial torso, deep clothing bleed).
                    core_hair_px = int(np.sum(closed_comp & hair_mask))
                    comp_area = int(np.sum(closed_comp))
                    touches_dil = np.any(closed_comp & hair_dil)

                    # Hard reject: component sits squarely in medial chest zone AND has
                    # zero contact with the dilated hair proximity band — not an accessory.
                    is_medial_chest = (abs(cx - fcx) < 0.28 * fw) and np.any(closed_comp & all_garment)
                    if is_medial_chest and not touches_dil:
                        rejected_clothing_mask |= (closed_comp & all_garment)
                        continue

                    # Soft reject: tiny core hair and mostly inside clothing (high clothing ratio)
                    cloth_overlap_px = int(np.sum(closed_comp & all_garment))
                    cloth_ratio = cloth_overlap_px / float(max(1, comp_area))
                    # If >80% of the component is pure clothing AND no core hair contact AND
                    # centroid is medial — reject as dress fabric
                    if cloth_ratio > 0.80 and core_hair_px == 0 and abs(cx - fcx) < 0.35 * fw:
                        rejected_clothing_mask |= (closed_comp & all_garment)
                        continue

                    # 2. Distance-to-hair boundary stripping (V13.3.11, retained):
                    # Strip pixels that extend >12px into clothing away from the core hair.
                    # Increased from 6px to 12px: genuine bows can partially overlap garment.
                    #
                    # V13.3.13: skip distance-to-hair stripping entirely for high-saturation
                    # (floral/decorative) accessories — genuine bows have vibrant colour
                    # (HSV saturation > 80) and can extend over garment fabric without
                    # being clothing themselves. The colour distinguishes them from garment.
                    # Only apply distance stripping to dull-coloured accessories that could
                    # be misidentified garment trimmings (sat <= 80).
                    is_vibrant_accessory = int(comp_hsv[1]) > 80  # HSV sat > 80/255
                    if not is_vibrant_accessory:
                        medial_cloth = all_garment & (np.abs(np.arange(w)[None, :] - fcx) < 0.32 * fw)
                        deep_clothing_bleed = closed_comp & (medial_cloth & (dist_to_hair > 12.0))
                        # Only reject non-hair-touching bleed
                        deep_clothing_bleed &= ~(closed_comp & hair_dil)
                        rejected_clothing_mask |= deep_clothing_bleed

                        # Uncertain boundary: transition band [6px..12px] from hair inside garment
                        uncertain_band = closed_comp & all_garment & (dist_to_hair > 6.0) & (dist_to_hair <= 12.0)
                        uncertain_ownership_mask |= uncertain_band

                        clean_comp = closed_comp & ~face_mask & ~neck_mask & ~deep_clothing_bleed
                    else:
                        # Vibrant accessory: preserve all pixels, only exclude face/neck
                        clean_comp = closed_comp & ~face_mask & ~neck_mask
                    if np.sum(clean_comp) >= 20:
                        accessory_mask |= clean_comp
                        obj_entry["mask"] = clean_comp
                        obj_entry["area"] = int(np.sum(clean_comp))
                        accessory_objects.append(obj_entry)
                        if _is_sprawling_shape(obj_entry["bbox"]) or _is_dominated_by_unsupported_saturation(
                            clean_comp, sat85_hue_unsupported
                        ):
                            uncertain_ownership_mask |= clean_comp
                else:
                    # Crown/upper accessories (hairpins, clips, barrettes):
                    # Must be discrete ornaments, NOT natural scalp hair highlights.
                    cloth_overlap = np.sum(closed_comp & all_garment & ~hair_mask)
                    comp_area = np.sum(closed_comp)
                    if comp_area > 0 and (cloth_overlap / float(comp_area)) > 0.30:
                        rejected_clothing_mask |= (closed_comp & all_garment)
                        continue  # Rejected source dress contamination

                    # Exclude skin and clothing; require chromatic distinction from natural scalp hair
                    clean_comp = closed_comp & ~face_mask & ~neck_mask & ~all_garment
                    # This branch decides on a whole object. The optional
                    # experiment uses the existing component HSV predicate.
                    crown_vibrancy = is_vibrant_comp if experimental_scalar_crown_vibrancy else is_vibrant
                    if np.sum(clean_comp) >= 25 and (sat_ratio > 0.35 or bool(np.any(crown_vibrancy))):
                        accessory_mask |= clean_comp
                        obj_entry["mask"] = clean_comp
                        obj_entry["area"] = int(np.sum(clean_comp))
                        accessory_objects.append(obj_entry)
                        if _is_sprawling_shape(obj_entry["bbox"]) or _is_dominated_by_unsupported_saturation(
                            clean_comp, sat85_hue_unsupported
                        ):
                            uncertain_ownership_mask |= clean_comp
            elif not touches_hair and cy > chin_y + fh * 0.28 and np.any(closed_comp & schp_cloth):
                # An emblem, patch, or school badge on the chest / torso garment away from hair
                badge_mask |= closed_comp
                badge_objects.append(obj_entry)

        logger.info(
            "[IDENTITY_EXTRACTOR] Semantic hair accessory extraction: found %d hair accessory object(s) (%d px), %d garment badge(s) (%d px), rejected %d cloth px",
            len(accessory_objects),
            int(np.sum(accessory_mask)),
            len(badge_objects),
            int(np.sum(badge_mask)),
            int(np.sum(rejected_clothing_mask)),
        )

        diag_masks = {
            "raw_bisenet_hair": (bisenet_parsing == 17) if bisenet_parsing is not None else np.zeros((h, w), dtype=bool),
            "raw_schp_hair": (schp_labels == 2),
            "orig_upper_clothing": all_garment,
            "accessory_candidates": candidate_map,
            "hair_proximity": hair_dil,
            "accepted_accessories": accessory_mask,
            "rejected_clothing": rejected_clothing_mask,
            "uncertain_ownership": uncertain_ownership_mask,
            "joint_hair_acc_alpha": (hair_mask | accessory_mask),
        }
        return accessory_mask, accessory_objects, badge_mask, badge_objects, diag_masks

    def extract(
        self,
        immutable_original_rgb: np.ndarray,
        face_bbox: Optional[Tuple[int, int, int, int]] = None,
        face_landmarks: Optional[np.ndarray] = None,
        job_id: str = "identity_layer",
        debug_dir: Optional[Path] = None,
        save_debug: bool = True,
        conditioning_strategy: str = "original_baseline",
        parse_data: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Extract verified clean identity layer."""
        if isinstance(face_bbox, dict):
            parse_data = face_bbox
            face_bbox = None

        if parse_data is None:
            parse_data = semantic_parser.parse_source(
                immutable_original_rgb,
                face_bbox=face_bbox,
                job_id=job_id,
            )

        h, w = immutable_original_rgb.shape[:2]
        schp_labels = parse_data["schp_labels"]
        schp_probs = parse_data.get("schp_probs")
        bisenet_res = parse_data["bisenet_res"]
        bisenet_p = bisenet_res.get("parsing")
        birefnet_alpha = parse_data.get("birefnet_alpha")

        # Determine anatomical face geometry and chin landmark
        from pipelines.uniform_swap.garment_registrar import garment_registrar
        app = garment_registrar._get_app()
        src_faces = app.get(cv2.cvtColor(immutable_original_rgb, cv2.COLOR_RGB2BGR)) if app is not None else None
        if src_faces and len(src_faces) > 0:
            main_f = max(src_faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
            fx1, fy1, fx2, fy2 = (int(v) for v in main_f.bbox)
            chin_y = int(main_f.bbox[3])
            fcx = float(fx1 + fx2) * 0.5
            fw = max(1.0, float(fx2 - fx1))
            fh = max(1.0, float(fy2 - fy1))
        elif face_bbox is not None:
            fx1, fy1, fx2, fy2 = face_bbox
            fw = max(1.0, float(fx2 - fx1))
            fh = max(1.0, float(fy2 - fy1))
            fcx = float(fx1 + fx2) * 0.5
            chin_y = int(fy1 + fh * 0.88)
        else:
            fx1, fy1, fx2, fy2 = int(w * 0.25), int(h * 0.15), int(w * 0.75), int(h * 0.55)
            fw = max(1.0, float(fx2 - fx1))
            fh = max(1.0, float(fy2 - fy1))
            fcx = float(fx1 + fx2) * 0.5
            chin_y = int(fy1 + fh * 0.88)

        # 1. Protected Continuous Head & Neck Anatomy (V13.3.7):
        # BiSeNet classes: 1 (skin), 2..6, 9..13 (facial features), 7,8 (ears), 14 (neck)
        # SCHP classes: 13 (Face/Neck), 3 (Ears)
        # CRITICAL V13.3.7 RULE: Never sever head and neck using a horizontal landmark line.
        # Authentic head and neck are ONE continuous anatomical asset.
        if bisenet_p is not None:
            bisenet_face = np.isin(bisenet_p, tuple(BISENET_PROTECTED_FACE))
            bisenet_ears = np.isin(bisenet_p, tuple(BISENET_EARS))
            bisenet_neck = (bisenet_p == 14)
            bisenet_all_skin = bisenet_face | bisenet_ears | bisenet_neck
        else:
            bisenet_face = (schp_labels == 13) & (np.arange(h)[:, None] <= chin_y)
            bisenet_ears = (schp_labels == 3)
            bisenet_neck = (schp_labels == 13) & (np.arange(h)[:, None] > chin_y)
            bisenet_all_skin = (schp_labels == 13) | (schp_labels == 3)

        # Exclude source clothing (UpperClothes, Dress, Coat, etc.)
        schp_cloth = np.isin(schp_labels, tuple(SCHP_CLOTHING_CLASSES))
        bisenet_cloth = np.isin(bisenet_p, tuple(BISENET_CLOTH)) if bisenet_p is not None else np.zeros((h, w), dtype=bool)
        src_cloth = schp_cloth | bisenet_cloth

        # Continuous authentic head-neck skin asset
        authentic_head_neck_mask = bisenet_all_skin & ~src_cloth
        if birefnet_alpha is not None:
            authentic_head_neck_mask &= (birefnet_alpha > 35)

        # Retain connected component containing facial center
        num_sk, sk_labels, sk_stats, sk_centroids = cv2.connectedComponentsWithStats(authentic_head_neck_mask.astype(np.uint8))
        if num_sk > 1:
            main_sk_comp = np.zeros((h, w), dtype=bool)
            for s_idx in range(1, num_sk):
                scx, scy = sk_centroids[s_idx]
                s_area = sk_stats[s_idx, cv2.CC_STAT_AREA]
                # Keep main component containing face center or significant head/neck area
                if (abs(scx - fcx) < fw * 0.75 and scy < chin_y + fh) or s_area >= 500:
                    main_sk_comp |= (sk_labels == s_idx)
            if np.any(main_sk_comp):
                authentic_head_neck_mask = main_sk_comp

        # Maintain semantic face vs neck masks as soft anatomical attributes, NOT cutting boundaries
        orig_face_mask = authentic_head_neck_mask & (np.arange(h)[:, None] <= chin_y + 15)
        orig_ears_mask = bisenet_ears & authentic_head_neck_mask
        orig_neck_mask = authentic_head_neck_mask & (np.arange(h)[:, None] > chin_y)

        # Dynamic neck visibility classification (FIX 2)
        neck_px = int(np.count_nonzero(orig_neck_mask))
        neck_ys = np.where(orig_neck_mask)[0]
        neck_h = int(neck_ys.max() - neck_ys.min()) if len(neck_ys) > 0 else 0
        if neck_px >= 3500 and neck_h >= 0.14 * fh:
            neck_cls = "fully_visible_neck"
        elif neck_px >= 800 or neck_h >= 0.06 * fh:
            neck_cls = "partially_visible_neck"
        else:
            neck_cls = "occluded_neck"

        # 3. Hair & Braids
        schp_hair = (schp_labels == 2)
        bisenet_hair = (bisenet_p == 17) if bisenet_p is not None else schp_hair
        hair_candidates = (schp_hair | bisenet_hair) & ~orig_face_mask & ~orig_ears_mask & ~orig_neck_mask
        if birefnet_alpha is not None:
            hair_candidates &= (birefnet_alpha > 20)

        # Connectivity to scalp ensures genuine long hair / braids are retained
        scalp = (np.arange(h)[:, None] <= chin_y + fh * 0.20) & (schp_hair | bisenet_hair)
        num_h, h_labels, h_stats, _ = cv2.connectedComponentsWithStats(hair_candidates.astype(np.uint8))
        orig_hair_mask = np.zeros((h, w), dtype=bool)
        for idx in range(1, num_h):
            comp = (h_labels == idx)
            if np.any(comp & scalp) or h_stats[idx, cv2.CC_STAT_AREA] >= 200:
                orig_hair_mask |= comp

        # 4. Hair Accessories vs School Badges / Emblems
        orig_acc_mask, acc_objects, badge_mask, badge_objects, diag_masks = self.extract_semantic_hair_accessories(
            immutable_original_rgb,
            hair_mask=orig_hair_mask,
            face_mask=orig_face_mask,
            neck_mask=orig_neck_mask,
            schp_labels=schp_labels,
            bisenet_parsing=bisenet_p,
            birefnet_alpha=birefnet_alpha,
            face_bbox=(fx1, fy1, fx2, fy2),
            **({"experimental_scalar_crown_vibrancy": True}
               if parse_data.get("experimental_scalar_crown_vibrancy") else {}),
        )

        # 4a. V13.3.13 §2 — EXPERIMENTAL staged accessory discovery (Configuration E).
        #
        # Opt-in only, via UNIFORM_SWAP_EXPERIMENTAL_ACCESSORY_DISCOVERY=1 or
        # parse_data["experimental_accessory_discovery"]. Production default is
        # unchanged: the legacy result above is delivered untouched.
        #
        # Measured basis: ~95% of the accessory pixels lost under translation
        # never become candidates at all (4,999 of 5,255 px), and candidate
        # recall falls 0.7979 -> 0.5447 for a 25x20 px shift. The replacement
        # treats hair overlap as evidence rather than a prerequisite.
        #
        # This REPLACES the legacy mask when enabled rather than unioning with
        # it: a union would silently reinstate the legacy vibrant-accessory
        # bypass that §2 requires removed from the experimental path.
        if _experimental_discovery_enabled(parse_data):
            exp_result = self._run_experimental_accessory_discovery(
                rgb=immutable_original_rgb,
                hair_mask=orig_hair_mask,
                garment_mask=np.isin(schp_labels, tuple(SCHP_CLOTHING_CLASSES))
                | (np.isin(bisenet_p, tuple(BISENET_CLOTH)) if bisenet_p is not None
                   else np.zeros((h, w), dtype=bool)),
                face_mask=orig_face_mask,
                neck_mask=orig_neck_mask,
                parse_data=parse_data,
                birefnet_alpha=birefnet_alpha,
                face_center=(fcx, float(fy1 + fy2) * 0.5),
                face_height=fh,
                face_width=fw,
                chin_y=float(chin_y),
            )
            if exp_result is not None:
                legacy_acc_px = int(np.sum(orig_acc_mask))
                orig_acc_mask = exp_result["accessory_mask"]
                acc_objects = exp_result["accessory_objects"]
                diag_masks = {**(diag_masks or {}), **exp_result["diagnostic_masks"]}
                diag_masks["legacy_accessory_mask"] = exp_result["legacy_mask"]
                logger.info(
                    "[IDENTITY_EXTRACTOR][EXPERIMENTAL_D] Accessory ownership replaced: "
                    "legacy %d px -> experimental %d px (%d accepted, %d rejected, "
                    "%d uncertain components)",
                    legacy_acc_px, int(np.sum(orig_acc_mask)),
                    exp_result["counts"]["accepted"],
                    exp_result["counts"]["rejected"],
                    exp_result["counts"]["uncertain"],
                )

        # Protect accessories first: accessories merge into hair/identity
        orig_hair_mask |= orig_acc_mask

        # 4b. Forehead Bindi / Tilak Mark Detection (Section 3)
        # Bindi is a compact round/oval ornamental red/dark mark between the eyebrows
        bindi_y1 = int(fy1 + fh * 0.38)
        bindi_y2 = int(fy1 + fh * 0.52)
        bindi_x1 = int(fcx - fw * 0.08)
        bindi_x2 = int(fcx + fw * 0.08)
        forehead_roi = immutable_original_rgb[bindi_y1:bindi_y2, bindi_x1:bindi_x2]

        has_bindi = False
        bindi_mask = np.zeros((h, w), dtype=bool)
        bindi_rgb = None
        bindi_bbox = None
        if forehead_roi.size > 0:
            br = forehead_roi[:, :, 0].astype(int)
            bg = forehead_roi[:, :, 1].astype(int)
            bb = forehead_roi[:, :, 2].astype(int)
            is_b_cand = (br > 110) & (bg < 55) & (bb < 55) & ((br - bg) > 65)
            num_b, b_labels, b_stats, b_centroids = cv2.connectedComponentsWithStats(is_b_cand.astype(np.uint8))
            for idx in range(1, num_b):
                area = b_stats[idx, cv2.CC_STAT_AREA]
                w_c = b_stats[idx, cv2.CC_STAT_WIDTH]
                h_c = b_stats[idx, cv2.CC_STAT_HEIGHT]
                aspect = w_c / max(1.0, float(h_c))
                # Must be compact and near the center of the forehead ROI
                c_x = b_centroids[idx][0]
                c_y = b_centroids[idx][1]
                dist_from_roi_center = np.hypot(c_x - (bindi_x2 - bindi_x1) * 0.5, c_y - (bindi_y2 - bindi_y1) * 0.5)
                if 20 <= area <= 450 and 0.5 <= aspect <= 2.0 and dist_from_roi_center < fw * 0.06:
                    has_bindi = True
                    b_comp = (b_labels == idx)
                    bindi_mask[bindi_y1:bindi_y2, bindi_x1:bindi_x2] = b_comp
                    bindi_rgb = [int(np.median(br[b_comp])), int(np.median(bg[b_comp])), int(np.median(bb[b_comp]))]
                    bindi_bbox = (
                        int(bindi_x1 + b_stats[idx, cv2.CC_STAT_LEFT]),
                        int(bindi_y1 + b_stats[idx, cv2.CC_STAT_TOP]),
                        int(bindi_x1 + b_stats[idx, cv2.CC_STAT_LEFT] + b_stats[idx, cv2.CC_STAT_WIDTH]),
                        int(bindi_y1 + b_stats[idx, cv2.CC_STAT_TOP] + b_stats[idx, cv2.CC_STAT_HEIGHT]),
                    )
                    logger.info("[IDENTITY_EXTRACTOR] Forehead bindi detected (%d px, RGB=%s, bbox=%s)", area, bindi_rgb, bindi_bbox)
                    break

        # 4c. Source-Aware Left/Right Ear & Authentic Earring Detection (V12.8 Addendum)
        has_earrings = False
        earring_mask = np.zeros((h, w), dtype=bool)
        left_ear_mask = np.zeros((h, w), dtype=bool)
        right_ear_mask = np.zeros((h, w), dtype=bool)
        left_ear_visible = False
        right_ear_visible = False
        left_earring_detected = False
        right_earring_detected = False

        # Check hair length relative to chin for hairstyle-aware accessory gating
        hair_below_chin_ratio = -0.5
        if np.any(orig_face_mask) and np.any(orig_hair_mask):
            y_f, _ = np.where(orig_face_mask)
            f_chin_y = y_f.max()
            f_height = max(1.0, float(y_f.max() - y_f.min()))
            y_h, _ = np.where(orig_hair_mask)
            hair_bottom = y_h.max()
            hair_below_chin_ratio = float(hair_bottom - f_chin_y) / f_height

        if np.any(orig_ears_mask):
            left_ear_mask = orig_ears_mask & (np.arange(w)[None, :] < fcx)
            right_ear_mask = orig_ears_mask & (np.arange(w)[None, :] >= fcx)
            left_ear_visible = bool(np.sum(left_ear_mask) >= 120)
            right_ear_visible = bool(np.sum(right_ear_mask) >= 120)

            # V12.9: Objective left/right ear jewelry detection without gender or hair heuristics
            if left_ear_visible or right_ear_visible:
                hsv = cv2.cvtColor(immutable_original_rgb, cv2.COLOR_RGB2HSV)
                gray = cv2.cvtColor(immutable_original_rgb, cv2.COLOR_RGB2GRAY)
                lap = np.abs(cv2.Laplacian(gray, cv2.CV_64F))

                for ear_side, ear_m in [("left", left_ear_mask), ("right", right_ear_mask)]:
                    if not np.any(ear_m) or np.sum(ear_m) < 120:
                        continue
                    ey, ex = np.where(ear_m)
                    ey1, ey2 = int(ey.min()), int(ey.max())
                    ex1, ex2 = int(ex.min()), int(ex.max())
                    eh = max(1.0, float(ey2 - ey1))

                    # Earlobe zone (lower 35% of ear cartilage down to 10% below cartilage)
                    lobe_y = int(ey1 + 0.65 * eh)
                    dangle_y2 = min(h, int(ey2 + 0.10 * eh))
                    lobe_zone = (
                        (np.arange(h)[:, None] >= lobe_y) &
                        (np.arange(h)[:, None] <= dangle_y2) &
                        (np.arange(w)[None, :] >= ex1 - 5) &
                        (np.arange(w)[None, :] <= ex2 + 5)
                    )
                    search_m = (ear_m | (orig_ears_mask | orig_acc_mask)) & lobe_zone

                    # Discard white background
                    not_bg = ~((immutable_original_rgb[:, :, 0] > 230) &
                               (immutable_original_rgb[:, :, 1] > 230) &
                               (immutable_original_rgb[:, :, 2] > 230))

                    # Authentic ear jewelry:
                    # 1. Gold / amber / colored stone: Hue 12..48, Sat >= 75, Val >= 100
                    gold_gem = (hsv[:, :, 0] >= 12) & (hsv[:, :, 0] <= 48) & (hsv[:, :, 1] >= 75) & (hsv[:, :, 2] >= 100)
                    # 2. Bright silver / diamond / pearl stud: high brightness with sharp edge contrast (not soft skin)
                    bright_stud = (hsv[:, :, 2] >= 215) & (lap >= 22.0)
                    # 3. Vibrant colored jewel: Sat >= 110, Val >= 80
                    vibrant_gem = (hsv[:, :, 1] >= 110) & (hsv[:, :, 2] >= 80)

                    is_jewelry = search_m & not_bg & (gold_gem | bright_stud | vibrant_gem)

                    num_c, c_lbls, c_stats, _ = cv2.connectedComponentsWithStats(is_jewelry.astype(np.uint8))
                    for c_idx in range(1, num_c):
                        c_area = c_stats[c_idx, cv2.CC_STAT_AREA]
                        if 15 <= c_area <= 650:
                            comp_m = (c_lbls == c_idx)
                            earring_mask |= comp_m
                            if ear_side == "left":
                                left_earring_detected = True
                            else:
                                right_earring_detected = True

                has_earrings = bool(left_earring_detected or right_earring_detected)
                if has_earrings:
                    logger.info(
                        "[IDENTITY_EXTRACTOR] Authentic earrings confirmed: left=%s, right=%s (earring_px=%d)",
                        left_earring_detected, right_earring_detected, int(np.sum(earring_mask))
                    )
                else:
                    logger.info("[IDENTITY_EXTRACTOR] Ears visible; confirmed NO authentic earrings.")

        # 4d. Validated Individual Bow & Hair Accessory Objects (V13.3.3 Generalized Instance Correspondence)
        individual_bows = []
        has_confirmed_bows = False
        if acc_objects:
            for obj in acc_objects:
                a_area = obj["area"]
                if a_area < 60:
                    continue
                c_x, c_y = obj["centroid"]
                side_tag = "left_bow" if c_x < fcx else "right_bow"
                if c_y < fy1 + 0.20 * fh:
                    side_tag = "crown_accessory"
                elif c_y > chin_y + 0.20 * fh:
                    side_tag = f"{side_tag}_tail"
                elif abs(c_x - fcx) > 0.40 * fw:
                    side_tag = f"{side_tag}_lateral"

                individual_bows.append({
                    "name": f"{side_tag}_{len(individual_bows)+1}",
                    "mask": obj["mask"],
                    "area": int(a_area),
                    "centroid": [float(c_x), float(c_y)],
                    "median_rgb": obj["median_rgb"],
                    "bbox": obj["bbox"],
                })

            has_confirmed_bows = bool(len(individual_bows) > 0)
            if has_confirmed_bows:
                logger.info(
                    "[IDENTITY_EXTRACTOR] Confirmed %d authentic hair accessory object(s): %s",
                    len(individual_bows), [b["name"] for b in individual_bows]
                )

        # 4e. Foreground Braids Overlapping Garment (Section 2, 3)
        braid_overlap_garment = orig_hair_mask & (np.arange(h)[:, None] >= chin_y)

        # 5. Original Clothing / Garment Mask according to audited ontology
        schp_cloth = np.isin(schp_labels, tuple(SCHP_CLOTHING_CLASSES))
        bisenet_cloth = np.isin(bisenet_p, tuple(BISENET_CLOTH)) if bisenet_p is not None else np.zeros((h, w), dtype=bool)

        # Torso clothing fallback: only foreground below chin that is NOT authentic neck, face, hair, or accessories
        if birefnet_alpha is not None:
            fg_alpha = (birefnet_alpha > 120)
            torso_cloth = fg_alpha & (np.arange(h)[:, None] >= chin_y) & ~orig_neck_mask & ~orig_face_mask & ~orig_hair_mask & ~orig_acc_mask
        else:
            torso_cloth = np.zeros((h, w), dtype=bool)

        orig_garment_mask = (schp_cloth | bisenet_cloth | torso_cloth | badge_mask) & ~orig_face_mask & ~orig_neck_mask & ~orig_hair_mask & ~orig_acc_mask

        # Validation info
        val_issues = []
        if np.count_nonzero(orig_face_mask) < 2000:
            val_issues.append("insufficient_face_pixels")
        is_valid = len(val_issues) == 0

        # Build rgb_provenance_overlay (10th diagnostic mask)
        prov_overlay = immutable_original_rgb.copy().astype(float)
        prov_colors = np.zeros_like(prov_overlay)
        prov_weights = np.zeros((h, w, 1), dtype=float)

        # Garment: Slate blue
        g_mask = orig_garment_mask[:, :, None]
        prov_colors = np.where(g_mask, [60, 120, 220], prov_colors)
        prov_weights = np.where(g_mask, 0.45, prov_weights)

        # Head-Neck skin: Peach/Tan
        sk_mask = authentic_head_neck_mask[:, :, None]
        prov_colors = np.where(sk_mask, [240, 180, 140], prov_colors)
        prov_weights = np.where(sk_mask, 0.40, prov_weights)

        # Scalp hair & braid: Brown
        h_mask = orig_hair_mask[:, :, None]
        prov_colors = np.where(h_mask, [80, 50, 40], prov_colors)
        prov_weights = np.where(h_mask, 0.50, prov_weights)

        # Accepted accessories: Bright magenta
        a_mask = orig_acc_mask[:, :, None]
        prov_colors = np.where(a_mask, [255, 40, 160], prov_colors)
        prov_weights = np.where(a_mask, 0.65, prov_weights)

        # Rejected clothing: Red
        if "rejected_clothing" in diag_masks:
            r_mask = diag_masks["rejected_clothing"][:, :, None]
            prov_colors = np.where(r_mask, [220, 40, 40], prov_colors)
            prov_weights = np.where(r_mask, 0.60, prov_weights)

        # Uncertain boundary: Amber/Yellow
        if "uncertain_ownership" in diag_masks:
            u_mask = diag_masks["uncertain_ownership"][:, :, None]
            prov_colors = np.where(u_mask, [240, 220, 40], prov_colors)
            prov_weights = np.where(u_mask, 0.55, prov_weights)

        blended_prov = (prov_overlay * (1.0 - prov_weights) + prov_colors * prov_weights).clip(0, 255).astype(np.uint8)
        diag_masks["rgb_provenance_overlay"] = blended_prov

        if debug_dir is not None:
            d_path = Path(debug_dir)
            d_path.mkdir(parents=True, exist_ok=True)
            Image.fromarray(diag_masks["raw_bisenet_hair"].astype(np.uint8) * 255).save(d_path / "01_raw_bisenet_hair.png")
            Image.fromarray(diag_masks["raw_schp_hair"].astype(np.uint8) * 255).save(d_path / "02_raw_schp_hair.png")
            Image.fromarray(diag_masks["orig_upper_clothing"].astype(np.uint8) * 255).save(d_path / "03_orig_upper_clothing.png")
            Image.fromarray(diag_masks["accessory_candidates"].astype(np.uint8) * 255).save(d_path / "04_accessory_candidates.png")
            Image.fromarray(diag_masks["hair_proximity"].astype(np.uint8) * 255).save(d_path / "05_hair_proximity.png")
            Image.fromarray(diag_masks["accepted_accessories"].astype(np.uint8) * 255).save(d_path / "06_accepted_accessories.png")
            Image.fromarray(diag_masks["rejected_clothing"].astype(np.uint8) * 255).save(d_path / "07_rejected_clothing.png")
            Image.fromarray(diag_masks["uncertain_ownership"].astype(np.uint8) * 255).save(d_path / "08_uncertain_ownership.png")
            Image.fromarray(diag_masks["joint_hair_acc_alpha"].astype(np.uint8) * 255).save(d_path / "09_joint_hair_acc_alpha.png")
            Image.fromarray(diag_masks["rgb_provenance_overlay"]).save(d_path / "10_rgb_provenance_overlay.png")

        result = {
            "authentic_head_neck_mask": authentic_head_neck_mask,
            "original_skin_mask": authentic_head_neck_mask,
            "original_face_mask": orig_face_mask,
            "original_ears_mask": orig_ears_mask,
            "original_neck_mask": orig_neck_mask,
            "original_hair_mask": orig_hair_mask,
            "original_accessory_mask": orig_acc_mask,
            "diagnostic_masks": diag_masks,
            "accessory_objects": acc_objects,
            "original_badge_mask": badge_mask,
            "badge_objects": badge_objects,
            "original_garment_mask": orig_garment_mask,
            "has_bindi": has_bindi,
            "bindi_mask": bindi_mask,
            "bindi_rgb": bindi_rgb,
            "bindi_bbox": bindi_bbox,
            "has_earrings": has_earrings,
            "earring_mask": earring_mask,
            "left_ear_visible": left_ear_visible,
            "right_ear_visible": right_ear_visible,
            "left_earring_detected": left_earring_detected,
            "right_earring_detected": right_earring_detected,
            "has_confirmed_bows": has_confirmed_bows,
            "has_accessories": (len(acc_objects) > 0 or has_confirmed_bows),
            "individual_bows": individual_bows,
            "braid_overlap_garment": braid_overlap_garment,
            "face_bbox": (fx1, fy1, fx2, fy2),
            "full_person_alpha": birefnet_alpha,
            "birefnet_alpha": birefnet_alpha,
            "neck_classification": neck_cls,
            "selected_strategy": conditioning_strategy,
            "metrics": {
                "chin_y": chin_y,
                "lowest_neck_y": int(neck_ys.max()) if len(neck_ys) > 0 else chin_y,
                "neck_pixels": neck_px,
                "face_bbox": (fx1, fy1, fx2, fy2),
                "face_center_x": fcx,
                "face_width": fw,
                "face_height": fh,
            },
            "validation": {
                "is_valid": is_valid,
                "issues": val_issues,
                "metrics": {"neck_pixels": neck_px},
            },
            # V13.3.12: Expose diagnostic ownership masks for validator quality gates
            "rejected_clothing_mask": diag_masks.get("rejected_clothing"),
            "uncertain_ownership_mask": diag_masks.get("uncertain_ownership"),
        }

        logger.info(
            "[IDENTITY_EXTRACTOR] Identity extracted: valid=%s, neck_cls=%s, neck_px=%d, acc_objects=%d",
            is_valid, neck_cls, neck_px, len(acc_objects),
        )
        return result


# Global singleton instance
identity_extractor = IdentityExtractor()
