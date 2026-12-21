"""Anatomical Garment Registration & Semantic Component Decomposition Engine (V13.3.3).

Registers raw generated uniform components (collar, tie knot, placket, shoulders)
onto authentic source student anatomy using 2D similarity/affine landmark transformation.
Eliminates collar erasure, missing tie knots, rectangular seams, and pasted-face artifacts.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


@dataclass
class GarmentComponents:
    """Decomposed semantic garment elements extracted from raw candidate."""
    raw_rgb: np.ndarray
    garment_mask: np.ndarray               # (H, W) bool: whole garment silhouette
    collar_lapels_mask: np.ndarray         # (H, W) bool: left & right collar lapels
    tie_knot_mask: np.ndarray              # (H, W) bool: tie knot & tie blade
    collar_opening_mask: np.ndarray        # (H, W) bool: throat opening between lapels
    body_mask: np.ndarray                  # (H, W) bool: torso, placket, shoulders, sleeves
    raw_face_chin_y: int
    raw_face_height: float
    raw_face_center_x: float


@dataclass
class RegisteredGarment:
    """Anatomically aligned garment components in source coordinate space."""
    warped_rgb: np.ndarray                 # (H_src, W_src, 3) uint8
    warped_alpha: np.ndarray               # (H_src, W_src) uint8 [0, 255]
    collar_lapels_mask: np.ndarray         # (H_src, W_src) bool
    tie_knot_mask: np.ndarray              # (H_src, W_src) bool
    collar_opening_mask: np.ndarray        # (H_src, W_src) bool
    body_mask: np.ndarray                  # (H_src, W_src) bool
    registration_matrix: np.ndarray        # (2, 3) float64
    scale: float
    dx: float
    dy: float


class GarmentRegistrar:
    """Manages garment decomposition, landmark transformation, and anatomical alignment."""

    def __init__(self) -> None:
        self._insight_app = None

    def _get_app(self):
        # YuNet+SFace (commercially admitted) mimics InsightFace's .get()
        # surface (.bbox, .kps, .normed_embedding) -- see phase2_planner.py's
        # _AdmittedFaceApp. Real InsightFace is non-commercially licensed and
        # its loader is hard-blocked.
        if self._insight_app is None:
            try:
                from pipelines.phase2_planner import get_admitted_face_app
                self._insight_app = get_admitted_face_app()
            except Exception as e:
                logger.warning("[GARMENT_REGISTRAR] Could not load admitted face app: %s", e)
        return self._insight_app

    def extract_landmarks(
        self,
        image_rgb: np.ndarray,
        fallback_bbox: Optional[Tuple[float, float, float, float]] = None,
        fallback_chin_y: Optional[int] = None,
    ) -> Optional[np.ndarray]:
        """Extract 5 primary facial landmarks (pupils, nose tip, mouth corners)."""
        app = self._get_app()
        if app is not None:
            try:
                bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
                faces = app.get(bgr)
                if faces and len(faces) > 0:
                    main_face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
                    if hasattr(main_face, "kps") and main_face.kps is not None and len(main_face.kps) >= 5:
                        return main_face.kps[:5].astype(np.float64)
            except Exception as e:
                logger.warning("[GARMENT_REGISTRAR] InsightFace landmark extraction failed: %s", e)

        # Geometrical fallback from bounding box if available
        if fallback_bbox is not None:
            x1, y1, x2, y2 = fallback_bbox
            w = max(1.0, float(x2 - x1))
            h = max(1.0, float(y2 - y1))
            cx = float(x1 + x2) * 0.5
            kps = np.array([
                [cx - 0.20 * w, y1 + 0.38 * h],  # left eye
                [cx + 0.20 * w, y1 + 0.38 * h],  # right eye
                [cx, y1 + 0.60 * h],             # nose tip
                [cx - 0.16 * w, y1 + 0.78 * h],  # left mouth corner
                [cx + 0.16 * w, y1 + 0.78 * h],  # right mouth corner
            ], dtype=np.float64)
            return kps

        return None

    def compute_registration_matrix(
        self,
        raw_rgb: np.ndarray,
        src_rgb: np.ndarray,
        src_identity_layer: Dict[str, Any],
        raw_chin_y: int,
        raw_fh: float,
        raw_fcx: float,
    ) -> Tuple[np.ndarray, float, float, float]:
        """Compute the optimal 2D similarity transformation M from raw candidate to source anatomy."""
        h_src, w_src = src_rgb.shape[:2]
        src_metrics = src_identity_layer.get("metrics", {})
        src_chin_y = int(src_metrics.get("chin_y", h_src * 0.50))
        src_fh = float(src_metrics.get("face_height", h_src * 0.35))
        src_fcx = float(src_metrics.get("face_center_x", w_src * 0.50))
        src_bbox = src_identity_layer.get("face_bbox")

        # 1. Try landmark-based similarity registration
        src_kps = self.extract_landmarks(src_rgb, fallback_bbox=src_bbox, fallback_chin_y=src_chin_y)
        raw_kps = self.extract_landmarks(raw_rgb, fallback_bbox=(raw_fcx - 0.5*raw_fh, raw_chin_y - raw_fh, raw_fcx + 0.5*raw_fh, raw_chin_y))

        if src_kps is not None and raw_kps is not None:
            M, inliers = cv2.estimateAffinePartial2D(raw_kps, src_kps)
            if M is not None and inliers is not None and np.sum(inliers) >= 3:
                scale = float(np.sqrt(M[0, 0]**2 + M[0, 1]**2))
                # Validate scale is reasonable (0.65 to 1.65)
                if 0.65 <= scale <= 1.65:
                    dx = float(M[0, 2])
                    dy = float(M[1, 2])
                    logger.info("[GARMENT_REGISTRAR] Landmark registration succeeded: scale=%.3f, dx=%.1f, dy=%.1f (inliers=%d)",
                                scale, dx, dy, int(np.sum(inliers)))
                    return M, scale, dx, dy
                # Explicit diagnostic (Session 17 Task 2): a scale this far
                # outside the supported band means the asset and the student
                # are not anatomically compatible at this registration. Making
                # this loud, rather than silently falling through to the
                # geometric path below, is what lets a caller tell "fell back
                # because landmarks were unavailable" apart from "fell back
                # because the fit itself is out of range".
                logger.warning(
                    "[GARMENT_REGISTRAR_CLAMP] landmark-based scale=%.3f outside "
                    "supported band [0.65, 1.65]; discarding it and falling back "
                    "to geometric registration, which has its own band below",
                    scale)

        # 2. Robust geometrical fallback from face center and face height
        raw_scale = src_fh / max(1.0, raw_fh)
        scale = float(np.clip(raw_scale, 0.70, 1.55))
        if scale != raw_scale:
            # Session 17 Task 2: do not simply remove this clamp, but do not
            # let it clip silently either. A bound this far out means the
            # asset's own resolution/distance was not normalised before
            # registration (see asset_admission.normalize_asset_resolution,
            # which exists precisely to remove that confound for new assets)
            # or that the asset genuinely does not fit this student.
            logger.warning(
                "[GARMENT_REGISTRAR_CLAMP] geometric fallback scale=%.3f clipped "
                "to %.3f (supported band [0.70, 1.55]); registration may be "
                "anatomically misaligned", raw_scale, scale)
        dx = float(src_fcx - scale * raw_fcx)
        dy = float(src_chin_y - scale * raw_chin_y)
        M = np.array([
            [scale, 0.0, dx],
            [0.0, scale, dy]
        ], dtype=np.float64)
        logger.info("[GARMENT_REGISTRAR] Geometrical registration fallback: scale=%.3f, dx=%.1f, dy=%.1f", scale, dx, dy)
        return M, scale, dx, dy

    def decompose_garment(
        self,
        raw_rgb: np.ndarray,
        cand_labels: np.ndarray,
        cand_matte: np.ndarray,
        uniform_cues: Dict[str, Any],
        raw_chin_y: int,
        raw_fh: float,
        raw_fcx: float,
    ) -> GarmentComponents:
        """Decompose raw Qwen candidate into semantic garment components."""
        h, w = raw_rgb.shape[:2]
        # Candidate garment classes in LIP-20: UpperClothes(5), Dress(6), Coat(7), Torso-skin(10)
        cand_garment_classes = (cand_labels == 5) | (cand_labels == 6) | (cand_labels == 7) | (cand_labels == 10)
        cand_is_person = cand_matte > 35
        # Garment begins around the collar/chin line
        cand_below_throat = np.arange(h)[:, None] >= (raw_chin_y - int(0.12 * raw_fh))
        garment_mask = cand_garment_classes & cand_is_person & cand_below_throat

        # Remove candidate face and scalp hair from garment zone
        cand_head = (cand_labels == 13) | (cand_labels == 2)
        cand_head_dil = cv2.dilate(cand_head.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        garment_mask &= ~cand_head_dil

        # Decompose Collar Lapels and Central Neckline Opening
        hsv = cv2.cvtColor(raw_rgb, cv2.COLOR_RGB2HSV)
        ref_type = uniform_cues.get("ref_type", "")
        has_red_collar = uniform_cues.get("has_red_collar", False) or ref_type == "red_collar"
        has_navy_collar = uniform_cues.get("has_navy_collar", False) or ref_type == "navy_collar"
        has_tie = uniform_cues.get("has_tie", False) or ref_type == "tie"

        collar_zone = garment_mask & (np.arange(h)[:, None] <= raw_chin_y + int(0.40 * raw_fh))

        # Dynamic Candidate Neck Opening from Candidate Segmentation
        cand_skin = ((cand_labels == 13) | (cand_labels == 1) | (cand_labels == 14)) & (cand_matte > 35)
        cand_below_throat = np.arange(h)[:, None] >= (raw_chin_y - int(0.05 * raw_fh))
        cand_above_chest = np.arange(h)[:, None] <= (raw_chin_y + int(0.40 * raw_fh))
        cand_near_center = np.abs(np.arange(w)[None, :] - raw_fcx) <= int(0.30 * raw_fh)
        collar_opening_mask = cand_skin & cand_below_throat & cand_above_chest & cand_near_center & ~garment_mask

        collar_lapels_mask = np.zeros((h, w), dtype=bool)
        if has_red_collar:
            is_red = ((hsv[:, :, 0] <= 10) | (hsv[:, :, 0] >= 170)) & (hsv[:, :, 1] >= 65) & (hsv[:, :, 2] >= 50)
            collar_lapels_mask = is_red & collar_zone
        elif has_navy_collar:
            cr = raw_rgb[:, :, 0].astype(int)
            cg = raw_rgb[:, :, 1].astype(int)
            cb = raw_rgb[:, :, 2].astype(int)
            is_navy = (cr < 90) & (cg < 95) & (cb > 60) & (cb > cr + 10)
            collar_lapels_mask = is_navy & collar_zone
        else:
            # Generic collar: upper boundary of garment surrounding central opening, strictly excluding neck opening
            collar_upper = garment_mask & ~collar_opening_mask & (np.arange(h)[:, None] <= raw_chin_y + int(0.35 * raw_fh))
            collar_lapels_mask = collar_upper

        # Clean noise in collar lapels
        if np.any(collar_lapels_mask):
            collar_lapels_mask = cv2.morphologyEx(collar_lapels_mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)

        # Decompose Tie and Tie Knot
        tie_knot_mask = np.zeros((h, w), dtype=bool)
        if has_tie:
            tie_corridor = (
                (np.abs(np.arange(w)[None, :] - raw_fcx) <= raw_fh * 0.22)
                & (np.arange(h)[:, None] >= raw_chin_y + int(0.05 * raw_fh))
                & (np.arange(h)[:, None] <= raw_chin_y + int(0.85 * raw_fh))
                & garment_mask
            )
            schp_tie = (cand_labels == 11) & tie_corridor
            cr = raw_rgb[:, :, 0].astype(int)
            cg = raw_rgb[:, :, 1].astype(int)
            cb = raw_rgb[:, :, 2].astype(int)
            is_dark_tie = (cr < 95) & (cg < 100) & (cb < 125) & tie_corridor
            tie_cand = (schp_tie | is_dark_tie) & ~collar_lapels_mask
            if np.sum(tie_cand) > 100:
                tie_knot_mask = cv2.morphologyEx(tie_cand.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)).astype(bool)

        # Body and Sleeves (everything else in garment)
        body_mask = garment_mask & ~collar_lapels_mask & ~tie_knot_mask & ~collar_opening_mask

        return GarmentComponents(
            raw_rgb=raw_rgb,
            garment_mask=garment_mask,
            collar_lapels_mask=collar_lapels_mask,
            tie_knot_mask=tie_knot_mask,
            collar_opening_mask=collar_opening_mask,
            body_mask=body_mask,
            raw_face_chin_y=raw_chin_y,
            raw_face_height=raw_fh,
            raw_face_center_x=raw_fcx,
        )

    def register_and_warp(
        self,
        components: GarmentComponents,
        cand_matte: np.ndarray,
        M: np.ndarray,
        scale: float,
        dx: float,
        dy: float,
        target_shape: Tuple[int, int],
        src_person_matte: np.ndarray,
        src_chin_y: int,
    ) -> RegisteredGarment:
        """Warp garment components into source anatomical coordinate space with shoulder extension."""
        h_src, w_src = target_shape
        # Warp RGB using bicubic/lanczos with reflect padding
        warped_rgb = cv2.warpAffine(
            components.raw_rgb, M, (w_src, h_src),
            flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT_101
        )

        # Warp Alpha and Component Masks using linear interpolation
        warped_cand_matte = cv2.warpAffine(
            cand_matte.astype(np.float32), M, (w_src, h_src),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0
        )
        warped_garment_mask = cv2.warpAffine(
            components.garment_mask.astype(np.float32), M, (w_src, h_src),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0
        ) > 0.40

        warped_collar = cv2.warpAffine(
            components.collar_lapels_mask.astype(np.float32), M, (w_src, h_src),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0
        ) > 0.40

        warped_tie = cv2.warpAffine(
            components.tie_knot_mask.astype(np.float32), M, (w_src, h_src),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0
        ) > 0.40

        warped_opening = cv2.warpAffine(
            components.collar_opening_mask.astype(np.float32), M, (w_src, h_src),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0
        ) > 0.35

        warped_body = cv2.warpAffine(
            components.body_mask.astype(np.float32), M, (w_src, h_src),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0
        ) > 0.40

        # Construct warped garment alpha strictly bounded by warped candidate silhouette
        warped_alpha = np.where(warped_garment_mask, warped_cand_matte, 0.0).clip(0, 255).astype(np.uint8)

        return RegisteredGarment(
            warped_rgb=warped_rgb,
            warped_alpha=warped_alpha,
            collar_lapels_mask=warped_collar,
            tie_knot_mask=warped_tie,
            collar_opening_mask=warped_opening,
            body_mask=warped_body,
            registration_matrix=M,
            scale=scale,
            dx=dx,
            dy=dy,
        )

    def extract_dynamic_neck(
        self,
        src_rgb: np.ndarray,
        src_person_matte: np.ndarray,
        src_chin_y: int,
        src_fh: float,
        src_fcx: float,
        src_face_mask: np.ndarray,
        registered_garment: RegisteredGarment,
    ) -> np.ndarray:
        """Extract visible neck skin strictly inside the registered collar opening."""
        h, w = src_rgb.shape[:2]
        opening_m = registered_garment.collar_opening_mask & (np.arange(h)[:, None] > src_chin_y)
        garment_occ = registered_garment.collar_lapels_mask | registered_garment.tie_knot_mask | registered_garment.body_mask
        visible_neck = opening_m & ~garment_occ & (src_person_matte > 0.20) & ~src_face_mask
        return visible_neck

    def integrate_continuous_skin(
        self,
        src_rgb: np.ndarray,
        src_person_matte: np.ndarray,
        face_mask: np.ndarray,
        neck_mask: np.ndarray,
        ears_mask: np.ndarray,
        orig_garment_mask: np.ndarray,
        registered_garment: RegisteredGarment,
        raw_registered_rgb: np.ndarray,
        cand_labels_warped: Optional[np.ndarray],
        src_chin_y: int,
        src_fh: float,
        src_fcx: float,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Produce continuous authentic head-neck anatomy with volumetric garment occlusion (V13.3.7).

        Guarantees:
        1. Authentic head, jaw, and neck form ONE continuous anatomical asset (no horizontal chin line cut).
        2. Garment fabric occlusion determines visibility: skin is visible unless occluded by garment fabric.
        3. Zero unaccounted skin pixels: visible_skin + occluded_skin == all_authentic_skin.
        4. Zero skin bleeding onto garment fabric; zero unexpected background holes.
        5. Zero synthetic skin reconstruction for authentic foreground pixels.

        Returns:
            (final_skin_rgb, final_skin_alpha, visible_skin, missing_skin_mask, reconstructed_skin_layer)
        """
        h, w = src_rgb.shape[:2]

        # 1. Continuous Authentic Source Skin (Face, Ears, Jawline, Neck)
        # Never severed by a horizontal chin line.
        all_authentic_skin = (face_mask | ears_mask | neck_mask) & ~orig_garment_mask & (src_person_matte > 0.20)

        # 2. Target Garment Fabric Occlusion:
        # Actual clothing fabric (collar lapels, tie, vest, body)
        garment_fabric = (
            registered_garment.collar_lapels_mask
            | registered_garment.tie_knot_mask
            | registered_garment.body_mask
        ) & (registered_garment.warped_alpha > 50)

        # Facial protection: Clothing never covers face core (above lower chin)
        # Facial contour is preserved anatomically
        face_core = (face_mask | ears_mask) & (np.arange(h)[:, None] <= src_chin_y + 5)
        garment_fabric &= ~face_core

        # 3. Volumetric Occlusion:
        # Every authentic skin pixel is visible UNLESS physically occluded by garment fabric.
        visible_skin = all_authentic_skin & ~garment_fabric
        occluded_skin = all_authentic_skin & garment_fabric

        # 4. Independent Missing Skin Verification:
        # Check if there is any void where candidate intended collar opening but authentic skin does not exist
        collar_opening_intended = registered_garment.collar_opening_mask & ~garment_fabric & (np.arange(h)[:, None] > src_chin_y)
        missing_skin_mask = collar_opening_intended & ~all_authentic_skin & (src_person_matte > 0.35)
        missing_count = int(np.sum(missing_skin_mask))

        final_skin_rgb = src_rgb.copy()
        reconstructed_skin_layer = np.zeros_like(src_rgb)

        # Only inpaint if genuine anatomical void exists (> 50px)
        if missing_count > 50:
            ref_skin_zone = all_authentic_skin & (np.arange(h)[:, None] >= src_chin_y) & (np.arange(h)[:, None] <= src_chin_y + int(0.15 * src_fh))
            if np.sum(ref_skin_zone) > 50:
                final_skin_rgb = cv2.inpaint(final_skin_rgb, missing_skin_mask.astype(np.uint8), inpaintRadius=5, flags=cv2.INPAINT_TELEA)
                reconstructed_skin_layer[missing_skin_mask] = final_skin_rgb[missing_skin_mask]

        # Anti-aliased boundary alpha: solid core, 1px smooth edge
        final_skin_alpha = cv2.GaussianBlur(visible_skin.astype(np.float32) * 255.0, (3, 3), 0.8).clip(0, 255).astype(np.uint8)
        final_skin_alpha[cv2.erode(visible_skin.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0] = 255

        return final_skin_rgb, final_skin_alpha, visible_skin, missing_skin_mask, reconstructed_skin_layer


garment_registrar = GarmentRegistrar()
