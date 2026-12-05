"""Adaptive Quality-Aware Compositor & Localized Repair Engine (V13.1).

Implements V13.1 Critical RGBA Compositing:
- Candidate Garment-Only RGBA Extraction:
  - Segments candidate raw output using SCHP LIP-20 and BiRefNet matting.
  - Excludes generated background, generated face, generated ears, and generated hair/braids.
  - Inpaints generated hair over garment fabric to eliminate synthetic braid duplicates.
  - Never pastes rectangular RGB regions over the background.
- 5-Layer Pure RGBA Subject Assembly:
  1. Registered garment-only RGBA (straight alpha).
  2. Protected original neck and upper chest (straight alpha).
  3. Protected original face and ears (straight alpha).
  4. Original hair and braids (straight alpha with BiRefNet hair matte).
  5. Original accessories, ribbons, and floral bows (straight alpha).
- Output is a pristine 4-channel RGBA foreground (composite_rgba).
- Background is applied ONLY ONCE after passport cropping.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from pipelines.uniform_swap.config import UniformSwapConfig

logger = logging.getLogger(__name__)


def _blend_straight_rgba(
    base_rgb: np.ndarray,
    base_alpha: np.ndarray,
    top_rgb: np.ndarray,
    top_alpha: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Porter-Duff 'A over B' compositing for straight (non-premultiplied) alpha."""
    ao = top_alpha.astype(np.float32) / 255.0
    ab = base_alpha.astype(np.float32) / 255.0
    a_out = ao + ab * (1.0 - ao)
    pos = a_out > 0.001

    out_rgb = base_rgb.copy()
    out_rgb[pos] = (
        top_rgb.astype(np.float32)[pos] * ao[pos, None]
        + base_rgb.astype(np.float32)[pos] * ab[pos, None] * (1.0 - ao[pos, None])
    ) / a_out[pos, None]

    return np.clip(out_rgb, 0, 255).astype(np.uint8), np.clip(a_out * 255.0, 0, 255).astype(np.uint8)


ENABLE_COMPLEMENTARY_COVERAGE = False
"""V13.3.13 Â§2 â€” production isolation for the neck-seam correction.

Default OFF so production behaviour is byte-identical to the pre-V13.3.13
compositor. Configuration H enables it explicitly. Not promoted pending
independent photographic approval.
"""


def _apply_complementary_coverage(
    garment_alpha: np.ndarray,
    skin_alpha: np.ndarray,
    joint_alpha: np.ndarray,
    enabled: Optional[bool] = None,
) -> tuple:
    """V13.3.13 Â§8 â€” close interior layer seams so background cannot show through.

    Measured cause of the pale neck/shoulder outline: every alpha in this
    compositor is Gaussian blurred at its own edge, so where garment meets skin
    meets hair NONE of them reaches opacity and the background canvas leaks
    through the seam. On 92.5% of the 4,759 visibly pale pixels the three
    alphas SUM below 0.9 (means 0.07 garment, 0.12 skin, 0.25 joint).

    Ruled out by the same trace: double attenuation is 0 px, so straight alpha
    is handled correctly, and the leak traces the seam rather than a displaced
    edge, so it is not a registration offset.

    Where the layers JOINTLY cover a pixel, their alphas are renormalised so
    the subject is opaque there. This adds no geometry, invents no anatomy,
    applies no global feathering, and leaves genuine silhouette edges â€” where
    the sum is legitimately low â€” untouched.

    Returns (garment_alpha, skin_alpha, joint_alpha, seam_px).
    """
    if enabled is None:
        enabled = ENABLE_COMPLEMENTARY_COVERAGE
    if not enabled:
        return garment_alpha, skin_alpha, joint_alpha, 0

    ga = garment_alpha.astype(np.float32) / 255.0
    sa = skin_alpha.astype(np.float32) / 255.0
    ja = joint_alpha.astype(np.float32) / 255.0

    # EFFECTIVE opacity under sequential Porter-Duff, which is what actually
    # determines whether background survives:
    #     bg_weight = (1-ga)(1-sa)(1-ja)
    #     opacity   = 1 - bg_weight
    bg_weight = (1.0 - ga) * (1.0 - sa) * (1.0 - ja)
    opacity = 1.0 - bg_weight

    # An interior seam is a soft pixel whose NEIGHBOURHOOD is solidly covered:
    # the leak is a one-to-two pixel crack between layers, not a genuine
    # silhouette edge whose fade has nothing solid beyond it.
    solid = (np.maximum.reduce([ga, sa, ja]) >= 0.9).astype(np.uint8)
    enclosed = cv2.erode(
        cv2.dilate(solid, np.ones((7, 7), np.uint8)), np.ones((3, 3), np.uint8)
    ) > 0
    seam = enclosed & (opacity > 0.02) & (opacity < 0.995) & (
        np.maximum.reduce([ga, sa, ja]) < 0.985)
    if not np.any(seam):
        return garment_alpha, skin_alpha, joint_alpha, 0

    # Solve for the scale k that drives EFFECTIVE opacity to 1, not the alpha
    # sum to 1. Normalising the sum was mathematically wrong: with
    # ga=0.40, sa=0.35, ja=0.25 the sum is already 1.0 while the true
    # background weight is (0.60)(0.65)(0.75) = 0.2925, so 29% of the
    # background still showed through and the operation was a no-op there.
    #
    # Scaling each alpha by k gives bg_weight(k) = prod(1 - k*a_i), which is
    # monotonically decreasing in k, so a bisection converges reliably and
    # cannot overshoot. 24 iterations resolve k to ~1e-7 of its range.
    lo = np.ones_like(opacity)
    hi = np.full_like(opacity, 64.0)
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        bw = ((1.0 - np.clip(ga * mid, 0.0, 1.0))
              * (1.0 - np.clip(sa * mid, 0.0, 1.0))
              * (1.0 - np.clip(ja * mid, 0.0, 1.0)))
        too_transparent = bw > 0.005
        lo = np.where(too_transparent, mid, lo)
        hi = np.where(too_transparent, hi, mid)
    k = np.where(seam, hi, 1.0)

    return (
        np.clip(ga * k * 255.0, 0, 255).astype(np.uint8),
        np.clip(sa * k * 255.0, 0, 255).astype(np.uint8),
        np.clip(ja * k * 255.0, 0, 255).astype(np.uint8),
        int(seam.sum()),
    )


def _bleed_edge_rgb(rgb: np.ndarray, alpha: np.ndarray, radius: int = 15) -> np.ndarray:
    """Bleed boundary RGB outward into alpha < 5 pixels to eliminate Lanczos downsampling darkening."""
    zero_a = (alpha < 5).astype(np.uint8)
    if np.any(zero_a) and np.any(alpha >= 5):
        dil_edge = cv2.dilate((alpha >= 5).astype(np.uint8), np.ones((radius, radius), np.uint8)) > 0
        bleed_mask = zero_a & dil_edge
        if np.any(bleed_mask):
            return cv2.inpaint(rgb, bleed_mask.astype(np.uint8), inpaintRadius=max(3, radius // 2), flags=cv2.INPAINT_TELEA)
    return rgb


class UniformCompositor:
    """Manages garment-only extraction and 5-layer / 7-layer RGBA subject compositing."""

    def __init__(self) -> None:
        pass

    def composite(
        self,
        raw_vae_img: Image.Image,
        normalized_source_img: Image.Image,
        identity_layer: Dict[str, Any],
        raw_quality: Dict[str, Any],
        config: UniformSwapConfig,
        job_id: str = "qwen_uniform",
        debug_dir: Optional[Path] = None,
    ) -> Dict[str, Any]:
        """Execute garment extraction and RGBA subject compositing with version dispatch."""
        compositor_version = getattr(config, "compositor_version", "v13_3_10")
        if compositor_version in ("v13_3_10", "default"):
            return self._composite_v13_3_10(
                raw_vae_img=raw_vae_img,
                normalized_source_img=normalized_source_img,
                identity_layer=identity_layer,
                raw_quality=raw_quality,
                config=config,
                job_id=job_id,
                debug_dir=debug_dir,
            )
        elif compositor_version in ("v13_3_9", "v13_3_8"):
            return self._composite_v13_3_9(
                raw_vae_img=raw_vae_img,
                normalized_source_img=normalized_source_img,
                identity_layer=identity_layer,
                raw_quality=raw_quality,
                config=config,
                job_id=job_id,
                debug_dir=debug_dir,
            )
        elif compositor_version == "v13_3_4":
            return self._composite_v13_3_4(
                raw_vae_img=raw_vae_img,
                normalized_source_img=normalized_source_img,
                identity_layer=identity_layer,
                raw_quality=raw_quality,
                config=config,
                job_id=job_id,
                debug_dir=debug_dir,
            )
        elif compositor_version == "v13_3_3":
            return self._composite_v13_3_3(
                raw_vae_img=raw_vae_img,
                normalized_source_img=normalized_source_img,
                identity_layer=identity_layer,
                raw_quality=raw_quality,
                config=config,
                job_id=job_id,
                debug_dir=debug_dir,
            )
        return self._composite_v13_3_2(
            raw_vae_img=raw_vae_img,
            normalized_source_img=normalized_source_img,
            identity_layer=identity_layer,
            raw_quality=raw_quality,
            config=config,
            job_id=job_id,
            debug_dir=debug_dir,
        )

    def _composite_v13_3_10(
        self,
        raw_vae_img: Image.Image,
        normalized_source_img: Image.Image,
        identity_layer: Dict[str, Any],
        raw_quality: Dict[str, Any],
        config: UniformSwapConfig,
        job_id: str = "qwen_uniform",
        debug_dir: Optional[Path] = None,
    ) -> Dict[str, Any]:
        """V13.3.10: Transformation Robustness, Garment Under-lap, and Valid Domain Compositor."""
        if debug_dir is None:
            debug_dir = Path("outputs/debug_phases")
        debug_dir.mkdir(parents=True, exist_ok=True)

        w, h = config.output_resolution
        raw_rgb = np.asarray(raw_vae_img.resize((w, h), Image.Resampling.LANCZOS).convert("RGB"))
        src_rgb = np.asarray(normalized_source_img.resize((w, h), Image.Resampling.LANCZOS).convert("RGB"))

        mode = config.rgb_identity_restoration
        exec_mode = config.execution_mode

        if exec_mode == "raw_only" or mode == "off":
            logger.info("[COMPOSITOR_V13_3_10] Mode is '%s'/'%s': bypassing compositing", exec_mode, mode)
            repair_mask = np.zeros((h, w), dtype=np.uint8)
            return {
                "composite_img": raw_vae_img,
                "composite_rgba": raw_vae_img.convert("RGBA"),
                "assembled_fg_rgb": raw_rgb,
                "assembled_fg_alpha": np.full((h, w), 255, dtype=np.uint8),
                "localized_repair_mask": repair_mask,
                "repair_mask_path": debug_dir / f"{job_id}_17_localized_repair_mask.png",
                "actions": ["bypassed_raw_only"],
            }

        # V12.6 Task 2: Incompatible Collar Registration Handling. The
        # registrar's warp (step 2 below) assumes the candidate's own face
        # was found and the two faces roughly agree in geometry; forcing a
        # garment onto a candidate where that failed can paste the garment
        # at the wrong anatomy. Reject before touching pixels: keep the raw
        # candidate untouched and flag it for review (the orchestrator's
        # consumer at incompatible_geometry_rejected forces needs_review).
        faces_detected = raw_quality.get("faces_detected")
        geometry_rmse = raw_quality.get("geometry_rmse")
        if faces_detected is not None and faces_detected != 1 or (
            geometry_rmse is not None and geometry_rmse > 0.040
        ):
            logger.warning(
                "[COMPOSITOR_V13_3_10] Rejecting incompatible collar registration "
                "(faces_detected=%s, geometry_rmse=%s): keeping raw candidate for review.",
                faces_detected, geometry_rmse,
            )
            repair_mask = np.zeros((h, w), dtype=np.uint8)
            return {
                "composite_img": raw_vae_img,
                "composite_rgba": raw_vae_img.convert("RGBA"),
                "assembled_fg_rgb": raw_rgb,
                "assembled_fg_alpha": np.full((h, w), 255, dtype=np.uint8),
                "localized_repair_mask": repair_mask,
                "repair_mask_path": debug_dir / f"{job_id}_17_localized_repair_mask.png",
                "actions": ["rejected_incompatible_collar_geometry"],
            }

        repair_actions = ["v13_3_10_transformation_robust_compositor"]

        # Parse target background color
        target_bg_color = getattr(config, "background_color", (211, 211, 211))
        if not isinstance(target_bg_color, tuple) or len(target_bg_color) != 3:
            from pipelines.uniform_swap.config import UniformSwapConfig
            target_bg_color = UniformSwapConfig.parse_bg_color(target_bg_color)

        src_rgb_to_use = identity_layer.get("illumination_corrected_rgb")
        if src_rgb_to_use is None or src_rgb_to_use.shape != src_rgb.shape:
            src_rgb_to_use = src_rgb.copy()
        else:
            src_rgb_to_use = src_rgb_to_use.copy()
            repair_actions.append("applied_illumination_corrected_source_rgb")

        # 1. Identity Masks from Audited Ontology
        from pipelines.uniform_swap.ontology_registry import (
            BISENET_CLOTH, SCHP_CLOTHING_CLASSES, BISENET_SKIN, BISENET_NECK, SCHP_SKIN_CLASSES,
        )

        authentic_head_neck_mask = identity_layer.get("authentic_head_neck_mask")
        if authentic_head_neck_mask is None:
            face_m = identity_layer.get("original_face_mask", np.zeros((h, w), dtype=bool))
            neck_m = identity_layer.get("original_neck_mask", np.zeros((h, w), dtype=bool))
            authentic_head_neck_mask = face_m | neck_m

        hair_m = identity_layer.get("original_hair_mask", np.zeros((h, w), dtype=bool))
        acc_m = identity_layer.get("original_accessory_mask", np.zeros((h, w), dtype=bool))

        biref_src = identity_layer.get("birefnet_alpha")
        if biref_src is None:
            biref_src = identity_layer.get("full_person_alpha")
        if biref_src is not None:
            if biref_src.dtype == np.uint8:
                src_person_matte = (biref_src.astype(np.float32) / 255.0).clip(0.0, 1.0)
                biref_src_u8 = biref_src
            else:
                src_person_matte = biref_src.clip(0.0, 1.0).astype(np.float32)
                biref_src_u8 = (src_person_matte * 255.0).astype(np.uint8)
        else:
            src_person_matte = np.ones((h, w), dtype=np.float32)
            biref_src_u8 = np.full((h, w), 255, dtype=np.uint8)

        # Pre-compositing edge decontamination
        src_bg_col, bg_conf = None, 0.0
        try:
            from pipelines.uniform_swap.edge_decontamination import estimate_source_background_color, decontaminate_edges
            src_bg_col, bg_conf = estimate_source_background_color(src_rgb)
            if src_bg_col is not None and bg_conf >= 0.40:
                bg_delta = np.max(np.abs(np.array(src_bg_col, dtype=float) - np.array(target_bg_color, dtype=float)))
                if bg_delta > 35.0:
                    clean_src_rgb, clean_alpha, _ = decontaminate_edges(
                        src_rgb_to_use, biref_src_u8, src_bg_col, hair_mask=hair_m
                    )
                    src_rgb_to_use = clean_src_rgb
                    biref_src_u8 = clean_alpha
                    src_person_matte = clean_alpha.astype(np.float32) / 255.0
                    repair_actions.append(f"decontaminated_source_hair_fringe_spill (from RGB{src_bg_col})")
        except Exception as e:
            logger.warning("[COMPOSITOR_V13_3_10] Edge decontamination error: %s", e)

        src_chin_y = int(identity_layer.get("metrics", {}).get("chin_y", h * 0.50))
        src_fh = float(identity_layer.get("metrics", {}).get("face_height", h * 0.35))
        src_fcx = float(identity_layer.get("metrics", {}).get("face_center_x", w * 0.50))
        src_fw = float(identity_layer.get("metrics", {}).get("face_width", w * 0.35))

        # 2. Candidate Parsing and Anatomical Garment Registration
        logger.info("[COMPOSITOR_V13_3_10] Registering target garment to student anatomy...")
        from pipelines.uniform_swap.semantic_parser import semantic_parser
        from pipelines.uniform_swap.garment_registrar import garment_registrar

        cand_parse = semantic_parser.parse_source(raw_rgb, job_id=f"{job_id}_cand")
        cand_schp = cand_parse["schp_labels"]
        cand_bisenet = cand_parse["bisenet_res"]["parsing"]
        cand_matte = cand_parse["birefnet_alpha"]

        app = garment_registrar._get_app()
        raw_faces = app.get(cv2.cvtColor(raw_rgb, cv2.COLOR_RGB2BGR)) if app is not None else None
        if raw_faces and len(raw_faces) > 0:
            main_rf = max(raw_faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
            raw_chin_y = int(main_rf.bbox[3])
            raw_fh = float(main_rf.bbox[3] - main_rf.bbox[1])
            raw_fcx = float(main_rf.bbox[0] + main_rf.bbox[2]) * 0.5
        else:
            raw_chin_y = int(h * 0.50)
            raw_fh = float(h * 0.35)
            raw_fcx = float(w * 0.50)

        id_dict = {
            "metrics": {"chin_y": src_chin_y, "face_height": src_fh, "face_center_x": src_fcx, "face_width": src_fw},
            "face_bbox": identity_layer.get("face_bbox", (int(src_fcx - src_fw*0.5), int(src_chin_y - src_fh), int(src_fcx + src_fw*0.5), int(src_chin_y))),
        }
        M, scale, dx, dy = garment_registrar.compute_registration_matrix(
            raw_rgb, src_rgb, id_dict, raw_chin_y, raw_fh, raw_fcx
        )

        # 3. Garment Fabric Mask Generation with Under-Lap
        cand_is_cloth = (np.isin(cand_bisenet, tuple(BISENET_CLOTH)) | np.isin(cand_schp, tuple(SCHP_CLOTHING_CLASSES))) & (cand_matte > 35)
        cand_is_skin = ((cand_schp == 13) | (cand_bisenet == 1) | (cand_bisenet == 14)) & (cand_matte > 35)
        cand_opening = (
            cand_is_skin
            & (np.arange(h)[:, None] >= raw_chin_y - int(0.05 * raw_fh))
            & (np.arange(h)[:, None] <= raw_chin_y + int(0.38 * raw_fh))
            & (np.abs(np.arange(w)[None, :] - raw_fcx) <= int(0.30 * raw_fh))
            & ~cand_is_cloth
        )
        # Eroding opening ensures garment fabric under-laps the neck opening by 5px
        cand_opening_eroded = cv2.erode(cand_opening.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        cand_garment_fabric = cand_is_cloth & ~cand_opening_eroded

        # Warp into source coordinate space (BORDER_CONSTANT = 0, no edge extrapolation)
        warped_cand_rgb = cv2.warpAffine(raw_rgb, M, (w, h), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        warped_cand_matte = cv2.warpAffine(cand_matte.astype(np.float32), M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        warped_garment_fabric_mask = (cv2.warpAffine(cand_garment_fabric.astype(np.float32), M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0) > 0.40)
        warped_garment_alpha = np.where(warped_garment_fabric_mask, warped_cand_matte, 0.0).clip(0, 255).astype(np.uint8)

        # Color bleed to prevent dark resampling contours
        warped_cand_rgb_bled = _bleed_edge_rgb(warped_cand_rgb, warped_garment_alpha, radius=11)
        src_rgb_bled = _bleed_edge_rgb(src_rgb_to_use, biref_src_u8, radius=11)

        # 4. Volumetric Garment Occlusion (Stage F3 Principle)
        face_core = (np.arange(h)[:, None] <= src_chin_y + 5) & authentic_head_neck_mask
        garment_fabric_effective = warped_garment_fabric_mask & ~face_core
        visible_skin = authentic_head_neck_mask & ~garment_fabric_effective

        visible_skin_alpha = cv2.GaussianBlur(visible_skin.astype(np.float32) * 255.0, (3, 3), 0.8).clip(0, 255).astype(np.uint8)
        visible_skin_alpha[cv2.erode(visible_skin.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0] = 255

        # 5. Joint Hair and Accessory Asset (Stage G4 Principle)
        joint_hair_acc_mask = (hair_m | acc_m) & ~authentic_head_neck_mask
        joint_alpha = np.where(joint_hair_acc_mask & (biref_src_u8 > 20), biref_src_u8, 0).astype(np.uint8)
        joint_alpha = cv2.GaussianBlur(joint_alpha.astype(np.float32), (3, 3), 0.8).clip(0, 255).astype(np.uint8)
        joint_alpha[cv2.erode(joint_hair_acc_mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0] = np.maximum(
            joint_alpha[cv2.erode(joint_hair_acc_mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0],
            biref_src_u8[cv2.erode(joint_hair_acc_mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0]
        )

        # Research callers supply the source semantics they already computed.
        # Production does not opt in or acquire additional semantic outputs.
        ownership_input = identity_layer.get("experimental_hair_ownership")
        if ownership_input is not None:
            from pipelines.uniform_swap.experimental_hair_ownership import (
                apply_ownership_alpha, resolve_hair_ownership,
            )

            mode = ownership_input["mode"]
            safeguard = ownership_input.get("safeguard_transfer", False)
            recovery = ownership_input.get("recover_accessory", False)
            ownership = resolve_hair_ownership(
                src_rgb, hair=hair_m, accessory=acc_m,
                legacy_accessory=ownership_input["legacy_accessory"],
                schp=ownership_input["schp"], bisenet=ownership_input["bisenet"],
                matte=biref_src_u8, head_neck=authentic_head_neck_mask,
                face=identity_layer.get("original_face_mask", face_core),
                garment_alpha=warped_garment_alpha, mode=mode,
                safeguard_transfer=safeguard, recover_accessory=recovery)
            visible_skin_alpha, joint_alpha = apply_ownership_alpha(
                ownership, biref_src_u8, authentic_head_neck_mask, hair_m | acc_m,
                joint_alpha, visible_skin_alpha, mode=mode,
                block_garment_skin=safeguard)
            repair_actions.append("experimental_hair_ownership")

        # Valid domain mask enforcement (V13.3.10)
        valid_domain = identity_layer.get("valid_domain")
        unresolved_garment_pixels = 0
        if config.v13_3_14_ownership or config.v13_3_15_foreground:
            from pipelines.uniform_swap.ownership_stabilization import (
                classified_source_garment, supported_garment_transfer, supported_neckline,
            )

            source_labels = identity_layer.get("v13_3_14_source_labels")
            replaceable = identity_layer.get("original_garment_mask")
            if source_labels is not None and replaceable is not None:
                protected_accessories = acc_m | identity_layer.get("earring_mask", False)
                cloth = classified_source_garment(
                    *source_labels, replaceable, authentic_head_neck_mask, protected_accessories
                )
                if valid_domain is not None:
                    cloth &= valid_domain
                removed, unresolved = supported_garment_transfer(
                    cloth, joint_alpha, warped_garment_alpha
                )
                joint_alpha[removed] = 0
                unresolved_garment_pixels = int(unresolved.sum())
                if removed.any():
                    repair_actions.append(f"withheld_consensus_source_garment({int(removed.sum())}px)")
                if unresolved.any():
                    repair_actions.append(f"unresolved_source_garment_ownership({int(unresolved.sum())}px)")
                if config.debug_mode:
                    Image.fromarray(removed.astype(np.uint8)*255).save(
                        debug_dir / f"{job_id}_source_garment_transfer.png"
                    )
                    Image.fromarray(unresolved.astype(np.uint8)*255).save(
                        debug_dir / f"{job_id}_uncertain_garment_ownership.png"
                    )

            # Preserve only registered neck pixels with independent support.
            # Face pixels above the source jaw and target fabric stay excluded.
            raw_neck = (
                ((cand_bisenet == 14) | ((cand_schp == 13) & (cand_bisenet == 1)))
                & ~cand_is_cloth & (np.arange(h)[:, None] >= raw_chin_y)
            )
            if config.v13_3_15_foreground:
                # The affine face-box bottom is not the anatomical jaw contour.
                # Above it admit only explicit neck semantics, never generic skin.
                raw_neck |= (cand_bisenet == 14) & ~cand_is_cloth
            target_neck = cv2.warpAffine(
                raw_neck.astype(np.uint8), M, (w, h), flags=cv2.INTER_NEAREST
            ) > 0
            anchor_floor = src_chin_y
            neck_exclusions = hair_m | acc_m
            if config.v13_3_15_foreground:
                anchor_floor -= round(0.15 * src_fh)
                neck_exclusions |= identity_layer.get("original_face_mask", False)
            neck_rgb, neck_alpha = supported_neckline(
                src_rgb_to_use, warped_cand_rgb, visible_skin, anchor_floor,
                target_neck, warped_garment_fabric_mask, warped_cand_matte,
                neck_exclusions,
                valid_domain if valid_domain is not None else np.ones((h, w), dtype=bool),
            )
            if neck_alpha.any():
                repair_actions.append(f"registered_neckline_underlay({np.count_nonzero(neck_alpha)}px)")
                if config.debug_mode:
                    Image.fromarray(neck_alpha).save(debug_dir / f"{job_id}_neckline_underlay.png")

        if valid_domain is not None:
            warped_cand_rgb_bled = np.where(valid_domain[:, :, None], warped_cand_rgb_bled, 0)
            warped_garment_alpha = np.where(valid_domain, warped_garment_alpha, 0).astype(np.uint8)
            src_rgb_bled = np.where(valid_domain[:, :, None], src_rgb_bled, 0)
            visible_skin_alpha = np.where(valid_domain, visible_skin_alpha, 0).astype(np.uint8)
            joint_alpha = np.where(valid_domain, joint_alpha, 0).astype(np.uint8)
            repair_actions.append("enforced_explicit_valid_domain_mask")

        # 6. Multi-Layer Occlusion-Aware RGBA Compositing
        bg_canvas = np.zeros_like(src_rgb)
        bg_canvas[:, :] = target_bg_color

        # V13.3.13 Â§8: close interior layer seams before blending.
        # Opt-in (Â§2): default OFF, so production output is unchanged. The
        # identity layer may request it per call, which is how Configuration H
        # enables it without mutating global state.
        _cc_enabled = identity_layer.get(
            "enable_complementary_coverage", ENABLE_COMPLEMENTARY_COVERAGE)
        warped_garment_alpha, visible_skin_alpha, joint_alpha, _seam_px = (
            _apply_complementary_coverage(
                warped_garment_alpha, visible_skin_alpha, joint_alpha,
                enabled=_cc_enabled)
        )
        if _seam_px:
            repair_actions.append(f"complementary_coverage_at_layer_seams({_seam_px}px)")

        lower_rgb, lower_alpha = warped_cand_rgb_bled, warped_garment_alpha
        if config.v13_3_15_foreground:
            from .foreground_stabilization import (
                align_skin_overlap, compose_foreground, match_opaque_source_contact,
            )

            face_mask = identity_layer.get("original_face_mask", authentic_head_neck_mask)
            source_neck = identity_layer.get("original_neck_mask", authentic_head_neck_mask & ~face_mask)
            joint_alpha, source_contact = match_opaque_source_contact(
                visible_skin_alpha, joint_alpha, biref_src_u8,
                visible_skin & (np.arange(h)[:, None] <= src_chin_y),
                joint_hair_acc_mask & (np.arange(h)[:, None] <= src_chin_y),
            )
            if valid_domain is not None:
                joint_alpha[~valid_domain] = 0
            neck_rgb, visible_skin_alpha, overlap, transition, correction = align_skin_overlap(
                src_rgb_bled, warped_cand_rgb, neck_rgb, neck_alpha, visible_skin_alpha,
                face_mask, source_neck, src_fh,
            )
        if (config.v13_3_14_ownership or config.v13_3_15_foreground) and neck_alpha.any():
            # Neck and fabric are disjoint source samples on the same plate.
            lower_rgb = np.where(neck_alpha[:, :, None] > 0, neck_rgb, lower_rgb)
            lower_alpha = np.maximum(neck_alpha, lower_alpha)

        # Layer 1: Target Garment
        fg_rgb, fg_alpha = _blend_straight_rgba(
            bg_canvas, np.full((h, w), 255, dtype=np.uint8),
            lower_rgb, lower_alpha
        )
        repair_actions.append("layered_registered_target_garment")

        # Layer 2: Continuous Visible Skin (Garment under-lap prevents any grey background bleed)
        fg_rgb, fg_alpha = _blend_straight_rgba(
            fg_rgb, fg_alpha,
            src_rgb_bled, visible_skin_alpha
        )
        repair_actions.append("layered_continuous_visible_skin")

        # Layer 3: Complete Hair and Authentic Accessories
        if np.any(joint_alpha > 0):
            fg_rgb, fg_alpha = _blend_straight_rgba(
                fg_rgb, fg_alpha,
                src_rgb_bled, joint_alpha
            )
            repair_actions.append("layered_joint_hair_and_accessories")

        # Build final assembled RGBA foreground
        if config.v13_3_14_ownership or config.v13_3_15_foreground:
            transmittance = (
                (255 - lower_alpha.astype(np.uint32))
                * (255 - visible_skin_alpha.astype(np.uint32))
                * (255 - joint_alpha.astype(np.uint32))
            )
            subject_alpha = (255 - (transmittance + 32512) // 65025).astype(np.uint8)
        else:
            subject_alpha = np.maximum.reduce([warped_garment_alpha, visible_skin_alpha, joint_alpha])
        if valid_domain is not None:
            subject_alpha = np.where(valid_domain, subject_alpha, 0).astype(np.uint8)

        foreground_rgb = fg_rgb
        if config.v13_3_15_foreground:
            # Retain the legacy flat RGB quantization. Reusable foreground must
            # be independently assembled with no background contribution.
            _, foreground_rgb, subject_alpha = compose_foreground(
                ((lower_rgb, lower_alpha), (src_rgb_bled, visible_skin_alpha),
                 (src_rgb_bled, joint_alpha)), bg_canvas,
            )
            if config.debug_mode:
                warp_valid = cv2.warpAffine(
                    np.ones((h, w), np.uint8), M, (w, h), flags=cv2.INTER_NEAREST
                ) > 0
                collar = target_neck & (cv2.dilate(
                    warped_garment_fabric_mask.astype(np.uint8), np.ones((3, 3), np.uint8)
                ) > 0)
                masks = {
                    "target_fabric": warped_garment_alpha,
                    "target_neck_semantic": target_neck,
                    "target_neck": neck_alpha,
                    "source_face": np.where(face_mask, visible_skin_alpha, 0),
                    "source_neck_semantic": source_neck,
                    "source_neck": np.where(source_neck, visible_skin_alpha, 0),
                    "source_hair": np.where(hair_m & ~acc_m, joint_alpha, 0),
                    "source_accessory": np.where(acc_m, joint_alpha, 0),
                    "skin_overlap": overlap,
                    "source_internal_contact": source_contact,
                    "neck_transition": transition,
                    "skin_correction_magnitude": np.rint(np.max(np.abs(correction), axis=2) * (255 / 32)),
                    "source_matte": biref_src_u8,
                    "registered_target_matte": warped_cand_matte,
                    "target_collar_contact": collar,
                    "invalid_registration": ~warp_valid,
                    "subject_alpha": subject_alpha,
                    "background_visibility": 255 - subject_alpha,
                }
                for name, mask in masks.items():
                    pixels = mask.astype(np.uint8) * (255 if mask.dtype == bool else 1)
                    Image.fromarray(pixels).save(debug_dir / f"{name}.png")
                np.savez_compressed(
                    debug_dir / "registration_and_parsing.npz", matrix=M,
                    source_geometry=np.array([src_fcx, src_chin_y, src_fw, src_fh]),
                    target_geometry=np.array([raw_fcx, raw_chin_y, raw_fh]),
                    target_schp=cand_schp, target_bisenet=cand_bisenet, target_matte=cand_matte,
                )
        if config.v13_3_16_source_first:
            from .source_first_transfer import transfer

            domain = cv2.warpAffine(np.ones((h, w), np.uint8), M, (w, h),
                                    flags=cv2.INTER_NEAREST) > 0
            source_domain = np.ones((h, w), dtype=bool) if valid_domain is None else valid_domain
            candidate_neck = cv2.warpAffine(
                ((cand_bisenet == 14) & ~cand_is_cloth).astype(np.uint8), M, (w, h),
                flags=cv2.INTER_NEAREST,
            ) > 0
            source_face = identity_layer.get("original_face_mask", authentic_head_neck_mask)
            source_ears = identity_layer.get("original_ears_mask", np.zeros_like(source_face))
            source_neck = identity_layer.get("original_neck_mask", authentic_head_neck_mask & ~source_face)
            trial = transfer(
                src_rgb, warped_cand_rgb, np.where(source_domain, biref_src_u8, 0), source_face | source_ears,
                source_neck, hair_m, acc_m, warped_garment_alpha, candidate_neck,
                warped_cand_matte, domain & source_domain, src_chin_y, src_fh, bg_canvas,
                adaptive=True,
                source_background=np.asarray(src_bg_col) if src_bg_col is not None and bg_conf >= .40 else None,
                source_labels=identity_layer.get("v13_3_14_source_labels"),
            )
            fg_rgb, foreground_rgb, subject_alpha = trial["flat"], trial["rgb"], trial["alpha"]
            repair_actions.append("experimental_source_first_transfer")
        assembled_rgba = np.dstack([foreground_rgb, subject_alpha])

        # Flat composite on background
        final_composite_img = Image.fromarray(fg_rgb, "RGB")
        composite_rgba_pil = Image.fromarray(assembled_rgba, "RGBA")

        # Update identity_layer
        identity_layer["assembled_fg_rgba"] = assembled_rgba
        identity_layer["full_person_alpha"] = subject_alpha
        identity_layer["subject_matte"] = subject_alpha.astype(np.float32) / 255.0

        # Save diagnostic artifacts
        Image.fromarray(src_rgb).save(debug_dir / f"{job_id}_01_original_source.png")
        Image.fromarray(warped_cand_rgb).save(debug_dir / f"{job_id}_02_registered_candidate.png")
        Image.fromarray(visible_skin_alpha).save(debug_dir / f"{job_id}_05_visible_skin_alpha.png")
        Image.fromarray(joint_alpha).save(debug_dir / f"{job_id}_06_hair_accessory_alpha.png")
        final_composite_img.save(debug_dir / f"{job_id}_final_composite.png")
        final_composite_img.save(debug_dir / "final_composite.png")

        return {
            "composite_img": final_composite_img,
            "composite_rgba": composite_rgba_pil,
            "assembled_fg_rgb": foreground_rgb,
            "assembled_fg_alpha": subject_alpha,
            "localized_repair_mask": np.zeros((h, w), dtype=np.uint8),
            "repair_mask_path": debug_dir / f"{job_id}_17_localized_repair_mask.png",
            "actions": repair_actions,
            "registration_scale": scale,
            "registration_dx": dx,
            "registration_dy": dy,
            "unresolved_source_garment_px": unresolved_garment_pixels,
        }

    def _composite_v13_3_9(
        self,
        raw_vae_img: Image.Image,
        normalized_source_img: Image.Image,
        identity_layer: Dict[str, Any],
        raw_quality: Dict[str, Any],
        config: UniformSwapConfig,
        job_id: str = "qwen_uniform",
        debug_dir: Optional[Path] = None,
    ) -> Dict[str, Any]:
        """V13.3.9: Production Continuous Volumetric Garment Occlusion and Generalized Hair/Accessory Compositor."""
        if debug_dir is None:
            debug_dir = Path("outputs/debug_phases")
        debug_dir.mkdir(parents=True, exist_ok=True)

        w, h = config.output_resolution
        raw_rgb = np.asarray(raw_vae_img.resize((w, h), Image.Resampling.LANCZOS).convert("RGB"))
        src_rgb = np.asarray(normalized_source_img.resize((w, h), Image.Resampling.LANCZOS).convert("RGB"))

        mode = config.rgb_identity_restoration
        exec_mode = config.execution_mode

        if exec_mode == "raw_only" or mode == "off":
            logger.info("[COMPOSITOR_V13_3_9] Mode is '%s'/'%s': bypassing compositing", exec_mode, mode)
            repair_mask = np.zeros((h, w), dtype=np.uint8)
            return {
                "composite_img": raw_vae_img,
                "composite_rgba": raw_vae_img.convert("RGBA"),
                "assembled_fg_rgb": raw_rgb,
                "assembled_fg_alpha": np.full((h, w), 255, dtype=np.uint8),
                "localized_repair_mask": repair_mask,
                "repair_mask_path": debug_dir / f"{job_id}_17_localized_repair_mask.png",
                "actions": ["bypassed_raw_only"],
            }

        repair_actions = ["v13_3_9_continuous_volumetric_compositor"]

        # Parse target background color
        target_bg_color = getattr(config, "background_color", (211, 211, 211))
        if not isinstance(target_bg_color, tuple) or len(target_bg_color) != 3:
            from pipelines.uniform_swap.config import UniformSwapConfig
            target_bg_color = UniformSwapConfig.parse_bg_color(target_bg_color)

        src_rgb_to_use = identity_layer.get("illumination_corrected_rgb")
        if src_rgb_to_use is None or src_rgb_to_use.shape != src_rgb.shape:
            src_rgb_to_use = src_rgb.copy()
        else:
            src_rgb_to_use = src_rgb_to_use.copy()
            repair_actions.append("applied_illumination_corrected_source_rgb")

        # 1. Identity Masks from Audited Ontology
        from pipelines.uniform_swap.ontology_registry import (
            BISENET_CLOTH, SCHP_CLOTHING_CLASSES, BISENET_SKIN, BISENET_NECK, SCHP_SKIN_CLASSES,
        )

        authentic_head_neck_mask = identity_layer.get("authentic_head_neck_mask")
        if authentic_head_neck_mask is None:
            face_m = identity_layer.get("original_face_mask", np.zeros((h, w), dtype=bool))
            neck_m = identity_layer.get("original_neck_mask", np.zeros((h, w), dtype=bool))
            authentic_head_neck_mask = face_m | neck_m

        hair_m = identity_layer.get("original_hair_mask", np.zeros((h, w), dtype=bool))
        acc_m = identity_layer.get("original_accessory_mask", np.zeros((h, w), dtype=bool))

        biref_src = identity_layer.get("birefnet_alpha")
        if biref_src is None:
            biref_src = identity_layer.get("full_person_alpha")
        if biref_src is not None:
            if biref_src.dtype == np.uint8:
                src_person_matte = (biref_src.astype(np.float32) / 255.0).clip(0.0, 1.0)
                biref_src_u8 = biref_src
            else:
                src_person_matte = biref_src.clip(0.0, 1.0).astype(np.float32)
                biref_src_u8 = (src_person_matte * 255.0).astype(np.uint8)
        else:
            src_person_matte = np.ones((h, w), dtype=np.float32)
            biref_src_u8 = np.full((h, w), 255, dtype=np.uint8)

        # Pre-compositing edge decontamination
        try:
            from pipelines.uniform_swap.edge_decontamination import estimate_source_background_color, decontaminate_edges
            src_bg_col, bg_conf = estimate_source_background_color(src_rgb)
            if src_bg_col is not None and bg_conf >= 0.40:
                bg_delta = np.max(np.abs(np.array(src_bg_col, dtype=float) - np.array(target_bg_color, dtype=float)))
                if bg_delta > 35.0:
                    clean_src_rgb, clean_alpha, _ = decontaminate_edges(
                        src_rgb_to_use, biref_src_u8, src_bg_col, hair_mask=hair_m
                    )
                    src_rgb_to_use = clean_src_rgb
                    biref_src_u8 = clean_alpha
                    src_person_matte = clean_alpha.astype(np.float32) / 255.0
                    repair_actions.append(f"decontaminated_source_hair_fringe_spill (from RGB{src_bg_col})")
        except Exception as e:
            logger.warning("[COMPOSITOR_V13_3_9] Edge decontamination error: %s", e)

        src_chin_y = int(identity_layer.get("metrics", {}).get("chin_y", h * 0.50))
        src_fh = float(identity_layer.get("metrics", {}).get("face_height", h * 0.35))
        src_fcx = float(identity_layer.get("metrics", {}).get("face_center_x", w * 0.50))
        src_fw = float(identity_layer.get("metrics", {}).get("face_width", w * 0.35))

        # 2. Candidate Parsing and Anatomical Garment Registration
        logger.info("[COMPOSITOR_V13_3_9] Registering target garment to student anatomy...")
        from pipelines.uniform_swap.semantic_parser import semantic_parser
        from pipelines.uniform_swap.garment_registrar import garment_registrar

        cand_parse = semantic_parser.parse_source(raw_rgb, job_id=f"{job_id}_cand")
        cand_schp = cand_parse["schp_labels"]
        cand_bisenet = cand_parse["bisenet_res"]["parsing"]
        cand_matte = cand_parse["birefnet_alpha"]

        app = garment_registrar._get_app()
        raw_faces = app.get(cv2.cvtColor(raw_rgb, cv2.COLOR_RGB2BGR)) if app is not None else None
        if raw_faces and len(raw_faces) > 0:
            main_rf = max(raw_faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
            raw_chin_y = int(main_rf.bbox[3])
            raw_fh = float(main_rf.bbox[3] - main_rf.bbox[1])
            raw_fcx = float(main_rf.bbox[0] + main_rf.bbox[2]) * 0.5
        else:
            raw_chin_y = int(h * 0.50)
            raw_fh = float(h * 0.35)
            raw_fcx = float(w * 0.50)

        id_dict = {
            "metrics": {"chin_y": src_chin_y, "face_height": src_fh, "face_center_x": src_fcx, "face_width": src_fw},
            "face_bbox": identity_layer.get("face_bbox", (int(src_fcx - src_fw*0.5), int(src_chin_y - src_fh), int(src_fcx + src_fw*0.5), int(src_chin_y))),
        }
        M, scale, dx, dy = garment_registrar.compute_registration_matrix(
            raw_rgb, src_rgb, id_dict, raw_chin_y, raw_fh, raw_fcx
        )

        # 3. Garment Fabric Mask Generation
        cand_is_cloth = (np.isin(cand_bisenet, tuple(BISENET_CLOTH)) | np.isin(cand_schp, tuple(SCHP_CLOTHING_CLASSES))) & (cand_matte > 35)
        cand_is_skin = ((cand_schp == 13) | (cand_bisenet == 1) | (cand_bisenet == 14)) & (cand_matte > 35)
        cand_opening = (
            cand_is_skin
            & (np.arange(h)[:, None] >= raw_chin_y - int(0.05 * raw_fh))
            & (np.arange(h)[:, None] <= raw_chin_y + int(0.38 * raw_fh))
            & (np.abs(np.arange(w)[None, :] - raw_fcx) <= int(0.30 * raw_fh))
            & ~cand_is_cloth
        )
        cand_garment_fabric = cand_is_cloth & ~cand_opening

        # Warp into source coordinate space (BORDER_CONSTANT = 0, no edge extrapolation)
        warped_cand_rgb = cv2.warpAffine(raw_rgb, M, (w, h), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        warped_cand_matte = cv2.warpAffine(cand_matte.astype(np.float32), M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        warped_garment_fabric_mask = (cv2.warpAffine(cand_garment_fabric.astype(np.float32), M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0) > 0.40)
        warped_garment_alpha = np.where(warped_garment_fabric_mask, warped_cand_matte, 0.0).clip(0, 255).astype(np.uint8)

        # Color bleed to prevent dark resampling contours
        warped_cand_rgb_bled = _bleed_edge_rgb(warped_cand_rgb, warped_garment_alpha, radius=11)
        src_rgb_bled = _bleed_edge_rgb(src_rgb_to_use, biref_src_u8, radius=11)

        # 4. Volumetric Garment Occlusion (Stage F3 Principle)
        face_core = (np.arange(h)[:, None] <= src_chin_y + 5) & authentic_head_neck_mask
        garment_fabric_effective = warped_garment_fabric_mask & ~face_core
        visible_skin = authentic_head_neck_mask & ~garment_fabric_effective

        visible_skin_alpha = cv2.GaussianBlur(visible_skin.astype(np.float32) * 255.0, (3, 3), 0.8).clip(0, 255).astype(np.uint8)
        visible_skin_alpha[cv2.erode(visible_skin.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0] = 255

        # 5. Joint Hair and Accessory Asset (Stage G4 Principle)
        joint_hair_acc_mask = (hair_m | acc_m) & ~authentic_head_neck_mask
        joint_alpha = np.where(joint_hair_acc_mask & (biref_src_u8 > 20), biref_src_u8, 0).astype(np.uint8)
        joint_alpha = cv2.GaussianBlur(joint_alpha.astype(np.float32), (3, 3), 0.8).clip(0, 255).astype(np.uint8)
        joint_alpha[cv2.erode(joint_hair_acc_mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0] = np.maximum(
            joint_alpha[cv2.erode(joint_hair_acc_mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0],
            biref_src_u8[cv2.erode(joint_hair_acc_mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0]
        )

        # 6. Multi-Layer Occlusion-Aware RGBA Compositing
        bg_canvas = np.zeros_like(src_rgb)
        bg_canvas[:, :] = target_bg_color

        # V13.3.13 Â§8: close interior layer seams before blending.
        # Opt-in (Â§2): default OFF, so production output is unchanged. The
        # identity layer may request it per call, which is how Configuration H
        # enables it without mutating global state.
        _cc_enabled = identity_layer.get(
            "enable_complementary_coverage", ENABLE_COMPLEMENTARY_COVERAGE)
        warped_garment_alpha, visible_skin_alpha, joint_alpha, _seam_px = (
            _apply_complementary_coverage(
                warped_garment_alpha, visible_skin_alpha, joint_alpha,
                enabled=_cc_enabled)
        )
        if _seam_px:
            repair_actions.append(f"complementary_coverage_at_layer_seams({_seam_px}px)")

        # Layer 1: Target Garment
        fg_rgb, fg_alpha = _blend_straight_rgba(
            bg_canvas, np.full((h, w), 255, dtype=np.uint8),
            warped_cand_rgb_bled, warped_garment_alpha
        )
        repair_actions.append("layered_registered_target_garment")

        # Layer 2: Continuous Visible Skin
        fg_rgb, fg_alpha = _blend_straight_rgba(
            fg_rgb, fg_alpha,
            src_rgb_bled, visible_skin_alpha
        )
        repair_actions.append("layered_continuous_visible_skin")

        # Layer 3: Complete Hair and Authentic Accessories
        if np.any(joint_alpha > 0):
            fg_rgb, fg_alpha = _blend_straight_rgba(
                fg_rgb, fg_alpha,
                src_rgb_bled, joint_alpha
            )
            repair_actions.append("layered_joint_hair_and_accessories")

        # Build final assembled RGBA foreground
        subject_alpha = np.maximum.reduce([warped_garment_alpha, visible_skin_alpha, joint_alpha])
        assembled_rgba = np.dstack([fg_rgb, subject_alpha])

        # Flat composite on background
        final_composite_img = Image.fromarray(fg_rgb, "RGB")
        composite_rgba_pil = Image.fromarray(assembled_rgba, "RGBA")

        # Update identity_layer
        identity_layer["assembled_fg_rgba"] = assembled_rgba
        identity_layer["full_person_alpha"] = subject_alpha
        identity_layer["subject_matte"] = subject_alpha.astype(np.float32) / 255.0

        # Save diagnostic artifacts
        Image.fromarray(src_rgb).save(debug_dir / f"{job_id}_01_original_source.png")
        Image.fromarray(warped_cand_rgb).save(debug_dir / f"{job_id}_02_registered_candidate.png")
        Image.fromarray(visible_skin_alpha).save(debug_dir / f"{job_id}_05_visible_skin_alpha.png")
        Image.fromarray(joint_alpha).save(debug_dir / f"{job_id}_06_hair_accessory_alpha.png")
        final_composite_img.save(debug_dir / f"{job_id}_final_composite.png")
        final_composite_img.save(debug_dir / "final_composite.png")

        return {
            "composite_img": final_composite_img,
            "composite_rgba": composite_rgba_pil,
            "assembled_fg_rgb": fg_rgb,
            "assembled_fg_alpha": subject_alpha,
            "localized_repair_mask": np.zeros((h, w), dtype=np.uint8),
            "repair_mask_path": debug_dir / f"{job_id}_17_localized_repair_mask.png",
            "actions": repair_actions,
            "registration_scale": scale,
            "registration_dx": dx,
            "registration_dy": dy,
        }

    def _composite_v13_3_4(
        self,
        raw_vae_img: Image.Image,
        normalized_source_img: Image.Image,
        identity_layer: Dict[str, Any],
        raw_quality: Dict[str, Any],
        config: UniformSwapConfig,
        job_id: str = "qwen_uniform",
        debug_dir: Optional[Path] = None,
    ) -> Dict[str, Any]:
        """V13.3.4: Continuous Anatomical Skin Integration and Semantic Compositor."""
        if debug_dir is None:
            debug_dir = Path("outputs/debug_phases")
        debug_dir.mkdir(parents=True, exist_ok=True)

        w, h = config.output_resolution
        raw_rgb = np.asarray(raw_vae_img.resize((w, h), Image.Resampling.LANCZOS).convert("RGB"))
        src_rgb = np.asarray(normalized_source_img.resize((w, h), Image.Resampling.LANCZOS).convert("RGB"))

        mode = config.rgb_identity_restoration
        exec_mode = config.execution_mode

        if exec_mode == "raw_only" or mode == "off":
            logger.info("[COMPOSITOR_V13_3_4] Mode is '%s'/'%s': bypassing compositing", exec_mode, mode)
            repair_mask = np.zeros((h, w), dtype=np.uint8)
            return {
                "composite_img": raw_vae_img,
                "composite_rgba": raw_vae_img.convert("RGBA"),
                "assembled_fg_rgb": raw_rgb,
                "assembled_fg_alpha": np.full((h, w), 255, dtype=np.uint8),
                "localized_repair_mask": repair_mask,
                "repair_mask_path": debug_dir / f"{job_id}_17_localized_repair_mask.png",
                "actions": ["bypassed_raw_only"],
            }

        repair_actions = ["v13_3_4_continuous_skin_integration"]

        # Parse target background color
        target_bg_color = getattr(config, "background_color", (255, 255, 255))
        if not isinstance(target_bg_color, tuple) or len(target_bg_color) != 3:
            from pipelines.uniform_swap.config import UniformSwapConfig
            target_bg_color = UniformSwapConfig.parse_bg_color(target_bg_color)

        src_rgb_to_use = identity_layer.get("illumination_corrected_rgb")
        if src_rgb_to_use is None or src_rgb_to_use.shape != src_rgb.shape:
            src_rgb_to_use = src_rgb.copy()
        else:
            src_rgb_to_use = src_rgb_to_use.copy()
            repair_actions.append("applied_illumination_corrected_source_rgb")

        # 1. Source Identity Masks
        face_m = identity_layer.get("original_face_mask", np.zeros((h, w), dtype=bool))
        ears_m = identity_layer.get("original_ears_mask", np.zeros((h, w), dtype=bool))
        earring_m = identity_layer.get("original_earring_mask", np.zeros((h, w), dtype=bool))
        neck_m = identity_layer.get("original_neck_mask", np.zeros((h, w), dtype=bool))
        hair_m = identity_layer.get("original_hair_mask", np.zeros((h, w), dtype=bool))
        acc_m = identity_layer.get("original_accessory_mask", np.zeros((h, w), dtype=bool))
        garment_m = identity_layer.get("original_garment_mask", np.zeros((h, w), dtype=bool))

        biref_src = identity_layer.get("birefnet_alpha")
        if biref_src is None:
            biref_src = identity_layer.get("full_person_alpha")
        if biref_src is not None:
            src_person_matte = (biref_src.astype(np.float32) / 255.0).clip(0.0, 1.0)
        else:
            src_person_matte = np.ones((h, w), dtype=np.float32)

        # Pre-compositing edge decontamination: clean colored studio spill from source hair fringe
        try:
            from pipelines.uniform_swap.edge_decontamination import estimate_source_background_color, decontaminate_edges
            src_bg_col, bg_conf = estimate_source_background_color(src_rgb)
            if src_bg_col is not None and bg_conf >= 0.40:
                bg_delta = np.max(np.abs(np.array(src_bg_col, dtype=float) - np.array(target_bg_color, dtype=float)))
                if bg_delta > 35.0:
                    clean_src_rgb, clean_alpha, decontam_info = decontaminate_edges(
                        src_rgb_to_use, (src_person_matte * 255).astype(np.uint8), src_bg_col, hair_mask=hair_m
                    )
                    src_rgb_to_use = clean_src_rgb
                    src_person_matte = clean_alpha.astype(np.float32) / 255.0
                    repair_actions.append(f"decontaminated_source_hair_fringe_spill (from RGB{src_bg_col})")
        except Exception as e:
            logger.warning("[COMPOSITOR_V13_3_4] Edge decontamination error: %s", e)

        src_chin_y = int(identity_layer.get("metrics", {}).get("chin_y", h * 0.50))
        src_fh = float(identity_layer.get("metrics", {}).get("face_height", h * 0.35))
        src_fcx = float(identity_layer.get("metrics", {}).get("face_center_x", w * 0.50))
        src_fw = float(identity_layer.get("metrics", {}).get("face_width", w * 0.35))

        # Face core includes ears and earrings
        if earring_m is not None and np.any(earring_m):
            ears_m = ears_m | earring_m

        # Braids / long hair draping over chest
        braids_m = (hair_m | acc_m) & (np.arange(h)[:, None] >= src_chin_y) & (src_person_matte > 0.15)
        scalp_m = hair_m & ~braids_m

        # 2. Candidate Parsing and Anatomical Garment Registration
        logger.info("[COMPOSITOR_V13_3_4] Registering target garment to source student anatomy...")
        from pipelines.schp_service import parse as parse_schp
        from pipelines.birefnet_service import extract_matte
        from pipelines.uniform_swap.garment_registrar import garment_registrar

        cand_schp = parse_schp(raw_rgb)
        cand_labels = cand_schp["labels"]
        cand_matte = extract_matte(Image.fromarray(raw_rgb))

        app = garment_registrar._get_app()
        raw_faces = app.get(cv2.cvtColor(raw_rgb, cv2.COLOR_RGB2BGR)) if app is not None else None
        if raw_faces and len(raw_faces) > 0:
            main_rf = max(raw_faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
            raw_chin_y = int(main_rf.bbox[3])
            raw_fh = float(main_rf.bbox[3] - main_rf.bbox[1])
            raw_fcx = float(main_rf.bbox[0] + main_rf.bbox[2]) * 0.5
        else:
            raw_chin_y = int(h * 0.50)
            raw_fh = float(h * 0.35)
            raw_fcx = float(w * 0.50)

        cues = identity_layer.get("cues", {})
        M, scale, dx, dy = garment_registrar.compute_registration_matrix(
            raw_rgb, src_rgb, identity_layer, raw_chin_y, raw_fh, raw_fcx
        )
        comps = garment_registrar.decompose_garment(raw_rgb, cand_labels, cand_matte, cues, raw_chin_y, raw_fh, raw_fcx)
        reg_g = garment_registrar.register_and_warp(comps, cand_matte, M, scale, dx, dy, (h, w), src_person_matte, src_chin_y)

        # Warp candidate labels to source coordinate space for missing skin reconstruction
        cand_labels_warped = cv2.warpAffine(cand_labels, M, (w, h), flags=cv2.INTER_NEAREST)

        # 3. Continuous Anatomical Skin Integration & Dynamic Neckline
        (
            skin_rgb,
            skin_alpha,
            visible_opening_mask,
            missing_skin_mask,
            reconstructed_skin_layer,
        ) = garment_registrar.integrate_continuous_skin(
            src_rgb=src_rgb_to_use,
            src_person_matte=src_person_matte,
            face_mask=face_m,
            neck_mask=neck_m,
            ears_mask=ears_m,
            orig_garment_mask=garment_m,
            registered_garment=reg_g,
            raw_registered_rgb=reg_g.warped_rgb,
            cand_labels_warped=cand_labels_warped,
            src_chin_y=src_chin_y,
            src_fh=src_fh,
            src_fcx=src_fcx,
        )

        # Pre-bleed edges to eliminate black resampling contours
        warped_rgb_bled = _bleed_edge_rgb(reg_g.warped_rgb, reg_g.warped_alpha, radius=15)
        skin_rgb_bled = _bleed_edge_rgb(skin_rgb, skin_alpha, radius=15)
        src_rgb_bled = _bleed_edge_rgb(src_rgb_to_use, (src_person_matte * 255.0).astype(np.uint8), radius=15)

        # 4. Multi-Layer Occlusion-Aware RGBA Compositing
        # Layer 1: Registered Target Garment Body
        fg_rgb = warped_rgb_bled.copy()
        fg_alpha = reg_g.warped_alpha.copy()

        # Layer 2: Continuous Anatomical Skin (Face, Jawline, Ears, and Neck)
        fg_rgb, fg_alpha = _blend_straight_rgba(fg_rgb, fg_alpha, skin_rgb_bled, skin_alpha)
        repair_actions.append("layered_continuous_anatomical_skin_surface")

        # Layer 3: Registered Collar Lapels & Tie Knot (strictly OVER neck skin)
        collar_tie_m = reg_g.collar_lapels_mask | reg_g.tie_knot_mask
        if np.any(collar_tie_m):
            ct_alpha = cv2.GaussianBlur(collar_tie_m.astype(np.float32) * 255.0, (3, 3), 1.0).clip(0, 255).astype(np.uint8)
            fg_rgb, fg_alpha = _blend_straight_rgba(fg_rgb, fg_alpha, warped_rgb_bled, ct_alpha)
            repair_actions.append("layered_registered_target_collar_and_tie_knot_over_skin")

        # Layer 4: Original Scalp Hair
        if np.any(scalp_m):
            if biref_src is not None:
                scalp_alpha = np.where(scalp_m & (biref_src > 30), biref_src, 0).astype(np.uint8)
            else:
                scalp_alpha = (scalp_m.astype(np.float32) * 255.0).astype(np.uint8)
            fg_rgb, fg_alpha = _blend_straight_rgba(fg_rgb, fg_alpha, src_rgb_bled, scalp_alpha)
            repair_actions.append("layered_original_scalp_hair")

        # Layer 5: Original Braids & Long Hair (draping over garment)
        if np.any(braids_m):
            if biref_src is not None:
                braids_alpha = np.where(braids_m & (biref_src > 30), biref_src, 0).astype(np.uint8)
            else:
                braids_alpha = (braids_m.astype(np.float32) * 255.0).astype(np.uint8)
            fg_rgb, fg_alpha = _blend_straight_rgba(fg_rgb, fg_alpha, src_rgb_bled, braids_alpha)
            repair_actions.append("layered_original_braids_over_garment")

        # Layer 6: Tracked Individual Accessories (full instance preservation, on top)
        if np.any(acc_m):
            acc_alpha = cv2.GaussianBlur(acc_m.astype(np.float32) * 255.0, (3, 3), 0.8).clip(0, 255).astype(np.uint8)
            acc_alpha[acc_m] = 255
            fg_rgb, fg_alpha = _blend_straight_rgba(fg_rgb, fg_alpha, src_rgb_bled, acc_alpha)
            repair_actions.append("layered_authentic_hair_accessories_and_ribbons")

        # Final edge bleed on assembled foreground
        fg_rgb = _bleed_edge_rgb(fg_rgb, fg_alpha, radius=11)

        assembled_rgba = np.dstack([fg_rgb, fg_alpha])
        composite_rgba_pil = Image.fromarray(assembled_rgba, "RGBA")

        # Update identity_layer
        identity_layer["assembled_fg_rgba"] = assembled_rgba
        identity_layer["full_person_alpha"] = fg_alpha
        identity_layer["subject_matte"] = fg_alpha.astype(np.float32) / 255.0

        # Create flat preview RGB composite on target background
        sm_3ch = (fg_alpha.astype(np.float32) / 255.0)[:, :, None]
        bg_arr = np.zeros_like(fg_rgb, dtype=np.float32)
        bg_arr[:, :] = target_bg_color
        precrop_rgb = np.clip(fg_rgb.astype(np.float32) * sm_3ch + bg_arr * (1.0 - sm_3ch), 0, 255).astype(np.uint8)
        precrop_rgb[fg_alpha < 5] = target_bg_color
        final_composite_img = Image.fromarray(precrop_rgb, "RGB")

        # Save all intermediate debugging artifacts (Section 10)
        Image.fromarray(src_rgb).save(debug_dir / f"{job_id}_01_original_source.png")
        Image.fromarray(src_rgb).save(debug_dir / "01_original_source.png")
        Image.fromarray(face_m.astype(np.uint8) * 255).save(debug_dir / f"{job_id}_05_face_mask.png")
        Image.fromarray(face_m.astype(np.uint8) * 255).save(debug_dir / "05_face_mask.png")
        Image.fromarray(neck_m.astype(np.uint8) * 255).save(debug_dir / f"{job_id}_08_neck_mask.png")
        Image.fromarray(neck_m.astype(np.uint8) * 255).save(debug_dir / "08_neck_mask.png")
        Image.fromarray(hair_m.astype(np.uint8) * 255).save(debug_dir / f"{job_id}_06_hair_mask.png")
        Image.fromarray(hair_m.astype(np.uint8) * 255).save(debug_dir / "06_hair_mask.png")
        Image.fromarray(acc_m.astype(np.uint8) * 255).save(debug_dir / f"{job_id}_07_accessory_mask.png")
        Image.fromarray(acc_m.astype(np.uint8) * 255).save(debug_dir / "07_accessory_mask.png")
        Image.fromarray(garment_m.astype(np.uint8) * 255).save(debug_dir / f"{job_id}_09_original_garment_mask.png")
        Image.fromarray(garment_m.astype(np.uint8) * 255).save(debug_dir / "09_original_garment_mask.png")

        Image.fromarray(reg_g.warped_rgb).save(debug_dir / f"{job_id}_04_candidate_garment_rgb.png")
        Image.fromarray(reg_g.warped_rgb).save(debug_dir / "04_candidate_garment_rgb.png")
        Image.fromarray(reg_g.warped_alpha).save(debug_dir / f"{job_id}_04_candidate_garment_alpha.png")
        Image.fromarray(reg_g.warped_alpha).save(debug_dir / "04_candidate_garment_alpha.png")
        reg_rgba = np.dstack([reg_g.warped_rgb, reg_g.warped_alpha])
        Image.fromarray(reg_rgba).save(debug_dir / f"{job_id}_04_registered_garment_rgba.png")
        Image.fromarray(reg_rgba).save(debug_dir / "04_registered_garment_rgba.png")

        Image.fromarray(skin_rgb).save(debug_dir / f"{job_id}_registered_target_skin.png")
        Image.fromarray(skin_rgb).save(debug_dir / "registered_target_skin.png")
        Image.fromarray(visible_opening_mask.astype(np.uint8) * 255).save(debug_dir / f"{job_id}_target_neckline_opening_mask.png")
        Image.fromarray(visible_opening_mask.astype(np.uint8) * 255).save(debug_dir / "target_neckline_opening_mask.png")
        Image.fromarray(missing_skin_mask.astype(np.uint8) * 255).save(debug_dir / f"{job_id}_missing_skin_mask.png")
        Image.fromarray(missing_skin_mask.astype(np.uint8) * 255).save(debug_dir / "missing_skin_mask.png")
        Image.fromarray(reconstructed_skin_layer).save(debug_dir / f"{job_id}_reconstructed_skin_layer.png")
        Image.fromarray(reconstructed_skin_layer).save(debug_dir / "reconstructed_skin_layer.png")

        bg_contam_m = np.zeros((h, w), dtype=np.uint8)
        Image.fromarray(bg_contam_m).save(debug_dir / f"{job_id}_background_contamination_mask.png")
        Image.fromarray(bg_contam_m).save(debug_dir / "background_contamination_mask.png")

        Image.fromarray(fg_alpha).save(debug_dir / f"{job_id}_final_alpha_matte.png")
        Image.fromarray(fg_alpha).save(debug_dir / "final_alpha_matte.png")
        final_composite_img.save(debug_dir / f"{job_id}_final_composite.png")
        final_composite_img.save(debug_dir / "final_composite.png")

        # Color-coded pixel ownership map (Section 10)
        pixel_map = np.zeros((h, w, 3), dtype=np.uint8)
        pixel_map[:, :] = [30, 30, 30]  # Background dark
        pixel_map[reg_g.body_mask & (reg_g.warped_alpha > 50)] = [70, 130, 240]  # Garment body blue
        pixel_map[skin_alpha > 50] = [230, 180, 140]  # Continuous skin tan
        if np.any(missing_skin_mask):
            pixel_map[missing_skin_mask] = [240, 220, 80]  # Reconstructed skin yellow
        if np.any(reg_g.collar_lapels_mask):
            pixel_map[reg_g.collar_lapels_mask] = [220, 40, 40]  # Collar lapels red
        if np.any(reg_g.tie_knot_mask):
            pixel_map[reg_g.tie_knot_mask] = [140, 40, 180]  # Tie knot purple
        if np.any(hair_m):
            pixel_map[hair_m & (src_person_matte > 0.20)] = [80, 50, 40]  # Hair brown
        if np.any(acc_m):
            pixel_map[acc_m] = [230, 50, 180]  # Accessories magenta
        Image.fromarray(pixel_map).save(debug_dir / f"{job_id}_pixel_ownership_map.png")
        Image.fromarray(pixel_map).save(debug_dir / "pixel_ownership_map.png")

        Image.fromarray(assembled_rgba).save(debug_dir / f"{job_id}_17_assembled_foreground_rgba.png")
        Image.fromarray(assembled_rgba).save(debug_dir / "17_assembled_foreground_rgba.png")
        Image.fromarray(fg_rgb).save(debug_dir / f"{job_id}_17_assembled_foreground_rgb.png")
        Image.fromarray(fg_rgb).save(debug_dir / "17_assembled_foreground_rgb.png")
        Image.fromarray(fg_alpha).save(debug_dir / f"{job_id}_17_assembled_foreground_alpha.png")
        Image.fromarray(fg_alpha).save(debug_dir / "17_assembled_foreground_alpha.png")
        final_composite_img.save(debug_dir / f"{job_id}_17_protected_source_composite.png")
        final_composite_img.save(debug_dir / "17_protected_source_composite.png")
        final_composite_img.save(debug_dir / f"{job_id}_09_white_background_composite.png")
        final_composite_img.save(debug_dir / "09_white_background_composite.png")

        localized_repair_mask = (reg_g.warped_alpha > 0).astype(np.uint8) * 255
        repair_mask_path = debug_dir / f"{job_id}_17_localized_repair_mask.png"
        Image.fromarray(localized_repair_mask).save(repair_mask_path)
        Image.fromarray(localized_repair_mask).save(debug_dir / "17_localized_repair_mask.png")

        return {
            "composite_img": final_composite_img,
            "composite_rgba": composite_rgba_pil,
            "assembled_fg_rgb": fg_rgb,
            "assembled_fg_alpha": fg_alpha,
            "localized_repair_mask": localized_repair_mask,
            "repair_mask_path": repair_mask_path,
            "actions": repair_actions,
        }

    def _composite_v13_3_3(
        self,
        raw_vae_img: Image.Image,
        normalized_source_img: Image.Image,
        identity_layer: Dict[str, Any],
        raw_quality: Dict[str, Any],
        config: UniformSwapConfig,
        job_id: str = "qwen_uniform",
        debug_dir: Optional[Path] = None,
    ) -> Dict[str, Any]:
        """V13.3.3: Anatomical Garment Registration & 7-Layer Semantic Occlusion-Aware Compositor."""
        if debug_dir is None:
            debug_dir = Path("outputs/debug_phases")
        debug_dir.mkdir(parents=True, exist_ok=True)

        w, h = config.output_resolution
        raw_rgb = np.asarray(raw_vae_img.resize((w, h), Image.Resampling.LANCZOS).convert("RGB"))
        src_rgb = np.asarray(normalized_source_img.resize((w, h), Image.Resampling.LANCZOS).convert("RGB"))

        mode = config.rgb_identity_restoration
        exec_mode = config.execution_mode

        if exec_mode == "raw_only" or mode == "off":
            logger.info("[COMPOSITOR_V13_3_3] Mode is '%s'/'%s': bypassing compositing", exec_mode, mode)
            repair_mask = np.zeros((h, w), dtype=np.uint8)
            return {
                "composite_img": raw_vae_img,
                "composite_rgba": raw_vae_img.convert("RGBA"),
                "assembled_fg_rgb": raw_rgb,
                "assembled_fg_alpha": np.full((h, w), 255, dtype=np.uint8),
                "localized_repair_mask": repair_mask,
                "repair_mask_path": debug_dir / f"{job_id}_17_localized_repair_mask.png",
                "actions": ["bypassed_raw_only"],
            }

        repair_actions = ["v13_3_3_anatomical_registration"]

        src_rgb_to_use = identity_layer.get("illumination_corrected_rgb")
        if src_rgb_to_use is None or src_rgb_to_use.shape != src_rgb.shape:
            src_rgb_to_use = src_rgb.copy()
        else:
            src_rgb_to_use = src_rgb_to_use.copy()
            repair_actions.append("applied_illumination_corrected_source_rgb")

        # 1. Source Identity Masks
        face_m = identity_layer.get("original_face_mask", np.zeros((h, w), dtype=bool))
        ears_m = identity_layer.get("original_ears_mask", np.zeros((h, w), dtype=bool))
        earring_m = identity_layer.get("original_earring_mask", np.zeros((h, w), dtype=bool))
        hair_m = identity_layer.get("original_hair_mask", np.zeros((h, w), dtype=bool))
        acc_m = identity_layer.get("original_accessory_mask", np.zeros((h, w), dtype=bool))

        biref_src = identity_layer.get("birefnet_alpha")
        if biref_src is None:
            biref_src = identity_layer.get("full_person_alpha")
        if biref_src is not None:
            src_person_matte = (biref_src.astype(np.float32) / 255.0).clip(0.0, 1.0)
        else:
            src_person_matte = np.ones((h, w), dtype=np.float32)

        src_chin_y = int(identity_layer.get("metrics", {}).get("chin_y", h * 0.50))
        src_fh = float(identity_layer.get("metrics", {}).get("face_height", h * 0.35))
        src_fcx = float(identity_layer.get("metrics", {}).get("face_center_x", w * 0.50))
        src_fw = float(identity_layer.get("metrics", {}).get("face_width", w * 0.35))

        # Face core: face, ears, and earrings bounded strictly by authentic subject matte
        face_core = face_m.copy()
        if ears_m is not None and np.any(ears_m):
            ears_dil = cv2.dilate(ears_m.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
            ears_dil &= (src_person_matte > 0.20)
            face_core |= ears_dil
        if earring_m is not None and np.any(earring_m):
            face_core |= earring_m
        face_core &= (src_person_matte > 0.20)

        # Braids / long hair draping over chest
        braids_m = (hair_m | acc_m) & (np.arange(h)[:, None] >= src_chin_y) & (src_person_matte > 0.15)
        scalp_m = hair_m & ~braids_m

        # 2. Candidate Parsing and Anatomical Garment Registration
        logger.info("[COMPOSITOR_V13_3_3] Registering target garment to source student anatomy...")
        from pipelines.schp_service import parse as parse_schp
        from pipelines.birefnet_service import extract_matte
        from pipelines.uniform_swap.garment_registrar import garment_registrar

        cand_schp = parse_schp(raw_rgb)
        cand_labels = cand_schp["labels"]
        cand_matte = extract_matte(Image.fromarray(raw_rgb))

        # Raw face geometry
        app = garment_registrar._get_app()
        raw_faces = app.get(cv2.cvtColor(raw_rgb, cv2.COLOR_RGB2BGR)) if app is not None else None
        if raw_faces and len(raw_faces) > 0:
            main_rf = max(raw_faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
            raw_chin_y = int(main_rf.bbox[3])
            raw_fh = float(main_rf.bbox[3] - main_rf.bbox[1])
            raw_fcx = float(main_rf.bbox[0] + main_rf.bbox[2]) * 0.5
        else:
            raw_chin_y = int(h * 0.50)
            raw_fh = float(h * 0.35)
            raw_fcx = float(w * 0.50)

        # Compute transformation M and decompose garment
        cues = identity_layer.get("cues", {})
        M, scale, dx, dy = garment_registrar.compute_registration_matrix(
            raw_rgb, src_rgb, identity_layer, raw_chin_y, raw_fh, raw_fcx
        )
        comps = garment_registrar.decompose_garment(raw_rgb, cand_labels, cand_matte, cues, raw_chin_y, raw_fh, raw_fcx)
        reg_g = garment_registrar.register_and_warp(comps, cand_matte, M, scale, dx, dy, (h, w), src_person_matte, src_chin_y)

        # Extract dynamic visible neck skin inside collar opening
        dyn_neck_m = garment_registrar.extract_dynamic_neck(
            src_rgb_to_use, src_person_matte, src_chin_y, src_fh, src_fcx, face_core, reg_g
        )

        # Save Registered Garment Diagnostics (04_*)
        Image.fromarray(reg_g.warped_rgb).save(debug_dir / f"{job_id}_04_candidate_garment_rgb.png")
        Image.fromarray(reg_g.warped_rgb).save(debug_dir / "04_candidate_garment_rgb.png")
        Image.fromarray(reg_g.warped_alpha).save(debug_dir / f"{job_id}_04_candidate_garment_alpha.png")
        Image.fromarray(reg_g.warped_alpha).save(debug_dir / "04_candidate_garment_alpha.png")
        reg_rgba = np.dstack([reg_g.warped_rgb, reg_g.warped_alpha])
        Image.fromarray(reg_rgba).save(debug_dir / f"{job_id}_04_registered_garment_rgba.png")
        Image.fromarray(reg_rgba).save(debug_dir / "04_registered_garment_rgba.png")

        # 3. 7-Layer Semantic Occlusion-Aware Compositing
        logger.info("[COMPOSITOR_V13_3_3] Assembling 7 semantic occlusion-aware RGBA layers...")

        # Pre-bleed source and garment edges to eliminate black resampling contours
        warped_rgb_bled = _bleed_edge_rgb(reg_g.warped_rgb, reg_g.warped_alpha, radius=15)
        src_rgb_bled = _bleed_edge_rgb(src_rgb_to_use, (src_person_matte * 255.0).astype(np.uint8), radius=15)

        # Layer 1: Registered Target Garment Body
        fg_rgb = warped_rgb_bled.copy()
        fg_alpha = reg_g.warped_alpha.copy()

        # Layer 2: Dynamic Throat / Neck Skin (inside collar opening only)
        if np.any(dyn_neck_m):
            neck_alpha = cv2.GaussianBlur(dyn_neck_m.astype(np.float32) * 255.0, (5, 5), 1.5).clip(0, 255).astype(np.uint8)
            fg_rgb, fg_alpha = _blend_straight_rgba(fg_rgb, fg_alpha, src_rgb_bled, neck_alpha)
            repair_actions.append("layered_dynamic_throat_skin_in_collar_opening")

        # Layer 3: Collar Lapels & Tie Knot (strictly OVER neck skin, never erased by neck)
        collar_tie_m = reg_g.collar_lapels_mask | reg_g.tie_knot_mask
        if np.any(collar_tie_m):
            ct_alpha = cv2.GaussianBlur(collar_tie_m.astype(np.float32) * 255.0, (3, 3), 1.0).clip(0, 255).astype(np.uint8)
            fg_rgb, fg_alpha = _blend_straight_rgba(fg_rgb, fg_alpha, warped_rgb_bled, ct_alpha)
            repair_actions.append("layered_target_collar_and_tie_knot_over_neck")

        # Layer 4: Protected Original Face Core & Ears (100% authentic pixels)
        face_alpha = cv2.GaussianBlur(face_core.astype(np.float32) * 255.0, (3, 3), 1.0).clip(0, 255).astype(np.uint8)
        face_alpha[face_core] = 255
        fg_rgb, fg_alpha = _blend_straight_rgba(fg_rgb, fg_alpha, src_rgb_bled, face_alpha)
        repair_actions.append("layered_protected_original_face_core_and_ears")

        # Layer 5: Original Scalp Hair
        if np.any(scalp_m):
            if biref_src is not None:
                scalp_alpha = np.where(scalp_m & (biref_src > 30), biref_src, 0).astype(np.uint8)
            else:
                scalp_alpha = (scalp_m.astype(np.float32) * 255.0).astype(np.uint8)
            fg_rgb, fg_alpha = _blend_straight_rgba(fg_rgb, fg_alpha, src_rgb_bled, scalp_alpha)
            repair_actions.append("layered_original_scalp_hair")

        # Layer 6: Original Braids & Long Hair (draping over garment)
        if np.any(braids_m):
            if biref_src is not None:
                braids_alpha = np.where(braids_m & (biref_src > 30), biref_src, 0).astype(np.uint8)
            else:
                braids_alpha = (braids_m.astype(np.float32) * 255.0).astype(np.uint8)
            fg_rgb, fg_alpha = _blend_straight_rgba(fg_rgb, fg_alpha, src_rgb_bled, braids_alpha)
            repair_actions.append("layered_original_braids_over_garment")

        # Layer 7: Original Accessories & Ribbons (tracked instances, placed on top)
        if np.any(acc_m):
            acc_alpha = cv2.GaussianBlur(acc_m.astype(np.float32) * 255.0, (3, 3), 1.0).clip(0, 255).astype(np.uint8)
            acc_alpha[acc_m] = 255
            fg_rgb, fg_alpha = _blend_straight_rgba(fg_rgb, fg_alpha, src_rgb_bled, acc_alpha)
            repair_actions.append("layered_authentic_hair_accessories_and_ribbons")

        # Final edge color bleed on assembled foreground
        fg_rgb = _bleed_edge_rgb(fg_rgb, fg_alpha, radius=11)

        # Save Assembled Foreground RGBA (17_*)
        assembled_rgba = np.dstack([fg_rgb, fg_alpha])
        composite_rgba_pil = Image.fromarray(assembled_rgba, "RGBA")

        Image.fromarray(assembled_rgba).save(debug_dir / f"{job_id}_17_assembled_foreground_rgba.png")
        Image.fromarray(assembled_rgba).save(debug_dir / "17_assembled_foreground_rgba.png")
        Image.fromarray(fg_rgb).save(debug_dir / f"{job_id}_17_assembled_foreground_rgb.png")
        Image.fromarray(fg_rgb).save(debug_dir / "17_assembled_foreground_rgb.png")
        Image.fromarray(fg_alpha).save(debug_dir / f"{job_id}_17_assembled_foreground_alpha.png")
        Image.fromarray(fg_alpha).save(debug_dir / "17_assembled_foreground_alpha.png")

        # Update identity_layer
        identity_layer["assembled_fg_rgba"] = assembled_rgba
        identity_layer["full_person_alpha"] = fg_alpha
        identity_layer["subject_matte"] = fg_alpha.astype(np.float32) / 255.0

        # Flat preview composite
        target_bg_color = getattr(config, "background_color", (255, 255, 255))
        if not isinstance(target_bg_color, tuple) or len(target_bg_color) != 3:
            target_bg_color = UniformSwapConfig.parse_bg_color(target_bg_color)

        sm_3ch = (fg_alpha.astype(np.float32) / 255.0)[:, :, None]
        bg_arr = np.zeros_like(fg_rgb, dtype=np.float32)
        bg_arr[:, :] = target_bg_color
        precrop_rgb = np.clip(fg_rgb.astype(np.float32) * sm_3ch + bg_arr * (1.0 - sm_3ch), 0, 255).astype(np.uint8)
        precrop_rgb[fg_alpha < 5] = target_bg_color
        final_composite_img = Image.fromarray(precrop_rgb, "RGB")

        final_composite_img.save(debug_dir / f"{job_id}_17_protected_source_composite.png")
        final_composite_img.save(debug_dir / "17_protected_source_composite.png")
        final_composite_img.save(debug_dir / f"{job_id}_09_white_background_composite.png")
        final_composite_img.save(debug_dir / "09_white_background_composite.png")
        final_composite_img.save(debug_dir / f"{job_id}_18_final_output.png")
        final_composite_img.save(debug_dir / "18_final_output.png")

        localized_repair_mask = (reg_g.warped_alpha > 0).astype(np.uint8) * 255
        repair_mask_path = debug_dir / f"{job_id}_17_localized_repair_mask.png"
        Image.fromarray(localized_repair_mask).save(repair_mask_path)
        Image.fromarray(localized_repair_mask).save(debug_dir / "17_localized_repair_mask.png")

        return {
            "composite_img": final_composite_img,
            "composite_rgba": composite_rgba_pil,
            "assembled_fg_rgb": fg_rgb,
            "assembled_fg_alpha": fg_alpha,
            "localized_repair_mask": localized_repair_mask,
            "repair_mask_path": repair_mask_path,
            "actions": repair_actions,
        }

    def _composite_v13_3_2(
        self,
        raw_vae_img: Image.Image,
        normalized_source_img: Image.Image,
        identity_layer: Dict[str, Any],
        raw_quality: Dict[str, Any],
        config: UniformSwapConfig,
        job_id: str = "qwen_uniform",
        debug_dir: Optional[Path] = None,
    ) -> Dict[str, Any]:
        """Legacy flat-paste V13.3.2 compositing (preserved for rollback and regression testing)."""
        """Execute garment-only extraction and 5-layer RGBA subject compositing."""
        if debug_dir is None:
            debug_dir = Path("outputs/debug_phases")
        debug_dir.mkdir(parents=True, exist_ok=True)

        w, h = config.output_resolution
        raw_rgb = np.asarray(raw_vae_img.resize((w, h), Image.Resampling.LANCZOS).convert("RGB"))
        src_rgb = np.asarray(normalized_source_img.resize((w, h), Image.Resampling.LANCZOS).convert("RGB"))

        mode = config.rgb_identity_restoration
        exec_mode = config.execution_mode

        # â”€â”€ Diagnostic / Raw-Only Mode â”€â”€
        if exec_mode == "raw_only" or mode == "off":
            logger.info("[COMPOSITOR] Mode is '%s'/'%s': bypassing compositing", exec_mode, mode)
            repair_mask = np.zeros((h, w), dtype=np.uint8)
            return {
                "composite_img": raw_vae_img,
                "composite_rgba": raw_vae_img.convert("RGBA"),
                "assembled_fg_rgb": raw_rgb,
                "assembled_fg_alpha": np.full((h, w), 255, dtype=np.uint8),
                "localized_repair_mask": repair_mask,
                "repair_mask_path": debug_dir / f"{job_id}_17_localized_repair_mask.png",
                "actions": ["bypassed_raw_only"],
            }

        repair_actions = []

        # â”€â”€ Illumination Correction Check (T031) â”€â”€
        src_rgb_to_use = identity_layer.get("illumination_corrected_rgb")
        if src_rgb_to_use is None or src_rgb_to_use.shape != src_rgb.shape:
            src_rgb_to_use = src_rgb
        else:
            repair_actions.append("applied_illumination_corrected_source_rgb")

        # â”€â”€ Geometry and Masks from Identity Layer â”€â”€
        face_m = identity_layer.get("original_face_mask", np.zeros((h, w), dtype=bool))
        ears_m = identity_layer.get("original_ears_mask", np.zeros((h, w), dtype=bool))
        earring_m = identity_layer.get("original_earring_mask", np.zeros((h, w), dtype=bool))
        hair_m = identity_layer.get("original_hair_mask", np.zeros((h, w), dtype=bool))
        acc_m = identity_layer.get("original_accessory_mask", np.zeros((h, w), dtype=bool))
        neck_m = identity_layer.get("original_neck_mask", np.zeros((h, w), dtype=bool))
        garment_m = identity_layer.get("original_garment_mask", np.zeros((h, w), dtype=bool))

        biref_src = identity_layer.get("birefnet_alpha")
        if biref_src is None:
            biref_src = identity_layer.get("full_person_alpha")
        if biref_src is not None:
            src_person_matte = (biref_src.astype(np.float32) / 255.0).clip(0.0, 1.0)
        else:
            src_person_matte = np.ones((h, w), dtype=np.float32)

        chin_y = int(identity_layer.get("metrics", {}).get("chin_y", h * 0.50))
        fh = float(identity_layer.get("metrics", {}).get("face_height", h * 0.35))
        fcx = float(identity_layer.get("metrics", {}).get("face_center_x", w * 0.50))
        fw = float(identity_layer.get("metrics", {}).get("face_width", w * 0.35))

        # Face core: face, ears, and earrings bounded strictly by authentic subject matte
        face_core = face_m.copy()
        if ears_m is not None and np.any(ears_m):
            ears_dil = cv2.dilate(ears_m.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
            # Strictly prevent ear dilation from spilling into source background
            ears_dil &= (src_person_matte > 0.20)
            face_core |= ears_dil
        if earring_m is not None and np.any(earring_m):
            face_core |= earring_m
        # Bound face_core by valid person matte to prevent source background inclusion
        face_core &= (src_person_matte > 0.20)

        # Braids / long hair draping over chest
        braids_m = (hair_m | acc_m) & (np.arange(h)[:, None] >= chin_y) & (src_person_matte > 0.15)
        head_core_m = face_core | (hair_m & ~braids_m) | (acc_m & ~braids_m)

        # â”€â”€ Step 1: Candidate Garment-Only RGBA Extraction (Section 3) â”€â”€
        logger.info("[COMPOSITOR] Extracting garment-only RGBA from candidate...")
        from pipelines.schp_service import parse as parse_schp
        from pipelines.birefnet_service import extract_matte

        cand_schp = parse_schp(raw_rgb)
        cand_labels = cand_schp["labels"]
        cand_matte = extract_matte(Image.fromarray(raw_rgb))  # (h, w) uint8 [0, 255]

        # Valid candidate garment classes in LIP-20: UpperClothes(5), Dress(6), Coat(7), Torso-skin(10)
        cand_garment_classes = (cand_labels == 5) | (cand_labels == 6) | (cand_labels == 7) | (cand_labels == 10)
        cand_is_person = cand_matte > 35
        cand_below_chin = np.arange(h)[:, None] >= (chin_y - int(0.08 * fh))

        # Initial garment zone: valid garment classes below chin within candidate person matte
        cand_garment_zone = (cand_garment_classes | garment_m) & cand_is_person & cand_below_chin

        # Strictly exclude candidate generated face, ears, and head core
        cand_head = (cand_labels == 13) | head_core_m
        cand_head_dil = cv2.dilate(cand_head.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
        cand_garment_zone &= ~cand_head_dil

        # Detect and inpaint candidate generated hair/braids on garment (Section 7)
        raw_hsv = cv2.cvtColor(raw_rgb, cv2.COLOR_RGB2HSV)
        raw_dark_hair = (raw_hsv[:, :, 2] < 55) & (raw_hsv[:, :, 1] < 80) & (np.arange(h)[:, None] >= chin_y + int(0.10 * fh))
        cand_hair_m = ((cand_labels == 2) | raw_dark_hair) & cand_is_person & (np.arange(h)[:, None] >= chin_y)

        # Clean generated hair that overlaps the garment fabric
        hair_on_garment = cand_hair_m & (cand_matte > 45) & (np.arange(h)[:, None] >= chin_y + int(0.12 * fh))
        if np.any(braids_m):
            # The deep interior of authentic source braids will be layered on top;
            # avoid destructively inpainting huge areas of fabric under solid braids
            deep_braid_interior = cv2.erode(braids_m.astype(np.uint8), np.ones((11, 11), np.uint8)).astype(bool)
            hair_on_garment &= ~deep_braid_interior

        cues = identity_layer.get("cues", {})
        if cues.get("has_tie") or cues.get("ref_type") == "tie":
            tie_corridor = (np.abs(np.arange(w)[None, :] - fcx) < fw * 0.22) & (np.arange(h)[:, None] >= chin_y)
            hair_on_garment &= ~tie_corridor

        cleaned_garment_rgb = raw_rgb.copy()
        inpainted_pixels_total = 0
        if np.any(hair_on_garment) and np.sum(hair_on_garment) > 15:
            cleaned_garment_rgb = cv2.inpaint(
                cleaned_garment_rgb, hair_on_garment.astype(np.uint8), inpaintRadius=5, flags=cv2.INPAINT_TELEA
            )
            inpainted_pixels_total += int(np.sum(hair_on_garment))
            repair_actions.append(f"inpainted_candidate_hair_from_garment ({int(np.sum(hair_on_garment))} px)")

        # Respect authentic uniform attributes from reference (V13.2 Section 4):
        # A red collar does not imply that a red placket is incorrect.
        # Only repair/inpaint red placket if the REFERENCE uniform has NO red placket
        # (e.g. REF001 has check placket) AND candidate generated an unwanted red placket!
        ref_has_red_placket = cues.get("has_red_placket", False)
        ref_has_red_collar = cues.get("has_red_collar", False) or cues.get("ref_type") == "red_collar"

        if ref_has_red_collar and not ref_has_red_placket:
            cr = cleaned_garment_rgb[:, :, 0].astype(int)
            cg = cleaned_garment_rgb[:, :, 1].astype(int)
            cb = cleaned_garment_rgb[:, :, 2].astype(int)
            is_red = (cr > 125) & (cg < 85) & (cb < 85) & ((cr - cg) > 40)
            # Collar sits above chin_y + 0.18*fh. Below that, any red in central corridor is an unwanted red placket
            torso_red = is_red & (np.arange(h)[:, None] >= (chin_y + int(0.18 * fh))) & (np.abs(np.arange(w)[None, :] - fcx) < int(w * 0.16))
            if np.sum(torso_red) > 200:
                red_inpaint_m = cv2.dilate(torso_red.astype(np.uint8), np.ones((7, 7), np.uint8))
                cleaned_garment_rgb = cv2.inpaint(cleaned_garment_rgb, red_inpaint_m, inpaintRadius=11, flags=cv2.INPAINT_TELEA)
                inpainted_pixels_total += int(np.sum(torso_red))
                repair_actions.append(f"repaired_solid_red_placket_to_checked_fabric ({int(np.sum(torso_red))} px)")

        # Ensure authentic black/dark tailored buttons ONLY if reference specifically contains visible black buttons!
        ref_has_buttons = cues.get("button_presence", True) if "button_presence" in cues else (cues.get("has_buttons", False) or cues.get("ref_type") == "red_collar")
        ref_btn_color = cues.get("button_color", "")
        if ref_has_buttons and ref_btn_color == "black":
            ifx = int(fcx)
            p_y1 = min(h, int(chin_y + 0.15 * fh))
            p_y2 = min(h, int(chin_y + 0.85 * fh))
            p_box = cleaned_garment_rgb[p_y1:p_y2, max(0, ifx - 30):min(w, ifx + 30)]
            dark_btn_px = int(np.sum((p_box[:, :, 0] < 55) & (p_box[:, :, 1] < 55) & (p_box[:, :, 2] < 55)))
            if dark_btn_px < 30:
                btn_spacing = max(60, int(0.24 * fh))
                first_btn_y = chin_y + int(0.28 * fh)
                btn_radius = max(5, int(0.016 * fh))
                for by_pos in range(first_btn_y, h - 30, btn_spacing):
                    if by_pos < h - 20:
                        cv2.circle(cleaned_garment_rgb, (ifx, by_pos), btn_radius + 1, (45, 48, 52), -1)
                        cv2.circle(cleaned_garment_rgb, (ifx, by_pos), btn_radius, (25, 27, 30), -1)
                        cv2.circle(cleaned_garment_rgb, (ifx, by_pos), max(1, btn_radius // 3), (70, 72, 75), -1)
                repair_actions.append("synthesized_authentic_tailored_black_buttons")

        # Telea inpainting restriction check (V13.2 Section 5: Restrict inpainting to localized defects)
        garment_area_est = max(1, int(np.sum(cand_garment_zone)))
        repair_fraction = float(inpainted_pixels_total) / garment_area_est
        if repair_fraction > 0.12:
            logger.warning("[COMPOSITOR] Inpainted area exceeds 12%% of garment area (%.2f%%). Flagging extensive inpaint.", repair_fraction * 100)
            repair_actions.append(f"extensive_garment_inpaint_flag ({repair_fraction*100:.1f}%)")

        # Save 12_generated_hair_exclusion_mask.png
        gen_hair_mask_img = (hair_on_garment.astype(np.uint8) * 255)
        Image.fromarray(gen_hair_mask_img).save(debug_dir / f"{job_id}_12_generated_hair_exclusion_mask.png")
        Image.fromarray(gen_hair_mask_img).save(debug_dir / "12_generated_hair_exclusion_mask.png")

        # Garment alpha: smooth matting on candidate silhouette
        garment_alpha = np.where(cand_garment_zone, cand_matte, 0).astype(np.uint8)
        # Morphological close to bridge minor texture gaps in weave
        garment_alpha = cv2.morphologyEx(garment_alpha, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        # Ensure garment alpha does not bleed into head core
        garment_alpha[cand_head_dil] = 0

        # Body gap closure: ensure candidate garment covers authentic student shoulders/torso below chin
        body_gap = (src_person_matte > 0.40) & garment_m & ~head_core_m & ~hair_m & (np.arange(h)[:, None] >= chin_y) & (garment_alpha == 0)
        if np.any(body_gap):
            garment_alpha[body_gap] = 255
            # Inpaint garment fabric texture onto missing shoulder areas
            cleaned_garment_rgb = cv2.inpaint(cleaned_garment_rgb, body_gap.astype(np.uint8), inpaintRadius=9, flags=cv2.INPAINT_TELEA)
            # Smooth inpaint boundary to eliminate sharp step edges
            seam_band = cv2.dilate(body_gap.astype(np.uint8), np.ones((7, 7), np.uint8)) ^ cv2.erode(body_gap.astype(np.uint8), np.ones((7, 7), np.uint8))
            if np.any(seam_band):
                blurred_seam = cv2.GaussianBlur(cleaned_garment_rgb, (9, 9), 2.0)
                cleaned_garment_rgb[seam_band > 0] = blurred_seam[seam_band > 0]
            repair_actions.append(f"extended_garment_to_authentic_shoulders ({int(np.sum(body_gap))} px)")

        # Fill internal holes inside candidate garment alpha
        cnts_g, hier_g = cv2.findContours(garment_alpha, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if hier_g is not None and len(cnts_g) > 0:
            for gi in range(len(cnts_g)):
                if hier_g[0, gi, 3] != -1:  # hole inside garment
                    area_g = cv2.contourArea(cnts_g[gi])
                    if area_g < 8000:
                        cv2.drawContours(garment_alpha, cnts_g, gi, 255, -1)

        # V13.1 Anti-Halo: Suppress white background fringe along candidate garment boundary
        outer_boundary = (garment_alpha > 5) & ~cv2.erode((garment_alpha > 5).astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
        white_fringe = outer_boundary & (cleaned_garment_rgb[:, :, 0] > 200) & (cleaned_garment_rgb[:, :, 1] > 200) & (cleaned_garment_rgb[:, :, 2] > 200)
        if np.any(white_fringe):
            garment_alpha[white_fringe] = 0
            dense_fringe = outer_boundary & (cleaned_garment_rgb[:, :, 0] > 215) & (cleaned_garment_rgb[:, :, 1] > 215) & (cleaned_garment_rgb[:, :, 2] > 215)
            if np.any(dense_fringe):
                cleaned_garment_rgb = cv2.inpaint(cleaned_garment_rgb, dense_fringe.astype(np.uint8), inpaintRadius=5, flags=cv2.INPAINT_TELEA)
            repair_actions.append("suppressed_candidate_white_edge_halo")

        # Save Section 15 debug outputs:
        # Candidate garment RGB, alpha, and registered RGBA
        garment_rgba = np.dstack([cleaned_garment_rgb, garment_alpha])
        Image.fromarray(cleaned_garment_rgb).save(debug_dir / f"{job_id}_04_candidate_garment_rgb.png")
        Image.fromarray(cleaned_garment_rgb).save(debug_dir / "04_candidate_garment_rgb.png")
        Image.fromarray(garment_alpha).save(debug_dir / f"{job_id}_04_candidate_garment_alpha.png")
        Image.fromarray(garment_alpha).save(debug_dir / "04_candidate_garment_alpha.png")
        Image.fromarray(garment_rgba).save(debug_dir / f"{job_id}_04_registered_garment_rgba.png")
        Image.fromarray(garment_rgba).save(debug_dir / "04_registered_garment_rgba.png")

        # â”€â”€ Step 2: 5-Layer Compositing in Straight RGBA (Section 4) â”€â”€
        logger.info("[COMPOSITOR] Assembling 5-layer straight RGBA subject...")

        # Initialize transparent RGBA canvas
        fg_rgb = cleaned_garment_rgb.copy()
        fg_alpha = garment_alpha.copy()

        # Layer 2: Protected Original Neck and Upper Chest
        # Feathers throat skin into open collar neckline
        if np.any(neck_m):
            neck_alpha = cv2.GaussianBlur(neck_m.astype(np.float32) * 255.0, (5, 5), 1.5).clip(0, 255).astype(np.uint8)
            # Neck sits inside open collar opening; where garment collar has fabric, garment takes precedence
            # But feather the transition seamlessly along collar edge
            neck_alpha = np.minimum(neck_alpha, 255)
            fg_rgb, fg_alpha = _blend_straight_rgba(fg_rgb, fg_alpha, src_rgb_to_use, neck_alpha)
            repair_actions.append("layered_protected_original_neck_and_throat")

        # Layer 3: Protected Original Face and Ears
        face_alpha = cv2.GaussianBlur(face_core.astype(np.float32) * 255.0, (3, 3), 1.0).clip(0, 255).astype(np.uint8)
        face_alpha[face_core] = 255  # 100% solid interior
        fg_rgb, fg_alpha = _blend_straight_rgba(fg_rgb, fg_alpha, src_rgb_to_use, face_alpha)
        repair_actions.append("layered_protected_original_face_and_ears")

        # Layer 4: Original Hair and Braids
        if np.any(hair_m):
            if biref_src is not None:
                hair_alpha = np.where(hair_m & (biref_src > 30), biref_src, 0).astype(np.uint8)
            else:
                hair_alpha = (hair_m.astype(np.float32) * 255.0).astype(np.uint8)

            # De-fringe: Suppress white background leakage along hair silhouette
            src_is_white = (src_rgb_to_use[:, :, 0] > 190) & (src_rgb_to_use[:, :, 1] > 190) & (src_rgb_to_use[:, :, 2] > 190)
            hair_white_fringe = hair_m & src_is_white
            if np.any(hair_white_fringe):
                hair_alpha[hair_white_fringe & (hair_alpha < 180)] = 0
                dense_fringe = hair_white_fringe & (hair_alpha >= 180)
                if np.any(dense_fringe):
                    src_rgb_to_use = cv2.inpaint(src_rgb_to_use, dense_fringe.astype(np.uint8), inpaintRadius=5, flags=cv2.INPAINT_TELEA)
                    repair_actions.append("defringed_hair_silhouette_white_boundary")

            # Save 06_hair_alpha.png (Section 15)
            Image.fromarray(hair_alpha).save(debug_dir / f"{job_id}_06_hair_alpha.png")
            Image.fromarray(hair_alpha).save(debug_dir / "06_hair_alpha.png")

            fg_rgb, fg_alpha = _blend_straight_rgba(fg_rgb, fg_alpha, src_rgb_to_use, hair_alpha)
            repair_actions.append("layered_original_hair_and_braids_with_alpha_matte")

        # Layer 5: Original Accessories and Ribbons (placed ON TOP of uniform fabric)
        if np.any(acc_m):
            acc_alpha = cv2.GaussianBlur(acc_m.astype(np.float32) * 255.0, (3, 3), 1.0).clip(0, 255).astype(np.uint8)
            acc_alpha[acc_m] = 255
            fg_rgb, fg_alpha = _blend_straight_rgba(fg_rgb, fg_alpha, src_rgb_to_use, acc_alpha)
            repair_actions.append("layered_authentic_hair_accessories_and_ribbons_on_top")

        # Solid core integrity: inside solid interior of student, alpha must be 255
        solid_interior = face_core | (cand_garment_zone & (cand_matte > 200))
        fg_alpha[solid_interior] = 255

        # Check for any synthetic holes trapped inside the assembled torso below chin
        cnts_fa, hier_fa = cv2.findContours((fg_alpha > 30).astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if hier_fa is not None and len(cnts_fa) > 0:
            for fai in range(len(cnts_fa)):
                if hier_fa[0, fai, 3] != -1:  # child contour (internal hole)
                    area_fa = cv2.contourArea(cnts_fa[fai])
                    if area_fa > 50:
                        bx, by, bw, bh = cv2.boundingRect(cnts_fa[fai])
                        if (by + bh * 0.5) > int(chin_y - 0.35 * fh) and area_fa < 25000:
                            hole_fa_m = np.zeros((h, w), dtype=np.uint8)
                            cv2.drawContours(hole_fa_m, cnts_fa, fai, 1, -1)
                            is_nat_bg = False
                            if src_rgb is not None:
                                s_corner = np.mean(src_rgb[:10, :10], axis=(0, 1))
                                s_dist = np.max(np.abs(src_rgb.astype(float) - s_corner), axis=2)
                                if np.mean(s_dist[hole_fa_m > 0] < 45) > 0.25:
                                    is_nat_bg = True
                            if not is_nat_bg:
                                fg_alpha[hole_fa_m > 0] = 255
                                fg_rgb = cv2.inpaint(fg_rgb, hole_fa_m, inpaintRadius=11, flags=cv2.INPAINT_TELEA)
                                repair_actions.append(f"filled_assembled_torso_alpha_hole ({int(area_fa)} px)")

        # â”€â”€ Step 3: Save Assembled Foreground RGBA (Section 15) â”€â”€
        assembled_rgba = np.dstack([fg_rgb, fg_alpha])
        composite_rgba_pil = Image.fromarray(assembled_rgba, "RGBA")

        Image.fromarray(assembled_rgba).save(debug_dir / f"{job_id}_17_assembled_foreground_rgba.png")
        Image.fromarray(assembled_rgba).save(debug_dir / "17_assembled_foreground_rgba.png")
        Image.fromarray(fg_rgb).save(debug_dir / f"{job_id}_17_assembled_foreground_rgb.png")
        Image.fromarray(fg_rgb).save(debug_dir / "17_assembled_foreground_rgb.png")
        Image.fromarray(fg_alpha).save(debug_dir / f"{job_id}_17_assembled_foreground_alpha.png")
        Image.fromarray(fg_alpha).save(debug_dir / "17_assembled_foreground_alpha.png")

        # Update identity_layer so downstream validators and crop transformer access clean RGBA
        identity_layer["assembled_fg_rgba"] = assembled_rgba
        identity_layer["full_person_alpha"] = fg_alpha
        identity_layer["subject_matte"] = fg_alpha.astype(np.float32) / 255.0

        # Create flat preview RGB composite for pre-crop validation
        target_bg_color = getattr(config, "background_color", (255, 255, 255))
        if not isinstance(target_bg_color, tuple) or len(target_bg_color) != 3:
            target_bg_color = UniformSwapConfig.parse_bg_color(target_bg_color)

        sm_3ch = (fg_alpha.astype(np.float32) / 255.0)[:, :, None]
        bg_arr = np.zeros_like(fg_rgb, dtype=np.float32)
        bg_arr[:, :] = target_bg_color
        precrop_rgb = np.clip(fg_rgb.astype(np.float32) * sm_3ch + bg_arr * (1.0 - sm_3ch), 0, 255).astype(np.uint8)
        precrop_rgb[fg_alpha < 5] = target_bg_color
        final_composite_img = Image.fromarray(precrop_rgb, "RGB")

        # Save 17_protected_source_composite.png & 09_white_background_composite.png
        final_composite_img.save(debug_dir / f"{job_id}_17_protected_source_composite.png")
        final_composite_img.save(debug_dir / "17_protected_source_composite.png")
        final_composite_img.save(debug_dir / f"{job_id}_09_white_background_composite.png")
        final_composite_img.save(debug_dir / "09_white_background_composite.png")

        localized_repair_mask = (garment_alpha > 0).astype(np.uint8) * 255
        repair_mask_path = debug_dir / f"{job_id}_17_localized_repair_mask.png"
        Image.fromarray(localized_repair_mask).save(repair_mask_path)
        Image.fromarray(localized_repair_mask).save(debug_dir / "17_localized_repair_mask.png")

        return {
            "composite_img": final_composite_img,
            "composite_rgba": composite_rgba_pil,
            "assembled_fg_rgb": fg_rgb,
            "assembled_fg_alpha": fg_alpha,
            "localized_repair_mask": localized_repair_mask,
            "repair_mask_path": repair_mask_path,
            "actions": repair_actions,
        }


# Global singleton instance
uniform_compositor = UniformCompositor()
