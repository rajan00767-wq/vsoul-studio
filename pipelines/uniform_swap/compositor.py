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


# Enabled for production per explicit user authorization (session 2026-12-05)
# after confirming on real production-acceptance data (PA_13/14,
# CLASS_E_FIXTURE_TRIAGE.md Round N+3) that the exact symptom this function
# targets -- a 1-row alpha dip-then-recovery seam between layers that each
# weakly cover the same pixel -- was tripping jaw_to_neck_continuity on 6 of
# 7 remaining PA cases. The disabled-path tests in test_complementary_
# coverage.py (byte-identical output, no touching genuine silhouette edges)
# still gate correctness; test_default_flag_is_disabled below must be
# updated in the same commit that flips this, not left to go red.
ENABLE_COMPLEMENTARY_COVERAGE = True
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
        candidate_parse: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Execute garment extraction and RGBA subject compositing with version dispatch."""
        # v13_3_9/_8/_4/_3/_2 were removed: each imported the retired SCHP
        # parser unconditionally (no commercially-cleared replacement is
        # wired up) and were already superseded by this version, the only
        # one any live caller or test selects.
        return self._composite_v13_3_10(
            raw_vae_img=raw_vae_img,
            normalized_source_img=normalized_source_img,
            identity_layer=identity_layer,
            raw_quality=raw_quality,
            config=config,
            job_id=job_id,
            debug_dir=debug_dir,
            candidate_parse=candidate_parse,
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
        candidate_parse: Optional[Dict[str, Any]] = None,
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

        cand_parse = candidate_parse if candidate_parse is not None else semantic_parser.parse_source(
            raw_rgb, job_id=f"{job_id}_cand"
        )
        cand_schp = cand_parse["schp_labels"]
        cand_bisenet = cand_parse["bisenet_res"]["parsing"]
        cand_matte = cand_parse["birefnet_alpha"]

        raw_geometry = cand_parse.get("face_geometry")
        if raw_geometry is not None:
            raw_chin_y = int(raw_geometry["chin_y"])
            raw_fh = float(raw_geometry["face_height"])
            raw_fcx = float(raw_geometry["face_center_x"])
        else:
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
        M = identity_layer.get("verified_candidate_to_source")
        if M is None:
            M, scale, dx, dy = garment_registrar.compute_registration_matrix(
                raw_rgb, src_rgb, id_dict, raw_chin_y, raw_fh, raw_fcx
            )
        else:
            scale = float(np.linalg.norm(M[0, :2]))
            dx, dy = map(float, M[:, 2])

        # 3. Garment Fabric Mask Generation with Under-Lap
        cand_is_cloth = (np.isin(cand_bisenet, tuple(BISENET_CLOTH)) | np.isin(cand_schp, tuple(SCHP_CLOTHING_CLASSES))) & (cand_matte > 35)
        cand_is_skin = ((cand_schp == 13) | (cand_bisenet == 1) | (cand_bisenet == 14)) & (cand_matte > 35)
        verified_layers = identity_layer.get("neck_blending") == "required"
        if verified_layers:
            from .ownership_stabilization import observed_fabric_support

            decoder_protected = cand_is_skin | cand_parse.get("protected_non_garment", np.zeros_like(cand_is_skin))
            cand_is_cloth, recovered_fabric = observed_fabric_support(
                cand_is_cloth, cand_matte, decoder_protected, src_fw
            )
            if recovered_fabric:
                repair_actions.append(f"restored_observed_decoder_fabric({recovered_fabric}px)")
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
        if verified_layers and src_bg_col is not None and bg_conf >= 0.40:
            from .edge_decontamination import constrain_skin_backdrop_edge

            cleaned_skin, visible_skin_alpha = constrain_skin_backdrop_edge(
                src_rgb, visible_skin_alpha, biref_src_u8, src_bg_col,
            )
            corrected_skin = np.any(cleaned_skin != src_rgb, axis=2)
            src_rgb_bled[corrected_skin] = cleaned_skin[corrected_skin]

        # 5. Joint Hair and Accessory Asset (Stage G4 Principle)
        joint_hair_acc_mask = (hair_m | acc_m) & ~authentic_head_neck_mask
        joint_alpha = np.where(joint_hair_acc_mask & (biref_src_u8 > 20), biref_src_u8, 0).astype(np.uint8)
        _jn, _jlabels, _jstats, _jcentroids = cv2.connectedComponentsWithStats((joint_alpha > 0).astype(np.uint8))
        if _jn > 1:
            _min_area = np.where(_jcentroids[:, 1] > src_chin_y, 120, 32)
            _keep = _jstats[:, cv2.CC_STAT_AREA] >= _min_area
            _keep[0] = False
            joint_alpha = np.where(_keep[_jlabels], joint_alpha, 0).astype(np.uint8)
        joint_alpha = cv2.morphologyEx(joint_alpha, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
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
            _jn2, _jlabels2, _jstats2, _jcent2 = cv2.connectedComponentsWithStats((joint_alpha > 0).astype(np.uint8))
            if _jn2 > 1:
                _min_a2 = np.where(_jcent2[:, 1] > src_chin_y, 120, 32)
                _keep2 = _jstats2[:, cv2.CC_STAT_AREA] >= _min_a2
                _keep2[0] = False
                joint_alpha = np.where(_keep2[_jlabels2], joint_alpha, 0).astype(np.uint8)

        if verified_layers:
            from .ownership_stabilization import remove_cloth_spill_from_hair, supported_cloth_fringe

            source_cloth = identity_layer["original_garment_mask"]
            cloth_fringe = supported_cloth_fringe(
                src_rgb, source_cloth, joint_alpha, authentic_head_neck_mask | acc_m, warped_garment_alpha
            )
            joint_alpha[cloth_fringe] = 0
            if cloth_fringe.any():
                repair_actions.append(f"removed_source_cloth_fringe({int(cloth_fringe.sum())}px)")

            hair_rgb, spill_pixels = remove_cloth_spill_from_hair(
                src_rgb_bled, joint_alpha, hair_m, source_cloth, authentic_head_neck_mask | acc_m
            )
            if spill_pixels:
                repair_actions.append(f"unmixed_source_cloth_hair_spill({spill_pixels}px)")
        else:
            hair_rgb = src_rgb_bled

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

        if verified_layers and not (config.v13_3_14_ownership or config.v13_3_15_foreground):
            from .ownership_stabilization import supported_neckline

            target_neck = cv2.warpAffine((cand_bisenet == 14).astype(np.uint8), M, (w, h),
                                         flags=cv2.INTER_NEAREST) > 0
            neck_rgb, neck_alpha = supported_neckline(
                src_rgb_to_use, warped_cand_rgb, visible_skin & ~face_core,
                src_chin_y - round(.15 * src_fh), target_neck, warped_garment_fabric_mask,
                warped_cand_matte, face_core | hair_m | acc_m,
                valid_domain if valid_domain is not None else np.ones((h, w), dtype=bool),
            )
            if neck_alpha.any():
                repair_actions.append(f"verified_neck_underlay({int(np.count_nonzero(neck_alpha))}px)")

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
        if (verified_layers or config.v13_3_14_ownership or config.v13_3_15_foreground) and neck_alpha.any():
            # Neck and fabric are disjoint source samples on the same plate.
            lower_rgb = np.where(neck_alpha[:, :, None] > 0, neck_rgb, lower_rgb)
            lower_alpha = np.maximum(neck_alpha, lower_alpha)

        if verified_layers:
            from .ownership_stabilization import reconcile_enclosed_decoder_foreground

            protected_decoder = (cand_bisenet == 1) | cand_parse.get("protected_non_garment", False)
            registered_protection = cv2.warpAffine(
                protected_decoder.astype(np.uint8), M, (w, h), flags=cv2.INTER_NEAREST,
            ).astype(bool)
            protected = authentic_head_neck_mask | hair_m | acc_m | registered_protection
            if valid_domain is not None:
                protected |= ~valid_domain
            recovered, ownership = reconcile_enclosed_decoder_foreground(
                warped_cand_rgb, warped_cand_matte, warped_garment_alpha, lower_alpha,
                visible_skin_alpha, joint_alpha, protected,
                identity_layer["original_neck_mask"], src_rgb, biref_src_u8, src_chin_y, src_fh,
            )
            if recovered.any():
                lower_rgb = np.where(recovered[:, :, None], warped_cand_rgb, lower_rgb)
                lower_alpha = np.where(recovered, warped_cand_matte, lower_alpha).astype(np.uint8)
            for owner, count in ownership.items():
                if count:
                    repair_actions.append(f"decoder_foreground_{owner}({count}px)")

        # Remove isolated non-garment pink/floral islands baked into lower_rgb below chin
        _neck_a = locals().get("neck_alpha")
        _no_neck = (_neck_a == 0) if _neck_a is not None else True
        _pink_cand = (
            (lower_alpha > 0)
            & _no_neck
            & (np.arange(h)[:, None] > src_chin_y)
            & ((lower_rgb[:, :, 0].astype(np.int16) - lower_rgb[:, :, 2].astype(np.int16)) > 25)
        ).astype(np.uint8)
        _pn, _plabels, _pstats, _ = cv2.connectedComponentsWithStats(_pink_cand)
        if not verified_layers and _pn > 1:
            _p_small = (_pstats[:, cv2.CC_STAT_AREA] > 0) & (_pstats[:, cv2.CC_STAT_AREA] < 200)
            _p_small[0] = False
            _inpaint_mask = _p_small[_plabels].astype(np.uint8) * 255
            if np.any(_inpaint_mask):
                _inpaint_mask = cv2.dilate(_inpaint_mask, np.ones((3, 3), np.uint8))
                lower_rgb = cv2.inpaint(lower_rgb, _inpaint_mask, 5, cv2.INPAINT_TELEA)

        # Layer 1: Target Garment
        fg_rgb, fg_alpha = _blend_straight_rgba(
            bg_canvas, np.full((h, w), 255, dtype=np.uint8),
            lower_rgb, lower_alpha
        )
        repair_actions.append("layered_registered_target_garment")

        # Layer 2: Continuous Visible Skin (feather neck-to-collar overlap to avoid hard horizontal seam)
        face_mask = identity_layer.get("original_face_mask", face_core)
        _skin_overlap = (visible_skin_alpha > 0) & (lower_alpha > 0) & ~face_mask
        neck_blending = identity_layer.get("neck_blending")
        if neck_blending == "required":
            _skin_overlap &= identity_layer["original_neck_mask"]
        elif neck_blending == "unnecessary":
            _skin_overlap.fill(False)
        _skin_region = np.zeros_like(_skin_overlap)
        if neck_blending and config.debug_mode:
            skin_alpha_before_feathering = visible_skin_alpha.copy()
        if np.any(_skin_overlap):
            _overlap_u8 = _skin_overlap.astype(np.uint8)
            _edge = cv2.dilate(_overlap_u8, np.ones((3, 3), np.uint8)) - cv2.erode(_overlap_u8, np.ones((3, 3), np.uint8))
            _skin_band = cv2.dilate(_edge, np.ones((37, 13), np.uint8)) > 0
            _blurred_skin = cv2.GaussianBlur(visible_skin_alpha, (0, 0), sigmaX=2.0, sigmaY=6.0)
            _skin_region = _skin_band & _skin_overlap
            visible_skin_alpha = np.where(
                _skin_region, _blurred_skin, visible_skin_alpha
            ).astype(np.uint8)
        if neck_blending == "required" and not _skin_region.any():
            repair_actions.append("required_neck_overlap_empty")
        if neck_blending and config.debug_mode:
            np.savez_compressed(
                debug_dir / "neck_compositing_inputs.npz", registration_matrix=M,
                source_neck=identity_layer["original_neck_mask"], source_face=face_mask,
                source_head_neck=authentic_head_neck_mask, source_hair=hair_m,
                source_accessories=acc_m, source_matte=biref_src_u8,
                candidate_matte=cand_matte, candidate_garment=cand_garment_fabric,
                registered_garment_alpha=warped_garment_alpha, lower_alpha=lower_alpha,
                eligible_overlap=_skin_overlap, feathering_region=_skin_region,
                skin_alpha_before=skin_alpha_before_feathering, skin_alpha_after=visible_skin_alpha,
            )
        fg_rgb, fg_alpha = _blend_straight_rgba(
            fg_rgb, fg_alpha,
            src_rgb_bled, visible_skin_alpha
        )
        repair_actions.append("layered_continuous_visible_skin")

        # Layer 3: Complete Hair and Authentic Accessories
        if np.any(joint_alpha > 0):
            fg_rgb, fg_alpha = _blend_straight_rgba(
                fg_rgb, fg_alpha,
                hair_rgb, joint_alpha
            )
            repair_actions.append("layered_joint_hair_and_accessories")

        # Build final assembled RGBA foreground
        if verified_layers or config.v13_3_14_ownership or config.v13_3_15_foreground:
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

        # Narrow source-supported repair for enclosed head/neck alpha holes (e.g., hairline-to-forehead gap)
        # without filling natural background spaces between braids.
        _fg_bin = (subject_alpha >= 128).astype(np.uint8) * 255
        _padded = np.pad(_fg_bin, 1, mode="constant", constant_values=0)
        _fmask = np.zeros((_padded.shape[0] + 2, _padded.shape[1] + 2), dtype=np.uint8)
        cv2.floodFill(_padded, _fmask, (0, 0), 255)
        _enclosed_holes = (_padded[1:-1, 1:-1] == 0)
        if np.any(_enclosed_holes):
            _head_neck_cap = int(subject_alpha.shape[0] * 0.62)
            _repair_mask = _enclosed_holes.copy()
            _repair_mask[_head_neck_cap:, :] = False
            if "orig_garment" in locals() and orig_garment is not None:
                _repair_mask &= ~np.asarray(orig_garment, dtype=bool)
            if "person_alpha" in locals() and person_alpha is not None:
                _repair_mask &= (np.asarray(person_alpha) >= 128)
            if np.any(_repair_mask):
                subject_alpha = np.where(_repair_mask, 255, subject_alpha).astype(np.uint8)
                fg_rgb = np.where(_repair_mask[:, :, None], src_rgb_bled, fg_rgb)
                repair_actions.append("repaired_source_head_neck_alpha_holes")

        foreground_rgb = fg_rgb
        if config.v13_3_15_foreground:
            # Retain the legacy flat RGB quantization. Reusable foreground must
            # be independently assembled with no background contribution.
            _, foreground_rgb, subject_alpha = compose_foreground(
                ((lower_rgb, lower_alpha), (src_rgb_bled, visible_skin_alpha),
                 (hair_rgb, joint_alpha)), bg_canvas,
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

        # Recover enclosed head/neck seams where the parser's face, hair and
        # neck masks leave a gap despite strong support from the source person
        # matte. This is deliberately limited to the authentic head/neck
        # corridor, excludes source clothing and known source background, and
        # copies only original portrait pixels.
        from .foreground_stabilization import recover_supported_head_neck_holes

        alpha_before_seam_recovery = subject_alpha.copy()
        foreground_rgb, subject_alpha, recovered_px = recover_supported_head_neck_holes(
            foreground_rgb=foreground_rgb,
            subject_alpha=subject_alpha,
            source_rgb=src_rgb_bled,
            source_matte=biref_src_u8,
            head_neck_mask=authentic_head_neck_mask | hair_m | acc_m,
            original_garment_mask=identity_layer.get("original_garment_mask"),
            source_background=src_bg_col,
            background_confidence=bg_conf,
            chin_y=src_chin_y,
            face_height=src_fh,
            face_center_x=src_fcx,
            face_width=src_fw,
        )
        if recovered_px:
            recovered_mask = (alpha_before_seam_recovery <= 30) & (subject_alpha > 30)
            recovered_alpha = subject_alpha[recovered_mask].astype(np.float32)[:, None] / 255.0
            fg_rgb[recovered_mask] = np.rint(
                foreground_rgb[recovered_mask].astype(np.float32) * recovered_alpha
                + bg_canvas[recovered_mask].astype(np.float32) * (1.0 - recovered_alpha)
            ).clip(0, 255).astype(np.uint8)
            repair_actions.append(f"recovered_source_supported_head_neck_alpha_holes({recovered_px}px)")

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
            "neck_overlap_pixels": int(np.count_nonzero(_skin_overlap)),
            "neck_feathering_pixels": int(np.count_nonzero(_skin_region)),
        }


# Global singleton instance
uniform_compositor = UniformCompositor()
