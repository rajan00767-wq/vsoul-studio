"""Fail-closed handoff from Studio's native decoder frame to UniformCompositor."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image


class StudioNeckPreflightReview(RuntimeError):
    """The pilot must enter review before submitting any decoder work."""


class AwaitingStudioSemanticReview(RuntimeError):
    """The private decoder has been saved and needs operator-reviewed masks."""


@dataclass(frozen=True)
class VerifiedNeckInputs:
    """Semantic inputs from a trusted verifier, in the two native RGB frames.

    The verifier must establish the blending requirement from the collar and
    source anatomy independently of any subsequently computed alpha overlap.
    This object is internal and is never constructed from HTTP form fields.
    """

    blending_required: bool
    provenance: str
    source_rgb_sha256: str
    candidate_rgb_sha256: str
    alignment: np.ndarray | None = None
    identity: dict | None = None
    candidate_parse: dict | None = None


def composite_studio_neck(source, decoded, background, evidence=None, *, directory: Path | None = None):
    """Return straight RGBA on success, or an explicit review finding."""
    def review(reason):
        return None, {"status": "REVIEW_REQUIRED", "reason": reason}

    if evidence is None or not evidence.provenance or type(evidence.blending_required) is not bool:
        return review("neck_blending_requirement_unknown")
    if (sha256(source.tobytes()).hexdigest() != evidence.source_rgb_sha256
            or sha256(decoded.tobytes()).hexdigest() != evidence.candidate_rgb_sha256):
        return review("neck_evidence_does_not_match_frames")
    if not evidence.blending_required:
        return None, {"status": "NOT_REQUIRED", "provenance": evidence.provenance}

    if source.mode != "RGB" or decoded.mode != "RGB" or source.size != decoded.size:
        return review("neck_coordinate_frames_incompatible")
    shape = (source.height, source.width)
    identity = evidence.identity or {}
    candidate = evidence.candidate_parse or {}
    alignment = evidence.alignment

    def plane(value, dtype):
        return isinstance(value, np.ndarray) and value.shape == shape and value.dtype == dtype

    def valid_geometry(geometry, *, source_frame=False):
        limits = {"chin_y": source.height, "face_height": source.height, "face_center_x": source.width}
        if source_frame:
            limits["face_width"] = source.width
        return isinstance(geometry, dict) and all(
            isinstance(geometry.get(key), (int, float)) and 0 < geometry[key] < limit
            for key, limit in limits.items()
        )

    protection = ("authentic_head_neck_mask", "original_face_mask", "original_neck_mask",
                  "original_hair_mask", "original_accessory_mask", "original_garment_mask")
    if (not isinstance(alignment, np.ndarray) or alignment.shape != (2, 3)
            or not np.issubdtype(alignment.dtype, np.floating) or not np.isfinite(alignment).all()
            or np.linalg.det(alignment[:, :2]) <= 0
            or not all(plane(identity.get(name), np.bool_) for name in protection)
            or not plane(identity.get("birefnet_alpha"), np.uint8)
            or not plane(candidate.get("birefnet_alpha"), np.uint8)
            or not plane(candidate.get("schp_labels"), np.uint8)
            or not plane((candidate.get("bisenet_res") or {}).get("parsing"), np.uint8)
            or not valid_geometry(identity.get("metrics"), source_frame=True)
            or not valid_geometry(candidate.get("face_geometry"))):
        return review("neck_semantic_masks_or_alignment_unavailable")
    face, neck, head_neck = (identity[key] for key in
                            ("original_face_mask", "original_neck_mask", "authentic_head_neck_mask"))
    if (not face.any() or not neck.any() or (neck & face).any()
            or ((neck | face) & ~head_neck).any()
            or (neck & identity["original_garment_mask"]).any()
            or not np.any(neck & (identity["birefnet_alpha"] > 35))
            or not np.any(neck & cv2.dilate(face.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool))):
        return review("neck_semantic_masks_inconsistent")

    from pipelines.uniform_swap.compositor import uniform_compositor
    from pipelines.uniform_swap.config import UniformSwapConfig

    inputs = dict(identity, neck_blending="required", verified_candidate_to_source=alignment)
    config = UniformSwapConfig(output_resolution=decoded.size, generation_resolution=decoded.size,
                               background_color=background, debug_mode=directory is not None)
    if directory is not None:
        directory.mkdir(parents=True, exist_ok=True)
        source.save(directory / "source_canvas_rgb.png")
        (directory / "compositor_config.json").write_text(json.dumps({
            "provenance": evidence.provenance, "source_rgb_sha256": evidence.source_rgb_sha256,
            "decoder_rgb_sha256": evidence.candidate_rgb_sha256, "config": config.to_dict(),
            "source_geometry": identity["metrics"], "decoder_geometry": candidate["face_geometry"],
            "kernel_height_width": [37, 13], "sigma_x": 2.0, "sigma_y": 6.0,
        }, indent=2, default=str), encoding="utf-8")
        np.savez_compressed(directory / "semantic_inputs.npz", candidate_to_source=alignment,
                            candidate_labels=candidate["schp_labels"],
                            candidate_face_labels=candidate["bisenet_res"]["parsing"],
                            candidate_alpha=candidate["birefnet_alpha"],
                            source_alpha=identity["birefnet_alpha"],
                            **{key: identity[key] for key in protection})

    def render(debug_dir):
        return uniform_compositor.composite(decoded, source, inputs, {}, config,
                                            debug_dir=debug_dir, candidate_parse=candidate)

    if directory is None:
        with TemporaryDirectory() as temporary:
            result = render(Path(temporary))
    else:
        result = render(directory)
        result["composite_rgba"].save(directory / "composite_rgba.png")
    pixels = result.get("neck_feathering_pixels", 0)
    if not pixels:
        return review("required_neck_overlap_empty")
    if not isinstance(result["composite_rgba"], Image.Image) or result["composite_rgba"].mode != "RGBA":
        return review("neck_composite_rgba_unavailable")
    return result["composite_rgba"], {"status": "APPLIED", "feathering_pixels": pixels,
                                     "overlap_pixels": result["neck_overlap_pixels"],
                                     "provenance": evidence.provenance}
