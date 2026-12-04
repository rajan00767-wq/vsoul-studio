"""Background separation and alpha-aware delivery for decoded Qwen portraits."""

import io
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from pipelines.v13_3_44_finishing import canonical_composite_and_export


def separate_qwen_background(image: Image.Image):
    """Recover the frozen halo diagnostic matte and sample the decoded backdrop."""
    from pipelines.birefnet_service import admitted_background_removal

    source = image.convert("RGB")
    with io.BytesIO() as buffer:
        source.save(buffer, format="PNG")
        cutout_bytes = admitted_background_removal.remove_background(buffer.getvalue(), use_schp=False)
    cutout = Image.open(io.BytesIO(cutout_bytes)).convert("RGBA")
    alpha = np.array(cutout.getchannel("A"))
    h, w = alpha.shape
    # Fill enclosed interior holes ONLY inside the detected face interior (preserving hair/braid/ribbon gaps).
    fg_bin = (alpha >= 128).astype(np.uint8) * 255
    padded = np.pad(fg_bin, 1, mode="constant", constant_values=0)
    flood_mask = np.zeros((h + 4, w + 4), dtype=np.uint8)
    cv2.floodFill(padded, flood_mask, (0, 0), 255)
    holes = (padded[1:-1, 1:-1] == 0)
    if np.any(holes):
        face_mask = np.zeros((h, w), dtype=bool)
        try:
            from pipelines import phase2_planner as _p2
            _yn = _p2._detect_yunet_pose(np.asarray(source))
            if isinstance(_yn.get("interocular_px"), (int, float)) and _yn["interocular_px"] > 5:
                # Conservative central face ellipse (covers nose, eyes, forehead, cheeks, lips; excludes hair/braid gaps)
                cx, cy = w // 2, int(h * 0.34)
                rx, ry = int(_yn["interocular_px"] * 1.05), int(_yn["interocular_px"] * 1.05)
                yy, xx = np.ogrid[:h, :w]
                face_mask = ((xx - cx) ** 2 / max(1, rx ** 2) + (yy - cy) ** 2 / max(1, ry ** 2)) <= 1.0
        except Exception:
            pass
        if not np.any(face_mask):
            yy, xx = np.ogrid[:h, :w]
            face_mask = ((xx - w * 0.5) ** 2 / max(1.0, (w * 0.16) ** 2) + (yy - h * 0.36) ** 2 / max(1.0, (h * 0.18) ** 2)) <= 1.0
        alpha[holes & face_mask] = 255
    lower_start = int(h * 0.82)
    for r in range(lower_start, h):
        fg_cols = np.where(alpha[r] > 48)[0]
        if fg_cols.size > int(w * 0.3):
            alpha[r, fg_cols.min():fg_cols.max() + 1] = 255
    source_rgb = np.asarray(source, dtype=np.float32)
    edge = max(4, min(20, h // 20, w // 20))
    old_background = np.median(np.concatenate((
        source_rgb[:edge, :edge].reshape(-1, 3),
        source_rgb[:edge, -edge:].reshape(-1, 3),
    )), axis=0)
    foreground_alpha = alpha.astype(np.float32) / 255.0
    old_distance = np.linalg.norm(
        source_rgb - old_background[None, None, :], axis=2,
    )
    # Matting occasionally assigns alpha near 1.0 to pale pixels that are
    # still mostly the old backdrop, leaving a white contour on saturated
    # delivery colours. Reduce only non-opaque pixels whose RGB remains
    # close to that sampled backdrop. Dark hair and coloured fabric are far
    # outside this range; fully opaque white uniform pixels are untouched.
    backdrop_separation = np.clip((old_distance - 8.0) / 72.0, 0.0, 1.0)
    # BiRefNet can label a one-pixel pale fringe as fully opaque. Detect
    # only the outside contour of its subject mask and decontaminate those
    # pixels too; the eroded core (including white checks in the uniform)
    # remains byte-for-byte unchanged.
    subject_mask = (alpha > 4).astype(np.uint8)
    subject_core = cv2.erode(
        subject_mask,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
        iterations=1,
    ).astype(bool)
    soft_or_outer_edge = (alpha < 254) | ~subject_core
    foreground_alpha = np.where(
        soft_or_outer_edge,
        foreground_alpha * backdrop_separation,
        foreground_alpha,
    )
    # Fully remove only the outer two-pixel contour when it is still close
    # to the sampled pale backdrop. This clears opaque white/gray halos but
    # retains dark hair strands, skin, and coloured garment boundaries.
    #
    # ~subject_core is a poor name for that contour: erosion also swallows any
    # structure thinner than its element, so a narrow accessory lands in this
    # branch alongside the fringe. Q02 lost its viewer-right organza hair bow
    # that way -- 67px and wispy, 11% survived erosion, against 89% for the
    # 174px left bow of identical colour and alpha. Morphology cannot separate
    # the two cases: opening a thin strip returns most of it. Colour can.
    # Measured over every saved qualification decode, the fringe class (within
    # 25 of the sampled backdrop) peaks at p99 = 23, while ribbon pixels start
    # at p5 = 70 -- a threefold gap that 120 sat far above, taking the bow with
    # it. 48 is twice the measured fringe ceiling and well under that floor.
    foreground_alpha[(~subject_core) & (old_distance < 48.0)] = 0.0
    return source_rgb, old_background, foreground_alpha, alpha <= 4


def normalize_qwen_background(plate, background: tuple[int, int, int]) -> Image.Image:
    """Render the native-resolution diagnostic using its original RGB arithmetic."""
    source, old_background, alpha, empty = plate
    target = np.asarray(background, dtype=np.float32)
    composed = source + (1.0 - alpha[..., None]) * (target - old_background)
    composed[empty] = target
    return Image.fromarray(np.rint(composed).clip(0, 255).astype(np.uint8), "RGB")


def export_qwen_foreground(
    foreground: Image.Image,
    destination: Path,
    size: tuple[int, int],
    background: tuple[int, int, int] | None,
    dpi: tuple[int, int] = (300, 300),
    crop_box: list[int] | None = None,
) -> Path:
    """Resize and composite the straight-alpha portrait exactly once."""
    rgba = np.asarray(foreground.convert("RGBA"))
    height, width = rgba.shape[:2]
    target_w, target_h = size
    if target_w <= 0 or target_h <= 0:
        raise ValueError("Output dimensions must be positive.")
    # Keep the crop inside the decoded image. Padding over an already clipped
    # shoulder would expose a straight seam against the selected backdrop.
    crop_height = min(height, max(1, int(width * target_h / target_w)))
    name = "selected" if background is not None else "transparent"
    return Path(canonical_composite_and_export(
        rgba[..., :3], rgba[..., 3], crop_box or [0, 0, width, crop_height],
        {name: background} if background is not None else {},
        destination.parent, destination.stem, target_size=size, dpi=dpi,
        variants=(name,),
    )["exported"][name])


def qwen_foreground(plate) -> Image.Image:
    """Recover straight foreground RGB for transparent and opaque delivery."""
    source, old_background, alpha, empty = plate
    alpha = np.where(empty, 0, alpha)[..., None]
    premul = source - (1.0 - alpha) * old_background
    rgb = np.where(alpha > 0, premul / np.maximum(alpha, 1e-6), 0)
    return Image.fromarray(np.concatenate((rgb, alpha * 255), axis=2)
                           .round().clip(0, 255).astype(np.uint8), "RGBA")


def finish_qwen_portrait(
    decoded: Image.Image,
    raw_path: Path,
    size: tuple[int, int],
    background: tuple[int, int, int],
    *,
    transparent: bool = False,
    school_id: bool = False,
    save_foreground: bool = False,
) -> Path:
    """Write the native normalized diagnostic and the alpha-aware deliverable."""
    plate = separate_qwen_background(decoded)
    normalized_path = raw_path.with_name(f"{raw_path.stem.removesuffix('_qwen_raw')}_background_normalized_raw.png")
    normalize_qwen_background(plate, background).save(normalized_path)
    foreground = qwen_foreground(plate)
    if save_foreground:
        foreground.save(raw_path.with_name("normalized_foreground.png"))
    crop_box = None
    if school_id:
        import json

        from pipelines.school_id_framing import plan_school_id_crop

        framing = plan_school_id_crop(foreground, size)
        normalized_path.with_name(
            normalized_path.name.replace("_background_normalized_raw.png", "_school_id_framing.json")
        ).write_text(json.dumps(framing, indent=2), encoding="utf-8")
        crop_box = framing["crop_box"]
        if crop_box is None:
            raise RuntimeError(f"SCHOOL_ID_REVIEW_REQUIRED: {framing['status']}")
    return export_qwen_foreground(
        foreground,
        raw_path.with_name(raw_path.stem.removesuffix("_qwen_raw")),
        size,
        None if transparent else background,
        crop_box=crop_box,
    )


def run_studio_uniform(person, reference, *, job_id, background, collar_type, size, progress_callback, qualification_id: str | None = None):
    """Use the controlled pilot's one-pass Qwen uniform generation."""
    from pipelines.phase2_planner import build_qwen_uniform_prompt, extract_uniform_garment_only
    from pipelines.qwen_studio_admission import require_studio_uniform_admission

    if qualification_id is None:
        generation_options = {}
        steps = 4
    else:
        from pipelines.qwen_uniform_qualification import claim_qualification

        if qualification_id != job_id:
            raise ValueError("Qualification must match the job ID")
        qualification = claim_qualification(qualification_id)
        collar_type = qualification.collar_type
        steps = qualification.steps
        person = qualification.source
        with Image.open(qualification.reference) as approved_reference:
            reference = approved_reference.convert("RGB")
        generation_options = qualification.generation_options()
        if qualification.adaptive_lighting:
            import json
            from pipelines import adaptive_lighting

            if not adaptive_lighting.enabled():
                raise RuntimeError("Private adaptive lighting is disabled")
            with Image.open(person) as source:
                lighting = adaptive_lighting.enhance(
                    np.asarray(source.convert("RGB")), workflow="uniform",
                    exposure_evidence=qualification.lighting_evidence,
                )
            (qualification.directory / "lighting_assessment.json").write_text(json.dumps({
                "decision": lighting.decision, "reason": lighting.reason, "applied": lighting.applied,
                "measurements": lighting.measurements,
            }, indent=2), encoding="utf-8")
            if lighting.applied:
                Image.fromarray(lighting.rgb).save(qualification.directory / "lighting_preview.png")
            if lighting.review_required or lighting.decision in {
                "QWEN_REQUIRED", "REVIEW_REQUIRED", "RECAPTURE_REQUIRED",
            }:
                raise RuntimeError(f"UNIFORM_LIGHTING_{lighting.decision}: {lighting.reason}")
            if lighting.applied:
                person = Image.fromarray(lighting.rgb)

    garment, info = extract_uniform_garment_only(np.asarray(reference.convert("RGB")))
    if info.get("ref_class") != "GARMENT_ONLY" and not info.get("extracted"):
        raise RuntimeError("UNIFORM_REFERENCE_REVIEW_REQUIRED: garment extraction failed")
    garment_reference = Image.fromarray(garment)
    if qualification_id is None:
        require_studio_uniform_admission()
    from pipelines.qwen_edit_pipeline import QwenEditPipeline
    transparent = str(background).strip().lower() == "transparent"
    generation_background = "255,255,255" if transparent else background
    return QwenEditPipeline().qwen_edit_enhancer(
        image_input=person,
        prompt=build_qwen_uniform_prompt(collar_type),
        job_id=job_id,
        background_color=generation_background,
        reference_images=[garment_reference],
        preserve_source_clothing=False,
        steps=steps,
        progress_callback=progress_callback,
        normalize_decoded_background=False,
        reject_identity_failure=True,
        studio_output_size=size,
        studio_transparent=transparent,
        **generation_options,
    )
