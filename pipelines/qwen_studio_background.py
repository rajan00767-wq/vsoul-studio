"""Background separation and alpha-aware delivery for decoded Qwen portraits."""

import io
import hashlib
import json
import logging
import os
import tempfile
from pathlib import Path
from threading import Lock
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

from pipelines.v13_3_44_finishing import canonical_composite_and_export

_LOG = logging.getLogger(__name__)


class SchoolIdFramingReview(RuntimeError):
    pass


_qualification_pipeline_lock = Lock()
_qualification_pipeline = None
_qualification_runtime_sha256 = None


def close_qualification_pipeline():
    """Release resident CPU model components after the current diagnostic exits."""
    global _qualification_pipeline, _qualification_runtime_sha256
    with _qualification_pipeline_lock:
        _qualification_pipeline = None
        _qualification_runtime_sha256 = None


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
    timings: dict[str, float] | None = None,
    fast_png: bool = False,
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
        **({"png_compression": 1} if fast_png else {}),
        variants=(name,), **({"timings": timings} if timings is not None else {}),
    )["exported"][name])


def qwen_foreground(plate, target_background: tuple[int, int, int] | None = None) -> Image.Image:
    """Recover straight foreground RGB for transparent and opaque delivery.

    Session 63: the generation prompt now asks Qwen to render its background
    in the exact requested delivery colour already (see the "BACKGROUND:"
    prompt clause in qwen_edit_pipeline.py). When the sampled backdrop
    (`old_background`) is already close to that colour, skip the
    premultiply/unpremultiply recovery below for THIS job: dividing by a
    small, noisy partial alpha -- common at fine/curly hair edges, where the
    true foreground colour genuinely differs pixel-to-pixel from the sampled
    background -- amplifies that residual into visible colour speckle after
    the 8-bit round-trip, even though the two-step maths is a no-op in exact
    arithmetic when old_background == target. Using the decoded pixel
    directly reaches the same delivered colour without that clipping step.
    Falls back to the original recovery whenever the sampled backdrop
    differs meaningfully from the target -- the case this function exists
    for (e.g. no background instruction was honoured, or none was requested).
    """
    source, old_background, alpha, empty = plate
    alpha = np.where(empty, 0, alpha)[..., None]
    if target_background is not None and np.linalg.norm(
        old_background - np.asarray(target_background, dtype=np.float32)
    ) < 30.0:
        rgb = source
    else:
        premul = source - (1.0 - alpha) * old_background
        rgb = np.where(alpha > 0, premul / np.maximum(alpha, 1e-6), 0)
    return Image.fromarray(np.concatenate((rgb, alpha * 255), axis=2)
                           .round().clip(0, 255).astype(np.uint8), "RGBA")

def clamp_invented_padding_margin(foreground: Image.Image, padding_geometry: dict) -> tuple[Image.Image, int]:
    """Zero ambiguous alpha outside the real photograph, inside synthetic padding.

    Session 50's aspect fix (fit_diffusion_portrait) pads a source whose aspect
    differs from the generation canvas with a solid fill colour so the subject
    is never stretched. Measured on that session's own pilot: when the subject
    extends close to the padded edge, Qwen does not stop cleanly at the real
    photograph's boundary -- it invents a garment/background continuation into
    the synthetic margin and renders it with declining confidence, fading
    toward the padding colour. BiRefNet's alpha response to that low-contrast,
    invented content is unstable rather than a smooth ramp (observed flipping
    between ~255 and 0 on adjacent similarly-coloured pixels), which reads as
    mottled translucency after compositing -- proven pixel-for-pixel in
    Session 50 (raw RGB never reaches pure background colour in that band, so
    this is not a matting error over solid fabric; it is a correct response to
    an ambiguous input).

    There is no real photograph in the padding margin by construction, so
    nothing legitimate is lost by not trusting ambiguous coverage there.
    Deliberately NOT a blanket clear of the whole margin: a pixel BiRefNet is
    fully confident about (alpha == 255) is left untouched regardless of
    location, so a genuine, confidently-rendered hair or shoulder extension
    into the margin (the "no missing shoulders/hair" requirement) survives
    unchanged. Only pixels BOTH outside the real-content rectangle AND already
    partially transparent -- exactly the measured defect pattern -- are
    snapped to fully transparent instead of left as a fade.

    Returns the (possibly modified) foreground and the number of pixels
    clamped, for diagnostics. A foreground array is never written in place;
    the caller gets a new image back.
    """
    w, h = foreground.size
    ox, oy = padding_geometry["offset_xy"]
    sw, sh = padding_geometry["source_size"]
    scale = padding_geometry["uniform_scale"]
    # Half-pixel tolerance for the affine/resize rounding that produced the
    # canvas, so a real-content pixel sitting exactly on the boundary is never
    # mistaken for margin.
    x0, x1 = ox - 0.5, ox + sw * scale + 0.5
    y0, y1 = oy - 0.5, oy + sh * scale + 0.5
    rgba = np.asarray(foreground).copy()
    yy, xx = np.mgrid[0:h, 0:w]
    in_margin = (xx < x0) | (xx >= x1) | (yy < y0) | (yy >= y1)
    ambiguous = in_margin & (rgba[..., 3] < 255)
    clamped = int(ambiguous.sum())
    if clamped:
        rgba[ambiguous, 3] = 0
    return Image.fromarray(rgba, "RGBA"), clamped


def is_post_generation_halo_decontamination_enabled() -> bool:
    return os.environ.get("VSOUL_HALO_DECONTAMINATION_ENABLED", "0") == "1"


def _decontaminate_hair_edge_halo(foreground, output_background, source_background_rgb):
    """Session 61: remove source-studio-backdrop colour spill at hair edges.

    Reuses the existing, previously-dormant pipelines.uniform_swap.edge_decontamination
    module exactly as measured offline against 34 real frozen generations: a composite
    is built from the straight-alpha foreground over the chosen output backdrop, the
    contaminated boundary band is detected by colour direction in CIELAB (not a
    white-only test), and only that band is rewritten. Everything outside the detected
    boundary -- including fine hair strands BiRefNet was confident about -- is returned
    byte-identical. A source backdrop too close to the delivered one (the common case
    when the upload was itself letterboxed to the same colour) is UNCERTAIN by the
    detector's own design and is a no-op here too.
    """
    from pipelines.uniform_swap.edge_decontamination import decontaminate_edges, detect_colored_edge_halo

    rgba = np.asarray(foreground.convert("RGBA"))
    rgb, alpha = rgba[..., :3], rgba[..., 3]
    alpha_frac = alpha.astype(np.float32)[..., None] / 255.0
    backdrop = np.array(output_background, dtype=np.float32)[None, None, :]
    composite = np.clip(rgb.astype(np.float32) * alpha_frac + backdrop * (1 - alpha_frac), 0, 255).astype(np.uint8)
    detection = detect_colored_edge_halo(composite, alpha, source_background_rgb,
                                        output_background_rgb=output_background)
    if detection["status"] != "FAIL":
        return foreground, detection
    clean_rgb, clean_alpha, info = decontaminate_edges(
        composite, alpha, source_background_rgb, contaminated_mask=detection["mask"],
    )
    out_rgba = rgba.copy()
    mask = detection["mask"]
    out_rgba[..., :3][mask] = clean_rgb[mask]
    out_rgba[..., 3][mask] = clean_alpha[mask]
    info["detection"] = detection["details"]
    return Image.fromarray(out_rgba, "RGBA"), info


def uniform_hair_plate(plate):
    """Refine the decoded backdrop before framing a solid Uniform Swap export."""
    from local_enhance import refine_hair_gaps, recover_strands
    source, old, matte, empty = plate
    alpha = np.where(empty, 0, matte)
    refined = recover_strands(source, old, refine_hair_gaps(source, old, alpha))
    # For pastel blue the saturated-blue strand estimator abstains. Recover
    # translucent dark strands only where adjacent pixels confirm the backdrop.
    lower = False
    if 30 <= old[2] - old[0] < 105 and old[1] > old[0] + 15:
        h, w = alpha.shape
        y, x = np.ogrid[:h, :w]
        outer = (y < .68*h) & ((abs(x-w/2) > .19*w) | (y < .18*h))
        dark = np.array([29, 24, 22], np.float32)
        line = old - dark
        opacity = np.clip(((old-source)*line).sum(axis=2)/(line@line), 0, 1)
        error = np.linalg.norm(source-old+opacity[..., None]*line, axis=2)
        near = cv2.dilate((opacity < .04).astype(np.uint8), np.ones((11,11), np.uint8))
        strands = outer & (near > 0) & (error < 13) & (opacity > .055)
        n, ids, stats, _ = cv2.connectedComponentsWithStats(strands.astype(np.uint8))
        valid = (stats[:,4] >= 7) & (np.bincount(ids.ravel(), weights=(opacity>.16).ravel(), minlength=n) >= 2)
        valid[0] = False
        refined = np.where(valid[ids], opacity, refined)
        radius = max(4, round(.045*w))
        hair = cv2.dilate((source.max(axis=2)<85).astype(np.uint8),
                          np.ones((2*radius+1,)*2, np.uint8))
        gaps = outer & (hair > 0) & (error < 12) & (opacity <= .055)
        refined[gaps] = 0
        # Below the jaw require a smooth backdrop patch, not isolated checks.
        seed = cv2.erode(((error < 10) & (opacity < .12)).astype(np.uint8),
                         np.ones((5,5), np.uint8))
        smooth = cv2.dilate(seed, np.ones((15,15), np.uint8)) > 0
        lower = (y > .53*h) & (hair > 0) & smooth & (error < 15) & (opacity < .55)
        refined[lower] = np.where(opacity[lower] < .09, 0, opacity[lower])
    # A light check shirt can resemble the backdrop beside the neck.
    h, w = alpha.shape
    y, x = np.ogrid[:h, :w]
    side = abs(x-w/2)/w
    zone = (y < .20*h) | ((side > .19) & (y < .55*h)) | ((side > .29) & (y < .655*h))
    zone |= lower & (side > .14) & (y < .69*h)
    refined = np.where(zone & (refined != alpha), np.where(refined <= 4/255, 0, refined), alpha)
    return source, old, refined, refined == 0


def bulk_hair_plate(plate):
    # Pale backdrop transmitted through curls can be darker than the corners.
    # Accept local blue patches bounded by dark hair, including small holes
    # that the initial segmentation treated as opaque.
    source, old, alpha, empty = uniform_hair_plate(plate)
    if not (30 <= old[2] - old[0] < 105 and old[1] > old[0] + 15):
        return source, old, alpha, empty
    h, w = alpha.shape
    y, x = np.ogrid[:h, :w]
    outer = (y > .30*h) & (abs(x - w/2) > .14*w) & (y < .665*h)
    line = old - np.array([29, 24, 22], np.float32)
    opacity = np.clip(((old-source)*line).sum(axis=2)/(line@line), 0, 1)
    error = np.linalg.norm(source-old+opacity[..., None]*line, axis=2)
    r = max(3, round(.015*w))
    kernel = (2*r+1,)*2
    dark = cv2.boxFilter((source.max(axis=2)<135).astype(np.float32), -1, kernel)
    seed = (opacity < .22) & (error < 13)
    nearby = cv2.boxFilter(seed.astype(np.float32), -1, kernel)
    support = (outer & (dark > .025) & (nearby > .006) & (error < 21)
               & (source[..., 2] - source[..., 0] > 19) & (opacity < .65))
    refined = np.where(support, np.minimum(alpha, np.where(opacity < .085, 0, opacity)), alpha)
    return source, old, refined, refined == 0


def finish_qwen_portrait(
    decoded: Image.Image,
    raw_path: Path,
    size: tuple[int, int],
    background: tuple[int, int, int],
    *,
    transparent: bool = False,
    school_id: bool = False,
    preserve_frame: bool = False,
    save_foreground: bool = False,
    uniform_hair: bool = False,
    bulk_hair: bool = False,
    fast_png: bool = False,
    foreground: Image.Image | None = None,
    padding_geometry: dict | None = None,
    timings: dict[str, float] | None = None,
    source_background_rgb: tuple[float, float, float] | None = None,
) -> Path:
    """Write the native normalized diagnostic and the alpha-aware deliverable."""
    framing_source = None
    png_options = {"compress_level": 1} if fast_png else {}
    normalized_path = raw_path.with_name(f"{raw_path.stem.removesuffix('_qwen_raw')}_background_normalized_raw.png")
    if foreground is None:
        plate = separate_qwen_background(decoded)
        if bulk_hair and not transparent:
            # Recovering flyaways must not shift the original Bulk crop.
            if school_id:
                framing_source = qwen_foreground(plate, target_background=background)
            plate = bulk_hair_plate(plate)
        elif uniform_hair and not transparent:
            plate = uniform_hair_plate(plate)
        normalize_qwen_background(plate, background).save(normalized_path, **png_options)
        foreground = qwen_foreground(plate, target_background=background)
        # Only on the freshly-built matte, before the neck-compositing path
        # (which supplies its own `foreground` and is untouched by this).
        # Applied before plan_school_id_crop so framing is chosen against the
        # already-clamped alpha, not the other way around.
        if padding_geometry is not None:
            foreground, clamped_px = clamp_invented_padding_margin(foreground, padding_geometry)
            if clamped_px:
                _LOG.info("[STUDIO_PADDING_MARGIN] clamped %d ambiguous pixel(s) in the invented padding margin",
                          clamped_px)
        if (is_post_generation_halo_decontamination_enabled()
                and source_background_rgb is not None and background is not None):
            foreground, halo_info = _decontaminate_hair_edge_halo(foreground, background, source_background_rgb)
            if halo_info.get("pixels_corrected"):
                _LOG.info("[STUDIO_EDGE_DECONTAMINATION] %s", halo_info["actions"][-1])
    if save_foreground:
        foreground.save(raw_path.with_name("normalized_foreground.png"), **png_options)
    crop_box = None
    if school_id:
        from pipelines.school_id_framing import plan_school_id_crop

        content_box = None
        if padding_geometry is not None:
            ox, oy = padding_geometry["offset_xy"]
            sw, sh = padding_geometry["source_size"]
            scale = padding_geometry["uniform_scale"]
            content_box = (ox, oy, ox + sw * scale, oy + sh * scale)
        start = perf_counter()
        framing = plan_school_id_crop(
            framing_source if framing_source is not None else foreground, size,
            content_box=content_box, preserve_frame=preserve_frame,
        )
        if timings is not None:
            timings["crop_assessment"] = perf_counter() - start
        normalized_path.with_name(
            normalized_path.name.replace("_background_normalized_raw.png", "_school_id_framing.json")
        ).write_text(json.dumps(framing, indent=2), encoding="utf-8")
        crop_box = framing["crop_box"]
        if crop_box is None:
            raise SchoolIdFramingReview(f"SCHOOL_ID_REVIEW_REQUIRED: {framing['status']}")
    return export_qwen_foreground(
        foreground,
        raw_path.with_name(raw_path.stem.removesuffix("_qwen_raw")),
        size,
        None if transparent else background,
        crop_box=crop_box, fast_png=fast_png, **({"timings": timings} if timings is not None else {}),
    )


def _studio_accessory_instruction(states):
    if not states:
        return ("Preserve only personal accessories visibly present in image 1 and required for the portrait. "
                "Remove unwanted neck jewellery. Do not introduce new accessories.")
    instructions = ["Image 1 is the sole authority for personal accessories."]
    if "necklace" not in states:
        instructions.append("Remove unwanted neck jewellery.")
    for name, state in sorted(states.items()):
        if state == "PRESENT_PRESERVE":
            instructions.append(f"Preserve the exact existing {name} visible in image 1.")
        elif state == "PRESENT_REMOVE":
            instructions.append(f"Remove the existing {name} from image 1.")
        elif state == "ABSENT" and name == "earrings":
            instructions.append("Preserve the original natural ears exactly. Both ears must remain bare. "
                                "Do not add earrings, ear studs, hoops, piercings, jewellery or metallic decorations.")
        elif state == "ABSENT":
            instructions.append(f"Do not introduce {name}.")
        else:
            raise ValueError("Accessory evidence requires operator review")
    instructions.append("Do not introduce personal accessories absent from image 1.")
    return " ".join(instructions)


def is_face_aware_crop_enabled() -> bool:
    return os.environ.get("VSOUL_FACE_AWARE_CROP_ENABLED", "0") == "1"


# Fractions measured against the detected face box height, tuned on this
# session's own full-body stress cases (chriswood, karenlee): wide enough to
# keep complete hair/crown and full shoulders in frame (confirmed visually),
# while still roughly doubling effective face resolution at the model's
# fixed ~341x512 conditioning size.
# Session 64: 0.5 measured too tight on a subject with above-average hair
# volume (frontal_grayhaired_man, crown-to-eyebrow distance ~0.62x face-box
# height vs the 0.5x assumed here) -- the crop's own top edge clipped the
# crown, correctly caught downstream by the framing safety gate rather than
# delivered flawed, but never actually usable. No detector measures hair/
# crown height directly (face landmarks stop at the hairline), so this stays
# a fixed, re-tunable margin. Raised to 0.75 -- comfortably above the
# measured 0.62x need -- and reverified against this session's other crop
# cases: costs only ~4-8% of the resolution gain the feature exists for,
# two cases now correctly use all available source headroom (clamped to 0,
# not clipped) rather than previously leaving a little to spare.
_CROP_TOP_MARGIN = 0.75
_CROP_BOTTOM_MARGIN = 1.5
_CROP_TARGET_ASPECT = 341 / 512
# Only engage on a genuinely small/distant face (full-body style photo); an
# already-tight headshot is left untouched rather than needlessly re-cropped.
_SMALL_FACE_FRACTION = 0.25
# Session 64: measured on two real false positives from get_admitted_face_app
# (the admitted, commercially-cleared YuNet+SFace detector -- not the
# rejected/quarantined InsightFace model pack; see MODEL_LICENSE_REGISTRY.md)
# (det_score 0.61 and 0.77 -- inside the normal confidence range of a true
# detection, so a stricter confidence threshold alone cannot reliably
# separate them). Both landed on hair texture or a garment print, not a
# face at all, and both showed essentially zero overlap with MediaPipe's
# independent dense-landmark face region (a different detector family) --
# true positives on this same dataset measured 0.55-0.83 IoU. 0.2 sits
# comfortably below every measured true positive and above both false ones.
_CROSS_CHECK_MIN_IOU = 0.2

# Session 64 (continued): a fixed top margin is necessarily a single
# compromise value -- too tight for one subject's hair volume, wastefully
# loose for another's. Measured directly across this session's 5 crop cases:
# a downscaled BiRefNet matte (already admitted, already used post-
# generation -- no new model) gives each subject's *actual* crown row
# instead of a guessed multiple of face-box height, both fixing the
# clipping case (frontal_grayhaired_man) and recovering resolution the
# fixed margin was wasting on every other case (crop_h 10-18% smaller,
# i.e. sharper, on kimkoo/chriswood/dutirout/karenlee). A 0.25x-0.46x
# downscale (capped to a max working height) measured within ~1px of a
# full-resolution matte's crown estimate at roughly 1/10 the inference cost
# (1-2s vs 5-23s, scaling with source resolution). _CROP_TOP_MARGIN is kept
# as the fallback for when the matte call fails, finds no foreground, or
# returns a crown at/below the detected face's own top (a bad read -- the
# crown must sit above the eyebrows).
_CROWN_MATTE_MAX_HEIGHT = 960
_CROWN_SAFETY_BUFFER = 0.05


def _estimate_crown_row(rgb: np.ndarray, face_top: float) -> float | None:
    """Measure the actual crown (hair-top) row via a downscaled BiRefNet
    foreground matte. Returns the crown row in full-resolution coordinates,
    or None if the matte call fails, finds no foreground, or the crown it
    reports is at or below the detected face's own top (a bad read)."""
    from pipelines.birefnet_service import extract_matte

    h, w = rgb.shape[:2]
    scale = min(1.0, _CROWN_MATTE_MAX_HEIGHT / max(h, 1))
    try:
        small = cv2.resize(rgb, (max(1, int(w * scale)), max(1, int(h * scale))),
                            interpolation=cv2.INTER_AREA)
        alpha = extract_matte(small)
    except Exception as exc:
        _LOG.warning("[STUDIO_PHOTO_PREP] crown matte estimate failed: %s", exc)
        return None
    fg_rows = np.where(alpha.max(axis=1) > 32)[0]
    if len(fg_rows) == 0:
        return None
    crown = float(fg_rows.min()) / scale
    if crown >= face_top:
        return None
    return crown


def _face_aware_head_shoulders_crop(rgb: np.ndarray):
    """Session 63: crop a full-body/distant photo to head-and-shoulders
    before it is ever resized for Qwen conditioning.

    Measured root cause (see AI_HANDOVER.md Session 63): a face already
    small relative to the full frame loses most of its resolution once the
    frame is scaled to the model's fixed conditioning size -- interocular
    distance dropped as low as 34-36px against 73-101px for already-tight
    headshots, producing visible blur and grid-like texture that cannot be
    recovered afterward (measured: existing optical sharpening made no
    visible difference, because the detail was never captured).

    Only engages when exactly one face is confidently detected, it occupies
    less than _SMALL_FACE_FRACTION of the frame height, AND an independent
    detector (MediaPipe's dense face mesh, a different architecture family)
    confirms a real face overlaps that detection (Session 64: two real,
    reproducible false positives from the first detector alone -- on hair
    texture and on a garment print, both inside its normal confidence range
    -- were caught by this cross-check and are now a no-op instead of a
    nonsensical crop). No-op (returns the original image, modified=False) on
    zero or multiple detections, or when the cross-check fails or can't run
    -- this never treats "a face was found somewhere" as licence to reframe
    an otherwise-fine photo.

    Top headroom is measured per-subject via a downscaled BiRefNet matte
    (_estimate_crown_row) rather than assumed from a fixed multiple of face-
    box height -- Session 64 found the fixed assumption clipped a subject
    with above-average hair volume while wasting resolution margin on every
    other subject. Falls back to the fixed _CROP_TOP_MARGIN only if the
    matte call fails or returns nothing usable.
    """
    from pipelines.phase2_planner import get_admitted_face_app, get_dense_face_landmarks

    h, w = rgb.shape[:2]
    try:
        faces = get_admitted_face_app().get(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    except Exception as exc:
        _LOG.warning("[STUDIO_PHOTO_PREP] face-aware crop detector failed: %s", exc)
        return rgb, False
    if not faces or len(faces) != 1:
        return rgb, False
    x0, y0, x1, y1 = faces[0].bbox
    fh = y1 - y0
    if fh <= 0 or fh >= h * _SMALL_FACE_FRACTION:
        return rgb, False

    try:
        landmarks = get_dense_face_landmarks(rgb)
    except Exception as exc:
        _LOG.warning("[STUDIO_PHOTO_PREP] face-aware crop cross-check failed: %s", exc)
        return rgb, False
    if landmarks is None:
        return rgb, False
    lx0, ly0 = float(landmarks[:, 0].min()), float(landmarks[:, 1].min())
    lx1, ly1 = float(landmarks[:, 0].max()), float(landmarks[:, 1].max())
    ix0, iy0 = max(x0, lx0), max(y0, ly0)
    ix1, iy1 = min(x1, lx1), min(y1, ly1)
    intersection = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    union = (x1 - x0) * (y1 - y0) + (lx1 - lx0) * (ly1 - ly0) - intersection
    iou = intersection / union if union > 0 else 0.0
    if iou < _CROSS_CHECK_MIN_IOU:
        return rgb, False

    cx = (x0 + x1) / 2
    crown = _estimate_crown_row(rgb, y0)
    if crown is not None:
        top = max(0.0, crown - _CROWN_SAFETY_BUFFER * fh)
    else:
        top = max(0.0, y0 - _CROP_TOP_MARGIN * fh)
    bottom = min(float(h), y1 + _CROP_BOTTOM_MARGIN * fh)
    crop_h = bottom - top
    crop_w = crop_h * _CROP_TARGET_ASPECT
    left = max(0.0, cx - crop_w / 2)
    right = min(float(w), left + crop_w)
    left = max(0.0, right - crop_w)
    box = (int(left), int(top), int(right), int(bottom))
    if box[2] - box[0] < 10 or box[3] - box[1] < 10:
        return rgb, False
    return rgb[box[1]:box[3], box[0]:box[2]], True


def _apply_guarded_photo_preparation(person_path, *, job_id):
    """Guarded photo preparation for the normal (non-pilot) Studio uniform
    flow. Reuses the existing qualified functions from Sessions 22-31 --
    no new algorithm, no new threshold.

    Lighting correction and roll correction stay OFF unless their existing
    disabled-by-default flags (VSOUL_ADAPTIVE_LIGHTING_ENABLED,
    VSOUL_PHASE2C_POSE_ENABLED) are set, matching every prior session's
    "disabled by default" contract -- the normal flow's output is
    byte-identical to before this change when both stay unset.

    Yaw/pitch (MediaPipe) and true iris gaze/eye-closure are logged only,
    never used to accept, reject, or correct anything here -- Sessions
    30-31 found no valid real-portrait ground truth yet exists for those
    estimators, so they stay diagnostic-only.

    Returns (person_path_to_use, applied: bool). On review_required /
    rejecting lighting outcomes, raises exactly like the existing
    qualification-pipeline lighting block does, so a defect is never
    silently swallowed into a normal-looking candidate.
    """
    from pipelines import adaptive_lighting
    from pipelines.phase2_planner import (
        _detect_yunet_pose, assess_eye_gaze_mediapipe, assess_pose_mediapipe,
        correct_roll_deterministic, is_phase2c_pose_enabled, is_phase2d_gaze_enabled,
    )

    if not (adaptive_lighting.enabled() or is_phase2c_pose_enabled() or is_phase2d_gaze_enabled()
            or is_face_aware_crop_enabled()):
        return person_path, False

    with Image.open(person_path) as source:
        rgb = np.asarray(source.convert("RGB"))
    modified = False
    # Shared across both correction calls so a single job loads YuNet/SFace
    # once, not twice -- both already accept this exact keyword.
    provider = adaptive_lighting._face_provider() if (adaptive_lighting.enabled() or is_phase2c_pose_enabled()) else None

    if adaptive_lighting.enabled():
        lighting = adaptive_lighting.enhance(rgb, workflow="uniform", provider=provider)
        _LOG.info("[STUDIO_PHOTO_PREP] job=%s lighting_decision=%s applied=%s",
                  job_id, lighting.decision, lighting.applied)
        if lighting.review_required or lighting.decision in {
            "QWEN_REQUIRED", "REVIEW_REQUIRED", "RECAPTURE_REQUIRED",
        }:
            raise RuntimeError(f"UNIFORM_LIGHTING_{lighting.decision}: {lighting.reason}")
        if lighting.applied:
            rgb = lighting.rgb
            modified = True

    if is_phase2c_pose_enabled():
        yunet_pose = _detect_yunet_pose(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        roll = yunet_pose.get("roll_deg", "UNKNOWN")
        if isinstance(roll, (int, float)):
            rotated, roll_info = correct_roll_deterministic(rgb, roll, provider=provider)
            _LOG.info("[STUDIO_PHOTO_PREP] job=%s roll_applied=%s rollback_reason=%s sface_cosine=%s",
                      job_id, roll_info.get("applied"), roll_info.get("rollback_reason"), roll_info.get("sface_cosine"))
            if roll_info.get("applied"):
                rgb = rotated
                modified = True
        # Diagnostic-only MediaPipe pose: logged, never gates acceptance.
        mp_pose = assess_pose_mediapipe(rgb)
        _LOG.info("[STUDIO_PHOTO_PREP] job=%s diagnostic_yaw_deg=%s diagnostic_pitch_deg=%s",
                  job_id, mp_pose.get("yaw_deg"), mp_pose.get("pitch_deg"))

    if is_phase2d_gaze_enabled():
        # Diagnostic-only true iris gaze + eye-closure: logged, never gates
        # acceptance -- Session 31 found no real-portrait ground truth yet
        # exists to trust this for automatic decisions.
        gaze = assess_eye_gaze_mediapipe(rgb)
        _LOG.info("[STUDIO_PHOTO_PREP] job=%s diagnostic_gaze_class=%s diagnostic_eye_openness=%s",
                  job_id, gaze.get("gaze_class"), gaze.get("eye_openness_ratio"))

    if is_face_aware_crop_enabled():
        # Last, after lighting/roll correction: those were calibrated against
        # full-frame cheek sampling, so run them on the frame they were
        # validated against before this crop narrows it.
        cropped_rgb, cropped = _face_aware_head_shoulders_crop(rgb)
        _LOG.info("[STUDIO_PHOTO_PREP] job=%s face_aware_crop_applied=%s", job_id, cropped)
        if cropped:
            rgb = cropped_rgb
            modified = True

    if not modified:
        return person_path, False
    fd, prepared_path = tempfile.mkstemp(suffix=".png", prefix=f"studio_prep_{job_id}_")
    os.close(fd)
    Image.fromarray(rgb).save(prepared_path)
    return prepared_path, True


def is_post_generation_lighting_enabled() -> bool:
    return os.environ.get("VSOUL_POST_LIGHTING_ENABLED", "0") == "1"


def _apply_guarded_post_generation_lighting(result_path, *, job_id):
    """Session 60: optional, disabled-by-default CPU-only lighting pass on
    the final generated candidate, correcting any cheek-luma asymmetry Qwen
    carried through from the source photo. Measured on real frozen
    qualification outputs: a gap of 54/49 was lifted while SFace similarity
    held at 0.987/0.990, well inside the module's own 0.95 rollback bound.

    Restricted to the one decision validated this session (LOCALIZED_LIGHTING,
    which needs no upstream exposure evidence). Every other decision --
    including a correction `enhance()` itself judged unsafe -- is a silent
    no-op: this is a discretionary quality pass, not an input gate, so it
    must never block or alter delivery outside its proven case.
    """
    if not is_post_generation_lighting_enabled():
        return result_path
    from pipelines import adaptive_lighting

    result_path = Path(result_path)
    with Image.open(result_path) as img:
        rgb = np.asarray(img.convert("RGB"))
    outcome = adaptive_lighting.enhance(rgb, workflow="uniform")
    _LOG.info("[STUDIO_POST_LIGHTING] job=%s decision=%s applied=%s reason=%s",
              job_id, outcome.decision, outcome.applied, outcome.reason)
    if outcome.decision == "LOCALIZED_LIGHTING" and outcome.applied:
        Image.fromarray(outcome.rgb).save(result_path)
    return result_path


def run_studio_uniform(person, reference, *, job_id, background, collar_type, size, progress_callback,
                       qualification_id: str | None = None, review_details=None,
                       pilot_directory: Path | None = None, reference_sha256: str | None = None,
                       neck_input_provider=None, portrait_preparer=None, client_direct=False, direct_seed=None):
    """Use the controlled pilot's one-pass Qwen uniform generation."""
    job_started = perf_counter()
    from pipelines.phase2_planner import (
        build_qwen_uniform_prompt, extract_uniform_garment_only, normalize_uniform_analyzer_schema,
    )
    from pipelines.qwen_studio_admission import require_studio_uniform_admission

    if client_direct:
        from api.client_uniform import enabled
        if not enabled() or any(v is not None for v in (
            qualification_id, review_details, pilot_directory, neck_input_provider, portrait_preparer
        )):
            raise ValueError("Direct output requires an eligible public Studio job")
    if qualification_id is None:
        # Session 49 spent 195 s of GPU time generating a uniform for a
        # photograph whose subject had her eyes fully shut, then delivered it
        # for review as a normal candidate. A face being detected is not the
        # same as the photograph being usable, so screen the upload before any
        # model loads. Reuses the existing calibrated classes only -- see
        # validate_studio_input_photo for what it deliberately does not judge.
        from pipelines.phase2_planner import validate_studio_input_photo

        # `person` is a path on the HTTP path but a PIL Image in several
        # tests and in gradio_app, so accept both rather than assuming.
        if isinstance(person, Image.Image):
            _verdict = validate_studio_input_photo(np.asarray(person.convert("RGB")))
        else:
            with Image.open(person) as _candidate:
                _verdict = validate_studio_input_photo(np.asarray(_candidate.convert("RGB")))
        _LOG.info("[STUDIO_INPUT_VALIDATION] job=%s decision=%s reason=%s detail=%s",
                  job_id, _verdict["decision"], _verdict["reason"], _verdict["detail"])
        if _verdict["decision"] in {"REJECTED", "REVIEW_REQUIRED"}:
            raise RuntimeError(f"{_verdict['reason']}: {_verdict['detail']}")
        light_review = None
        if client_direct or (review_details is not None and pilot_directory is None):
            from pipelines.studio_light_review import StudioLightReview, guidance
            light_review = StudioLightReview(person)
        person, prepared = _apply_guarded_photo_preparation(person, job_id=job_id)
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
        if qualification.face_aware_crop:
            if not is_face_aware_crop_enabled():
                raise RuntimeError("Private face-aware crop is disabled")
            with Image.open(person) as source:
                cropped_rgb, crop_applied = _face_aware_head_shoulders_crop(
                    np.asarray(source.convert("RGB"))
                )
            (qualification.directory / "face_aware_crop_assessment.json").write_text(
                json.dumps({"applied": crop_applied}, indent=2), encoding="utf-8",
            )
            if crop_applied:
                Image.fromarray(cropped_rgb).save(qualification.directory / "face_aware_crop_preview.png")
                person = Image.fromarray(cropped_rgb)

    if client_direct:
        from pipelines.studio_garment import visible_reference, conditioning_reference, direct_instructions
        reference = visible_reference(reference)
    reference_pixels = np.asarray(reference.convert("RGB"))
    reference_review = getattr(qualification, "reference_review", None) if qualification_id is not None else None
    if reference_review is None:
        garment, info = extract_uniform_garment_only(reference_pixels)
    else:
        garment, info = extract_uniform_garment_only(
            reference_pixels, reviewed_false_positive_count=reference_review["face_count"],
        )
        if review_details is not None:
            review_details["reference_review"] = dict(info)
    if info.get("ref_class") != "GARMENT_ONLY" and not info.get("extracted"):
        raise RuntimeError("UNIFORM_REFERENCE_REVIEW_REQUIRED: garment extraction failed")
    garment_reference = Image.fromarray(garment)
    admitted_artifacts = require_studio_uniform_admission(parallel=client_direct) if qualification_id is None else None
    verify_source = getattr(neck_input_provider, "verify_source", None)
    if pilot_directory is not None and neck_input_provider is None:
        from pipelines.studio_neck_compositing import StudioNeckPreflightReview

        raise StudioNeckPreflightReview("neck_semantic_provider_unavailable")
    accepted = None
    original_sha256 = None
    canvas_sha256 = None
    if portrait_preparer is not None:
        if pilot_directory is None or not callable(getattr(neck_input_provider, "verify_canvas", None)):
            from pipelines.studio_neck_compositing import StudioNeckPreflightReview

            raise StudioNeckPreflightReview("accepted_portrait_requires_private_automatic_semantics")
        original_bytes = Path(person).read_bytes()
        original_sha256 = hashlib.sha256(original_bytes).hexdigest()
        with Image.open(io.BytesIO(original_bytes)) as original:
            accepted = portrait_preparer(original.convert("RGB"))
        person = accepted.image
    elif pilot_directory is not None and verify_source is not None:
        verify_source(Path(person), reference_sha256)
    from pipelines.qwen_edit_pipeline import QwenEditPipeline
    transparent = str(background).strip().lower() == "transparent"
    generation_background = "255,255,255" if transparent else background
    direct_background = qualification.direct_studio_background if qualification_id is not None else None
    if direct_background is not None:
        generation_background = direct_background
        generation_options["studio_decoder_only"] = True
    if qualification_id is not None and qualification.complete_garment_replacement:
        specification = qualification.uniform_specification or {}
        prompt = (
            "Replace the entire visible clothing region in image 1, including every original garment layer. "
            "Use the complete target uniform in image 2 for the fabric, neckline, placket, buttons, layers "
            "and trim. Do not retain or blend any garment layer or pattern from image 1. "
            "Preserve the original face, expression, complexion, exposed neck skin, "
            "hairstyle, fine hair, ears, and body proportions. Keep a clean solid background. "
            + _studio_accessory_instruction(qualification.accessory_states)
        )
        if specification.get("badge_policy") == "preserve":
            prompt += " Preserve only the badge shown on the target uniform in image 2."
        else:
            prompt += " Remove badges."
        if specification:
            attributes = ", ".join(
                f"{name.replace('_', ' ')} is {value}"
                for name, value in sorted(specification.items()) if name != "badge_policy"
            )
            if attributes:
                prompt += f" The reviewed target uniform specification takes priority: {attributes}."
        if qualification.joint_camera_pose:
            prompt += (
                " In this same edit, correct the head angle only as much as needed for a frontal school ID. "
                "Keep the eyes naturally aligned and looking into the camera. Align the shoulders naturally "
                "without changing body proportions. Preserve the student's recognizable facial features, "
                "natural expression, hairline and existing accessories from image 1. "
                "Do not add jewellery or change the facial features."
            )
        else:
            prompt = prompt.replace("ears, and body proportions",
                                    "ears, pose, and body proportions")
        if qualification.collar_color is not None:
            prompt += (
                f" Both collar panels must be entirely solid {qualification.collar_color} fabric. "
                "Keep all body plaid or other patterns out of both collar panels. "
                "A patterned collar with coloured edging does not match the reference."
            )
    else:
        if client_direct:
            prompt, generation_options["negative_prompt"] = direct_instructions(garment_reference, collar_type)
            if not transparent:
                from local_enhance import backdrop_instruction
                rgb = QwenEditPipeline._parse_bg_color(generation_background)
                prompt = backdrop_instruction(",".join(map(str, rgb))) + prompt
                avoid = "other background color, background gradients, background shadows, scenery, color spill, "
                if rgb == (4, 126, 246):
                    avoid += "pastel blue backdrop, light blue backdrop, white backdrop, washed-out backdrop, "
                generation_options["negative_prompt"] = avoid + generation_options["negative_prompt"]
        else:
            prompt = build_qwen_uniform_prompt(collar_type)
        if qualification_id is None and light_review is not None:
            # Measure the actual conditioning image if an existing guard modified it.
            evidence = StudioLightReview(person).source if prepared else light_review.source
            prompt = guidance(prompt, evidence)
    if direct_background is not None:
        prompt = (
            "Generate a complete, finished school ID photograph directly on the requested solid studio "
            "background, from edge to edge. Replace the background in image 1 completely. Render natural "
            "photographic boundaries at the fine hair, ears, neck, collar and shoulders. Keep the shirt "
            "opaque and continuous, with no background showing through the garment or neckline. "
            "Keep the backdrop clean and uniform with no halo, fringe, seams, or cut-out edges. " + prompt
        )
        if qualification.garment_detail is not None:
            with Image.open(qualification.garment_detail) as detail:
                generation_options["studio_garment_detail"] = detail.convert("RGB")
            prompt += " Image 3 is a close-up of the same shirt in image 2 and shows its collar, placket and buttons."
        if qualification.identity_detail is not None:
            with Image.open(qualification.identity_detail) as detail:
                generation_options["studio_identity_detail"] = detail.convert("RGB")
            prompt += (
                " Image 1 is the sole authority for the student’s appearance. Image 4 only magnifies "
                "details already visible in image 1. Keep the face as photographed, including eye shape, "
                "nose, lips, expression, cheek and jaw proportions, and natural skin tone. Keep the "
                "original hairline and hairstyle, including any braids or ribbons already present. "
            )
            if qualification.accessory_states is None:
                prompt += ("If glasses are present, keep their exact frames, bridge, hinges and visible arms. "
                           "Keep earrings or a bindi only if actually present in image 1. "
                           "Leave bare ears bare. Remove the original necklace and clothing badges.")
    if client_direct:
        garment_reference = conditioning_reference(garment_reference)
        generation_options.update(
            studio_skip_review=True, studio_delight_50=True, seed=direct_seed, preserve_reference_aspect=True,
            max_sequence_length=512, conditioning_max_dimension=512, true_cfg_scale=1.15,
            width=672, height=880, max_generation_dimension=896,
        )
        generation_options["studio_artifact_directory"] = _private_review_directory(job_id, direct=True)
    elif review_details is not None and pilot_directory is None:
        generation_options["studio_artifact_directory"] = _private_review_directory(job_id)
    manifest = None
    if pilot_directory is not None:
        pilot_directory.mkdir(parents=True, exist_ok=False)
        generation_options["studio_artifact_directory"] = pilot_directory
        generation_options["generation_profile"] = pilot_directory / "stages.jsonl"
        manifest = {
            "job_id": job_id, "source_sha256": original_sha256 or hashlib.sha256(Path(person).read_bytes()).hexdigest(),
            "reference_sha256": reference_sha256, "reference_analysis": info, "prompt": prompt,
            "admitted_model_artifacts": admitted_artifacts,
            "analyzer_output": normalize_uniform_analyzer_schema({
                "source": "studio_reference_analysis", "collar_type": collar_type,
            }),
            "collar_type": collar_type, "background": background, "output_size": size,
            "status": "started", "worker_pid": os.getpid(),
        }

    if accepted is not None:
        accepted.image.save(pilot_directory / "accepted_portrait.png")
        manifest["accepted_portrait"] = accepted.evidence

        def verify_canvas(canvas, geometry):
            from pipelines.uniform_encoder_inputs import fit_diffusion_portrait

            nonlocal canvas_sha256
            started = perf_counter()
            expected, expected_geometry = fit_diffusion_portrait(
                accepted.image, canvas.size, geometry["padding_rgb"],
            )
            if (canvas.mode != "RGB" or canvas.tobytes() != expected.tobytes()
                    or geometry != expected_geometry):
                from pipelines.studio_neck_compositing import StudioNeckPreflightReview

                raise StudioNeckPreflightReview("accepted_portrait_canvas_mismatch")
            neck_input_provider.verify_canvas(canvas, reference_sha256)
            canvas_sha256 = hashlib.sha256(canvas.tobytes()).hexdigest()
            manifest["accepted_canvas"] = {"rgb_sha256": canvas_sha256, "size": canvas.size,
                                           "fit": expected_geometry,
                                           "semantic_preflight_seconds": perf_counter() - started}
            canvas.save(pilot_directory / "accepted_generation_canvas.png")

        generation_options["studio_source_preflight"] = verify_canvas

    def process_neck(source, decoded, backdrop, seed, cfg, executed_steps):
        from pipelines.studio_neck_compositing import AwaitingStudioSemanticReview, composite_studio_neck

        if accepted is not None and hashlib.sha256(source.tobytes()).hexdigest() != canvas_sha256:
            from pipelines.studio_neck_compositing import StudioNeckPreflightReview

            raise StudioNeckPreflightReview("accepted_portrait_compositor_source_mismatch")
        started = perf_counter()
        evidence = neck_input_provider(source, decoded) if neck_input_provider is not None else None
        semantic_seconds = perf_counter() - started
        started = perf_counter()
        foreground, finding = composite_studio_neck(
            source, decoded, backdrop, evidence,
            directory=pilot_directory / "compositor" if pilot_directory is not None else None,
        )
        if accepted is not None and foreground is not None:
            flat = Image.new("RGBA", foreground.size, (*backdrop, 255))
            flat.alpha_composite(foreground)
            if review_details is not None:
                measurement = QwenEditPipeline._has_acceptable_portrait_identity(source, flat.convert("RGB"))
                composite_review = {}
                if not _identity_continues_to_private_review(measurement, composite_review):
                    foreground = None
                    finding = {"status": "REVIEW_REQUIRED", "reason": "composite_quality_failed"}
                review_details["composite_identity"] = composite_review
            elif portrait_preparer.identity(source, flat.convert("RGB")) is not True:
                foreground = None
                finding = {"status": "REVIEW_REQUIRED", "reason": "accepted_portrait_composite_identity_unverified"}
        if review_details is not None:
            review_details.update(finding)
        if manifest is not None:
            manifest["post_decode_seconds"] = {"semantic_evidence": semantic_seconds,
                                               "compositing_with_diagnostics": perf_counter() - started}
            manifest.update(neck_compositing=finding, identity_qa=(review_details or {}).get("identity_review", "accepted"), seed=seed,
                            effective_cfg=cfg, steps=executed_steps, decoder_size=decoded.size,
                            status="post_decode")
            if verify_source is not None and finding["status"] == "REVIEW_REQUIRED":
                source.save(pilot_directory / "semantic_source_rgb.png")
                decoded.save(pilot_directory / "semantic_decoder_rgb.png")
                manifest.update(status="awaiting_semantic_review", backdrop=backdrop)
                raise AwaitingStudioSemanticReview(
                    "decoder_masks_require_operator_verification" if evidence is None else finding["reason"]
                )
        return foreground, finding

    if review_details is not None or pilot_directory is not None:
        generation_options["studio_neck_processor"] = process_neck

    try:
        args = (person, prompt, job_id, generation_background, garment_reference, steps,
                progress_callback, size, transparent, generation_options)
        if (qualification_id is not None and direct_background is not None
                and review_details is None
                and os.getenv("VSOUL_STUDIO_RESIDENT_QUALIFICATION") == "1"):
            global _qualification_pipeline, _qualification_runtime_sha256
            with _qualification_pipeline_lock:
                if (_qualification_pipeline is None
                        or _qualification_runtime_sha256 != qualification.runtime_sha256):
                    _qualification_pipeline = QwenEditPipeline()
                    _qualification_runtime_sha256 = qualification.runtime_sha256
                try:
                    result = _generate_studio_uniform(_qualification_pipeline, *args)
                except Exception:
                    _qualification_pipeline = None
                    raise
        else:
            pipeline = (_private_review_pipeline(QwenEditPipeline, review_details)
                        if review_details is not None else QwenEditPipeline())
            result = _generate_studio_uniform(pipeline, *args)
        result = _apply_guarded_post_generation_lighting(result, job_id=job_id)
        if not client_direct and qualification_id is None and light_review is not None:
            review_details["portrait_lighting"] = light_review.finish(result)
            _LOG.info("[STUDIO_LIGHT_REVIEW] job=%s flags=%s",
                      job_id, review_details["portrait_lighting"]["flags"])
        if manifest is not None:
            manifest.update(status="awaiting_operator_review", candidate=Path(result).name)
        return result
    finally:
        if manifest is not None:
            manifest["studio_wall_seconds_before_manifest"] = perf_counter() - job_started
            manifest["files"] = {
                path.relative_to(pilot_directory).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in sorted(pilot_directory.rglob("*")) if path.is_file()
            }
            (pilot_directory / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def resume_studio_semantic_review(store, job_id, directory, evidence):
    """Local operator continuation from the exact captured frames, without diffusion."""
    from api.school_id_review import record_uniform_review_candidate
    from pipelines.qwen_edit_pipeline import QwenEditPipeline
    from pipelines.qwen_studio_admission import require_studio_uniform_admission
    from pipelines.studio_neck_compositing import composite_studio_neck

    require_studio_uniform_admission()
    directory = Path(directory).resolve()
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    job = store.get_job(job_id) or {}
    if (manifest.get("job_id") != f"qwen_uniform_{job_id}"
            or manifest.get("status") != "awaiting_semantic_review"
            or job.get("status") != "needs_review" or job.get("stage") != "awaiting_semantic_review"
            or str(job.get("private_qualification", "")).lower() not in {"true", "1"}
            or Path(job.get("semantic_manifest_path", "")).resolve() != manifest_path):
        raise ValueError("Expected the private job and its pending semantic manifest")

    frames = []
    for name in ("semantic_source_rgb.png", "semantic_decoder_rgb.png"):
        payload = (directory / name).read_bytes()
        if hashlib.sha256(payload).hexdigest() != manifest["files"].get(name):
            raise ValueError("Saved semantic review frame has changed")
        with Image.open(io.BytesIO(payload)) as image:
            frames.append(image.convert("RGB"))
    source, decoded = frames
    background = tuple(manifest["backdrop"])
    foreground, finding = composite_studio_neck(source, decoded, background, evidence,
                                                directory=directory / "reviewed_compositor")
    if finding["status"] == "REVIEW_REQUIRED":
        return finding
    if foreground is not None:
        flat = Image.new("RGBA", foreground.size, (*background, 255))
        flat.alpha_composite(foreground)
        measurement = QwenEditPipeline._has_acceptable_portrait_identity(source, flat.convert("RGB"))
        if not _identity_continues_to_private_review(measurement, finding):
            return {"status": "REVIEW_REQUIRED", "reason": "composited_identity_qa_failed"}
    candidate = finish_qwen_portrait(
        decoded, directory / "reviewed_qwen_raw.png", tuple(manifest["output_size"]), background,
        transparent=str(manifest["background"]).strip().lower() == "transparent",
        school_id=True, save_foreground=True, foreground=foreground,
    )
    record_uniform_review_candidate(store, job_id, candidate, job.get("original_filename") or "portrait.png",
                                    neck_review=finding)
    manifest.update(status="awaiting_operator_review", neck_compositing=finding, candidate=candidate.name)
    manifest["files"] = {path.relative_to(directory).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
                         for path in sorted(directory.rglob("*")) if path.is_file() and path != manifest_path}
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return finding


def _private_review_directory(job_id, *, direct=False):
    from tempfile import mkdtemp
    from uuid import UUID

    canonical_id = str(UUID(job_id.removeprefix("qwen_uniform_")))
    folder = "scratch/client_exports" if direct else "scratch/uniform_qualification"
    root = Path(__file__).resolve().parents[1] / folder / canonical_id
    root.mkdir(parents=True, exist_ok=True)
    run = Path(mkdtemp(prefix="export_" if direct else "review_", dir=root))
    if direct:
        (run / ".client-expiry").write_text(canonical_id)
    return run


def _identity_continues_to_private_review(outcome, findings):
    """Return permission to continue finishing a private edit, recording the QA result."""
    reason = getattr(outcome, "reason", "")
    assessable = getattr(outcome, "assessable", True)
    if not outcome and assessable and not reason.startswith("sface_cosine_"):
        return False
    findings["identity_review"] = {
        "assessment": "unassessable" if not assessable else ("pass" if outcome else "low"),
        "reason": reason,
        "operator_review_required": True,
    }
    return True


def _private_review_pipeline(base, findings):
    class PrivateReviewPipeline(base):
        def _has_acceptable_portrait_identity(self, source, candidate):
            measured = super()._has_acceptable_portrait_identity(source, candidate)
            return _identity_continues_to_private_review(measured, findings)
    return PrivateReviewPipeline()


def _generate_studio_uniform(pipeline, person, prompt, job_id, background, garment, steps,
                             progress_callback, size, transparent, options):
    return pipeline.qwen_edit_enhancer(
        image_input=person,
        prompt=prompt,
        job_id=job_id,
        background_color=background,
        reference_images=[garment],
        preserve_source_clothing=False,
        steps=steps,
        progress_callback=progress_callback,
        normalize_decoded_background=False,
        reject_identity_failure=True,
        studio_output_size=size,
        studio_transparent=transparent,
        **options,
    )
