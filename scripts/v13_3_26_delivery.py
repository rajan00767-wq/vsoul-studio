"""Cached photographic delivery and conservative accessory-aware framing."""

import math
import re

import cv2
import numpy as np
from PIL import Image

SIZE = (413, 531)
PRESETS = {"white": "#FFFFFF", "blue": "#2073C8", "green": "#16804B", "grey": "#808080"}


def normalized_alpha(alpha):
    alpha = np.asarray(alpha)
    if alpha.ndim != 2:
        raise ValueError("Expected a single-channel alpha matte")
    if alpha.dtype == np.uint16:
        return alpha.astype(np.float32) / 65535
    if alpha.dtype == np.uint8:
        return alpha.astype(np.float32) / 255
    if alpha.dtype.kind == "f" and np.isfinite(alpha).all() and ((alpha >= 0) & (alpha <= 1)).all():
        return alpha.astype(np.float32)
    raise ValueError("Alpha must be uint8, uint16 or finite floating point in [0, 1]")


def background_color(value):
    value = value.strip().lower()
    if value == "transparent":
        return None
    value = PRESETS.get(value, value)
    if not re.fullmatch(r"#[0-9a-fA-F]{6}", value):
        raise ValueError("Choose a preset, transparent, or #RRGGBB")
    return tuple(int(value[i:i + 2], 16) for i in (1, 3, 5))


def composite(rgb, alpha, background):
    rgb = np.asarray(rgb)
    alpha = normalized_alpha(alpha)
    if rgb.dtype != np.uint8 or rgb.shape != (*alpha.shape, 3):
        raise ValueError("RGB and matte must be aligned")
    color = background_color(background)
    if color is None:
        return Image.fromarray(np.dstack((rgb, np.rint(alpha * 255).astype(np.uint8))), "RGBA")
    weight = alpha[..., None]
    pixels = np.rint(rgb * weight + np.asarray(color) * (1 - weight)).astype(np.uint8)
    return Image.fromarray(pixels)


def validate_background(image, alpha, background):
    pixels = np.asarray(image)
    alpha = normalized_alpha(alpha)
    color = background_color(background)
    if pixels.shape[:2] != alpha.shape:
        raise ValueError("Image and matte must be aligned")
    if color is None:
        return pixels.ndim == 3 and pixels.shape[2] == 4 and np.array_equal(
            pixels[..., 3], np.rint(alpha * 255).astype(np.uint8))
    # An opacity this small changes any 8-bit channel by less than half a code.
    # The requested solid background must still match exactly at those pixels.
    clear = alpha <= 128 / 65535
    return (pixels.ndim == 3 and pixels.shape[2] == 3 and np.count_nonzero(clear) >= 8
            and bool(np.all(pixels[clear] == color)))


def framing_plan(alpha, eyes, face_height, source_scale, *, size=SIZE, headroom=None, chest=1.0,
                 reviewed_head_bottom=None):
    """Fit the connected head envelope, with bounded centering and upper-chest framing."""
    alpha = normalized_alpha(alpha)
    height, width = alpha.shape
    x, y = map(float, eyes)
    if (not all(map(math.isfinite, (x, y, face_height, source_scale))) or source_scale <= 0
            or not (0 <= x < width and 0 <= y < height and 0 < face_height <= height)):
        raise ValueError("Invalid face geometry or source scale")
    # A resized try-on cannot increase the detail available in the original face.
    effective_face_height = float(face_height * min(source_scale, 1.0))
    required_face_height = .5 * size[1] / 1.5
    _, labels = cv2.connectedComponents((alpha >= .35).astype(np.uint8), connectivity=8)
    anchor = labels[min(height - 1, round(y + .15 * face_height)), min(width - 1, round(x))]
    if not anchor:
        return {"status": "review_required", "reason": "no_face_connected_foreground"}
    # The lower cutoff limits shoulder interference. It is not a ribbon classifier.
    cutoff = min(height, math.ceil(y + .65 * face_height))
    if reviewed_head_bottom is not None:
        if not y < reviewed_head_bottom <= cutoff:
            raise ValueError("Invalid reviewed lower head boundary")
        cutoff = reviewed_head_bottom
    rows, columns = np.where(labels[:cutoff] == anchor)
    if not len(rows):
        return {"status": "review_required", "reason": "no_head_envelope"}
    crown, xmin, xmax = int(rows.min()), int(columns.min()), int(columns.max())
    envelope = [xmin, crown, xmax + 1, cutoff]
    reasons = []
    if effective_face_height < required_face_height:
        reasons.append("insufficient_source_face_resolution")
    if crown == 0 or xmin == 0 or xmax == width - 1:
        reasons.append("head_envelope_reaches_input_edge")

    natural = round(face_height * (1 + chest))
    for h in range(natural, math.ceil(natural * 1.26) + 1):
        w = round(h * size[0] / size[1])
        if w > width:
            break
        margin = max(2, round(.022 * w))
        low_x = max(0, xmax + margin + 1 - w, math.ceil(x - .57 * w))
        high_x = min(width - w, xmin - margin, math.floor(x - .43 * w))
        low_y = max(-math.floor(.12 * h), math.ceil(y - .45 * h), cutoff - h)
        high_y = min(height - h, math.floor(y - .33 * h), crown - math.ceil(.038 * h))
        if low_x > high_x or low_y > high_y:
            continue
        left = min(max(round(x - w / 2), low_x), high_x)
        target_top = round(y - .4 * h) if headroom is None else round(crown - headroom * h)
        top = min(max(target_top, low_y), high_y)
        if top < 0 and np.any(alpha[0] >= .35):
            continue
        return {"status": "review_required" if reasons else "framing_pass",
                "reasons": reasons, "crop_box": [left, top, left + w, top + h],
                "head_envelope": envelope, "effective_source_face_height_px": effective_face_height,
                "forehead_margin_px": crown - top, "lower_accessory_extent_verified": cutoff == height}
    return {"status": "review_required", "reasons": reasons + ["incompatible_headroom_or_centering"],
            "head_envelope": envelope, "effective_source_face_height_px": effective_face_height}


def render_passport(master, box, background="white", *, size=SIZE):
    left, top, right, bottom = box
    if top < 0:
        color = background_color(background)
        if master.mode == "RGBA":
            fill = (0, 0, 0, 0) if color is None else (*color, 255)
        else:
            if color is None:
                raise ValueError("Transparent framing requires a straight-alpha RGBA image")
            fill = color
        canvas = Image.new(master.mode, (master.width, master.height - top), fill)
        canvas.paste(master, (0, -top))
        master = canvas.crop((left, 0, right, bottom - top))
    else:
        master = master.crop(box)
    return master.resize(size, Image.Resampling.LANCZOS)
