"""Isolated source/target neck overlap and foreground compositing experiments."""

import cv2
import numpy as np


def align_skin_overlap(source, target, fallback, underlay, source_alpha, face, neck, scale):
    """Estimate low-frequency colour differences from shared visible skin."""
    overlap = neck & ~face & (source_alpha >= 225) & (underlay >= 225)
    transition = np.zeros(underlay.shape, np.uint8)
    correction = np.zeros(source.shape, np.float32)
    if np.count_nonzero(overlap) < 16:
        return fallback, source_alpha, overlap, transition, correction

    sigma = max(2.0, scale * 0.075)
    weights = cv2.GaussianBlur(overlap.astype(np.float32), (0, 0), sigma)
    delta = (source.astype(np.float32) - target.astype(np.float32)) * overlap[:, :, None]
    observed = (underlay > 0) & (weights >= 0.02)
    local = cv2.GaussianBlur(delta, (0, 0), sigma)
    correction[observed] = np.clip(local[observed] / weights[observed, None], -32, 32)
    adjusted = fallback.copy()
    adjusted[observed] = np.rint(
        target[observed].astype(np.float32) + correction[observed]
    ).clip(0, 255).astype(np.uint8)

    # Fade source only into opaque target with locally observed correspondence.
    width = max(2.0, scale * 0.075)
    source_depth = cv2.distanceTransform((source_alpha > 0).astype(np.uint8), cv2.DIST_L2, 5)
    support_depth = cv2.distanceTransform((observed & (underlay == 255)).astype(np.uint8), cv2.DIST_L2, 5)
    amount = (1 - np.clip(source_depth / width, 0, 1)) * np.clip(support_depth / width, 0, 1)
    transition[overlap] = np.rint(amount[overlap] * source_alpha[overlap]).astype(np.uint8)
    return adjusted, source_alpha - transition, overlap, transition, correction


def match_opaque_source_contact(skin_alpha, hair_alpha, matte, skin, hair):
    """Close attenuation only where both feathered layers share opaque source RGB."""
    overlap = (skin_alpha > 0) & (skin_alpha < 255) & (hair_alpha > 0)
    contact = overlap & (matte == 255) & (skin | hair)
    result = hair_alpha.copy()
    # With identical source RGB in both layers, full upper alpha restores
    # original source RGB at the semantically supported internal contact.
    result[contact] = 255
    return result, contact


def compose_foreground(layers, background):
    """Composite bottom to top and flatten exactly once."""
    shape = layers[0][1].shape
    premultiplied = np.zeros((*shape, 3), np.float32)
    alpha = np.zeros(shape, np.float32)
    for rgb, alpha_u8 in layers:
        opacity = alpha_u8.astype(np.float32) / 255
        premultiplied = rgb * opacity[:, :, None] + premultiplied * (1 - opacity[:, :, None])
        alpha = opacity + alpha * (1 - opacity)
    straight = np.divide(premultiplied, alpha[:, :, None],
                         out=np.zeros_like(premultiplied), where=alpha[:, :, None] > 0)
    flattened = premultiplied + background * (1 - alpha[:, :, None])
    return tuple(np.rint(array).clip(0, 255).astype(np.uint8)
                 for array in (flattened, straight, 255 * alpha))


def recover_supported_head_neck_holes(
    foreground_rgb,
    subject_alpha,
    source_rgb,
    source_matte,
    head_neck_mask,
    original_garment_mask,
    source_background,
    background_confidence,
    chin_y,
    face_height,
    face_center_x,
    face_width,
):
    """Recover enclosed head/neck alpha gaps supported by the source portrait.

    Parser masks can leave small internal gaps between hair, face and neck even
    when the source person matte clearly contains the original subject. Fill
    only enclosed gaps near the head/neck mask, and never copy source garment
    or confidently identified source-background pixels into the replacement.
    """
    if subject_alpha.ndim != 2 or foreground_rgb.shape[:2] != subject_alpha.shape:
        return foreground_rgb, subject_alpha, 0
    if source_rgb.shape != foreground_rgb.shape or source_matte.shape != subject_alpha.shape:
        return foreground_rgb, subject_alpha, 0
    if head_neck_mask.shape != subject_alpha.shape:
        return foreground_rgb, subject_alpha, 0

    h, w = subject_alpha.shape
    if h == 0 or w == 0 or face_height <= 0 or face_width <= 0:
        return foreground_rgb, subject_alpha, 0

    fg = (subject_alpha > 30).astype(np.uint8)
    contours, hierarchy = cv2.findContours(fg, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return foreground_rgb, subject_alpha, 0

    head_neck = np.asarray(head_neck_mask, dtype=bool)
    distance_to_identity = cv2.distanceTransform(
        (~head_neck).astype(np.uint8), cv2.DIST_L2, 5
    )
    radius = max(4.0, min(48.0, 0.10 * float(face_height)))
    supported_zone = distance_to_identity <= radius
    ys = np.arange(h)[:, None]
    xs = np.arange(w)[None, :]
    supported_zone &= ys <= int(chin_y + 0.42 * face_height)
    supported_zone &= np.abs(xs - float(face_center_x)) <= 0.85 * float(face_width)

    source_person = np.asarray(source_matte) > 200
    if original_garment_mask is None:
        source_clothing = np.zeros((h, w), dtype=bool)
    else:
        source_clothing = np.asarray(original_garment_mask, dtype=bool)
        if source_clothing.shape != subject_alpha.shape:
            source_clothing = np.zeros((h, w), dtype=bool)

    source_not_background = np.ones((h, w), dtype=bool)
    if source_background is not None and float(background_confidence) >= 0.40:
        bg = np.asarray(source_background, dtype=np.float32).reshape(1, 1, 3)
        source_not_background = np.max(
            np.abs(source_rgb.astype(np.float32) - bg), axis=2
        ) >= 45.0

    recoverable = np.zeros((h, w), dtype=bool)
    for i, contour in enumerate(contours):
        if hierarchy[0, i, 3] == -1 or cv2.contourArea(contour) <= 150:
            continue
        x, y, bw, bh = cv2.boundingRect(contour)
        # Avoid considering holes far outside the anatomical corridor.
        if y > int(chin_y + 0.42 * face_height):
            continue
        if abs((x + 0.5 * bw) - face_center_x) > 0.85 * face_width:
            continue
        hole = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(hole, contours, i, 1, thickness=cv2.FILLED)
        recoverable |= (
            (hole > 0) & supported_zone & source_person & ~source_clothing
            & source_not_background
        )

    count = int(np.count_nonzero(recoverable))
    if count:
        foreground_rgb[recoverable] = source_rgb[recoverable]
        subject_alpha[recoverable] = np.maximum(
            subject_alpha[recoverable], np.asarray(source_matte)[recoverable]
        )
    return foreground_rgb, subject_alpha, count
