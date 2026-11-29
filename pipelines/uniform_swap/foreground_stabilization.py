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
