"""Source-first garment transfer, isolated from the default compositor."""

import cv2
import numpy as np

from .foreground_stabilization import compose_foreground
from .ownership_stabilization import supported_neckline
from .ontology_registry import BISENET_CLOTH, BISENET_HAIR, SCHP_CLOTHING_CLASSES, SCHP_HAIR


def separated_garment_fragments(accessory, hair, schp, bisenet, face_height):
    """Require an entire candidate to continue into cloth without hair attachment."""
    cloth = np.isin(schp, tuple(SCHP_CLOTHING_CLASSES)) & np.isin(bisenet, tuple(BISENET_CLOTH))
    hair_evidence = hair | np.isin(schp, tuple(SCHP_HAIR)) | np.isin(bisenet, tuple(BISENET_HAIR))
    radius = max(1, round(face_height * .006))
    footprint = np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)
    count, labels = cv2.connectedComponents(accessory.astype(np.uint8), connectivity=8)
    fragments = np.zeros_like(accessory)
    for label in range(1, count):
        component = labels == label
        if np.any(component & ~cloth):
            continue
        neighbourhood = cv2.dilate(component.astype(np.uint8), footprint) > 0
        if np.any(neighbourhood & hair_evidence) or not np.any(neighbourhood & cloth & ~accessory):
            continue
        fragments[component] = True
    return fragments

def fit_collar(target, fabric, neck, matte, valid, source_neck, chin, face_height):
    """Fit neckline centre and width locally, using whichever paired rows exist."""
    height = neck.shape[0]
    samples = []
    for row in range(max(0, chin), min(height, chin + round(face_height * .35))):
        source_x = np.flatnonzero(source_neck[row])
        target_x = np.flatnonzero(neck[row] & (matte[row] >= 225) & valid[row])
        if min(source_x.size, target_x.size) < face_height * .12:
            continue
        if source_x[-1] - source_x[0] + 1 != source_x.size:
            continue
        if target_x[-1] - target_x[0] + 1 != target_x.size:
            continue
        samples.append((np.mean(source_x), np.mean(target_x), source_x.size / target_x.size))
    if len(samples) < max(4, round(face_height * .06)):
        return (target, fabric, neck, matte, valid), {"paired_rows": len(samples), "applied": False}
    source_center, target_center, width_ratio = np.median(samples, axis=0)
    shift = float(np.clip(source_center - target_center, -face_height * .06, face_height * .06))
    ratio = float(np.clip(width_ratio, .94, 1.06))
    y, x = np.indices(neck.shape, dtype=np.float32)
    # Taper smoothly into unchanged fabric outside the collar neighbourhood.
    radial = ((x - target_center) / (face_height * .8)) ** 2 + ((y - chin - .22 * face_height) / (.72 * face_height)) ** 2
    weight = np.clip(1 - radial, 0, 1) ** 2
    map_x = (x + weight * ((x - target_center - shift) / ratio + target_center - x)).astype(np.float32)

    def remap(array, interpolation):
        mapped = cv2.remap(array.astype(np.uint8) if array.dtype == bool else array,
                           map_x, y, interpolation)
        return mapped.astype(bool) if array.dtype == bool else mapped

    planes = (remap(target, cv2.INTER_LINEAR), remap(fabric, cv2.INTER_NEAREST),
              remap(neck, cv2.INTER_NEAREST), remap(matte, cv2.INTER_LINEAR),
              remap(valid, cv2.INTER_NEAREST))
    return planes, {"paired_rows": len(samples), "applied": True, "shift_px": shift,
                    "width_ratio": ratio, "unbounded_width_ratio": float(width_ratio)}


def transfer(source, target, source_matte, face, neck, hair, accessory, fabric,
             target_neck, target_matte, valid, chin, face_height, background,
             *, adaptive=False, source_background=None, source_labels=None):
    geometry = {"applied": False}
    if adaptive:
        (target, fabric, target_neck, target_matte, valid), geometry = fit_collar(
            target, fabric, target_neck, target_matte, valid, neck, chin, face_height,
        )
    fabric_alpha = np.where(valid, fabric, 0).astype(np.uint8)
    fragments = np.zeros_like(accessory)
    if adaptive and source_labels is not None:
        fragments = separated_garment_fragments(accessory, hair, *source_labels, face_height)
    accessory = accessory & ~fragments
    fixed = face | hair | accessory
    visible_neck = neck & ((fabric_alpha < 225) | face)
    owned = fixed | visible_neck
    source_alpha = np.where(owned, source_matte, 0).astype(np.uint8)

    face_interior = cv2.erode(face.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    source_alpha[face_interior & (source_matte >= 225)] = 255
    source_rgb = source.copy()
    if source_background is not None:
        # Unmix the measured old backdrop only on genuine translucent hair.
        edge = hair & ~face & ~neck & ~accessory & (source_alpha >= 40) & (source_alpha < 250)
        opacity = source_alpha[edge, None].astype(np.float32) / 255
        rgb = (source[edge] - (1 - opacity) * source_background) / opacity
        source_rgb[edge] = np.rint(rgb).clip(0, 255).astype(np.uint8)

    overlap = visible_neck & target_neck & (target_matte >= 225) & valid
    exposed = target_neck & ~(owned | (fabric_alpha > 0)) & valid
    target_skin_alpha = np.zeros(neck.shape, np.uint8)
    target_rgb = target
    transition = np.zeros(neck.shape, np.uint8)
    if adaptive and geometry["applied"]:
        target_rgb, support = supported_neckline(
            source, target, visible_neck, chin - round(face_height * .15), target_neck,
            fabric_alpha > 0, target_matte, fixed, valid,
        )
        target_skin_alpha[exposed] = support[exposed]
        # Crossfade RGB on observed skin with a connected replacement on the
        # other side. Source opacity is independent of this RGB interpolation.
        joint = overlap & ~fixed & (support >= 225) & (source_alpha >= 225)
        depth = cv2.distanceTransform(visible_neck.astype(np.uint8), cv2.DIST_L2, 5)
        near_replacement = cv2.dilate((target_skin_alpha > 0).astype(np.uint8),
                                      np.ones((5, 5), np.uint8)) > 0
        boundary = joint & near_replacement
        weight = np.clip(1 - depth / max(3.0, face_height * .05), 0, .75)
        transition[boundary] = np.rint(255 * weight[boundary]).astype(np.uint8)
        source_rgb[boundary] = np.rint(
            source_rgb[boundary] * (1 - weight[boundary, None])
            + target_rgb[boundary] * weight[boundary, None]
        ).astype(np.uint8)
    # Extend the face-interior opacity guarantee to every protected label.
    # BiRefNet's matte saturates at 254, not 255, so without this the compositor
    # mixes ~0.4% of the garment plate into the scalp, braid, bow and earrings
    # and nothing protected is ever bit-identical. Erosion keeps fine hair
    # boundaries and uncertain accessory edges on their measured alpha, and the
    # fabric neighbourhood and the neck crossfade band are excluded so the
    # authorised collar transitions are preserved exactly as before.
    protected_interior = cv2.erode(owned.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    near_fabric = cv2.dilate((fabric_alpha > 0).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    protected_interior &= ~near_fabric & (transition == 0)
    source_alpha[(face_interior | protected_interior) & (source_matte >= 225)] = 255

    plate_rgb = np.where((target_skin_alpha > 0)[..., None], target_rgb, target)
    plate_alpha = np.maximum(target_skin_alpha, fabric_alpha)
    flat, rgb, alpha = compose_foreground(((plate_rgb, plate_alpha), (source_rgb, source_alpha)), background)
    return dict(flat=flat, rgb=rgb, alpha=alpha, protected=owned, visible_neck=visible_neck,
                protected_interior=protected_interior,
                exposed=exposed, overlap=overlap, target_skin_alpha=target_skin_alpha,
                fabric=fabric_alpha, registered=target, geometry=geometry, transition=transition,
                garment_fragments=fragments,
                collar=target_neck & (cv2.dilate((fabric_alpha > 0).astype(np.uint8),
                                                 np.ones((3, 3), np.uint8)) > 0))
