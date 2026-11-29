"""Evidence-bounded repairs for the opt-in V13.3.14 compositor."""
import cv2
import numpy as np

from .ontology_registry import BISENET_CLOTH, SCHP_CLOTHING_CLASSES

_NEIGHBOR = np.ones((3, 3), np.uint8)


def classified_source_garment(schp, bisenet, replaceable, head_neck, accessories):
    """Require independent garment claims; leave contested accessory ownership alone."""
    return (
        np.isin(schp, tuple(SCHP_CLOTHING_CLASSES))
        & np.isin(bisenet, tuple(BISENET_CLOTH))
        & replaceable & ~head_neck & ~accessories
    )


def supported_garment_transfer(cloth, joint_alpha, target_garment_alpha):
    """Preserve coverage where source cloth has no sufficiently opaque replacement."""
    claimed = cloth & (joint_alpha > 0)
    replaced = claimed & (target_garment_alpha >= 225)
    return replaced, claimed & ~replaced


def supported_neckline(source, target, source_skin, source_chin, target_skin,
                       target_fabric, target_matte, source_hair, valid):
    """Return coverage only for observed registered skin connected to both layers."""
    rows = np.arange(source.shape[0])[:, None]
    skin = target_skin & valid & (rows >= source_chin) & ~target_fabric & (target_matte >= 225)
    anchor = skin & source_skin
    fabric_border = cv2.dilate(target_fabric.astype(np.uint8), _NEIGHBOR) > 0
    _, components = cv2.connectedComponents(skin.astype(np.uint8), connectivity=8)
    joined = np.intersect1d(components[anchor], components[skin & fabric_border])
    coverage = np.zeros(skin.shape, np.uint8)
    plate = target.copy()
    for index in joined:
        component = components == index
        overlap = component & anchor
        if np.count_nonzero(overlap) < 16:
            continue
        deltas = source[overlap].astype(np.float32) - target[overlap].astype(np.float32)
        shift = np.median(deltas, axis=0)
        if np.max(np.abs(shift)) > 32:
            continue
        # Underlay over the source alpha's feathered edge as well as the gap.
        eligible = component & ~source_hair
        coverage[eligible] = target_matte[eligible]
        plate[eligible] = np.rint(target[eligible].astype(np.float32) + shift).clip(0, 255).astype(np.uint8)
    return plate, coverage
