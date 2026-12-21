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


def observed_fabric_support(cloth, matte, protected, face_width):
    """Recover detector gaps only where the decoder actually contains foreground."""
    radius = max(1, round(float(face_width) * .035))
    span = 2 * radius + 1
    horizontal = cv2.morphologyEx(cloth.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((1, span), np.uint8))
    vertical = cv2.morphologyEx(cloth.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((span, 1), np.uint8))
    recovered = (horizontal.astype(bool) | vertical.astype(bool)) & (matte >= 225) & ~protected & ~cloth
    return cloth | recovered, int(recovered.sum())


def reconcile_enclosed_decoder_foreground(
    decoder_rgb, decoder_matte, garment_alpha, lower_alpha, skin_alpha, hair_alpha,
    protected, source_neck, source_rgb, source_matte, chin_y, face_height,
):
    """Recover observed decoder samples in enclosed, confidently owned gaps."""
    coverage = np.maximum.reduce((lower_alpha, skin_alpha, hair_alpha))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(
        (coverage < 128).astype(np.uint8), connectivity=8,
    )
    height, width = coverage.shape
    rgb = cv2.cvtColor(decoder_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    skin_rgb = cv2.cvtColor(source_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    garment = garment_alpha >= 128
    recovered = np.zeros_like(coverage, dtype=bool)
    counts = {"garment": 0, "neck": 0, "ambiguous": 0}
    for index, (x, y, w, h, area) in enumerate(stats[1:], start=1):
        if x == 0 or y == 0 or x + w == width or y + h == height:
            continue
        if y < chin_y - 0.03 * face_height or area > 0.05 * face_height ** 2:
            continue
        gap = labels == index
        component = gap & ~protected
        if not component.any() or np.min(decoder_matte[component]) < 225:
            continue
        large_neckline = area > 0.025 * face_height ** 2
        if large_neckline and (
            y + h > chin_y + .60 * face_height or np.min(source_matte[component]) < 225
        ):
            continue
        border = cv2.dilate(gap.astype(np.uint8), _NEIGHBOR).astype(bool) & ~gap
        fabric = border & garment
        if not fabric.any():
            continue
        fabric_share = np.count_nonzero(fabric) / np.count_nonzero(border)
        samples = rgb[component]
        border_colors = rgb[fabric]
        fabric_color = np.median(border_colors, axis=0)
        # Repeated plaid and placket colours can differ from the median.
        # A second-nearest match requires corroboration by two border samples.
        distances = np.linalg.norm(samples[:, None] - border_colors[None, :], axis=2)
        local_match = np.count_nonzero(distances <= 22, axis=1) >= 2
        fabric_match = (fabric_share >= .48) & (
            local_match | (np.linalg.norm(samples - fabric_color, axis=1) <= 32)
        )
        if fabric_share >= .48 and not fabric_match.all():
            # The immediate border may be a dark placket beside a light
            # plaid repeat. Consult nearby observed fabric for colour only.
            # Require foreground support from both mattes for this extension.
            nearby = cv2.dilate(component.astype(np.uint8), _NEIGHBOR, iterations=4).astype(bool)
            nearby_colors = rgb[nearby & garment & (decoder_matte >= 225)]
            if len(nearby_colors) >= 3:
                closest, _ = cv2.batchDistance(
                    samples.astype(np.float32), nearby_colors.astype(np.float32), cv2.CV_32F, normType=cv2.NORM_L2, K=3,
                )
                fabric_match |= (source_matte[component] >= 225) & (closest[:, -1] <= 24)
        skin_match = np.zeros(len(samples), dtype=bool)
        neck_limit = .60 if large_neckline else .48
        if (large_neckline or not fabric_match.all()) and fabric_share >= .48 and y + h <= chin_y + neck_limit * face_height:
            radius = max(1, round((neck_limit if large_neckline else .28) * face_height))
            corridor = source_neck[max(0, y - radius):y+h+radius, max(0, x-radius):x+w+radius]
            skin = skin_rgb[max(0, y - radius):y+h+radius, max(0, x-radius):x+w+radius][corridor]
            if len(skin) >= 16:
                median = np.median(skin, axis=0)
                skin_match = ((np.abs(samples[:, 0] - median[0]) <= 48)
                              & (np.linalg.norm(samples[:, 1:] - median[1:], axis=1) <= 14))
                if large_neckline and np.mean(skin_match) < .45:
                    continue
                if not large_neckline:
                    skin_match &= ~fabric_match
                fabric_match &= ~skin_match
                if skin_match.any() and fabric_match.any():
                    # A neckline edge can contain a genuine antialiased
                    # transition between the two locally observed materials.
                    axis = median - fabric_color
                    relative = samples - fabric_color
                    fraction = np.clip(relative @ axis / max(1.0, float(axis @ axis)), 0, 1)
                    skin_match |= (~fabric_match & (np.linalg.norm(
                        relative - fraction[:, None] * axis, axis=1,
                    ) <= 16))
        matched = fabric_match | skin_match
        if np.mean(matched) < .8 or (large_neckline and not skin_match.any()):
            counts["ambiguous"] += int(area)
            continue
        recovered[component] = matched
        counts["garment"] += int(fabric_match.sum())
        counts["neck"] += int(skin_match.sum())
        counts["ambiguous"] += int((~matched).sum())
    return recovered, counts


def supported_cloth_fringe(source, source_cloth, joint_alpha, protected, target_alpha):
    """Separate positively identified source cloth from protected hair edges."""
    joint = joint_alpha > 0
    replacement = source_cloth & joint & ~protected
    hair_edge = cv2.distanceTransform(joint.astype(np.uint8), cv2.DIST_L2, 5) <= 3
    # A cloth-colored hair-edge sample has to agree with a nearby labeled
    # cloth sample. Where there is no registered uniform behind it, the
    # confirmed source clothing exposes the background instead.
    radius = 6
    near_cloth = cv2.dilate(source_cloth.astype(np.uint8), np.ones((2 * radius + 1,) * 2, np.uint8))
    fringe = near_cloth.astype(bool) & ~source_cloth & joint & ~protected & (hair_edge | (target_alpha >= 225))
    if not fringe.any():
        return replacement
    y, x = np.where(fringe)
    lab = cv2.cvtColor(source, cv2.COLOR_RGB2LAB).astype(np.int16)
    height, width = joint.shape
    votes = np.zeros(y.size, np.uint8)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dx * dx + dy * dy > radius * radius:
                continue
            ny, nx = np.clip(y + dy, 0, height - 1), np.clip(x + dx, 0, width - 1)
            delta = np.abs(lab[y, x] - lab[ny, nx])
            votes += source_cloth[ny, nx] & (delta[:, 0] <= 18) & (delta[:, 1:].max(axis=1) <= 8)
    replacement[y, x] = votes >= 3
    # Opaque source clothing can contaminate the submitted hair boundary
    # beyond the tight local trace. Withhold only separable garment chroma
    # adjacent to the same labeled garment and away from accessory protection.
    hair_core = joint & ~hair_edge & ~protected & ~source_cloth
    if source_cloth.any() and hair_core.any():
        garment_chroma = np.median(lab[source_cloth, 1:], axis=0)
        hair_chroma = np.median(lab[hair_core, 1:], axis=0)
        separation = np.linalg.norm(garment_chroma - hair_chroma)
        if separation >= 24:
            garment_distance = np.linalg.norm(lab[:, :, 1:] - garment_chroma, axis=2)
            hair_distance = np.linalg.norm(lab[:, :, 1:] - hair_chroma, axis=2)
            cloth_distance = cv2.distanceTransform((~source_cloth).astype(np.uint8), cv2.DIST_L2, 5)
            replacement |= (joint & ~protected & (cloth_distance <= 2 * radius)
                            & (garment_distance <= .40 * separation)
                            & (hair_distance >= .70 * separation))
    return replacement


def remove_cloth_spill_from_hair(source, alpha, hair, cloth, protected):
    """Unmix source garment color from observed braid-edge samples, keeping alpha."""
    kept = hair & (alpha > 0) & ~protected & ~cloth
    if not kept.any() or not cloth.any():
        return source, 0
    distance = cv2.distanceTransform(kept.astype(np.uint8), cv2.DIST_L2, 5)
    lab = cv2.cvtColor(source, cv2.COLOR_RGB2LAB).astype(np.float32)
    garment_chroma = np.median(lab[cloth, 1:], axis=0)
    core = kept & (distance >= 4) & (alpha >= 225)
    if not core.any():
        return source, 0
    hair_chroma = np.median(lab[core, 1:], axis=0)
    separation = np.linalg.norm(garment_chroma - hair_chroma)
    if separation < 24:
        return source, 0
    clean = core & (np.linalg.norm(lab[:, :, 1:] - hair_chroma, axis=2) <= .32 * separation)
    if not clean.any():
        return source, 0
    cloth_distance, cloth_labels = cv2.distanceTransformWithLabels(
        (~cloth).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    hair_distance, hair_labels = cv2.distanceTransformWithLabels(
        (~clean).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    edge = kept & (distance <= 3) & (cloth_distance <= 20) & (hair_distance <= 8)
    if not edge.any():
        return source, 0
    rgb = source.astype(np.float32)
    hair_samples = rgb[clean][hair_labels[edge] - 1]
    cloth_samples = rgb[cloth][cloth_labels[edge] - 1]
    line = cloth_samples - hair_samples
    delta = rgb[edge] - hair_samples
    weight = (line * delta).sum(axis=1) / np.maximum(1, (line * line).sum(axis=1))
    residual = np.linalg.norm(delta - weight[:, None] * line, axis=1)
    qualified = ((weight >= .20) & (weight <= .82) & (residual <= 18)
                 & (np.linalg.norm(line, axis=1) >= 55))
    restored = (rgb[edge] - weight[:, None] * cloth_samples) / np.maximum(.18, 1 - weight[:, None])
    output = source.copy()
    y, x = np.where(edge)
    output[y[qualified], x[qualified]] = np.rint(restored[qualified]).clip(0, 255).astype(np.uint8)
    return output, int(qualified.sum())
