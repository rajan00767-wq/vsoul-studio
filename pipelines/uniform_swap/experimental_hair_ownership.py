"""Opt-in V13.3.13 hair ownership experiment using existing semantic evidence."""
from dataclasses import dataclass

import cv2
import numpy as np

from pipelines.uniform_swap.ontology_registry import SCHP_CLOTHING_CLASSES

_KERNEL = np.ones((5, 5), np.uint8)


@dataclass
class Ownership:
    hair: np.ndarray
    accessory: np.ndarray
    reject_skin: np.ndarray
    garment: np.ndarray
    uncertain: np.ndarray
    hold_source: np.ndarray | None = None


def _near(mask, kernel=_KERNEL):
    return cv2.dilate(mask.astype(np.uint8), kernel).astype(bool)


def _distance(mask):
    return cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5)


def _appearance(lab, seeds):
    """Robust per-source distribution fitted on semantic interior pixels."""
    samples = lab[seeds][::4]
    if not len(samples):
        return np.full(lab.shape[:2], np.inf, np.float32)
    low, centre, high = np.percentile(samples, [10, 50, 90], axis=0)
    spread = np.maximum((high - low) / 2, [12, 4, 4])
    return np.sqrt(np.sum(np.square((lab - centre) / spread), axis=2))


def _garment_continuation(lab, garment_seed):
    """Compare local colour to nearby confirmed garment, with spatial falloff."""
    if not garment_seed.any():
        return np.zeros(garment_seed.shape, bool)
    distance, index = cv2.distanceTransformWithLabels(
        (~garment_seed).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    palette = np.zeros((int(index.max()) + 1, 3), np.float32)
    palette[index[garment_seed]] = lab[garment_seed]
    difference = np.linalg.norm(lab - palette[index], axis=2)
    return (distance + difference * .16 <= 6)


def _repeats_on_garment(rgb, region, origin, outside_cloth):
    """Require the same spatial pattern at two displacements on the garment."""
    y, x = np.nonzero(region)
    if len(y) < 40:
        return False
    step = max(1, len(y) // 1024)
    y, x = y[::step] + origin[0], x[::step] + origin[1]
    colours = rgb[y, x].astype(np.int16)
    if np.max(np.std(colours, axis=0)) < 10:
        return False
    height, width = outside_cloth.shape
    repetitions = 0
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        last_match = -6
        for shift in range(6, 43):
            if shift - last_match < 6:
                continue
            yy, xx = y + shift * dy, x + shift * dx
            if yy.min() < 0 or yy.max() >= height or xx.min() < 0 or xx.max() >= width:
                continue
            known = outside_cloth[yy, xx]
            matches = np.abs(rgb[yy, xx].astype(np.int16) - colours).max(axis=1) <= 12
            if np.mean(known & matches) >= .85:
                repetitions += 1
                last_match = shift
                if repetitions == 2:
                    return True
    return False


def _garment_components(rgb, accessory, consensus_cloth, outside_cloth, garment_connected):
    """Reject proposals that are continuous pieces of unanimously labelled fabric."""
    _, labels, stats, _ = cv2.connectedComponentsWithStats(
        accessory.astype(np.uint8), connectivity=8)
    rejected = np.zeros_like(accessory)
    for index, (x, y, width, height, _) in enumerate(stats[1:], start=1):
        roi = np.s_[y:y + height, x:x + width]
        region = labels[roi] == index
        if not np.all(consensus_cloth[roi][region]):
            continue
        interior = cv2.erode(region.astype(np.uint8), _KERNEL,
                             borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
        rim = region & ~interior
        if (np.mean(garment_connected[roi][rim]) > .5
                or _repeats_on_garment(rgb, region, (y, x), outside_cloth)):
            rejected[roi] |= region
    return rejected


def resolve_hair_ownership(rgb, *, hair, accessory, legacy_accessory, schp, bisenet,
                           matte, head_neck, face, garment_alpha, mode,
                           safeguard_transfer=False, recover_accessory=False):
    """Resolve only contested pixels and keep the protected facial core invariant."""
    if mode not in {"B", "C", "D"}:
        raise ValueError(f"Unknown ownership ablation arm {mode!r}")
    subject = matte > 20
    schp_hair, bis_hair = schp == 2, bisenet == 17
    schp_cloth = np.isin(schp, tuple(SCHP_CLOTHING_CLASSES))
    bis_cloth = bisenet == 16
    cloth_vote = schp_cloth | bis_cloth
    joint = hair | accessory
    core = schp_hair & bis_hair & hair & ~cloth_vote & ~head_neck
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    hair_distance = _appearance(lab, core)
    skin_distance = _appearance(lab, head_neck)
    skin_semantic = (bisenet == 1) | (bisenet == 14) | (schp == 13)
    near_skin = _distance(head_neck) <= 32
    skin_conflict = (
        joint & ~face & (garment_alpha >= 128) & (skin_distance < 2.4)
        & (skin_distance + .7 < hair_distance) & ~core
        & (skin_semantic | near_skin)
    )
    # The outside garment is the only garment seed. Patterned accessory interiors
    # never become garment solely because the semantic parser calls them cloth.
    outside_cloth = schp_cloth & subject & ~joint & ~head_neck
    garment_connected = _garment_continuation(cv2.GaussianBlur(lab, (5, 5), 0), outside_cloth)
    rim = hair & ~cv2.erode(hair.astype(np.uint8), _KERNEL).astype(bool)
    contested = joint & ((cloth_vote & (_near(outside_cloth) | ~schp_hair))
                         | accessory | legacy_accessory | skin_conflict)
    hair_like = (hair_distance <= 3.2) | (schp_hair & bis_hair)
    local_drop = (rim & contested & ~hair_like & garment_connected & ~face
                  & ~accessory & ~legacy_accessory)
    if mode == "B":
        return Ownership(hair & ~local_drop, accessory.copy(), np.zeros_like(hair),
                         local_drop, contested & ~local_drop)

    # Established hair wins over accessory claims. Maintain a narrow attachment
    # zone and use prior independently proposed ribbons for ownership transfer.
    hair_wins = hair_like & (schp_hair | bis_hair) & ~skin_conflict
    nonhair = contested & ~hair_wins & ~skin_conflict & ~face
    garment_proposal = _garment_components(
        rgb, accessory, schp_cloth & bis_cloth, outside_cloth, garment_connected)
    garment_wins = nonhair & ((cloth_vote & garment_connected & ~(accessory & legacy_accessory))
                             | garment_proposal)
    accessory_support = accessory | _near(accessory, np.ones((15, 15), np.uint8))
    ribbon = nonhair & ~garment_wins & (accessory | (hair & legacy_accessory & accessory_support))
    corrected_accessory = (accessory & ~contested) | ribbon | (accessory & face)
    corrected_hair = hair & ~(skin_conflict | garment_wins | ribbon)
    if mode == "D":
        corrected_hair &= ~local_drop
    # A narrow, consensual semantic rim can recover true braid pixels omitted
    # by component filtering without synthesizing a bridge through a gap.
    consensus_rim = subject & ~joint & _near(corrected_hair) & schp_hair & bis_hair & ~head_neck
    corrected_hair |= consensus_rim
    uncertain = contested & ~(hair_wins | skin_conflict | garment_wins | ribbon)
    result = Ownership(corrected_hair, corrected_accessory, skin_conflict,
                       garment_wins, uncertain)
    if mode == "D" and (safeguard_transfer or recover_accessory):
        return _stabilize_joint(
            result, lab=lab, hair=hair, accessory=accessory,
            legacy_accessory=legacy_accessory, core=core, hair_like=hair_like,
            hard_skin=skin_semantic & head_neck, garment_proposal=garment_proposal,
            outside_cloth=outside_cloth, subject=subject, face=face,
            near_skin=near_skin, skin_like=skin_distance < 2.4,
            supported_cloth=schp_cloth & bis_cloth & garment_connected,
            safeguard_transfer=safeguard_transfer, recover_accessory=recover_accessory)
    return result


def _competitive_paths(feature, accessory_seed, garment_seed, allowed):
    """Bounded four-neighbour geodesics with image-edge costs."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra

    count = int(allowed.sum())
    nodes = np.full(allowed.shape, -1, np.int32)
    nodes[allowed] = np.arange(count, dtype=np.int32)
    vertical = allowed[1:] & allowed[:-1]
    horizontal = allowed[:, 1:] & allowed[:, :-1]
    start = np.concatenate((nodes[1:][vertical], nodes[:, 1:][horizontal]))
    end = np.concatenate((nodes[:-1][vertical], nodes[:, :-1][horizontal]))
    v_cost = np.linalg.norm(feature[1:][vertical] - feature[:-1][vertical], axis=1)
    h_cost = np.linalg.norm(feature[:, 1:][horizontal] - feature[:, :-1][horizontal], axis=1)
    costs = 1 + np.concatenate((v_cost, h_cost)) * .09
    graph = coo_matrix((costs, (start, end)), shape=(count, count)).tocsr()
    fields = []
    for seed in (accessory_seed, garment_seed):
        distance = np.full(allowed.shape, np.inf, np.float32)
        if np.any(seed & allowed):
            distance[allowed] = dijkstra(
                graph, directed=False, indices=nodes[seed & allowed], limit=42, min_only=True)
        fields.append(distance)
    return fields


def _stabilize_joint(result, *, lab, hair, accessory, legacy_accessory, core,
                     hair_like, hard_skin, garment_proposal, outside_cloth,
                     subject, face, near_skin, skin_like, supported_cloth,
                     safeguard_transfer, recover_accessory):
    source_support = hair | accessory
    contested = source_support & subject & ~core & ~hard_skin & ~face
    seed = accessory & result.accessory & ~hair_like & contested
    if not seed.any():
        # Cross-layer transfers still require independent evidence when no
        # reliable accessory seed can be established.
        transfer = result.accessory & ~accessory & ~face if safeguard_transfer else np.zeros_like(hair)
        return Ownership(result.hair, result.accessory & ~transfer, result.reject_skin,
                         result.garment, result.uncertain | transfer)

    neighbourhood = _near(seed, np.ones((45, 45), np.uint8))
    domain = neighbourhood & subject & ~core & ~hard_skin & ~face
    y, x = np.nonzero(domain)
    box = np.s_[y.min():y.max() + 1, x.min():x.max() + 1]
    patch = lab[box]
    # Crossing a fold or garment seam costs both the direct colour edge and
    # its surrounding texture, while a source-supported thin strand stays put.
    smooth = cv2.GaussianBlur(patch, (5, 5), 0)
    texture = np.linalg.norm(patch - smooth, axis=2)
    feature = np.dstack((patch * .65, smooth * .35, texture * .35))
    # A hole surrounded by pre-existing source support is not automatically a
    # garment seed. Recovery still requires foreground RGB connected to ribbon,
    # with no semantic hair or source-adaptive skin evidence.
    exterior = (~source_support[box]).astype(np.uint8)
    padded = cv2.copyMakeBorder(exterior, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=1)
    cv2.floodFill(padded, None, (0, 0), 2, flags=8)
    enclosed = (padded[1:-1, 1:-1] == 1) & domain[box]
    garment_seed = ((outside_cloth | garment_proposal) & domain)[box] & ~enclosed
    da, dg = _competitive_paths(feature, seed[box], garment_seed, domain[box])
    ribbon_support = np.zeros_like(hair)
    firm_garment = garment_proposal.copy()
    ribbon_support[box] = (da < 34) & (da + 4 < dg)
    firm_garment[box] |= (dg < 12) & (dg + 7 < da) & supported_cloth[box]
    firm_garment &= contested

    transfer = result.accessory & ~accessory & ~face
    blocked = transfer & ~ribbon_support if safeguard_transfer else np.zeros_like(hair)
    if safeguard_transfer:
        blocked |= garment_proposal & contested
    eligible = contested.copy()
    eligible[box] |= enclosed & ~skin_like[box]
    recovery = (eligible & ribbon_support & ~firm_garment & ~hair_like
                & ~(result.reject_skin & near_skin))
    if not recover_accessory:
        recovery.fill(False)
    new_accessory = (result.accessory & ~blocked) | recovery
    new_hair = result.hair & ~(blocked | recovery)
    garment = (result.garment & ~recovery) | (blocked & firm_garment)
    reject_skin = result.reject_skin & ~recovery
    uncertain = (result.uncertain | blocked) & ~(garment | new_accessory | reject_skin)
    # Keep pre-existing alpha where a disputed boundary touches an independently
    # accepted accessory. This leaves the owner uncertain without turning a
    # thin undecided edge into a fabricated hole.
    hold_source = blocked & uncertain & legacy_accessory
    return Ownership(new_hair, new_accessory, reject_skin, garment, uncertain, hold_source)


def identity_alpha(mask, matte, head_neck):
    """Use the same joint-alpha construction as the H compositor."""
    mask = mask & ~head_neck
    alpha = np.where(mask & (matte > 20), matte, 0).astype(np.float32)
    alpha = cv2.GaussianBlur(alpha, (3, 3), .8).astype(np.uint8)
    interior = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    alpha[interior] = np.maximum(alpha[interior], matte[interior])
    return alpha


def apply_ownership_alpha(ownership, matte, head_neck, baseline_mask,
                          baseline_joint, baseline_skin, *, mode, block_garment_skin=False):
    """Apply ownership before coverage and block rejected skin in both layers."""
    joint_mask = ownership.hair | ownership.accessory
    joint = identity_alpha(joint_mask, matte, head_neck)
    skin = baseline_skin.copy()
    if mode == "D":
        blur_support = np.ones((3, 3), np.uint8)
        unchanged = ~_near(joint_mask != baseline_mask, blur_support)
        joint[unchanged] = baseline_joint[unchanged]
        if ownership.hold_source is not None:
            hold = ownership.hold_source
            joint[hold] = baseline_joint[hold]
        joint[ownership.garment] = 0
    if block_garment_skin:
        skin[ownership.garment] = 0
    joint[ownership.reject_skin] = 0
    skin[ownership.reject_skin] = 0
    return skin, joint
