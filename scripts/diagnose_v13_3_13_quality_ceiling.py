"""Offline PA_04 ownership substitution, automatic evidence audit and RGB trace.

Uses frozen processing-space inputs. This script is never an inference caller.
"""
from functools import partial
from hashlib import file_digest
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw

from evaluate_v13_3_13_hair_correction import (
    CROPS, NATIVE, OUT as FROZEN, blend, evaluate, read, save, score,
)
from evaluate_v13_3_13_joint_ownership import OUT as JOINT
from pipelines.uniform_swap.compositor import _apply_complementary_coverage, _blend_straight_rgba
from pipelines.uniform_swap.experimental_hair_ownership import (
    Ownership, _stabilize_joint, apply_ownership_alpha, identity_alpha, resolve_hair_ownership,
)
from pipelines.uniform_swap.ontology_registry import SCHP_CLOTHING_CLASSES

OUT = FROZEN.parent / "quality_ceiling"
EXPORT = FROZEN.parent / "annotation_studio/export"
ROOT = Path(__file__).resolve().parents[1]
write = partial(save, directory=OUT)
ARMS = {
    "R0": "Frozen D",
    "R1": "Frozen Recovery",
    "R2": "DIAGNOSTIC ONLY - human bow",
    "R3": "DIAGNOSTIC ONLY - human hair and bow",
    "R4": "DIAGNOSTIC ONLY - human hair, bow and dress with targeted skin rejection",
}
RGB_TOLERANCE = 8


def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def replay_automatic(cache, recovery):
    """Observe the existing resolver's actual intermediate arrays during replay."""
    captures = {}
    wanted = {
        resolve_hair_ownership.__code__: ("core", "hair_wins", "consensus_rim", "skin_conflict",
                                          "garment_wins", "garment_proposal", "ribbon"),
        _stabilize_joint.__code__: ("ribbon_support", "firm_garment", "recovery"),
    }

    def trace(frame, event, arg):
        keys = wanted.get(frame.f_code)
        if not keys:
            return None
        if event == "return":
            captures.update({key: frame.f_locals[key].copy() for key in keys if key in frame.f_locals})
        return trace

    keys = ("hair", "accessory", "legacy_accessory", "schp", "bisenet",
            "matte", "head_neck", "face", "garment_alpha")
    previous_tracer = sys.gettrace()
    sys.settrace(trace)
    try:
        ownership = resolve_hair_ownership(cache["source"], **{key: cache[key] for key in keys},
                                           mode="D", recover_accessory=recovery)
    finally:
        sys.settrace(previous_tracer)
    pre_skin, pre_joint = apply_ownership_alpha(
        ownership, cache["matte"], cache["head_neck"], cache["hair"] | cache["accessory"],
        cache["joint_alpha"], cache["skin_alpha"], mode="D")
    return ownership, (pre_skin, pre_joint), blend(cache, pre_skin, pre_joint), captures


def replay_layers(cache, garment, skin, joint, *, unmodified_source=False):
    source = cache["source"] if unmodified_source else cache["source_rgb"]
    rgb = np.full_like(source, 211)
    alpha = np.full(skin.shape, 255, np.uint8)
    for plate, weight in ((cache["garment_rgb"], garment), (source, skin), (source, joint)):
        if weight.any():
            rgb, alpha = _blend_straight_rgba(rgb, alpha, plate, weight)
    return rgb


def diagnostic_arm(name, cache, valid, truth, auto_owner, auto_result, auto_pre):
    """Change decisions only inside annotated evaluation and protect frozen face RGB."""
    keep_skin = (truth["exposed_skin"] | cache["head_neck"]) & (cache["garment_alpha"] < 128)
    edit = valid & ~cache["face"] & ~keep_skin
    bow = truth["bow_complete"]
    hair_truth = truth["scalp_hair"] | truth["upper_braid"] | truth["lower_braid"]
    hair = np.where(edit, auto_owner.hair & ~bow if name == "R2" else hair_truth, auto_owner.hair)
    accessory = np.where(edit, bow, auto_owner.accessory)
    oracle_identity = edit & (bow if name == "R2" else bow | hair_truth)
    # Allow annotation-supported positives to override the automatic veto.
    garment = auto_owner.garment & ~oracle_identity
    reject_skin = auto_owner.reject_skin & ~oracle_identity
    dress_reject = np.zeros_like(edit)
    human_skin_reject = np.zeros_like(edit)
    if name == "R4":
        dress_reject = edit & truth["original_dress"]
        # Target only labelled exposed skin inside registered replacement
        # cloth. The visible neckline opening and protected face are exempt.
        human_skin_reject = edit & truth["exposed_skin"] & (cache["garment_alpha"] >= 128)
        garment |= dress_reject
        reject_skin |= human_skin_reject

    ownership = Ownership(hair, accessory, reject_skin, garment,
                          auto_owner.uncertain & ~edit)
    pre_skin, pre_joint = apply_ownership_alpha(
        ownership, cache["matte"], cache["head_neck"], cache["hair"] | cache["accessory"],
        cache["joint_alpha"], cache["skin_alpha"], mode="D", block_garment_skin=name == "R4")
    pre_skin = np.where(edit, pre_skin, auto_pre[0])
    pre_joint = np.where(edit, pre_joint, auto_pre[1])
    effective = _apply_complementary_coverage(cache["garment_alpha"], pre_skin, pre_joint, enabled=True)[:3]
    # Coverage is neighbourhood-dependent. Keep frozen R1 effective alphas
    # outside the edit domain, including ambiguous, unlabelled and face pixels.
    effective = tuple(np.where(edit, new, old) for new, old in zip(effective, auto_result[1:]))
    rgb = replay_layers(cache, *effective)
    assert np.array_equal(rgb[~edit], auto_result[0][~edit])
    if name == "R4":
        assert not (effective[1][human_skin_reject | dress_reject].any()
                    or effective[2][human_skin_reject | dress_reject].any())
    return ownership, (pre_skin, pre_joint), (rgb, *effective), dress_reject, human_skin_reject


def tint(rgb, mask, colour=(255, 38, 61)):
    result = rgb.copy()
    result[mask] = (result[mask] * .35 + np.asarray(colour) * .65).astype(np.uint8)
    return result


def audit_evidence(cache, captures, ownership, valid, truth, components, result, pre):
    bow = valid & truth["bow_complete"]
    rgb, garment, skin, joint = result
    schp, bisenet = cache["schp"], cache["bisenet"]
    signals = {
        "SCHP_hair": schp == 2,
        "SCHP_garment": np.isin(schp, tuple(SCHP_CLOTHING_CLASSES)),
        "SCHP_skin": schp == 13,
        "SCHP_accessory_semantics": np.isin(schp, (1, 3, 4, 11)),
        "BiSeNet_hair": bisenet == 17,
        "BiSeNet_garment": bisenet == 16,
        "BiSeNet_skin": np.isin(bisenet, (1, 14)),
        "BiSeNet_accessory_semantics": np.isin(bisenet, (6, 9, 15, 18)),
        "BiRefNet_alpha_nonzero": cache["matte"] > 0,
        "BiRefNet_identity_gate": cache["matte"] > 20,
        "BiRefNet_majority": cache["matte"] >= 128,
        "legacy_accessory_proposal": cache["legacy_accessory"],
        "H_accessory_proposal": cache["accessory"],
        "Recovery_graph_support": captures["ribbon_support"],
        "Recovery_accepted_additions": captures["recovery"] & ~cache["accessory"],
        "firm_garment": captures["firm_garment"],
        "hair_consensus": captures["core"],
        "skin_rejection": ownership.reject_skin,
    }
    proposal_names = ("legacy_accessory_proposal", "H_accessory_proposal", "Recovery_graph_support")
    strict = np.logical_or.reduce([signals[name] for name in proposal_names])
    semantic = strict | signals["SCHP_hair"] | signals["BiSeNet_hair"] | cache["hair"]
    semantic |= signals["SCHP_accessory_semantics"] | signals["BiSeNet_accessory_semantics"]
    # Separate generous historical diagnostic proposal map. It was captured
    # from the same processing frame under an earlier experimental path.
    historical_path = FROZEN.parent / "baseline_masks/04_accessory_candidates.png"
    historical = read(historical_path) > 0
    assert historical.shape == valid.shape
    signals["historical_candidate_support"] = historical
    report = {"evaluated_bow_pixels": int(bow.sum()), "signals": {},
              "strict_proposals": list(proposal_names), "unions": {}}
    for name, signal in signals.items():
        report["signals"][name] = score(signal, bow, valid)
        write(f"evidence_{name}", signal)
    for name, proposal in (("accessory_specific", strict), ("including_hair_and_accessory_semantics", semantic),
                           ("including_earlier_candidate_support", semantic | historical)):
        report["unions"][name] = score(proposal, bow, valid)
        write(f"automatic_missing_{name}", tint(cache["source"], bow & ~proposal))
    report["component_coverage"] = {}
    for name, mask in components.items():
        component = mask & bow
        report["component_coverage"][name] = {
            "evaluated_px": int(component.sum()),
            "accessory_specific_px": int((component & strict).sum()),
            "broad_automatic_support_px": int((component & semantic).sum()),
            "all_including_historical_support_px": int((component & (semantic | historical)).sum()),
            "effective_R1_majority_px": int((component & (joint >= 128)).sum()),
        }
    write("raw_SCHP_labels", schp)
    write("raw_BiSeNet_labels", bisenet)
    write("raw_BiRefNet_matte", cache["matte"])
    for name in ("hair_prob", "cloth_prob"):
        if cache[name].shape == bow.shape:
            write(f"raw_SCHP_{name}", np.rint(cache[name].clip(0, 1) * 255).astype(np.uint8))

    # Keep the majority-coverage analysis distinct from the stricter RGB audit.
    owner = ownership.hair | ownership.accessory
    retained = joint >= 128
    write("R1_owned_bow_precoverage_alpha", np.where(bow & owner, pre[1], 0))
    write("R1_effective_bow_alpha", np.where(bow, joint, 0))
    unavailable = bow & ~retained & ~owner & ~semantic
    rejected = bow & ~retained & ~owner & semantic
    alpha_loss = bow & ~retained & owner
    majority = bow & retained
    majority_cases = {"missing_discovery": unavailable, "ownership_rejected": rejected,
                      "alpha_preparation": alpha_loss, "majority_effective_alpha": majority}
    report["majority_attribution"] = {name: int(mask.sum()) for name, mask in majority_cases.items()}
    assert sum(report["majority_attribution"].values()) == int(bow.sum())
    for name, mask in majority_cases.items():
        write(f"majority_{name}", mask)

    original_rgb = cache["source"]
    error = np.abs(rgb.astype(np.int16) - original_rgb).max(axis=2)
    original_plate = replay_layers(cache, garment, skin, joint, unmodified_source=True)
    original_plate_error = np.abs(original_plate.astype(np.int16) - original_rgb).max(axis=2)
    good_rgb = majority & (error <= RGB_TOLERANCE)
    remaining = bow & ~good_rgb
    rgb_plate_mismatch = remaining & retained & (original_plate_error <= RGB_TOLERANCE)
    rgb_case = {
        "A_missing_discovery": remaining & ~retained & ~owner & ~semantic,
        "B_ownership_rejected": remaining & ~retained & ~owner & semantic,
        "C_alpha_preparation_or_expected_partial_blend": remaining & ~rgb_plate_mismatch & (owner | retained),
        "D_correct_source_alpha_wrong_final_RGB": rgb_plate_mismatch,
        "retained_with_source_matching_RGB": good_rgb,
    }
    stacked = np.stack(list(rgb_case.values()))
    assert np.array_equal(stacked.sum(axis=0), bow.astype(np.uint8))
    report["rgb_attribution"] = {name: int(mask.sum()) for name, mask in rgb_case.items()}
    for name, mask in rgb_case.items():
        write(f"rgb_{name}", mask)
        write(f"rgb_{name}_overlay", tint(original_rgb, mask))
    report["majority_bow_nonmatching_source_rgb"] = int((majority & ~good_rgb).sum())
    report["R1_geometry_alpha_gate_loss"] = {
        "accepted_bow_claim_in_protected_head_neck": int((bow & owner & cache["head_neck"]).sum()),
        "accepted_bow_claim_birefnet_at_or_below_20": int((bow & owner & (cache["matte"] <= 20)).sum()),
        "accepted_bow_claim_raw_joint_below_majority": int((bow & owner & (pre[1] < 128)).sum()),
        "accepted_bow_claim_raw_majority_postcoverage_below_majority": int(
            (bow & owner & (pre[1] >= 128) & ~retained).sum()),
    }
    return report


def region_box(mask, padding):
    y, x = np.nonzero(mask)
    return (max(0, int(x.min()) - padding), max(0, int(y.min()) - padding),
            min(mask.shape[1], int(x.max()) + padding + 1),
            min(mask.shape[0], int(y.max()) + padding + 1))


def aligned_bow_components(cache, alignment):
    offset_x, offset_y, right, bottom = alignment["crop_xyxy"]
    masks = {}
    for name in ("bow_loops", "bow_knot", "ribbon_tails"):
        native_mask = read(EXPORT / "masks" / f"{name}.png") > 0
        cropped = native_mask[offset_y:bottom, offset_x:right].astype(np.uint8)
        masks[name] = cv2.resize(cropped, (cache["source"].shape[1], cache["source"].shape[0]),
                                 interpolation=cv2.INTER_NEAREST_EXACT) > 0
    return masks


def export_crops(cache, labels, components, alignment, outcomes):
    native = read(NATIVE)
    offset_x, offset_y, _, _ = alignment["crop_xyxy"]
    sx, sy = alignment["scale_xy"]
    masks = dict(components)
    masks.update({name: labels[name] for name in ("upper_braid", "lower_braid")})
    boxes = {name: region_box(mask, 16) for name, mask in masks.items()}
    x1, y1, x2, _ = region_box(labels["scalp_hair"], 20)
    face_y = np.nonzero(cache["face"])[0]
    boxes["hairline"] = (x1, y1, x2, int(np.percentile(face_y, 35)))
    boxes.update({name: CROPS[name] for name in ("collar", "wedge", "bow")})
    for name, (left, top, end_x, end_y) in boxes.items():
        native_box = (int(left / sx) + offset_x, int(top / sy) + offset_y,
                      int(np.ceil(end_x / sx)) + offset_x, int(np.ceil(end_y / sy)) + offset_y)
        nw, nh = native_box[2], native_box[3]
        write(f"native_source_{name}", native[native_box[1]:nh, native_box[0]:nw])
        panels = {"Source processing RGB": cache["source"]}
        panels.update({f"{key} {'DIAGNOSTIC ONLY' if key in ('R2', 'R3', 'R4') else ARMS[key]}": value[0]
                       for key, value in outcomes.items()})
        pw, ph = end_x - left, end_y - top
        tile_width = max(pw, 140)
        sheet = Image.new("RGB", (tile_width * 3, (ph + 24) * 2), (22, 24, 29))
        draw = ImageDraw.Draw(sheet)
        for i, (label, image) in enumerate(panels.items()):
            crop = image[top:end_y, left:end_x]
            file_label = label.split()[0]
            write(f"{file_label}_crop_{name}", crop)
            x, y = i % 3 * tile_width, i // 3 * (ph + 24)
            sheet.paste(Image.fromarray(crop), (x + (tile_width - pw) // 2, y + 24))
            draw.text((x + 4, y + 5), label, fill=(250, 250, 250))
        sheet.save(OUT / f"compare_{name}.png")
    return boxes


def pixel_traces(cache, labels, valid, outcomes, ownerships, prep):
    source = cache["source"]
    array = {"original_source_RGB": source, "source_edge_treated_RGB": cache["source_rgb"],
             "registered_garment_RGB": cache["garment_rgb"], "evaluated_domain": valid}
    bow = labels["bow_complete"] & valid
    stats = {}
    for name, (rgb, g, s, j) in outcomes.items():
        ga, sa, ja = [value.astype(np.float32)/255 for value in (g, s, j)]
        wskin = sa * (1 - ja)
        wgarment = ga * (1 - ja - wskin)
        wbackground = (1 - ga) * (1 - sa) * (1 - ja)
        weights = np.dstack((ja, wskin, wgarment, wbackground))
        assert np.allclose(weights.sum(axis=2), 1)
        original_plate = replay_layers(cache, g, s, j, unmodified_source=True)
        e = np.abs(rgb.astype(np.int16) - source).max(axis=2)
        e_nominal = np.abs(original_plate.astype(np.int16) - source).max(axis=2)
        assert np.array_equal(replay_layers(cache, g, s, j), rgb)
        for key, value in (("RGB", rgb), ("alpha_GSJ", np.dstack((g, s, j))),
                           ("RGB_weights_JSG_background", weights),
                           ("hair", ownerships[name].hair), ("accessory", ownerships[name].accessory),
                           ("precoverage_alpha_skin_joint", np.dstack(prep[name]))):
            array[f"{name}_{key}"] = value
        write(f"{name}_source_RGB_mismatch", e.astype(np.uint8))
        write(f"{name}_bow_below_majority_overlay", tint(rgb, bow & (j < 128)))
        write(f"{name}_bow_rgb_edge_treatment_effect", tint(rgb, bow & (e > 8) & (e_nominal <= 8)))
        stats[name] = {
            "evaluated_bow_below_majority_joint_px": int((bow & (j < 128)).sum()),
            "evaluated_bow_majority_joint_and_source_RGB_match_px": int((bow & (j >= 128) & (e <= 8)).sum()),
            "evaluated_bow_RGB_fail_with_original_plate_pass_px": int((bow & (e > 8) & (e_nominal <= 8)).sum()),
            "evaluated_bow_original_plate_RGB_fail_px": int((bow & (e_nominal > 8)).sum()),
            "face_or_outside_eval_pixels_changed_from_R1": int(
                (((rgb != outcomes["R1"][0]).any(axis=2)) & (~valid | cache["face"])).sum()),
        }
    np.savez_compressed(OUT / "pixel_alpha_rgb_attribution.npz", **array)
    return stats


def residual_traces(cache, truth, valid, outcomes, boxes):
    """Trace reviewer-visible patches in processing coordinates, never inference."""
    frame, garment, skin, joint = outcomes["R4"]
    source_weight = 1 - (1 - skin.astype(np.float32) / 255) * (1 - joint.astype(np.float32) / 255)
    garment_weight = garment.astype(np.float32) / 255 * (1 - source_weight)
    background_weight = 1 - source_weight - garment_weight
    plate_delta = np.abs(cache["source_rgb"].astype(np.int16) - cache["source"]).max(axis=2)
    source_match = np.abs(frame.astype(np.int16) - cache["source"]).max(axis=2) <= RGB_TOLERANCE
    automatic_equal = (frame == outcomes["R1"][0]).all(axis=2)
    replacement = cache["garment_alpha"] >= 128
    collar_contact = cv2.morphologyEx(
        replacement.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    reports = {}
    for name, box in {
        "floral_below_left_loop": (552, 914, 578, 938),
        "lower_braid_bottom": (523, 1006, 713, 1024),
        "wedge": boxes["wedge"], "collar_boundary": boxes["collar"], "hairline": boxes["hairline"],
    }.items():
        x0, y0, x1, y1 = box
        region = np.zeros_like(valid)
        region[y0:y1, x0:x1] = True
        if name == "collar_boundary":
            region &= collar_contact & truth["exposed_skin"]
        elif name == "hairline":
            # Pale edge trace only. Keep it separate from ownership accuracy.
            near_matte_edge = (cache["matte"] > 20) & (cache["matte"] < 250)
            region &= near_matte_edge & (cache["source"].min(axis=2) > 150)
        frozen_source = region & ~valid & automatic_equal & (source_weight >= .5) & source_match
        reports[name] = {
            "processing_xyxy": box,
            "traced_px": int(region.sum()),
            "unknown_R1_unchanged_source_majority_RGB_matching_px": int(frozen_source.sum()),
            "source_majority_px": int((region & (source_weight >= .5)).sum()),
            "garment_majority_px": int((region & (garment_weight >= .5)).sum()),
            "background_majority_px": int((region & (background_weight >= .5)).sum()),
            "ambiguous_px": int((region & truth["ambiguous"]).sum()),
            "contested_px": int((region & truth["overlap_contested"]).sum()),
            "source_plate_changed_over_8_px": int((region & (plate_delta > 8)).sum()),
            "evaluated_exposed_skin_over_majority_replacement_with_source_alpha_px": int(
                (region & valid & truth["exposed_skin"] & replacement & (source_weight > 0)).sum()),
            "protected_face_in_above_skin_count_px": int(
                (region & valid & truth["exposed_skin"] & replacement
                 & cache["face"] & (source_weight > 0)).sum()),
        }
        write(f"R4_residual_{name}_source_ownership_overlay",
              tint(frame, frozen_source, (255, 34, 180))[y0:y1, x0:x1])
        weights = np.dstack((source_weight, garment_weight, background_weight))
        write(f"R4_residual_{name}_source_garment_background_weights",
              np.rint(weights[y0:y1, x0:x1] * 255).astype(np.uint8))
    return reports


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cache_path = FROZEN / "shared_inputs.npz"
    labels_path = FROZEN / "aligned_annotations.npz"
    alignment_path = FROZEN / "alignment.json"
    raw_candidate = FROZEN.parent.parent / "PA_04_NoBows_Vest_debug/raw_candidate_resized.png"
    with np.load(cache_path) as inputs, np.load(labels_path) as labels:
        cache, truth = dict(inputs), dict(labels)
    alignment = json.loads(alignment_path.read_text(encoding="utf-8"))
    assert digest(NATIVE) == alignment["source_sha256"]
    native = Image.open(NATIVE).convert("RGB")
    box = tuple(alignment["crop_xyxy"])
    assert np.array_equal(np.asarray(native.crop(box).resize(
        tuple(alignment["processing_size"]), Image.Resampling.LANCZOS)), cache["source"])
    assert digest(raw_candidate) == str(cache["candidate_sha256"])
    valid = np.logical_or.reduce([truth[key] for key in (
        "bow_complete", "scalp_hair", "upper_braid", "lower_braid", "original_dress", "exposed_skin")])
    valid &= ~(truth["ambiguous"] | truth["overlap_contested"])
    write("valid_evaluation_domain", valid)
    write("source_processing_RGB", cache["source"])
    write("registered_garment_RGB", cache["garment_rgb"])
    write("registered_garment_precoverage_alpha", cache["garment_alpha"])

    results, owners, prep = {}, {}, {}
    r0, prep["R0"], results["R0"], _ = replay_automatic(cache, False)
    r1, prep["R1"], results["R1"], captures = replay_automatic(cache, True)
    owners.update(R0=r0, R1=r1)
    for name, archived in (("R0", "D"), ("R1", "D_recovery")):
        assert np.array_equal(results[name][0], read(JOINT / f"{archived}_composite.png"))
        for field in ("hair", "accessory"):
            assert np.array_equal(getattr(owners[name], field), read(JOINT / f"{archived}_{field}.png") > 0)
    for name in ("R2", "R3", "R4"):
        owners[name], prep[name], results[name], dress_reject, skin_reject = diagnostic_arm(
            name, cache, valid, truth, r1, results["R1"], prep["R1"])
    write("R4_confirmed_dress_rejected", dress_reject)
    write("R4_targeted_labelled_skin_rejected", skin_reject)
    keep_skin = (truth["exposed_skin"] | cache["head_neck"]) & (cache["garment_alpha"] < 128)
    write("preserved_opening_and_skin", keep_skin)

    report = {
        "processing_space": alignment,
        "candidate_to_processing_affine": cache["registration"].tolist(),
        "arm_definitions": ARMS,
        "automatic_arms_reproduced_byte_exactly": True,
        "model_runs": 0,
        "annotation_accuracy_is_automatic_performance": False,
        "targeted_skin_rejection_pixels": int(skin_reject.sum()),
        "source_face_legitimate_skin_and_unknown_reference": "R1 frozen effective alphas",
        "preserved_skin_definition": "Source head/neck or labelled skin outside majority registered garment",
        "input_sha256": {path.name: digest(path) for path in (
            NATIVE, raw_candidate, cache_path, labels_path, alignment_path,
            EXPORT / "annotation_manifest.json", JOINT / "D_composite.png",
            JOINT / "D_recovery_composite.png", FROZEN.parent / "baseline_masks/04_accessory_candidates.png",
            *(EXPORT / "masks" / f"{name}.png" for name in ("bow_loops", "bow_knot", "ribbon_tails")))},
        "arms": {},
    }
    for name in ARMS:
        arm = evaluate(name, cache, truth, owners[name].hair, owners[name].accessory,
                       results[name], output_dir=OUT)
        if name in ("R2", "R3", "R4"):
            # The experimental intervention uses these labels directly.
            arm.pop("hair")
            arm.pop("bow")
            raw_image = Image.fromarray(results[name][0])
            banner = Image.new("RGB", (raw_image.width, raw_image.height + 33), (22, 24, 29))
            banner.paste(raw_image, (0, 33))
            ImageDraw.Draw(banner).text((9, 9), f"{name}  {ARMS[name]}", fill="white")
            banner.save(OUT / f"{name}_DIAGNOSTIC_ONLY.png")
        arm["annotation_assisted"] = name in ("R2", "R3", "R4")
        report["arms"][name] = arm
    components = aligned_bow_components(cache, alignment)
    report["automatic_evidence"] = audit_evidence(
        cache, captures, r1, valid, truth, components, results["R1"], prep["R1"])
    report["rgb_alpha"] = pixel_traces(cache, truth, valid, results, owners, prep)
    report["crop_processing_xyxy"] = export_crops(cache, truth, components, alignment, results)
    report["R4_residual_traces"] = residual_traces(
        cache, truth, valid, results, report["crop_processing_xyxy"])
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(OUT / "metrics.json")


if __name__ == "__main__":
    main()
