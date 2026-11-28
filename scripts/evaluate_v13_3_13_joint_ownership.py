"""Replay frozen H inputs and trace joint ownership and rendered bow changes."""
from functools import partial
import json
import shutil
import time

import cv2
import numpy as np

from evaluate_v13_3_13_hair_correction import OUT as FROZEN, blend, evaluate, measure_identity, read, save
from pipelines.uniform_swap.experimental_hair_ownership import (
    apply_ownership_alpha, identity_alpha, resolve_hair_ownership,
)

OUT = FROZEN.parent / "joint_ownership"
write = partial(save, directory=OUT)
ARMS = {"D": (False, False), "D_safeguards": (True, False),
        "D_recovery": (False, True), "D_combined": (True, True)}
PALETTE = np.array([
    [255, 100, 0], [220, 25, 35], [160, 20, 35], [243, 20, 167],
    [0, 200, 255], [251, 227, 0], [80, 155, 255], [145, 55, 250],
], np.uint8)


def overlay(name, source, mask, colour):
    image = source.copy()
    image[mask] = (.34 * image[mask] + .66 * colour).astype(np.uint8)
    write(name, image)


def transitions(cache, labels, result, a_rgb, d_rgb):
    hair, accessory = cache["hair"], cache["accessory"]
    hair_d, accessory_d = result.hair, result.accessory
    bow = labels["bow_complete"]
    true_hair = labels["scalp_hair"] | labels["upper_braid"] | labels["lower_braid"]
    valid = (true_hair | bow | labels["original_dress"] | labels["exposed_skin"])
    valid &= ~(labels["ambiguous"] | labels["overlap_contested"])
    dress = labels["original_dress"] & valid
    # This snapshot was recorded during the G/H builder when the G and H
    # builders shared identical refinement code. Verify the accepted masks.
    earlier = FROZEN.parent / "evidence_package"
    for name in ("G", "H"):
        if not np.array_equal(read(earlier / f"mask_{name}.png") > 0, accessory):
            raise ValueError("Archived G/H accessory ownership differs from frozen A.")
    uncertain_a = read(earlier / "overlay_G_uncertain_pixels.png") > 0
    write("A_archived_accessory_uncertainty", uncertain_a)
    cases = {
        "hair_to_accessory": hair & ~accessory & accessory_d & ~hair_d,
        "hair_to_garment": hair & ~accessory & result.garment,
        "accessory_to_garment": accessory & ~hair & result.garment,
        "overlap_to_accessory": hair & accessory & accessory_d & ~hair_d,
        "overlap_to_hair": hair & accessory & hair_d & ~accessory_d,
        "genuine_bow_to_garment": bow & valid & result.garment,
        "genuine_bow_to_hair": bow & valid & accessory & hair_d & ~accessory_d,
        "uncertain_to_accepted": uncertain_a & (accessory_d | hair_d) & ~result.uncertain,
    }
    summary = {}
    for (name, mask), colour in zip(cases.items(), PALETTE):
        write(f"transition_{name}_mask", mask)
        overlay(f"transition_{name}_overlay", cache["source"], mask, colour)
        summary[name] = {
            "all_px": int(mask.sum()), "evaluated_px": int((mask & valid).sum()),
            "dress_px": int((mask & dress).sum()), "bow_px": int((mask & bow & valid).sum()),
        }
    # Raw claim states account for every pixel, including release with no
    # explicit garment verdict. Code = hair + 2 * accessory.
    state_a = hair.astype(np.uint8) + 2 * accessory
    state_d = hair_d.astype(np.uint8) + 2 * accessory_d
    code = (state_a * 4 + state_d).astype(np.uint8)
    write("A_to_D_transition_codes", code)
    summary["state_order"] = ["neither", "hair", "accessory", "both"]
    for name, domain in (("all", np.ones_like(valid)), ("evaluated_dress", dress),
                         ("evaluated_bow", bow & valid)):
        summary[f"{name}_matrix"] = np.bincount(code[domain], minlength=16).reshape(4, 4).tolist()
    old_source = a_rgb[3] >= 128
    new_source = d_rgb[3] >= 128
    summary["dress_majority_joint_alpha_removed_px"] = int((dress & old_source & ~new_source).sum())
    summary["dress_majority_joint_alpha_added_px"] = int((dress & ~old_source & new_source).sum())
    summary["A_uncertain_origin"] = str(earlier / "overlay_G_uncertain_pixels.png")
    return summary, valid


def trace_bow(cache, labels, valid, masks, a, d, d_joint, results):
    bow = labels["bow_complete"] & valid
    lost = bow & (a[3] >= 128) & (d[3] < 128)
    gained = bow & (a[3] < 128) & (d[3] >= 128)
    retained = masks.hair | masks.accessory
    blurred = identity_alpha(retained, cache["matte"], cache["head_neck"])
    pre_guard = blurred.copy()
    changed = (retained != (cache["hair"] | cache["accessory"])).astype(np.uint8)
    unchanged = ~cv2.dilate(changed, np.ones((3, 3), np.uint8)).astype(bool)
    pre_guard[unchanged] = cache["joint_alpha"][unchanged]
    flags = {
        "hair_ownership_removed": cache["hair"] & ~masks.hair,
        "accessory_ownership_removed": cache["accessory"] & ~masks.accessory,
        "garment_verdict": masks.garment,
        "skin_verdict": masks.reject_skin,
        "post_feather_zero": (pre_guard > 0) & (d_joint == 0),
        "post_feather_majority_crossing": (pre_guard >= 128) & (d_joint < 128),
        "alpha_positive_below_majority": (d[3] > 0) & (d[3] < 128),
        "coverage_majority_crossing": (d_joint >= 128) & (d[3] < 128),
        "head_neck_exclusion": retained & cache["head_neck"],
    }
    report = {"lost_A_to_D": int(lost.sum()), "gained_A_to_D": int(gained.sum()), "flags": {}, "primary": {}}
    for name, flag in flags.items():
        report["flags"][name] = int((lost & flag).sum())
        write(f"bow_lost_flag_{name}", lost & flag)
    remaining = lost.copy()
    for name, flag in (
        ("skin_verdict", masks.reject_skin), ("garment_verdict", masks.garment),
        ("joint_ownership_removed", ~retained),
        ("head_neck_exclusion", flags["head_neck_exclusion"]),
        ("post_feather_rejection", flags["post_feather_majority_crossing"]),
        ("coverage_adjustment", flags["coverage_majority_crossing"]),
        ("submajority_feathered_alpha", (d[3] > 0) & (d[3] < 128)),
        ("other_zero_alpha", np.ones_like(lost)),
    ):
        pixels = remaining & flag
        report["primary"][name] = int(pixels.sum())
        write(f"bow_lost_primary_{name}", pixels)
        remaining &= ~pixels
    assert sum(report["primary"].values()) == report["lost_A_to_D"]
    write("bow_lost_A_to_D", lost)
    write("bow_gained_A_to_D", gained)
    overlay("bow_lost_A_to_D_overlay", cache["source"], lost, np.array([255, 40, 30]))
    write("D_bow_pre_guard_joint_alpha", pre_guard)
    write("D_bow_post_guard_joint_alpha", d_joint)
    for name, image in (("A", a[0]), ("D", d[0]), ("source_layer", cache["source_rgb"]),
                        ("source_photo", cache["source"])):
        write(f"{name}_rgb_on_lost_bow", np.where(lost[..., None], image, 0).astype(np.uint8))
    report["followup"] = {}
    for name, current in results.items():
        now = current[3] >= 128
        recovered, new_losses = lost & now, bow & (d[3] >= 128) & ~now
        report["followup"][name] = {"A_losses_recovered": int(recovered.sum()),
                                     "new_losses_vs_D": int(new_losses.sum()),
                                     "all_bow_gains_vs_D": int((bow & now & (d[3] < 128)).sum())}
        overlay(f"{name}_bow_recovered_overlay", current[0], recovered, np.array([22, 240, 110]))
        overlay(f"{name}_bow_new_loss_overlay", current[0], new_losses, np.array([250, 45, 40]))
    return report


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with np.load(FROZEN / "shared_inputs.npz") as inputs, np.load(FROZEN / "aligned_annotations.npz") as annotations:
        cache, labels = dict(inputs), dict(annotations)
    args = {key: cache[key] for key in ("hair", "accessory", "legacy_accessory", "schp",
            "bisenet", "matte", "head_neck", "face", "garment_alpha")}
    baseline_mask = cache["hair"] | cache["accessory"]
    a = blend(cache, cache["skin_alpha"], cache["joint_alpha"])
    assert np.array_equal(a[0], read(FROZEN / "A_composite.png"))
    metrics = {
        "configuration": {"version": "V13.3.13", "name": "H", "compositor": "v13_3_10",
                          "porter_duff_coverage": True, "production_enabled": False,
                          "arm_flags_safeguard_and_recovery": ARMS},
        "candidate_sha256": str(cache["candidate_sha256"]),
        "candidate_affine": cache["registration"].tolist(),
        "A": evaluate("A", cache, labels, cache["hair"], cache["accessory"], a, output_dir=OUT),
    }
    results = {}
    for name, (safeguard, recovery) in ARMS.items():
        elapsed = []
        for _ in range(5):
            t0 = time.perf_counter()
            ownership = resolve_hair_ownership(cache["source"], **args, mode="D",
                                               safeguard_transfer=safeguard, recover_accessory=recovery)
            skin, joint = apply_ownership_alpha(
                ownership, cache["matte"], cache["head_neck"], baseline_mask,
                cache["joint_alpha"], cache["skin_alpha"], mode="D", block_garment_skin=safeguard)
            elapsed.append((time.perf_counter() - t0) * 1000)
        result = results[name] = blend(cache, skin, joint)
        if name == "D":
            assert np.array_equal(result[0], read(FROZEN / "D_composite.png"))
            assert np.array_equal(ownership.hair, read(FROZEN / "D_hair.png") > 0)
            assert np.array_equal(ownership.accessory, read(FROZEN / "D_accessory.png") > 0)
            metrics["transitions"], valid = transitions(cache, labels, ownership, a, result)
            frozen_d, frozen_d_joint = ownership, joint
        metrics[name] = evaluate(name, cache, labels, ownership.hair, ownership.accessory,
                                 result, output_dir=OUT)
        metrics[name]["ownership_and_alpha_ms"] = elapsed
        metrics[name]["ownership_and_alpha_median_ms"] = float(np.median(elapsed))
        for key, mask in (("skin_rejection", ownership.reject_skin), ("garment_ownership", ownership.garment),
                          ("uncertain", ownership.uncertain)):
            write(f"{name}_{key}", mask)
        if ownership.hold_source is not None:
            write(f"{name}_uncertain_alpha_hold", ownership.hold_source)
    metrics["bow_trace"] = trace_bow(cache, labels, valid, frozen_d, a, results["D"], frozen_d_joint, results)
    for name in ("source_native_crop_bow.png", "source_processing_crop_bow.png",
                 "alignment.json", "alignment_processing.png"):
        shutil.copy2(FROZEN / name, OUT / name)
    measure_identity(cache, metrics, arms=("A", *ARMS), output_dir=OUT)
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
