"""Evaluate the shared PA_04 processing frame against accepted labels."""
from pathlib import Path
import json
import sys
import time
import argparse
from functools import partial

import cv2
import numpy as np

from align_v13_3_13_hair_annotations import NATIVE, OUT, read, save

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipelines.uniform_swap.compositor import _apply_complementary_coverage, _blend_straight_rgba
from pipelines.uniform_swap.experimental_hair_ownership import apply_ownership_alpha, identity_alpha, resolve_hair_ownership

CROPS = {
    "bow": (500, 700, 740, 990), "braid": (500, 460, 735, 1024),
    "collar": (215, 580, 670, 910), "wedge": (470, 760, 600, 900),
}


def blend(cache, skin, joint):
    garment, skin, joint, _ = _apply_complementary_coverage(
        cache["garment_alpha"], skin, joint, enabled=True)
    rgb = np.full_like(cache["source"], 211)
    alpha = np.full(skin.shape, 255, np.uint8)
    for layer, opacity in ((cache["garment_rgb"], garment),
                           (cache["source_rgb"], skin), (cache["source_rgb"], joint)):
        if opacity.any():
            rgb, alpha = _blend_straight_rgba(rgb, alpha, layer, opacity)
    return rgb, garment, skin, joint


def score(predict, truth, valid):
    tp = int((predict & truth & valid).sum())
    fp = int((predict & ~truth & valid).sum())
    fn = int((~predict & truth & valid).sum())
    return {"tp": tp, "fp": fp, "fn": fn,
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None,
            "iou": tp / (tp + fp + fn) if tp + fp + fn else None}


def evaluate(name, cache, labels, hair, accessory, result, *, output_dir=OUT):
    write = partial(save, directory=output_dir)
    rgb, garment, skin, joint = result
    truth_hair = labels["scalp_hair"] | labels["upper_braid"] | labels["lower_braid"]
    bow, dress, exposed = (labels[k] for k in ("bow_complete", "original_dress", "exposed_skin"))
    valid = (truth_hair | bow | dress | exposed) & ~(labels["ambiguous"] | labels["overlap_contested"])
    dress = dress & valid
    alpha = joint.astype(np.float32) / 255
    skin_weight = skin.astype(np.float32) / 255 * (1 - alpha)
    source_weight = alpha + skin_weight
    dress_leak = dress & (source_weight >= .5)
    max_delta = np.abs(rgb.astype(np.int16) - cache["source_rgb"]).max(axis=2)
    skin_domain = exposed & valid & (cache["garment_alpha"] >= 128) & ~cache["face"]
    wedge = np.zeros_like(valid)
    wedge[760:900, 470:600] = True
    report = {
        "hair": score(hair, truth_hair, valid), "bow": score(accessory, bow, valid),
        "bow_rendered_recall": float((bow & valid & (joint >= 128)).sum() / (bow & valid).sum()),
        "evaluated_pixels": int(valid.sum()), "evaluated_dress_pixels": int(dress.sum()),
        "dress_hair_only_ownership_px": int((dress & hair & ~accessory).sum()),
        "dress_accessory_only_ownership_px": int((dress & accessory & ~hair).sum()),
        "dress_overlap_ownership_px": int((dress & hair & accessory).sum()),
        "dress_rendered_source_majority_px": int(dress_leak.sum()),
        "dress_rendered_source_majority_fraction": float(dress_leak.sum() / dress.sum()),
        "dress_source_majority_rgb_matching_px": int((dress_leak & (max_delta <= 8)).sum()),
        "dress_mean_source_weight": float(source_weight[dress].mean()),
        "skin_over_garment_domain_px": int(skin_domain.sum()),
        "skin_over_garment_source_majority_px": int((skin_domain & (source_weight >= .5)).sum()),
        "skin_over_garment_wedge_source_majority_px": int((skin_domain & wedge & (source_weight >= .5)).sum()),
        "wedge_evaluated_skin_joint_majority_px": int((wedge & exposed & valid & (alpha >= .5)).sum()),
        "face_changed_from_A_px": int(((rgb != cache["baseline"]).any(axis=2) & cache["face"]).sum()),
    }
    write(f"{name}_source_rgb_weight", np.rint(source_weight * 255).astype(np.uint8))
    if name != "A":
        delta = np.abs(rgb.astype(np.int16) - cache["baseline"]).astype(np.uint8)
        write(f"{name}_rgb_delta_from_A", delta)
    for region in ("upper_braid", "lower_braid"):
        m = labels[region] & valid
        retained = m & (joint >= 128)
        _, _, stats, _ = cv2.connectedComponentsWithStats(retained.astype(np.uint8), connectivity=8)
        report[region] = {"rendered_recall": float(retained.sum()/m.sum()),
                          "largest_connected_fraction": float(stats[1:, 4].max(initial=0)/m.sum())}
    write(f"{name}_composite", rgb)
    for key, mask in (("hair", hair), ("accessory", accessory), ("joint_alpha", joint),
                      ("skin_alpha", skin), ("garment_alpha", garment),
                      ("dress_rendered_leak", dress_leak),
                      ("skin_over_garment", skin_domain & (source_weight >= .5))):
        write(f"{name}_{key}", mask)
    for key, predict, truth in (("hair", hair, truth_hair), ("bow", accessory, bow)):
        overlay = cache["source"].copy()
        fp, fn = predict & ~truth & valid, ~predict & truth & valid
        overlay[fp] = (overlay[fp] * .4 + np.array([255, 0, 20]) * .6).astype(np.uint8)
        overlay[fn] = (overlay[fn] * .4 + np.array([0, 160, 255]) * .6).astype(np.uint8)
        write(f"{name}_{key}_fp_fn", overlay)
        write(f"{name}_{key}_fp", fp)
        write(f"{name}_{key}_fn", fn)
    for key, (x1, y1, x2, y2) in CROPS.items():
        write(f"{name}_crop_{key}", rgb[y1:y2, x1:x2])
    return report


def measure_identity(cache, report, *, arms=("A", "B", "C", "D"), output_dir=OUT):
    from pipelines.uniform_swap.garment_registrar import garment_registrar
    app = garment_registrar._get_app()
    if app is None:
        raise RuntimeError("Existing InsightFace recognizer is unavailable.")
    def detect_face(rgb):
        faces = app.get(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        if not faces:
            raise RuntimeError("No face detected during identity evaluation.")
        return max(faces, key=lambda f: np.prod(f.bbox[2:] - f.bbox[:2]))

    reference = detect_face(cache["source"])
    native = detect_face(read(NATIVE))
    alignment = json.loads((OUT / "alignment.json").read_text(encoding="utf-8"))
    projected = (native.kps - alignment["crop_xyxy"][:2]) * alignment["scale_xy"]
    report["source_landmarks"] = {
        "names": ["left_eye", "right_eye", "nose", "left_mouth", "right_mouth"],
        "native_xy": native.kps.tolist(),
        "projected_processing_xy": projected.tolist(),
        "detected_processing_xy": reference.kps.tolist(),
        "projection_residual_px": np.linalg.norm(projected - reference.kps, axis=1).tolist(),
    }
    for name, points in (("native", native.kps), ("processing", projected)):
        overlay = read(OUT / f"alignment_{name}.png")
        for x, y in np.rint(points).astype(int):
            cv2.drawMarker(overlay, (x, y), (255, 255, 255), cv2.MARKER_CROSS, 12, 2)
        save(f"alignment_{name}_landmarks", overlay, directory=output_dir)
    for arm in arms:
        result = detect_face(read(output_dir / f"{arm}_composite.png"))
        report[arm]["facial_embedding_cosine"] = float(
            np.dot(reference.normed_embedding, result.normed_embedding))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--identity", action="store_true")
    options = parser.parse_args()
    with np.load(OUT / "shared_inputs.npz") as frozen, np.load(OUT / "aligned_annotations.npz") as annotations:
        cache, labels = dict(frozen), dict(annotations)
    baseline = blend(cache, cache["skin_alpha"], cache["joint_alpha"])
    if not np.array_equal(baseline[0], cache["baseline"]):
        raise ValueError("Frozen layer replay does not reproduce Configuration H.")
    alignment = json.loads((OUT / "alignment.json").read_text(encoding="utf-8"))
    offset_x, offset_y = alignment["crop_xyxy"][:2]
    scale_x, scale_y = alignment["scale_xy"]
    native = read(NATIVE)
    for key, (x1, y1, x2, y2) in CROPS.items():
        save(f"source_processing_crop_{key}", cache["source"][y1:y2, x1:x2])
        left, top = int(x1 / scale_x) + offset_x, int(y1 / scale_y) + offset_y
        right = int(np.ceil(x2 / scale_x)) + offset_x
        bottom = int(np.ceil(y2 / scale_y)) + offset_y
        save(f"source_native_crop_{key}", native[top:bottom, left:right])
    report = {"candidate_sha256": str(cache["candidate_sha256"]),
              "candidate_to_processing_affine": cache["registration"].tolist(),
              "configuration": {
                  "version": "V13.3.13", "experiment": "Configuration H",
                  "compositor_version": "v13_3_10", "complementary_coverage": True,
                  "accessory_texture_evidence": True, "accessory_partitioning": True,
                  "production_enabled": False,
                  "A": "unchanged", "B": "local boundary",
                  "C": "independent ownership", "D": "combined and alpha guards",
              },
              "A": evaluate("A", cache, labels, cache["hair"], cache["accessory"], baseline)}
    baseline_alpha = identity_alpha(cache["hair"] | cache["accessory"], cache["matte"], cache["head_neck"])
    if not np.array_equal(baseline_alpha, cache["joint_alpha"]):
        raise ValueError("Identity alpha reconstruction differs from frozen Configuration H.")
    keys = ("hair", "accessory", "legacy_accessory", "schp", "bisenet",
            "matte", "head_neck", "face", "garment_alpha")
    args = {key: cache[key] for key in keys}
    for name in ("B", "C", "D"):
        timings = []
        for _ in range(5):
            start = time.perf_counter()
            masks = resolve_hair_ownership(cache["source"], **args, mode=name)
            skin, joint = apply_ownership_alpha(
                masks, cache["matte"], cache["head_neck"], cache["hair"] | cache["accessory"],
                cache["joint_alpha"], cache["skin_alpha"], mode=name)
            timings.append((time.perf_counter() - start) * 1000)
        result = blend(cache, skin, joint)
        report[name] = evaluate(name, cache, labels, masks.hair, masks.accessory, result)
        report[name]["ownership_and_alpha_ms"] = timings
        report[name]["ownership_and_alpha_median_ms"] = float(np.median(timings))
        for key, mask in (("garment_reassigned", masks.garment), ("skin_rejected", masks.reject_skin),
                          ("unresolved_ownership", masks.uncertain)):
            save(f"{name}_{key}", mask)
    if options.identity:
        measure_identity(cache, report)
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
