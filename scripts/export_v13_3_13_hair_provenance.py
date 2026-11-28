"""Export PA_04 provenance from the frozen four-arm compositor captures."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "outputs/production_acceptance/pa04_v13_3_13"
CAPTURES = ROOT / "outputs/debug_phases"
ARMS = {
    "A": "A_config_H",
    "B": "B_hair_disabled",
    "C": "C_accessories_disabled",
    "D": "D_both_disabled",
}
CROPS = {
    "bow": (520, 700, 720, 980),
    "upper_braid": (520, 300, 700, 560),
    "lower_braid": (560, 620, 740, 900),
    "wedge": (470, 760, 600, 900),
}


def read(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.array(image)


def capture(arm: str, artifact: str) -> np.ndarray:
    return read(CAPTURES / f"hla_{ARMS[arm]}_{artifact}.png")


def main() -> None:
    rgb = {arm: capture(arm, "final_composite") for arm in ARMS}
    source = capture("A", "01_original_source")
    candidate = capture("A", "02_registered_candidate")
    reference = read(EVIDENCE / "CONFIGURATION_H_EVIDENCE/01_composites/08_H_latest.png")
    if not np.array_equal(rgb["A"], reference):
        raise ValueError("Arm A differs from the archived Configuration H.")
    for arm in ARMS:
        if not np.array_equal(source, capture(arm, "01_original_source")):
            raise ValueError(f"Arm {arm} used a different source.")
        if not np.array_equal(candidate, capture(arm, "02_registered_candidate")):
            raise ValueError(f"Arm {arm} used a different registered candidate.")

    joint = {arm: capture(arm, "06_hair_accessory_alpha") for arm in ARMS}
    skin = {arm: capture(arm, "05_visible_skin_alpha") for arm in ARMS}
    if np.any(joint["D"]):
        raise ValueError("Arm D contains protected hair/accessory alpha.")
    out = EVIDENCE / "hair_layer_ablation" / "cached_provenance"
    out.mkdir(parents=True, exist_ok=True)
    masks = {
        "hair_only": joint["C"],
        "accessory_only": joint["B"],
        "hair_accessory_intersection": ((joint["B"] > 0) & (joint["C"] > 0)),
        "joint_identity": joint["A"],
    }
    for name, mask in masks.items():
        values = mask.astype(np.uint8) * 255 if mask.dtype == bool else mask
        Image.fromarray(values).save(out / f"{name}.png")
    for name, box in CROPS.items():
        Image.fromarray(source).crop(box).save(out / f"{name}_source.png")
    report = {
        "resolution": [int(source.shape[1]), int(source.shape[0])],
        "crop_boxes_xyxy": CROPS,
        "config_H_matches_archived_rgb": True,
        "registered_candidate_and_source_match_across_arms": True,
        "mask_domain": "Effective compositor alpha after edge treatment and coverage. Intersection is shared nonzero alpha support.",
        "weight_channels": ["joint hair/accessory", "visible source skin", "underlying garment/background"],
        "rgb_delta_encoding": "Signed int16 final-RGB differences in rgb_deltas.npz. PNGs show per-channel magnitude.",
        "arms": {},
    }
    x1, y1, x2, y2 = CROPS["wedge"]
    roi = np.s_[y1:y2, x1:x2]
    for arm in ARMS:
        Image.fromarray(rgb[arm]).save(out / f"composite_{arm}.png")
        for name, box in CROPS.items():
            Image.fromarray(rgb[arm]).crop(box).save(out / f"{name}_{arm}.png")
        top = joint[arm].astype(np.float32) / 255
        middle = (skin[arm].astype(np.float32) / 255) * (1 - top)
        weights = np.stack([top, middle, 1 - top - middle], axis=-1)
        Image.fromarray(np.rint(weights * 255).astype(np.uint8)).save(out / f"layer_weights_{arm}.png")
        y, cr, cb = cv2.cvtColor(rgb[arm][roi], cv2.COLOR_RGB2YCrCb).transpose(2, 0, 1)
        skinlike = (y > 90) & (y < 225) & (cr >= 142) & (cr <= 175) & (cb >= 85) & (cb <= 118)
        dominant = weights[roi].argmax(axis=2)
        report["arms"][arm] = {
            "skinlike_wedge_pixels": int(skinlike.sum()),
            "dominant_weight_on_skinlike_pixels": np.bincount(dominant[skinlike], minlength=3).tolist(),
        }

    comparisons = {
        "hair_with_accessories": ("A", "B"),
        "hair_without_accessories": ("C", "D"),
        "accessories_with_hair": ("A", "C"),
        "accessories_without_hair": ("B", "D"),
        "joint": ("A", "D"),
    }
    deltas = {}
    for name, (enabled, disabled) in comparisons.items():
        delta = rgb[enabled].astype(np.int16) - rgb[disabled]
        deltas[name] = delta
        Image.fromarray(np.abs(delta).astype(np.uint8)).save(out / f"rgb_delta_{name}.png")
    np.savez_compressed(out / "rgb_deltas.npz", **deltas)
    (out / "provenance.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["arms"], indent=2))


if __name__ == "__main__":
    main()
