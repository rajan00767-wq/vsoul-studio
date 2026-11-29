"""Deterministic V13.3.16 comparison from already cached V13.3.15 evidence."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw

from pipelines.uniform_swap.ontology_registry import BISENET_CLOTH, SCHP_CLOTHING_CLASSES
from pipelines.uniform_swap.source_first_transfer import transfer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cached", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cached = args.cached
    previous = cached / "foreground"
    args.output.mkdir(parents=True, exist_ok=True)
    protocol = json.loads((cached / "metrics.json").read_text())
    for name, expected in protocol["sha256"].items():
        if hashlib.sha256((cached / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Cached input hash mismatch: {name}")

    def read(name, folder=previous):
        with Image.open(folder / f"{name}.png") as image:
            return np.array(image)

    def save(name, pixels):
        if pixels.dtype == bool:
            pixels = pixels.astype(np.uint8) * 255
        Image.fromarray(pixels).save(args.output / f"{name}.png")

    source = read("source", cached)
    candidate = read("generated_candidate", cached)
    control = read("final_composite")
    target = read("offline_v13_3_14_candidate_02_registered_candidate")
    matte = read("source_matte")
    with np.load(cached / "source_parsing.npz") as parsed:
        schp, bisenet = parsed["schp"], parsed["bisenet"]
        raw_matte = parsed["matte"]
    with np.load(previous / "registration_and_parsing.npz") as geom:
        cx, chin, fw, fh = geom["source_geometry"]
        target_bisenet, target_schp = geom["target_bisenet"], geom["target_schp"]
        target_cloth = np.isin(target_bisenet, tuple(BISENET_CLOTH)) | np.isin(target_schp, tuple(SCHP_CLOTHING_CLASSES))
        h, w = matte.shape
        raw_target_neck = (target_bisenet == 14) & ~target_cloth
        target_neck = cv2.warpAffine(raw_target_neck.astype(np.uint8), geom["matrix"],
                                     (w, h), flags=cv2.INTER_NEAREST) > 0
    fabric = read("target_fabric")
    target_matte = read("registered_target_matte")
    face = read("source_face") > 0
    neck = read("source_neck_semantic") > 0
    hair = read("source_hair") > 0
    accessory = read("source_accessory_candidates", cached) > 0
    valid = read("invalid_registration") == 0
    background = np.full_like(source, control[0, 0])
    source_background = np.median(source[raw_matte < 10], axis=0)

    output = {"revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
              "cached_revision": protocol["revision"], "source_inputs": protocol["archived_input_sha256"],
              "controls": {"A": "archived V13.3.15, existing validator results retained",
                           "B": "source-first semantic union",
                           "C": "source-first with bounded collar fit and a conditional target-skin underlay"}}
    roi_rows, roi_cols = np.ogrid[:h, :w]
    roi = (roi_rows >= chin) & (roi_rows < chin + fh * .78) & (np.abs(roi_cols - cx) < fw * .43)
    interior_face = cv2.erode(face.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    output["control_A"] = {"neck_corridor_low_alpha_px": int((roi & (read("subject_alpha") < 35)).sum()),
                           "whole_frame_low_alpha_px": int((read("subject_alpha") < 35).sum())}
    trials = []
    for name, adaptive in (("B", False), ("C", True)):
        start = time.perf_counter()
        trial = transfer(source, target, matte, face, neck, hair, accessory, fabric, target_neck,
                         target_matte, valid, int(chin), fh, background, adaptive=adaptive,
                         source_background=source_background, source_labels=(schp, bisenet))
        trials.append(trial)
        output[name] = {
            "elapsed_ms": (time.perf_counter() - start) * 1000, "geometry": trial["geometry"],
            "face_interior_changed_vs_source_px": int(((trial["flat"] != source).any(axis=2) & interior_face).sum()),
            "neck_corridor_low_alpha_px": int((roi & (trial["alpha"] < 35)).sum()),
            "newly_exposed_proposed_px": int(trial["exposed"].sum()),
            "target_skin_added_px": int(np.count_nonzero(trial["target_skin_alpha"])),
            "garment_fragments_excluded_px": int(trial["garment_fragments"].sum()),
            "transition_px": int(np.count_nonzero(trial["transition"])),
            "requires_review": True,
        }

    prior_source_alpha = read("offline_v13_3_14_candidate_05_visible_skin_alpha")
    underlay = read("target_neck")
    source_depth = cv2.distanceTransform((prior_source_alpha > 0).astype(np.uint8), cv2.DIST_L2, 5)
    boundary = (source_depth > 0) & (source_depth < fh * .075)
    semantic = neck & ~face
    opaque_overlap = semantic & (prior_source_alpha >= 225) & (underlay >= 225)
    observed = cv2.GaussianBlur(opaque_overlap.astype(np.float32), (0, 0), max(2.0, fh * .075)) >= .02
    stages = {"source_boundary": boundary & neck, "target_neck_support": underlay > 0,
              "neck_intersection": neck & (underlay > 0),
              "semantic_exclusions_applied": semantic & (underlay > 0),
              "valid_warp": semantic & (underlay > 0) & valid,
              "opaque_overlap": opaque_overlap,
              "opaque_overlap_near_boundary": opaque_overlap & boundary,
              "exact_target_alpha_255_in_boundary_overlap": opaque_overlap & boundary & (underlay == 255),
              "observed_exact_alpha_255_near_boundary": opaque_overlap & boundary & observed & (underlay == 255),
              "nonzero_fade": read("neck_transition") > 0}
    output["v13_3_15_transition_counts"] = {key: int(value.sum()) for key, value in stages.items()}

    ear = read("earring_candidates", cached) > 0
    bow = read("unwanted_accessory_candidates") > 0
    dual_cloth = np.isin(schp, tuple(SCHP_CLOTHING_CLASSES)) & np.isin(bisenet, tuple(BISENET_CLOTH))
    silhouette_depth = cv2.distanceTransform((matte > 20).astype(np.uint8), cv2.DIST_L2, 5)
    output["accessory_attribution"] = {
        "ear_lobe_overlap": int((ear & np.isin(bisenet, (7, 8))).sum()),
        "source_accessory_dual_cloth_overlap": int((accessory & dual_cloth).sum()),
        "unwanted_bow_on_translucent_silhouette": int((bow & (read("subject_alpha") < 255) & (silhouette_depth <= 4)).sum()),
    }
    overlay = source.copy()
    overlay[accessory] = (255, 100, 0)
    overlay[ear] = (255, 0, 150)
    overlay[bow] = (40, 220, 255)

    b, c = trials
    outputs = {
        "01_original_source": source, "02_raw_qwen_candidate": candidate,
        "03_existing_v13_3_15": control, "04_source_first_composite": b["flat"],
        "05_adaptive_collar_composite": c["flat"], "06_source_protected_regions": c["protected"],
        "07_target_garment_registration": c["registered"], "08_target_collar_contact": c["collar"],
        "09_source_skin_visibility": c["visible_neck"], "10_newly_exposed_skin": c["exposed"],
        "11_valid_skin_overlap": c["overlap"], "12_neck_transition": c["transition"],
        "13_foreground_alpha": c["alpha"], "14_accessory_candidate_overlay": overlay,
        "15_final_composite": c["flat"],
    }
    for name, pixels in outputs.items():
        save(name, pixels)
    for name, box in (("16_visual_comparison", (0, 0, w, h)),
                      ("neck_collar_detail", (cx-fw*.75, chin-fh*.23, cx+fw*.75, chin+fh*.88)),
                      ("hairline_jaw_detail", (cx-fw*.76, chin-fh*1.20, cx+fw*.76, chin+fh*.10))):
        box = tuple(round(value) for value in box)
        width, height = box[2]-box[0], box[3]-box[1]
        sheet = Image.new("RGB", (width*5, height+22), "white")
        draw = ImageDraw.Draw(sheet)
        for index, (label, pixels) in enumerate(zip(("Source", "Qwen", "A", "B", "C"), (source, candidate, control, b["flat"], c["flat"]))):
            sheet.paste(Image.fromarray(pixels).crop(box), (index*width, 22))
            draw.text((index*width+7, 4), label, fill="black")
        sheet.save(args.output / f"{name}.png")
    output["control_A"]["existing_defects"] = protocol["foreground"]["defects"]
    output["sha256"] = {file.name: hashlib.sha256(file.read_bytes()).hexdigest() for file in args.output.glob("*.png")}
    (args.output / "metrics.json").write_text(json.dumps(output, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
