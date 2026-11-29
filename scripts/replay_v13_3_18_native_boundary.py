"""Evaluate a minimal native-resolution restoration of one conservative decode."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw

from pipelines.uniform_swap.hybrid_protection import restore_native_boundary
from pipelines.uniform_swap.ontology_registry import BISENET_PROTECTED_FACE, SCHP_CLOTHING_CLASSES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("decoded_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    d = args.decoded_dir
    archive = Path("outputs/production_acceptance/v13_3_15/3ae415e")
    foreground = archive / "foreground"

    def load(path):
        return np.asarray(Image.open(path).convert("RGB"))

    def plane(path):
        return np.asarray(Image.open(path).convert("L"))

    raw_path = d / "08_raw_qwen_output.png"
    source = load(d / "01_original_source.png")
    raw = load(raw_path)
    if raw.shape != source.shape:
        raise ValueError("Native restoration requires equal source and target dimensions")

    # Use only the installed, cached production parsing models.
    import build_v13_3_13_evidence
    from pipelines.uniform_swap.semantic_parser import semantic_parser

    began = perf_counter()
    target = semantic_parser.parse_source(raw, job_id="v13_3_18_D_native_restore")
    parse_seconds = perf_counter() - began
    import torch
    parse_gpu_peak_mib = (torch.cuda.max_memory_allocated() / 2**20
                          if torch.cuda.is_available() else None)
    target_b, target_s, target_matte = (target[key] for key in ("bisenet_parsing", "schp_labels", "birefnet_alpha"))
    bg = (target_matte < 16) & (target_b == 0) & (target_s == 0)
    head_target = np.isin(target_b, tuple(BISENET_PROTECTED_FACE) + (17,)) | (target_s == 2)

    with np.load(archive / "source_parsing.npz") as parsed:
        source_s, source_b, source_matte = parsed["schp"], parsed["bisenet"], parsed["matte"]
    source_neck = (source_b == 14) | (plane(foreground / "source_neck_semantic.png") > 0)
    target_neck = target_b == 14
    neck = source_neck | target_neck
    source_cloth = (source_b == 16) | np.isin(source_s, tuple(SCHP_CLOTHING_CLASSES))
    target_cloth = (target_b == 16) | np.isin(target_s, tuple(SCHP_CLOTHING_CLASSES))
    cloth = source_cloth | target_cloth
    source_face = plane(foreground / "source_face.png") > 0
    source_hair = (plane(foreground / "source_hair.png") > 0) & ((source_s == 2) | (source_b == 17))
    source_head = source_face | source_hair | np.isin(source_b, (7, 8))
    held = plane(d / "08a_native_protected_footprint.png") > 0
    uncertain = plane(archive / "source_accessory_candidates.png") > 0
    blocked = neck | cloth | uncertain

    candidates = source[source_matte < 8].astype(np.float32)
    background = np.median(candidates, axis=0) if len(candidates) else None
    if background is not None and np.mean(np.max(np.abs(candidates - background), axis=1) <= 12) < .95:
        background = None

    began = perf_counter()
    restored, opacity, source_rgb = restore_native_boundary(
        source, raw, source_matte, source_head, head_target, bg, blocked, held, background,
    )
    restore_time = perf_counter() - began
    changed = np.any(raw != restored, axis=2)
    if np.any(changed & blocked):
        raise AssertionError("Restoration altered garment, neck, or uncertain ownership")
    Image.fromarray(restored).save(args.output / "10_final_candidate_preview.png")
    Image.fromarray(opacity).save(args.output / "09_source_boundary_opacity.png")
    Image.fromarray(np.dstack((source_rgb, opacity))).save(args.output / "09_source_boundary_straight_rgba.png")
    Image.fromarray((blocked * 255).astype(np.uint8)).save(args.output / "09_blocked_neck_garment_uncertainty.png")
    Image.fromarray(((target_neck & ~source_neck) * 255).astype(np.uint8)).save(
        args.output / "09_target_only_neck_evidence.png"
    )

    with np.load(foreground / "registration_and_parsing.npz") as geometry:
        x, y, width, height = geometry["source_geometry"]
    previous = Path("outputs/production_acceptance/v13_3_17")
    frames = [("Source", source), ("A unprotected", load(previous / "A/08_raw_qwen_output.png")),
              ("B hard", load(previous / "B_retry/08_raw_qwen_output.png")),
              ("C weighted", load(previous / "C/08_raw_qwen_output.png")), ("D conservative", raw),
              ("E native boundary", restored)]
    for name, rect in {
        "11_neck_collar_comparison": (x-width*.76, y-height*.18, x+width*.76, y+height*.88),
        "12_face_hair_comparison": (x-width, y-height*1.18, x+width, y+height*.12),
    }.items():
        rect = tuple(round(value) for value in rect)
        w, h = rect[2]-rect[0], rect[3]-rect[1]
        sheet = Image.new("RGB", (w*len(frames), h+22), "white")
        draw = ImageDraw.Draw(sheet)
        for index, (label, frame) in enumerate(frames):
            sheet.paste(Image.fromarray(frame).crop(rect), (w*index, 22))
            draw.text((w*index+4, 4), label, fill="black")
        sheet.save(args.output / f"{name}.png")
    comparable_neck = plane(foreground / "source_neck.png") > 0

    def rgb_error(rgb):
        difference = np.abs(rgb.astype(np.int16) - source)
        return {name: float(difference[mask].mean())
                for name, mask in (("face", source_face), ("hair", source_hair), ("source_neck", comparable_neck))}

    (args.output / "metrics.json").write_text(json.dumps({
        "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "input_sha256": hashlib.sha256(raw_path.read_bytes()).hexdigest(),
        "D_rgb_error": rgb_error(raw), "E_rgb_error": rgb_error(restored),
        "support_pixels": int((opacity > 0).sum()), "changed_pixels": int(changed.sum()),
        "changed_cloth_pixels": int((cloth & changed).sum()), "changed_neck_pixels": int((neck & changed).sum()),
        "changed_uncertain_accessory_pixels": int((uncertain & changed).sum()),
        "d_target_neck_pixels": int(target_neck.sum()),
        "target_neck_on_source_cloth_pixels": int((target_neck & source_cloth).sum()),
        "source_neck_covered_by_target_cloth_pixels": int((source_neck & target_cloth).sum()),
        "overlapping_neck_semantic_pixels": int((source_neck & target_neck).sum()),
        "parse_seconds": parse_seconds, "restoration_seconds": restore_time,
        "parse_gpu_peak_allocated_mib": parse_gpu_peak_mib,
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
