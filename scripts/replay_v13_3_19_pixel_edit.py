"""Replay one existing Qwen decode with an immutable source pixel boundary."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw

from pipelines.uniform_swap.ontology_registry import BISENET_PROTECTED_FACE, SCHP_CLOTHING_CLASSES
from pipelines.uniform_swap.pixel_garment_edit import garment_edit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    archive = Path("outputs/production_acceptance/v13_3_15/3ae415e")
    d = Path("outputs/production_acceptance/v13_3_18/D")

    def image(path, mode="RGB"):
        with Image.open(path) as opened:
            return np.asarray(opened.convert(mode))

    source = image(d / "01_original_source.png")
    proposal = image(d / "08_raw_qwen_output.png")
    with np.load(archive / "source_parsing.npz") as saved:
        source_s, source_b = saved["schp"], saved["bisenet"]
    source_cloth = np.isin(source_s, tuple(SCHP_CLOTHING_CLASSES)) & (source_b == 16)
    cloth_disagreement = np.isin(source_s, tuple(SCHP_CLOTHING_CLASSES)) ^ (source_b == 16)
    fg = archive / "foreground"
    source_neck = (source_b == 14) & (image(fg/"source_neck_semantic.png", "L") > 0)
    protected = np.isin(source_b, tuple(BISENET_PROTECTED_FACE)+(17,)) | (source_s == 2)
    protected |= (image(fg/"source_face.png", "L") > 0) | (image(fg/"source_hair.png", "L") > 0)
    uncertain = cloth_disagreement | (image(archive/"source_accessory_candidates.png", "L") > 0)

    import build_v13_3_13_evidence
    from pipelines.uniform_swap.semantic_parser import semantic_parser
    import torch

    start = perf_counter()
    target = semantic_parser.parse_source(proposal, job_id="pixel_edit_319")
    parse_time = perf_counter() - start
    target_b, target_s = target["bisenet_parsing"], target["schp_labels"]
    target_cloth = (target_b == 16) & np.isin(target_s, tuple(SCHP_CLOTHING_CLASSES))
    target_neck = (target_b == 14) & (target_s == 13)
    start = perf_counter()
    final, masks = garment_edit(source, proposal, source_cloth, source_neck, protected,
                                uncertain, target_cloth, target_neck)
    elapsed = perf_counter()-start
    changed = np.any(source != final, axis=2)
    images = {"source": source, "archived_qwen_proposal": proposal, "rejected_preview": final}
    for name, pixels in images.items():
        Image.fromarray(pixels).save(args.output/f"{name}.png")
    for name, pixels in dict(masks, source_neck=source_neck, target_neck=target_neck,
                             source_cloth=source_cloth, target_cloth=target_cloth,
                             protected=protected, uncertain=uncertain).items():
        Image.fromarray(pixels.astype(np.uint8)*255).save(args.output/f"{name}.png")
    bounds = (190, 510, 620, 930)
    sheet = Image.new("RGB", (430*3, 444), "white")
    draw = ImageDraw.Draw(sheet)
    for i, (name, pixels) in enumerate(images.items()):
        sheet.paste(Image.fromarray(pixels).crop(bounds), (430*i, 24))
        draw.text((430*i+6, 5), name.replace("_", " "), fill="black")
    sheet.save(args.output/"collar_comparison.png")
    (args.output/"metrics.json").write_text(json.dumps({
        **{f"{k}_pixels": int(v.sum()) for k,v in masks.items()},
        "protected_rgb_changes": int((changed & protected).sum()),
        "outside_edit_rgb_changes": int((changed & ~masks["editable"]).sum()),
        "source_cloth_pixels": int(source_cloth.sum()),
        "source_cloth_retained_pixels": int((source_cloth & ~changed).sum()),
        "cloth_parser_disagreement_pixels": int(cloth_disagreement.sum()),
        "parse_seconds": parse_time, "edit_seconds": elapsed,
        "parse_peak_allocated_mib": torch.cuda.max_memory_allocated()/2**20 if torch.cuda.is_available() else None,
    }, indent=2))


if __name__ == "__main__":
    main()
