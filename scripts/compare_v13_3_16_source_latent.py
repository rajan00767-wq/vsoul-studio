"""Compare the archived raw Qwen result with one source-guided generation."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cached", type=Path)
    parser.add_argument("generation", type=Path)
    args = parser.parse_args()
    source_path = args.cached / "01_original_source.png"
    source = Image.open(source_path).convert("RGB")
    old = Image.open(args.cached / "02_raw_qwen_candidate.png").convert("RGB")
    new = Image.open(args.generation / "source_guided_candidate.png").convert("RGB")
    if source.size != old.size or source.size != new.size:
        raise ValueError("Comparison requires the same replay dimensions")
    skin = np.asarray(Image.open(args.cached / "09_source_skin_visibility.png")) > 0
    protected = np.asarray(Image.open(args.cached / "06_source_protected_regions.png")) > 0
    source_array = np.asarray(source, dtype=np.int16)
    output = {}
    for name, image in (("archived_raw", old), ("source_latent_raw", new)):
        absolute = np.abs(np.asarray(image, dtype=np.int16) - source_array)
        output[name] = {region: {"mean_absolute_channel_error": float(absolute[mask].mean()),
                                 "exact_rgb_pixels": int((np.all(absolute == 0, axis=2) & mask).sum()),
                                 "pixels": int(mask.sum())}
                        for region, mask in (("source_protected_region", protected), ("source_visible_neck", skin))}
    canvas = Image.new("RGB", (source.width * 3, source.height + 24), "white")
    draw = ImageDraw.Draw(canvas)
    for index, (name, image) in enumerate((("Source", source), ("Archived raw Qwen", old), ("Hard latent protection", new))):
        x = index * source.width
        canvas.paste(image, (x, 24))
        draw.text((x + 9, 6), name, fill="black")
    canvas.save(args.generation / "raw_generation_comparison.png")
    output["source_guided_sha256"] = hashlib.sha256(
        (args.generation / "source_guided_candidate.png").read_bytes()
    ).hexdigest()
    (args.generation / "raw_comparison_metrics.json").write_text(json.dumps(output, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
