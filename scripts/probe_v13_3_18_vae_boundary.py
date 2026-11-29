"""Measure how a perturbation confined to one image tile affects packed VAE tokens."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from diffusers import AutoencoderKLQwenImage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    with Image.open(args.source) as source:
        crop = np.asarray(source.convert("RGB").crop((336, 704, 432, 800))).copy()
    changed = crop.copy()
    changed[48:64, 48:64] = np.array((32, 42, 62), np.uint8)
    vae = AutoencoderKLQwenImage.from_pretrained(
        Path("models/qwen_image_edit/vae").resolve().as_posix(), local_files_only=True,
        torch_dtype=torch.float32,
    ).eval()

    def encode(rgb):
        tensor = torch.from_numpy(rgb).permute(2, 0, 1)[None, :, None].float() / 127.5 - 1
        with torch.inference_mode():
            return vae.encode(tensor).latent_dist.mode()[0, :, 0].numpy()

    delta = np.abs(encode(changed) - encode(crop))
    if delta.shape[-2:] != (12, 12):
        raise RuntimeError(f"Unexpected VAE latent shape {delta.shape}")
    # Same 2×2 grouping used by the Qwen packed latent grid.
    grid = delta.reshape(delta.shape[0], 6, 2, 6, 2).mean(axis=(0, 2, 4))
    outside = grid.copy()
    outside[3, 3] = 0
    args.output.write_text(json.dumps({
        "crop_xyxy": [336, 704, 432, 800], "edited_token_yx": [3, 3],
        "packed_grid_mean_abs_latent_change": grid.tolist(),
        "outside_tiles_changed_at_1e-5": int((outside > 1e-5).sum()),
        "outside_tiles": 35,
        "max_outside_change": float(outside.max()),
        "center_change": float(grid[3, 3]),
        "scope": "One 96x96 CPU crop, deterministic posterior mode, no denoising",
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
