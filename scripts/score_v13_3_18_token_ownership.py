"""Score archived and conservative token policies against reviewed pilot masks."""
import argparse
import json
from pathlib import Path

import numpy as np

from pipelines.uniform_swap.generation_protection import semantic_regions
from pipelines.uniform_swap.hybrid_protection import conservative_regions, expand, token_any
from pipelines.uniform_swap.ontology_registry import BISENET_CLOTH, SCHP_CLOTHING_CLASSES


def evaluate(pilot, destination):
    results = {}
    for annotation in sorted((pilot / "correction_review").glob("pilot-*.npz")):
        cache = pilot / "execution" / annotation.stem / "baseline" / "source_cache.npz"
        with np.load(cache) as data, np.load(annotation) as reference:
            h, w = data["face"].shape
            valid = data["valid_domain"].astype(bool)
            padding = ((0, -h % 16), (0, -w % 16))
            pad = lambda mask: np.pad(mask & valid, padding)
            face = data["face"].astype(bool)
            hair = data["hair"].astype(bool)
            neck = data["head_neck"].astype(bool) & ~face
            ears = np.isin(data["bisenet"], (7, 8))
            matte = data["matte"]
            opaque = matte >= (.90 if matte.max() <= 1 else 230)
            parser_hair = (data["bisenet"] == 17) | (data["schp"] == 2)
            cloth_a = np.isin(data["schp"], tuple(SCHP_CLOTHING_CLASSES))
            cloth_b = np.isin(data["bisenet"], tuple(BISENET_CLOTH))
            union, consensus = cloth_a | cloth_b, cloth_a & cloth_b
            unsure = data["accessory"].astype(bool)
            masks = {}
            for name, weighted in (("B", False), ("C", True)):
                _, _, _, masks[name] = semantic_regions(
                    pad(face), pad(hair), pad(ears), pad(neck), pad(consensus), pad(unsure),
                    pad(consensus) | ~pad(valid), weighted,
                )
            _, _, _, masks["D"] = conservative_regions(
                pad(face & opaque), pad(hair & parser_hair & opaque), pad(ears & opaque),
                pad(neck), pad(union), pad(unsure), pad(union), pad(valid),
            )
            scored = reference["scored"] & ~reference["excluded"] & valid
            garment = reference["garment"] & scored
            mixed_skin_garment = token_any(pad(face | neck)) & token_any(pad(union))
            mixed_hair_garment = token_any(pad(hair)) & token_any(pad(union))
            mixed_background = token_any(pad(face | hair | ears)) & token_any(~pad(opaque))
            incompatible = token_any(pad(union | neck) | ~pad(valid))
            neighbors = np.lib.stride_tricks.sliding_window_view(np.pad(incompatible, 1), (3, 3)).any(axis=(2, 3))
            controls = {}
            for name, weights in masks.items():
                spatial = expand(weights)[:h, :w] > 0
                controls[name] = {
                    "face_pixels": int((face & valid).sum()), "face_kept": int((spatial & face & valid).sum()),
                    "hair_pixels": int((hair & valid).sum()), "hair_kept": int((spatial & hair & valid).sum()),
                    "neck_pixels": int((neck & valid).sum()), "neck_kept": int((spatial & neck & valid).sum()),
                    "reviewed_garment_kept": int((spatial & garment).sum()),
                    "protected_tokens": int((weights > 0).sum()),
                    "mixed_skin_garment_tokens": int(mixed_skin_garment.sum()),
                    "mixed_hair_garment_tokens": int(mixed_hair_garment.sum()),
                    "mixed_head_nonopaque_tokens": int(mixed_background.sum()),
                    "protected_neighboring_neck_or_cloth_tokens": int(((weights > 0) & neighbors).sum()),
                    "head_and_cloth_tokens_kept": int(((weights > 0) & token_any(pad(face | hair | ears))
                                                       & token_any(pad(union))).sum()),
                    "head_and_background_tokens_kept": int(((weights > 0) & token_any(pad(face | hair | ears))
                                                            & token_any(~pad(opaque))).sum()),
                    "objects": {key: {"pixels": int((reference[key] & scored).sum()),
                                      "kept": int((reference[key] & scored & spatial).sum())}
                                for key in reference.files if key.startswith(("bow-", "tie-"))},
                }
            results[annotation.stem] = controls
    destination.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    evaluate(args.pilot, args.output)
