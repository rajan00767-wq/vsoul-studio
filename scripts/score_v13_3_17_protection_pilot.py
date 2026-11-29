"""Evaluate the packed protection grid on four previously approved cached pilots."""
import argparse
import json
from pathlib import Path

import numpy as np

from pipelines.uniform_swap.generation_protection import semantic_regions
from pipelines.uniform_swap.ontology_registry import BISENET_CLOTH, SCHP_CLOTHING_CLASSES


def analyze(pilot):
    cases = {}
    for annotated in sorted((pilot / "correction_review").glob("pilot-*.npz")):
        cache = pilot / "execution" / annotated.stem / "baseline" / "source_cache.npz"
        with np.load(cache) as image, np.load(annotated) as labels:
            h, w = image["face"].shape
            valid = image["valid_domain"].astype(bool)
            shape = ((0, -h % 16), (0, -w % 16))

            def padded(mask):
                return np.pad(mask & valid, shape)

            face = image["face"].astype(bool)
            hair = image["hair"].astype(bool)
            neck = image["head_neck"].astype(bool) & ~face
            ear = np.isin(image["bisenet"], (7, 8))
            cloth = np.isin(image["schp"], tuple(SCHP_CLOTHING_CLASSES)) & np.isin(image["bisenet"], tuple(BISENET_CLOTH))
            uncertainty = image["accessory"].astype(bool)
            _, _, _, weight = semantic_regions(
                padded(face), padded(hair), padded(ear), padded(neck), padded(cloth),
                padded(uncertainty), padded(cloth) | np.pad(~valid, shape, constant_values=True),
                True,
            )
            spatial = np.repeat(np.repeat(weight, 16, axis=0), 16, axis=1)[:h, :w]
            scored = labels["scored"] & ~labels["excluded"] & valid
            cases[annotated.stem] = {
                "annotated_original_garment_positive_weight_px": int(((spatial > 0) & labels["garment"] & scored).sum()),
                "consensus_cloth_positive_weight_px": int(((spatial > 0) & cloth).sum()),
                "genuine_object_mask_coverage": {
                    name: {"reference_px": int((labels[name] & scored).sum()),
                           "any_protection_px": int((labels[name] & scored & (spatial > 0)).sum()),
                           "full_protection_px": int((labels[name] & scored & (spatial == 1)).sum())}
                    for name in labels.files if name.startswith(("bow-", "tie-"))
                },
            }
    return cases


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(analyze(args.pilot), indent=2), encoding="utf-8")
