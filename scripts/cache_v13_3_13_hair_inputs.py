"""Freeze the shared PA_04 semantic/registration inputs for the ownership ablation."""
from hashlib import sha256
from unittest.mock import patch

import numpy as np
from PIL import Image

from build_v13_3_13_evidence import RAW, SRC, accessory_for, composite, semantic_masks
import pipelines.uniform_swap.compositor as compositor
from pipelines.uniform_swap.garment_registrar import garment_registrar

OUT = SRC.parents[1] / "pa04_v13_3_13" / "hair_correction"
CACHE = OUT / "shared_inputs.npz"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    source = np.array(Image.open(SRC).convert("RGB"))
    raw = np.array(Image.open(RAW).convert("RGB"))
    parse, identity, garment = semantic_masks(source, "hair_correction_source")
    accessory, _, _ = accessory_for("H", source, parse, identity, garment)
    inputs = {}
    coverage = compositor._apply_complementary_coverage
    blend = compositor._blend_straight_rgba
    register = garment_registrar.compute_registration_matrix

    def capture_coverage(garment_alpha, skin_alpha, joint_alpha, **kwargs):
        inputs.update(garment_alpha=garment_alpha.copy(), skin_alpha=skin_alpha.copy(),
                      joint_alpha=joint_alpha.copy())
        return coverage(garment_alpha, skin_alpha, joint_alpha, **kwargs)

    def capture_blend(base_rgb, base_alpha, top_rgb, top_alpha):
        key = "garment_rgb" if "garment_rgb" not in inputs else "source_rgb"
        inputs[key] = top_rgb.copy()
        return blend(base_rgb, base_alpha, top_rgb, top_alpha)

    def capture_registration(*args, **kwargs):
        result = register(*args, **kwargs)
        inputs["registration"] = result[0].copy()
        return result

    with (patch.object(compositor, "_apply_complementary_coverage", capture_coverage),
          patch.object(compositor, "_blend_straight_rgba", capture_blend),
          patch.object(garment_registrar, "compute_registration_matrix", capture_registration)):
        baseline = composite(source, raw, identity, accessory, "hair_correction_baseline")

    archive = OUT.parent / "CONFIGURATION_H_EVIDENCE/01_composites/08_H_latest.png"
    if not np.array_equal(baseline, np.array(Image.open(archive).convert("RGB"))):
        raise ValueError("Configuration H did not reproduce the archived final RGB.")
    np.savez_compressed(
        CACHE, source=source, baseline=baseline,
        hair=identity["original_hair_mask"], accessory=accessory,
        legacy_accessory=identity["original_accessory_mask"],
        head_neck=identity["authentic_head_neck_mask"], face=identity["original_face_mask"],
        schp=parse["schp_labels"], bisenet=parse["bisenet_parsing"], matte=parse["birefnet_alpha"],
        hair_prob=parse["schp_hair_prob"], cloth_prob=parse["schp_clothing_prob"],
        candidate_sha256=sha256(RAW.read_bytes()).hexdigest(), **inputs,
    )
    print(CACHE)


if __name__ == "__main__":
    main()
