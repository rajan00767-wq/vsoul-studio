"""Run the ownership experiment on existing positive and negative fixtures."""
import json
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from align_v13_3_13_hair_annotations import OUT
from pipelines.uniform_swap.accessory_discovery import run
from pipelines.uniform_swap.experimental_hair_ownership import resolve_hair_ownership
from tests.fixtures_accessory import all_fixtures, pos_long_braid_over_garment, pos_partially_occluded
from tests.fixtures_accessory_v2 import all_fixtures_v2
from tests.test_accessory_v2 import _ev


def measure(fixture, rgb=None, hair=None, name=None):
    rgb = fixture.rgb if rgb is None else rgb
    hair = fixture.hair_mask if hair is None else hair
    face, garment = fixture.face_mask, fixture.garment_mask
    evidence = _ev(fixture)
    accessory = run(evidence, enable_texture_evidence=True)["accessory_mask"]
    args = {
        "hair": hair, "accessory": accessory, "legacy_accessory": accessory,
        "schp": np.where(face, 13, np.where(hair, 2, np.where(garment, 5, 0))),
        "bisenet": np.where(face, 1, np.where(hair, 17, np.where(garment, 16, 0))),
        "matte": fixture.foreground_alpha, "face": face, "head_neck": face,
        "garment_alpha": garment.astype(np.uint8) * 255, "mode": "D",
    }
    result = resolve_hair_ownership(rgb, **args)
    return {
        "name": name or fixture.name,
        "forbidden_accessory_before": int((accessory & fixture.forbidden).sum()),
        "forbidden_identity_after": int(((result.hair | result.accessory) & fixture.forbidden).sum()),
        "bow_baseline_retained": int((accessory & fixture.accessory_truth).sum()),
        "bow_corrected_retained": int((result.accessory & fixture.accessory_truth).sum()),
        "bow_truth_px": int(fixture.accessory_truth.sum()),
        "hair_truth_px": int(hair.sum()),
        "hair_lost_px": int((hair & ~result.hair).sum()),
    }


def main():
    reports = [measure(fixture) for fixture in all_fixtures() + all_fixtures_v2()]
    fixture = pos_partially_occluded()
    for name, colour in (("blond_hair", (192, 161, 103)), ("red_hair", (149, 65, 39)),
                         ("grey_hair", (150, 150, 150))):
        rgb = fixture.rgb.copy()
        rgb[fixture.hair_mask] = colour
        reports.append(measure(fixture, rgb=rgb, name=name))
    fixture = pos_long_braid_over_garment()
    thin = cv2.erode(fixture.hair_mask.astype(np.uint8), np.ones((13, 13), np.uint8)).astype(bool)
    # Retain an explicit one-pixel strand from the original lateral braid.
    for y in np.flatnonzero(fixture.hair_mask.any(axis=1)):
        xs = np.flatnonzero(fixture.hair_mask[y])
        thin[y, xs[len(xs) // 2]] = True
    reports.append(measure(fixture, hair=thin, name="thin_braid_and_single_pixel_strand"))
    gradient = np.linspace(.48, 1.45, fixture.rgb.shape[1])[None, :, None]
    lit = np.clip(fixture.rgb * gradient, 0, 255).astype(np.uint8)
    reports.append(measure(fixture, rgb=lit, name="strong_side_lighting"))
    (OUT / "fixture_metrics.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")
    for report in reports:
        print(report)


if __name__ == "__main__":
    main()
