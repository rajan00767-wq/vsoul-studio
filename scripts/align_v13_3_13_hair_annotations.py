from hashlib import sha256
from pathlib import Path
import json
import sys
import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipelines.uniform_swap.image_normalizer import remove_collage_borders_and_labels

BASE = ROOT / "outputs/production_acceptance/pa04_v13_3_13"
OUT = BASE / "hair_correction"
NATIVE = ROOT / "test_dataset/test_images/T016-T020/no_bows.png"
NORMALIZED = BASE.parent / "PA_04_NoBows_Vest_debug/02_normalized_source.png"
COUNTS = dict(scalp_hair=111344, upper_braid=44968, lower_braid=23629,
              bow_complete=23657, original_dress=252829, exposed_skin=382007,
              ambiguous=7234, overlap_contested=2205)


def read(path):
    with Image.open(path) as image:
        return np.array(image)


def save(name, image, *, directory=OUT):
    if image.dtype == bool:
        image = image.astype(np.uint8) * 255
    Image.fromarray(image).save(directory / (name + ".png"))


def align():
    OUT.mkdir(parents=True, exist_ok=True)
    expected_hash = "1cdaab9831141cd9e27540db5e3ab4b1a5b683a0f377f19277b20f59f4789e44"
    assert sha256(NATIVE.read_bytes()).hexdigest() == expected_hash
    source_image = Image.open(NATIVE).convert("RGB")
    source, norm = np.asarray(source_image), read(NORMALIZED)
    h, w = norm.shape[:2]
    width, height = source_image.size
    trimmed, trim_meta = remove_collage_borders_and_labels(source_image)
    top, bottom, trim_left, trim_right = trim_meta["trimmed"]
    crop_width = round(trimmed.height * w / h)
    # The retained ingestion trace records an aspect crop and no preprocessing stage.
    # Recover the missing integer offset by equality against the stored RGB.
    matches = []
    for left in range(trim_left, width - trim_right - crop_width + 1):
        box = (left, top, left + crop_width, height - bottom)
        replay = source_image.crop(box).resize((w, h), Image.Resampling.LANCZOS)
        if np.array_equal(np.asarray(replay), norm):
            matches.append(box)
    if len(matches) != 1:
        raise ValueError(f"Expected a unique RGB-exact crop. Found {matches}")

    export = BASE / "annotation_studio/export"
    manifest = json.loads((export / "annotation_manifest.json").read_text(encoding="utf-8"))
    assert manifest["source"]["sha256"] == expected_hash
    raw = {name: read(export / "masks" / f"{name}.png") > 0
           for name in COUNTS if name != "overlap_contested"}
    raw["overlap_contested"] = read(export / "overlap_contested.png") > 0
    if {name: int(mask.sum()) for name, mask in raw.items()} != COUNTS:
        raise ValueError("Annotation masks differ from the approved pixel counts.")
    x1, y1, x2, y2 = matches[0]
    processed = {name: cv2.resize(mask[y1:y2, x1:x2].astype(np.uint8), (w, h),
                                  interpolation=cv2.INTER_NEAREST_EXACT) > 0
                 for name, mask in raw.items()}
    colours = {
        "scalp_hair": (0, 126, 255), "upper_braid": (0, 173, 255), "lower_braid": (0, 203, 236),
        "bow_complete": (251, 0, 160), "original_dress": (255, 220, 0), "exposed_skin": (0, 222, 120),
        "ambiguous": (255, 48, 40), "overlap_contested": (255, 255, 255),
    }
    for name, frame, masks in (("native", source, raw), ("processing", norm, processed)):
        overlay = frame.copy()
        for label, colour in colours.items():
            mask = masks[label]
            overlay[mask] = (frame[mask] * .55 + np.asarray(colour) * .45).astype(np.uint8)
        save(f"alignment_{name}", overlay)
    report = {
        "source_sha256": expected_hash,
        "annotation_path": str(export.relative_to(ROOT)),
        "native_size": [width, height], "processing_size": [w, h],
        "crop_xyxy": list(matches[0]), "scale_xy": [w / crop_width, h / trimmed.height],
        "padding_xy": [0, 0], "rgb_exact": True,
        "native_px": COUNTS, "processing_px": {k: int(v.sum()) for k, v in processed.items()},
        "unlabelled_is_unknown": True,
    }
    np.savez_compressed(OUT / "aligned_annotations.npz", **processed)
    (OUT / "alignment.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    align()
