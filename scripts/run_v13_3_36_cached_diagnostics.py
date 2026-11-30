"""Analyze V13.3.35 photographs without generating a new portrait."""
import argparse
import json
from time import perf_counter

import cv2
import numpy as np
from PIL import Image, ImageDraw

from prepare_v13_3_36_reference import DEST, EVIDENCE, digest
from v13_3_25_batch import face_provider
from v13_3_26_delivery import composite, framing_plan, normalized_alpha, render_passport, validate_background
from v13_3_27_edges import _nearest, decontaminate

BASELINE = EVIDENCE / "v13_3_35"


def read(path):
    return np.asarray(Image.open(path).convert("RGB"))


def clean_edge(rgb, matte):
    """Remove supported background admixture at mixed pixels, keeping alpha intact."""
    alpha = normalized_alpha(matte)
    opaque = alpha >= .995
    clear = alpha <= .005
    if not opaque.any() or not clear.any():
        return rgb.copy(), np.zeros(alpha.shape, bool)
    fd, foreground = _nearest(rgb, opaque)
    bd, background = _nearest(rgb, clear)
    weight = alpha[..., None]
    observed = rgb.astype(np.float32)
    background_component = background - foreground
    expected = foreground + (1 - weight) * background_component
    eligible = ((alpha >= .40) & (alpha <= .96) & (fd <= 4) & (bd <= 4)
                & (np.max(np.abs(observed - expected), axis=2) <= 8)
                & (np.max(background_component, axis=2) >= 42)
                & (np.min(background_component, axis=2) >= 0)
                & (np.min(background, axis=2) >= 220))
    corrected = rgb.copy()
    shift = np.clip((1 - weight) * background_component, 0, 38)
    corrected[eligible] = np.rint(np.maximum(observed - shift, 0))[eligible].astype(np.uint8)
    return corrected, eligible


def compare_face(images, face_detector):
    eye_targets = np.float32([[60, 75], [132, 75]])
    views = []
    densities = []
    for rgb in images:
        observation = face_detector.inspect(rgb[..., ::-1].copy())
        if observation.status != "observed":
            raise ValueError(f"Face unavailable: {observation.status}")
        eyes = observation.landmarks[:2].astype(np.float32)
        eyes = eyes[np.argsort(eyes[:, 0])]
        vertical = np.array([-(eyes[1, 1] - eyes[0, 1]), eyes[1, 0] - eyes[0, 0]])
        matrix = cv2.getAffineTransform(np.vstack((eyes, eyes[0] + vertical)).astype(np.float32),
                                        np.vstack((eye_targets, [60, 147])).astype(np.float32))
        face = cv2.warpAffine(rgb, matrix, (192, 190), flags=cv2.INTER_LINEAR)
        gray = cv2.cvtColor(face, cv2.COLOR_RGB2GRAY)
        # This measures local contrast at a fixed display size, including texture and any noise.
        densities.append(round(float(cv2.Laplacian(gray[86:107, 49:68], cv2.CV_32F).std()), 3))
        views.append(face)
    return views, densities


def panel(path, items):
    width, height = items[0][1].size
    canvas = Image.new("RGB", (len(items) * (width + 4), height + 24), "#eeeeee")
    labels = ImageDraw.Draw(canvas)
    for index, (label, image) in enumerate(items):
        x = index * (width + 4)
        labels.text((x + 3, 4), label, fill="black")
        canvas.paste(image, (x, 24))
    canvas.save(path)


def run(size=(384, 480), dpi=240):
    started = perf_counter()
    detector = face_provider()
    records = {}
    raw_boy_path = BASELINE / "qwen_badge_free_boy_a_corrected.png"
    boy = read(raw_boy_path)
    raw_face = detector.inspect(boy[..., ::-1].copy())
    original_labels = {"boy": "casual_shirt.png", "braids": "18650.png",
                       "earrings": "codex-clipboard-f933417d-e70b-4eed-b957-c25b6bfcb9d4.png"}
    for case, filename in original_labels.items():
        config = BASELINE / f"qwen_badge_free_{case}_a"
        original = read(config.with_name(config.name + "_original.png"))
        raw = read(config.with_name(config.name + "_corrected.png"))
        resize = np.asarray(Image.fromarray(original).resize(raw.shape[1::-1], Image.Resampling.LANCZOS))
        images = [original, resize, raw]
        labels = ["Original", "Resize only", "Qwen raw"]
        if case == "boy":
            images.append(read(BASELINE / "finished_review/white" / filename))
            labels.append("Finished crop")
        faces, detail = compare_face(images, detector)
        panel(DEST / f"{case}_texture_comparison.png", list(zip(labels, map(Image.fromarray, faces))))
        source_result = json.loads(config.with_name(config.name + "_result.json").read_bytes())
        records[case] = {"left_cheek_laplacian_std": dict(zip(labels, detail)),
                         "v35_sface_cosine": source_result["sface_diagnostic"]}
        original_neck_y = {"boy": (0.64, .89), "braids": (.42, .64), "earrings": (.45, .59)}[case]
        raw_neck_y = {"boy": (.63, .90), "braids": (.45, .68), "earrings": (.45, .64)}[case]
        closeups = []
        for label, rgb, (top, bottom) in (("Original", original, original_neck_y), ("Qwen raw", raw, raw_neck_y)):
            height, width = rgb.shape[:2]
            crop = Image.fromarray(rgb).crop((round(width * .25), round(height * top),
                                             round(width * .75), round(height * bottom)))
            closeups.append((label, crop.resize((256, 154), Image.Resampling.LANCZOS)))
        panel(DEST / f"{case}_raw_collar_comparison.png", closeups)

    matte_path = BASELINE / "finished_review/alpha.png"
    alpha = np.asarray(Image.open(matte_path), dtype=np.uint16)
    current, _ = decontaminate(boy, alpha)
    candidate, eligible = clean_edge(boy, alpha)
    changed = np.any(current != candidate, axis=2)
    prior = json.loads((BASELINE / "finished_review/receipt.json").read_bytes())
    eyes = raw_face.landmarks[:2].mean(axis=0)
    plan = framing_plan(alpha, eyes, float(raw_face.box[3]), 1., size=size, headroom=.07, chest=1.16)
    existing = prior["framing"]
    chosen = plan if plan["status"] == "framing_pass" else None
    comparisons = []
    edge_slice = (351, 53, 374, 92)
    edge_change = np.where(eligible, np.abs(candidate.astype(np.int16) - current).sum(axis=2), 0)
    sample_y, sample_x = np.unravel_index(edge_change.argmax(), edge_change.shape)
    sample = {"xy": [int(sample_x), int(sample_y)], "alpha_16bit": int(alpha[sample_y, sample_x]),
              "raw_rgb": boy[sample_y, sample_x].tolist(), "composites": {}}
    for label, color in (("white", "white"), ("blue", "blue"), ("custom", "#E8F0F8")):
        before = composite(current, alpha, color)
        after = composite(candidate, alpha, color)
        if not validate_background(after, alpha, color):
            raise ValueError(f"Composition failed for {label}")
        sample["composites"][label] = {
            "prior_rgb": before.getpixel((sample_x, sample_y)),
            "trial_rgb": after.getpixel((sample_x, sample_y)),
        }
        comparison = []
        for name, im in (("Raw", Image.fromarray(boy)), ("Alpha", Image.fromarray((alpha / 257).astype(np.uint8))),
                         ("Prior", before), ("Trial", after)):
            crop = im.crop(edge_slice).resize((115, 195), Image.Resampling.NEAREST).convert("RGB")
            comparison.append((f"{label} {name}", crop))
        panel(DEST / f"{label}_edge_comparison.png", comparison)
        if chosen is None:
            continue
        preview = render_passport(after, chosen["crop_box"], color, size=size)
        directory = DEST / "cached_review" / label
        directory.mkdir(parents=True, exist_ok=True)
        preview.save(directory / "casual_shirt.png", dpi=(dpi, dpi))
        if label == "blue":
            comparisons = [("V13.3.35 blue", Image.open(BASELINE / "finished_review/blue/casual_shirt.png")),
                           ("V13.3.36 cached trial", preview)]
    if comparisons:
        panel(DEST / "framing_comparison.png", comparisons)
    (DEST / "diagnostics.json").write_text(json.dumps({
        "face": records,
        "edge": {"eligible_pixels": int(eligible.sum()),
                 "changed_vs_v35_pixels": int(changed.sum()),
                 "alpha_unchanged": True, "sample": sample,
                 "raw_sha256": digest(raw_boy_path), "matte_sha256": digest(matte_path)},
        "framing": {"v35": existing, "more_chest_trial": plan, "preview_plan": chosen,
                    "size": size, "dpi": dpi, "status": "review_required"},
        "cpu_seconds": perf_counter() - started, "gpu_inference": False,
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, nargs=2, default=(384, 480), metavar=("WIDTH", "HEIGHT"))
    parser.add_argument("--dpi", type=int, default=240)
    args = parser.parse_args()
    if min(*args.size, args.dpi) <= 0:
        parser.error("Dimensions and DPI must be positive")
    run(tuple(args.size), args.dpi)
