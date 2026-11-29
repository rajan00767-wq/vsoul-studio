"""Export visual and numerical attribution from an existing V13.3.15 replay."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw


def analyze(root):
    trial = root / "foreground"

    def read(name, directory=trial):
        return np.asarray(Image.open(directory / f"{name}.png"))

    def save(name, mask):
        Image.fromarray(mask.astype(np.uint8) * 255).save(root / f"{name}.png")

    def outline(rgb, mask, colour):
        edge = mask & ~(cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
        rgb[edge] = colour

    geometry = np.load(trial / "registration_and_parsing.npz")
    cx, chin, fw, fh = geometry["source_geometry"]
    alpha = read("subject_alpha")
    h, w = alpha.shape
    rows, cols = np.ogrid[:h, :w]
    neck_roi = (rows >= chin) & (rows < chin + fh * .85) & (np.abs(cols - cx) < fw)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(
        (alpha < 35).astype(np.uint8), connectivity=8
    )
    border = np.unique(np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1])))
    holes = (labels > 0) & ~np.isin(labels, border)
    save("internal_uncovered_regions", holes)
    evidence = {}
    candidates = {
        "source_neck_semantic": read("source_neck_semantic") > 0,
        "source_matte": read("source_matte") >= 225,
        "target_neck_semantic": read("target_neck_semantic") > 0,
        "target_matte": read("registered_target_matte") >= 225,
        "target_fabric": read("target_fabric") > 0,
        "invalid_registration": read("invalid_registration") > 0,
        "source_hair": read("source_hair") > 0,
        "source_accessory": read("source_accessory") > 0,
    }
    for side, half in (("left", cols < cx), ("right", cols >= cx)):
        gap = holes & half & neck_roi
        save(f"{side}_gap", gap)
        evidence[side] = {"pixels": int(gap.sum()), **{
            name: int((gap & mask).sum()) for name, mask in candidates.items()
        }}
    uncertainty = np.asarray(Image.open(next(trial.glob("*uncertain_garment_ownership.png")))) > 0
    evidence["withheld_for_review"] = {"pixels": int(uncertainty.sum()), **{
        name: int((uncertainty & mask).sum()) for name, mask in candidates.items()
    }}
    registered = read("offline_v13_3_14_candidate_02_registered_candidate").copy()
    outline(registered, read("target_collar_contact") > 0, (0, 255, 255))
    outline(registered, candidates["source_neck_semantic"], (255, 196, 0))
    marked = Image.fromarray(registered)
    draw = ImageDraw.Draw(marked)
    raw_x, raw_y, _ = geometry["target_geometry"]
    target_x, target_y = geometry["matrix"] @ [raw_x, raw_y, 1]
    for x, y, colour in ((cx, chin, "yellow"), (target_x, target_y, "cyan")):
        draw.line((x-9, y, x+9, y), fill=colour, width=2)
        draw.line((x, y-9, x, y+9), fill=colour, width=2)
    marked.save(root / "collar_registration.png")
    evidence["geometry"] = {"matrix": geometry["matrix"].tolist(), "source_chin_anchor": [cx, chin],
                            "target_chin_anchor_warped": [target_x, target_y]}
    fabric = candidates["target_fabric"]
    central = fabric & (rows >= chin) & (np.abs(cols - cx) <= fw * .25)
    central_rows = np.nonzero(np.sum(central, axis=1) >= max(1, int(fw * .5 * .30)))[0]
    evidence["central_fabric_row_ge_30pct_of_corridor"] = int(central_rows[0]) if central_rows.size else None

    source = read("source", root)
    for name, file in (("earring", "earring_candidates"), ("accessory", "source_accessory_candidates")):
        overlay = source.copy()
        outline(overlay, read(file, root) > 0, (255, 0, 225))
        Image.fromarray(overlay).save(root / f"{name}_overlay.png")
    bow_overlay = read("final_composite").copy()
    outline(bow_overlay, read("unwanted_accessory_candidates") > 0, (255, 0, 225))
    Image.fromarray(bow_overlay).save(root / "validator_bow_candidate_overlay.png")
    images = [Image.fromarray(source), Image.fromarray(read("generated_candidate", root)),
              Image.open(root/"before/final_composite.png"), Image.open(root/"after/final_composite.png"),
              Image.open(trial/"final_composite.png")]
    for name, box in {
        "neck_collar": (cx-fw, chin-fh*.10, cx+fw, chin+fh*.85),
        "face_edges": (cx-fw*.85, chin-fh*1.28, cx+fw*.85, chin+fh*.2),
    }.items():
        crop = tuple(round(value) for value in box)
        width, height = crop[2]-crop[0], crop[3]-crop[1]
        sheet = Image.new("RGB", (width*5, height+24), "white")
        header = ImageDraw.Draw(sheet)
        for index, (img, label) in enumerate(zip(images, ("Source", "Generated", "Production", "V13.3.14", "V13.3.15"))):
            sheet.paste(img.crop(crop), (index*width, 24))
            header.text((index*width+8, 5), label, fill="black")
        sheet.save(root/f"{name}_detail.png")
    evidence["replay_metrics_sha256"] = hashlib.sha256((root/"metrics.json").read_bytes()).hexdigest()
    (root/"coverage_attribution.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    analyze(parser.parse_args().root)
