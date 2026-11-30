"""Render the four hash-verified cached portraits without loading a model."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

from PIL import Image, ImageDraw, ImageOps
import numpy as np

from v13_3_26_delivery import composite, framing_plan, render_passport, validate_background

ROOT = Path(__file__).resolve().parents[1]
ACCEPT = ROOT / "outputs/production_acceptance"
PREVIOUS = ACCEPT / "v13_3_25"
DEST = ACCEPT / "v13_3_26"


def read(path):
    return json.loads(path.read_bytes())


def check(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Changed cached asset: {path.name}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--case", help="Export one additional background from a verified cached case")
    cli.add_argument("--background", help="Preset, #RRGGBB, or transparent")
    cli.add_argument("--output", type=Path, help="New output path for one custom background")
    args = cli.parse_args()
    verified = read(PREVIOUS / "verified_outputs.json")
    lock = read(ROOT / "V13_3_25_BASELINE_LOCK.json")
    baseline = ROOT / lock["artifact_root"]
    for name, digest in lock["files"].items():
        check(baseline / name, digest)
    check(baseline / "V13_3_24_FIRST_PHOTOGRAPH_EVIDENCE.zip", lock["evidence_sha256"])
    if any((args.case, args.background, args.output)):
        if args.case not in verified or args.background is None or args.output is None:
            cli.error("A verified --case, --background, and --output are required")
        dest = args.output.resolve()
        if not dest.is_relative_to(DEST) or dest.suffix.lower() != ".png" or dest.exists():
            cli.error("Use a new .png path inside the V13.3.26 evidence directory")
        old = PREVIOUS / args.case
        for name in ("raw.png", "foreground_alpha.png"):
            check(old / name, verified[args.case]["files"][name]["sha256"])
        with Image.open(old / "raw.png") as raw, Image.open(old / "foreground_alpha.png") as matte:
            alpha = np.asarray(matte)
            master = composite(np.asarray(raw.convert("RGB")), alpha, args.background)
        if not validate_background(master, alpha, args.background):
            raise ValueError("Output did not validate against the requested background")
        with dest.open("xb") as stream:
            master.save(stream, format="PNG", dpi=(300, 300))
        return
    DEST.mkdir(exist_ok=True)
    report = {}
    views = ("original.png", "uniform_reference.png", "raw.png", "foreground_alpha.png", "white_master.png",
             "passport_35x45.png", "Reframed or review")
    sheet = Image.new("RGB", (len(views) * 220, len(verified) * 265), "#f2f2f2")
    draw = ImageDraw.Draw(sheet)
    for row, (case, entry) in enumerate(verified.items()):
        old, result = PREVIOUS / case, DEST / case
        result.mkdir(exist_ok=True)
        for name, info in entry["files"].items():
            check(old / name, info["sha256"])
        start = perf_counter()
        with Image.open(old / "raw.png") as raw:
            rgb = np.asarray(raw.convert("RGB"))
            w, h = raw.size
        with Image.open(old / "foreground_alpha.png") as matte:
            alpha = np.asarray(matte)
        with Image.open(old / "original.png") as original:
            source_scale = min(original.width / w, original.height / h)
        metrics = read(old / "matte_metrics.json")
        eye = np.asarray(metrics["geometry"]["eye_center_fraction"]) * [w, h]
        box = metrics["crop"]["crop_box"]
        plan = framing_plan(alpha, eye, (box[3] - box[1]) / 2, source_scale)
        plan["previous_crop_box"] = box
        validations = {}
        for background in ("white", "blue", "green", "grey", "#D2B48C", "transparent"):
            master = composite(rgb, alpha, background)
            validations[background] = validate_background(master, alpha, background)
            master.save(result / f"background_{background.strip('#')}.png", dpi=(300, 300))
            if background == "white":
                with Image.open(old / "white_master.png") as previous:
                    delta = np.abs(np.asarray(master).astype(np.int16) - np.asarray(previous))
                    plan["white_master_max_channel_delta"] = int(delta.max())
                    plan["white_master_mean_channel_delta"] = float(delta.mean())
                if "crop_box" in plan and plan["status"] == "framing_pass":
                    render_passport(master, plan["crop_box"]).save(result / "passport_candidate.png", dpi=(300, 300))
                elif "crop_box" in plan:
                    master.crop(plan["crop_box"]).save(result / "native_framing_review.png")
        plan["background_validation"] = validations
        plan["cpu_replay_seconds"] = perf_counter() - start
        report[case] = plan
        for col, name in enumerate(views):
            p = old / name
            if name == views[-1]:
                p = result / ("passport_candidate.png" if plan["status"] == "framing_pass"
                              else "native_framing_review.png")
            x, y = col * 220, row * 265
            draw.text((x + 5, y + 4), name.replace(".png", ""), fill="#222")
            if not p.is_file():
                draw.text((x + 5, y + 30), "Review required", fill="#222")
                continue
            with Image.open(p) as im:
                im = Image.fromarray((np.asarray(im) / 257).astype(np.uint8)) if name == "foreground_alpha.png" else im
                preview = ImageOps.contain(im.convert("RGB"), (211, 235))
            sheet.paste(preview, (x + (220 - preview.width) // 2, y + 23))
    sheet.save(DEST / "before_after.png")
    (DEST / "replay_metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
