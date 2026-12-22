"""Replay the qualified pilot images without launching generation or matting."""
import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from run_v13_3_36_cached_diagnostics import compare_face, panel
from run_v13_3_37_framing import ACCEPT, BACKGROUNDS, ROOT
from school_id_adaptive_framing import SchoolFrame, conditioning_size, inspect_face, save_preview
from school_id_photographic_enhancement import Enhancement, choose_adaptive, diagnostics, edge_trial, enhance, feasible_crop
from v13_3_25_batch import face_provider
from v13_3_26_delivery import composite, render_passport, validate_background
from v13_3_27_edges import decontaminate

PRIOR = ACCEPT / "v13_3_37"
DEST = ACCEPT / "v13_3_38"


def read(path):
    with Image.open(path) as photo:
        return photo.convert("RGB")


def write(path, payload):
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def contact_sheet(records, *, framing=False):
    sheet = Image.new("RGB", (960, 240 * ((len(records)+2)//3)), "#eeeeee")
    labels = ImageDraw.Draw(sheet)
    for index, (case, row) in enumerate(records.items()):
        folder = DEST / case
        filename = row["source_name"]
        if framing:
            items = (("Previous", folder / f"previous_{filename}"), ("Automatic", folder / f"automatic_{filename}"))
        else:
            items = (("Baseline", folder / "baseline_lossless.png"), ("Adaptive", folder / "adaptive.png"))
        for column, (label, path) in enumerate(items):
            x, y = index % 3 * 320 + column * 160, index // 3 * 240
            labels.text((x+4, y+4), f"{filename} / {label if path.is_file() else 'Held'}", fill="black")
            if path.is_file():
                thumbnail = ImageOps.contain(read(path), (150, 211))
                sheet.paste(thumbnail, (x + (160-thumbnail.width)//2, y+23))
    sheet.save(DEST / ("framing_contact_sheet.png" if framing else "enhancement_contact_sheet.png"))


def replay():
    DEST.mkdir(parents=True, exist_ok=True)
    with ZipFile(PRIOR / "V13_3_37_PHOTOGRAPHIC_EVIDENCE.zip") as archive:
        hashes = json.loads(archive.read("SHA256.json"))
    manifest = json.loads((PRIOR / "phase1_comparison_intake.json").read_bytes())
    detector, profile = face_provider(), SchoolFrame()
    records = {}
    for folder in sorted((PRIOR / "fresh_finishing").iterdir()):
        case = folder.name
        start = perf_counter()
        row = manifest["cases"][case]
        filename = row["original_filename"]
        original_path = ACCEPT / row["source"]
        raw_path = PRIOR / f"qwen_badge_free_{case}_a_corrected.png"
        generation = json.loads((PRIOR / f"qwen_badge_free_{case}_a_result.json").read_bytes())
        receipt = folder / "adaptive_replay_receipt.json"
        if not receipt.is_file():
            receipt = folder / "receipt.json"
        prior = json.loads(receipt.read_bytes())
        for path, expected in (
            (original_path, row["source_sha256"]),
            (raw_path, prior["raw_sha256"]),
            (folder / "alpha.png", hashes[(folder / "alpha.png").relative_to(PRIOR).as_posix()]),
        ):
            if sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Cached evidence hash mismatch: {path.name}")
        destination = DEST / case
        destination.mkdir(exist_ok=True)
        source = read(original_path)
        raw = read(raw_path)
        with Image.open(folder / "alpha.png") as mask:
            alpha = np.asarray(mask, dtype=np.uint16)
        source.save(destination / "decoded_original.png")
        conditioned = source.resize(conditioning_size(source.size), Image.Resampling.LANCZOS)
        conditioned.save(destination / "conditioning_input.png")
        raw.save(destination / "raw.png")
        Image.fromarray(alpha).save(destination / "alpha.png")
        previous_path = PRIOR / prior["previews"]["white"]
        (destination / f"previous_{filename}").write_bytes(previous_path.read_bytes())
        previous = read(previous_path)
        face = inspect_face(detector, raw)
        rgb = np.asarray(raw)
        metrics = diagnostics(rgb, face, alpha)
        clock = perf_counter()
        framing = feasible_crop(alpha, face, source.size, profile)
        framing_seconds = perf_counter() - clock
        clock = perf_counter()
        stock, _ = decontaminate(rgb, alpha)
        clean, changed_pixels = edge_trial(rgb, alpha)
        edge_seconds = perf_counter() - clock
        plan = prior["framing"]
        box = plan["crop_box"]
        adaptive = choose_adaptive(metrics)
        conservative = Enhancement(exposure=.10 if metrics["cheek_luma_median"] < 87 else 0.,
                                   sharpen=.065 if metrics["edge_energy"] < 10 else 0.)
        a, b_stats = enhance(stock, conservative, alpha=alpha)
        b, c_stats = enhance(stock, adaptive, alpha=alpha)
        adaptive_metrics = diagnostics(b, face, alpha)
        Image.fromarray(stock).save(destination / "foreground_existing.png")
        Image.fromarray(b).save(destination / "foreground_adaptive.png")
        # Preconditioning availability only. This branch is not sent to Qwen.
        source_metrics = diagnostics(np.asarray(source), inspect_face(detector, source))
        pre_options = choose_adaptive(source_metrics)
        pre_rgb, pre_stats = enhance(np.asarray(source), pre_options)
        Image.fromarray(pre_rgb).save(destination / "source_enhancement_cpu_only.png")
        clock = perf_counter()
        baseline = render_passport(composite(stock, alpha, "white"), box, size=profile.size)
        conservative_final = render_passport(composite(a, alpha, "white"), box, size=profile.size)
        adaptive_final = render_passport(composite(b, alpha, "white"), box, size=profile.size)
        for title, photo in (("baseline_lossless", baseline), ("conservative", conservative_final),
                             ("adaptive", adaptive_final)):
            photo.save(destination / f"{title}.png", dpi=(profile.dpi, profile.dpi))
        panel(destination / "enhancement_comparison.png", [
            ("Archived final", previous), ("A / matched lossless", baseline),
            ("B / conservative", conservative_final), ("C / adaptive", adaptive_final)])
        face_views, contrast = compare_face([np.asarray(im) for im in
                                              (source, conditioned, raw, previous, baseline, adaptive_final)], detector)
        panel(destination / "face_detail_comparison.png",
              list(zip(("Source", "Conditioning", "Raw", "Previous final", "Lossless replay", "Adaptive"),
                       map(Image.fromarray, face_views))))
        if framing["status"] == "framing_pass":
            auto = save_preview(composite(stock, alpha, "white"), framing, "white", profile,
                                destination, f"automatic_{filename}")
            panel(destination / "framing_comparison.png", [
                ("Archived review framing", previous), ("Experimental automatic geometry", read(auto))])
        region = (max(0, round(face.box[0] - .23 * face.box[2])), max(0, framing.get("head_envelope", [0, 0])[1]),
                  round(face.box[0] + .30 * face.box[2]), round(face.box[1] + .41 * face.box[3]))
        for label, background in BACKGROUNDS.items():
            old = composite(stock, alpha, background)
            trial = composite(clean, alpha, background)
            assert validate_background(old, alpha, background) and validate_background(trial, alpha, background)
            if label == "transparent":
                trial.save(destination / "transparent_master.png")
            else:
                render_passport(trial, box, background, size=profile.size).save(
                    destination / f"edge_trial_{label}.png", dpi=(profile.dpi, profile.dpi))
            display = []
            for name, image in (("Raw", raw), ("Alpha", Image.fromarray((alpha/257).astype(np.uint8))),
                                ("Existing", old), ("Trial", trial)):
                tile = image.crop(region).convert("RGBA")
                if label == "transparent":
                    backing = Image.new("RGBA", tile.size, "#b4b4b4")
                    backing.alpha_composite(tile)
                    tile = backing
                display.append((name, ImageOps.fit(tile.convert("RGB"), (130, 175))))
            panel(destination / f"edge_{label}_comparison.png", display)
            if label == "blue":
                shoulder = (0, round(face.box[1] + .94 * face.box[3]),
                            round(face.box[0] + .17 * face.box[2]), raw.height)
                panel(destination / "edge_shoulder_comparison.png", [
                    (name, ImageOps.fit(img.crop(shoulder).convert("RGB"), (150, 166)))
                    for name, img in (("Raw", raw), ("Alpha", Image.fromarray((alpha/257).astype(np.uint8))),
                                      ("Existing", old), ("Trial", trial))])
        records[case] = {"source_name": filename, "original_size": source.size, "conditioning_size": conditioned.size,
                         "raw_size": raw.size, "prior_sface_diagnostic": generation["sface_diagnostic"],
                         "aligned_cheek_contrast": contrast, "raw_diagnostics": metrics,
                         "adaptive_diagnostics": adaptive_metrics, "source_diagnostics": source_metrics,
                         "conservative": vars(conservative), "adaptive": vars(adaptive), "source_cpu_only": vars(pre_options),
                         "white_balance": "abstained_no_reliable_neutral", "edge_selected_pixels": changed_pixels,
                         "alpha_unchanged": True, "framing": framing,
                         "cpu_seconds": {"framing": framing_seconds, "edge": edge_seconds, "conservative": b_stats,
                                         "adaptive": c_stats, "source_cpu_only": pre_stats,
                                         "export_and_evidence": perf_counter()-clock, "total": perf_counter()-start}}
    write(DEST / "metrics.json", {"cases": records, "new_gpu_runs": 0})
    contact_sheet(records)
    contact_sheet(records, framing=True)


def package():
    files = [*(ROOT / "docs/reports").glob("V13_3_38_*REPORT.md"),
             *(p for p in DEST.rglob("*") if p.is_file() and p.suffix.lower() != ".zip"
               and "host" not in p.relative_to(DEST).parts)]
    manifest = json.loads((PRIOR / "phase1_comparison_intake.json").read_bytes())
    archive = DEST / "V13_3_38_PHOTOGRAPHIC_EVIDENCE.zip"
    with ZipFile(archive, "w", ZIP_DEFLATED) as out:
        checksums = {}
        for file in files:
            name = file.name if file.parent == ROOT / "docs/reports" else file.relative_to(DEST).as_posix()
            data = file.read_bytes()
            out.writestr(name, data)
            checksums[name] = sha256(data).hexdigest()
        for case in json.loads((DEST / "metrics.json").read_bytes())["cases"]:
            source = ACCEPT / manifest["cases"][case]["source"]
            name = f"{case}/original/{source.name}"
            data = source.read_bytes()
            assert sha256(data).hexdigest() == manifest["cases"][case]["source_sha256"]
            out.writestr(name, data)
            checksums[name] = sha256(data).hexdigest()
        for source, name in ((PRIOR / "batch_metrics.json", "historical/v13_3_37_batch_metrics.json"),
                             (PRIOR / "checkpoint.txt", "historical/v13_3_37_checkpoint.txt")):
            data = source.read_bytes()
            out.writestr(name, data)
            checksums[name] = sha256(data).hexdigest()
        out.writestr("SHA256.json", json.dumps(checksums, indent=2))
    with ZipFile(archive) as out:
        assert out.testzip() is None
        assert all(sha256(out.read(name)).hexdigest() == h for name, h in checksums.items())
    print(f"{len(checksums)} verified files")


if __name__ == "__main__":
    import sys
    (package if "--package" in sys.argv else replay)()
