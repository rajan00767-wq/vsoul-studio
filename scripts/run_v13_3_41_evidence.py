"""Compare the independent enhancement against source and archived controls."""
from dataclasses import asdict
from hashlib import sha256
import json
from shutil import copyfile
import sys
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from PIL import Image, ImageOps

from run_v13_3_36_cached_diagnostics import compare_face, panel
from run_v13_3_38_cached import ACCEPT, ROOT, read, write
from school_id_adaptive_framing import inspect_face
from school_id_photographic_enhancement import choose_adaptive, diagnostics, enhance
from v13_3_25_batch import face_provider

DEST = ACCEPT / "v13_3_41"
PRIOR = ACCEPT / "v13_3_37"


def artifact(prefix, suffix):
    return prefix.with_name(f"{prefix.name}_{suffix}")


def analyze():
    manifest = json.loads((DEST / "phase1_comparison_intake.json").read_bytes())
    ref = manifest["uniform_reference"]
    reference_path = ACCEPT / ref["path"]
    assert sha256(reference_path.read_bytes()).hexdigest() == ref["sha256"]
    copyfile(reference_path, DEST / "archived_uniform_reference.png")
    detector = face_provider()
    results = {}
    for case, intake in manifest["cases"].items():
        source = ACCEPT / intake["source"]
        assert sha256(source.read_bytes()).hexdigest() == intake["source_sha256"]
        independent = DEST / f"qwen_independent_{case}"
        archived = PRIOR / f"qwen_badge_free_{case}_a"
        run_result = artifact(independent, "result.json")
        if not run_result.is_file():
            continue
        raw_path = artifact(independent, "corrected.png")
        raw = read(raw_path)
        baseline_path = artifact(archived, "corrected.png")
        baseline = read(baseline_path)
        original = read(source)
        conditioned = read(artifact(independent, "original.png"))
        if conditioned.size != raw.size:
            conditioned = conditioned.resize(raw.size, Image.Resampling.LANCZOS)
        source_metrics = diagnostics(np.asarray(conditioned), inspect_face(detector, conditioned))
        settings = choose_adaptive(source_metrics)
        adjusted, timings = enhance(np.asarray(conditioned), settings)
        deterministic = Image.fromarray(adjusted)
        out = DEST / case
        out.mkdir(exist_ok=True)
        copyfile(source, out / source.name)
        copyfile(baseline_path, out / "archived_uniform_raw.png")
        deterministic.save(out / "deterministic.png")
        receipt_file = PRIOR / "fresh_finishing" / case / "adaptive_replay_receipt.json"
        receipt = json.loads(receipt_file.read_bytes())
        assert receipt["raw_sha256"] == sha256(baseline_path.read_bytes()).hexdigest()
        write(out / "archived_framing_receipt.json", receipt)
        for color, path in receipt["previews"].items():
            copyfile(PRIOR / path, out / f"archived_{color}{source.suffix}")
        labels = ("Original", "Resize control", "Deterministic", "Qwen enhancement", "Archived uniform")
        images = (original, conditioned, deterministic, raw, baseline)
        panel(out / "full_comparison.png", [
            (label, ImageOps.pad(image, (274, 350), color="#eeeeee"))
            for label, image in zip(labels, images)
        ])
        faces, texture = compare_face([np.asarray(image) for image in images], detector)
        panel(out / "face_comparison.png", list(zip(labels, map(Image.fromarray, faces))))
        measures = {}
        origin_face = inspect_face(detector, original)
        for label, image, detail in zip(labels, images, texture):
            face = inspect_face(detector, image)
            measures[label] = {
                **diagnostics(np.asarray(image), face),
                "eye_aligned_cheek_detail": detail,
                "sface_diagnostic": detector.similarity(origin_face, face),
            }
        claims = [json.loads(artifact(prefix, "claim.json").read_bytes()) for prefix in (independent, archived)]
        matched = {key: claims[0][key] == claims[1][key] for key in
                   ("seed", "steps", "true_cfg_scale", "size", "source_size", "adapter")}
        assert all(matched.values())
        assert [(claim["operation"], claim["reference_count"]) for claim in claims] == [
            ("enhancement_only", 1), ("garment_only", 2)
        ]
        run = json.loads(run_result.read_bytes())
        assert len(run["resolution_audit"]["conditioning_sizes"]) == 1
        for suffix in ("claim.json", "result.json"):
            copyfile(artifact(archived, suffix), out / f"archived_{suffix}")
        results[case] = {
            "raw_sha256": sha256(raw_path.read_bytes()).hexdigest(),
            "source_sha256": intake["source_sha256"],
            "matched_settings": matched,
            "deterministic_settings": asdict(settings),
            "deterministic_seconds": timings,
            "photographic_diagnostics": measures,
            "enhancement_run": run,
        }
    write(DEST / "comparison_metrics.json", results)


def package():
    archive = DEST / "V13_3_41_PHOTOGRAPHIC_EVIDENCE.zip"
    files = {path.name: path for path in (ROOT / "docs/reports").glob("V13_3_41_*REPORT.md")}
    for path in DEST.rglob("*"):
        relative = path.relative_to(DEST)
        if path.is_file() and "host" not in relative.parts and path.suffix.lower() != ".zip":
            files[relative.as_posix()] = path
    hashes = {}
    with ZipFile(archive, "w", ZIP_DEFLATED) as out:
        for name, path in sorted(files.items()):
            data = path.read_bytes()
            out.writestr(name, data)
            hashes[name] = sha256(data).hexdigest()
        out.writestr("SHA256.json", json.dumps(hashes, indent=2))
    with ZipFile(archive) as out:
        assert out.testzip() is None
        assert all(sha256(out.read(name)).hexdigest() == value for name, value in hashes.items())
    print(f"{len(hashes)} verified files")


if __name__ == "__main__":
    (package if "--package" in sys.argv else analyze)()
