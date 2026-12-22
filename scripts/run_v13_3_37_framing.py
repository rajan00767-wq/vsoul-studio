"""Replay the three V13.3.36 registered photographs and prepare V13.3.37 evidence."""
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from PIL import Image, ImageOps

from run_v13_3_36_cached_diagnostics import panel
from school_id_adaptive_framing import SchoolFrame, adaptive_plan, inspect_face, preflight, save_preview
from v13_3_25_batch import face_provider
from v13_3_26_delivery import composite, validate_background
from v13_3_27_edges import decontaminate

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
ACCEPT = ROOT / "outputs/production_acceptance"
PRIOR = ACCEPT / "v13_3_36"
DEST = ACCEPT / "v13_3_37"
BACKGROUNDS = {"white": "white", "blue": "blue", "green": "green",
               "custom": "#E8F0F8", "transparent": "transparent"}
ACCESSORIES = {"braids": (("left yellow tie", (110, 331, 141, 363)),
                         ("right yellow tie", (277, 310, 306, 335))),
               "earrings": (("left earring", (139, 198, 153, 244)),
                            ("right earring", (254, 195, 267, 245)))}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replay():
    started = perf_counter()
    DEST.mkdir(parents=True, exist_ok=True)
    profile = SchoolFrame()
    manifest_path = PRIOR / "phase1_comparison_intake.json"
    manifest = json.loads(manifest_path.read_bytes())
    intake = json.loads((PRIOR / "finishing_approval.json").read_bytes())
    prior_finishing = json.loads((PRIOR / "fresh_finishing/receipt.json").read_bytes())["cases"]
    with ZipFile(PRIOR / "V13_3_36_PHOTOGRAPHIC_EVIDENCE.zip") as archive:
        registered_digests = json.loads(archive.read("SHA256.json"))
    detector = face_provider()
    results = {}
    for case in ("boy", "braids", "earrings"):
        source = ACCEPT / manifest["cases"][case]["source"]
        core = PRIOR / f"qwen_badge_free_{case}_a_corrected.png"
        if digest(core) != intake[case]["raw_sha256"] or digest(core) != prior_finishing[case]["raw_sha256"]:
            raise ValueError(f"Archived raw does not match registered matte receipt for {case}")
        begin = perf_counter()
        gate = preflight(source, manifest_path, detector, profile)
        intake_seconds = perf_counter() - begin
        rgba_folder = PRIOR / "fresh_finishing" / case
        matte_path = rgba_folder / "alpha.png"
        if digest(matte_path) != registered_digests[f"fresh_finishing/{case}/alpha.png"]:
            raise ValueError(f"Archived matte checksum mismatch for {case}")
        with Image.open(matte_path) as stored_matte:
            alpha = np.asarray(stored_matte, dtype=np.uint16)
        with Image.open(core) as image:
            rgb = np.asarray(image.convert("RGB"))
        begin = perf_counter()
        face = inspect_face(detector, rgb)
        plan = adaptive_plan(alpha, face, gate["original_size"], profile,
                             context_reviewed=intake[case]["visually_qualified_for_review"] is True,
                             accessory_boxes=ACCESSORIES.get(case, ()))
        previews = {}
        old = rgba_folder / "experimental/white" / intake[case]["original_filename"]
        old_panel = old if old.is_file() else rgba_folder / "masters/experimental/white.png"
        if plan["status"] == "framing_pass" and gate["status"] == "GEOMETRY_PASS":
            foreground, _ = decontaminate(rgb, alpha)
            for label, bg in BACKGROUNDS.items():
                master_path = rgba_folder / "masters/existing" / f"{label}.png"
                if master_path.is_file():
                    key = master_path.relative_to(PRIOR).as_posix()
                    if digest(master_path) != registered_digests[key]:
                        raise ValueError(f"Archived master checksum mismatch for {case} / {label}")
                    with Image.open(master_path) as stored_master:
                        master = stored_master.copy()
                else:
                    master = composite(foreground, alpha, bg)
                if not validate_background(master, alpha, bg):
                    raise ValueError(f"Invalid registered background for {case} / {label}")
                previews[label] = str(save_preview(master, plan, bg, profile, DEST / "preview" / case / label,
                                                   intake[case]["original_filename"]).relative_to(DEST))
        new_panel = DEST / previews["white"] if previews else rgba_folder / "masters/existing/white.png"
        labels = ("V13.3.36 preview" if old.is_file() else "V13.3.36 master / no crop",
                  "V13.3.37 preview" if previews else "V13.3.37 held / no crop")
        panel(DEST / f"{case}_framing_comparison.png", [
            (label, ImageOps.pad(Image.open(path).convert("RGB"), (300, 375), color="#eeeeee"))
            for label, path in zip(labels, (old_panel, new_panel))])
        results[case] = {"intake": gate, "prior_framing": prior_finishing[case]["framing"],
                         "framing": plan, "previews": previews, "raw_sha256": digest(core),
                         "alpha_sha256": digest(matte_path),
                         "raw_face_height": float(face.box[3]) if face.box is not None else None,
                         "source_validation_seconds": intake_seconds,
                         "framing_and_export_seconds": perf_counter() - begin}
    inventory_path = DEST / "authorization_inventory.json"
    inventory = json.loads(inventory_path.read_bytes()) if inventory_path.is_file() else {}
    output = {"cached": results, "runtime_seconds": perf_counter() - started,
              "fresh": {"authorized_unused_confirmed": 0, "required_additional": 10,
                        "reference_extension_confirmed": inventory.get("reference_extension_confirmed") is True,
                        "submitted": 0, "source_rejected": 0,
                        "source_review_required": 0, "eligible": 0, "completed_generations": 0,
                        "generation_failures": 0, "uniform_failures": 0, "identity_failures": 0,
                        "accessory_failures": 0, "matting_failures": 0, "framing_failures": 0,
                        "review_candidates": 0, "approved": 0, "acceptance_rate": None,
                        "gpu_runtime_and_memory": None}}
    batch_metrics = DEST / "batch_metrics.json"
    if batch_metrics.is_file():
        output["fresh"] = json.loads(batch_metrics.read_bytes())
    (DEST / "framing_metrics.json").write_text(json.dumps(output, indent=2), encoding="utf-8")


def package():
    files = {p.name: p for p in (ROOT / "docs/reports").glob("V13_3_37_*REPORT.md")}
    for pattern in ("*_comparison.png", "framing_metrics.json", "regressions*.txt",
                    "checkpoint.txt", "authorization_inventory.json", "intake_cli.txt",
                    "submitted_hash_geometry.json", "continuation_intake.json", "spencer_intake.json",
                    "batch_metrics.json", "phase1_comparison_intake.json",
                    "student_*_cpu_intake.json", "student_*_raw_review.json", "student_*_policy_review.json",
                    "accessory_policy.json", "automatic_framing_metrics.json", "*_console.txt",
                    "wfp*.json", "wfp_cleanup_verification.txt", "control_probe.json", "os_probe.json"):
        for path in DEST.glob(pattern):
            if path.is_file():
                files[path.name] = path
    for directory in ("preview", "batch_sources", "fresh_finishing", "automatic_framing",
                      "generation_scope_archive", "policy_scope_archive", "continuation_scope_archive"):
        for path in (DEST / directory).rglob("*"):
            if path.is_file():
                files[path.relative_to(DEST).as_posix()] = path
    for path in DEST.glob("qwen_badge_free_student_*"):
        if path.is_file():
            files[f"fresh_generation/{path.name}"] = path
    for case in ("boy", "braids", "earrings"):
        for kind in ("original", "corrected"):
            files[f"cached/{case}/{kind}.png"] = PRIOR / f"qwen_badge_free_{case}_a_{kind}.png"
        files[f"cached/{case}/alpha.png"] = PRIOR / "fresh_finishing" / case / "alpha.png"
        files[f"cached/{case}/white_master.png"] = PRIOR / "fresh_finishing" / case / "masters/existing/white.png"
    files["provenance/v36_finishing_receipt.json"] = PRIOR / "fresh_finishing/receipt.json"
    files["provenance/v36_isolation_cleanup.txt"] = PRIOR / "wfp_cleanup_verification.txt"
    files["reference/approved_badge_free.png"] = PRIOR / "uniform_badge_free_PROPOSED.png"
    archive = DEST / "V13_3_37_PHOTOGRAPHIC_EVIDENCE.zip"
    manifest = {}
    with ZipFile(archive, "w", ZIP_DEFLATED) as out:
        for name, path in sorted(files.items()):
            data = path.read_bytes()
            manifest[name] = hashlib.sha256(data).hexdigest()
            out.writestr(name, data)
        out.writestr("SHA256.json", json.dumps(manifest, indent=2))
    with ZipFile(archive) as out:
        if out.testzip() or any(hashlib.sha256(out.read(n)).hexdigest() != h for n, h in manifest.items()):
            raise ValueError("Evidence archive verification failed")
    print(f"{len(manifest)} evidence files verified")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--package", action="store_true")
    mode.add_argument("--source", type=Path)
    parser.add_argument("--review-manifest", type=Path)
    parser.add_argument("--size", type=int, nargs=2, default=(384, 480))
    parser.add_argument("--dpi", type=int, default=240)
    args = parser.parse_args()
    if args.source:
        if not args.review_manifest:
            parser.error("--source requires --review-manifest")
        try:
            outcome = preflight(args.source, args.review_manifest, face_provider(),
                                SchoolFrame(tuple(args.size), args.dpi))
        except ValueError as exc:
            parser.exit(2, f"{exc}\n")
        print(json.dumps(outcome, indent=2))
        sys.exit(0 if outcome["status"] == "GEOMETRY_PASS" else 2)
    (package if args.package else replay)()
