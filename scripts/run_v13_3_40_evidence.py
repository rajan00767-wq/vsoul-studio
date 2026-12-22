"""Build matched source, archived raw and unified-prompt evidence."""
import json
from hashlib import sha256
import sys
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from PIL import Image, ImageOps

from run_v13_3_36_cached_diagnostics import compare_face, panel
from run_v13_3_38_cached import ACCEPT, ROOT, read, write
from school_id_adaptive_framing import inspect_face
from school_id_photographic_enhancement import diagnostics
from v13_3_25_batch import face_provider

DEST = ACCEPT / "v13_3_40"
PRIOR = ACCEPT / "v13_3_37"


def analyze():
    manifest = json.loads((DEST / "phase1_comparison_intake.json").read_bytes())
    detector = face_provider()
    results = {}
    for case, intake in manifest["cases"].items():
        prefix = f"qwen_badge_free_{case}_a"
        new_path = DEST / f"{prefix}_corrected.png"
        if not new_path.is_file():
            continue
        original_path = ACCEPT / intake["source"]
        assert sha256(original_path.read_bytes()).hexdigest() == intake["source_sha256"]
        archive_raw = PRIOR / f"{prefix}_corrected.png"
        a_claim = json.loads((PRIOR / f"{prefix}_claim.json").read_bytes())
        b_claim = json.loads((DEST / f"{prefix}_claim.json").read_bytes())
        a = json.loads((PRIOR / f"{prefix}_result.json").read_bytes())
        b = json.loads((DEST / f"{prefix}_result.json").read_bytes())
        equality = {key: a_claim[key] == b_claim[key] for key in (
            "seed", "steps", "true_cfg_scale", "size", "source_size", "adapter", "operation", "reference_count")}
        assert all(equality.values())
        assert a["resolution_audit"] == b["resolution_audit"]
        out = DEST / case
        out.mkdir(exist_ok=True)
        (out / original_path.name).write_bytes(original_path.read_bytes())
        (out / "A_archived_raw.png").write_bytes(archive_raw.read_bytes())
        write(out / "A_archived_claim.json", a_claim)
        write(out / "A_archived_result.json", a)
        reference = ACCEPT / manifest["uniform_reference"]["path"]
        assert sha256(reference.read_bytes()).hexdigest() == manifest["uniform_reference"]["sha256"]
        labels = ("Original source", "A / archived uniform only", "B / unified prompt")
        images = [read(p) for p in (original_path, archive_raw, new_path)]
        panel(out / "raw_comparison.png", [
            (label, ImageOps.pad(image, (300, 380), color="#eeeeee")) for label, image in zip(labels, images)])
        faces, detail = compare_face([np.asarray(im) for im in images], detector)
        panel(out / "face_comparison.png", list(zip(labels, map(Image.fromarray, faces))))
        quality = {}
        for label, image, cheek_detail in zip(labels, images, detail):
            face = inspect_face(detector, image)
            quality[label] = {**diagnostics(np.asarray(image), face),
                              "eye_aligned_cheek_detail": cheek_detail}
        for name, coords in (("neck_shoulders", (.08, .52, .92, .98)), ("hair", (.12, .01, .88, .42))):
            tiles = []
            for label, photo in zip(labels, images):
                box = tuple(round(fraction * extent) for fraction, extent in zip(coords, photo.size * 2))
                tiles.append((label, ImageOps.pad(photo.crop(box), (286, 196))))
            panel(out / f"{name}_comparison.png", tiles)
        results[case] = {"matched_settings": equality, "a": a, "b": b, "quality": quality}
    write(DEST / "matched_metrics.json", results)


def package():
    archive = DEST / "V13_3_40_PHOTOGRAPHIC_EVIDENCE.zip"
    files = {p.name: p for p in (ROOT / "docs/reports").glob("V13_3_40_*REPORT.md")}
    for path in DEST.rglob("*"):
        relative = path.relative_to(DEST)
        if path.is_file() and "host" not in relative.parts and path.suffix.lower() != ".zip":
            files[relative.as_posix()] = path
    with ZipFile(archive, "w", ZIP_DEFLATED) as out:
        hashes = {}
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
