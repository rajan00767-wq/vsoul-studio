"""Package verified V13.3.36 evidence without tracking photographs in Git."""
import hashlib
import json
from zipfile import ZIP_DEFLATED, ZipFile

from PIL import Image

from prepare_v13_3_36_reference import DEST, EVIDENCE, ROOT, SOURCE, digest

BASELINE = EVIDENCE / "v13_3_35"


def package():
    receipt = json.loads((DEST / "reference_receipt.json").read_bytes())
    assert digest(SOURCE) == receipt["original_sha256"]
    candidate = DEST / receipt["candidate"]
    assert digest(candidate) == receipt["candidate_sha256"]
    files = {"reference/original.png": SOURCE, "reference/proposed.png": candidate}
    for name in ("reference_review.png", "reference_edit_mask.png", "reference_receipt.json"):
        files[f"reference/{name}"] = DEST / name
    for pattern in ("*_comparison.png", "diagnostics.json", "regressions*.txt", "checkpoint.txt"):
        for path in DEST.glob(pattern):
            files[f"diagnostics/{path.name}"] = path
    for path in (DEST / "cached_review").glob("*/*.png"):
        with Image.open(path) as preview:
            assert preview.size == (384, 480) and all(abs(dpi - 240) < .01 for dpi in preview.info["dpi"])
        files[f"cached_review/{path.parent.name}/{path.name}"] = path
    assert sum(name.startswith("cached_review/") for name in files) == 3
    for case in ("earrings", "braids", "boy"):
        for suffix in ("original.png", "corrected.png", "result.json", "claim.json"):
            path = BASELINE / f"qwen_badge_free_{case}_a_{suffix}"
            files[f"v13_3_35/{case}/{suffix}"] = path
    for pattern in ("qwen_badge_free_*", "wfp*.json", "wfp_cleanup_verification.txt",
                    "*_console.txt", "fresh_metrics.json", "fresh_visual_review.json", "finishing_approval.json",
                    "reference_operator_approval.json", "phase1_comparison_intake.json"):
        for path in DEST.glob(pattern):
            files[f"v13_3_36/{path.name}"] = path
    finishing = DEST / "fresh_finishing"
    for path in finishing.rglob("*"):
        if path.is_file():
            files[f"fresh_finishing/{path.relative_to(finishing).as_posix()}"] = path
    finishing_receipt = finishing / "receipt.json"
    if finishing_receipt.is_file():
        intake = json.loads((DEST / "finishing_approval.json").read_bytes())
        for case, result in json.loads(finishing_receipt.read_bytes())["cases"].items():
            if result.get("framing", {}).get("status") != "framing_pass":
                continue
            for method in ("existing", "experimental"):
                for color in ("white", "blue", "custom"):
                    with Image.open(finishing / case / method / color / intake[case]["original_filename"]) as preview:
                        assert list(preview.size) == result["size"]
                        assert all(abs(dpi - result["dpi"]) < .01 for dpi in preview.info["dpi"])
    for label in ("white", "blue", "custom"):
        files[f"v13_3_35/finished/{label}/casual_shirt.png"] = BASELINE / "finished_review" / label / "casual_shirt.png"
    files["v13_3_35/finished/alpha.png"] = BASELINE / "finished_review/alpha.png"
    for relative in ("v13_3_27/qwen_narrow_runtime_review.json", "v13_3_24/birefnet_admission.json"):
        path = EVIDENCE / relative
        files[f"provenance/{path.name}"] = path
    for path in (ROOT / "docs/reports").glob("V13_3_36_*REPORT.md"):
        files[path.name] = path

    archive = DEST / "V13_3_36_PHOTOGRAPHIC_EVIDENCE.zip"
    hashes = {}
    with ZipFile(archive, "w", ZIP_DEFLATED) as bundle:
        for name, path in sorted(files.items()):
            data = path.read_bytes()
            hashes[name] = hashlib.sha256(data).hexdigest()
            bundle.writestr(name, data)
        bundle.writestr("SHA256.json", json.dumps(hashes, indent=2))
    with ZipFile(archive) as bundle:
        assert bundle.testzip() is None
        assert all(hashlib.sha256(bundle.read(name)).hexdigest() == expected for name, expected in hashes.items())
    print(f"{archive.name}: {len(hashes)} verified files")


if __name__ == "__main__":
    package()
