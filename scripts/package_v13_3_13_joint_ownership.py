"""Package checked V13.3.13 joint ownership artifacts and their provenance."""
from hashlib import file_digest
import json
from pathlib import Path
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "outputs/production_acceptance/pa04_v13_3_13"
OUT = BASE / "joint_ownership"
FROZEN = BASE / "hair_correction"
REFERENCE_COMMIT = "dfafd2e9f2e40c61881f2c5c30644a9a22cf23db"


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def hash_path(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def main():
    metrics = json.loads((OUT / "metrics.json").read_text(encoding="utf-8"))
    raw = BASE.parent / "PA_04_NoBows_Vest_debug/raw_candidate_resized.png"
    checked = {
        "original_source": ROOT / "test_dataset/test_images/T016-T020/no_bows.png",
        "cached_candidate": raw,
        "registered_preblend_and_semantics": FROZEN / "shared_inputs.npz",
        "aligned_evaluation_labels": FROZEN / "aligned_annotations.npz",
        "frozen_A": FROZEN / "A_composite.png",
        "frozen_D": FROZEN / "D_composite.png",
    }
    model_paths = {
        "SCHP": ROOT / "models/schp-lip-20/model.safetensors",
        "BiSeNet": ROOT / ".venv/Lib/site-packages/facexlib/weights/parsing_bisenet.pth",
        "BiRefNet": ROOT / "models/birefnet-hr-matting/model.safetensors",
    }
    # Use the actual resolved InsightFace path from the run log.
    import re
    evaluation_log = (OUT / "ablation.log").read_text(encoding="utf-8")
    for match in re.findall(r"find model: (.*?\.onnx) ", evaluation_log):
        path = Path(match)
        model_paths[f"InsightFace/{path.name}"] = path
    assert "InsightFace/w600k_r50.onnx" in model_paths
    inputs = {name: {"path": str(path), "sha256": hash_path(path)}
              for name, path in checked.items()}
    assert inputs["cached_candidate"]["sha256"] == metrics["candidate_sha256"]
    reports = [ROOT / "docs/reports" / f"V13_3_13_{name}.md" for name in (
        "OWNERSHIP_TRANSITION_REPORT", "BOW_RENDERED_COVERAGE_REPORT",
        "JOINT_OWNERSHIP_REPORT", "PROGRESS")]
    (OUT / "checkpoint.diff").write_bytes(git("diff", "--binary", REFERENCE_COMMIT, "HEAD"))
    (OUT / "working_tree.diff").write_bytes(git("diff", "--binary", "HEAD"))
    excluded_metadata = {"provenance.json", "output_sha256.json"}
    artifacts = sorted(path for path in OUT.iterdir() if path.is_file()
                       and path.name not in excluded_metadata)
    outputs = {path.name: hash_path(path) for path in artifacts + reports}
    (OUT / "output_sha256.json").write_text(json.dumps(outputs, indent=2), encoding="utf-8")
    provenance = {
        "reference_commit": REFERENCE_COMMIT,
        "commit": git("rev-parse", "HEAD").decode().strip(),
        "branch": git("branch", "--show-current").decode().strip(),
        "status": git("status", "--short").decode().splitlines(),
        "effective_flags": metrics["configuration"],
        "input_sha256": inputs,
        "model_sha256": {name: {"path": str(path), "sha256": hash_path(path)}
                         for name, path in model_paths.items()},
        "model_roles": "Semantic weights identify the previous frozen-cache build; InsightFace ran for identity evaluation. The follow-up ran no diffusion or parsing.",
        "output_sha256_file": "output_sha256.json",
    }
    (OUT / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    archive = BASE / "V13_3_13_JOINT_OWNERSHIP_EVIDENCE.zip"
    expected = {"metrics.json", "provenance.json", "checkpoint.diff", "regression.log",
                "A_to_D_transition_codes.png", "bow_lost_A_to_D_overlay.png",
                "source_native_crop_bow.png", "D_combined_bow_recovered_overlay.png"}
    for arm in ("A", "D", "D_safeguards", "D_recovery", "D_combined"):
        expected.update(f"{arm}_{suffix}.png" for suffix in (
            "composite", "crop_bow", "hair", "accessory", "joint_alpha"))
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=4) as bundle:
        for path in artifacts + reports + [OUT / name for name in sorted(excluded_metadata)]:
            bundle.write(path, path.name)
    with zipfile.ZipFile(archive) as bundle:
        assert bundle.testzip() is None and expected <= set(bundle.namelist())
        assert bundle.read("provenance.json") == (OUT / "provenance.json").read_bytes()
        print(f"{len(bundle.namelist())} verified entries, {archive.stat().st_size:,} bytes")
    print(archive)


if __name__ == "__main__":
    main()
