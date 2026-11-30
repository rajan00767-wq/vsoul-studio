"""Inventory checkpoint bytes and installed package declarations without loading models."""
import hashlib
import importlib.metadata as metadata
import json
from pathlib import Path
import sys


def inventory(root):
    paths = set()
    for directory in ("models", "external/fashn-vton-1.5/weights", ".venv/Lib/site-packages/facexlib/weights"):
        paths.update(p for p in (root/directory).rglob("*") if p.suffix in
                     {".onnx", ".gguf", ".safetensors", ".pth", ".pt", ".bin", ".task", ".tflite"} and p.is_file())
    benchmark = root/"outputs/production_acceptance/pa04_v13_3_13"
    for relative in ("accessory_benchmark_setup/sam2.1_hiera_tiny.pt",
                     "multi_image_pilot/alternative_models/downloads/small/model.pt"):
        path = benchmark/relative
        if path.is_file():
            paths.add(path)
    for directory in (root.parent/"imageProcessing/models/insightface/models/buffalo_l",):
        paths.update(directory.glob("*.onnx"))
    files = []
    digests = {}
    for path in sorted(paths):
        resolved = path.resolve()
        if resolved not in digests:
            with path.open("rb") as file:
                digests[resolved] = hashlib.file_digest(file, "sha256").hexdigest()
        files.append(dict(path=str(path.relative_to(root.parent)), bytes=path.stat().st_size,
                          sha256=digests[resolved]))
    return files


def dependency_metadata():
    return sorted((dict(name=d.metadata.get("Name", ""), version=d.version,
                        license_expression=d.metadata.get("License-Expression"),
                        declared_license=d.metadata.get("License"),
                        license_files=d.metadata.get_all("License-File") or [],
                        classifiers=[c for c in (d.metadata.get_all("Classifier") or []) if c.startswith("License")],
                        requires=d.requires or [])
                   for d in metadata.distributions()), key=lambda record: record["name"].lower())


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    (out/"installed_dependency_metadata.json").write_text(json.dumps(dependency_metadata(), indent=2), encoding="utf-8")
    (out/"checkpoint_inventory.json").write_text(json.dumps(inventory(root), indent=2), encoding="utf-8")
