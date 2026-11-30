"""Hash the isolated FASHN runtime's candidate dependency and checkpoint files."""

import argparse
import hashlib
from importlib import metadata
import json
from pathlib import Path
import sys

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name


DIRECT = ("torch", "torchvision", "safetensors", "pillow", "numpy", "opencv-python",
          "tqdm", "einops", "onnxruntime-gpu", "matplotlib")
WEIGHTS = {
    "fashn_vton_1_5": ("model.safetensors", "d6cd38286885bc29fa487ea9383f80ffeb95862e7747c630d42c5d3c05bdd35a"),
    "fashn_yolox_l": ("dwpose/yolox_l.onnx", "7860ae79de6c89a3c1eb72ae9a2756c0ccfbe04b7791bb5880afabd97855a411"),
    "fashn_dwpose_ucoco_384": ("dwpose/dw-ll_ucoco_384.onnx", "724f4ff2439ed61afb86fb8a1951ec39c6220682803b4a8bd4f598cd913b1843"),
}


def fingerprint(path):
    with path.open("rb") as stream:
        return {"sha256": hashlib.file_digest(stream, "sha256").hexdigest(), "bytes": path.stat().st_size}


def collect():
    packages = {}
    missing = []
    pending = set(map(canonicalize_name, DIRECT))
    while pending:
        name = pending.pop()
        try:
            distribution = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            missing.append(name)
            continue
        requirements = [Requirement(text) for text in distribution.requires or []]
        active = [str(req) for req in requirements if req.marker is None or req.marker.evaluate({"extra": ""})]
        files = {}
        for file in distribution.files or []:
            label = file.name.lower()
            if file.suffix.lower() in {".dll", ".pyd"} or any(word in label for word in ("license", "notice", "copying")):
                path = distribution.locate_file(file)
                if path.is_file():
                    files[file.as_posix()] = fingerprint(path)
        packages[name] = {
            "version": distribution.version,
            "declared_license": distribution.metadata.get("License-Expression") or distribution.metadata.get("License"),
            "license_classifiers": [x for x in distribution.metadata.get_all("Classifier", ()) if x.startswith("License")],
            "candidate_runtime_requirements": active,
            "native_files_and_notices": files,
        }
        pending.update(canonicalize_name(Requirement(text).name) for text in active)
        pending.difference_update(packages, missing)
    return packages, sorted(missing)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    packages, missing = collect()
    artifacts = {}
    for name, (path, expected) in WEIGHTS.items():
        local = fingerprint(args.weights / path)
        artifacts[name] = {"path": path, "expected_sha256": expected, **local,
                           "publisher_hash_match": local["sha256"] == expected,
                           "license_id": "Apache-2.0", "status": "held"}
    args.output.write_text(json.dumps({
        "status": "held", "python": sys.version, "candidate_packages": packages, "missing": missing,
        "artifacts": artifacts,
        "limits": "Local file inventory. Actual native DLL load graph, publisher binding and runtime egress are unqualified.",
    }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return int(bool(missing) or not all(record["publisher_hash_match"] for record in artifacts.values()))


if __name__ == "__main__":
    raise SystemExit(main())
