"""Experimental allowlist checks for a reviewed, release-controlled model manifest."""

import hashlib
import os
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit


class AdmissionError(RuntimeError):
    pass


@dataclass(frozen=True)
class Artifact:
    path: str
    sha256: str
    status: str
    license_id: str
    license_url: str
    notice_path: str
    notice_sha256: str


def checked_file(root: Path, relative_path: str, digest: str) -> Path:
    path = Path(relative_path)
    if path.anchor or ".." in path.parts:
        raise AdmissionError(f"Expected a relative package path: {relative_path}")
    resolved = (root / path).resolve()
    if not resolved.is_relative_to(root):
        raise AdmissionError(f"Path escapes package root: {relative_path}")
    if not resolved.is_file():
        raise AdmissionError(f"Required local file is missing: {relative_path}")
    if not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise AdmissionError(f"Invalid pinned SHA-256: {relative_path}")
    with resolved.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != digest:
        raise AdmissionError(f"SHA-256 mismatch: {relative_path}")
    return resolved


def admit(root: Path, required: tuple[str, ...], reviewed: dict[str, Artifact]) -> dict[str, Path]:
    """Check the entire explicit artifact set before handing any path to loaders."""
    if not required or len(required) != len(set(required)):
        raise AdmissionError("A nonempty set of unique required artifact IDs is required")
    resolved_root = root.resolve()
    admitted = {}
    for name in required:
        artifact = reviewed.get(name)
        if artifact is None or artifact.status != "approved":
            raise AdmissionError(f"Artifact is not approved for commercial execution: {name}")
        license_url = urlsplit(artifact.license_url)
        if not artifact.license_id or license_url.scheme != "https" or not license_url.netloc:
            raise AdmissionError(f"Official license evidence is missing: {name}")
        checked_file(resolved_root, artifact.notice_path, artifact.notice_sha256)
        admitted[name] = checked_file(resolved_root, artifact.path, artifact.sha256)
    return admitted


def offline_environment() -> dict[str, str]:
    """Return loader-level offline settings for a subprocess with OS egress denied."""
    return {
        **os.environ,
        "HF_HUB_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "PIP_NO_INDEX": "1",
    }


FASHN_MODEL_PATHS = {
    "fashn_vton_1_5": "model.safetensors",
    "fashn_yolox_l": "dwpose/yolox_l.onnx",
    "fashn_dwpose_ucoco_384": "dwpose/dw-ll_ucoco_384.onnx",
}


def admit_fashn_package(root: Path, reviewed: dict[str, Artifact]) -> Path:
    """Admit the exact layout consumed by the isolated constructor."""
    paths = admit(root, tuple(FASHN_MODEL_PATHS), reviewed)
    root = root.resolve()
    for name, expected in FASHN_MODEL_PATHS.items():
        if paths[name] != root / expected or reviewed[name].path != expected:
            raise AdmissionError(f"Unexpected FASHN package layout for {name}: expected {expected}")
    return root
